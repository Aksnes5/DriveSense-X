"""DIAGNOSTIC-ONLY oracle upper-bound harnesses for separating detector vs association error.

Every output is strictly ``DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT``:
  A.  real_detections_plus_real_tracker
  B.  gt_boxes_plus_real_tracker
  C1. real_detections_plus_oracle_identity_keep_fp  (retains unmatched detector FPs as unique IDs)
  C2. real_detections_plus_oracle_identity_drop_fp  (idealized upper bound removing detector FPs)
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core import load_config, read_lines
from ..datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..tracking.association import pairwise_iou
from ..tracking.tracker import AdaptiveTracker, TrackerConfig
from ..tracking.types import Detection


ORACLE_DIAGNOSTIC_PROTOCOL = "drivesense-v2_1-oracle-diagnostic-v2"
DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT = True
ORACLE_MODES = (
    "real_detections_plus_real_tracker",
    "gt_boxes_plus_real_tracker",
    "real_detections_plus_oracle_identity_keep_fp",
    "real_detections_plus_oracle_identity_drop_fp",
)


def _proxy_mot_metrics(gt_frames: list[dict[str, Any]], pred_frames: list[dict[str, Any]], *, iou_threshold: float = 0.5) -> dict[str, Any]:
    tp = fp = fn = idsw = 0
    last_pred_for_gt: dict[tuple[str, str], int] = {}
    for gt_row, pred_row in zip(gt_frames, pred_frames, strict=True):
        seq = str(gt_row["sequence"])
        gt_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pred_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gt_row.get("gt") or []:
            if not g.get("crowd"):
                gt_by_cat[g["category"]].append(g)
        for p in pred_row.get("tracks") or []:
            pred_by_cat[TRACK_CLASSES[int(p["class_id"])]].append(p)
        for cat in sorted(set(gt_by_cat) | set(pred_by_cat)):
            gts, preds = gt_by_cat.get(cat, []), pred_by_cat.get(cat, [])
            if not gts:
                fp += len(preds)
                continue
            if not preds:
                fn += len(gts)
                continue
            iou = pairwise_iou(np.asarray([g["bbox"] for g in gts], dtype=np.float64),
                               np.asarray([p["bbox"] for p in preds], dtype=np.float64))
            rows, cols = linear_sum_assignment(np.where(iou >= iou_threshold, 1.0 - iou, 1e6))
            m_gt, m_pr = set(), set()
            for r, c in zip(rows.tolist(), cols.tolist()):
                if iou[r, c] >= iou_threshold:
                    m_gt.add(r)
                    m_pr.add(c)
                    tp += 1
                    gt_key = (seq, str(gts[r]["id"]))
                    pid = int(preds[c]["track_id"])
                    if gt_key in last_pred_for_gt and last_pred_for_gt[gt_key] != pid:
                        idsw += 1
                    last_pred_for_gt[gt_key] = pid
            fn += len(gts) - len(m_gt)
            fp += len(preds) - len(m_pr)
    gt_total = tp + fn
    return {
        "diagnostic_proxy_not_official_trackeval": True,
        "tp": tp, "fp": fp, "fn": fn, "idsw": idsw, "gt_total": gt_total,
        "recall_proxy": float(tp / gt_total) if gt_total else None,
        "precision_proxy": float(tp / (tp + fp)) if (tp + fp) else None,
        "mota_proxy": float(1.0 - (fn + fp + idsw) / gt_total) if gt_total else None,
    }


def _run_tracker_over_frames(frame_rows: list[dict[str, Any]], tracker_factory: Callable[[], Any], *,
                             detection_builder: Callable[[dict[str, Any]], list[Detection]], mode: str,
                             iou_threshold: float = 0.5) -> dict[str, Any]:
    tracker = tracker_factory()
    current_seq = last_ts = None
    predicted_frames = []
    for idx, row in enumerate(frame_rows):
        seq = str(row["sequence"])
        ts = float(row.get("timestamp", idx * 0.2))
        if seq != current_seq:
            tracker.reset()
            current_seq, last_ts = seq, None
        if last_ts is not None and ts < last_ts:
            raise ValueError(f"Non-monotonic timestamp in sequence {seq}: {ts} < {last_ts}")
        last_ts = ts
        tracks = tracker.update(detection_builder(row), ts)
        predicted_frames.append({
            "sequence": seq, "frame_name": row.get("frame_name", f"{idx:06d}.jpg"),
            "frame_index": int(row.get("frame_index", idx)), "timestamp": ts,
            "width": int(row.get("width", 1280)), "height": int(row.get("height", 720)),
            "tracks": [{"track_id": int(t.track_id), "class_id": int(t.class_id),
                        "bbox": [float(v) for v in t.bbox], "confidence": float(getattr(t, "confidence", 1.0))}
                       for t in tracks],
        })
    return {
        "protocol": ORACLE_DIAGNOSTIC_PROTOCOL,
        "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "mode": mode, "frames": len(predicted_frames),
        "proxy_metrics": _proxy_mot_metrics(frame_rows, predicted_frames, iou_threshold=iou_threshold),
        "predictions": predicted_frames,
    }


def run_real_detections_with_real_tracker(frame_pairs: list[dict[str, Any]], tracker_factory: Callable[[], Any], *,
                                          iou_threshold: float = 0.5) -> dict[str, Any]:
    return _run_tracker_over_frames(
        frame_pairs, tracker_factory,
        detection_builder=lambda row: [
            Detection(tuple(float(v) for v in d["bbox"]), float(d["confidence"]), TRACK_CLASSES.index(d["category"]))
            for d in (row.get("detections") or []) if d["category"] in TRACK_CLASSES
        ],
        mode="real_detections_plus_real_tracker", iou_threshold=iou_threshold,
    )


def run_gt_boxes_with_real_tracker(gt_frames: list[dict[str, Any]], tracker_factory: Callable[[], Any], *,
                                   confidence: float = 0.99, iou_threshold: float = 0.5) -> dict[str, Any]:
    return _run_tracker_over_frames(
        gt_frames, tracker_factory,
        detection_builder=lambda row: [
            Detection(tuple(float(v) for v in g["bbox"]), float(confidence), TRACK_CLASSES.index(g["category"]))
            for g in (row.get("gt") or []) if not g.get("crowd") and g["category"] in TRACK_CLASSES
        ],
        mode="gt_boxes_plus_real_tracker", iou_threshold=iou_threshold,
    )


def run_real_detections_with_oracle_identity(frame_pairs: list[dict[str, Any]], *, iou_threshold: float = 0.5,
                                             min_confidence: float = 0.45, keep_unmatched_fp: bool = True) -> dict[str, Any]:
    id_map: dict[tuple[str, str], int] = {}
    next_id = 1
    predicted_frames, gt_frames = [], []
    fp_retained = fp_dropped = 0
    for idx, row in enumerate(frame_pairs):
        seq = str(row["sequence"])
        gts = [g for g in (row.get("gt") or []) if not g.get("crowd") and g["category"] in TRACK_CLASSES]
        dets = [d for d in (row.get("detections") or []) if d["category"] in TRACK_CLASSES and float(d["confidence"]) >= min_confidence]
        gt_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        det_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gts:
            gt_by_cat[g["category"]].append(g)
        for d in dets:
            det_by_cat[d["category"]].append(d)
        tracks = []
        for cat in sorted(set(gt_by_cat) | set(det_by_cat)):
            c_gt, c_dt, cid = gt_by_cat.get(cat, []), det_by_cat.get(cat, []), TRACK_CLASSES.index(cat)
            matched_dets = set()
            if c_gt and c_dt:
                iou = pairwise_iou(np.asarray([g["bbox"] for g in c_gt], dtype=np.float64),
                                   np.asarray([d["bbox"] for d in c_dt], dtype=np.float64))
                rows, cols = linear_sum_assignment(np.where(iou >= iou_threshold, 1.0 - iou, 1e6))
                for r, c in zip(rows.tolist(), cols.tolist()):
                    if iou[r, c] >= iou_threshold:
                        matched_dets.add(c)
                        key = (seq, str(c_gt[r]["id"]))
                        if key not in id_map:
                            id_map[key] = next_id
                            next_id += 1
                        tracks.append({"track_id": id_map[key], "class_id": cid,
                                       "bbox": [float(v) for v in c_dt[c]["bbox"]], "confidence": float(c_dt[c]["confidence"])})
            for c, d in enumerate(c_dt):
                if c in matched_dets:
                    continue
                if keep_unmatched_fp:
                    tracks.append({"track_id": next_id, "class_id": cid,
                                   "bbox": [float(v) for v in d["bbox"]], "confidence": float(d["confidence"])})
                    next_id += 1
                    fp_retained += 1
                else:
                    fp_dropped += 1
        gt_frames.append({"sequence": seq, "gt": gts})
        predicted_frames.append({
            "sequence": seq, "frame_name": row.get("frame_name", f"{idx:06d}.jpg"),
            "frame_index": int(row.get("frame_index", idx)), "timestamp": float(row.get("timestamp", idx * 0.2)),
            "width": int(row.get("width", 1280)), "height": int(row.get("height", 720)), "tracks": tracks,
        })
    mode = "real_detections_plus_oracle_identity_keep_fp" if keep_unmatched_fp else "real_detections_plus_oracle_identity_drop_fp"
    return {
        "protocol": ORACLE_DIAGNOSTIC_PROTOCOL,
        "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "mode": mode, "keep_unmatched_fp": bool(keep_unmatched_fp),
        "fp_interpretation_note": (
            "Unmatched detections retained as singleton FP IDs (association-only oracle)."
            if keep_unmatched_fp else "IDEALIZED_UPPER_BOUND_FP_REMOVED: unmatched detections dropped."
        ),
        "unmatched_fp_retained": fp_retained, "unmatched_fp_dropped": fp_dropped,
        "min_confidence": float(min_confidence), "iou_threshold": float(iou_threshold),
        "frames": len(predicted_frames),
        "proxy_metrics": _proxy_mot_metrics(gt_frames, predicted_frames, iou_threshold=iou_threshold),
        "predictions": predicted_frames,
    }


def write_trackeval_jsonl(predictions: list[dict[str, Any]], output_path: Path, *, mode: str,
                          frame_stride: int = 1, evaluation_scope: dict[str, Any] | None = None) -> Path:
    manifest = {
        "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "oracle_protocol": ORACLE_DIAGNOSTIC_PROTOCOL, "oracle_mode": mode,
        "config": {"frame_stride": int(frame_stride)},
    }
    if evaluation_scope is not None:
        manifest["evaluation_scope"] = evaluation_scope
    with atomic_file(Path(output_path)) as handle:
        handle.write(json_line({"type": "tracks", "version": 1, "manifest": manifest}) + "\n")
        for row in predictions:
            handle.write(json_line({
                "frame": {"sequence": row["sequence"], "name": row["frame_name"], "index": row["frame_index"],
                          "timestamp": row["timestamp"], "width": row["width"], "height": row["height"]},
                "tracks": row["tracks"],
            }) + "\n")
    return Path(output_path)


def load_paired_cache_and_gt(cache_path: Path, ground_truth_dir: Path, *, sequences: set[str] | None = None) -> list[dict[str, Any]]:
    rows = read_lines(Path(cache_path).resolve())
    header = next(rows, None)
    if not header or header.get("type") != "detection_cache":
        raise ValueError(f"Expected a detection_cache JSONL at {cache_path}")
    cached_by_seq: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        frame = row["frame"]
        seq = frame["sequence"]
        if sequences is not None and seq not in sequences:
            continue
        timestamp = frame.get("time_seconds")
        if type(timestamp) not in (int, float) or not isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"Invalid detection cache time_seconds for {seq}/{frame['name']}")
        dets = [
            {"category": TRACK_CLASSES[int(d["class_id"])], "bbox": tuple(float(v) for v in d["bbox"]), "confidence": float(d["confidence"])}
            for d in (row.get("detections") or []) if 0 <= int(d["class_id"]) < len(TRACK_CLASSES)
        ]
        cached_by_seq[seq][frame["name"]] = {
            "timestamp": float(timestamp),
            "width": int(frame.get("width", 1280)), "height": int(frame.get("height", 720)),
            "detections": dets,
        }
    gt_dir = Path(ground_truth_dir).resolve()
    pairs: list[dict[str, Any]] = []
    for seq in sorted(cached_by_seq):
        gt_file = gt_dir / f"{seq}.json"
        if not gt_file.is_file():
            raise ValueError(f"Missing MOT ground-truth file for sequence {seq}: {gt_file}")
        for raw_frame in sorted(frames(gt_file), key=frame_index):
            name = raw_frame["name"]
            if name not in cached_by_seq[seq]:
                continue
            cached = cached_by_seq[seq][name]
            gt_list = []
            for entry in raw_frame.get("labels") or []:
                category = ALIASES.get(entry["category"], entry["category"])
                if category not in TRACK_CLASSES:
                    continue
                box = pixel_box(entry.get("box2d"), cached["width"], cached["height"])
                if box is None:
                    continue
                attrs = attributes(entry)
                crowd = flag(attrs, "crowd") or flag(attrs, "ignore") or flag(attrs, "iscrowd")
                gt_list.append({"id": entry.get("id"), "category": category, "bbox": box, "crowd": bool(crowd)})
            pairs.append({
                "sequence": seq, "frame_name": name, "frame_index": frame_index(raw_frame),
                "timestamp": cached["timestamp"], "width": cached["width"], "height": cached["height"],
                "gt": gt_list, "detections": cached["detections"],
            })
    return pairs


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--split-policy", type=Path, required=True)
    parser.add_argument("--role", choices=("train", "development"), default="development")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    from ..datasets.partitions import load_policy

    args = build_parser().parse_args(argv)
    policy = load_policy(args.split_policy)
    selected = set(policy[args.role])
    scope = {"role": args.role, "sequences": sorted(selected), "policy_sha256": digest_file(args.split_policy)["sha256"]}
    tracker_kwargs: dict[str, Any] = {"association": "heuristic", "scheduler": "ambiguity", "max_features": 0}
    min_conf = 0.45
    if args.config is not None:
        cfg = load_config(args.config.resolve())
        tracker_kwargs = {**cfg.tracker, "association": "heuristic", "max_features": 0}
        min_conf = float(TrackerConfig(**tracker_kwargs).high_confidence)
    pairs = load_paired_cache_and_gt(args.cache, args.ground_truth, sequences=selected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    factory = lambda: AdaptiveTracker(TrackerConfig(**tracker_kwargs))
    runs = {
        "A_real_det_real_tracker": run_real_detections_with_real_tracker(pairs, factory, iou_threshold=args.iou_threshold),
        "B_gt_boxes_real_tracker": run_gt_boxes_with_real_tracker(pairs, factory, iou_threshold=args.iou_threshold),
        "C1_real_det_oracle_id_keep_fp": run_real_detections_with_oracle_identity(pairs, iou_threshold=args.iou_threshold, min_confidence=min_conf, keep_unmatched_fp=True),
        "C2_real_det_oracle_id_drop_fp": run_real_detections_with_oracle_identity(pairs, iou_threshold=args.iou_threshold, min_confidence=min_conf, keep_unmatched_fp=False),
    }
    summary = {
        "protocol": ORACLE_DIAGNOSTIC_PROTOCOL, "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "role": args.role, "sequences": sorted(selected), "min_confidence_used": min_conf,
        "iou_threshold": args.iou_threshold, "arms": {},
    }
    for key, result in runs.items():
        track_file = write_trackeval_jsonl(result["predictions"], args.output_dir / f"{key}.tracks.jsonl", mode=result["mode"], evaluation_scope=scope)
        summary["arms"][key] = {
            "mode": result["mode"], "tracks_jsonl": str(track_file), "proxy_metrics": result["proxy_metrics"],
            **{k: result[k] for k in ("keep_unmatched_fp", "fp_interpretation_note", "unmatched_fp_retained", "unmatched_fp_dropped") if k in result},
        }
    write_json(args.output_dir / "oracle_summary.json", summary)
    print(json.dumps({"output_dir": str(args.output_dir), "arms": list(summary["arms"])}))


if __name__ == "__main__":
    main()
