"""CPU-only MOT detection cache auditor distinguishing true recall, coverage, and count ratios."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core import read_lines
from ..datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from ..datasets.common import digest_file, write_json
from ..tracking.association import pairwise_iou


CACHE_AUDIT_PROTOCOL = "drivesense-v2_1-cache-audit-v1"
CLASS_GROUPS = {
    "HUMAN": frozenset({"pedestrian", "rider"}),
    "VEHICLE": frozenset({"car", "truck", "bus", "train"}),
    "BIKE": frozenset({"motorcycle", "bicycle"}),
}
CONFIDENCE_BINS = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.000001)


def _size_bucket(box: tuple[float, float, float, float]) -> str:
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def _one_to_one_matches(
    gt_boxes: list[tuple[float, float, float, float]],
    det_boxes: list[tuple[float, float, float, float]],
    iou_threshold: float,
) -> tuple[set[int], set[int], set[int]]:
    """Return (matched_gt_indices, matched_det_indices, proposal_covered_gt_indices)."""
    if not gt_boxes or not det_boxes:
        return set(), set(), set()
    iou = pairwise_iou(np.asarray(gt_boxes, dtype=np.float64), np.asarray(det_boxes, dtype=np.float64))
    covered = set(np.flatnonzero(iou.max(axis=1) >= iou_threshold).tolist())
    # Solve exact max-IoU one-to-one assignment among pairs meeting iou_threshold.
    large = 1e6
    cost = np.where(iou >= iou_threshold, 1.0 - iou, large)
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_gt, matched_det = set(), set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if iou[r, c] >= iou_threshold:
            matched_gt.add(r)
            matched_det.add(c)
    return matched_gt, matched_det, covered


def _ratio(num: int, den: int) -> float | None:
    return float(num / den) if den > 0 else None


def _bin_label(conf: float) -> str:
    for idx in range(len(CONFIDENCE_BINS) - 1):
        low, high = CONFIDENCE_BINS[idx], CONFIDENCE_BINS[idx + 1]
        if low <= conf < high:
            upper = 1.0 if high > 1.0 else high
            return f"[{low:.2f},{upper:.2f})"
    return "[1.00,1.00]"


def _new_counter() -> dict[str, int]:
    return {
        "gt_count": 0,
        "det_all_count": 0,
        "det_high_count": 0,
        "det_low_count": 0,
        "tp_all": 0,
        "tp_high": 0,
        "tp_low_recovered": 0,
        "duplicate_fp_all": 0,
        "duplicate_fp_high": 0,
        "proposal_covered_all": 0,
        "proposal_covered_high": 0,
    }


def _finalize_bucket(counts: dict[str, int]) -> dict[str, Any]:
    gt = counts["gt_count"]
    det_all = counts["det_all_count"]
    det_high = counts["det_high_count"]
    tp_all = counts["tp_all"]
    tp_high = counts["tp_high"]
    fp_all = max(0, det_all - tp_all)
    fp_high = max(0, det_high - tp_high)
    fn_all = max(0, gt - tp_all)
    fn_high = max(0, gt - tp_high)
    prec_all = _ratio(tp_all, det_all)
    rec_all = _ratio(tp_all, gt)
    prec_high = _ratio(tp_high, det_high)
    rec_high = _ratio(tp_high, gt)
    return {
        **counts,
        "fp_all": fp_all,
        "fn_all": fn_all,
        "fp_high": fp_high,
        "fn_high": fn_high,
        "standard_detector_recall_at_iou": rec_all,
        "standard_detector_precision_at_iou": prec_all,
        "proposal_matching_coverage_all": _ratio(counts["proposal_covered_all"], gt),
        "proposal_matching_coverage_high": _ratio(counts["proposal_covered_high"], gt),
        "high_conf_true_recall": rec_high,
        "high_conf_precision": prec_high,
        "low_conf_recovered_recall_gain": _ratio(counts["tp_low_recovered"], gt),
        "high_conf_count_to_gt_ratio_NOT_RECALL": _ratio(det_high, gt),
        "all_conf_count_to_gt_ratio_NOT_RECALL": _ratio(det_all, gt),
    }


def audit_frame_pairs(
    frame_pairs: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    high_conf: float = 0.45,
    low_conf: float = 0.15,
) -> dict[str, Any]:
    """Audit paired GT and cached detections on CPU.

    Each item in ``frame_pairs`` has keys:
      - ``sequence``: str
      - ``frame_name``: str
      - ``frame_index``: int
      - ``gt``: list of dicts ``{id, category, bbox, occluded}``
      - ``detections``: list of dicts ``{category, bbox, confidence}``
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")
    if not 0.0 <= low_conf <= high_conf <= 1.0:
        raise ValueError("Require 0 <= low_conf <= high_conf <= 1")

    overall = _new_counter()
    by_class: dict[str, dict[str, int]] = defaultdict(_new_counter)
    by_group: dict[str, dict[str, int]] = defaultdict(_new_counter)
    by_size: dict[str, dict[str, int]] = defaultdict(_new_counter)
    by_occlusion: dict[str, dict[str, int]] = defaultdict(_new_counter)
    by_sequence: dict[str, dict[str, int]] = defaultdict(_new_counter)
    conf_bins_all = Counter()
    conf_bins_tp = Counter()

    # Track consecutive misses per (sequence, gt_id)
    active_miss_all: dict[tuple[str, str], int] = defaultdict(int)
    active_miss_high: dict[tuple[str, str], int] = defaultdict(int)
    streaks_all: list[int] = []
    streaks_high: list[int] = []
    streaks_by_group_high: dict[str, list[int]] = defaultdict(list)

    def _add(buckets: list[dict[str, int]], key: str, delta: int = 1):
        for bucket in buckets:
            bucket[key] += delta

    frames_audited = 0
    empty_det_frames = 0
    empty_gt_frames = 0
    for item in frame_pairs:
        frames_audited += 1
        seq = str(item["sequence"])
        gt_items = item.get("gt") or []
        det_items = [d for d in (item.get("detections") or []) if float(d["confidence"]) >= low_conf]
        if not det_items:
            empty_det_frames += 1
        if not gt_items:
            empty_gt_frames += 1

        gt_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        det_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gt_items:
            gt_by_cat[g["category"]].append(g)
        for d in det_items:
            det_by_cat[d["category"]].append(d)
            conf_bins_all[_bin_label(float(d["confidence"]))] += 1

        categories = sorted(set(gt_by_cat) | set(det_by_cat))
        for cat in categories:
            gts = gt_by_cat.get(cat, [])
            dets_all = det_by_cat.get(cat, [])
            dets_high = [d for d in dets_all if float(d["confidence"]) >= high_conf]
            dets_low = [d for d in dets_all if float(d["confidence"]) < high_conf]
            group_name = next((name for name, members in CLASS_GROUPS.items() if cat in members), "OTHER")

            common_buckets = [overall, by_class[cat], by_group[group_name], by_sequence[seq]]
            _add(common_buckets, "det_all_count", len(dets_all))
            _add(common_buckets, "det_high_count", len(dets_high))
            _add(common_buckets, "det_low_count", len(dets_low))

            gt_boxes = [tuple(g["bbox"]) for g in gts]
            all_boxes = [tuple(d["bbox"]) for d in dets_all]
            high_boxes = [tuple(d["bbox"]) for d in dets_high]

            m_gt_all, m_det_all, cov_all = _one_to_one_matches(gt_boxes, all_boxes, iou_threshold)
            m_gt_high, m_det_high, cov_high = _one_to_one_matches(gt_boxes, high_boxes, iou_threshold)
            if gt_boxes and all_boxes:
                iou_all = pairwise_iou(np.asarray(gt_boxes, dtype=np.float64), np.asarray(all_boxes, dtype=np.float64))
                dup_all = sum(1 for c in range(len(all_boxes)) if c not in m_det_all and iou_all[:, c].max() >= iou_threshold)
                _add(common_buckets, "duplicate_fp_all", dup_all)
            if gt_boxes and high_boxes:
                iou_hi = pairwise_iou(np.asarray(gt_boxes, dtype=np.float64), np.asarray(high_boxes, dtype=np.float64))
                dup_hi = sum(1 for c in range(len(high_boxes)) if c not in m_det_high and iou_hi[:, c].max() >= iou_threshold)
                _add(common_buckets, "duplicate_fp_high", dup_hi)
            for det_idx in m_det_all:
                conf_bins_tp[_bin_label(float(dets_all[det_idx]["confidence"]))] += 1

            for idx, g in enumerate(gts):
                size = _size_bucket(tuple(g["bbox"]))
                occ = g.get("occluded")
                occ_key = "occluded" if occ is True else "unoccluded" if occ is False else "unknown"
                gt_buckets = [*common_buckets, by_size[size], by_occlusion[occ_key]]
                _add(gt_buckets, "gt_count", 1)
                hit_all = idx in m_gt_all
                hit_high = idx in m_gt_high
                if hit_all:
                    _add(gt_buckets, "tp_all", 1)
                if hit_high:
                    _add(gt_buckets, "tp_high", 1)
                if hit_all and not hit_high:
                    _add(gt_buckets, "tp_low_recovered", 1)
                if idx in cov_all:
                    _add(gt_buckets, "proposal_covered_all", 1)
                if idx in cov_high:
                    _add(gt_buckets, "proposal_covered_high", 1)

                tid = g.get("id")
                if tid is not None:
                    key = (seq, str(tid))
                    if hit_all:
                        if active_miss_all[key] > 0:
                            streaks_all.append(active_miss_all[key])
                            active_miss_all[key] = 0
                    else:
                        active_miss_all[key] += 1
                    if hit_high:
                        if active_miss_high[key] > 0:
                            streaks_high.append(active_miss_high[key])
                            streaks_by_group_high[group_name].append(active_miss_high[key])
                            active_miss_high[key] = 0
                    else:
                        active_miss_high[key] += 1

    # Flush any open miss streaks at sequence end.
    for val in active_miss_all.values():
        if val > 0:
            streaks_all.append(val)
    for key, val in active_miss_high.items():
        if val > 0:
            streaks_high.append(val)

    def _streak_stats(values: list[int]) -> dict[str, Any]:
        if not values:
            return {"count": 0, "max": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "ge_3_frames": 0, "ge_5_frames": 0}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "count": int(len(values)),
            "max": int(arr.max()),
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p95": float(np.percentile(arr, 95)),
            "ge_3_frames": int(np.sum(arr >= 3)),
            "ge_5_frames": int(np.sum(arr >= 5)),
        }

    return {
        "protocol": CACHE_AUDIT_PROTOCOL,
        "distinction": "MOT_DETECTION_CACHE_AUDIT_NOT_STANDARD_BDD_DET_AP",
        "settings": {
            "iou_threshold": float(iou_threshold),
            "high_conf": float(high_conf),
            "low_conf": float(low_conf),
        },
        "frames_audited": frames_audited,
        "empty_detection_frames": empty_det_frames,
        "empty_gt_frames": empty_gt_frames,
        "overall": _finalize_bucket(overall),
        "by_group": {k: _finalize_bucket(v) for k, v in sorted(by_group.items())},
        "by_class": {k: _finalize_bucket(v) for k, v in sorted(by_class.items())},
        "by_size": {k: _finalize_bucket(v) for k, v in sorted(by_size.items())},
        "by_occlusion": {k: _finalize_bucket(v) for k, v in sorted(by_occlusion.items())},
        "by_sequence": {k: _finalize_bucket(v) for k, v in sorted(by_sequence.items())},
        "confidence_bins": {
            label: {
                "detections": int(conf_bins_all[label]),
                "matched_tp": int(conf_bins_tp[label]),
                "precision": _ratio(int(conf_bins_tp[label]), int(conf_bins_all[label])),
            }
            for label in sorted(conf_bins_all)
        },
        "consecutive_miss_streaks": {
            "all_conf": _streak_stats(streaks_all),
            "high_conf": _streak_stats(streaks_high),
            "high_conf_by_group": {k: _streak_stats(v) for k, v in sorted(streaks_by_group_high.items())},
        },
    }


def resolve_tracker_thresholds(config_path: Path | None, high_conf: float | None, low_conf: float | None) -> tuple[float, float, str]:
    """Read effective tracker high/low confidence thresholds from a bound config rather than guessing."""
    from ..core import load_config
    from ..tracking.tracker import TrackerConfig

    if config_path is not None:
        cfg = load_config(Path(config_path).resolve())
        tcfg = TrackerConfig(**cfg.tracker)
        return (
            float(tcfg.high_confidence if high_conf is None else high_conf),
            float(tcfg.low_confidence if low_conf is None else low_conf),
            f"bound_config:{Path(config_path).name}",
        )
    tcfg = TrackerConfig()
    return (
        float(tcfg.high_confidence if high_conf is None else high_conf),
        float(tcfg.low_confidence if low_conf is None else low_conf),
        "TrackerConfig_defaults",
    )


def audit_detection_cache(
    cache_path: Path,
    ground_truth_dir: Path,
    *,
    sequences: set[str] | None = None,
    cache_pin: Path | None = None,
    config_path: Path | None = None,
    iou_threshold: float = 0.5,
    high_conf: float | None = None,
    low_conf: float | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    """Audit a DriveSense-X JSONL detection cache against BDD100K MOT ground-truth JSONs."""
    cache_path = Path(cache_path).resolve()
    gt_dir = Path(ground_truth_dir).resolve()
    eff_high, eff_low, thr_source = resolve_tracker_thresholds(config_path, high_conf, low_conf)
    rows = read_lines(cache_path)
    header = next(rows, None)
    if not header or header.get("type") != "detection_cache":
        raise ValueError(f"Expected a detection_cache JSONL at {cache_path}")
    pin_verified = False
    if cache_pin is not None:
        from ..cache_contract import read_cache_pin, validate_header

        validate_header(header, read_cache_pin(cache_pin, cache_path))
        pin_verified = True

    cached_by_seq: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    frame_signatures_checked = 0
    for row in rows:
        frame_sig = row.get("frame") or {}
        for req in ("sequence", "name", "width", "height"):
            if req not in frame_sig:
                raise ValueError(f"Cache row missing frame signature field '{req}'")
        frame_signatures_checked += 1
        seq = frame_sig["sequence"]
        if sequences is not None and seq not in sequences:
            continue
        dets = []
        for det in row.get("detections") or []:
            cid = int(det["class_id"])
            if 0 <= cid < len(TRACK_CLASSES):
                dets.append({
                    "category": TRACK_CLASSES[cid],
                    "bbox": tuple(float(v) for v in det["bbox"]),
                    "confidence": float(det["confidence"]),
                })
        cached_by_seq[seq][frame_sig["name"]] = dets

    pairs: list[dict[str, Any]] = []
    for seq in sorted(cached_by_seq):
        gt_file = gt_dir / f"{seq}.json"
        if not gt_file.is_file():
            raise ValueError(f"Missing MOT ground-truth file for sequence {seq}: {gt_file}")
        for raw_frame in sorted(frames(gt_file), key=frame_index):
            name = raw_frame["name"]
            if name not in cached_by_seq[seq]:
                continue
            gt_list = []
            for entry in raw_frame.get("labels") or []:
                category = ALIASES.get(entry["category"], entry["category"])
                if category not in TRACK_CLASSES:
                    continue
                box = pixel_box(entry.get("box2d"), 1280, 720)
                if box is None:
                    continue
                attrs = attributes(entry)
                if flag(attrs, "crowd") or flag(attrs, "ignore") or flag(attrs, "iscrowd"):
                    continue
                gt_list.append({
                    "id": entry.get("id"),
                    "category": category,
                    "bbox": box,
                    "occluded": flag(attrs, "occluded") if "occluded" in attrs else None,
                })
            pairs.append({
                "sequence": seq,
                "frame_name": name,
                "frame_index": frame_index(raw_frame),
                "gt": gt_list,
                "detections": cached_by_seq[seq][name],
            })
    report = audit_frame_pairs(pairs, iou_threshold=iou_threshold, high_conf=eff_high, low_conf=eff_low)
    report["settings"]["threshold_source"] = thr_source
    report["provenance"] = {
        "cache_path": str(cache_path),
        "cache_sha256": digest_file(cache_path)["sha256"],
        "cache_pin_verified": pin_verified,
        "frame_signatures_checked": frame_signatures_checked,
        "ground_truth_dir": str(gt_dir),
        "sequences_audited": sorted(cached_by_seq),
    }
    if output is not None:
        write_json(Path(output), report)
    return report


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-pin", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None, help="Bound experiment config supplying tracker high/low confidence thresholds")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-policy", type=Path, default=None)
    parser.add_argument("--role", choices=("train", "development", "calibration"), default="development")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--high-conf", type=float, default=None)
    parser.add_argument("--low-conf", type=float, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    selected = None
    if args.split_policy is not None:
        from ..datasets.partitions import load_policy

        selected = set(load_policy(args.split_policy)[args.role])
    audit_detection_cache(
        args.cache, args.ground_truth, sequences=selected,
        cache_pin=args.cache_pin, config_path=args.config,
        iou_threshold=args.iou_threshold, high_conf=args.high_conf,
        low_conf=args.low_conf, output=args.output,
    )


if __name__ == "__main__":
    main()
