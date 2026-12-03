"""DIAGNOSTIC-ONLY oracle upper-bound harnesses for separating detector vs association error.

WARNING: Every output from this module is strictly ``DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT``.
Oracle tracks use ground-truth boxes or ground-truth identities and must NEVER be compared
against deployable online trackers as deployable methods.
"""

from collections import defaultdict
from typing import Any, Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..datasets.bdd100k import TRACK_CLASSES
from ..tracking.association import pairwise_iou
from ..tracking.types import Detection


ORACLE_DIAGNOSTIC_PROTOCOL = "drivesense-v2_1-oracle-diagnostic-v1"
DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT = True


def _proxy_mot_metrics(
    gt_frames: list[dict[str, Any]],
    pred_frames: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Lightweight diagnostic TP/FP/FN/IDSW proxy (NOT a replacement for official TrackEval)."""
    tp = fp = fn = idsw = 0
    last_pred_for_gt: dict[tuple[str, str], int] = {}
    for gt_row, pred_row in zip(gt_frames, pred_frames, strict=True):
        seq = str(gt_row["sequence"])
        gt_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pred_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gt_row.get("gt") or []:
            gt_by_cat[g["category"]].append(g)
        for p in pred_row.get("tracks") or []:
            pred_by_cat[TRACK_CLASSES[int(p["class_id"])]].append(p)
        for cat in sorted(set(gt_by_cat) | set(pred_by_cat)):
            gts = gt_by_cat.get(cat, [])
            preds = pred_by_cat.get(cat, [])
            if not gts:
                fp += len(preds)
                continue
            if not preds:
                fn += len(gts)
                continue
            iou = pairwise_iou(
                np.asarray([g["bbox"] for g in gts], dtype=np.float64),
                np.asarray([p["bbox"] for p in preds], dtype=np.float64),
            )
            cost = np.where(iou >= iou_threshold, 1.0 - iou, 1e6)
            rows, cols = linear_sum_assignment(cost)
            matched_gt, matched_pred = set(), set()
            for r, c in zip(rows.tolist(), cols.tolist()):
                if iou[r, c] >= iou_threshold:
                    matched_gt.add(r)
                    matched_pred.add(c)
                    tp += 1
                    gt_key = (seq, str(gts[r]["id"]))
                    pid = int(preds[c]["track_id"])
                    if gt_key in last_pred_for_gt and last_pred_for_gt[gt_key] != pid:
                        idsw += 1
                    last_pred_for_gt[gt_key] = pid
            fn += len(gts) - len(matched_gt)
            fp += len(preds) - len(matched_pred)
    gt_total = tp + fn
    mota_proxy = (1.0 - (fn + fp + idsw) / gt_total) if gt_total > 0 else None
    return {
        "diagnostic_proxy_not_official_trackeval": True,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "idsw": idsw,
        "gt_total": gt_total,
        "recall_proxy": float(tp / gt_total) if gt_total > 0 else None,
        "precision_proxy": float(tp / (tp + fp)) if (tp + fp) > 0 else None,
        "mota_proxy": float(mota_proxy) if mota_proxy is not None else None,
    }


def run_gt_boxes_with_real_tracker(
    gt_frames: list[dict[str, Any]],
    tracker_factory: Callable[[], Any],
    *,
    confidence: float = 0.99,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Feed GT boxes (without GT IDs) into a real tracker to isolate pure association/lifecycle error."""
    tracker = tracker_factory()
    current_seq = None
    predicted_frames = []
    for row in gt_frames:
        seq = str(row["sequence"])
        if seq != current_seq:
            tracker.reset()
            current_seq = seq
        detections = [
            Detection(
                bbox=tuple(float(v) for v in g["bbox"]),
                confidence=float(confidence),
                class_id=TRACK_CLASSES.index(g["category"]),
            )
            for g in (row.get("gt") or [])
            if g["category"] in TRACK_CLASSES
        ]
        tracks = tracker.update(detections, float(row["timestamp"]))
        predicted_frames.append({
            "sequence": seq,
            "frame_name": row.get("frame_name", ""),
            "timestamp": float(row["timestamp"]),
            "tracks": [
                {"track_id": int(t.track_id), "class_id": int(t.class_id), "bbox": tuple(float(v) for v in t.bbox)}
                for t in tracks
            ],
        })
    return {
        "protocol": ORACLE_DIAGNOSTIC_PROTOCOL,
        "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "mode": "gt_boxes_plus_real_tracker",
        "frames": len(predicted_frames),
        "proxy_metrics": _proxy_mot_metrics(gt_frames, predicted_frames, iou_threshold=iou_threshold),
        "predictions": predicted_frames,
    }


def run_real_detections_with_oracle_identity(
    frame_pairs: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
    min_confidence: float = 0.45,
) -> dict[str, Any]:
    """Assign each real cached detection its matched GT track ID to measure the detector ceiling."""
    id_map: dict[tuple[str, str], int] = {}
    predicted_frames = []
    gt_frames = []
    for row in frame_pairs:
        seq = str(row["sequence"])
        gts = [g for g in (row.get("gt") or []) if g["category"] in TRACK_CLASSES]
        dets = [
            d for d in (row.get("detections") or [])
            if d["category"] in TRACK_CLASSES and float(d["confidence"]) >= min_confidence
        ]
        gt_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        det_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gts:
            gt_by_cat[g["category"]].append(g)
        for d in dets:
            det_by_cat[d["category"]].append(d)

        tracks = []
        for cat in sorted(set(gt_by_cat) & set(det_by_cat)):
            cat_gts = gt_by_cat[cat]
            cat_dets = det_by_cat[cat]
            iou = pairwise_iou(
                np.asarray([g["bbox"] for g in cat_gts], dtype=np.float64),
                np.asarray([d["bbox"] for d in cat_dets], dtype=np.float64),
            )
            cost = np.where(iou >= iou_threshold, 1.0 - iou, 1e6)
            rows, cols = linear_sum_assignment(cost)
            cid = TRACK_CLASSES.index(cat)
            for r, c in zip(rows.tolist(), cols.tolist()):
                if iou[r, c] >= iou_threshold:
                    key = (seq, str(cat_gts[r]["id"]))
                    tid = id_map.setdefault(key, len(id_map) + 1)
                    tracks.append({
                        "track_id": tid,
                        "class_id": cid,
                        "bbox": tuple(float(v) for v in cat_dets[c]["bbox"]),
                    })
        gt_frames.append({"sequence": seq, "gt": gts})
        predicted_frames.append({
            "sequence": seq,
            "frame_name": row.get("frame_name", ""),
            "timestamp": float(row.get("timestamp", 0.0)),
            "tracks": tracks,
        })
    return {
        "protocol": ORACLE_DIAGNOSTIC_PROTOCOL,
        "DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT": DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
        "mode": "real_detections_plus_oracle_identity",
        "min_confidence": float(min_confidence),
        "iou_threshold": float(iou_threshold),
        "frames": len(predicted_frames),
        "proxy_metrics": _proxy_mot_metrics(gt_frames, predicted_frames, iou_threshold=iou_threshold),
        "predictions": predicted_frames,
    }
