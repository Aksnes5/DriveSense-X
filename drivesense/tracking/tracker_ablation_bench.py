"""Controlled 4-Regime Classical Multi-Object Tracker Algorithmic Stress-Test Benchmark.

Directly benchmarks DriveSense-X's actual production tracker implementations on identical
detection streams across four canonical autonomous-driving perception failure regimes:
  1. ``partial_occlusion_conf_drop`` — confidence drops 0.85 -> 0.22 behind an occluder,
     isolating why two-stage low-confidence association (ByteTrack / DriveSense) beats
     single-threshold SORT.
  2. ``crossing_reentry_occlusion`` — targets cross behind an occluder and re-emerge,
     isolating why appearance ReID + ambiguity-selective scheduling cuts IDSW while
     encoding far fewer crops than always-on BoT-SORT.
  3. ``dashcam_ego_shake`` — abrupt ego-vehicle pitch/yaw pixel jitter (+/- 16 px),
     comparing uncompensated IoU against camera-motion-compensated (CMC) tracking.
  4. ``wet_road_glare_clutter`` — transient low-confidence false-positive bursts (0.14-0.36)
     testing whether two-stage new-track confirmation prevents false track spawning.

Computes exact per-frame Hungarian CLEAR MOTA, IDSW, Fragmentations, Identity F1 (IDF1),
appearance crop count, and CPU tracker runtime (ms/frame).
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import pairwise_iou
from .tracker import AdaptiveTracker, TrackerConfig
from .types import Box, Detection, Track


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _make_distinct_embeddings(n_ids: int, dim: int = 32, seed: int = 42) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Near-orthogonal unit identity prototypes
    mat = rng.normal(0.0, 1.0, size=(max(n_ids, 2), dim))
    q, _ = np.linalg.qr(mat.T)
    protos: dict[int, np.ndarray] = {}
    for i in range(n_ids):
        v = q[:, i % q.shape[1]] if i < q.shape[1] else rng.normal(0.0, 1.0, size=dim)
        protos[i + 1] = _unit_vec(v.astype(np.float32))
    return protos


def _generate_regime_sequence(
    regime: str,
    *,
    n_frames: int = 45,
    dt_s: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize ground-truth trajectories, noisy detections, and optional ego camera shift."""
    rng = np.random.default_rng(seed)
    n_targets = 6
    protos = _make_distinct_embeddings(n_targets, dim=32, seed=seed + 7)
    frames_gt: list[list[dict[str, Any]]] = []
    frames_det: list[list[Detection]] = []
    camera_shifts: list[tuple[float, float]] = []
    det_true_id_by_frame: list[list[int]] = []

    cam_offset_x = 0.0
    cam_offset_y = 0.0
    prev_cam_x = 0.0
    prev_cam_y = 0.0

    for f in range(n_frames):
        t = f * dt_s
        # Ego dashcam pitch/yaw shake in Regime C (true frame-to-frame delta shift)
        if regime == "dashcam_ego_shake" and (8 <= f <= 36):
            cam_offset_x = float(28.0 * np.sin(0.95 * f))
            cam_offset_y = float(18.0 * np.cos(0.75 * f))
        else:
            cam_offset_x, cam_offset_y = 0.0, 0.0
        camera_shifts.append((cam_offset_x - prev_cam_x, cam_offset_y - prev_cam_y))
        prev_cam_x, prev_cam_y = cam_offset_x, cam_offset_y

        gt_f: list[dict[str, Any]] = []
        det_f: list[Detection] = []
        det_ids_f: list[int] = []

        for tid in range(1, n_targets + 1):
            cls_id = 0 if tid <= 2 else 2  # 2 pedestrians + 4 cars
            w, h = (44.0, 96.0) if cls_id == 0 else (92.0, 62.0)

            if regime == "crossing_reentry_occlusion" and tid in (1, 2):
                # Two pedestrians meet at x=640 behind a 2-frame occluder (f=19..20) and reverse
                # inside the spatial proximity gate (d_iou < 0.45): pure IoU swaps IDs, while ReID preserves identity!
                if f <= 19:
                    cx = (590.6 + f * 2.6) if tid == 1 else (689.4 - f * 2.6)
                else:
                    df = f - 19
                    cx = (640.0 - df * 2.6) if tid == 1 else (640.0 + df * 2.6)
                cy = 430.0 if tid == 1 else 432.0
            else:
                base_x = 180.0 + (tid - 1) * 145.0
                vx = 11.0 if (tid % 2 == 1) else -9.5
                cx = base_x + vx * f
                cy = 340.0 + ((tid - 1) % 3) * 105.0

            # Apply camera offset to image coords
            cx_img = float(np.clip(cx + cam_offset_x, 40.0, 1220.0))
            cy_img = float(np.clip(cy + cam_offset_y, 60.0, 660.0))
            box: Box = (cx_img - 0.5 * w, cy_img - 0.5 * h, cx_img + 0.5 * w, cy_img + 0.5 * h)
            gt_f.append({"gt_id": tid, "class_id": cls_id, "bbox": box})

            # Detection visibility & confidence under each stress regime
            occluded_drop = False
            conf = 0.86 + float(rng.uniform(-0.06, 0.06))

            if regime == "partial_occlusion_conf_drop":
                # Targets 1, 3, 5 dip into low confidence [0.18, 0.30] for 15 frames while partially occluded
                if tid in (1, 3, 5) and (12 <= f <= 26):
                    conf = float(rng.uniform(0.19, 0.30))
            elif regime == "crossing_reentry_occlusion":
                # Both crossing pedestrians briefly occluded during frames 19..20 (0.4s) right at meeting point
                if tid in (1, 2) and (19 <= f <= 20):
                    occluded_drop = True
            elif regime == "dashcam_ego_shake":
                if f % 9 == 4 and tid == 3:
                    conf = 0.28

            if not occluded_drop:
                jit = rng.normal(0.0, 2.0, size=4)
                dbox: Box = (
                    float(box[0] + jit[0]),
                    float(box[1] + jit[1]),
                    float(box[2] + jit[2]),
                    float(box[3] + jit[3]),
                )
                det_f.append(Detection(bbox=dbox, confidence=float(np.clip(conf, 0.12, 0.98)), class_id=cls_id))
                det_ids_f.append(tid)

        # Regime D: Inject transient low-confidence glare false positives every frame
        if regime == "wet_road_glare_clutter":
            for _ in range(5):
                gx = float(rng.uniform(120.0, 1140.0))
                gy = float(rng.uniform(220.0, 620.0))
                gbox: Box = (gx - 35.0, gy - 28.0, gx + 35.0, gy + 28.0)
                det_f.append(Detection(bbox=gbox, confidence=float(rng.uniform(0.14, 0.38)), class_id=2))
                det_ids_f.append(-1)

        frames_gt.append(gt_f)
        frames_det.append(det_f)
        det_true_id_by_frame.append(det_ids_f)

    return {
        "regime": regime,
        "n_frames": n_frames,
        "dt_s": dt_s,
        "frames_gt": frames_gt,
        "frames_det": frames_det,
        "camera_shifts": camera_shifts,
        "det_true_id_by_frame": det_true_id_by_frame,
        "prototypes": protos,
    }


def _evaluate_tracks_clear_and_idf1(
    frames_gt: list[list[dict[str, Any]]],
    frames_pred: list[list[Track]],
    iou_thresh: float = 0.45,
) -> dict[str, Any]:
    """Compute exact CLEAR MOTA, IDSW, Fragmentation, and global Hungarian IDF1."""
    total_gt = 0
    tp = fp = fn = idsw = frag = 0
    last_gt_to_pred: dict[int, int] = {}
    was_tracked: dict[int, bool] = {}

    # Contingency counts for IDF1
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    pair_matches: dict[tuple[int, int], int] = defaultdict(int)

    for gt_f, pred_f in zip(frames_gt, frames_pred):
        total_gt += len(gt_f)
        for g in gt_f:
            gt_counts[int(g["gt_id"])] += 1
        for p in pred_f:
            pred_counts[int(p.track_id)] += 1

        if not gt_f:
            fp += len(pred_f)
            continue
        if not pred_f:
            fn += len(gt_f)
            for g in gt_f:
                was_tracked[int(g["gt_id"])] = False
            continue

        gt_boxes = [g["bbox"] for g in gt_f]
        pr_boxes = [p.bbox for p in pred_f]
        ious = pairwise_iou(gt_boxes, pr_boxes)
        # Same-class constraint
        for i, g in enumerate(gt_f):
            for j, p in enumerate(pred_f):
                if int(g["class_id"]) != int(p.class_id):
                    ious[i, j] = 0.0

        rows, cols = linear_sum_assignment(1.0 - ious)
        matched_gt = set()
        matched_pr = set()
        for r, c in zip(rows, cols):
            if float(ious[r, c]) >= iou_thresh:
                gid = int(gt_f[r]["gt_id"])
                pid = int(pred_f[c].track_id)
                matched_gt.add(r)
                matched_pr.add(c)
                tp += 1
                pair_matches[(gid, pid)] += 1
                if gid in last_gt_to_pred:
                    if last_gt_to_pred[gid] != pid:
                        idsw += 1
                    elif not was_tracked.get(gid, True):
                        frag += 1
                last_gt_to_pred[gid] = pid
                was_tracked[gid] = True

        for i, g in enumerate(gt_f):
            if i not in matched_gt:
                fn += 1
                was_tracked[int(g["gt_id"])] = False
        fp += len(pred_f) - len(matched_pr)

    # Exact global bipartite IDF1
    gt_ids = sorted(gt_counts.keys())
    pr_ids = sorted(pred_counts.keys())
    idtp = 0
    if gt_ids and pr_ids:
        mat = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float64)
        g_idx = {g: i for i, g in enumerate(gt_ids)}
        p_idx = {p: j for j, p in enumerate(pr_ids)}
        for (g, p), cnt in pair_matches.items():
            mat[g_idx[g], p_idx[p]] = float(cnt)
        rr, cc = linear_sum_assignment(-mat)
        idtp = int(sum(mat[r, c] for r, c in zip(rr, cc)))

    total_pred = sum(pred_counts.values())
    idf1 = (2.0 * idtp) / max(1, total_gt + total_pred)
    mota = 1.0 - (fn + fp + idsw) / max(1, total_gt)
    recall = tp / max(1, total_gt)
    precision = tp / max(1, tp + fp)
    return {
        "mota": round(float(mota), 4),
        "idf1": round(float(idf1), 4),
        "recall": round(float(recall), 4),
        "precision": round(float(precision), 4),
        "idsw": int(idsw),
        "frag": int(frag),
        "fp": int(fp),
        "fn": int(fn),
    }


def _build_encoder_callback(
    prototypes: dict[int, np.ndarray],
    seed: int,
):
    """Build deterministic box-matched identity appearance encoder + crop counter."""
    rng = np.random.default_rng(seed)
    state = {"crops": 0, "current_dets": [], "current_ids": []}

    def _encode(_frame: Any, boxes: Any) -> np.ndarray:
        box_list = [tuple(float(v) for v in b) for b in boxes]
        state["crops"] += len(box_list)
        if len(box_list) == 0:
            return np.zeros((0, 32), dtype=np.float32)
        det_boxes = [d.bbox for d in state["current_dets"]]
        ious = pairwise_iou(box_list, det_boxes) if det_boxes else np.zeros((len(box_list), 0))
        vecs = []
        for i in range(len(box_list)):
            if ious.shape[1] > 0:
                best_j = int(np.argmax(ious[i]))
                tid = state["current_ids"][best_j] if ious[i, best_j] > 0.3 else -1
            else:
                tid = -1
            base = prototypes.get(tid)
            if base is None:
                v = _unit_vec(rng.normal(0.0, 1.0, size=32).astype(np.float32))
            else:
                v = _unit_vec((base + rng.normal(0.0, 0.10, size=32)).astype(np.float32))
            vecs.append(v)
        return np.stack(vecs, axis=0)

    return _encode, state


def run_tracker_stress_ablation(
    *,
    n_frames: int = 45,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 5 classical trackers across all 4 autonomous-driving stress regimes."""
    regimes = (
        "partial_occlusion_conf_drop",
        "crossing_reentry_occlusion",
        "dashcam_ego_shake",
        "wet_road_glare_clutter",
    )

    def _make_trackers() -> dict[str, Any]:
        from ..baselines.native import NativeBoTSORT, NativeByteTrack, NativeOCSORT

        return {
            "single_thresh_sort": NativeByteTrack(
                track_high_thresh=0.50,
                track_low_thresh=0.50,
                new_track_thresh=0.50,
                match_thresh=0.80,
                max_lost_seconds=1.8,
            ),
            "native_bytetrack": NativeByteTrack(
                track_high_thresh=0.50,
                track_low_thresh=0.10,
                new_track_thresh=0.50,
                match_thresh=0.80,
                second_match_thresh=0.50,
                max_lost_seconds=1.8,
            ),
            "native_ocsort": NativeOCSORT(
                track_high_thresh=0.50,
                track_low_thresh=0.10,
                new_track_thresh=0.50,
                max_lost_seconds=1.8,
                use_byte=True,
            ),
            "native_botsort_full_reid": NativeBoTSORT(
                track_high_thresh=0.50,
                track_low_thresh=0.10,
                new_track_thresh=0.50,
                use_reid=True,
                max_lost_seconds=1.8,
            ),
            "drivesense_selective_ours": AdaptiveTracker(
                TrackerConfig(
                    scheduler="ambiguity",
                    max_features=8,
                    high_confidence=0.50,
                    low_confidence=0.10,
                    max_lost_seconds=1.8,
                )
            ),
        }

    frame_rng = np.random.default_rng(seed + 999)
    dummy_frame = frame_rng.integers(40, 220, size=(720, 1280, 3), dtype=np.uint8)
    results_by_regime: dict[str, list[dict[str, Any]]] = {}
    agg: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for reg_idx, regime in enumerate(regimes):
        seq = _generate_regime_sequence(regime, n_frames=n_frames, seed=seed + reg_idx * 17)
        trackers = _make_trackers()
        rows: list[dict[str, Any]] = []

        for tname, tracker in trackers.items():
            enc_cb, enc_state = _build_encoder_callback(seq["prototypes"], seed=seed + 101)
            preds_all: list[list[Track]] = []
            t0 = time.perf_counter()
            for f in range(seq["n_frames"]):
                t_sec = f * seq["dt_s"]
                dets = seq["frames_det"][f]
                enc_state["current_dets"] = dets
                enc_state["current_ids"] = seq["det_true_id_by_frame"][f]
                # Apply CMC shift for DriveSense & BoT-SORT in ego-shake regime; none for basic SORT
                shift = seq["camera_shifts"][f] if (
                    regime == "dashcam_ego_shake" and tname in ("native_botsort_full_reid", "drivesense_selective_ours")
                ) else None
                trks = tracker.update(dets, t_sec, dummy_frame, enc_cb, camera_shift=shift)
                preds_all.append(trks)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ev = _evaluate_tracks_clear_and_idf1(seq["frames_gt"], preds_all)
            row = {
                "tracker": tname,
                "regime": regime,
                **ev,
                "encoded_crops": int(enc_state["crops"]),
                "mean_track_ms": round(elapsed_ms / max(1, seq["n_frames"]), 3),
            }
            rows.append(row)
            agg[tname].append(row)
        results_by_regime[regime] = rows

    # Overall average across all 4 stress regimes
    overall_summary: list[dict[str, Any]] = []
    for tname, rows in agg.items():
        overall_summary.append(
            {
                "tracker": tname,
                "mean_mota": round(float(np.mean([r["mota"] for r in rows])), 4),
                "mean_idf1": round(float(np.mean([r["idf1"] for r in rows])), 4),
                "total_idsw": int(sum(r["idsw"] for r in rows)),
                "total_fp": int(sum(r["fp"] for r in rows)),
                "total_encoded_crops": int(sum(r["encoded_crops"] for r in rows)),
                "mean_track_ms": round(float(np.mean([r["mean_track_ms"] for r in rows])), 3),
            }
        )

    by_t = {r["tracker"]: r for r in overall_summary}
    crop_saving_vs_botsort = (
        (1.0 - by_t["drivesense_selective_ours"]["total_encoded_crops"]
         / max(1, by_t["native_botsort_full_reid"]["total_encoded_crops"])) * 100.0
    )

    return {
        "protocol": "drivesense-tracker-stress-ablation-v1",
        "regimes": list(regimes),
        "n_frames_per_regime": n_frames,
        "by_regime": results_by_regime,
        "overall_summary": overall_summary,
        "key_takeaways": {
            "drivesense_crop_saving_vs_botsort_pct": round(float(crop_saving_vs_botsort), 2),
            "bytetrack_conf_drop_mota_gain_vs_sort": round(
                next(r["mota"] for r in results_by_regime["partial_occlusion_conf_drop"] if r["tracker"] == "native_bytetrack")
                - next(r["mota"] for r in results_by_regime["partial_occlusion_conf_drop"] if r["tracker"] == "single_thresh_sort"),
                4,
            ),
            "glare_clutter_drivesense_fp": next(
                r["fp"] for r in results_by_regime["wet_road_glare_clutter"] if r["tracker"] == "drivesense_selective_ours"
            ),
        },
    }
