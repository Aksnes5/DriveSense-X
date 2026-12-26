"""End-to-end multi-tracker comparison bridging MOT quality to downstream ITS fidelity.

Runs DriveSense-X's real tracker implementations side-by-side on identical camera-plane
detection streams (with realistic low-confidence occlusion drops, crossing VRUs, hard
braking, and false positives):
  1. AdaptiveTracker (no-appearance / motion-IoU baseline)
  2. AdaptiveTracker (selective ambiguity + closed-loop VFF-RLS+PI deadline controller)
  3. NativeByteTrack (two-stage high/low-confidence Kalman association)
  4. NativeOCSORT (observation-centric momentum + virtual trajectory recovery)
  5. NativeBoTSORT (camera-compensated Kalman + full-crop ReID)

Measures BOTH MOT accuracy (MOTA, IDF1, IDSW, Fragmentations, encoded crops) AND
downstream transportation fidelity (Edie macroscopic flow/speed bias, virtual loop
count inflation from ID switches, anomaly recall, and real-track IMM forecast ADE/NLL).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from math import hypot
from pathlib import Path
from typing import Any

import numpy as np

from ..baselines.native import create_native_baseline
from ..datasets.common import json_line
from ..forecasting_prob import IMMForecaster, evaluate_probabilistic_forecaster
from ..smart_transport.traffic_flow import (
    BirdEyeProjector,
    TrajectorySample,
    edie_traffic_state,
    summarize_perception_bias,
)
from ..tracking.association import assign, pairwise_iou
from ..tracking.deadline_controller import AdaptiveDeadlineController, DeadlineControllerConfig
from ..tracking.tracker import AdaptiveTracker, TrackerConfig
from ..tracking.types import Box, Detection, unit_embedding
from .road_intelligence import (
    DEFAULT_ROAD_ZONES,
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
)


def _ground_to_bbox(
    proj: BirdEyeProjector,
    x_m: float,
    y_m: float,
    width_m: float,
    height_m: float,
) -> Box | None:
    """Exact analytical inverse of pinhole BirdEyeProjector from road (x_m, y_m) to bbox (xyxy)."""
    if x_m <= 2.5 or x_m > proj.max_range_m:
        return None
    cos_p, sin_p = float(np.cos(proj.pitch_rad)), float(np.sin(proj.pitch_rad))
    denom = x_m * cos_p + proj.camera_height_m * sin_p
    if denom <= 1e-6:
        return None
    ray_y = (proj.camera_height_m * cos_p - x_m * sin_p) / denom
    down_comp = ray_y * cos_p + sin_p
    if down_comp <= 1e-4:
        return None
    depth_z = proj.camera_height_m / down_comp
    ray_x = y_m / depth_z
    u_ctr = proj.cx + proj.focal_px * ray_x
    v_bot = proj.cy + proj.focal_px * ray_y
    w_px = max(12.0, (width_m * proj.focal_px) / depth_z)
    h_px = max(18.0, (height_m * proj.focal_px) / depth_z)
    x1 = u_ctr - 0.5 * w_px
    x2 = u_ctr + 0.5 * w_px
    y2 = v_bot
    y1 = v_bot - h_px
    if x2 <= 4.0 or x1 >= proj.image_width - 4.0 or y2 <= proj.cy * 0.6 or y1 >= proj.image_height - 4.0:
        return None
    return (
        float(np.clip(x1, 0.0, proj.image_width - 1.0)),
        float(np.clip(y1, 0.0, proj.image_height - 1.0)),
        float(np.clip(x2, 1.0, float(proj.image_width))),
        float(np.clip(y2, 1.0, float(proj.image_height))),
    )


def _gt_embedding(gt_id: int, dim: int = 64) -> np.ndarray:
    rng = np.random.default_rng(7919 + int(gt_id) * 97)
    return unit_embedding(rng.normal(0.0, 1.0, size=dim).astype(np.float32))


def generate_corridor_camera_benchmark(
    *,
    n_frames: int = 80,
    fps: float = 5.0,
    seed: int = 19,
) -> dict[str, Any]:
    """Synthesize a realistic multi-class urban arterial video stream with ground truth & noisy detections.

    Includes:
      - 6 vehicles in adjacent lanes (including 1 hard-braking vehicle and 1 slow heavy bus)
      - 3 pedestrians crossing / walking near the corridor (triggering VRU near-miss conflict)
      - Real box-overlap occlusions where occluded targets either drop briefly or emit low-score (0.20–0.36) boxes
      - Realistic detection jitter and occasional false-positive clutter boxes
    """
    rng = np.random.default_rng(seed)
    proj = BirdEyeProjector()
    dt = 1.0 / fps

    # Physical actor definitions: (gt_id, class_id, w_m, h_m, state_fn(t) -> (x_m, y_m))
    # BDD classes: 0=pedestrian, 2=car, 3=truck, 4=bus
    def _car_hard_brake(t: float) -> tuple[float, float]:
        # Cruises at 8.5 m/s, then slams brakes at t=5.0s (-4.6 m/s^2) down to stopped
        if t < 5.0:
            return 10.0 + 6.0 * t, -1.8
        tb = t - 5.0
        v0, dec = 6.0, -4.6
        t_stop = -v0 / dec
        if tb <= t_stop:
            return 40.0 + v0 * tb + 0.5 * dec * (tb ** 2), -1.8
        return 40.0 + v0 * t_stop + 0.5 * dec * (t_stop ** 2), -1.8

    actors: list[tuple[int, int, float, float, Any]] = [
        (1, 2, 1.85, 1.50, lambda t: (9.0 + 2.8 * t, 1.9)),                       # steady car lane +1
        (2, 2, 1.85, 1.50, _car_hard_brake),                                       # hard-braking + stopped car
        (3, 4, 2.55, 3.10, lambda t: (14.0 + 1.4 * t, -0.1)),                     # large bus creating occlusions
        (4, 2, 1.90, 1.55, lambda t: (22.0 + 1.55 * t, -0.3 + 0.35 * np.sin(0.5 * t))),  # car behind bus
        (5, 2, 1.85, 1.50, lambda t: (54.0 - 2.3 * t, -4.2)),                     # oncoming vehicle
        (6, 3, 2.30, 2.60, lambda t: (12.0 + 2.1 * t, 4.4)),                      # truck outer lane
        (7, 0, 0.65, 1.72, lambda t: (17.5 + 0.15 * t, -5.8 + 0.95 * t)),         # crossing pedestrian #1 (conflict!)
        (8, 0, 0.65, 1.70, lambda t: (24.0 + 0.10 * t, 5.2 - 0.72 * t)),          # crossing pedestrian #2
        (9, 0, 0.65, 1.68, lambda t: (19.0 + 0.08 * t, -0.8 + 0.50 * np.sin(0.45 * t))),  # occluded near bus
    ]

    frames: list[dict[str, Any]] = []
    for f_idx in range(n_frames):
        t = f_idx * dt
        gt_objs: list[dict[str, Any]] = []
        for gid, cid, w_m, h_m, fn in actors:
            x_m, y_m = fn(t)
            bbox = _ground_to_bbox(proj, x_m, y_m, w_m, h_m)
            if bbox is None:
                continue
            gt_objs.append({
                "gt_id": gid,
                "class_id": cid,
                "x_m": float(x_m),
                "y_m": float(y_m),
                "bbox": bbox,
                "embedding": _gt_embedding(gid),
            })

        # Determine partial/full pixel occlusion by closer (smaller x_m) objects
        detections: list[Detection] = []
        det_gt_map: list[int | None] = []
        for obj in gt_objs:
            box = obj["bbox"]
            occluded_ratio = 0.0
            for other in gt_objs:
                if other["gt_id"] == obj["gt_id"] or other["x_m"] >= obj["x_m"] - 0.5:
                    continue
                ov = float(pairwise_iou([box], [other["bbox"]])[0, 0])
                occluded_ratio = max(occluded_ratio, ov)

            # Heavy overlap or stochastic detector dropout
            if occluded_ratio > 0.38:
                # 55% complete miss, 45% degraded low-confidence detection (tests ByteTrack/OC-SORT/Adaptive!)
                if rng.random() < 0.55:
                    continue
                conf = float(rng.uniform(0.18, 0.36))
                jit = 5.5
            elif rng.random() < 0.04:
                continue
            else:
                conf = float(rng.uniform(0.62, 0.94))
                jit = 2.0

            noisy_box = (
                float(np.clip(box[0] + rng.normal(0.0, jit), 0.0, proj.image_width - 4.0)),
                float(np.clip(box[1] + rng.normal(0.0, jit), 0.0, proj.image_height - 4.0)),
                float(np.clip(box[2] + rng.normal(0.0, jit), 4.0, float(proj.image_width))),
                float(np.clip(box[3] + rng.normal(0.0, jit), 4.0, float(proj.image_height))),
            )
            if noisy_box[2] <= noisy_box[0] + 4.0 or noisy_box[3] <= noisy_box[1] + 4.0:
                continue
            detections.append(Detection(bbox=noisy_box, confidence=conf, class_id=obj["class_id"]))
            det_gt_map.append(obj["gt_id"])

        # Occasional low-to-medium false positive clutter
        if rng.random() < 0.22:
            u = float(rng.uniform(120.0, 1140.0))
            v = float(rng.uniform(410.0, 620.0))
            detections.append(Detection(bbox=(u - 22.0, v - 45.0, u + 22.0, v), confidence=float(rng.uniform(0.16, 0.42)), class_id=2))
            det_gt_map.append(None)

        frames.append({
            "index": f_idx,
            "timestamp": round(t, 4),
            "gt": gt_objs,
            "detections": detections,
            "det_gt_map": det_gt_map,
        })

    return {
        "protocol": "drivesense-corridor-camera-benchmark-v1",
        "fps": fps,
        "n_frames": n_frames,
        "seed": seed,
        "projector": proj,
        "frames": frames,
    }


def _evaluate_tracker_stream(
    name: str,
    frames: list[dict[str, Any]],
    proj: BirdEyeProjector,
    track_history_per_frame: list[list[dict[str, Any]]],
    *,
    encoded_crops: int,
    gt_edie: dict[str, Any],
    gt_zone_vehicles: dict[str, int],
    deadline_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact image-plane MOT metrics + downstream ITS + IMM forecasting metrics."""
    total_gt = tp = fp = fn = idsw = frags = 0
    last_gt_to_tid: dict[int, int] = {}
    gt_was_tracked: dict[int, bool] = {}
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)

    obs_samples: list[TrajectorySample] = []
    smoother = GroundTrackSmoother()
    sensors = VirtualTrafficSensorArray(DEFAULT_ROAD_ZONES)
    anomalies = TrafficAnomalyMonitor()
    trajs: dict[int, list[tuple[float, tuple[float, float]]]] = defaultdict(list)

    for f_data, pred_tracks in zip(frames, track_history_per_frame):
        t = float(f_data["timestamp"])
        gts = f_data["gt"]
        total_gt += len(gts)
        for g in gts:
            gt_counts[g["gt_id"]] += 1

        # Project tracks through range-aware 2D ground Kalman smoother for downstream ITS
        proj_objs = []
        for tr in pred_tracks:
            tid = int(tr["track_id"])
            pred_counts[tid] += 1
            pt = proj.project_bbox_footpoint(tr["bbox"])
            if pt is not None:
                sx, sy, svx, svy = smoother.update(tid, t, pt[0], pt[1])
                obs_samples.append(TrajectorySample(tid, int(tr["class_id"]), t, sx, sy))
                proj_objs.append({
                    "track_id": tid, "class_id": int(tr["class_id"]),
                    "x_m": sx, "y_m": sy, "speed_mps": hypot(svx, svy),
                })
                trajs[tid].append((t, (sx, sy)))
        sensors.update(t, proj_objs, sequence="corridor_01")
        anomalies.update("corridor_01", t, proj_objs)

        # Hungarian IoU >= 0.5 same-class matching
        if gts and pred_tracks:
            ious = pairwise_iou([g["bbox"] for g in gts], [tr["bbox"] for tr in pred_tracks])
            cost = np.where(
                (np.array([g["class_id"] for g in gts])[:, None] == np.array([tr["class_id"] for tr in pred_tracks])[None, :])
                & (ious >= 0.45),
                1.0 - ious,
                np.inf,
            )
            matches = assign(cost, 0.55)
        else:
            matches = []

        matched_gt = {r: c for r, c in matches}
        tp += len(matches)
        fp += len(pred_tracks) - len(matches)
        fn += len(gts) - len(matches)

        for r, g in enumerate(gts):
            gid = g["gt_id"]
            if r in matched_gt:
                tid = int(pred_tracks[matched_gt[r]]["track_id"])
                pair_counts[(gid, tid)] += 1
                prev_tid = last_gt_to_tid.get(gid)
                if prev_tid is not None and prev_tid != tid:
                    idsw += 1
                if gid in gt_was_tracked and not gt_was_tracked[gid]:
                    frags += 1
                last_gt_to_tid[gid] = tid
                gt_was_tracked[gid] = True
            else:
                if gid in gt_was_tracked:
                    gt_was_tracked[gid] = False

    # Global optimal ID matching for exact IDF1
    gt_ids = sorted(gt_counts)
    pred_ids = sorted(pred_counts)
    if gt_ids and pred_ids:
        id_cost = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
        for ri, gid in enumerate(gt_ids):
            for ci, tid in enumerate(pred_ids):
                id_cost[ri, ci] = -float(pair_counts.get((gid, tid), 0))
        from scipy.optimize import linear_sum_assignment

        r_ind, c_ind = linear_sum_assignment(id_cost)
        idtp = int(sum(-id_cost[r, c] for r, c in zip(r_ind, c_ind)))
    else:
        idtp = 0
    total_pred = sum(pred_counts.values())
    idf1 = (2.0 * idtp) / max(1, total_gt + total_pred)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, total_gt)
    mota = 1.0 - (fn + fp + idsw) / max(1, total_gt)

    t_end = float(frames[-1]["timestamp"]) + 0.2
    obs_edie = edie_traffic_state(obs_samples, x_min_m=5.0, x_max_m=55.0, t_min_s=0.0, t_max_s=t_end)
    bias = summarize_perception_bias(gt_edie, obs_edie)
    sensor_sum = sensors.summary()
    anom_sum = anomalies.summary()

    # Virtual sensor vehicle count error vs GT across monitoring zones
    zone_err = float(np.mean([
        abs(sensor_sum[z]["unique_vehicles"] - gt_zone_vehicles[z])
        for z in gt_zone_vehicles
    ]))

    # Real-track IMM probabilistic forecasting backtest on tracker's own output tracks
    imm = IMMForecaster(meas_noise_std=0.35)
    fcs, gts_xy = [], []
    for pts in trajs.values():
        if len(pts) < 10:
            continue
        for start in range(0, len(pts) - 9, 4):
            win = pts[start : start + 10]
            ts = np.array([p[0] for p in win], dtype=np.float64)
            dts = np.diff(ts)
            if np.any(dts <= 1e-4) or np.max(dts) > 0.5:
                continue
            xy = np.array([p[1] for p in win], dtype=np.float64)
            fcs.append(imm.forecast(ts[:5], xy[:5], horizon=5, dt_s=float(np.median(dts))))
            gts_xy.append(xy[5:])
    imm_eval = (
        evaluate_probabilistic_forecaster(fcs, gts_xy, coverage_level=0.90)
        if fcs else {"ADE_m": 0.0, "FDE_m": 0.0, "gaussian_nll": 0.0, "empirical_coverage": 0.0, "samples": 0}
    )

    return {
        "tracker": name,
        "mota": round(mota, 4),
        "idf1": round(idf1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "id_switches": int(idsw),
        "fragmentations": int(frags),
        "encoded_crops": int(encoded_crops),
        "crops_per_frame": round(encoded_crops / max(1, len(frames)), 2),
        "edie_flow_rel_error": round(float(bias["flow_rel_error"]), 4),
        "edie_speed_rel_error": round(float(bias["speed_rel_error"]), 4),
        "edie_density_rel_error": round(float(bias["density_rel_error"]), 4),
        "virtual_zone_count_mae": round(zone_err, 3),
        "anomalies_detected": anom_sum["counts_by_kind"],
        "hard_brake_detected": anom_sum["counts_by_kind"].get("SUDDEN_HARD_BRAKING", 0) > 0,
        "vru_conflict_detected": anom_sum["counts_by_kind"].get("VRU_NEAR_MISS_CONFLICT", 0) > 0,
        "imm_ade_m": round(float(imm_eval.get("ADE_m", 0.0)), 4),
        "imm_fde_m": round(float(imm_eval.get("FDE_m", 0.0)), 4),
        "imm_nll": round(float(imm_eval.get("gaussian_nll", 0.0)), 4),
        "imm_coverage_90": round(float(imm_eval.get("empirical_coverage", 0.0)), 4),
        "imm_samples": int(imm_eval.get("samples", 0)),
        "deadline_controller": deadline_summary,
    }


def run_multi_tracker_corridor_comparison(
    *,
    n_frames: int = 80,
    fps: float = 5.0,
    seed: int = 19,
    export_tracks_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run 5 real DriveSense-X trackers side-by-side and compare MOT + downstream ITS metrics."""
    bench = generate_corridor_camera_benchmark(n_frames=n_frames, fps=fps, seed=seed)
    proj: BirdEyeProjector = bench["projector"]
    frames = bench["frames"]
    t_end = float(frames[-1]["timestamp"]) + 1.0 / fps

    # Ground-truth Edie + Virtual Zone references
    gt_samples: list[TrajectorySample] = []
    gt_sensors = VirtualTrafficSensorArray(DEFAULT_ROAD_ZONES)
    for f in frames:
        t = float(f["timestamp"])
        objs = []
        for g in f["gt"]:
            gt_samples.append(TrajectorySample(g["gt_id"], g["class_id"], t, g["x_m"], g["y_m"]))
            objs.append({"track_id": g["gt_id"], "class_id": g["class_id"], "x_m": g["x_m"], "y_m": g["y_m"]})
        gt_sensors.update(t, objs, sequence="corridor_01")
    gt_edie = edie_traffic_state(gt_samples, x_min_m=5.0, x_max_m=55.0, t_min_s=0.0, t_max_s=t_end)
    gt_zone_summary = gt_sensors.summary()
    gt_zone_vehicles = {z: int(st["unique_vehicles"]) for z, st in gt_zone_summary.items()}

    dummy_image = np.zeros((proj.image_height, proj.image_width, 3), dtype=np.uint8)

    tracker_specs: list[tuple[str, Any, bool, bool]] = [
        ("adaptive_no_appearance", AdaptiveTracker(TrackerConfig(high_confidence=0.45, low_confidence=0.15, confirm_hits=2, max_lost_seconds=2.4)), False, False),
        ("adaptive_selective_vff_rls", AdaptiveTracker(TrackerConfig(high_confidence=0.45, low_confidence=0.15, confirm_hits=2, max_lost_seconds=2.4, scheduler="ambiguity")), True, True),
        ("native_bytetrack", create_native_baseline("native_bytetrack", {"track_high_thresh": 0.45, "track_low_thresh": 0.15, "new_track_thresh": 0.45, "min_hits": 2, "max_lost_seconds": 2.4}), False, False),
        ("native_ocsort", create_native_baseline("native_ocsort", {"track_high_thresh": 0.45, "track_low_thresh": 0.15, "new_track_thresh": 0.45, "min_hits": 2, "max_lost_seconds": 2.4}), False, False),
        ("native_botsort", create_native_baseline("native_botsort", {"track_high_thresh": 0.45, "track_low_thresh": 0.15, "new_track_thresh": 0.45, "min_hits": 2, "max_lost_seconds": 2.4}), True, False),
    ]

    comparisons = []
    exported_rows: list[dict[str, Any]] = []

    for name, tracker, use_encoder, use_dl_ctrl in tracker_specs:
        enc_rng = np.random.default_rng(seed + 503)
        crops_encoded = 0
        dl_ctrl = AdaptiveDeadlineController(DeadlineControllerConfig(
            target_deadline_ms=33.3, target_miss_rate=0.04, max_crops=16, init_fixed_ms=11.0, init_per_crop_ms=3.1,
        )) if use_dl_ctrl else None

        frame_outputs: list[list[dict[str, Any]]] = []
        for f in frames:
            gt_list = f["gt"]
            crops_before = crops_encoded

            def _encoder(_rgb: np.ndarray, boxes: list[Box]) -> np.ndarray:
                nonlocal crops_encoded
                crops_encoded += len(boxes)
                embs = []
                for b in boxes:
                    # Match box to closest GT object by IoU to produce physically consistent appearance embeddings
                    best_emb = None
                    best_iou = 0.25
                    for g in gt_list:
                        ov = float(pairwise_iou([b], [g["bbox"]])[0, 0])
                        if ov > best_iou:
                            best_iou = ov
                            best_emb = g["embedding"]
                    if best_emb is None:
                        embs.append(unit_embedding(enc_rng.normal(0.0, 1.0, size=64).astype(np.float32)))
                    else:
                        embs.append(unit_embedding(best_emb + enc_rng.normal(0.0, 0.12, size=64).astype(np.float32)))
                return np.stack(embs, axis=0) if embs else np.zeros((0, 64), dtype=np.float32)

            enc_cb = _encoder if use_encoder else None
            if dl_ctrl is not None:
                cap = dl_ctrl.recommend_crop_cap()
                tracks = tracker.update(f["detections"], f["timestamp"], dummy_image, enc_cb, feature_budget=cap)
                # Realistic simulated hardware timing (with thermal bump after frame 45)
                executed = crops_encoded - crops_before
                sim_lat = 10.5 + (7.5 if f["index"] >= 45 else 0.0) + 3.1 * executed + float(enc_rng.normal(0.0, 0.7))
                dl_ctrl.observe(executed_crops=executed, total_frame_ms=max(2.0, sim_lat), detect_ms=10.0)
            else:
                tracks = tracker.update(f["detections"], f["timestamp"], dummy_image, enc_cb)

            rows = [
                {
                    "track_id": int(tr.track_id),
                    "class_id": int(tr.class_id),
                    "bbox": [round(float(v), 2) for v in tr.bbox],
                    "confidence": round(float(tr.confidence), 4),
                }
                for tr in tracks
            ]
            frame_outputs.append(rows)
            if name == "adaptive_selective_vff_rls" and export_tracks_jsonl is not None:
                executed = crops_encoded - crops_before
                exported_rows.append({
                    "frame": {"sequence": "corridor_01", "index": f["index"], "time_seconds": f["timestamp"]},
                    "tracks": rows,
                    "compute_ms": round(10.5 + 3.1 * executed, 2),
                    "appearance_work": {"encoded_crops": executed, "eligible_crops": len(f["detections"])},
                })

        comparisons.append(_evaluate_tracker_stream(
            name,
            frames,
            proj,
            frame_outputs,
            encoded_crops=crops_encoded,
            gt_edie=gt_edie,
            gt_zone_vehicles=gt_zone_vehicles,
            deadline_summary=dl_ctrl.summary() if dl_ctrl is not None else None,
        ))

    if export_tracks_jsonl is not None:
        out = Path(export_tracks_jsonl).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            fh.write(json_line({"type": "tracks", "version": 1, "manifest": {"source": "corridor_camera_benchmark", "seed": seed}}) + "\n")
            for row in exported_rows:
                fh.write(json_line(row) + "\n")

    return {
        "protocol": "drivesense-multi-tracker-corridor-comparison-v1",
        "n_frames": n_frames,
        "fps": fps,
        "seed": seed,
        "ground_truth_edie": asdict(gt_edie),
        "ground_truth_zone_vehicles": gt_zone_vehicles,
        "trackers": comparisons,
    }
