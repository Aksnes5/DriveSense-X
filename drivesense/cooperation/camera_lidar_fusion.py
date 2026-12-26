"""Classical 3D Camera-LiDAR Sensor Fusion & Extrinsic Misalignment Sensitivity Benchmark.

Couples DriveSense-X's 3D spinning-LiDAR detection pipeline (sloped RANSAC + KD-Tree DBSCAN +
L-Shape OBB) with 2D pinhole camera object detections via calibrated 6-DoF ``SE(3)`` extrinsics:
  1. Projects 3D LiDAR OBB 8-corners into the 2D image plane via ``u = K (R X_lidar + t)``.
  2. Solves Hungarian 2D IoU association between 2D camera semantic detections and projected
     3D LiDAR boxes (frustum / late fusion).
  3. Quantifies range-stratified (0-20 m, 20-35 m, 35-55 m) 3-way ablation:
     - **Camera-Only Monocular BEV** (good class semantics, quadratic depth error ``err ~ z^2``)
     - **LiDAR-Only 3D L-Shape** (accurate 3D metric depth, weak fine semantics & sparse far VRUs)
     - **Calibrated Camera-LiDAR Fusion (Ours)** (centimeter 3D depth + high semantic accuracy + far recall)
  4. Runs an extrinsic decalibration sensitivity sweep (0 deg .. 4 deg mechanical drift) showing
     exact 2D-3D fusion match degradation and recovery via ``solve_extrinsic_se3_gnc``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..tracking.association import pairwise_iou
from .lidar_3d_detection import (
    Box3D,
    dbscan_3d_kdtree,
    fit_lshape_obb_3d,
    ransac_ground_plane,
    simulate_spinning_lidar_scene,
)
from .lidar_camera_extrinsic_calib import PinholeIntrinsics, so3_exp, solve_extrinsic_se3_gnc


# Standard LiDAR (x=forward, y=left, z=up) -> Camera optical (x=right, y=down, z=forward)
R_CAM_FROM_LIDAR_NOMINAL = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
T_CAM_FROM_LIDAR_NOMINAL = np.array([0.0, 0.35, -0.45], dtype=np.float64)


@dataclass(frozen=True)
class CameraDetection2D:
    det_id: int
    label: str
    bbox_uv: tuple[float, float, float, float]
    confidence: float
    gt_index: int = -1


def box3d_corners(box: Box3D) -> np.ndarray:
    """Return the (8, 3) world/LiDAR corners of an oriented 3D bounding box."""
    hl, hw, hh = 0.5 * box.length, 0.5 * box.width, 0.5 * box.height
    local = np.array(
        [
            [hl, hw, -hh], [hl, -hw, -hh], [-hl, -hw, -hh], [-hl, hw, -hh],
            [hl, hw, hh], [hl, -hw, hh], [-hl, -hw, hh], [-hl, hw, hh],
        ],
        dtype=np.float64,
    )
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return local @ Rz.T + np.array([box.cx, box.cy, box.cz], dtype=np.float64)


def project_box3d_to_image(
    box: Box3D,
    R: np.ndarray,
    t: np.ndarray,
    intr: PinholeIntrinsics,
) -> dict[str, Any] | None:
    """Project a 3D OBB onto the 2D image plane and return its tight clipped 2D bbox + 8 corners."""
    corners_3d = box3d_corners(box)
    pts_cam = corners_3d @ R.T + t[None, :]
    if float(np.min(pts_cam[:, 2])) <= 0.5:
        return None
    u = intr.fx * (pts_cam[:, 0] / pts_cam[:, 2]) + intr.cx
    v = intr.fy * (pts_cam[:, 1] / pts_cam[:, 2]) + intr.cy
    u1, u2 = float(np.min(u)), float(np.max(u))
    v1, v2 = float(np.min(v)), float(np.max(v))
    # Reject boxes completely outside camera field of view
    if u2 < 0.0 or u1 > intr.width or v2 < 0.0 or v1 > intr.height:
        return None
    u1c = float(np.clip(u1, 0.0, intr.width - 1.0))
    v1c = float(np.clip(v1, 0.0, intr.height - 1.0))
    u2c = float(np.clip(u2, 0.0, intr.width - 1.0))
    v2c = float(np.clip(v2, 0.0, intr.height - 1.0))
    if (u2c - u1c) < 4.0 or (v2c - v1c) < 4.0:
        return None
    return {
        "bbox_uv": (u1c, v1c, u2c, v2c),
        "corners_uv": [[round(float(ui), 1), round(float(vi), 1)] for ui, vi in zip(u, v)],
        "depth_m": float(np.mean(pts_cam[:, 2])),
    }


def monocular_footpoint_to_lidar_xy(
    bbox_uv: tuple[float, float, float, float],
    R: np.ndarray,
    t: np.ndarray,
    intr: PinholeIntrinsics,
    sensor_height_m: float = 1.75,
) -> tuple[float, float] | None:
    """Back-project a 2D box bottom-center ray to the flat ground plane ``z_lidar = -sensor_height_m``."""
    u_mid = 0.5 * (bbox_uv[0] + bbox_uv[2])
    v_bot = bbox_uv[3]
    ray_cam = np.array([(u_mid - intr.cx) / intr.fx, (v_bot - intr.cy) / intr.fy, 1.0], dtype=np.float64)
    # Camera origin in LiDAR frame: O_l = -R^T t; ray direction in LiDAR frame: d_l = R^T ray_cam
    cam_origin_l = -R.T @ t
    ray_l = R.T @ ray_cam
    if abs(float(ray_l[2])) < 1e-6:
        return None
    z_ground = -float(sensor_height_m)
    lam = (z_ground - float(cam_origin_l[2])) / float(ray_l[2])
    if lam <= 0.5 or lam > 90.0:
        return None
    p_l = cam_origin_l + lam * ray_l
    return float(p_l[0]), float(p_l[1])


def fuse_camera_2d_and_lidar_3d(
    cam_dets: list[CameraDetection2D],
    lidar_boxes: list[Box3D],
    R: np.ndarray,
    t: np.ndarray,
    intr: PinholeIntrinsics,
    *,
    iou_gate: float = 0.20,
    sensor_height_m: float = 1.75,
) -> dict[str, Any]:
    """Perform Hungarian 2D-3D frustum fusion between 2D camera boxes and projected 3D LiDAR OBBs."""
    proj_entries: list[tuple[int, Box3D, dict[str, Any]]] = []
    for li, b in enumerate(lidar_boxes):
        proj = project_box3d_to_image(b, R, t, intr)
        if proj is not None:
            proj_entries.append((li, b, proj))

    fused_objects: list[dict[str, Any]] = []
    matched_cam: set[int] = set()
    matched_lidar: set[int] = set()

    if cam_dets and proj_entries:
        cam_boxes = [d.bbox_uv for d in cam_dets]
        proj_boxes = [pe[2]["bbox_uv"] for pe in proj_entries]
        ious = pairwise_iou(cam_boxes, proj_boxes)
        rows, cols = linear_sum_assignment(1.0 - ious)
        for r, c in zip(rows, cols):
            iou_val = float(ious[r, c])
            if iou_val >= iou_gate:
                matched_cam.add(r)
                matched_lidar.add(c)
                cd = cam_dets[r]
                _, lb, proj = proj_entries[c]
                fused_objects.append(
                    {
                        "source": "camera+lidar_fused",
                        "label": cd.label,  # inherit fine semantic class from camera
                        "confidence": round(min(0.99, 0.65 * cd.confidence + 0.35 * lb.score), 3),
                        "cx": round(lb.cx, 3),
                        "cy": round(lb.cy, 3),
                        "cz": round(lb.cz, 3),
                        "length": round(lb.length, 3),
                        "width": round(lb.width, 3),
                        "height": round(lb.height, 3),
                        "yaw": round(lb.yaw, 4),
                        "match_2d_iou": round(iou_val, 3),
                        "bbox_uv": [round(v, 1) for v in cd.bbox_uv],
                        "proj_uv": [round(v, 1) for v in proj["bbox_uv"]],
                        "depth_std_m": 0.15,
                    }
                )

    # Preserve unmatched distant/sparse camera detections with explicit monocular depth uncertainty
    for r, cd in enumerate(cam_dets):
        if r in matched_cam:
            continue
        xy = monocular_footpoint_to_lidar_xy(cd.bbox_uv, R, t, intr, sensor_height_m=sensor_height_m)
        if xy is None:
            continue
        rng_m = math.hypot(xy[0], xy[1])
        fused_objects.append(
            {
                "source": "camera_only_fallback",
                "label": cd.label,
                "confidence": round(cd.confidence * 0.85, 3),
                "cx": round(xy[0], 3),
                "cy": round(xy[1], 3),
                "cz": round(-sensor_height_m + 0.85, 3),
                "length": 1.0 if cd.label in ("pedestrian", "cyclist") else 4.5,
                "width": 0.8 if cd.label in ("pedestrian", "cyclist") else 1.9,
                "height": 1.7 if cd.label in ("pedestrian", "cyclist") else 1.55,
                "yaw": 0.0,
                "match_2d_iou": 0.0,
                "bbox_uv": [round(v, 1) for v in cd.bbox_uv],
                "proj_uv": None,
                "depth_std_m": round(max(0.6, 0.003 * rng_m * rng_m), 2),
            }
        )

    # Preserve unmatched nearby LiDAR clusters (e.g. camera glare / dark shadows)
    for c, (_, lb, proj) in enumerate(proj_entries):
        if c in matched_lidar:
            continue
        coarse_cls = "pedestrian" if lb.label == "vru" else "car"
        fused_objects.append(
            {
                "source": "lidar_only_fallback",
                "label": coarse_cls,
                "confidence": round(lb.score * 0.80, 3),
                "cx": round(lb.cx, 3),
                "cy": round(lb.cy, 3),
                "cz": round(lb.cz, 3),
                "length": round(lb.length, 3),
                "width": round(lb.width, 3),
                "height": round(lb.height, 3),
                "yaw": round(lb.yaw, 4),
                "match_2d_iou": 0.0,
                "bbox_uv": None,
                "proj_uv": [round(v, 1) for v in proj["bbox_uv"]],
                "depth_std_m": 0.18,
            }
        )

    return {
        "fused_objects": fused_objects,
        "matched_pairs": len(matched_cam),
        "camera_only_count": len(cam_dets) - len(matched_cam),
        "lidar_only_count": len(proj_entries) - len(matched_lidar),
        "projected_lidar_boxes": [
            {"bbox_uv": [round(v, 1) for v in pe[2]["bbox_uv"]], "corners_uv": pe[2]["corners_uv"], "label": pe[1].label}
            for pe in proj_entries
        ],
    }


def _build_forward_road_scene(frame_idx: int, sensor_h: float = 1.75) -> list[Box3D]:
    """Build a forward-FOV multi-range road scene (near 11-18 m, mid 21-33 m, far 40-48 m)."""
    dx = 0.45 * frame_idx
    specs = [
        # (cx, cy, L, W, H, yaw_deg, fine_label) — oblique viewing angles reveal both L-shape faces
        (12.5 + dx, -3.4, 4.5, 1.9, 1.55, 22.0, "car"),
        (15.5 - 0.15 * dx, 2.6, 0.9, 0.72, 1.72, -18.0, "pedestrian"),
        (21.0 + 0.25 * dx, 4.8, 6.2, 2.30, 2.65, -24.0, "bus"),
        (24.5 - 0.2 * dx, -5.2, 1.75, 0.78, 1.65, 28.0, "cyclist"),
        (29.5 + 0.2 * dx, 0.8, 4.6, 1.95, 1.60, -26.0, "car"),
        (41.5 + 0.3 * dx, -4.0, 4.7, 1.92, 1.58, 18.0, "car"),
        (46.0 - 0.15 * dx, 3.2, 0.85, 0.70, 1.74, -12.0, "pedestrian"),
    ]
    return [
        Box3D(cx=cx, cy=cy, cz=-sensor_h + 0.5 * h, length=l, width=w, height=h, yaw=math.radians(yaw), label=lbl)
        for cx, cy, l, w, h, yaw, lbl in specs
    ]


def _evaluate_fusion_mode(
    preds: list[dict[str, Any]],
    gt_boxes: list[Box3D],
    dist_gate_m: float = 4.0,
) -> dict[str, Any]:
    """Evaluate 3D BEV centroid accuracy, recall, and semantic class accuracy against GT."""
    if not preds:
        return {"recall": 0.0, "semantic_acc": 0.0, "mean_pos_err_m": 9.9, "tp": 0, "gt": len(gt_boxes)}
    D = np.zeros((len(gt_boxes), len(preds)), dtype=np.float64)
    for i, g in enumerate(gt_boxes):
        for j, p in enumerate(preds):
            D[i, j] = math.hypot(g.cx - float(p["cx"]), g.cy - float(p["cy"]))
    rows, cols = linear_sum_assignment(D)
    pos_errs: list[float] = []
    sem_ok = 0
    tp = 0
    for r, c in zip(rows, cols):
        if D[r, c] <= dist_gate_m:
            tp += 1
            pos_errs.append(float(D[r, c]))
            if gt_boxes[r].label == preds[c]["label"]:
                sem_ok += 1
    return {
        "recall": tp / max(1, len(gt_boxes)),
        "semantic_acc": sem_ok / max(1, tp),
        "mean_pos_err_m": float(np.mean(pos_errs)) if pos_errs else 9.9,
        "tp": tp,
        "gt": len(gt_boxes),
    }


def run_camera_lidar_fusion_benchmark(
    *,
    n_frames: int = 5,
    seed: int = 42,
    vis_drift_deg: float = 0.0,
    vis_recalibrate: bool = False,
) -> dict[str, Any]:
    """Run 3-way Camera-Only vs LiDAR-Only vs Calibrated Camera-LiDAR Fusion + Drift Sensitivity."""
    rng = np.random.default_rng(seed)
    intr = PinholeIntrinsics()
    R_gt = R_CAM_FROM_LIDAR_NOMINAL
    t_gt = T_CAM_FROM_LIDAR_NOMINAL
    sensor_h = 1.75

    mode_acc: dict[str, list[dict[str, Any]]] = {
        "camera_only_monocular": [],
        "lidar_only_lshape_3d": [],
        "camera_lidar_calibrated_fusion": [],
    }
    range_errs: dict[str, dict[str, list[float]]] = {
        m: {"near_0_20m": [], "mid_20_35m": [], "far_35_55m": []}
        for m in mode_acc
    }

    drift_angles_deg = (0.0, 0.5, 1.5, 3.0, 4.5)
    drift_match_rates: dict[float, list[float]] = {a: [] for a in drift_angles_deg}
    gnc_recovered_rates: list[float] = []
    sample_scene_vis: dict[str, Any] = {}

    for f_idx in range(n_frames):
        gt_boxes = _build_forward_road_scene(f_idx, sensor_h=sensor_h)

        # 1. Simulate spinning 48-beam LiDAR + RANSAC ground + DBSCAN + L-Shape OBB
        scene = simulate_spinning_lidar_scene(
            gt_boxes,
            road_grade_x=0.0,
            road_cross_slope_y=0.0,
            sensor_height_m=sensor_h,
            n_elev_beams=48,
            n_azimuth_bins=720,
            max_range_m=38.0,  # realistic dense LiDAR range; camera covers far >38m targets
            rng=rng,
        )
        pts = scene["points"]
        est_plane, ground_mask = ransac_ground_plane(pts, dist_thresh=0.14, n_iters=140, rng=rng)
        ng_pts = pts[~ground_mask]
        c_ids = dbscan_3d_kdtree(ng_pts, eps=0.78, min_samples=6)
        lidar_boxes: list[Box3D] = []
        for cid in sorted(set(int(v) for v in c_ids if v >= 0)):
            c_pts = ng_pts[c_ids == cid]
            if len(c_pts) >= 6:
                lidar_boxes.append(fit_lshape_obb_3d(c_pts, est_plane))

        # 2. Simulate 2D camera semantic detector (accurate semantics, realistic +/- 3.5 px box jitter)
        cam_dets: list[CameraDetection2D] = []
        for gi, gb in enumerate(gt_boxes):
            proj = project_box3d_to_image(gb, R_gt, t_gt, intr)
            if proj is None:
                continue
            u1, v1, u2, v2 = proj["bbox_uv"]
            jit = rng.normal(0.0, 3.5, size=4)
            cam_dets.append(
                CameraDetection2D(
                    det_id=gi + 1,
                    label=gb.label,
                    bbox_uv=(
                        float(np.clip(u1 + jit[0], 0.0, intr.width - 2.0)),
                        float(np.clip(v1 + jit[1], 0.0, intr.height - 2.0)),
                        float(np.clip(u2 + jit[2], 2.0, intr.width - 1.0)),
                        float(np.clip(v2 + jit[3], 2.0, intr.height - 1.0)),
                    ),
                    confidence=round(float(rng.uniform(0.76, 0.96)), 3),
                    gt_index=gi,
                )
            )

        # Mode A: Camera-Only Monocular BEV
        cam_only_preds: list[dict[str, Any]] = []
        for cd in cam_dets:
            xy = monocular_footpoint_to_lidar_xy(cd.bbox_uv, R_gt, t_gt, intr, sensor_height_m=sensor_h)
            if xy is not None:
                cam_only_preds.append({"cx": xy[0], "cy": xy[1], "label": cd.label})

        # Mode B: LiDAR-Only 3D L-Shape (geometry-only coarse class: cannot tell bus/car or cyclist/pedestrian)
        lidar_only_preds: list[dict[str, Any]] = [
            {
                "cx": lb.cx,
                "cy": lb.cy,
                "label": "pedestrian" if lb.label == "vru" else "car",
            }
            for lb in lidar_boxes
        ]

        # Mode C: Calibrated Camera-LiDAR Hungarian 2D-3D Fusion
        fused_res = fuse_camera_2d_and_lidar_3d(cam_dets, lidar_boxes, R_gt, t_gt, intr, sensor_height_m=sensor_h)
        fused_preds = fused_res["fused_objects"]

        for mname, preds in (
            ("camera_only_monocular", cam_only_preds),
            ("lidar_only_lshape_3d", lidar_only_preds),
            ("camera_lidar_calibrated_fusion", fused_preds),
        ):
            mode_acc[mname].append(_evaluate_fusion_mode(preds, gt_boxes))
            # Record range-stratified nearest-match position error
            for gb in gt_boxes:
                if not preds:
                    continue
                d_min = min(math.hypot(gb.cx - float(p["cx"]), gb.cy - float(p["cy"])) for p in preds)
                if d_min <= 8.0:
                    r_m = math.hypot(gb.cx, gb.cy)
                    bucket = "near_0_20m" if r_m < 20.0 else ("mid_20_35m" if r_m < 35.0 else "far_35_55m")
                    range_errs[mname][bucket].append(d_min)

        # 3. Extrinsic decalibration sensitivity sweep (GT-verified 2D-3D association accuracy!)
        # Map each LiDAR cluster to its true GT index so accidental cross-object overlaps do NOT count as valid
        lidar_gt_idx: list[int] = []
        for lb in lidar_boxes:
            dists = [math.hypot(lb.cx - gb.cx, lb.cy - gb.cy) for gb in gt_boxes]
            best_g = int(np.argmin(dists))
            lidar_gt_idx.append(best_g if dists[best_g] < 2.0 else -1)

        def _gt_verified_match_rate(R_use: np.ndarray, t_use: np.ndarray) -> float:
            proj_entries = []
            for li, b in enumerate(lidar_boxes):
                pr = project_box3d_to_image(b, R_use, t_use, intr)
                if pr is not None:
                    proj_entries.append((li, pr["bbox_uv"]))
            if not cam_dets or not proj_entries:
                return 0.0
            ious = pairwise_iou([d.bbox_uv for d in cam_dets], [pe[1] for pe in proj_entries])
            rr, cc = linear_sum_assignment(1.0 - ious)
            correct = 0
            for r, c in zip(rr, cc):
                if float(ious[r, c]) >= 0.20:
                    li = proj_entries[c][0]
                    if lidar_gt_idx[li] >= 0 and lidar_gt_idx[li] == cam_dets[r].gt_index:
                        correct += 1
            denom = sum(1 for g_i in lidar_gt_idx if g_i >= 0)
            return correct / max(1, denom)

        for ang_deg in drift_angles_deg:
            rad = math.radians(ang_deg)
            R_drift = so3_exp(np.array([0.5 * rad, rad, 0.25 * rad])) @ R_gt
            t_drift = t_gt + np.array([0.04 * ang_deg, -0.03 * ang_deg, 0.02 * ang_deg])
            drift_match_rates[ang_deg].append(_gt_verified_match_rate(R_drift, t_drift))

        # 4. Run GNC-IRLS SE(3) online recalibration from a 4.5 deg drifted initial pose
        rad45 = math.radians(4.5)
        R_bad = so3_exp(np.array([0.5 * rad45, rad45, 0.25 * rad45])) @ R_gt
        t_bad = t_gt + np.array([0.18, -0.14, 0.09])
        # Build 3D-2D calibration correspondences from scene corners (with 10% outliers)
        pts_3d_cal = np.vstack([box3d_corners(gb) for gb in gt_boxes])
        pts_cam_cal = pts_3d_cal @ R_gt.T + t_gt[None, :]
        uv_cal = np.column_stack(
            [
                intr.fx * (pts_cam_cal[:, 0] / pts_cam_cal[:, 2]) + intr.cx,
                intr.fy * (pts_cam_cal[:, 1] / pts_cam_cal[:, 2]) + intr.cy,
            ]
        ) + rng.normal(0.0, 0.9, size=(len(pts_3d_cal), 2))
        n_out = max(2, len(uv_cal) // 10)
        uv_cal[:n_out] += rng.uniform(-160.0, 160.0, size=(n_out, 2))
        cal_sol = solve_extrinsic_se3_gnc(pts_3d_cal, uv_cal, R_bad, t_bad, intr)
        gnc_recovered_rates.append(_gt_verified_match_rate(cal_sol["R"], cal_sol["t"]))

        if f_idx == 0:
            v_deg = max(0.0, min(6.0, float(vis_drift_deg)))
            if v_deg > 1e-6 and not vis_recalibrate:
                v_rad = math.radians(v_deg)
                R_vis = so3_exp(np.array([0.5 * v_rad, v_rad, 0.25 * v_rad])) @ R_gt
                t_vis = t_gt + np.array([0.04 * v_deg, -0.03 * v_deg, 0.02 * v_deg])
                vis_fused = fuse_camera_2d_and_lidar_3d(cam_dets, lidar_boxes, R_vis, t_vis, intr, sensor_height_m=sensor_h)
                vis_match = _gt_verified_match_rate(R_vis, t_vis)
                vis_mode = "drifted_uncalibrated"
            elif v_deg > 1e-6 and vis_recalibrate:
                v_rad = math.radians(v_deg)
                R_vbad = so3_exp(np.array([0.5 * v_rad, v_rad, 0.25 * v_rad])) @ R_gt
                t_vbad = t_gt + np.array([0.04 * v_deg, -0.03 * v_deg, 0.02 * v_deg])
                v_sol = solve_extrinsic_se3_gnc(pts_3d_cal, uv_cal, R_vbad, t_vbad, intr)
                vis_fused = fuse_camera_2d_and_lidar_3d(cam_dets, lidar_boxes, v_sol["R"], v_sol["t"], intr, sensor_height_m=sensor_h)
                vis_match = _gt_verified_match_rate(v_sol["R"], v_sol["t"])
                vis_mode = "gnc_irls_recalibrated"
            else:
                vis_fused = fused_res
                vis_match = _gt_verified_match_rate(R_gt, t_gt)
                vis_mode = "nominal_calibrated"

            sample_scene_vis = {
                "image_size": [intr.width, intr.height],
                "vis_mode": vis_mode,
                "vis_drift_deg": round(v_deg, 2),
                "vis_match_rate": round(float(vis_match), 4),
                "gt_boxes_bev": [
                    {"cx": round(g.cx, 2), "cy": round(g.cy, 2), "length": g.length, "width": g.width, "yaw": round(g.yaw, 3), "label": g.label}
                    for g in gt_boxes
                ],
                "camera_2d_boxes": [
                    {"id": d.det_id, "label": d.label, "bbox_uv": [round(v, 1) for v in d.bbox_uv], "conf": d.confidence}
                    for d in cam_dets
                ],
                "projected_lidar_boxes": vis_fused["projected_lidar_boxes"],
                "camera_only_bev": [{"cx": round(p["cx"], 2), "cy": round(p["cy"], 2), "label": p["label"]} for p in cam_only_preds],
                "fused_objects": vis_fused["fused_objects"],
            }

    summary_methods: dict[str, dict[str, Any]] = {}
    for mname, rows in mode_acc.items():
        summary_methods[mname] = {
            "mean_recall": round(float(np.mean([r["recall"] for r in rows])), 4),
            "mean_semantic_acc": round(float(np.mean([r["semantic_acc"] for r in rows])), 4),
            "mean_pos_err_m": round(float(np.mean([r["mean_pos_err_m"] for r in rows])), 3),
            "near_0_20m_err_m": round(float(np.mean(range_errs[mname]["near_0_20m"])), 3) if range_errs[mname]["near_0_20m"] else None,
            "mid_20_35m_err_m": round(float(np.mean(range_errs[mname]["mid_20_35m"])), 3) if range_errs[mname]["mid_20_35m"] else None,
            "far_35_55m_err_m": round(float(np.mean(range_errs[mname]["far_35_55m"])), 3) if range_errs[mname]["far_35_55m"] else None,
        }

    drift_sweep = [
        {
            "drift_deg": float(ang),
            "mean_2d_3d_match_rate": round(float(np.mean(drift_match_rates[ang])), 4),
        }
        for ang in drift_angles_deg
    ]

    return {
        "protocol": "drivesense-camera-lidar-fusion-v1",
        "n_frames": n_frames,
        "methods": summary_methods,
        "extrinsic_drift_sweep": drift_sweep,
        "gnc_recalibrated_match_rate": round(float(np.mean(gnc_recovered_rates)), 4),
        "sample_scene_vis": sample_scene_vis,
    }
