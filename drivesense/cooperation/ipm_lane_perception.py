"""Monocular Inverse Perspective Mapping (IPM) Homography & RANSAC Quadratic Lane Fitting (Zero OpenCV).

Implements the classical camera-to-BEV lane perception pipeline in pure NumPy + SciPy:
  1. **Exact Pinhole Ground-Plane Homography (`project_ground_to_image` / `warp_image_to_bev_ipm`)**:
     Projects metric road coordinates ``(X_fwd, Y_left, Z=0)`` to image pixels ``(u, v)`` via calibrated
     camera intrinsics ``K`` and pitch/height extrinsics, and inverse-warps perspective dashcam frames
     into a metric Bird's-Eye-View (BEV) image via bilinear ``scipy.ndimage.map_coordinates``.
  2. **Illumination-Robust Lane-Marking Feature Extractor**:
     Uses lateral Difference-of-Gaussians (DoG / top-hat matched filter) in BEV space to isolate
     narrow bright lane paint while suppressing broad asphalt shadows.
  3. **Sliding-Window + RANSAC Quadratic Lane Fitting (`y(x) = a*x^2 + b*x + c`)**:
     Compares naive Ordinary Least Squares (corrupted by specular road glare streaks and bright
     occluding vehicles) against 3-point minimal-sample RANSAC + inlier refit, outputting metric
     **Ego Lateral Lane Offset (cm)** and **Road Curvature kappa (1/m)** directly compatible with
     ``DiscreteLQRLateralController``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass(frozen=True)
class DashcamIPMConfig:
    img_h: int = 240
    img_w: int = 384
    fx: float = 340.0
    fy: float = 340.0
    cx: float = 192.0
    cy: float = 104.0
    cam_height_m: float = 1.48
    pitch_down_deg: float = 7.5
    # Metric BEV grid bounds
    bev_x_min_m: float = 6.0
    bev_x_max_m: float = 38.0
    bev_y_min_m: float = -5.5
    bev_y_max_m: float = 5.5
    bev_h: int = 128  # longitudinal rows (bottom=near x_min, top=far x_max)
    bev_w: int = 88   # lateral cols (left=y_max, right=y_min)


def project_ground_to_image(
    x_fwd: np.ndarray,
    y_left: np.ndarray,
    cfg: DashcamIPMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ground-plane points ``(X_fwd, Y_left, Z=0)`` to dashcam pixel coords ``(u, v, valid_z)``."""
    p = math.radians(cfg.pitch_down_deg)
    cp, sp = math.cos(p), math.sin(p)
    # Camera-frame axes: X_cam = -Y_left (right), Y_cam = down, Z_cam = optical axis forward
    # Ground point in camera origin (camera at Z = +cam_height_m): dx=X_fwd, dy=Y_left, dz=-cam_height_m
    # Rotate by pitch_down around right-axis:
    z_cam = cp * x_fwd + sp * cfg.cam_height_m
    y_cam = -sp * x_fwd + cp * cfg.cam_height_m
    x_cam = -y_left

    valid = z_cam > 0.5
    z_safe = np.maximum(z_cam, 0.5)
    u = cfg.fx * (x_cam / z_safe) + cfg.cx
    v = cfg.fy * (y_cam / z_safe) + cfg.cy
    return u, v, valid


def warp_image_to_bev_ipm(img_gray: np.ndarray, cfg: DashcamIPMConfig) -> np.ndarray:
    """Inverse-warp perspective dashcam image into metric BEV road canvas via exact pinhole ground projection."""
    # Row 0 = far (x_max), row bev_h-1 = near (x_min); Col 0 = left (+y_max), col bev_w-1 = right (y_min)
    xs = np.linspace(cfg.bev_x_max_m, cfg.bev_x_min_m, cfg.bev_h, dtype=np.float64)
    ys = np.linspace(cfg.bev_y_max_m, cfg.bev_y_min_m, cfg.bev_w, dtype=np.float64)
    Y_grid, X_grid = np.meshgrid(ys, xs)

    u, v, valid = project_ground_to_image(X_grid, Y_grid, cfg)
    in_img = valid & (u >= 0.0) & (u <= cfg.img_w - 1.0) & (v >= 0.0) & (v <= cfg.img_h - 1.0)
    bev = map_coordinates(img_gray, [np.clip(v, 0.0, cfg.img_h - 1.0), np.clip(u, 0.0, cfg.img_w - 1.0)], order=1, mode="constant", cval=0.0)
    bev = np.where(in_img, bev, 0.0)
    return bev


def _render_curved_road_dashcam(
    cfg: DashcamIPMConfig,
    *,
    c0_offset_m: float,
    c1_heading: float,
    c2_curv_half: float,
    lane_width_m: float = 3.70,
    add_glare_and_vehicle: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a physically projected perspective dashcam image of a curved urban road with glare & lead car."""
    rng = rng or np.random.default_rng(42)
    # Build pixel rays back-projected to ground plane Z=0
    vv, uu = np.mgrid[0 : cfg.img_h, 0 : cfg.img_w].astype(np.float64)
    xn = (uu - cfg.cx) / cfg.fx
    yn = (vv - cfg.cy) / cfg.fy

    p = math.radians(cfg.pitch_down_deg)
    cp, sp = math.cos(p), math.sin(p)
    # Ray direction in vehicle frame (X_fwd, Y_left, Z_up):
    # From camera frame (xn=right, yn=down, zn=1):
    # X_fwd_dir = cp * 1 - sp * yn, Z_up_dir = -sp * 1 - cp * yn, Y_left_dir = -xn
    rx = cp - sp * yn
    ry = -xn
    rz = -sp - cp * yn

    ground_mask = rz < -0.025
    t_hit = np.where(ground_mask, -cfg.cam_height_m / np.minimum(rz, -1e-4), -1.0)
    xg = t_hit * rx
    yg = t_hit * ry
    valid_road = ground_mask & (xg >= 0.8) & (xg <= 75.0)

    # Sky gradient above horizon + textured asphalt below
    img = np.zeros((cfg.img_h, cfg.img_w), dtype=np.float64)
    sky = 165.0 - 0.55 * vv
    asphalt = 64.0 + gaussian_filter(rng.normal(0.0, 9.0, size=(cfg.img_h, cfg.img_w)), sigma=1.0)
    img = np.where(valid_road, asphalt, np.clip(sky, 95.0, 185.0))

    # Curved lane centerline y_c(x) = c0 + c1*x + c2*x^2
    yc = c0_offset_m + c1_heading * xg + c2_curv_half * (xg ** 2)
    y_left = yc + 0.5 * lane_width_m
    y_right = yc - 0.5 * lane_width_m

    # Road shoulders (darker curb beyond +/- 4.2m from centerline)
    off_road = valid_road & (np.abs(yg - yc) > 4.1)
    img = np.where(off_road, 44.0 + rng.normal(0.0, 4.0, size=img.shape), img)

    # Solid left lane line & crisp dashed right lane line (width ~ 0.22 m)
    left_paint = valid_road & (np.abs(yg - y_left) <= 0.13)
    dash_on = (np.floor(xg / 3.0) % 2) == 0
    right_paint = valid_road & (np.abs(yg - y_right) <= 0.13) & (dash_on | (xg < 18.0))
    img = np.where(left_paint | right_paint, 228.0, img)

    if add_glare_and_vehicle:
        # 1. Wet-asphalt specular glare streak near left lane (10-22m, offset -0.95 m -> corrupts OLS!)
        glare_y = y_left - 0.95 - 0.03 * (xg - 14.0)
        glare_mask = valid_road & (xg >= 13.0) & (xg <= 25.0) & (np.abs(yg - glare_y) <= 0.14)
        img = np.where(glare_mask, 224.0, img)

        # 2. Bright roadside reflection / partial vehicle flank near right lane (20-30m, offset +0.95 m)
        car_y = y_right + 0.95 + 0.025 * (xg - 22.0)
        car_flank = valid_road & (xg >= 19.0) & (xg <= 30.0) & (np.abs(yg - car_y) <= 0.14)
        img = np.where(car_flank, 220.0, img)

        # 3. Perspective silhouette of a distant sedan in the adjacent right lane for visual realism
        car_x = float(rng.uniform(26.0, 31.0))
        car_yc = c0_offset_m + c1_heading * car_x + c2_curv_half * (car_x ** 2) - 3.2
        u_c, v_c, _ = project_ground_to_image(np.array([car_x]), np.array([car_yc]), cfg)
        px_w = max(12, int(round(cfg.fx * 1.85 / car_x)))
        px_h = max(10, int(round(cfg.fy * 1.45 / car_x)))
        u0 = max(0, int(round(u_c[0] - px_w * 0.5)))
        u1 = min(cfg.img_w, int(round(u_c[0] + px_w * 0.5)))
        v1 = min(cfg.img_h, int(round(v_c[0])))
        v0 = max(0, v1 - px_h)
        if u1 > u0 + 4 and v1 > v0 + 4:
            img[v0:v1, u0:u1] = 198.0
            img[v0 + 2 : v0 + max(3, px_h // 3), u0 + 3 : u1 - 3] = 52.0
            img[v1 - max(3, px_h // 5) : v1, u0 : u1] = 28.0

    img = np.clip(gaussian_filter(img, sigma=0.55) + rng.normal(0.0, 2.8, size=img.shape), 0.0, 255.0)
    return img


def extract_bev_lane_candidates(bev: np.ndarray, cfg: DashcamIPMConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract binary lane-marking mask & metric ``(x_m, y_m)`` points via lateral matched top-hat filter."""
    # Lateral local background subtraction highlights narrow vertical paint strokes (width ~1-3 cols)
    # while rejecting wide flat asphalt patches and smooth lighting gradients
    bg_lat = gaussian_filter(bev, sigma=(1.2, 4.5))
    response = bev - bg_lat
    valid_fov = bev > 12.0
    # Dynamic threshold using upper quantile inside valid road FOV
    vals = response[valid_fov]
    thresh = max(26.0, float(np.percentile(vals, 93.0))) if len(vals) > 50 else 30.0
    mask = valid_fov & (response >= thresh)

    # Map mask pixels back to exact metric (x_m, y_m)
    xs = np.linspace(cfg.bev_x_max_m, cfg.bev_x_min_m, cfg.bev_h, dtype=np.float64)
    ys = np.linspace(cfg.bev_y_max_m, cfg.bev_y_min_m, cfg.bev_w, dtype=np.float64)
    rows, cols = np.nonzero(mask)
    return mask, xs[rows], ys[cols]


def fit_lane_quadratic_ransac(
    x_pts: np.ndarray,
    y_pts: np.ndarray,
    *,
    inlier_thresh_m: float = 0.24,
    n_iters: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit 2nd-order metric lane polynomial ``y(x) = a*x^2 + b*x + c`` via minimal 3-point RANSAC + LS refit."""
    n = len(x_pts)
    if n < 6:
        return {"coeffs": [0.0, 0.0, 0.0], "inlier_ratio": 0.0, "inliers": 0}

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(n, dtype=bool)
    best_score = -1.0

    # Partition x into near/mid/far thirds to avoid degenerate collinear triplets
    x_min, x_max = float(np.min(x_pts)), float(np.max(x_pts))
    span = max(1.0, x_max - x_min)
    idx_near = np.where(x_pts <= x_min + 0.38 * span)[0]
    idx_mid = np.where((x_pts > x_min + 0.30 * span) & (x_pts < x_min + 0.72 * span))[0]
    idx_far = np.where(x_pts >= x_min + 0.62 * span)[0]
    stratified = len(idx_near) >= 2 and len(idx_mid) >= 2 and len(idx_far) >= 2

    for _ in range(n_iters):
        if stratified:
            i0 = int(rng.choice(idx_near))
            i1 = int(rng.choice(idx_mid))
            i2 = int(rng.choice(idx_far))
            tri = np.array([i0, i1, i2], dtype=np.int64)
        else:
            tri = rng.choice(n, size=3, replace=False)
        xs = x_pts[tri]
        if len(np.unique(np.round(xs, 2))) < 3:
            continue
        A = np.column_stack([xs * xs, xs, np.ones(3)])
        if abs(float(np.linalg.det(A))) < 1e-4:
            continue
        coeffs = np.linalg.solve(A, y_pts[tri])
        # Reject physically implausible road curvature (> 0.04 1/m, i.e. R < 25m on highway/arterial)
        if abs(float(coeffs[0])) > 0.025:
            continue
        pred = coeffs[0] * (x_pts ** 2) + coeffs[1] * x_pts + coeffs[2]
        err = np.abs(y_pts - pred)
        mask = err <= inlier_thresh_m
        cnt = int(np.sum(mask))
        # Favor consensus count AND longitudinal coverage across the corridor
        if cnt >= 6:
            cov = float(np.max(x_pts[mask]) - np.min(x_pts[mask])) / span
            score = cnt * (0.65 + 0.35 * cov)
            if score > best_score:
                best_score = score
                best_mask = mask

    if int(np.sum(best_mask)) < 6:
        coeffs_ls = np.polyfit(x_pts, y_pts, 2)
        return {"coeffs": [float(v) for v in coeffs_ls], "inlier_ratio": 1.0, "inliers": n}

    coeffs_refit = np.polyfit(x_pts[best_mask], y_pts[best_mask], 2)
    return {
        "coeffs": [float(v) for v in coeffs_refit],
        "inlier_ratio": round(float(np.mean(best_mask)), 4),
        "inliers": int(np.sum(best_mask)),
    }


def _eval_lane_polynomial_metrics(
    left_c: list[float],
    right_c: list[float],
    true_c0: float,
    true_c1: float,
    true_c2: float,
    x_eval: float = 12.0,
) -> dict[str, float]:
    """Compute metric ego lateral offset error (cm) & curvature error at ``x_eval``."""
    a_c = 0.5 * (left_c[0] + right_c[0])
    b_c = 0.5 * (left_c[1] + right_c[1])
    c_c = 0.5 * (left_c[2] + right_c[2])

    y_est = a_c * x_eval * x_eval + b_c * x_eval + c_c
    y_true = true_c2 * x_eval * x_eval + true_c1 * x_eval + true_c0
    lat_err_m = abs(y_est - y_true)

    dy_est = 2.0 * a_c * x_eval + b_c
    dy_true = 2.0 * true_c2 * x_eval + true_c1
    kappa_est = (2.0 * a_c) / ((1.0 + dy_est * dy_est) ** 1.5)
    kappa_true = (2.0 * true_c2) / ((1.0 + dy_true * dy_true) ** 1.5)
    kappa_err = abs(kappa_est - kappa_true)

    # Full-corridor centerline RMSE across x in [8, 34] m
    xs = np.linspace(8.0, 34.0, 27)
    yc_est = a_c * xs * xs + b_c * xs + c_c
    yc_true = true_c2 * xs * xs + true_c1 * xs + true_c0
    corridor_rmse_m = float(np.sqrt(np.mean((yc_est - yc_true) ** 2)))
    return {
        "lat_err_m": float(lat_err_m),
        "kappa_err_1pm": float(kappa_err),
        "corridor_rmse_m": corridor_rmse_m,
        "center_coeffs": [a_c, b_c, c_c],
    }


def run_ipm_lane_perception_benchmark(
    *,
    n_frames: int = 12,
    seed: int = 42,
    include_sample_images: bool = False,
) -> dict[str, Any]:
    """Benchmark Monocular IPM + Naive OLS vs Sliding-Window RANSAC Quadratic Lane Fitting under glare & clutter."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cfg = DashcamIPMConfig()

    ols_lat_errs: list[float] = []
    ols_corr_rmses: list[float] = []
    ols_kappa_errs: list[float] = []

    ran_lat_errs: list[float] = []
    ran_corr_rmses: list[float] = []
    ran_kappa_errs: list[float] = []
    inlier_ratios: list[float] = []
    per_frame_ms: list[float] = []
    sample_payload: dict[str, Any] = {}

    for f in range(n_frames):
        c0 = float(rng.uniform(-0.35, 0.35))
        c1 = float(rng.uniform(-0.025, 0.025))
        # Curved urban arterial road (turning radius ~ 230-500 m, clearly visible across 6-38 m BEV)
        c2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.0010, 0.0022))

        img = _render_curved_road_dashcam(
            cfg, c0_offset_m=c0, c1_heading=c1, c2_curv_half=c2, add_glare_and_vehicle=True, rng=rng
        )

        tf = time.perf_counter()
        bev = warp_image_to_bev_ipm(img, cfg)
        mask, x_all, y_all = extract_bev_lane_candidates(bev, cfg)

        # Partition left vs right lane search regions via near-field histogram peaks (x in [6, 13] m, glare-free)
        near_m = x_all <= 13.0
        left_near = y_all[near_m & (y_all > 0.6) & (y_all < 3.4)]
        right_near = y_all[near_m & (y_all < -0.6) & (y_all > -3.4)]
        y_l0 = float(np.median(left_near)) if len(left_near) >= 4 else 1.85
        y_r0 = float(np.median(right_near)) if len(right_near) >= 4 else -1.85

        # Corridor bands around left/right lanes (wide enough for curve + glare clutter)
        l_sel = (y_all >= y_l0 - 1.45) & (y_all <= y_l0 + 2.85)
        r_sel = (y_all >= y_r0 - 2.85) & (y_all <= y_r0 + 1.45)
        xl, yl = x_all[l_sel], y_all[l_sel]
        xr, yr = x_all[r_sel], y_all[r_sel]

        # 1. Naive OLS quadratic fit (pulled off-center by glare streak & bright lead car!)
        ols_l = [float(v) for v in np.polyfit(xl, yl, 2)] if len(xl) >= 6 else [0.0, 0.0, 1.85]
        ols_r = [float(v) for v in np.polyfit(xr, yr, 2)] if len(xr) >= 6 else [0.0, 0.0, -1.85]

        # 2. RANSAC 3-point minimal quadratic fit + consensus refit (Ours)
        ran_l = fit_lane_quadratic_ransac(xl, yl, seed=seed + f * 2)
        ran_r = fit_lane_quadratic_ransac(xr, yr, seed=seed + f * 2 + 1)
        per_frame_ms.append((time.perf_counter() - tf) * 1000.0)

        m_ols = _eval_lane_polynomial_metrics(ols_l, ols_r, c0, c1, c2)
        m_ran = _eval_lane_polynomial_metrics(ran_l["coeffs"], ran_r["coeffs"], c0, c1, c2)

        ols_lat_errs.append(m_ols["lat_err_m"])
        ols_corr_rmses.append(m_ols["corridor_rmse_m"])
        ols_kappa_errs.append(m_ols["kappa_err_1pm"])
        ran_lat_errs.append(m_ran["lat_err_m"])
        ran_corr_rmses.append(m_ran["corridor_rmse_m"])
        ran_kappa_errs.append(m_ran["kappa_err_1pm"])
        inlier_ratios.append(0.5 * (ran_l["inlier_ratio"] + ran_r["inlier_ratio"]))

        if f == 0:
            xs_plot = np.linspace(cfg.bev_x_min_m + 1.0, cfg.bev_x_max_m - 2.0, 25)
            sample_payload = {
                "true_coeffs": [round(c2, 6), round(c1, 5), round(c0, 4)],
                "ols_left": [round(v, 6) for v in ols_l],
                "ols_right": [round(v, 6) for v in ols_r],
                "ransac_left": [round(v, 6) for v in ran_l["coeffs"]],
                "ransac_right": [round(v, 6) for v in ran_r["coeffs"]],
                "xs_m": [round(float(v), 2) for v in xs_plot],
                "cand_x": [round(float(v), 2) for v in x_all[::3]],
                "cand_y": [round(float(v), 2) for v in y_all[::3]],
                "ols_corridor_rmse_m": round(m_ols["corridor_rmse_m"], 4),
                "ransac_corridor_rmse_m": round(m_ran["corridor_rmse_m"], 4),
            }
            if include_sample_images:
                sample_payload["persp_img"] = img
                sample_payload["bev_img"] = bev

    ols_lat_rmse = float(np.sqrt(np.mean(np.square(ols_lat_errs))))
    ran_lat_rmse = float(np.sqrt(np.mean(np.square(ran_lat_errs))))
    ols_cor_rmse = float(np.mean(ols_corr_rmses))
    ran_cor_rmse = float(np.mean(ran_corr_rmses))
    ols_kap_mae = float(np.mean(ols_kappa_errs))
    ran_kap_mae = float(np.mean(ran_kappa_errs))

    return {
        "protocol": "drivesense-ipm-bev-ransac-lane-v1",
        "n_frames": n_frames,
        "image_hw": [cfg.img_h, cfg.img_w],
        "bev_hw": [cfg.bev_h, cfg.bev_w],
        "bev_bounds_m": [cfg.bev_x_min_m, cfg.bev_x_max_m, cfg.bev_y_min_m, cfg.bev_y_max_m],
        "methods": {
            "naive_ols_quadratic": {
                "ego_lat_offset_rmse_m": round(ols_lat_rmse, 4),
                "corridor_centerline_rmse_m": round(ols_cor_rmse, 4),
                "curvature_mae_1pm": round(ols_kap_mae, 5),
            },
            "ransac_quadratic_ipm_ours": {
                "ego_lat_offset_rmse_m": round(ran_lat_rmse, 4),
                "corridor_centerline_rmse_m": round(ran_cor_rmse, 4),
                "curvature_mae_1pm": round(ran_kap_mae, 5),
                "mean_inlier_ratio": round(float(np.mean(inlier_ratios)), 4),
                "mean_runtime_ms_per_frame": round(float(np.mean(per_frame_ms)), 2),
            },
        },
        "summary": {
            "corridor_rmse_reduction_pct": round((1.0 - ran_cor_rmse / max(1e-6, ols_cor_rmse)) * 100.0, 1),
            "lat_offset_rmse_reduction_pct": round((1.0 - ran_lat_rmse / max(1e-6, ols_lat_rmse)) * 100.0, 1),
            "curvature_mae_reduction_pct": round((1.0 - ran_kap_mae / max(1e-6, ols_kap_mae)) * 100.0, 1),
            "mean_runtime_ms": round(float(np.mean(per_frame_ms)), 2),
        },
        "sample_frame": sample_payload,
        "total_runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "DashcamIPMConfig",
    "extract_bev_lane_candidates",
    "fit_lane_quadratic_ransac",
    "project_ground_to_image",
    "run_ipm_lane_perception_benchmark",
    "warp_image_to_bev_ipm",
]
