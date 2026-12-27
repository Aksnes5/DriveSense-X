"""Real-Pixel Classical Computer Vision Camera Motion Compensation (CMC).

Pure NumPy/SciPy implementation (zero OpenCV dependency) of the canonical three-stage
autonomous-driving dashcam ego-motion pipeline used by BoT-SORT / DriveSense-X:
  1. **Shi-Tomasi (Good Features to Track) Corner Detector**: Computes the 2x2 Gaussian-weighted
     structure tensor ``M = [[S_xx, S_xy], [S_xy, S_yy]]``, exact minimum eigenvalue
     ``lambda_min``, and greedy minimum-distance non-maximum suppression (NMS).
  2. **Multi-Scale Pyramidal Lucas-Kanade Sparse Optical Flow**: Builds a 3-level Gaussian
     image pyramid and runs coarse-to-fine iterative Gauss-Newton optical flow with exact
     bilinear sub-pixel interpolation (``scipy.ndimage.map_coordinates``), handling large
     15+ pixel dashcam jolts cleanly.
  3. **RANSAC Background Camera Shift Estimator**: Separates static road/building background
     inliers from moving foreground vehicles/pedestrians (outliers), then refines ``(dx, dy)``
     over the inlier consensus set.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, sobel


def shi_tomasi_corners(
    gray: np.ndarray,
    *,
    max_corners: int = 160,
    quality_level: float = 0.04,
    min_distance: int = 8,
    sigma_grad: float = 1.0,
    sigma_win: float = 1.8,
    border: int = 10,
) -> np.ndarray:
    """Detect Shi-Tomasi corners (minimum eigenvalue of structure tensor) with greedy NMS."""
    img = np.asarray(gray, dtype=np.float64)
    H, W = img.shape
    smooth = gaussian_filter(img, sigma=sigma_grad)
    ix = sobel(smooth, axis=1) / 8.0
    iy = sobel(smooth, axis=0) / 8.0

    sxx = gaussian_filter(ix * ix, sigma=sigma_win)
    syy = gaussian_filter(iy * iy, sigma=sigma_win)
    sxy = gaussian_filter(ix * iy, sigma=sigma_win)

    # Exact closed-form smaller eigenvalue of symmetric 2x2 structure tensor
    trace = sxx + syy
    disc = np.sqrt(np.maximum(0.0, (sxx - syy) ** 2 + 4.0 * sxy * sxy))
    lam_min = 0.5 * (trace - disc)

    # Mask image borders so patches stay in-bounds
    lam_min[:border, :] = 0.0
    lam_min[-border:, :] = 0.0
    lam_min[:, :border] = 0.0
    lam_min[:, -border:] = 0.0

    peak = float(np.max(lam_min))
    if peak <= 1e-10:
        return np.zeros((0, 2), dtype=np.float64)

    thresh = peak * quality_level
    local_max = maximum_filter(lam_min, size=5)
    cand_mask = (lam_min == local_max) & (lam_min >= thresh)
    ys, xs = np.nonzero(cand_mask)
    scores = lam_min[ys, xs]
    order = np.argsort(scores)[::-1]

    selected: list[tuple[float, float]] = []
    min_d2 = float(min_distance * min_distance)
    for idx in order:
        x_c, y_c = float(xs[idx]), float(ys[idx])
        too_close = False
        for sx, sy in selected:
            if (x_c - sx) ** 2 + (y_c - sy) ** 2 < min_d2:
                too_close = True
                break
        if not too_close:
            selected.append((x_c, y_c))
            if len(selected) >= max_corners:
                break

    return np.asarray(selected, dtype=np.float64) if selected else np.zeros((0, 2), dtype=np.float64)


def _build_gaussian_pyramid(img: np.ndarray, levels: int = 3) -> list[np.ndarray]:
    pyr = [np.asarray(img, dtype=np.float64)]
    for _ in range(1, max(1, levels)):
        blurred = gaussian_filter(pyr[-1], sigma=1.1)
        pyr.append(blurred[::2, ::2])
    return pyr


def pyramidal_lucas_kanade(
    img_prev: np.ndarray,
    img_curr: np.ndarray,
    pts_prev: np.ndarray,
    *,
    levels: int = 3,
    win_radius: int = 4,
    n_iters: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse-to-fine pyramidal Lucas-Kanade sparse optical flow on grayscale image pairs.

    Returns ``(pts_curr, valid_mask)`` where ``pts_curr`` has shape ``(N, 2)`` in ``(x, y)`` pixels.
    """
    n = len(pts_prev)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)

    pyr_prev = _build_gaussian_pyramid(img_prev, levels=levels)
    pyr_curr = _build_gaussian_pyramid(img_curr, levels=levels)
    offs = np.arange(-win_radius, win_radius + 1, dtype=np.float64)
    ox, oy = np.meshgrid(offs, offs)
    ox_flat = ox.ravel()
    oy_flat = oy.ravel()

    # Initialize flow guess at coarsest level
    flow = np.zeros((n, 2), dtype=np.float64)
    valid = np.ones(n, dtype=bool)

    for lvl in range(levels - 1, -1, -1):
        scale = float(2**lvl)
        I0 = pyr_prev[lvl]
        I1 = pyr_curr[lvl]
        H, W = I0.shape
        ix0 = sobel(I0, axis=1) / 8.0
        iy0 = sobel(I0, axis=0) / 8.0

        pts_lvl = pts_prev / scale
        if lvl < levels - 1:
            flow *= 2.0

        for k in range(n):
            if not valid[k]:
                continue
            px, py = float(pts_lvl[k, 0]), float(pts_lvl[k, 1])
            if px < win_radius + 1 or px >= W - win_radius - 1 or py < win_radius + 1 or py >= H - win_radius - 1:
                valid[k] = False
                continue

            xs0 = px + ox_flat
            ys0 = py + oy_flat
            p0 = map_coordinates(I0, [ys0, xs0], order=1, mode="nearest")
            gx = map_coordinates(ix0, [ys0, xs0], order=1, mode="nearest")
            gy = map_coordinates(iy0, [ys0, xs0], order=1, mode="nearest")

            gxx = float(np.dot(gx, gx))
            gyy = float(np.dot(gy, gy))
            gxy = float(np.dot(gx, gy))
            det = gxx * gyy - gxy * gxy
            if det < 1e-3:
                valid[k] = False
                continue
            inv_det = 1.0 / det

            vx, vy = float(flow[k, 0]), float(flow[k, 1])
            for _ in range(n_iters):
                nx = px + vx
                ny = py + vy
                if nx < 1.0 or nx >= W - 2.0 or ny < 1.0 or ny >= H - 2.0:
                    valid[k] = False
                    break
                p1 = map_coordinates(I1, [ny + oy_flat, nx + ox_flat], order=1, mode="nearest")
                it = p1 - p0
                bx = -float(np.dot(gx, it))
                by = -float(np.dot(gy, it))
                du = inv_det * (gyy * bx - gxy * by)
                dv = inv_det * (-gxy * bx + gxx * by)
                vx += du
                vy += dv
                if du * du + dv * dv < 1e-4:
                    break
            if valid[k]:
                # Reject catastrophic photometric mismatch
                p1_fin = map_coordinates(I1, [py + vy + oy_flat, px + vx + ox_flat], order=1, mode="nearest")
                if float(np.mean(np.abs(p1_fin - p0))) > 28.0:
                    valid[k] = False
                else:
                    flow[k, 0] = vx
                    flow[k, 1] = vy

    pts_curr = pts_prev + flow
    return pts_curr, valid


def ransac_2d_camera_shift(
    pts_prev: np.ndarray,
    pts_curr: np.ndarray,
    *,
    inlier_thresh_px: float = 1.6,
    n_iters: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Estimate background camera translation ``(dx, dy)`` via RANSAC, rejecting moving foreground clutter."""
    n = len(pts_prev)
    if n == 0:
        return {"dx": 0.0, "dy": 0.0, "inlier_count": 0, "inlier_ratio": 0.0, "inlier_mask": np.zeros(0, dtype=bool)}

    disp = pts_curr - pts_prev  # shape (N, 2)
    rng = np.random.default_rng(seed)
    thresh2 = inlier_thresh_px * inlier_thresh_px

    best_mask = np.zeros(n, dtype=bool)
    best_count = -1
    # Deterministic subset + random trials for fast guaranteed consensus
    cand_indices = list(range(min(n, 40)))
    if n > 40:
        cand_indices.extend(rng.integers(0, n, size=max(0, n_iters - len(cand_indices))).tolist())
    else:
        cand_indices = list(range(n))

    for idx in cand_indices:
        hyp = disp[idx]
        err2 = np.sum((disp - hyp[None, :]) ** 2, axis=1)
        mask = err2 <= thresh2
        cnt = int(np.sum(mask))
        if cnt > best_count:
            best_count = cnt
            best_mask = mask

    if best_count > 0:
        refined = np.median(disp[best_mask], axis=0)
        # Recompute tight inlier set around refined median and take OLS mean
        err2_ref = np.sum((disp - refined[None, :]) ** 2, axis=1)
        tight_mask = err2_ref <= thresh2
        if int(np.sum(tight_mask)) >= max(3, best_count // 2):
            best_mask = tight_mask
            est = np.mean(disp[best_mask], axis=0)
        else:
            est = refined
    else:
        est = np.median(disp, axis=0)

    return {
        "dx": float(est[0]),
        "dy": float(est[1]),
        "inlier_count": int(np.sum(best_mask)),
        "inlier_ratio": round(float(np.mean(best_mask)), 4),
        "inlier_mask": best_mask,
    }


def _render_textured_dashcam_frame(
    bg_canvas: np.ndarray,
    cam_x: float,
    cam_y: float,
    out_h: int,
    out_w: int,
    fg_boxes: list[tuple[float, float, float, float, int]],
    fg_textures: dict[int, np.ndarray],
    noise_rng: np.random.Generator,
) -> np.ndarray:
    """Render a realistic textured grayscale dashcam frame shifted by ``(cam_x, cam_y)`` with moving vehicles."""
    # Sub-pixel bilinear sample of static textured road + building background canvas
    pad_y = (bg_canvas.shape[0] - out_h) // 2
    pad_x = (bg_canvas.shape[1] - out_w) // 2
    yy, xx = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    # If camera shifts by +dx in image coordinates, world points appear at x + dx -> sample bg at x - dx
    frame = map_coordinates(bg_canvas, [yy + pad_y - cam_y, xx + pad_x - cam_x], order=1, mode="nearest")

    # Overlay independently moving textured foreground vehicles (which corrupt naive mean flow!)
    for x1, y1, x2, y2, tid in fg_boxes:
        ix1 = max(0, int(round(x1)))
        iy1 = max(0, int(round(y1)))
        ix2 = min(out_w, int(round(x2)))
        iy2 = min(out_h, int(round(y2)))
        if ix2 - ix1 < 4 or iy2 - iy1 < 4:
            continue
        tex = fg_textures[tid]
        th, tw = tex.shape
        ty = np.linspace(0, th - 1, iy2 - iy1).astype(np.int32)
        tx = np.linspace(0, tw - 1, ix2 - ix1).astype(np.int32)
        frame[iy1:iy2, ix1:ix2] = tex[np.ix_(ty, tx)]

    # Realistic camera sensor read noise
    frame = np.clip(frame + noise_rng.normal(0.0, 1.5, size=frame.shape), 0.0, 255.0)
    return frame


def run_visual_cmc_benchmark(
    *,
    n_frames: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark real-pixel Shi-Tomasi + Pyramidal LK + RANSAC CMC under foreground clutter & ego shake.

    Evaluates both:
      1. Direct sub-pixel camera-shift estimation RMSE vs. Zero-CMC and Naive Mean Optical Flow.
      2. Downstream online MOT tracking stability when feeding the real pixel-estimated shift
         directly into ``AdaptiveTracker``.
    """
    from ..tracking.tracker import AdaptiveTracker, TrackerConfig
    from ..tracking.types import Detection, Track

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    H, W = 180, 288
    bg_h, bg_w = H + 90, W + 120

    # Construct rich aperiodic multi-scale urban street background (buildings, windows, signs, road texture — zero aliasing!)
    bg = gaussian_filter(rng.uniform(50.0, 200.0, size=(bg_h, bg_w)), sigma=3.5)
    bg += gaussian_filter(rng.normal(0.0, 38.0, size=(bg_h, bg_w)), sigma=1.1)
    for _ in range(140):
        rh = int(rng.integers(8, 28))
        rw = int(rng.integers(10, 34))
        r0 = int(rng.integers(4, bg_h - rh - 4))
        c0 = int(rng.integers(4, bg_w - rw - 4))
        val = float(rng.choice([25.0, 60.0, 195.0, 235.0]))
        bg[r0 : r0 + rh, c0 : c0 + rw] = 0.25 * bg[r0 : r0 + rh, c0 : c0 + rw] + 0.75 * val
    bg = np.clip(gaussian_filter(bg, sigma=0.7), 0.0, 255.0)

    # 3 foreground moving vehicles traveling coherently across the road (no wraparound teleportation!)
    fg_specs = [
        {"tid": 1, "x": 16.0, "y": 90.0, "w": 68.0, "h": 42.0, "vx": 6.8, "vy": 0.3},   # large transit bus
        {"tid": 2, "x": 88.0, "y": 112.0, "w": 46.0, "h": 30.0, "vx": 6.2, "vy": -0.2}, # overtaking sedan
        {"tid": 3, "x": 134.0, "y": 64.0, "w": 44.0, "h": 28.0, "vx": 5.8, "vy": 0.2},  # lead SUV
    ]
    fg_textures: dict[int, np.ndarray] = {}
    for sp in fg_specs:
        tex = gaussian_filter(rng.uniform(40.0, 215.0, size=(42, 68)), sigma=1.4)
        for _ in range(18):
            rh, rw = int(rng.integers(5, 14)), int(rng.integers(6, 18))
            r0, c0 = int(rng.integers(2, 42 - rh - 2)), int(rng.integers(2, 68 - rw - 2))
            tex[r0 : r0 + rh, c0 : c0 + rw] = float(rng.choice([20.0, 240.0]))
        fg_textures[sp["tid"]] = np.clip(gaussian_filter(tex, sigma=0.6), 0.0, 255.0)

    # Generate dashcam shake trajectory (realistic road bumps / pothole jolts up to +/- 14 px!)
    true_deltas_x = [0.0]
    true_deltas_y = [0.0]
    cam_xs = [0.0]
    cam_ys = [0.0]
    for f in range(1, n_frames):
        if f % 2 == 1:
            dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(10.0, 15.0))
            dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 8.0))
        else:
            dx = float(rng.uniform(-6.0, 6.0))
            dy = float(rng.uniform(-3.5, 3.5))
        if abs(cam_xs[-1] + dx) > 32.0:
            dx = -dx
        if abs(cam_ys[-1] + dy) > 18.0:
            dy = -dy
        true_deltas_x.append(dx)
        true_deltas_y.append(dy)
        cam_xs.append(cam_xs[-1] + dx)
        cam_ys.append(cam_ys[-1] + dy)

    frames_gray: list[np.ndarray] = []
    dets_by_frame: list[list[Detection]] = []
    gt_boxes_by_frame: list[list[tuple[int, tuple[float, float, float, float]]]] = []

    for f in range(n_frames):
        fg_boxes: list[tuple[float, float, float, float, int]] = []
        dets: list[Detection] = []
        gts: list[tuple[int, tuple[float, float, float, float]]] = []
        for sp in fg_specs:
            cx_w = sp["x"] + sp["vx"] * f
            cy_w = sp["y"] + sp["vy"] * f
            x1 = cx_w + cam_xs[f]
            y1 = cy_w + cam_ys[f]
            x2 = x1 + sp["w"]
            y2 = y1 + sp["h"]
            fg_boxes.append((x1, y1, x2, y2, sp["tid"]))
            box = (
                float(np.clip(x1, 0.0, W - 4.0)),
                float(np.clip(y1, 0.0, H - 4.0)),
                float(np.clip(x2, 4.0, W - 1.0)),
                float(np.clip(y2, 4.0, H - 1.0)),
            )
            dets.append(Detection(bbox=box, confidence=0.88, class_id=2))
            gts.append((sp["tid"], box))
        frames_gray.append(_render_textured_dashcam_frame(bg, cam_xs[f], cam_ys[f], H, W, fg_boxes, fg_textures, rng))
        dets_by_frame.append(dets)
        gt_boxes_by_frame.append(gts)

    # Estimate frame-to-frame camera motion via: (1) Zero CMC, (2) Naive Mean LK Flow, (3) RANSAC Pyramidal LK CMC
    err_zero: list[float] = []
    err_mean: list[float] = []
    err_ransac: list[float] = []
    inlier_ratios: list[float] = []
    corner_counts: list[int] = []
    per_frame_ms: list[float] = []

    shifts_mean: list[tuple[float, float]] = [(0.0, 0.0)]
    shifts_ransac: list[tuple[float, float]] = [(0.0, 0.0)]
    sample_vis: dict[str, Any] = {}

    for f in range(1, n_frames):
        t_step = time.perf_counter()
        pts0 = shi_tomasi_corners(frames_gray[f - 1], max_corners=140, quality_level=0.02, min_distance=9)
        pts1, valid = pyramidal_lucas_kanade(frames_gray[f - 1], frames_gray[f], pts0, levels=3, win_radius=4, n_iters=6)
        p0_v = pts0[valid]
        p1_v = pts1[valid]
        corner_counts.append(len(p0_v))

        # Naive Mean Optical Flow (corrupted by foreground moving cars!)
        if len(p0_v) > 0:
            mean_disp = np.mean(p1_v - p0_v, axis=0)
            mx, my = float(mean_disp[0]), float(mean_disp[1])
        else:
            mx, my = 0.0, 0.0

        # Robust RANSAC Background Camera Shift (rejects moving foreground cars!)
        rs = ransac_2d_camera_shift(p0_v, p1_v, inlier_thresh_px=1.5, n_iters=160, seed=seed + f)
        rx, ry = rs["dx"], rs["dy"]
        per_frame_ms.append((time.perf_counter() - t_step) * 1000.0)

        tdx, tdy = true_deltas_x[f], true_deltas_y[f]
        err_zero.append(math.hypot(tdx, tdy))
        err_mean.append(math.hypot(mx - tdx, my - tdy))
        err_ransac.append(math.hypot(rx - tdx, ry - tdy))
        inlier_ratios.append(rs["inlier_ratio"])
        shifts_mean.append((mx, my))
        shifts_ransac.append((rx, ry))

        if f == 3:
            sample_vis = {
                "frame_index": f,
                "true_shift_px": [round(tdx, 2), round(tdy, 2)],
                "mean_flow_shift_px": [round(mx, 2), round(my, 2)],
                "ransac_shift_px": [round(rx, 2), round(ry, 2)],
                "tracked_corners": len(p0_v),
                "inlier_count": rs["inlier_count"],
                "outlier_count": len(p0_v) - rs["inlier_count"],
                "inlier_ratio": rs["inlier_ratio"],
            }

    # Downstream Real-Pixel MOT Coupling: feed estimated pixel shifts into AdaptiveTracker (zero appearance)
    def _eval_tracker_with_shifts(shifts: list[tuple[float, float]] | None) -> dict[str, Any]:
        tracker = AdaptiveTracker(
            TrackerConfig(
                association="iou",
                scheduler="full",
                high_confidence=0.5,
                low_confidence=0.1,
                max_lost_seconds=1.2,
            )
        )
        prev_map: dict[int, int] = {}
        idsw = 0
        matched_tot = 0
        gt_tot = 0
        for f in range(n_frames):
            sh = shifts[f] if shifts is not None else None
            trks: list[Track] = tracker.update(dets_by_frame[f], f * 0.2, camera_shift=sh)
            for gt_id, gbox in gt_boxes_by_frame[f]:
                gt_tot += 1
                best_tid = None
                best_iou = 0.0
                for tr in trks:
                    bx = tr.bbox
                    ix1, iy1 = max(gbox[0], bx[0]), max(gbox[1], bx[1])
                    ix2, iy2 = min(gbox[2], bx[2]), min(gbox[3], bx[3])
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    area_g = max(1e-6, (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]))
                    area_p = max(1e-6, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                    iou = inter / max(1e-6, area_g + area_p - inter)
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = tr.track_id
                if best_tid is not None and best_iou >= 0.30:
                    matched_tot += 1
                    if gt_id in prev_map and prev_map[gt_id] != best_tid:
                        idsw += 1
                    prev_map[gt_id] = best_tid
        return {
            "id_switches": idsw,
            "match_rate": round(matched_tot / max(1, gt_tot), 4),
        }

    mot_zero = _eval_tracker_with_shifts(None)
    mot_mean = _eval_tracker_with_shifts(shifts_mean)
    mot_ransac = _eval_tracker_with_shifts(shifts_ransac)

    rmse_zero = float(np.sqrt(np.mean(np.square(err_zero))))
    rmse_mean = float(np.sqrt(np.mean(np.square(err_mean))))
    rmse_ransac = float(np.sqrt(np.mean(np.square(err_ransac))))

    return {
        "protocol": "drivesense-pixel-cmc-optical-flow-v1",
        "frame_size_hw": [H, W],
        "n_frames": n_frames,
        "mean_tracked_corners": round(float(np.mean(corner_counts)), 1),
        "mean_inlier_ratio": round(float(np.mean(inlier_ratios)), 4),
        "mean_cmc_ms_per_frame": round(float(np.mean(per_frame_ms)), 2),
        "methods": {
            "zero_cmc_raw": {
                "shift_rmse_px": round(rmse_zero, 3),
                "shift_max_err_px": round(float(np.max(err_zero)), 3),
                **mot_zero,
            },
            "mean_optical_flow": {
                "shift_rmse_px": round(rmse_mean, 3),
                "shift_max_err_px": round(float(np.max(err_mean)), 3),
                **mot_mean,
            },
            "ransac_pyramidal_lk_ours": {
                "shift_rmse_px": round(rmse_ransac, 3),
                "shift_max_err_px": round(float(np.max(err_ransac)), 3),
                **mot_ransac,
            },
        },
        "rmse_reduction_vs_mean_flow_pct": round((1.0 - rmse_ransac / max(1e-6, rmse_mean)) * 100.0, 1),
        "rmse_reduction_vs_zero_cmc_pct": round((1.0 - rmse_ransac / max(1e-6, rmse_zero)) * 100.0, 1),
        "shift_series": {
            "true_dx": [round(float(v), 3) for v in true_deltas_x[1:]],
            "mean_dx": [round(float(s[0]), 3) for s in shifts_mean[1:]],
            "ransac_dx": [round(float(s[0]), 3) for s in shifts_ransac[1:]],
        },
        "sample_jolt_frame": sample_vis,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


__all__ = [
    "pyramidal_lucas_kanade",
    "ransac_2d_camera_shift",
    "run_visual_cmc_benchmark",
    "shi_tomasi_corners",
]
