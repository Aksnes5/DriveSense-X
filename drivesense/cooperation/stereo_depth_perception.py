"""Real-Pixel Dense Stereo Disparity (Census + 4-Dir SGM + LRC) & 3D Depth Point Cloud.

Zero-OpenCV, pure-NumPy/SciPy binocular stereo vision pipeline implementing:
  1. Calibrated KITTI-geometry stereo urban road renderer (``B = 0.54 m``) producing
     textured left/right RGB pairs, dense ground-truth disparity/depth, exact stereo
     half-occlusion masks, and optional left-right auto-exposure mismatch.
  2. Three stereo correspondence algorithms evaluated head-to-head:
       - **SAD Block Matching** (5x5 raw intensity absolute differences).
       - **5x5 Census Transform + Box Aggregation** (24-bit monotonic illumination-invariant
         Hamming cost volume with uint32 bit-packing + popcount LUT).
       - **5x5 Census + 4-Direction Semi-Global Matching (SGM)** (Hirschmueller TPAMI 2008
         vectorized scanline dynamic programming with ``P1/P2`` smoothness penalties,
         sub-pixel parabola interpolation, Left-Right Consistency occlusion check, and
         background-fill + 3x3 median filter).
  3. Metric 3D triangulation (``Z = f * B / d``) with Near / Mid / Far depth error
     stratification verifying quadratic stereo depth scaling ``sigma_Z ~ Z^2 / (f * B)``.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.ndimage import median_filter, uniform_filter


@dataclass(frozen=True)
class StereoCameraRig:
    """Rectified pinhole stereo rig (KITTI-scaled geometry for fast CPU verification)."""

    width: int = 240
    height: int = 120
    focal_px: float = 180.0
    baseline_m: float = 0.54
    camera_height_m: float = 1.65
    max_disparity: int = 32

    @property
    def cx(self) -> float:
        return 0.5 * (self.width - 1)

    @property
    def cy(self) -> float:
        return 0.44 * (self.height - 1)

    def depth_to_disparity(self, depth_m: np.ndarray | float) -> np.ndarray:
        z = np.maximum(np.asarray(depth_m, dtype=np.float64), 0.5)
        return (self.focal_px * self.baseline_m) / z

    def disparity_to_depth(self, disp_px: np.ndarray | float) -> np.ndarray:
        d = np.maximum(np.asarray(disp_px, dtype=np.float64), 0.25)
        return (self.focal_px * self.baseline_m) / d

    def reproject_to_3d(
        self,
        disp_px: np.ndarray,
        valid_mask: np.ndarray | None = None,
        *,
        min_disp: float = 1.0,
        max_depth_m: float = 55.0,
    ) -> np.ndarray:
        """Triangulate valid disparity pixels into metric 3D camera coordinates ``(N, 3)`` ``[X, Y, Z]``."""
        h, w = disp_px.shape
        yy, xx = np.mgrid[0:h, 0:w]
        mask = disp_px >= min_disp
        if valid_mask is not None:
            mask &= valid_mask
        z = np.where(mask, (self.focal_px * self.baseline_m) / np.maximum(disp_px, 1e-4), 0.0)
        mask &= (z > 0.5) & (z <= max_depth_m)
        zm = z[mask]
        xm = (xx[mask] - self.cx) * zm / self.focal_px
        ym = (yy[mask] - self.cy) * zm / self.focal_px
        return np.column_stack((xm, ym, zm)).astype(np.float64)


# ---------------------------------------------------------------------------
# Textured Rectified Binocular Urban Road Scene Renderer
# ---------------------------------------------------------------------------


def _hash_texture(u: np.ndarray, v: np.ndarray, seed: int = 19) -> np.ndarray:
    """Deterministic multi-frequency procedural texture in [0, 1] for rich local correspondence."""
    a = np.sin(u * 0.43 + v * 0.29 + seed * 0.7) * np.cos(u * 0.19 - v * 0.37)
    b = np.sin(u * 1.13 - v * 0.87 + 1.3) * 0.55
    c = np.cos(u * 2.31 + v * 1.93 + 0.4) * 0.35
    return np.clip(0.5 + 0.28 * a + 0.22 * b + 0.18 * c, 0.0, 1.0)


def render_stereo_urban_scene(
    rig: StereoCameraRig = StereoCameraRig(),
    *,
    illumination_mismatch: bool = False,
    noise_std: float = 2.0,
    seed: int = 19,
) -> dict[str, Any]:
    """Render a calibrated rectified urban driving stereo pair with exact GT depth & occlusion mask.

    Both cameras observe the exact same 3D textured world (ground plane + roadside facades +
    4 textured road agents at depths 9.5 m, 12.2 m, 16.5 m, and 27.0 m), rendered independently
    from left (x=0) and right (x=+B) optical centers so true stereo half-occlusions emerge
    naturally along foreground depth discontinuities.
    """
    rng = np.random.default_rng(seed)
    h, w = rig.height, rig.width
    cy_i = int(round(rig.cy))

    # Define 4 textured 3D road objects: (name, x_center_m, z_depth_m, width_m, height_m, base_rgb)
    objects = [
        {"name": "far_suv", "x": 2.4, "z": 27.0, "w": 2.0, "h": 1.65, "rgb": (70.0, 115.0, 170.0)},
        {"name": "mid_bus", "x": -2.3, "z": 16.5, "w": 2.6, "h": 2.70, "rgb": (195.0, 145.0, 55.0)},
        {"name": "near_ped", "x": -0.55, "z": 12.2, "w": 0.75, "h": 1.72, "rgb": (195.0, 72.0, 72.0)},
        {"name": "near_sedan", "x": 1.9, "z": 9.5, "w": 1.85, "h": 1.48, "rgb": (52.0, 155.0, 138.0)},
    ]

    def _render_view(cam_x_offset_m: float) -> tuple[np.ndarray, np.ndarray]:
        img = np.zeros((h, w, 3), dtype=np.float64)
        depth = np.full((h, w), 65.0, dtype=np.float64)
        yy, xx = np.mgrid[0:h, 0:w]

        # 1. Background sky + textured roadside facades above horizon
        sky_mask = yy <= cy_i
        # Distant building band at Z = 42 m on left/right edges so upper image also has real texture
        bldg_z = 42.0
        wx_bldg = (xx - rig.cx) * bldg_z / rig.focal_px + cam_x_offset_m
        wy_bldg = (yy - rig.cy) * bldg_z / rig.focal_px
        bldg_tex = _hash_texture(wx_bldg * 2.5, wy_bldg * 2.5, seed=seed + 3)
        window_grid = ((np.floor(wx_bldg * 1.4).astype(int) % 2 == 0) & (np.floor(wy_bldg * 1.8).astype(int) % 2 == 0))
        bldg_mask = sky_mask & (np.abs(wx_bldg) > 4.5) & (yy >= int(h * 0.12))
        sky_grad = np.clip(155.0 + 45.0 * (1.0 - yy / max(1.0, float(cy_i))), 120.0, 215.0)
        img[:, :, 0] = sky_grad * 0.85
        img[:, :, 1] = sky_grad * 0.94
        img[:, :, 2] = np.minimum(245.0, sky_grad * 1.08)
        # Subtle cloud texture in sky so sky isn't degenerate
        sky_tex = _hash_texture(wx_bldg * 0.7, wy_bldg * 0.7, seed=seed + 11)
        for ch in range(3):
            img[:, :, ch] = np.where(sky_mask, img[:, :, ch] + (sky_tex - 0.5) * 28.0, img[:, :, ch])
            b_val = 75.0 + 55.0 * bldg_tex + np.where(window_grid, 42.0, -18.0)
            img[:, :, ch] = np.where(bldg_mask, b_val * (0.94 + 0.04 * ch), img[:, :, ch])
        depth = np.where(bldg_mask, bldg_z, depth)

        # 2. Ground plane (Y_cam = +camera_height_m): Z = f * H / (v - cy)
        gnd_mask = yy > cy_i + 1
        dv = np.maximum(yy - rig.cy, 1.0)
        z_gnd = np.clip((rig.focal_px * rig.camera_height_m) / dv, 4.0, 62.0)
        wx_gnd = (xx - rig.cx) * z_gnd / rig.focal_px + cam_x_offset_m
        asphalt = _hash_texture(wx_gnd * 4.2, z_gnd * 2.1, seed=seed)
        # Crisp lane lines at X = -3.6, 0.0 (dashed), +3.6 m
        lane_center = (np.abs(wx_gnd) < 0.14) & ((np.floor(z_gnd / 2.2).astype(int) % 2) == 0)
        lane_edge = (np.abs(np.abs(wx_gnd) - 3.6) < 0.14)
        curb = np.abs(wx_gnd) > 4.2
        base_road = 58.0 + 52.0 * asphalt
        sidewalk = 105.0 + 48.0 * _hash_texture(wx_gnd * 5.0, z_gnd * 3.0, seed=seed + 5)
        for ch, tint in enumerate((1.0, 1.0, 1.02)):
            pix = np.where(curb, sidewalk * tint, base_road * tint)
            pix = np.where(lane_center | lane_edge, 232.0 - 15.0 * (1.0 - asphalt), pix)
            img[:, :, ch] = np.where(gnd_mask, pix, img[:, :, ch])
        depth = np.where(gnd_mask, z_gnd, depth)

        # 3. Paint foreground textured road objects in far-to-near Z order (exact occlusion!)
        for o_idx, obj in enumerate(sorted(objects, key=lambda o: -o["z"])):
            z = obj["z"]
            x_rel = obj["x"] - cam_x_offset_m
            u_l = rig.cx + rig.focal_px * (x_rel - 0.5 * obj["w"]) / z
            u_r = rig.cx + rig.focal_px * (x_rel + 0.5 * obj["w"]) / z
            v_bot = rig.cy + rig.focal_px * rig.camera_height_m / z
            v_top = rig.cy + rig.focal_px * (rig.camera_height_m - obj["h"]) / z

            mask = (xx >= u_l) & (xx <= u_r) & (yy >= v_top) & (yy <= v_bot) & (z < depth)
            if not np.any(mask):
                continue
            # Local object coordinates in [0, 1] -> rich consistent object texture across L & R cameras
            u_loc = np.clip((xx - u_l) / max(u_r - u_l, 1e-6), 0.0, 1.0)
            v_loc = np.clip((yy - v_top) / max(v_bot - v_top, 1e-6), 0.0, 1.0)
            tex = _hash_texture(u_loc * 16.0 + o_idx * 5.0, v_loc * 14.0, seed=seed + 17 + o_idx)
            # Rear windshield + license plate / coat stripe structure for strong horizontal gradient
            windshield = (v_loc > 0.14) & (v_loc < 0.44) & (u_loc > 0.12) & (u_loc < 0.88)
            plate = (v_loc > 0.62) & (v_loc < 0.78) & (u_loc > 0.34) & (u_loc < 0.66)
            stripe = ((np.floor(u_loc * 8.0).astype(int) + np.floor(v_loc * 6.0).astype(int)) % 2 == 0)
            for ch in range(3):
                c0 = obj["rgb"][ch]
                val = c0 * (0.62 + 0.68 * tex) + np.where(stripe, 20.0, -16.0)
                val = np.where(windshield, 35.0 + 40.0 * tex, val)
                val = np.where(plate, 225.0 - 30.0 * tex, val)
                img[:, :, ch] = np.where(mask, np.clip(val, 0.0, 255.0), img[:, :, ch])
            depth = np.where(mask, z, depth)

        return np.clip(img, 0.0, 255.0), depth

    left_rgb, left_depth = _render_view(0.0)
    right_rgb, right_depth = _render_view(rig.baseline_m)

    # Exact GT disparity & exact stereo half-occlusion mask (left pixel occluded in right view)
    gt_disp = rig.depth_to_disparity(left_depth)
    yy, xx = np.mgrid[0:h, 0:w]
    u_r_proj = np.rint(xx - gt_disp).astype(int)
    in_bounds = (u_r_proj >= 0) & (u_r_proj < w)
    u_r_safe = np.clip(u_r_proj, 0, w - 1)
    # Pixel is occluded if projected right pixel falls out of FOV or belongs to a closer surface
    occ_mask = (~in_bounds) | ((left_depth - right_depth[yy, u_r_safe]) > 0.65)

    # Apply realistic sensor noise + optional auto-exposure mismatch on right camera
    if illumination_mismatch:
        right_rgb = np.clip(right_rgb * 1.24 + 19.0, 0.0, 255.0)
    if noise_std > 0.0:
        left_rgb = np.clip(left_rgb + rng.normal(0.0, noise_std, size=left_rgb.shape), 0.0, 255.0)
        right_rgb = np.clip(right_rgb + rng.normal(0.0, noise_std, size=right_rgb.shape), 0.0, 255.0)

    # BT.601 luminance grayscale for stereo matching
    left_gray = (0.299 * left_rgb[:, :, 0] + 0.587 * left_rgb[:, :, 1] + 0.114 * left_rgb[:, :, 2]).astype(np.float32)
    right_gray = (0.299 * right_rgb[:, :, 0] + 0.587 * right_rgb[:, :, 1] + 0.114 * right_rgb[:, :, 2]).astype(np.float32)

    return {
        "left_rgb": left_rgb.astype(np.uint8),
        "right_rgb": right_rgb.astype(np.uint8),
        "left_gray": left_gray,
        "right_gray": right_gray,
        "gt_depth_m": left_depth,
        "gt_disparity_px": gt_disp,
        "gt_occlusion_mask": occ_mask,
        "objects": objects,
    }


# ---------------------------------------------------------------------------
# Stereo Cost Volumes, 5x5 Census Transform, 4-Dir SGM & LRC Post-Processing
# ---------------------------------------------------------------------------

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount_u32(arr: np.ndarray) -> np.ndarray:
    b0 = _POPCOUNT_LUT[arr & 0xFF]
    b1 = _POPCOUNT_LUT[(arr >> 8) & 0xFF]
    b2 = _POPCOUNT_LUT[(arr >> 16) & 0xFF]
    b3 = _POPCOUNT_LUT[(arr >> 24) & 0xFF]
    return (b0.astype(np.float32) + b1 + b2 + b3)


def census_transform_5x5(gray: np.ndarray) -> np.ndarray:
    """Compute illumination-invariant 24-bit 5x5 Census bit-vector packed into uint32."""
    h, w = gray.shape
    padded = np.pad(gray, 2, mode="edge")
    center = gray
    code = np.zeros((h, w), dtype=np.uint32)
    bit = 0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            code |= (neighbor < center).astype(np.uint32) << np.uint32(bit)
            bit += 1
    return code


def build_sad_cost_volume(left_gray: np.ndarray, right_gray: np.ndarray, max_disp: int, win: int = 5) -> np.ndarray:
    """Build ``(H, W, D)`` 5x5 SAD block-matching cost volume."""
    h, w = left_gray.shape
    vol = np.full((h, w, max_disp), 255.0, dtype=np.float32)
    for d in range(max_disp):
        if d == 0:
            diff = np.abs(left_gray - right_gray)
        else:
            diff = np.full((h, w), 128.0, dtype=np.float32)
            diff[:, d:] = np.abs(left_gray[:, d:] - right_gray[:, : w - d])
        vol[:, :, d] = uniform_filter(diff, size=win, mode="nearest")
    return vol


def build_census_cost_volume(left_gray: np.ndarray, right_gray: np.ndarray, max_disp: int, agg_win: int = 1) -> np.ndarray:
    """Build ``(H, W, D)`` 5x5 Census Hamming-distance cost volume (optional box pre-aggregation)."""
    c_l = census_transform_5x5(left_gray)
    c_r = census_transform_5x5(right_gray)
    h, w = left_gray.shape
    vol = np.full((h, w, max_disp), 24.0, dtype=np.float32)
    for d in range(max_disp):
        if d == 0:
            ham = _popcount_u32(c_l ^ c_r)
        else:
            ham = np.full((h, w), 18.0, dtype=np.float32)
            ham[:, d:] = _popcount_u32(c_l[:, d:] ^ c_r[:, : w - d])
        if agg_win > 1:
            ham = uniform_filter(ham, size=agg_win, mode="nearest")
        vol[:, :, d] = ham
    return vol


def _sgm_pass_1d(cost_line: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Vectorized 1D SGM DP pass along axis 0 of ``(Steps, Batch, D)``."""
    steps, batch, nd = cost_line.shape
    agg = np.empty_like(cost_line)
    agg[0] = cost_line[0]
    inf = np.float32(1e6)
    for s in range(1, steps):
        prev = agg[s - 1]
        min_prev = np.min(prev, axis=1, keepdims=True)  # (Batch, 1)
        prev_minus = np.empty_like(prev)
        prev_minus[:, 0] = inf
        prev_minus[:, 1:] = prev[:, :-1] + p1
        prev_plus = np.empty_like(prev)
        prev_plus[:, -1] = inf
        prev_plus[:, :-1] = prev[:, 1:] + p1
        best = np.minimum(np.minimum(prev, prev_minus), np.minimum(prev_plus, min_prev + p2))
        agg[s] = cost_line[s] + best - min_prev
    return agg


def sgm_aggregate_4dir(cost_vol: np.ndarray, *, p1: float = 4.0, p2: float = 24.0) -> np.ndarray:
    """4-direction Semi-Global Matching dynamic programming aggregation (L->R, R->L, T->B, B->T)."""
    # Horizontal: axis 1 -> transpose to (W, H, D)
    c_lr = np.transpose(cost_vol, (1, 0, 2))
    l_lr = np.transpose(_sgm_pass_1d(c_lr, p1, p2), (1, 0, 2))
    l_rl = np.transpose(_sgm_pass_1d(c_lr[::-1], p1, p2)[::-1], (1, 0, 2))
    # Vertical: axis 0 is already (H, W, D)
    l_tb = _sgm_pass_1d(cost_vol, p1, p2)
    l_bt = _sgm_pass_1d(cost_vol[::-1], p1, p2)[::-1]
    return l_lr + l_rl + l_tb + l_bt


def _wta_subpixel(cost_vol: np.ndarray) -> np.ndarray:
    """Winner-Take-All disparity with quadratic parabola sub-pixel refinement."""
    h, w, nd = cost_vol.shape
    best_d = np.argmin(cost_vol, axis=2)
    yy, xx = np.mgrid[0:h, 0:w]
    c0 = cost_vol[yy, xx, best_d]
    d_m = np.maximum(best_d - 1, 0)
    d_p = np.minimum(best_d + 1, nd - 1)
    cm = cost_vol[yy, xx, d_m]
    cp = cost_vol[yy, xx, d_p]
    interior = (best_d > 0) & (best_d < nd - 1)
    denom = 2.0 * (cm - 2.0 * c0 + cp)
    safe = interior & (np.abs(denom) > 1e-5)
    delta = np.where(safe, np.clip((cm - cp) / np.where(safe, denom, 1.0), -0.5, 0.5), 0.0)
    return best_d.astype(np.float64) + delta


def _right_disparity_from_left_cost(cost_vol: np.ndarray) -> np.ndarray:
    """Construct right-view cost volume ``C_R(y, x, d) = C_L(y, x + d, d)`` and run WTA."""
    h, w, nd = cost_vol.shape
    c_r = np.full((h, w, nd), 1e6, dtype=np.float32)
    for d in range(nd):
        if d == 0:
            c_r[:, :, 0] = cost_vol[:, :, 0]
        else:
            c_r[:, : w - d, d] = cost_vol[:, d:, d]
    return _wta_subpixel(c_r)


def _fill_occluded_background(disp: np.ndarray, lrc_valid: np.ndarray) -> np.ndarray:
    """Fill LRC-flagged half-occlusions with minimum (background) valid horizontal neighbor."""
    h, w = disp.shape
    filled = disp.copy()
    for y in range(h):
        row_v = lrc_valid[y]
        if np.all(row_v) or not np.any(row_v):
            continue
        row_d = disp[y]
        # Nearest valid left and right neighbors
        left_val = np.full(w, np.inf)
        last = np.inf
        for x in range(w):
            if row_v[x]:
                last = row_d[x]
            left_val[x] = last
        right_val = np.full(w, np.inf)
        last = np.inf
        for x in range(w - 1, -1, -1):
            if row_v[x]:
                last = row_d[x]
            right_val[x] = last
        inv = ~row_v
        bg = np.minimum(left_val[inv], right_val[inv])
        finite_bg = np.isfinite(bg)
        idx = np.flatnonzero(inv)
        filled[y, idx[finite_bg]] = bg[finite_bg]
    return filled


def solve_stereo_methods(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    *,
    max_disp: int = 32,
) -> dict[str, dict[str, Any]]:
    """Run SAD 5x5, Census+Box 5x5, and Census+4-Dir SGM+LRC on a rectified stereo pair."""
    # 1. Raw SAD 5x5
    t0 = time.perf_counter()
    vol_sad = build_sad_cost_volume(left_gray, right_gray, max_disp, win=5)
    disp_sad = _wta_subpixel(vol_sad)
    t_sad = (time.perf_counter() - t0) * 1000.0

    # 2. Census 5x5 + Box 5x5
    t0 = time.perf_counter()
    vol_cb = build_census_cost_volume(left_gray, right_gray, max_disp, agg_win=5)
    disp_cb = _wta_subpixel(vol_cb)
    t_cb = (time.perf_counter() - t0) * 1000.0

    # 3. Census 5x5 + 4-Dir SGM + LRC + Background Fill + 3x3 Median
    t0 = time.perf_counter()
    vol_c = build_census_cost_volume(left_gray, right_gray, max_disp, agg_win=3)
    sgm_vol = sgm_aggregate_4dir(vol_c, p1=3.5, p2=22.0)
    disp_l = _wta_subpixel(sgm_vol)
    disp_r = _right_disparity_from_left_cost(sgm_vol)
    h, w = disp_l.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xr = np.rint(xx - disp_l).astype(int)
    in_b = (xr >= 0) & (xr < w)
    xr_safe = np.clip(xr, 0, w - 1)
    lrc_valid = in_b & (np.abs(disp_l - disp_r[yy, xr_safe]) <= 1.25)
    disp_filled = _fill_occluded_background(disp_l, lrc_valid)
    disp_sgm = median_filter(disp_filled, size=3)
    t_sgm = (time.perf_counter() - t0) * 1000.0

    return {
        "sad_5x5": {"disparity": disp_sad, "runtime_ms": t_sad, "lrc_valid": np.ones_like(disp_sad, dtype=bool)},
        "census_box_5x5": {"disparity": disp_cb, "runtime_ms": t_cb, "lrc_valid": np.ones_like(disp_cb, dtype=bool)},
        "census_sgm_lrc": {"disparity": disp_sgm, "runtime_ms": t_sgm, "lrc_valid": lrc_valid},
    }


def _evaluate_disparity(
    pred_disp: np.ndarray,
    gt_disp: np.ndarray,
    gt_depth: np.ndarray,
    gt_occ: np.ndarray,
    rig: StereoCameraRig,
    lrc_valid: np.ndarray,
) -> dict[str, Any]:
    """Evaluate stereo disparity & stratified metric 3D depth accuracy (excluding border margin)."""
    h, w = gt_disp.shape
    # Exclude left disparity border (first max_disp cols cannot match in right view) and top sky cap
    roi = np.zeros((h, w), dtype=bool)
    roi[int(h * 0.14) : h - 2, rig.max_disparity : w - 2] = True
    eval_mask = roi & (~gt_occ) & (gt_depth <= 45.0)

    err = np.abs(pred_disp[eval_mask] - gt_disp[eval_mask])
    disp_mae = float(np.mean(err))
    disp_rmse = float(np.sqrt(np.mean(err ** 2)))
    bad_1px = float(np.mean(err > 1.0))
    bad_2px = float(np.mean(err > 2.0))

    pred_depth = rig.disparity_to_depth(pred_disp)
    z_err = pred_depth - gt_depth
    depth_rmse = float(np.sqrt(np.mean(z_err[eval_mask] ** 2)))

    # Depth-stratified RMSE verifying quadratic stereo uncertainty scaling sigma_Z ~ Z^2 / (f * B)
    strata = {}
    for label, z_lo, z_hi in (("near_lt14m", 0.0, 14.0), ("mid_14_24m", 14.0, 24.0), ("far_gt24m", 24.0, 45.0)):
        sm = eval_mask & (gt_depth >= z_lo) & (gt_depth < z_hi)
        if np.any(sm):
            z_mid = float(np.mean(gt_depth[sm]))
            theo_1px = (z_mid ** 2) / (rig.focal_px * rig.baseline_m)
            strata[label] = {
                "pixels": int(np.sum(sm)),
                "mean_depth_m": round(z_mid, 2),
                "depth_rmse_m": round(float(np.sqrt(np.mean(z_err[sm] ** 2))), 3),
                "disp_mae_px": round(float(np.mean(np.abs(pred_disp[sm] - gt_disp[sm]))), 3),
                "theoretical_1px_depth_step_m": round(theo_1px, 3),
            }

    # LRC occlusion detection precision/recall inside ROI
    pred_occ = (~lrc_valid) & roi
    true_occ = gt_occ & roi
    tp = int(np.sum(pred_occ & true_occ))
    fp = int(np.sum(pred_occ & (~true_occ)))
    fn = int(np.sum((~pred_occ) & true_occ))
    lrc_prec = tp / max(1, tp + fp)
    lrc_rec = tp / max(1, tp + fn)
    lrc_f1 = (2.0 * lrc_prec * lrc_rec) / max(lrc_prec + lrc_rec, 1e-9)

    pts_3d = rig.reproject_to_3d(pred_disp, valid_mask=roi & lrc_valid)

    return {
        "disp_mae_px": round(disp_mae, 3),
        "disp_rmse_px": round(disp_rmse, 3),
        "bad_1px_pct": round(bad_1px * 100.0, 2),
        "bad_2px_pct": round(bad_2px * 100.0, 2),
        "depth_rmse_m": round(depth_rmse, 3),
        "depth_strata": strata,
        "lrc_occlusion_f1": round(lrc_f1, 3),
        "lrc_occlusion_recall": round(lrc_rec, 3),
        "reconstructed_3d_points": int(len(pts_3d)),
    }


def run_stereo_depth_benchmark(
    *,
    seed: int = 19,
    include_maps: bool = False,
) -> dict[str, Any]:
    """Benchmark SAD vs Census+Box vs Census+4-Dir SGM+LRC under clean & exposure-mismatched stereo."""
    rig = StereoCameraRig()
    regimes: dict[str, Any] = {}
    visual_payload: dict[str, Any] = {}

    for regime_name, mismatch in (("clean_calibrated", False), ("exposure_mismatch", True)):
        scene = render_stereo_urban_scene(rig, illumination_mismatch=mismatch, noise_std=2.2, seed=seed)
        solved = solve_stereo_methods(scene["left_gray"], scene["right_gray"], max_disp=rig.max_disparity)
        methods_out: dict[str, Any] = {}
        for m_name, m_data in solved.items():
            metrics = _evaluate_disparity(
                m_data["disparity"],
                scene["gt_disparity_px"],
                scene["gt_depth_m"],
                scene["gt_occlusion_mask"],
                rig,
                m_data["lrc_valid"],
            )
            metrics["runtime_ms"] = round(float(m_data["runtime_ms"]), 2)
            methods_out[m_name] = metrics
        regimes[regime_name] = {"methods": methods_out}
        if include_maps and regime_name == "exposure_mismatch":
            visual_payload = {
                "left_rgb": scene["left_rgb"],
                "gt_disparity_px": scene["gt_disparity_px"],
                "sad_disparity_px": solved["sad_5x5"]["disparity"],
                "sgm_disparity_px": solved["census_sgm_lrc"]["disparity"],
                "lrc_valid": solved["census_sgm_lrc"]["lrc_valid"],
                "gt_occlusion_mask": scene["gt_occlusion_mask"],
            }

    clean_m = regimes["clean_calibrated"]["methods"]
    mis_m = regimes["exposure_mismatch"]["methods"]
    sad_mis_bad = mis_m["sad_5x5"]["bad_1px_pct"]
    sgm_mis_bad = mis_m["census_sgm_lrc"]["bad_1px_pct"]
    out: dict[str, Any] = {
        "rig": {
            "resolution": [rig.width, rig.height],
            "focal_px": rig.focal_px,
            "baseline_m": rig.baseline_m,
            "max_disparity": rig.max_disparity,
        },
        "regimes": regimes,
        "summary": {
            "clean_sad_bad1_pct": clean_m["sad_5x5"]["bad_1px_pct"],
            "clean_sgm_bad1_pct": clean_m["census_sgm_lrc"]["bad_1px_pct"],
            "clean_sgm_disp_mae_px": clean_m["census_sgm_lrc"]["disp_mae_px"],
            "mismatch_sad_bad1_pct": sad_mis_bad,
            "mismatch_census_box_bad1_pct": mis_m["census_box_5x5"]["bad_1px_pct"],
            "mismatch_sgm_bad1_pct": sgm_mis_bad,
            "mismatch_bad1_reduction_pct": round(100.0 * (sad_mis_bad - sgm_mis_bad) / max(sad_mis_bad, 1e-6), 1),
            "mismatch_sad_depth_rmse_m": mis_m["sad_5x5"]["depth_rmse_m"],
            "mismatch_sgm_depth_rmse_m": mis_m["census_sgm_lrc"]["depth_rmse_m"],
            "sgm_runtime_ms": mis_m["census_sgm_lrc"]["runtime_ms"],
            "sgm_3d_points": mis_m["census_sgm_lrc"]["reconstructed_3d_points"],
        },
    }
    if include_maps:
        out["maps"] = visual_payload
    return out
