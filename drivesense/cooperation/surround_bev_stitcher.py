"""Real-Pixel 4-Camera 360-Degree Surround-View BEV Stitching & Cross-Camera Track Handover.

Zero-OpenCV, pure-NumPy/SciPy/Pillow multi-camera perception module implementing:
  1. Calibrated 4-camera surround rig (``Front``, ``Left``, ``Right``, ``Rear`` with ~115 deg
     horizontal FOV and true diagonal overlap zones) using full ``SE(3)`` camera extrinsics.
  2. Real-pixel textured perspective image synthesis of a dynamic 6-agent urban scene
     (4 vehicles + 2 pedestrians crossing camera FOV seams) with per-camera exposure variance.
  3. Vectorized inverse-warped ground-plane 360-degree BEV stitching comparing:
       - **Hard Nearest-Camera Stitching** (sharp photometric seams along diagonals).
       - **Smooth Distance-Weighted Feather Blending** (suppresses seam gradients & raises PSNR).
  4. Cross-camera multi-object tracking benchmark (35 frames, 5 Hz):
       - **Independent Per-Camera 2D Trackers** (breaks IDs at camera seams & emits overlap duplicates).
       - **Global 360-Degree BEV Ground-Plane Fusion + Hungarian Tracker** (eliminates overlap
         duplicates and achieves seamless cross-camera identity handover).
  5. Pure-Pillow animated multi-panel GIF exporter (4 camera views + stitched 360 BEV + HUD).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Calibrated 4-Camera SE(3) Rig & Exact Projective Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SurroundCamera:
    """Single calibrated pinhole camera in ego/vehicle frame (X=forward, Y=left, Z=up)."""

    name: str
    pos_ego: tuple[float, float, float]  # (x, y, z) in meters
    yaw_deg: float  # 0=Front(+X), +90=Left(+Y), -90=Right(-Y), 180=Rear(-X)
    pitch_deg: float = -22.0  # negative = tilted downward toward road plane
    width: int = 160
    height: int = 100
    fov_h_deg: float = 114.0
    exposure_gain: float = 1.0
    exposure_bias: float = 0.0

    @property
    def fx(self) -> float:
        return (0.5 * self.width) / math.tan(math.radians(0.5 * self.fov_h_deg))

    @property
    def fy(self) -> float:
        return self.fx

    @property
    def cx(self) -> float:
        return 0.5 * (self.width - 1)

    @property
    def cy(self) -> float:
        return 0.45 * (self.height - 1)

    def rotation_ego_to_cam_optical(self) -> np.ndarray:
        """Return 3x3 rotation matrix mapping ego vectors (X fwd, Y left, Z up) to optical (x right, y down, z fwd)."""
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        # Camera forward axis in ego frame
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        fwd = np.array([cy * cp, sy * cp, sp], dtype=np.float64)
        # World up = [0, 0, 1]; optical right = fwd x up (normalized)
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, up_w)
        right /= np.linalg.norm(right)
        # Optical down = fwd x right? Check: right x fwd = up_cam -> down = fwd x right
        down = np.cross(fwd, right)
        down /= np.linalg.norm(down)
        # Rows are optical axes [x_opt(right), y_opt(down), z_opt(fwd)]
        return np.vstack((right, down, fwd))

    def project_ego_points(self, pts_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project ``(N, 3)`` ego points into pixel ``(u, v)`` and optical depth ``z_opt``."""
        r_mat = self.rotation_ego_to_cam_optical()
        t_pos = np.asarray(self.pos_ego, dtype=np.float64)
        p_cam = (pts_ego - t_pos) @ r_mat.T
        z = p_cam[:, 2]
        valid = z > 0.25
        z_safe = np.where(valid, z, 1.0)
        u = self.cx + self.fx * (p_cam[:, 0] / z_safe)
        v = self.cy + self.fy * (p_cam[:, 1] / z_safe)
        return u, v, z

    def unproject_ground_pixel(self, u: float, v: float, ground_z: float = 0.0) -> tuple[float, float] | None:
        """Intersect pixel ray ``(u, v)`` with road plane ``Z_ego = ground_z``."""
        r_mat = self.rotation_ego_to_cam_optical()
        ray_cam = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        ray_ego = r_mat.T @ ray_cam
        if ray_ego[2] >= -1e-4:
            return None
        t = (ground_z - self.pos_ego[2]) / ray_ego[2]
        if t <= 0.2 or t > 45.0:
            return None
        hit = np.asarray(self.pos_ego, dtype=np.float64) + t * ray_ego
        return float(hit[0]), float(hit[1])


def default_surround_rig() -> list[SurroundCamera]:
    """4-camera 360-degree surround rig with realistic per-camera exposure variance."""
    return [
        SurroundCamera("front", (1.75, 0.0, 1.55), yaw_deg=0.0, pitch_deg=-21.0, exposure_gain=1.00, exposure_bias=0.0),
        SurroundCamera("left", (0.0, 0.90, 1.55), yaw_deg=90.0, pitch_deg=-23.0, exposure_gain=1.08, exposure_bias=7.0),
        SurroundCamera("right", (0.0, -0.90, 1.55), yaw_deg=-90.0, pitch_deg=-23.0, exposure_gain=0.93, exposure_bias=-6.0),
        SurroundCamera("rear", (-1.75, 0.0, 1.55), yaw_deg=180.0, pitch_deg=-21.0, exposure_gain=1.04, exposure_bias=4.0),
    ]


# ---------------------------------------------------------------------------
# Textured Ground World & Dynamic 6-Agent Multi-Camera Scene
# ---------------------------------------------------------------------------


def _ground_rgb_at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic textured urban intersection/road RGB ground surface at metric ``(X, Y)``."""
    tex = 0.5 + 0.25 * np.sin(x * 1.9 + y * 1.4) * np.cos(x * 0.7 - y * 2.1) + 0.15 * np.sin(x * 4.3 - y * 3.7)
    tex = np.clip(tex, 0.0, 1.0)
    road = 54.0 + 34.0 * tex
    # Sidewalk outside |Y| > 7.2 m (except cross-street opening |X| < 4.5 m)
    sidewalk = (np.abs(y) > 7.2) & (np.abs(x) > 4.5)
    sw_val = 112.0 + 28.0 * tex

    # Lane lines along Y = -3.6, 0.0 (dashed), +3.6 m
    dashed_center = (np.abs(y) < 0.16) & ((np.floor(x / 2.4).astype(int) % 2) == 0) & (np.abs(x) > 4.5)
    solid_edge = ((np.abs(np.abs(y) - 7.0) < 0.16) & (np.abs(x) > 4.5)) | ((np.abs(np.abs(x) - 4.6) < 0.16) & (np.abs(y) > 7.0))
    # Crosswalk zebra stripes at X in [5.4, 7.6] and [-7.6, -5.4]
    zebra = (
        ((np.abs(np.abs(x) - 6.5) < 1.1) & (np.abs(y) < 6.6) & ((np.floor((y + 6.6) / 0.85).astype(int) % 2) == 0))
    )
    # Ego vehicle footprint mask (for ground oracle reference)
    ego_body = (np.abs(x) < 2.1) & (np.abs(y) < 0.95)

    r = np.where(sidewalk, sw_val * 1.02, road)
    g = np.where(sidewalk, sw_val * 1.00, road * 1.02)
    b = np.where(sidewalk, sw_val * 0.95, road * 1.06)

    yellow = (np.abs(y) < 0.14) & ((np.floor(x / 2.4).astype(int) % 2) == 0) & (np.abs(x) > 4.5)
    r = np.where(yellow, 230.0, r)
    g = np.where(yellow, 188.0, g)
    b = np.where(yellow, 45.0, b)

    white = solid_edge | zebra
    r = np.where(white, 232.0, r)
    g = np.where(white, 235.0, g)
    b = np.where(white, 240.0, b)

    # Subtle ego hood silhouette
    r = np.where(ego_body, 32.0, r)
    g = np.where(ego_body, 42.0, g)
    b = np.where(ego_body, 58.0, b)
    return np.stack((r, g, b), axis=-1)


@dataclass
class DynamicRoadAgent:
    gt_id: int
    cls: str
    length: float
    width: float
    height: float
    rgb: tuple[float, float, float]
    embed: np.ndarray
    # Parametric trajectory function: (x, y, vx, vy, yaw)
    x0: float
    y0: float
    vx: float
    vy: float
    orbit_radius: float = 0.0
    orbit_omega: float = 0.0
    orbit_phase: float = 0.0

    def state_at(self, t: float) -> tuple[float, float, float, float, float]:
        if self.orbit_radius > 0.0:
            ang = self.orbit_phase + self.orbit_omega * t
            x = self.x0 + self.orbit_radius * math.cos(ang)
            y = self.y0 + self.orbit_radius * math.sin(ang)
            vx = -self.orbit_radius * self.orbit_omega * math.sin(ang)
            vy = self.orbit_radius * self.orbit_omega * math.cos(ang)
            yaw = math.atan2(vy, vx)
            return x, y, vx, vy, yaw
        x = self.x0 + self.vx * t
        y = self.y0 + self.vy * t
        yaw = math.atan2(self.vy, self.vx)
        return x, y, self.vx, self.vy, yaw


def build_surround_agents(*, seed: int = 19) -> list[DynamicRoadAgent]:
    """Build 6 agents whose paths actively traverse across all 4 camera seams & overlap zones."""
    rng = np.random.default_rng(seed)

    def _unit_emb() -> np.ndarray:
        v = rng.normal(0.0, 1.0, size=16)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float64)

    return [
        # 1. Left-lane overtaking sedan: Rear -> Left -> Front (crosses 2 camera seams!)
        DynamicRoadAgent(1, "car", 4.2, 1.85, 1.48, (56, 175, 224), _unit_emb(), x0=-11.5, y0=4.2, vx=3.4, vy=0.0),
        # 2. Right-lane oncoming/passing SUV: Front -> Right -> Rear (crosses 2 camera seams!)
        DynamicRoadAgent(2, "car", 4.5, 1.95, 1.62, (238, 146, 52), _unit_emb(), x0=11.0, y0=-4.2, vx=-3.2, vy=0.0),
        # 3. Orbiting urban cyclist/scooter sweeping through Front -> Left -> Rear -> Right!
        DynamicRoadAgent(3, "rider", 1.8, 0.75, 1.65, (64, 210, 140), _unit_emb(), x0=0.0, y0=0.0, vx=0.0, vy=0.0,
                         orbit_radius=7.8, orbit_omega=0.58, orbit_phase=0.25),
        # 4. Crosswalk pedestrian moving Left -> Front -> Right across front crosswalk!
        DynamicRoadAgent(4, "ped", 0.65, 0.65, 1.72, (232, 76, 92), _unit_emb(), x0=6.5, y0=6.2, vx=0.0, vy=-1.85),
        # 5. Rear-crosswalk pedestrian moving Right -> Rear -> Left
        DynamicRoadAgent(5, "ped", 0.65, 0.65, 1.70, (192, 110, 240), _unit_emb(), x0=-6.5, y0=-5.4, vx=0.0, vy=1.65),
        # 6. Turning delivery van sweeping Right -> Front
        DynamicRoadAgent(6, "van", 5.2, 2.10, 2.20, (245, 206, 72), _unit_emb(), x0=0.0, y0=0.0, vx=0.0, vy=0.0,
                         orbit_radius=10.6, orbit_omega=-0.38, orbit_phase=-0.45),
    ]


def render_camera_view(
    cam: SurroundCamera,
    agents: list[DynamicRoadAgent],
    t: float,
    *,
    rng: np.random.Generator,
    noise_std: float = 1.6,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render real-pixel RGB image for ``cam`` and extract visible 2D agent detections."""
    h, w = cam.height, cam.width
    yy, xx = np.mgrid[0:h, 0:w]
    r_mat = cam.rotation_ego_to_cam_optical()
    rays_cam = np.stack(((xx - cam.cx) / cam.fx, (yy - cam.cy) / cam.fy, np.ones_like(xx, dtype=np.float64)), axis=-1)
    rays_ego = rays_cam @ r_mat  # equivalent to (r_mat.T @ ray_cam) row-wise

    # Intersect rays with road plane Z_ego = 0
    rz = rays_ego[:, :, 2]
    gnd_hit = rz < -0.025
    t_ray = np.where(gnd_hit, -cam.pos_ego[2] / np.where(gnd_hit, rz, -1.0), 40.0)
    gnd_hit &= (t_ray > 0.3) & (t_ray < 38.0)
    gx = cam.pos_ego[0] + t_ray * rays_ego[:, :, 0]
    gy = cam.pos_ego[1] + t_ray * rays_ego[:, :, 1]

    # Sky background above horizon
    sky_grad = np.clip(145.0 + 55.0 * (1.0 - yy / max(1.0, float(h))), 110.0, 210.0)
    img = np.stack((sky_grad * 0.84, sky_grad * 0.93, np.minimum(245.0, sky_grad * 1.07)), axis=-1)
    gnd_rgb = _ground_rgb_at(gx, gy)
    img = np.where(gnd_hit[:, :, None], gnd_rgb, img)

    # Project visible dynamic agents onto perspective image & record noisy 2D boxes + ground contact
    detections: list[dict[str, Any]] = []
    agent_states = []
    for ag in agents:
        ax, ay, avx, avy, ayaw = ag.state_at(t)
        dist = math.hypot(ax - cam.pos_ego[0], ay - cam.pos_ego[1])
        agent_states.append((dist, ag, ax, ay, ayaw))

    # Paint far-to-near
    for dist, ag, ax, ay, ayaw in sorted(agent_states, key=lambda item: -item[0]):
        if dist < 1.8 or dist > 26.0:
            continue
        hl, hw = 0.5 * ag.length, 0.5 * ag.width
        c, s = math.cos(ayaw), math.sin(ayaw)
        corners_local = np.array([
            [hl, hw, 0.0], [hl, -hw, 0.0], [-hl, -hw, 0.0], [-hl, hw, 0.0],
            [hl, hw, ag.height], [hl, -hw, ag.height], [-hl, -hw, ag.height], [-hl, hw, ag.height],
        ])
        rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        corners_ego = corners_local @ rot_z.T + np.array([ax, ay, 0.0])
        u, v, z = cam.project_ego_points(corners_ego)
        if not np.all(z > 0.6):
            continue
        u1, u2 = float(np.min(u)), float(np.max(u))
        v1, v2 = float(np.min(v)), float(np.max(v))
        # Must overlap image frame meaningfully
        u1_c, u2_c = max(0.0, u1), min(float(w - 1), u2)
        v1_c, v2_c = max(0.0, v1), min(float(h - 1), v2)
        if (u2_c - u1_c) < 5.0 or (v2_c - v1_c) < 5.0:
            continue

        # Paint agent body box into perspective view
        mask = (xx >= u1_c) & (xx <= u2_c) & (yy >= v1_c) & (yy <= v2_c)
        if np.any(mask):
            for ch in range(3):
                img[:, :, ch] = np.where(mask, ag.rgb[ch], img[:, :, ch])
            # Simple dark windshield band on upper third
            ws = mask & (yy >= v1_c + 0.14 * (v2_c - v1_c)) & (yy <= v1_c + 0.44 * (v2_c - v1_c))
            for ch in range(3):
                img[:, :, ch] = np.where(ws, 36.0 + 6.0 * ch, img[:, :, ch])

        # Project exact ground-contact center (ax, ay, 0) + small pixel measurement noise
        uc_arr, vc_arr, zc_arr = cam.project_ego_points(np.array([[ax, ay, 0.0]]))
        if zc_arr[0] <= 0.6:
            continue
        uc_meas = float(uc_arr[0] + rng.normal(0.0, 0.45))
        vc_meas = float(vc_arr[0] + rng.normal(0.0, 0.45))
        if not (2.0 <= uc_meas <= w - 3.0 and 2.0 <= vc_meas <= h - 3.0):
            continue
        emb_noisy = ag.embed + rng.normal(0.0, 0.12, size=ag.embed.shape)
        emb_noisy /= np.linalg.norm(emb_noisy) + 1e-8
        detections.append({
            "camera": cam.name,
            "gt_id": ag.gt_id,
            "cls": ag.cls,
            "bbox_2d": [round(u1_c, 1), round(v1_c, 1), round(u2_c, 1), round(v2_c, 1)],
            "ground_uv": [uc_meas, vc_meas],
            "embedding": emb_noisy,
        })

    # Apply realistic per-camera exposure gain/bias & sensor noise
    img = img * cam.exposure_gain + cam.exposure_bias
    if noise_std > 0.0:
        img = img + rng.normal(0.0, noise_std, size=img.shape)
    return np.clip(img, 0.0, 255.0).astype(np.uint8), detections


# ---------------------------------------------------------------------------
# Vectorized Ground-Plane 360-Degree BEV Warping & Feather vs Hard Blending
# ---------------------------------------------------------------------------


def _bilinear_sample_rgb(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear RGB sampling from ``(H, W, 3)`` at float coordinates ``(u, v)``."""
    h, w, _ = img.shape
    u0 = np.clip(np.floor(u).astype(np.int32), 0, w - 2)
    v0 = np.clip(np.floor(v).astype(np.int32), 0, h - 2)
    du = np.clip(u - u0, 0.0, 1.0)[:, None]
    dv = np.clip(v - v0, 0.0, 1.0)[:, None]
    i00 = img[v0, u0].astype(np.float64)
    i10 = img[v0, u0 + 1].astype(np.float64)
    i01 = img[v0 + 1, u0].astype(np.float64)
    i11 = img[v0 + 1, u0 + 1].astype(np.float64)
    top = i00 * (1.0 - du) + i10 * du
    bot = i01 * (1.0 - du) + i11 * du
    return top * (1.0 - dv) + bot * dv


def stitch_surround_bev(
    rig: list[SurroundCamera],
    cam_images: dict[str, np.ndarray],
    *,
    bev_extent_m: float = 15.0,
    bev_size: int = 160,
) -> dict[str, Any]:
    """Warp 4 surround camera images onto a metric 360-deg BEV grid (Hard vs Feather blending)."""
    t0 = time.perf_counter()
    # BEV grid: row 0 = +X (forward up), col 0 = +Y (left) so BEV reads naturally top-down!
    xs = np.linspace(bev_extent_m, -bev_extent_m, bev_size)
    ys = np.linspace(bev_extent_m, -bev_extent_m, bev_size)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts_ego = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(bev_size * bev_size, dtype=np.float64)))
    n_pix = len(pts_ego)

    feather_accum = np.zeros((n_pix, 3), dtype=np.float64)
    weight_accum = np.zeros((n_pix, 1), dtype=np.float64)
    best_weight = np.full(n_pix, -1.0, dtype=np.float64)
    best_cam_idx = np.full(n_pix, -1, dtype=np.int32)
    hard_rgb = np.zeros((n_pix, 3), dtype=np.float64)
    cam_count = np.zeros(n_pix, dtype=np.int32)

    for c_idx, cam in enumerate(rig):
        img = cam_images[cam.name]
        u, v, z = cam.project_ego_points(pts_ego)
        valid = (z > 0.4) & (u >= 1.0) & (u <= cam.width - 2.0) & (v >= 1.0) & (v <= cam.height - 2.0)
        idx = np.flatnonzero(valid)
        if idx.size == 0:
            continue
        uv_u = u[idx]
        uv_v = v[idx]
        sampled = _bilinear_sample_rgb(img, uv_u, uv_v)

        # Smooth distance-to-border weight (0 at FOV edge -> 1 at optical center, cubed for smooth feathering)
        mx = np.minimum(uv_u, (cam.width - 1.0) - uv_u) / (0.5 * cam.width)
        my = np.minimum(uv_v, (cam.height - 1.0) - uv_v) / (0.5 * cam.height)
        w_val = np.power(np.clip(np.minimum(mx, my), 1e-4, 1.0), 2.0)

        feather_accum[idx] += sampled * w_val[:, None]
        weight_accum[idx, 0] += w_val
        cam_count[idx] += 1

        better = w_val > best_weight[idx]
        if np.any(better):
            b_idx = idx[better]
            best_weight[b_idx] = w_val[better]
            best_cam_idx[b_idx] = c_idx
            hard_rgb[b_idx] = sampled[better]

    covered = weight_accum[:, 0] > 1e-6
    feather_rgb = np.zeros_like(feather_accum)
    feather_rgb[covered] = feather_accum[covered] / weight_accum[covered]

    # Mask ego footprint cleanly
    ego_mask = (np.abs(gx.ravel()) < 2.05) & (np.abs(gy.ravel()) < 0.95)
    for buf in (hard_rgb, feather_rgb):
        buf[ego_mask] = np.array([34.0, 44.0, 62.0])

    hard_img = np.clip(hard_rgb.reshape(bev_size, bev_size, 3), 0.0, 255.0)
    feather_img = np.clip(feather_rgb.reshape(bev_size, bev_size, 3), 0.0, 255.0)
    cam_map = best_cam_idx.reshape(bev_size, bev_size)
    cov_map = covered.reshape(bev_size, bev_size) & (~ego_mask.reshape(bev_size, bev_size))
    overlap_map = (cam_count.reshape(bev_size, bev_size) >= 2) & cov_map
    stitch_ms = (time.perf_counter() - t0) * 1000.0

    # Measure seam gradient discontinuity precisely on pixels where nearest-camera index switches
    seam_h = (cam_map[:, 1:] != cam_map[:, :-1]) & cov_map[:, 1:] & cov_map[:, :-1]
    seam_v = (cam_map[1:, :] != cam_map[:-1, :]) & cov_map[1:, :] & cov_map[:-1, :]

    def _seam_grad(im: np.ndarray) -> float:
        gh = np.linalg.norm(im[:, 1:, :] - im[:, :-1, :], axis=2)[seam_h]
        gv = np.linalg.norm(im[1:, :, :] - im[:-1, :, :], axis=2)[seam_v]
        vals = np.concatenate([gh, gv])
        return float(np.mean(vals)) if vals.size else 0.0

    oracle_rgb = _ground_rgb_at(gx, gy)
    def _psnr(im: np.ndarray) -> float:
        mse = float(np.mean((im[cov_map] - oracle_rgb[cov_map]) ** 2))
        return 10.0 * math.log10((255.0 ** 2) / max(mse, 1e-6))

    hard_seam = _seam_grad(hard_img)
    feather_seam = _seam_grad(feather_img)

    return {
        "hard_bev": hard_img.astype(np.uint8),
        "feather_bev": feather_img.astype(np.uint8),
        "cam_map": cam_map,
        "coverage_pct": round(100.0 * float(np.mean(cov_map)), 2),
        "overlap_pct": round(100.0 * float(np.mean(overlap_map)), 2),
        "hard_seam_grad": round(hard_seam, 2),
        "feather_seam_grad": round(feather_seam, 2),
        "seam_reduction_pct": round(100.0 * (hard_seam - feather_seam) / max(hard_seam, 1e-6), 1),
        "hard_psnr_db": round(_psnr(hard_img), 2),
        "feather_psnr_db": round(_psnr(feather_img), 2),
        "stitch_ms": round(stitch_ms, 2),
    }


# ---------------------------------------------------------------------------
# Cross-Camera Multi-Object Tracking: Per-Camera Baseline vs Global BEV Fusion
# ---------------------------------------------------------------------------


def _run_per_camera_trackers(
    frames_dets: list[list[dict[str, Any]]],
    cam_by_name: dict[str, SurroundCamera],
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Baseline: independent per-camera 2D trackers (no cross-camera handover or overlap fusion)."""
    next_id = 1
    # cam -> list of {tid, cx, cy, missed}
    cam_tracks: dict[str, list[dict[str, Any]]] = {name: [] for name in cam_by_name}
    last_tid_by_gt: dict[int, int] = {}
    idsw = 0
    total_gt_seen = 0
    duplicate_detections = 0
    unique_tids_per_gt: dict[int, set[int]] = {}
    frame_outputs: list[list[dict[str, Any]]] = []

    for dets in frames_dets:
        by_cam: dict[str, list[dict[str, Any]]] = {name: [] for name in cam_by_name}
        for d in dets:
            by_cam[d["camera"]].append(d)

        emitted_this_frame: list[dict[str, Any]] = []
        seen_gt_this_frame: dict[int, list[int]] = {}

        for cname, cdets in by_cam.items():
            tracks = cam_tracks[cname]
            matched_t: set[int] = set()
            matched_d: set[int] = set()
            if tracks and cdets:
                cost = np.full((len(tracks), len(cdets)), 1e6)
                for ti, tr in enumerate(tracks):
                    for di, d in enumerate(cdets):
                        du = d["ground_uv"][0] - tr["u"]
                        dv = d["ground_uv"][1] - tr["v"]
                        dist_px = math.hypot(du, dv)
                        if dist_px <= 34.0:
                            cost[ti, di] = dist_px
                ri, ci = linear_sum_assignment(cost)
                for ti, di in zip(ri, ci):
                    if cost[ti, di] < 1e5:
                        matched_t.add(ti)
                        matched_d.add(di)
                        tracks[ti]["u"], tracks[ti]["v"] = cdets[di]["ground_uv"]
                        tracks[ti]["missed"] = 0
                        d = cdets[di]
                        tid = tracks[ti]["tid"]
                        gt_id = d["gt_id"]
                        seen_gt_this_frame.setdefault(gt_id, []).append(tid)
                        unique_tids_per_gt.setdefault(gt_id, set()).add(tid)
                        xy = cam_by_name[cname].unproject_ground_pixel(*d["ground_uv"])
                        if xy is not None:
                            emitted_this_frame.append({"tid": tid, "gt_id": gt_id, "xy": xy, "camera": cname})
            # Spawn new tracks for unmatched detections
            for di, d in enumerate(cdets):
                if di in matched_d:
                    continue
                tid = next_id
                next_id += 1
                tracks.append({"tid": tid, "u": d["ground_uv"][0], "v": d["ground_uv"][1], "missed": 0})
                gt_id = d["gt_id"]
                seen_gt_this_frame.setdefault(gt_id, []).append(tid)
                unique_tids_per_gt.setdefault(gt_id, set()).add(tid)
                xy = cam_by_name[cname].unproject_ground_pixel(*d["ground_uv"])
                if xy is not None:
                    emitted_this_frame.append({"tid": tid, "gt_id": gt_id, "xy": xy, "camera": cname})
            # Age out lost tracks
            kept = []
            for ti, tr in enumerate(tracks):
                if ti not in matched_t:
                    tr["missed"] += 1
                if tr["missed"] <= 2:
                    kept.append(tr)
            cam_tracks[cname] = kept

        for gt_id, tids in seen_gt_this_frame.items():
            total_gt_seen += 1
            if len(tids) > 1:
                duplicate_detections += len(tids) - 1
            primary_tid = tids[0]
            if gt_id in last_tid_by_gt and last_tid_by_gt[gt_id] != primary_tid:
                idsw += 1
            last_tid_by_gt[gt_id] = primary_tid
        frame_outputs.append(emitted_this_frame)

    mean_ids_per_gt = float(np.mean([len(s) for s in unique_tids_per_gt.values()])) if unique_tids_per_gt else 0.0
    id_consistency = float(np.mean([1.0 / max(1, len(s)) for s in unique_tids_per_gt.values()])) if unique_tids_per_gt else 0.0
    return {
        "total_gt_observations": total_gt_seen,
        "id_switches": idsw,
        "overlap_duplicate_tracks": duplicate_detections,
        "mean_unique_ids_per_agent": round(mean_ids_per_gt, 2),
        "global_id_consistency": round(id_consistency, 4),
    }, frame_outputs


def _run_global_bev_handover_tracker(
    frames_dets: list[list[dict[str, Any]]],
    cam_by_name: dict[str, SurroundCamera],
    *,
    dt: float = 0.2,
    cluster_radius_m: float = 1.45,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Global 360-deg BEV projection + overlap fusion + constant-velocity + ReID Hungarian tracker."""
    next_id = 1
    tracks: list[dict[str, Any]] = []  # {tid, x, y, vx, vy, emb, cls, missed, last_cam}
    last_tid_by_gt: dict[int, int] = {}
    idsw = 0
    seam_handovers_total = 0
    seam_handovers_preserved = 0
    total_gt_seen = 0
    duplicate_detections = 0
    unique_tids_per_gt: dict[int, set[int]] = {}
    last_cam_by_gt: dict[int, set[str]] = {}
    frame_outputs: list[list[dict[str, Any]]] = []

    for dets in frames_dets:
        # Step 1: Project all 4-camera detections onto ego metric BEV plane
        bev_obs: list[dict[str, Any]] = []
        for d in dets:
            xy = cam_by_name[d["camera"]].unproject_ground_pixel(*d["ground_uv"])
            if xy is None:
                continue
            bev_obs.append({
                "x": xy[0],
                "y": xy[1],
                "cls": d["cls"],
                "emb": d["embedding"],
                "cams": {d["camera"]},
                "gt_ids": [d["gt_id"]],
            })

        # Step 2: Cross-camera overlap fusion (merge duplicate observations within cluster_radius_m + ReID)
        fused: list[dict[str, Any]] = []
        used = [False] * len(bev_obs)
        for i in range(len(bev_obs)):
            if used[i]:
                continue
            group = [bev_obs[i]]
            used[i] = True
            for j in range(i + 1, len(bev_obs)):
                if used[j] or bev_obs[j]["cls"] != bev_obs[i]["cls"]:
                    continue
                dist = math.hypot(bev_obs[j]["x"] - bev_obs[i]["x"], bev_obs[j]["y"] - bev_obs[i]["y"])
                cos = float(np.dot(bev_obs[j]["emb"], bev_obs[i]["emb"]))
                if dist <= cluster_radius_m and cos >= 0.55:
                    group.append(bev_obs[j])
                    used[j] = True
            avg_emb = np.mean([g["emb"] for g in group], axis=0)
            avg_emb /= np.linalg.norm(avg_emb) + 1e-8
            fused.append({
                "x": float(np.mean([g["x"] for g in group])),
                "y": float(np.mean([g["y"] for g in group])),
                "cls": group[0]["cls"],
                "emb": avg_emb,
                "cams": set().union(*(g["cams"] for g in group)),
                "gt_id": group[0]["gt_ids"][0],
            })

        # Step 3: Predict global BEV tracks forward
        for tr in tracks:
            tr["x"] += tr["vx"] * dt
            tr["y"] += tr["vy"] * dt

        # Step 4: Global BEV distance + ReID cosine Hungarian assignment
        matched_t: set[int] = set()
        matched_o: set[int] = set()
        emitted: list[dict[str, Any]] = []
        seen_gt: dict[int, list[tuple[int, set[str]]]] = {}

        if tracks and fused:
            cost = np.full((len(tracks), len(fused)), 1e6)
            for ti, tr in enumerate(tracks):
                for oi, ob in enumerate(fused):
                    if tr["cls"] != ob["cls"]:
                        continue
                    dist = math.hypot(ob["x"] - tr["x"], ob["y"] - tr["y"])
                    cos_dist = 1.0 - float(np.dot(ob["emb"], tr["emb"]))
                    if dist <= 3.2 and cos_dist <= 0.50:
                        cost[ti, oi] = 0.65 * (dist / 3.2) + 0.35 * cos_dist
            ri, ci = linear_sum_assignment(cost)
            for ti, oi in zip(ri, ci):
                if cost[ti, oi] < 1e5:
                    matched_t.add(ti)
                    matched_o.add(oi)
                    tr = tracks[ti]
                    ob = fused[oi]
                    # Velocity EMA + state update
                    tr["vx"] = 0.45 * tr["vx"] + 0.55 * ((ob["x"] - tr["x"]) / dt + tr["vx"])
                    tr["vy"] = 0.45 * tr["vy"] + 0.55 * ((ob["y"] - tr["y"]) / dt + tr["vy"])
                    tr["x"], tr["y"] = ob["x"], ob["y"]
                    tr["emb"] = 0.75 * tr["emb"] + 0.25 * ob["emb"]
                    tr["emb"] /= np.linalg.norm(tr["emb"]) + 1e-8
                    tr["missed"] = 0
                    tr["cams"] = ob["cams"]
                    seen_gt.setdefault(ob["gt_id"], []).append((tr["tid"], ob["cams"]))
                    unique_tids_per_gt.setdefault(ob["gt_id"], set()).add(tr["tid"])
                    emitted.append({"tid": tr["tid"], "gt_id": ob["gt_id"], "xy": (tr["x"], tr["y"]),
                                    "vx": tr["vx"], "vy": tr["vy"], "cams": sorted(ob["cams"]), "cls": tr["cls"]})

        for oi, ob in enumerate(fused):
            if oi in matched_o:
                continue
            tid = next_id
            next_id += 1
            tracks.append({
                "tid": tid, "x": ob["x"], "y": ob["y"], "vx": 0.0, "vy": 0.0,
                "emb": ob["emb"].copy(), "cls": ob["cls"], "missed": 0, "cams": ob["cams"],
            })
            seen_gt.setdefault(ob["gt_id"], []).append((tid, ob["cams"]))
            unique_tids_per_gt.setdefault(ob["gt_id"], set()).add(tid)
            emitted.append({"tid": tid, "gt_id": ob["gt_id"], "xy": (ob["x"], ob["y"]),
                            "vx": 0.0, "vy": 0.0, "cams": sorted(ob["cams"]), "cls": ob["cls"]})

        kept = []
        for ti, tr in enumerate(tracks):
            if ti not in matched_t:
                tr["missed"] += 1
            if tr["missed"] <= 4:
                kept.append(tr)
        tracks = kept

        for gt_id, pairs in seen_gt.items():
            total_gt_seen += 1
            if len(pairs) > 1:
                duplicate_detections += len(pairs) - 1
            primary_tid, cams_now = pairs[0]
            if gt_id in last_cam_by_gt and last_cam_by_gt[gt_id] != cams_now and not (last_cam_by_gt[gt_id] & cams_now):
                seam_handovers_total += 1
                if last_tid_by_gt.get(gt_id) == primary_tid:
                    seam_handovers_preserved += 1
            elif gt_id in last_cam_by_gt and last_cam_by_gt[gt_id] != cams_now and (len(cams_now) == 1) and (cams_now != last_cam_by_gt[gt_id]):
                # Completed transition from overlap into new single camera
                seam_handovers_total += 1
                if last_tid_by_gt.get(gt_id) == primary_tid:
                    seam_handovers_preserved += 1
            if gt_id in last_tid_by_gt and last_tid_by_gt[gt_id] != primary_tid:
                idsw += 1
            last_tid_by_gt[gt_id] = primary_tid
            last_cam_by_gt[gt_id] = cams_now
        frame_outputs.append(emitted)

    mean_ids_per_gt = float(np.mean([len(s) for s in unique_tids_per_gt.values()])) if unique_tids_per_gt else 0.0
    id_consistency = float(np.mean([1.0 / max(1, len(s)) for s in unique_tids_per_gt.values()])) if unique_tids_per_gt else 0.0
    handover_rate = seam_handovers_preserved / max(1, seam_handovers_total)
    return {
        "total_gt_observations": total_gt_seen,
        "id_switches": idsw,
        "overlap_duplicate_tracks": duplicate_detections,
        "mean_unique_ids_per_agent": round(mean_ids_per_gt, 2),
        "global_id_consistency": round(id_consistency, 4),
        "seam_handovers_evaluated": seam_handovers_total,
        "seam_handover_success_rate": round(handover_rate, 4),
    }, frame_outputs


def run_surround_bev_benchmark(
    *,
    num_frames: int = 35,
    dt: float = 0.2,
    seed: int = 19,
    include_frames: bool = False,
) -> dict[str, Any]:
    """Run full 4-camera 360-deg BEV stitching & cross-camera track handover benchmark."""
    rig = default_surround_rig()
    cam_by_name = {c.name: c for c in rig}
    agents = build_surround_agents(seed=seed)
    rng = np.random.default_rng(seed)

    frames_dets: list[list[dict[str, Any]]] = []
    stitch_samples: list[dict[str, Any]] = []
    rendered_frames: list[dict[str, Any]] = []

    for f_idx in range(num_frames):
        t = f_idx * dt
        cam_imgs: dict[str, np.ndarray] = {}
        frame_d: list[dict[str, Any]] = []
        for cam in rig:
            im, dets = render_camera_view(cam, agents, t, rng=rng)
            cam_imgs[cam.name] = im
            frame_d.extend(dets)
        frames_dets.append(frame_d)

        # Stitch full 360 BEV on representative frames (or all frames if rendering GIF)
        if include_frames or f_idx in (0, num_frames // 3, (2 * num_frames) // 3, num_frames - 1):
            st = stitch_surround_bev(rig, cam_imgs, bev_extent_m=15.0, bev_size=160)
            stitch_samples.append({
                k: st[k] for k in ("coverage_pct", "overlap_pct", "hard_seam_grad", "feather_seam_grad",
                                   "seam_reduction_pct", "hard_psnr_db", "feather_psnr_db", "stitch_ms")
            })
            if include_frames:
                rendered_frames.append({"t": t, "cam_imgs": cam_imgs, "dets": frame_d, "feather_bev": st["feather_bev"]})

    per_cam_metrics, per_cam_tracks = _run_per_camera_trackers(frames_dets, cam_by_name)
    global_metrics, global_tracks = _run_global_bev_handover_tracker(frames_dets, cam_by_name, dt=dt)

    avg_stitch = {
        key: round(float(np.mean([s[key] for s in stitch_samples])), 2)
        for key in ("coverage_pct", "overlap_pct", "hard_seam_grad", "feather_seam_grad",
                    "seam_reduction_pct", "hard_psnr_db", "feather_psnr_db", "stitch_ms")
    }
    idsw_red = 100.0 * (per_cam_metrics["id_switches"] - global_metrics["id_switches"]) / max(1, per_cam_metrics["id_switches"])
    dup_red = 100.0 * (per_cam_metrics["overlap_duplicate_tracks"] - global_metrics["overlap_duplicate_tracks"]) / max(1, per_cam_metrics["overlap_duplicate_tracks"])

    out: dict[str, Any] = {
        "num_cameras": len(rig),
        "num_frames": num_frames,
        "num_agents": len(agents),
        "stitching": avg_stitch,
        "tracking": {
            "per_camera_independent": per_cam_metrics,
            "global_360_bev_fusion": global_metrics,
        },
        "summary": {
            "coverage_360_pct": avg_stitch["coverage_pct"],
            "overlap_zone_pct": avg_stitch["overlap_pct"],
            "seam_gradient_reduction_pct": avg_stitch["seam_reduction_pct"],
            "feather_psnr_db": avg_stitch["feather_psnr_db"],
            "stitch_ms_per_frame": avg_stitch["stitch_ms"],
            "per_cam_idsw": per_cam_metrics["id_switches"],
            "global_bev_idsw": global_metrics["id_switches"],
            "idsw_reduction_pct": round(idsw_red, 1),
            "per_cam_overlap_duplicates": per_cam_metrics["overlap_duplicate_tracks"],
            "global_bev_overlap_duplicates": global_metrics["overlap_duplicate_tracks"],
            "duplicate_reduction_pct": round(dup_red, 1),
            "global_id_consistency": global_metrics["global_id_consistency"],
            "seam_handover_success_rate": global_metrics["seam_handover_success_rate"],
        },
    }
    if include_frames:
        out["frames"] = rendered_frames
        out["per_cam_tracks"] = per_cam_tracks
        out["global_tracks"] = global_tracks
    return out


def render_surround_bev_gif(
    output_path: str | Path,
    *,
    num_frames: int = 24,
    seed: int = 19,
    fps: float = 5.0,
) -> dict[str, Any]:
    """Render an animated 4-camera + 360-deg BEV stitched multi-object tracking GIF (pure Pillow)."""
    res = run_surround_bev_benchmark(num_frames=num_frames, seed=seed, include_frames=True)
    frames_data = res["frames"]
    global_tracks = res["global_tracks"]
    per_cam_tracks = res["per_cam_tracks"]

    w_cam, h_cam = 160, 100
    canvas_w = w_cam * 4  # 640 px
    top_bar = 28
    cam_h = h_cam + 20
    bev_box = 300
    canvas_h = top_bar + cam_h + bev_box + 22
    palette = [
        (56, 189, 248), (251, 146, 60), (52, 211, 153),
        (248, 113, 113), (192, 132, 252), (250, 204, 21),
    ]

    trails: dict[int, list[tuple[int, int]]] = {}
    pil_frames: list[Image.Image] = []
    cam_order = ("front", "left", "right", "rear")
    extent = 15.0

    for f_idx, fdata in enumerate(frames_data):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 7),
            f"DriveSense-X 360 Surround BEV + Cross-Camera Track Handover | t={fdata['t']:.1f}s (Frame {f_idx + 1}/{len(frames_data)})",
            fill=(241, 245, 249),
        )

        # Top row: 4 live perspective camera feeds with 2D detections
        for ci, cname in enumerate(cam_order):
            x0 = ci * w_cam
            y0 = top_bar + 18
            draw.rectangle([x0 + 1, top_bar, x0 + w_cam - 2, top_bar + 17], fill=(30, 41, 59))
            draw.text((x0 + 8, top_bar + 3), f"CAM: {cname.upper()}", fill=(148, 163, 184))
            cam_pil = Image.fromarray(fdata["cam_imgs"][cname])
            canvas.paste(cam_pil, (x0, y0))
            for d in fdata["dets"]:
                if d["camera"] != cname:
                    continue
                b = d["bbox_2d"]
                col = palette[(d["gt_id"] - 1) % len(palette)]
                draw.rectangle([x0 + b[0], y0 + b[1], x0 + b[2], y0 + b[3]], outline=col, width=2)

        # Bottom-left: Stitched 360-deg Feather-Blended BEV + global fused tracks & trails
        bev_y0 = top_bar + cam_h + 8
        bev_x0 = 14
        bev_pil = Image.fromarray(fdata["feather_bev"]).resize((bev_box, bev_box), Image.Resampling.BILINEAR)
        canvas.paste(bev_pil, (bev_x0, bev_y0))
        draw.rectangle([bev_x0, bev_y0, bev_x0 + bev_box, bev_y0 + bev_box], outline=(71, 85, 105), width=2)
        # Camera FOV diagonal seam guides
        cx_b, cy_b = bev_x0 + bev_box // 2, bev_y0 + bev_box // 2
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            draw.line([cx_b, cy_b, cx_b + dx * (bev_box // 2), cy_b + dy * (bev_box // 2)], fill=(71, 85, 105), width=1)
        # Ego vehicle box
        draw.rectangle([cx_b - 9, cy_b - 20, cx_b + 9, cy_b + 20], fill=(37, 99, 235), outline=(248, 250, 252), width=2)

        for tr in global_tracks[f_idx]:
            x_m, y_m = tr["xy"]
            px = int(round(bev_x0 + ((extent - y_m) / (2.0 * extent)) * bev_box))
            py = int(round(bev_y0 + ((extent - x_m) / (2.0 * extent)) * bev_box))
            if not (bev_x0 <= px <= bev_x0 + bev_box and bev_y0 <= py <= bev_y0 + bev_box):
                continue
            col = palette[(tr["tid"] - 1) % len(palette)]
            trails.setdefault(tr["tid"], []).append((px, py))
            pts = trails[tr["tid"]][-10:]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=col, outline=(255, 255, 255), width=1)
            draw.text((px + 7, py - 6), f"G#{tr['tid']}", fill=(248, 250, 252))

        # Bottom-right: Live quantitative comparison HUD
        hx = bev_x0 + bev_box + 22
        hy = bev_y0 + 6
        draw.rectangle([hx - 6, bev_y0, canvas_w - 12, bev_y0 + bev_box], fill=(22, 32, 50), outline=(51, 65, 85), width=1)
        s = res["summary"]
        lines = [
            ("360 SURROUND BEV METRICS", (56, 189, 248)),
            (f"  Coverage / Overlap: {s['coverage_360_pct']:.1f}% / {s['overlap_zone_pct']:.1f}%", (226, 232, 240)),
            (f"  Feather Seam Drop:  -{s['seam_gradient_reduction_pct']:.1f}%", (52, 211, 153)),
            (f"  Feather BEV PSNR:   {s['feather_psnr_db']:.2f} dB", (226, 232, 240)),
            (f"  CPU Stitch Latency: {s['stitch_ms_per_frame']:.1f} ms/frame", (226, 232, 240)),
            ("", (226, 232, 240)),
            ("CROSS-CAMERA TRACK HANDOVER", (251, 191, 36)),
            (f"  Per-Cam 2D Trackers (Baseline):", (248, 113, 113)),
            (f"    ID Switches:       {s['per_cam_idsw']}", (248, 113, 113)),
            (f"    Overlap Dupes:     {s['per_cam_overlap_duplicates']}", (248, 113, 113)),
            (f"    Active This Frame: {len(per_cam_tracks[f_idx])}", (248, 113, 113)),
            ("", (226, 232, 240)),
            (f"  Global 360 BEV Fusion (Ours):", (52, 211, 153)),
            (f"    ID Switches:       {s['global_bev_idsw']} (-{s['idsw_reduction_pct']:.0f}%)", (52, 211, 153)),
            (f"    Overlap Dupes:     {s['global_bev_overlap_duplicates']} (-{s['duplicate_reduction_pct']:.0f}%)", (52, 211, 153)),
            (f"    ID Consistency:    {s['global_id_consistency'] * 100:.1f}%", (52, 211, 153)),
            (f"    Seam Handover OK:  {s['seam_handover_success_rate'] * 100:.1f}%", (52, 211, 153)),
            (f"    Fused This Frame:  {len(global_tracks[f_idx])}", (52, 211, 153)),
        ]
        for idx_l, (txt, color) in enumerate(lines):
            draw.text((hx + 4, hy + idx_l * 15), txt, fill=color)

        pil_frames.append(
            canvas.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        )

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_p,
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000.0 / fps)),
        loop=0,
        optimize=True,
    )
    return {"path": str(out_p), "frames": len(pil_frames), "bytes": out_p.stat().st_size, "summary": res["summary"]}
