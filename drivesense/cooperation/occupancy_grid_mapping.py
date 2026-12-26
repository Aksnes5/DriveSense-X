"""2D Probabilistic Occupancy Grid Mapping with Log-Odds Bayesian Fusion & V2I Blind-Spot Elimination.

Implements Thrun, Burgard & Fox (Probabilistic Robotics, Ch. 9) metric occupancy grid mapping
tailored to cooperative Ego + RSU urban road perception:
  - Exact 2D Bresenham ray-casting across dynamic road occluders (stopped buses, delivery vans,
    crossing pedestrians, parked cars)
  - Inverse sensor model in log-odds space (l_occ, l_free, clamped [l_min, l_max]) so multi-agent
    Ego + RSU-1 + RSU-2 scans fuse additively without order dependence
  - Exact Shannon Map Entropy H(M), Occupied-Cell Brier Score, and Occluded-VRU Discovery
    probability P(occ | V2I) vs P(occ | Ego-Only)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, exp, floor, hypot, log, pi, sin
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OccupancyGridConfig:
    """Metric 2D occupancy grid specification for an urban corridor / intersection."""

    x_min_m: float = 0.0
    x_max_m: float = 60.0
    y_min_m: float = -10.0
    y_max_m: float = 10.0
    resolution_m: float = 0.5
    l_occ: float = 1.65        # log-odds increment for hit endpoint (~0.84 prob per hit)
    l_free: float = -0.75      # log-odds decrement along free ray (~0.32 prob per pass)
    l_min: float = -4.5        # clamp min (~0.011 prob)
    l_max: float = 5.5         # clamp max (~0.996 prob)
    max_range_m: float = 52.0
    n_rays: int = 180


@dataclass(frozen=True)
class RoadOccluderBox:
    """Axis-aligned physical road agent footprint on the ground plane."""

    agent_id: str
    category: str
    cx_m: float
    cy_m: float
    half_l_m: float
    half_w_m: float


def bresenham_cells(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Exact integer 2D Bresenham line rasterization from ``(x0, y0)`` to ``(x1, y1)`` inclusive."""
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x += sx
        if e2 <= dx:
            err += dx
            y += sy
    return cells


class ProbabilisticOccupancyGrid:
    """Log-odds Bayesian 2D occupancy grid supporting multi-sensor Ego + V2I RSU fusion."""

    def __init__(self, cfg: OccupancyGridConfig = OccupancyGridConfig()):
        self.cfg = cfg
        self.nx = int(round((cfg.x_max_m - cfg.x_min_m) / cfg.resolution_m))
        self.ny = int(round((cfg.y_max_m - cfg.y_min_m) / cfg.resolution_m))
        self.log_odds = np.zeros((self.ny, self.nx), dtype=np.float64)

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        ix = int(floor((x_m - self.cfg.x_min_m) / self.cfg.resolution_m))
        iy = int(floor((y_m - self.cfg.y_min_m) / self.cfg.resolution_m))
        return ix, iy

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def probabilities(self) -> np.ndarray:
        """Convert log-odds map to posterior occupancy probabilities ``P(m_i = 1)``."""
        return 1.0 / (1.0 + np.exp(-self.log_odds))

    def shannon_entropy_bits(self) -> float:
        """Total binary Shannon entropy (bits) across all grid cells."""
        p = np.clip(self.probabilities(), 1e-9, 1.0 - 1e-9)
        h = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
        return float(np.sum(h))

    def integrate_scan(
        self,
        sensor_xy: tuple[float, float],
        hit_endpoints: list[tuple[float, float, bool]],
    ) -> None:
        """Update log-odds map from a 2D scan of ``(end_x, end_y, hit_obstacle)`` rays."""
        cfg = self.cfg
        sx, sy = self.world_to_cell(sensor_xy[0], sensor_xy[1])
        sx_c = max(0, min(self.nx - 1, sx))
        sy_c = max(0, min(self.ny - 1, sy))

        for ex_m, ey_m, is_hit in hit_endpoints:
            ex, ey = self.world_to_cell(ex_m, ey_m)
            ray = bresenham_cells(sx_c, sy_c, ex, ey)
            if not ray:
                continue
            free_cells = ray[:-1] if is_hit else ray
            for cx, cy in free_cells:
                if self.in_bounds(cx, cy):
                    self.log_odds[cy, cx] = max(cfg.l_min, self.log_odds[cy, cx] + cfg.l_free)
            if is_hit:
                hx, hy = ray[-1]
                if self.in_bounds(hx, hy):
                    self.log_odds[hy, hx] = min(cfg.l_max, self.log_odds[hy, hx] + cfg.l_occ)

    def fuse_remote_log_odds(self, other_log_odds: np.ndarray) -> None:
        """Exact decentralized Bayesian fusion: ``L_fused = clamp(L_local + L_remote)``."""
        self.log_odds = np.clip(self.log_odds + other_log_odds, self.cfg.l_min, self.cfg.l_max)


def build_ground_truth_occupancy(cfg: OccupancyGridConfig, boxes: list[RoadOccluderBox]) -> np.ndarray:
    """Rasterize ground-truth physical road occluders into a binary ``(ny, nx)`` grid."""
    nx = int(round((cfg.x_max_m - cfg.x_min_m) / cfg.resolution_m))
    ny = int(round((cfg.y_max_m - cfg.y_min_m) / cfg.resolution_m))
    gt = np.zeros((ny, nx), dtype=np.float64)
    xs = cfg.x_min_m + (np.arange(nx) + 0.5) * cfg.resolution_m
    ys = cfg.y_min_m + (np.arange(ny) + 0.5) * cfg.resolution_m
    xx, yy = np.meshgrid(xs, ys)
    for b in boxes:
        mask = (np.abs(xx - b.cx_m) <= b.half_l_m) & (np.abs(yy - b.cy_m) <= b.half_w_m)
        gt[mask] = 1.0
    return gt


def simulate_lidar_scan_rays(
    sensor_xy: tuple[float, float],
    gt_grid: np.ndarray,
    cfg: OccupancyGridConfig,
    *,
    fov_angles: tuple[float, float] = (-pi, pi),
    range_noise_m: float = 0.08,
    rng: np.random.Generator | None = None,
) -> list[tuple[float, float, bool]]:
    """Ray-march a 2D sensor against the ground-truth physical occupancy map."""
    ny, nx = gt_grid.shape
    a0, a1 = fov_angles
    angles = np.linspace(a0, a1, cfg.n_rays, endpoint=False)
    step = cfg.resolution_m * 0.45
    n_steps = int(cfg.max_range_m / step)
    sx, sy = float(sensor_xy[0]), float(sensor_xy[1])
    rays: list[tuple[float, float, bool]] = []

    for ang in angles:
        ca, sa = cos(float(ang)), sin(float(ang))
        hit = False
        hit_r = cfg.max_range_m
        for k in range(1, n_steps + 1):
            r = k * step
            px, py = sx + r * ca, sy + r * sa
            ix = int(floor((px - cfg.x_min_m) / cfg.resolution_m))
            iy = int(floor((py - cfg.y_min_m) / cfg.resolution_m))
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny:
                hit_r = max(step, r - step)
                break
            if gt_grid[iy, ix] > 0.5:
                hit = True
                noise = float(rng.normal(0.0, range_noise_m)) if rng is not None else 0.0
                hit_r = max(step, r + noise)
                break
        rays.append((sx + hit_r * ca, sy + hit_r * sa, hit))
    return rays


def benchmark_v2i_occupancy_grid_fusion(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Benchmark Ego-only vs Ego + 1-RSU vs Ego + Dual-RSU Bayesian Log-Odds Occupancy Grid Fusion.

    Scenario: Stopped 11 m city bus at (28 m, -1.8 m) completely shadows a crossing VRU
    at (35.5 m, -2.5 m) and an approaching cyclist at (39.5 m, -3.2 m) from the ego AV at (8 m, 0 m).
    """
    cfg = OccupancyGridConfig()
    # Physical scene with heavy multi-object urban occlusion
    boxes = [
        RoadOccluderBox("stopped_bus", "bus", cx_m=28.0, cy_m=-1.8, half_l_m=5.5, half_w_m=1.45),
        RoadOccluderBox("delivery_van", "truck", cx_m=22.0, cy_m=3.6, half_l_m=3.2, half_w_m=1.25),
        RoadOccluderBox("sedan_lead", "car", cx_m=46.0, cy_m=0.4, half_l_m=2.3, half_w_m=1.0),
        RoadOccluderBox("occluded_vru", "pedestrian", cx_m=35.8, cy_m=-2.6, half_l_m=0.65, half_w_m=0.65),
        RoadOccluderBox("occluded_cyclist", "cyclist", cx_m=40.0, cy_m=-3.4, half_l_m=0.95, half_w_m=0.55),
    ]
    gt_grid = build_ground_truth_occupancy(cfg, boxes)
    vru_mask = build_ground_truth_occupancy(cfg, [boxes[3]]) > 0.5

    ego_xy = (8.0, 0.2)
    rsu1_xy = (33.0, -8.8)   # South-side curbside RSU peeking directly behind the bus!
    rsu2_xy = (48.0, 8.8)    # North-east intersection mast RSU covering far corridor & van shadow!

    modes = ("ego_only", "ego_plus_rsu1", "ego_plus_dual_rsu_v2i")
    grouped: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    rep_maps: dict[str, Any] = {}

    for sd_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        g_ego = ProbabilisticOccupancyGrid(cfg)
        g_rsu1 = ProbabilisticOccupancyGrid(cfg)
        g_rsu2 = ProbabilisticOccupancyGrid(cfg)

        # Accumulate 3 consecutive scans per sensor (0.6 s window) to reflect realistic log-odds convergence
        for _ in range(3):
            g_ego.integrate_scan(ego_xy, simulate_lidar_scan_rays(ego_xy, gt_grid, cfg, fov_angles=(-1.25, 1.25), rng=rng))
            g_rsu1.integrate_scan(rsu1_xy, simulate_lidar_scan_rays(rsu1_xy, gt_grid, cfg, fov_angles=(0.15, pi - 0.15), rng=rng))
            g_rsu2.integrate_scan(rsu2_xy, simulate_lidar_scan_rays(rsu2_xy, gt_grid, cfg, fov_angles=(-pi + 0.15, -0.15), rng=rng))

        g_1rsu = ProbabilisticOccupancyGrid(cfg)
        g_1rsu.log_odds = g_ego.log_odds.copy()
        g_1rsu.fuse_remote_log_odds(g_rsu1.log_odds)

        g_2rsu = ProbabilisticOccupancyGrid(cfg)
        g_2rsu.log_odds = g_1rsu.log_odds.copy()
        g_2rsu.fuse_remote_log_odds(g_rsu2.log_odds)

        for name, grid in (("ego_only", g_ego), ("ego_plus_rsu1", g_1rsu), ("ego_plus_dual_rsu_v2i", g_2rsu)):
            probs = grid.probabilities()
            # Known cells: |p - 0.5| > 0.15
            unknown_ratio = float(np.mean(np.abs(probs - 0.5) <= 0.15))
            ent = grid.shannon_entropy_bits()
            brier = float(np.mean((probs - gt_grid) ** 2))
            vru_max_p = float(np.max(probs[vru_mask]))
            vru_mean_p = float(np.mean(probs[vru_mask]))
            grouped[name].append({
                "entropy_bits": ent,
                "unknown_ratio": unknown_ratio,
                "brier_score": brier,
                "occluded_vru_max_prob": vru_max_p,
                "occluded_vru_mean_prob": vru_mean_p,
                "vru_detected_gt_0_8": float(vru_max_p >= 0.80),
            })
            if sd_idx == 0:
                # Downsample 2x for compact JSON / dashboard visualization (20x60)
                rep_maps[name] = np.round(probs[::2, ::2], 3).tolist()

    summary = []
    for m in modes:
        runs = grouped[m]
        row: dict[str, Any] = {"mode": m, "n_seeds": len(seeds)}
        for k in ("entropy_bits", "unknown_ratio", "brier_score", "occluded_vru_max_prob", "occluded_vru_mean_prob", "vru_detected_gt_0_8"):
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 4)
        summary.append(row)

    ent_ego = summary[0]["entropy_bits_mean"]
    ent_v2i = summary[2]["entropy_bits_mean"]
    return {
        "protocol": "drivesense-v2i-logodds-occupancy-grid-v1",
        "grid_shape": [int(gt_grid.shape[0]), int(gt_grid.shape[1])],
        "resolution_m": cfg.resolution_m,
        "entropy_reduction_pct": round(100.0 * (1.0 - ent_v2i / max(ent_ego, 1e-6)), 1),
        "summary": summary,
        "representative_prob_maps_2x": rep_maps,
    }
