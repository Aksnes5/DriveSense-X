"""Bayesian Log-Odds BEV Occupancy Grid Mapping, Bresenham Ray-Casting, EDT Costmap & V2I Fusion.

Implements the canonical ROS / Autoware / Probabilistic Robotics (Thrun Ch. 9) 2D BEV grid
pipeline in pure NumPy + SciPy:
  1. **Exact Bresenham Ray-Casting**: Casts every 2D LiDAR range return from sensor origin to
     hit cell, subtracting ``l_free`` along traversed free-space cells (actively carving away
     stale "ghost trails" left behind moving vehicles) and adding ``l_occ`` at hit endpoints.
  2. **Exact Multi-Agent Cooperative Log-Odds Fusion**: Because log-odds Bayesian updates are
     additive under conditional independence given the static/instantaneous scene, merging
     Ego LiDAR and Roadside Unit (RSU) occupancy maps reduces to ``L_fused = clip(L_ego + L_rsu)``.
     Pedestrians hidden inside a transit bus's ray-casting shadow (``L_ego = 0, p = 0.5``) are
     immediately illuminated by the elevated RSU (``L_rsu > 0``).
  3. **Euclidean Distance Transform (EDT) Inflation Costmap**: Computes exact metric clearance
     to every occupied cell via ``scipy.ndimage.distance_transform_edt`` for lethal + safety
     buffer costmap generation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class OccupancyGridConfig:
    x_min_m: float = 0.0
    x_max_m: float = 72.0
    y_min_m: float = -10.0
    y_max_m: float = 12.0
    resolution_m: float = 0.5
    l_occ: float = 1.85
    l_free: float = -0.65
    l_min: float = -4.2
    l_max: float = 5.0
    decay: float = 0.94  # mild temporal decay so dynamic obstacles clear smoothly

    @property
    def nx(self) -> int:
        return int(round((self.x_max_m - self.x_min_m) / self.resolution_m))

    @property
    def ny(self) -> int:
        return int(round((self.y_max_m - self.y_min_m) / self.resolution_m))


def _bresenham_line(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Exact integer Bresenham line rasterization returning grid cells from (x0, y0) to (x1, y1)."""
    cells: list[tuple[int, int]] = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    cx, cy = x0, y0
    while True:
        cells.append((cx, cy))
        if cx == x1 and cy == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return cells


class BayesianOccupancyGrid2D:
    """2D metric BEV Bayesian log-odds occupancy grid with Bresenham ray-casting."""

    def __init__(self, cfg: OccupancyGridConfig | None = None):
        self.cfg = cfg or OccupancyGridConfig()
        self.log_odds = np.zeros((self.cfg.ny, self.cfg.nx), dtype=np.float64)

    def reset(self) -> None:
        self.log_odds.fill(0.0)

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int]:
        ix = int(math.floor((x_m - self.cfg.x_min_m) / self.cfg.resolution_m))
        iy = int(math.floor((y_m - self.cfg.y_min_m) / self.cfg.resolution_m))
        return ix, iy

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.cfg.nx and 0 <= iy < self.cfg.ny

    def update_from_rays(
        self,
        origin_xy: tuple[float, float],
        hit_endpoints_xy: list[tuple[float, float, bool]],
        *,
        carve_free_space: bool = True,
        apply_decay: bool = True,
    ) -> None:
        """Update log-odds grid using sensor rays ``(x_end, y_end, is_hit)``."""
        c = self.cfg
        if apply_decay:
            self.log_odds *= c.decay
        ox, oy = self.world_to_cell(origin_xy[0], origin_xy[1])
        ox_c = max(0, min(c.nx - 1, ox))
        oy_c = max(0, min(c.ny - 1, oy))

        for ex_m, ey_m, is_hit in hit_endpoints_xy:
            ex, ey = self.world_to_cell(ex_m, ey_m)
            ex_c = max(0, min(c.nx - 1, ex))
            ey_c = max(0, min(c.ny - 1, ey))
            if carve_free_space:
                ray = _bresenham_line(ox_c, oy_c, ex_c, ey_c)
                free_cells = ray[:-1] if is_hit else ray
                for gx, gy in free_cells:
                    self.log_odds[gy, gx] = max(c.l_min, self.log_odds[gy, gx] + c.l_free)
            if is_hit and self.in_bounds(ex, ey):
                self.log_odds[ey, ex] = min(c.l_max, self.log_odds[ey, ex] + c.l_occ)

    def occupancy_probability(self) -> np.ndarray:
        """Convert log-odds ``l`` to exact occupancy probability ``p = 1 / (1 + exp(-l))``."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.log_odds, -12.0, 12.0)))


def merge_cooperative_log_odds(
    ego_log_odds: np.ndarray,
    rsu_log_odds: np.ndarray,
    *,
    l_min: float = -4.2,
    l_max: float = 5.0,
) -> np.ndarray:
    """Exact Bayesian multi-agent occupancy fusion in log-odds space (additive updates, prior l_0 = 0)."""
    return np.clip(np.asarray(ego_log_odds, dtype=np.float64) + np.asarray(rsu_log_odds, dtype=np.float64), l_min, l_max)


def compute_edt_inflation_costmap(
    occ_prob: np.ndarray,
    *,
    resolution_m: float = 0.5,
    occ_threshold: float = 0.65,
    inscribed_radius_m: float = 0.95,
    inflation_radius_m: float = 3.2,
    decay_rate: float = 1.6,
) -> dict[str, Any]:
    """Compute ROS Nav2-style Euclidean Distance Transform (EDT) safety inflation costmap in [0, 1]."""
    occ_mask = np.asarray(occ_prob, dtype=np.float64) >= occ_threshold
    if not np.any(occ_mask):
        dist_m = np.full(occ_mask.shape, 99.0, dtype=np.float64)
        cost = np.zeros(occ_mask.shape, dtype=np.float64)
    else:
        # distance_transform_edt computes Euclidean distance to the nearest 0-cell -> invert occ_mask
        dist_cells = distance_transform_edt(~occ_mask)
        dist_m = dist_cells * float(resolution_m)
        cost = np.zeros_like(dist_m)
        cost[dist_m <= inscribed_radius_m] = 1.0
        band = (dist_m > inscribed_radius_m) & (dist_m <= inflation_radius_m)
        cost[band] = np.exp(-decay_rate * (dist_m[band] - inscribed_radius_m))
    return {
        "distance_m": dist_m,
        "costmap": cost,
        "lethal_cells": int(np.sum(cost >= 0.999)),
        "inflated_cells": int(np.sum((cost > 0.05) & (cost < 0.999))),
    }


def _ray_aabb_intersect(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    min_x: float,
    max_x: float,
    min_y: float,
    max_y: float,
) -> float | None:
    """Exact slab-method 2D ray vs axis-aligned bounding box intersection returning hit distance ``t > 0``."""
    tmin, tmax = 0.0, 1e9
    if abs(dx) < 1e-10:
        if ox < min_x or ox > max_x:
            return None
    else:
        tx1 = (min_x - ox) / dx
        tx2 = (max_x - ox) / dx
        tmin = max(tmin, min(tx1, tx2))
        tmax = min(tmax, max(tx1, tx2))
    if abs(dy) < 1e-10:
        if oy < min_y or oy > max_y:
            return None
    else:
        ty1 = (min_y - oy) / dy
        ty2 = (max_y - oy) / dy
        tmin = max(tmin, min(ty1, ty2))
        tmax = min(tmax, max(ty1, ty2))
    if tmax >= max(0.25, tmin):
        return float(tmin if tmin >= 0.25 else tmax)
    return None


def _simulate_2d_lidar_scan(
    origin_xy: tuple[float, float],
    boxes: list[dict[str, Any]],
    *,
    n_beams: int = 240,
    max_range_m: float = 56.0,
    noise_std_m: float = 0.06,
    rng: np.random.Generator | None = None,
) -> list[tuple[float, float, bool]]:
    """Simulate a physically occluded 360-deg 2D LiDAR scan against axis-aligned road obstacles."""
    ox, oy = origin_xy
    angles = np.linspace(0.0, 2.0 * math.pi, n_beams, endpoint=False)
    endpoints: list[tuple[float, float, bool]] = []
    for ang in angles:
        dx, dy = math.cos(float(ang)), math.sin(float(ang))
        best_t = max_range_m
        hit = False
        for b in boxes:
            t_hit = _ray_aabb_intersect(
                ox, oy, dx, dy,
                b["cx"] - b["hl"], b["cx"] + b["hl"],
                b["cy"] - b["hw"], b["cy"] + b["hw"],
            )
            if t_hit is not None and t_hit < best_t:
                best_t = t_hit
                hit = True
        if hit and rng is not None:
            best_t = max(0.3, best_t + float(rng.normal(0.0, noise_std_m)))
        endpoints.append((ox + best_t * dx, oy + best_t * dy, hit))
    return endpoints


def _rasterize_gt_mask(boxes: list[dict[str, Any]], cfg: OccupancyGridConfig, *, pad_m: float = 0.25) -> np.ndarray:
    """Rasterize ground-truth obstacle footprints onto the BEV grid."""
    mask = np.zeros((cfg.ny, cfg.nx), dtype=bool)
    xs = cfg.x_min_m + (np.arange(cfg.nx) + 0.5) * cfg.resolution_m
    ys = cfg.y_min_m + (np.arange(cfg.ny) + 0.5) * cfg.resolution_m
    X, Y = np.meshgrid(xs, ys)
    for b in boxes:
        in_b = (
            (X >= b["cx"] - b["hl"] - pad_m)
            & (X <= b["cx"] + b["hl"] + pad_m)
            & (Y >= b["cy"] - b["hw"] - pad_m)
            & (Y <= b["cy"] + b["hw"] + pad_m)
        )
        mask |= in_b
    return mask


def _build_corridor_obstacles(step: int, dt_s: float = 0.2) -> tuple[tuple[float, float], tuple[float, float], list[dict[str, Any]]]:
    """Build dynamic bus-occluded crosswalk corridor obstacles at time step ``step``."""
    t = step * dt_s
    ego_xy = (8.0 + 4.8 * t, 0.0)
    rsu_xy = (52.0, 9.5)  # elevated roadside unit overlooking the bus-occluded crosswalk
    # Stopped/slowing transit bus in adjacent lane (y=+3.4) casting a physical LiDAR shadow over crosswalk at x=48 m
    bus = {"name": "bus", "kind": "bus", "cx": 40.5 + 0.4 * t, "cy": 3.4, "hl": 5.2, "hw": 1.35}
    # Two vulnerable road users stepping out from behind the transit bus into the crosswalk!
    # VRU 1 emerges past the bus's shadow into ego lane around t=2.6s (too late for Ego-only!)
    vru1 = {"name": "vru_occluded_1", "kind": "vru", "cx": 49.0, "cy": 4.8 - 1.30 * t, "hl": 0.55, "hw": 0.55}
    vru2 = {"name": "vru_occluded_2", "kind": "vru", "cx": 51.5, "cy": 6.2 - 0.80 * t, "hl": 0.55, "hw": 0.55}
    # Surrounding moving traffic (tests dynamic ghost-trail clearing!)
    car1 = {"name": "lead_car", "kind": "car", "cx": 26.0 + 6.5 * t, "cy": -3.2, "hl": 2.3, "hw": 0.95}
    car2 = {"name": "oncoming_car", "kind": "car", "cx": 64.0 - 7.0 * t, "cy": 7.0, "hl": 2.3, "hw": 0.95}
    return ego_xy, rsu_xy, [bus, vru1, vru2, car1, car2]


def run_bev_occupancy_grid_benchmark(
    *,
    n_steps: int = 20,
    seed: int = 42,
    include_snapshots: bool = True,
) -> dict[str, Any]:
    """Compare Static Accumulation vs Ego Ray-Cast Log-Odds vs Cooperative V2I Log-Odds (L_ego + L_rsu)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cfg = OccupancyGridConfig()

    grid_naive_static = BayesianOccupancyGrid2D(cfg)
    grid_ego = BayesianOccupancyGrid2D(cfg)
    grid_rsu = BayesianOccupancyGrid2D(cfg)

    ghost_naive: list[int] = []
    ghost_ego: list[int] = []
    ghost_coop: list[int] = []
    vru_rec_ego: list[float] = []
    vru_rec_coop: list[float] = []
    unknown_ego: list[float] = []
    unknown_coop: list[float] = []
    iou_ego: list[float] = []
    iou_coop: list[float] = []
    peak_snap: dict[str, Any] = {}
    gif_frames_data: list[dict[str, Any]] = []

    for step in range(n_steps):
        ego_xy, rsu_xy, boxes = _build_corridor_obstacles(step)
        ego_rays = _simulate_2d_lidar_scan(ego_xy, boxes, n_beams=240, max_range_m=56.0, rng=rng)
        rsu_rays = _simulate_2d_lidar_scan(rsu_xy, boxes, n_beams=240, max_range_m=48.0, rng=rng)

        # 1. Naive accumulation without free-space ray carving or decay (creates moving-car ghost trails!)
        grid_naive_static.update_from_rays(ego_xy, ego_rays, carve_free_space=False, apply_decay=False)
        # 2. Ego-only Bayesian log-odds with Bresenham ray carving
        grid_ego.update_from_rays(ego_xy, ego_rays, carve_free_space=True, apply_decay=True)
        # 3. RSU Bayesian log-odds with Bresenham ray carving -> exact additive cooperative fusion
        grid_rsu.update_from_rays(rsu_xy, rsu_rays, carve_free_space=True, apply_decay=True)
        coop_log = merge_cooperative_log_odds(grid_ego.log_odds, grid_rsu.log_odds, l_min=cfg.l_min, l_max=cfg.l_max)

        p_naive = grid_naive_static.occupancy_probability()
        p_ego = grid_ego.occupancy_probability()
        p_coop = 1.0 / (1.0 + np.exp(-np.clip(coop_log, -12.0, 12.0)))

        gt_all = _rasterize_gt_mask(boxes, cfg, pad_m=0.45)
        gt_vru = _rasterize_gt_mask([b for b in boxes if b["kind"] == "vru"], cfg, pad_m=0.45)

        occ_naive = p_naive >= 0.65
        occ_ego = p_ego >= 0.65
        occ_coop = p_coop >= 0.65

        # Dynamic ghost-trail cells: occupied cells outside current GT footprints
        ghost_naive.append(int(np.sum(occ_naive & (~gt_all))))
        ghost_ego.append(int(np.sum(occ_ego & (~gt_all))))
        ghost_coop.append(int(np.sum(occ_coop & (~gt_all))))

        # Unknown shadow fraction across the corridor (|p - 0.5| < 0.08)
        unknown_ego.append(float(np.mean(np.abs(p_ego - 0.5) < 0.08)))
        unknown_coop.append(float(np.mean(np.abs(p_coop - 0.5) < 0.08)))

        # Occluded VRU occupancy recall (fraction of VRU GT boxes detected as occupied in >= 1 cell)
        vru_boxes = [b for b in boxes if b["kind"] == "vru"]
        v_hit_ego = 0
        v_hit_coop = 0
        for vb in vru_boxes:
            m_vb = _rasterize_gt_mask([vb], cfg, pad_m=0.50)
            if np.any(occ_ego & m_vb):
                v_hit_ego += 1
            if np.any(occ_coop & m_vb):
                v_hit_coop += 1
        vru_rec_ego.append(v_hit_ego / max(1, len(vru_boxes)))
        vru_rec_coop.append(v_hit_coop / max(1, len(vru_boxes)))

        # Overall occupied-cell detection recall on GT obstacle surfaces (within sensor envelope)
        def _occ_iou(pred_m: np.ndarray) -> float:
            inter = int(np.sum(pred_m & gt_all))
            union = int(np.sum(pred_m | gt_all))
            return inter / max(1, union)

        iou_ego.append(_occ_iou(occ_ego))
        iou_coop.append(_occ_iou(occ_coop))

        # Capture the peak bus-occlusion moment (step = 8, t = 1.6s: VRUs right behind bus!)
        if step == 8:
            edt_coop = compute_edt_inflation_costmap(p_coop, resolution_m=cfg.resolution_m)
            edt_ego = compute_edt_inflation_costmap(p_ego, resolution_m=cfg.resolution_m)
            # Downsample 2x for compact JSON UI rendering (22 x 72)
            peak_snap = {
                "step": step,
                "t_s": round(step * 0.2, 1),
                "ego_xy": [round(ego_xy[0], 2), round(ego_xy[1], 2)],
                "rsu_xy": [round(rsu_xy[0], 2), round(rsu_xy[1], 2)],
                "bounds": [cfg.x_min_m, cfg.x_max_m, cfg.y_min_m, cfg.y_max_m],
                "boxes": boxes,
                "ego_prob_ds2": np.round(p_ego[::2, ::2], 2).tolist(),
                "coop_prob_ds2": np.round(p_coop[::2, ::2], 2).tolist(),
                "coop_costmap_ds2": np.round(edt_coop["costmap"][::2, ::2], 2).tolist(),
                "ego_lethal_cells": edt_ego["lethal_cells"],
                "coop_lethal_cells": edt_coop["lethal_cells"],
            }
        if include_snapshots:
            edt_step = compute_edt_inflation_costmap(p_coop, resolution_m=cfg.resolution_m)
            gif_frames_data.append(
                {
                    "step": step,
                    "t_s": round(step * 0.2, 1),
                    "ego_xy": ego_xy,
                    "rsu_xy": rsu_xy,
                    "boxes": boxes,
                    "p_ego": p_ego,
                    "p_coop": p_coop,
                    "cost_coop": edt_step["costmap"],
                }
            )

    mean_ghost_naive = float(np.mean(ghost_naive[4:]))
    mean_ghost_ego = float(np.mean(ghost_ego[4:]))
    ghost_reduction_pct = (1.0 - mean_ghost_ego / max(1e-6, mean_ghost_naive)) * 100.0

    # Evaluate VRU recall specifically during the bus-occlusion window (steps 2..13)
    occ_win_ego = float(np.mean(vru_rec_ego[2:14]))
    occ_win_coop = float(np.mean(vru_rec_coop[2:14]))

    res: dict[str, Any] = {
        "protocol": "drivesense-bayesian-bev-occupancy-v1",
        "grid_shape_yx": [cfg.ny, cfg.nx],
        "resolution_m": cfg.resolution_m,
        "n_steps": n_steps,
        "methods": {
            "naive_static_accum": {
                "mean_ghost_fp_cells": round(mean_ghost_naive, 1),
                "max_ghost_fp_cells": int(max(ghost_naive)),
                "occluded_vru_recall": round(occ_win_ego, 4),
            },
            "ego_bayesian_raycast": {
                "mean_ghost_fp_cells": round(mean_ghost_ego, 1),
                "max_ghost_fp_cells": int(max(ghost_ego)),
                "occluded_vru_recall": round(occ_win_ego, 4),
                "mean_unknown_shadow_pct": round(float(np.mean(unknown_ego)) * 100.0, 1),
                "mean_occ_iou": round(float(np.mean(iou_ego)), 4),
            },
            "cooperative_v2i_log_odds_ours": {
                "mean_ghost_fp_cells": round(float(np.mean(ghost_coop[4:])), 1),
                "max_ghost_fp_cells": int(max(ghost_coop)),
                "occluded_vru_recall": round(occ_win_coop, 4),
                "mean_unknown_shadow_pct": round(float(np.mean(unknown_coop)) * 100.0, 1),
                "mean_occ_iou": round(float(np.mean(iou_coop)), 4),
            },
        },
        "raycast_ghost_reduction_pct": round(ghost_reduction_pct, 1),
        "unknown_shadow_reduction_pct": round(
            (1.0 - float(np.mean(unknown_coop)) / max(1e-6, float(np.mean(unknown_ego)))) * 100.0, 1
        ),
        "vru_blindspot_recall_gain_pp": round((occ_win_coop - occ_win_ego) * 100.0, 1),
        "time_series": {
            "steps": list(range(n_steps)),
            "ghost_naive": ghost_naive,
            "ghost_ego": ghost_ego,
            "vru_rec_ego": [round(v, 3) for v in vru_rec_ego],
            "vru_rec_coop": [round(v, 3) for v in vru_rec_coop],
        },
        "peak_occlusion_snapshot": peak_snap,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    if include_snapshots:
        res["_gif_frames"] = gif_frames_data
    return res


def render_coop_occupancy_gif(
    output_gif: str | Path,
    *,
    n_steps: int = 18,
    seed: int = 42,
    fps: float = 4.5,
) -> dict[str, Any]:
    """Render side-by-side animated GIF of Ego-Only vs Cooperative (L_ego + L_rsu) BEV Occupancy + EDT Costmap."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    out = Path(output_gif).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    data = run_bev_occupancy_grid_benchmark(n_steps=n_steps, seed=seed, include_snapshots=True)
    frames_raw = data.pop("_gif_frames")
    ext = [0.0, 72.0, -10.0, 12.0]

    pil_frames: list[Image.Image] = []
    for fr in frames_raw:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), dpi=105, constrained_layout=True)
        fig.patch.set_facecolor("#0b111b")

        for ax, grid_p, title, show_edt in (
            (ax1, fr["p_ego"], f"Ego-Only Bayesian Log-Odds Grid (t={fr['t_s']:.1f}s)", False),
            (ax2, fr["p_coop"], f"Cooperative V2I Fusion L_ego + L_rsu + EDT (t={fr['t_s']:.1f}s)", True),
        ):
            ax.set_facecolor("#1e293b")
            # Map p in [0, 1]: 0=free (bright slate), 0.5=unknown (mid gray), 1=occupied (crimson/dark)
            ax.imshow(grid_p, origin="lower", extent=ext, cmap="RdYlBu_r", vmin=0.0, vmax=1.0, aspect="auto", alpha=0.92)
            if show_edt:
                # Overlay EDT inflation safety contour
                ax.contour(
                    fr["cost_coop"],
                    levels=[0.35, 0.90],
                    colors=["#f59e0b", "#ef4444"],
                    linewidths=[1.0, 1.5],
                    origin="lower",
                    extent=ext,
                )
            # Ego & RSU markers
            ex, ey = fr["ego_xy"]
            rx, ry = fr["rsu_xy"]
            ax.scatter([ex], [ey], s=75, color="#38bdf8", edgecolor="white", linewidth=1.2, zorder=6, label="Ego")
            ax.scatter([rx], [ry], s=85, marker="^", color="#a78bfa", edgecolor="white", linewidth=1.1, zorder=6, label="RSU")
            # Highlight occluded crossing VRUs with crisp rings
            for b in fr["boxes"]:
                if b["kind"] == "vru":
                    col = "#10b981" if show_edt else "#ef4444"
                    ax.scatter([b["cx"]], [b["cy"]], s=140, facecolors="none", edgecolors=col, linewidths=2.0, linestyle="--", zorder=7)
                elif b["kind"] == "bus":
                    ax.add_patch(
                        Rectangle((b["cx"] - b["hl"], b["cy"] - b["hw"]), 2 * b["hl"], 2 * b["hw"],
                                  fill=False, edgecolor="#fbbf24", linewidth=1.6, zorder=5)
                    )
            ax.set_xlim(0, 72)
            ax.set_ylim(-10, 12)
            ax.set_xlabel("Longitudinal x (m)", color="#cbd5e1", fontsize=8.5)
            ax.set_ylabel("Lateral y (m)", color="#cbd5e1", fontsize=8.5)
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.set_title(title, color="#f8fafc", fontsize=9.8, fontweight="bold", pad=6)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    duration_ms = int(round(1000.0 / max(1.0, fps)))
    pil_frames[0].save(out, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0, optimize=True)
    return {
        "output_gif": str(out),
        "frames_rendered": len(pil_frames),
        "bytes_written": out.stat().st_size,
        "summary": data["methods"],
    }


__all__ = [
    "BayesianOccupancyGrid2D",
    "OccupancyGridConfig",
    "compute_edt_inflation_costmap",
    "merge_cooperative_log_odds",
    "render_coop_occupancy_gif",
    "run_bev_occupancy_grid_benchmark",
]
