"""Closed-Loop Occupancy-Grid Cost-Aware A* + Cubic Spline Smoother + DARE LQR Navigator.

Unifies the canonical autonomous driving stack end-to-end in pure NumPy + SciPy:
  1. **Mapping**: Ego + RSU Bayesian Log-Odds BEV Occupancy Grids with exact Bresenham
     ray-casting and additive cooperative fusion ``L_fused = clip(L_ego + L_rsu)``.
  2. **Costmap**: ROS Nav2-style Euclidean Distance Transform (EDT) lethal + exponential
     inflation costmap.
  3. **Global Planning**: 8-connected Priority-Queue A* Search (``heapq``) with an admissible
     octile distance heuristic plus configurable EDT soft-cost penalty (eliminating wall-hugging).
  4. **Path Smoothing**: Arc-length parameterized ``scipy.interpolate.CubicSpline`` resampling
     yielding C^2 continuous heading ``yaw(s)`` and curvature ``kappa(s)``.
  5. **Closed-Loop Control**: Actuator-lag-aware Discrete-Time LQR (exact DARE) tracking the
     smoothed corridor evasion path on a nonlinear bicycle plant with steering rate saturation.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from ..cooperation.bev_occupancy_grid import (
    BayesianOccupancyGrid2D,
    OccupancyGridConfig,
    _simulate_2d_lidar_scan,
    compute_edt_inflation_costmap,
    merge_cooperative_log_odds,
)
from .path_tracking_control import (
    DiscreteLQRLateralController,
    VehicleControlParams,
    _nearest_path_point,
    _wrap_angle,
)

# 8-connected neighbor offsets: (dx, dy, step_length_in_cells)
_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def _octile_heuristic(ix: int, iy: int, gx: int, gy: int) -> float:
    """Admissible and consistent 8-connected octile distance heuristic in cell units."""
    dx = abs(gx - ix)
    dy = abs(gy - iy)
    return float(max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy))


@dataclass(frozen=True)
class AStarPlanResult:
    found: bool
    cells: list[tuple[int, int]]
    world_xy: np.ndarray
    expanded_nodes: int
    path_length_m: float
    runtime_ms: float


def plan_cost_aware_astar(
    costmap: np.ndarray,
    start_cell: tuple[int, int],
    goal_cell: tuple[int, int],
    cfg: OccupancyGridConfig,
    *,
    lethal_threshold: float = 0.99,
    soft_cost_weight: float = 6.5,
    y_drivable_min_m: float = -5.2,
    y_drivable_max_m: float = 5.2,
) -> AStarPlanResult:
    """Run 8-connected cost-aware A* on an EDT inflation costmap ``costmap[ny, nx]``."""
    t0 = time.perf_counter()
    ny, nx = costmap.shape
    sx, sy = start_cell
    gx, gy = goal_cell

    # Precompute valid drivable row bounds (stay within curb/road corridor)
    iy_min = max(0, int(math.ceil((y_drivable_min_m - cfg.y_min_m) / cfg.resolution_m)))
    iy_max = min(ny - 1, int(math.floor((y_drivable_max_m - cfg.y_min_m) / cfg.resolution_m)))

    if not (0 <= sx < nx and iy_min <= sy <= iy_max and 0 <= gx < nx and iy_min <= gy <= iy_max):
        return AStarPlanResult(False, [], np.zeros((0, 2)), 0, 0.0, (time.perf_counter() - t0) * 1000.0)

    g_score = np.full((ny, nx), np.inf, dtype=np.float64)
    closed = np.zeros((ny, nx), dtype=bool)
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    g_score[sy, sx] = 0.0
    # Min-heap items: (f_score, g_score, ix, iy)
    open_heap: list[tuple[float, float, int, int]] = [
        (_octile_heuristic(sx, sy, gx, gy), 0.0, sx, sy)
    ]
    expanded = 0

    while open_heap:
        _, cur_g, cx, cy = heapq.heappop(open_heap)
        if closed[cy, cx]:
            continue
        closed[cy, cx] = True
        expanded += 1
        if cx == gx and cy == gy:
            # Reconstruct cell path
            cells: list[tuple[int, int]] = []
            node = (gx, gy)
            while node != (sx, sy):
                cells.append(node)
                node = parent[node]
            cells.append((sx, sy))
            cells.reverse()
            pts = np.array(
                [
                    [
                        cfg.x_min_m + (ix + 0.5) * cfg.resolution_m,
                        cfg.y_min_m + (iy + 0.5) * cfg.resolution_m,
                    ]
                    for ix, iy in cells
                ],
                dtype=np.float64,
            )
            seg = np.diff(pts, axis=0)
            plen = float(np.sum(np.hypot(seg[:, 0], seg[:, 1]))) if len(seg) > 0 else 0.0
            return AStarPlanResult(True, cells, pts, expanded, plen, (time.perf_counter() - t0) * 1000.0)

        for dx, dy, step_len in _NEIGHBORS_8:
            nx_i = cx + dx
            ny_i = cy + dy
            if not (0 <= nx_i < nx and iy_min <= ny_i <= iy_max):
                continue
            if closed[ny_i, nx_i]:
                continue
            c_val = float(costmap[ny_i, nx_i])
            if c_val >= lethal_threshold:
                continue
            # Prevent diagonal corner cutting through lethal obstacles
            if dx != 0 and dy != 0:
                if float(costmap[cy, nx_i]) >= lethal_threshold or float(costmap[ny_i, cx]) >= lethal_threshold:
                    continue
            # Mild lane-center regularization keeps straight cruising centered when obstacle-free
            y_world = cfg.y_min_m + (ny_i + 0.5) * cfg.resolution_m
            center_pen = 0.025 * abs(y_world)
            step_cost = step_len * (1.0 + soft_cost_weight * c_val + center_pen)
            cand_g = cur_g + step_cost
            if cand_g < g_score[ny_i, nx_i]:
                g_score[ny_i, nx_i] = cand_g
                parent[(nx_i, ny_i)] = (cx, cy)
                f_val = cand_g + _octile_heuristic(nx_i, ny_i, gx, gy)
                heapq.heappush(open_heap, (f_val, cand_g, nx_i, ny_i))

    return AStarPlanResult(False, [], np.zeros((0, 2)), expanded, 0.0, (time.perf_counter() - t0) * 1000.0)


def smooth_astar_path_cubic_spline(
    raw_xy: np.ndarray,
    *,
    control_stride: int = 12,
    ds_m: float = 0.25,
    cruise_speed_mps: float = 8.5,
    smooth_iters: int = 90,
) -> dict[str, np.ndarray]:
    """Relax jagged 8-connected A* waypoints (elastic-band smoothing) and fit a C^2 CubicSpline."""
    if len(raw_xy) < 4:
        raise ValueError("Need at least 4 waypoints to fit a smooth cubic spline")

    # 1. Iterative elastic-band relaxation (keeps endpoints fixed, stretches 45-deg grid elbows
    #    into kinematically feasible lane-change curves within passenger-car steering-rate bounds)
    pts = np.asarray(raw_xy, dtype=np.float64).copy()
    orig = pts.copy()
    w_data = 0.025
    w_smooth = 0.46
    for _ in range(smooth_iters):
        pts[1:-1] += w_data * (orig[1:-1] - pts[1:-1]) + w_smooth * (
            pts[:-2] - 2.0 * pts[1:-1] + pts[2:]
        )

    # 2. Subsample evenly spaced control knots & fit arc-length parameterized C^2 CubicSpline
    idxs = list(range(0, len(pts) - 1, max(3, control_stride)))
    if idxs[-1] != len(pts) - 1:
        if len(pts) - 1 - idxs[-1] < max(2, control_stride // 2) and len(idxs) > 2:
            idxs[-1] = len(pts) - 1
        else:
            idxs.append(len(pts) - 1)
    ctrl = pts[idxs]

    diffs = np.diff(ctrl, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    u = np.concatenate([[0.0], np.cumsum(seg_lens)])
    keep = np.concatenate([[True], np.diff(u) > 1e-6])
    u = u[keep]
    ctrl = ctrl[keep]

    cs_x = CubicSpline(u, ctrl[:, 0], bc_type="not-a-knot")
    cs_y = CubicSpline(u, ctrl[:, 1], bc_type="not-a-knot")

    total_len = float(u[-1])
    s_new = np.arange(0.0, total_len + ds_m * 0.5, ds_m, dtype=np.float64)
    s_new = np.clip(s_new, 0.0, total_len)
    x = cs_x(s_new)
    y = cs_y(s_new)
    dx = cs_x(s_new, 1)
    dy = cs_y(s_new, 1)
    ddx = cs_x(s_new, 2)
    ddy = cs_y(s_new, 2)

    yaw = np.arctan2(dy, dx)
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-8)
    kappa = (dx * ddy - dy * ddx) / denom
    # Lateral-acceleration-capped speed profile (<= 2.0 m/s^2, floor 3.5 m/s)
    v_curv = np.sqrt(2.0 / np.maximum(np.abs(kappa), 1e-4))
    v_ref = np.maximum(3.5, np.minimum(cruise_speed_mps, v_curv))

    return {"s": s_new, "x": x, "y": y, "yaw": yaw, "kappa": kappa, "v": v_ref}


def _box_clearance_m(px: float, py: float, box: dict[str, Any], ego_radius_m: float = 0.90) -> float:
    """Exact signed surface-to-surface clearance from ego circle (radius ``ego_radius_m``) to AABB."""
    dx = max(abs(px - box["cx"]) - box["hl"], 0.0)
    dy = max(abs(py - box["cy"]) - box["hw"], 0.0)
    return float(math.hypot(dx, dy) - ego_radius_m)


def _track_smoothed_path_with_lqr(
    ref: dict[str, np.ndarray],
    boxes: list[dict[str, Any]],
    *,
    dt_s: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Run closed-loop DARE LQR lateral tracking on the bicycle plant and measure GT clearances."""
    rng = np.random.default_rng(seed)
    params = VehicleControlParams()
    lqr = DiscreteLQRLateralController(params, dt_s=dt_s)
    lqr.reset()

    x = float(ref["x"][0])
    y = float(ref["y"][0])
    yaw = float(ref["yaw"][0])
    v = float(ref["v"][0])
    delta_actual = 0.0
    hint_idx = 0

    xs: list[float] = [x]
    ys: list[float] = [y]
    ctes: list[float] = []
    steers: list[float] = []
    min_vru_clr = 1e9
    min_all_clr = 1e9
    vru_collision = False
    any_collision = False

    vru_boxes = [b for b in boxes if b["kind"] == "vru"]

    for _ in range(300):
        idx, cte_true = _nearest_path_point(x, y, ref, hint_idx)
        hint_idx = idx
        if idx >= len(ref["x"]) - 2:
            break

        # Mild realistic localization noise (2.5 cm / 0.25 deg)
        cte_meas = cte_true + float(rng.normal(0.0, 0.025))
        epsi_meas = _wrap_angle(yaw - float(ref["yaw"][idx]) + float(rng.normal(0.0, math.radians(0.25))))
        kappa_ref = float(ref["kappa"][idx])
        v_target = float(ref["v"][idx])
        v = v + float(np.clip(v_target - v, -2.5 * dt_s, 2.0 * dt_s))

        delta_cmd = lqr.compute_steering(cte_meas, epsi_meas, delta_actual, v, kappa_ref)
        # 1st-order servo lag + steering rate saturation
        max_step = params.max_steer_rate_rad_s * dt_s
        delta_target = delta_actual + (dt_s / max(dt_s, params.actuator_lag_s)) * (delta_cmd - delta_actual)
        delta_actual = float(
            np.clip(
                delta_actual + np.clip(delta_target - delta_actual, -max_step, max_step),
                -params.max_steer_rad,
                params.max_steer_rad,
            )
        )

        # 2-substep midpoint integration matching path_tracking_control.py
        sub_dt = dt_s * 0.5
        for _ in range(2):
            yaw_rate = (v / params.wheelbase_m) * math.tan(delta_actual)
            x += v * math.cos(yaw + 0.5 * yaw_rate * sub_dt) * sub_dt
            y += v * math.sin(yaw + 0.5 * yaw_rate * sub_dt) * sub_dt
            yaw = _wrap_angle(yaw + yaw_rate * sub_dt)

        xs.append(x)
        ys.append(y)
        ctes.append(abs(cte_true))
        steers.append(delta_actual)

        for b in boxes:
            c = _box_clearance_m(x, y, b)
            if c < min_all_clr:
                min_all_clr = c
            if c < 0.0:
                any_collision = True
        for vb in vru_boxes:
            cv = _box_clearance_m(x, y, vb)
            if cv < min_vru_clr:
                min_vru_clr = cv
            if cv < 0.0:
                vru_collision = True

    cte_arr = np.asarray(ctes, dtype=np.float64)
    return {
        "traj_x": [round(val, 2) for val in xs[::2]],
        "traj_y": [round(val, 2) for val in ys[::2]],
        "lqr_cte_rmse_m": round(float(np.sqrt(np.mean(cte_arr ** 2))) if len(cte_arr) else 0.0, 4),
        "lqr_cte_max_m": round(float(np.max(cte_arr)) if len(cte_arr) else 0.0, 4),
        "max_abs_kappa_1pm": round(float(np.max(np.abs(ref["kappa"]))), 4),
        "spectral_radius": round(float(lqr.last_spectral_radius), 4),
        "min_vru_clearance_m": round(float(min_vru_clr), 3),
        "min_obstacle_clearance_m": round(float(min_all_clr), 3),
        "vru_collision": bool(vru_collision),
        "any_collision": bool(any_collision),
        "steps_simulated": len(ctes),
    }


def run_grid_astar_navigation_benchmark(*, seed: int = 42) -> dict[str, Any]:
    """End-to-end Occupancy Grid -> EDT Costmap -> A* -> Cubic Spline -> DARE LQR ablation.

    Evaluates three canonical autonomous-driving navigation stacks on a bus-occluded
    urban crosswalk where a pedestrian emerges directly inside the Ego LiDAR shadow:
      1. ``ego_only_astar_edt``: Ego LiDAR occupancy grid + EDT Costmap + A* + Spline + LQR
         (physically blind to the occluded pedestrian -> cuts back into VRU envelope / collides).
      2. ``coop_astar_lethal_only``: Cooperative ``L_ego + L_rsu`` + Binary-Obstacle A*
         (no EDT soft inflation -> sees VRU, but hugs obstacle boundaries tightly with low clearance).
      3. ``coop_astar_edt_spline_lqr``: Cooperative ``L_ego + L_rsu`` + EDT Inflation Costmap +
         Cost-Aware Octile A* + C^2 Cubic Spline + DARE LQR (zero collisions, generous VRU clearance,
         smooth low curvature, centimeter-level LQR tracking).
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    cfg = OccupancyGridConfig(x_min_m=0.0, x_max_m=72.0, y_min_m=-8.0, y_max_m=10.0, resolution_m=0.5)

    ego_xy = (14.0, 0.0)
    goal_xy = (64.0, 0.0)
    rsu_xy = (56.0, 8.2)

    # Stopped transit bus in ego's left-adjacent lane physically casting a 100% LiDAR shadow
    # over two crossing pedestrians stepping out into the crosswalk at x=46.5..49.5 m.
    boxes: list[dict[str, Any]] = [
        {"name": "transit_bus", "kind": "bus", "cx": 36.0, "cy": 1.35, "hl": 5.2, "hw": 1.35},
        {"name": "vru_occluded_1", "kind": "vru", "cx": 46.8, "cy": 0.45, "hl": 0.55, "hw": 0.55},
        {"name": "vru_occluded_2", "kind": "vru", "cx": 49.4, "cy": 1.75, "hl": 0.55, "hw": 0.55},
        {"name": "curb_delivery_van", "kind": "car", "cx": 26.5, "cy": -5.6, "hl": 2.5, "hw": 0.95},
    ]

    # Build multi-scan Bayesian log-odds grids (5 static/short-window scans to stabilize occupancy)
    grid_ego = BayesianOccupancyGrid2D(cfg)
    grid_rsu = BayesianOccupancyGrid2D(cfg)
    for _ in range(5):
        ego_rays = _simulate_2d_lidar_scan(ego_xy, boxes, n_beams=300, max_range_m=58.0, rng=rng)
        rsu_rays = _simulate_2d_lidar_scan(rsu_xy, boxes, n_beams=300, max_range_m=52.0, rng=rng)
        grid_ego.update_from_rays(ego_xy, ego_rays, carve_free_space=True, apply_decay=False)
        grid_rsu.update_from_rays(rsu_xy, rsu_rays, carve_free_space=True, apply_decay=False)

    p_ego = grid_ego.occupancy_probability()
    coop_log = merge_cooperative_log_odds(grid_ego.log_odds, grid_rsu.log_odds, l_min=cfg.l_min, l_max=cfg.l_max)
    p_coop = 1.0 / (1.0 + np.exp(-np.clip(coop_log, -12.0, 12.0)))

    edt_ego = compute_edt_inflation_costmap(
        p_ego, resolution_m=cfg.resolution_m, inscribed_radius_m=1.05, inflation_radius_m=3.5, decay_rate=1.15
    )
    edt_coop = compute_edt_inflation_costmap(
        p_coop, resolution_m=cfg.resolution_m, inscribed_radius_m=1.05, inflation_radius_m=3.5, decay_rate=1.15
    )
    # Binary lethal-only map (inscribed radius only, zero soft inflation gradient)
    lethal_only_coop = (edt_coop["costmap"] >= 0.99).astype(np.float64)

    start_cell = grid_ego.world_to_cell(ego_xy[0], ego_xy[1])
    goal_cell = grid_ego.world_to_cell(goal_xy[0], goal_xy[1])

    configs = [
        ("ego_only_astar_edt", "Ego-Only Occupancy + EDT A* + LQR", edt_ego["costmap"], 6.5),
        ("coop_astar_lethal_only", "Coop (L_ego+L_rsu) Binary A* (No EDT) + LQR", lethal_only_coop, 0.0),
        ("coop_astar_edt_spline_lqr", "Coop (L_ego+L_rsu) + EDT A* + Spline + LQR (Ours)", edt_coop["costmap"], 6.5),
    ]

    methods: dict[str, dict[str, Any]] = {}
    for key, label, cmap, soft_w in configs:
        plan = plan_cost_aware_astar(
            cmap,
            start_cell,
            goal_cell,
            cfg,
            soft_cost_weight=soft_w,
            y_drivable_min_m=-4.6,
            y_drivable_max_m=5.0,
        )
        if not plan.found:
            methods[key] = {"label": label, "found": False}
            continue
        spline_ref = smooth_astar_path_cubic_spline(plan.world_xy, control_stride=12, ds_m=0.25, cruise_speed_mps=8.0)
        sim = _track_smoothed_path_with_lqr(spline_ref, boxes, seed=seed)
        vru_boxes = [b for b in boxes if b["kind"] == "vru"]
        spline_min_vru_clr = min(
            _box_clearance_m(float(sx_i), float(sy_i), vb)
            for sx_i, sy_i in zip(spline_ref["x"], spline_ref["y"])
            for vb in vru_boxes
        )
        methods[key] = {
            "label": label,
            "found": True,
            "astar_expanded_nodes": plan.expanded_nodes,
            "astar_runtime_ms": round(plan.runtime_ms, 3),
            "path_length_m": round(plan.path_length_m, 2),
            "spline_min_vru_clearance_m": round(float(spline_min_vru_clr), 3),
            "raw_astar_x": [round(float(v), 2) for v in plan.world_xy[::2, 0]],
            "raw_astar_y": [round(float(v), 2) for v in plan.world_xy[::2, 1]],
            "spline_x": [round(float(v), 2) for v in spline_ref["x"][::4]],
            "spline_y": [round(float(v), 2) for v in spline_ref["y"][::4]],
            **sim,
        }

    m_ego = methods["ego_only_astar_edt"]
    m_bin = methods["coop_astar_lethal_only"]
    m_ours = methods["coop_astar_edt_spline_lqr"]

    return {
        "protocol": "drivesense-grid-astar-spline-lqr-v1",
        "grid_shape": [cfg.ny, cfg.nx],
        "resolution_m": cfg.resolution_m,
        "bounds": [cfg.x_min_m, cfg.x_max_m, cfg.y_min_m, cfg.y_max_m],
        "ego_start_xy": list(ego_xy),
        "goal_xy": list(goal_xy),
        "rsu_xy": list(rsu_xy),
        "boxes": boxes,
        "methods": methods,
        "summary": {
            "ego_only_vru_collision": bool(m_ego.get("vru_collision", False)),
            "ego_only_min_vru_clearance_m": float(m_ego.get("min_vru_clearance_m", 0.0)),
            "coop_binary_min_vru_clearance_m": float(m_bin.get("min_vru_clearance_m", 0.0)),
            "coop_edt_vru_collision": bool(m_ours.get("vru_collision", False)),
            "coop_edt_min_vru_clearance_m": float(m_ours.get("min_vru_clearance_m", 0.0)),
            "coop_edt_lqr_cte_rmse_m": float(m_ours.get("lqr_cte_rmse_m", 0.0)),
            "coop_edt_astar_runtime_ms": float(m_ours.get("astar_runtime_ms", 0.0)),
            "clearance_gain_vs_ego_m": round(
                float(m_ours.get("min_vru_clearance_m", 0.0)) - float(m_ego.get("min_vru_clearance_m", 0.0)), 3
            ),
            "clearance_gain_vs_binary_astar_m": round(
                float(m_ours.get("min_vru_clearance_m", 0.0)) - float(m_bin.get("min_vru_clearance_m", 0.0)), 3
            ),
        },
        "visual_grids_ds2": {
            "ego_costmap_ds2": np.round(edt_ego["costmap"][::2, ::2], 2).tolist(),
            "coop_costmap_ds2": np.round(edt_coop["costmap"][::2, ::2], 2).tolist(),
        },
        "total_runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "AStarPlanResult",
    "plan_cost_aware_astar",
    "run_grid_astar_navigation_benchmark",
    "smooth_astar_path_cubic_spline",
]
