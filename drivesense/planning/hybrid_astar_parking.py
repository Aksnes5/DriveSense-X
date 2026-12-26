"""Kinodynamic Hybrid A* Motion Planner with OBB-SAT Collision Checking for Urban Curbside Maneuvering.

Implements Dolgov et al. (IJRR 2010) continuous-state Hybrid A* search over SE(2) = (x, y, yaw)
for tight non-holonomic autonomous urban pull-in / parallel curbside drop-off maneuvers:
  - Exact 4-axis Separating Axis Theorem (SAT) Oriented Bounding Box (OBB) collision checking
    for full-footprint vehicle geometry against parked cars, curb walls, and curbside VRUs
  - 6 kinodynamic bicycle motion primitives ({forward, reverse} x {-delta_max, 0, +delta_max})
    with strict minimum turning radius enforcement (R_min = L / tan(delta_max))
  - Obstacle-aware 2D Dijkstra holonomic heuristic combined with non-holonomic heading alignment
  - Compares Naive 2D Grid A* (kinematically infeasible & clips parked cars) vs Kinodynamic Hybrid A*
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from math import atan2, cos, floor, hypot, pi, sin, tan
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VehicleGeometry:
    """Mid-size urban AV / AMoD shuttle non-holonomic geometry (rear-axle reference frame)."""

    wheelbase_m: float = 2.70
    length_m: float = 4.40
    width_m: float = 1.90
    rear_overhang_m: float = 0.85   # distance from rear axle to rear bumper
    max_steer_rad: float = 0.62     # ~35.5 deg -> R_min = 3.79 m

    @property
    def center_offset_m(self) -> float:
        return 0.5 * self.length_m - self.rear_overhang_m

    @property
    def max_curvature_inv_m(self) -> float:
        return tan(self.max_steer_rad) / self.wheelbase_m


@dataclass(frozen=True)
class OBB2D:
    """2D Oriented Bounding Box parameterized by center ``(cx, cy)``, half-extents, and yaw."""

    cx: float
    cy: float
    half_l: float
    half_w: float
    yaw: float
    label: str = "obstacle"

    def corners(self) -> np.ndarray:
        c, s = cos(self.yaw), sin(self.yaw)
        lx, ly = self.half_l * c, self.half_l * s
        wx, wy = -self.half_w * s, self.half_w * c
        return np.array([
            [self.cx + lx + wx, self.cy + ly + wy],
            [self.cx + lx - wx, self.cy + ly - wy],
            [self.cx - lx - wx, self.cy - ly - wy],
            [self.cx - lx + wx, self.cy - ly + wy],
        ], dtype=np.float64)


def obb_intersects_obb(a: OBB2D, b: OBB2D, *, margin_m: float = 0.0) -> bool:
    """Exact 2D Separating Axis Theorem (SAT) intersection test between two Oriented Bounding Boxes."""
    # Quick bounding-circle rejection
    ra = hypot(a.half_l + margin_m, a.half_w + margin_m)
    rb = hypot(b.half_l, b.half_w)
    if (a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2 > (ra + rb) ** 2:
        return False

    a_pad = OBB2D(a.cx, a.cy, a.half_l + margin_m, a.half_w + margin_m, a.yaw) if margin_m > 0.0 else a
    ca = a_pad.corners()
    cb = b.corners()
    axes = (
        (cos(a.yaw), sin(a.yaw)),
        (-sin(a.yaw), cos(a.yaw)),
        (cos(b.yaw), sin(b.yaw)),
        (-sin(b.yaw), cos(b.yaw)),
    )
    for ax, ay in axes:
        pa = ca[:, 0] * ax + ca[:, 1] * ay
        pb = cb[:, 0] * ax + cb[:, 1] * ay
        if float(np.max(pa)) < float(np.min(pb)) - 1e-9 or float(np.max(pb)) < float(np.min(pa)) - 1e-9:
            return False
    return True


def ego_obb_from_rear_axle(x: float, y: float, yaw: float, geom: VehicleGeometry) -> OBB2D:
    cx = x + geom.center_offset_m * cos(yaw)
    cy = y + geom.center_offset_m * sin(yaw)
    return OBB2D(cx, cy, 0.5 * geom.length_m, 0.5 * geom.width_m, yaw, label="ego")


def _wrap(angle: float) -> float:
    return (angle + pi) % (2.0 * pi) - pi


def _bicycle_primitive_step(
    x: float,
    y: float,
    yaw: float,
    ds: float,
    steer: float,
    wheelbase: float,
    *,
    n_sub: int = 4,
) -> list[tuple[float, float, float]]:
    """Integrate kinematic bicycle arc by signed arc-length ``ds`` returning sub-poses."""
    sub_ds = ds / n_sub
    kappa = tan(steer) / wheelbase
    poses: list[tuple[float, float, float]] = []
    cx, cy, cyaw = x, y, yaw
    for _ in range(n_sub):
        dyaw = sub_ds * kappa
        mid_yaw = cyaw + 0.5 * dyaw
        cx += sub_ds * cos(mid_yaw)
        cy += sub_ds * sin(mid_yaw)
        cyaw = _wrap(cyaw + dyaw)
        poses.append((cx, cy, cyaw))
    return poses


class HybridAStarPlanner:
    """Kinodynamic SE(2) Hybrid A* planner with OBB-SAT collision checking & holonomic Dijkstra heuristic."""

    def __init__(
        self,
        obstacles: list[OBB2D],
        *,
        bounds_xy: tuple[float, float, float, float] = (0.0, 32.0, 0.0, 9.5),
        geom: VehicleGeometry = VehicleGeometry(),
        xy_res_m: float = 0.50,
        yaw_bins: int = 24,
        step_len_m: float = 0.90,
        safety_margin_m: float = 0.10,
    ):
        self.obstacles = list(obstacles)
        self.x_min, self.x_max, self.y_min, self.y_max = bounds_xy
        self.geom = geom
        self.xy_res_m = float(xy_res_m)
        self.yaw_bins = int(yaw_bins)
        self.step_len_m = float(step_len_m)
        self.safety_margin_m = float(safety_margin_m)
        self.nx = int(round((self.x_max - self.x_min) / self.xy_res_m))
        self.ny = int(round((self.y_max - self.y_min) / self.xy_res_m))

    def is_pose_collision_free(self, x: float, y: float, yaw: float) -> bool:
        ego = ego_obb_from_rear_axle(x, y, yaw, self.geom)
        corners = ego.corners()
        if (
            float(np.min(corners[:, 0])) < self.x_min
            or float(np.max(corners[:, 0])) > self.x_max
            or float(np.min(corners[:, 1])) < self.y_min
            or float(np.max(corners[:, 1])) > self.y_max
        ):
            return False
        for obs in self.obstacles:
            if obb_intersects_obb(ego, obs, margin_m=self.safety_margin_m):
                return False
        return True

    def _compute_holonomic_2d_heuristic(self, gx: float, gy: float) -> np.ndarray:
        """2D Dijkstra distance-to-goal map respecting parked obstacles (point radius = half vehicle width)."""
        h_map = np.full((self.ny, self.nx), 1e6, dtype=np.float64)
        # Mark cells blocked by obstacles (dilated slightly by 0.65 m so 2D heuristic routes around cars)
        blocked = np.zeros((self.ny, self.nx), dtype=np.bool_)
        for iy in range(self.ny):
            cy = self.y_min + (iy + 0.5) * self.xy_res_m
            for ix in range(self.nx):
                cx = self.x_min + (ix + 0.5) * self.xy_res_m
                cell_box = OBB2D(cx, cy, 0.55, 0.55, 0.0)
                for obs in self.obstacles:
                    if obb_intersects_obb(cell_box, obs):
                        blocked[iy, ix] = True
                        break

        gix = max(0, min(self.nx - 1, int(floor((gx - self.x_min) / self.xy_res_m))))
        giy = max(0, min(self.ny - 1, int(floor((gy - self.y_min) / self.xy_res_m))))
        blocked[giy, gix] = False
        h_map[giy, gix] = 0.0
        pq: list[tuple[float, int, int]] = [(0.0, gix, giy)]
        nbrs = [
            (1, 0, self.xy_res_m), (-1, 0, self.xy_res_m),
            (0, 1, self.xy_res_m), (0, -1, self.xy_res_m),
            (1, 1, self.xy_res_m * 1.4142), (-1, 1, self.xy_res_m * 1.4142),
            (1, -1, self.xy_res_m * 1.4142), (-1, -1, self.xy_res_m * 1.4142),
        ]
        while pq:
            d, ix, iy = heapq.heappop(pq)
            if d > h_map[iy, ix] + 1e-9:
                continue
            for dx, dy, cost in nbrs:
                nx_, ny_ = ix + dx, iy + dy
                if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny and not blocked[ny_, nx_]:
                    nd = d + cost
                    if nd < h_map[ny_, nx_]:
                        h_map[ny_, nx_] = nd
                        heapq.heappush(pq, (nd, nx_, ny_))
        return h_map

    def _state_key(self, x: float, y: float, yaw: float, gear: int) -> tuple[int, int, int, int]:
        ix = int(floor((x - self.x_min) / self.xy_res_m))
        iy = int(floor((y - self.y_min) / self.xy_res_m))
        iyaw = int(floor(((yaw + pi) / (2.0 * pi)) * self.yaw_bins)) % self.yaw_bins
        return (ix, iy, iyaw, gear)

    def plan_hybrid_astar(
        self,
        start: tuple[float, float, float],
        goal: tuple[float, float, float],
        *,
        pos_tol_m: float = 0.65,
        yaw_tol_rad: float = 0.22,
        max_expansions: int = 12000,
    ) -> dict[str, Any]:
        """Search for a kinodynamically feasible, collision-free SE(2) path with gear switches."""
        t0 = time.perf_counter()
        gx, gy, gyaw = goal
        h2d = self._compute_holonomic_2d_heuristic(gx, gy)

        def _heuristic(x: float, y: float, yaw: float) -> float:
            ix = max(0, min(self.nx - 1, int(floor((x - self.x_min) / self.xy_res_m))))
            iy = max(0, min(self.ny - 1, int(floor((y - self.y_min) / self.xy_res_m))))
            h_obs = float(h2d[iy, ix])
            h_euc = hypot(gx - x, gy - y)
            h_ang = 1.6 * abs(_wrap(yaw - gyaw))
            base = h_obs if h_obs < 1e5 else h_euc * 1.4
            return max(base, h_euc) + h_ang

        # 6 kinodynamic primitives: {forward, reverse} x {left, straight, right}
        dmax = self.geom.max_steer_rad
        primitives = [
            (+1, -dmax), (+1, 0.0), (+1, +dmax),
            (-1, -dmax), (-1, 0.0), (-1, +dmax),
        ]

        start_key = self._state_key(start[0], start[1], start[2], 1)
        g_cost: dict[tuple[int, int, int, int], float] = {start_key: 0.0}
        # Node payload: (x, y, yaw, gear, steer, parent_key)
        nodes: dict[tuple[int, int, int, int], tuple[float, float, float, int, float, tuple[int, int, int, int] | None]] = {
            start_key: (start[0], start[1], start[2], 1, 0.0, None)
        }
        pq: list[tuple[float, float, tuple[int, int, int, int]]] = [(_heuristic(*start), 0.0, start_key)]
        closed: set[tuple[int, int, int, int]] = set()

        goal_key: tuple[int, int, int, int] | None = None
        expansions = 0

        while pq and expansions < max_expansions:
            _f, g_cur, key = heapq.heappop(pq)
            if key in closed:
                continue
            closed.add(key)
            expansions += 1
            x, y, yaw, gear, prev_steer, _parent = nodes[key]

            if hypot(x - gx, y - gy) <= pos_tol_m and abs(_wrap(yaw - gyaw)) <= yaw_tol_rad:
                goal_key = key
                break

            for ngear, nsteer in primitives:
                ds = self.step_len_m * ngear
                sub_poses = _bicycle_primitive_step(x, y, yaw, ds, nsteer, self.geom.wheelbase_m, n_sub=4)
                if not all(self.is_pose_collision_free(px, py, pyaw) for px, py, pyaw in sub_poses):
                    continue
                nx_, ny_, nyaw_ = sub_poses[-1]
                nkey = self._state_key(nx_, ny_, nyaw_, ngear)
                if nkey in closed:
                    continue

                step_c = self.step_len_m * (1.0 if ngear > 0 else 1.32)
                if ngear != gear:
                    step_c += 2.1  # Penalize excessive forward/reverse gear chattering
                step_c += 0.28 * abs(nsteer - prev_steer)
                ng = g_cur + step_c
                if ng < g_cost.get(nkey, 1e18):
                    g_cost[nkey] = ng
                    nodes[nkey] = (nx_, ny_, nyaw_, ngear, nsteer, key)
                    heapq.heappush(pq, (ng + 1.15 * _heuristic(nx_, ny_, nyaw_), ng, nkey))

        solve_ms = (time.perf_counter() - t0) * 1000.0
        if goal_key is None:
            return {"success": False, "expansions": expansions, "solve_ms": round(solve_ms, 2), "path": []}

        # Reconstruct dense trajectory with sub-poses
        chain = []
        k_cur: tuple[int, int, int, int] | None = goal_key
        while k_cur is not None:
            chain.append(nodes[k_cur])
            k_cur = nodes[k_cur][5]
        chain.reverse()

        dense_path: list[dict[str, Any]] = [
            {"x": round(chain[0][0], 3), "y": round(chain[0][1], 3), "yaw": round(chain[0][2], 3), "gear": 1, "steer": 0.0}
        ]
        gear_switches = 0
        total_len = 0.0
        max_kappa = 0.0
        obb_collisions = 0

        for i in range(1, len(chain)):
            px, py, pyaw, pgear, _, _ = chain[i - 1]
            _cx, _cy, _cyaw, cgear, csteer, _ = chain[i]
            if i > 1 and cgear != pgear:
                gear_switches += 1
            sub = _bicycle_primitive_step(px, py, pyaw, self.step_len_m * cgear, csteer, self.geom.wheelbase_m, n_sub=3)
            total_len += self.step_len_m
            max_kappa = max(max_kappa, abs(tan(csteer) / self.geom.wheelbase_m))
            for sx, sy, syaw in sub:
                if not self.is_pose_collision_free(sx, sy, syaw):
                    obb_collisions += 1
                dense_path.append({"x": round(sx, 3), "y": round(sy, 3), "yaw": round(syaw, 3), "gear": cgear, "steer": round(csteer, 3)})

        end_pt = dense_path[-1]
        return {
            "success": True,
            "expansions": expansions,
            "solve_ms": round(solve_ms, 2),
            "path_length_m": round(total_len, 2),
            "gear_switches": gear_switches,
            "max_curvature_inv_m": round(max_kappa, 4),
            "curvature_limit_inv_m": round(self.geom.max_curvature_inv_m, 4),
            "curvature_feasible": bool(max_kappa <= self.geom.max_curvature_inv_m + 1e-6),
            "obb_collisions": obb_collisions,
            "final_pos_err_m": round(hypot(end_pt["x"] - gx, end_pt["y"] - gy), 3),
            "final_yaw_err_deg": round(float(np.degrees(abs(_wrap(end_pt["yaw"] - gyaw)))), 2),
            "path": dense_path,
        }

    def plan_naive_2d_grid_astar(
        self,
        start: tuple[float, float, float],
        goal: tuple[float, float, float],
    ) -> dict[str, Any]:
        """Holonomic 2D grid A* baseline ignoring vehicle heading, non-holonomic turning radius, and OBB sweep."""
        t0 = time.perf_counter()
        gx, gy, gyaw = goal
        h2d = self._compute_holonomic_2d_heuristic(gx, gy)
        ix = max(0, min(self.nx - 1, int(floor((start[0] - self.x_min) / self.xy_res_m))))
        iy = max(0, min(self.ny - 1, int(floor((start[1] - self.y_min) / self.xy_res_m))))
        gix = max(0, min(self.nx - 1, int(floor((gx - self.x_min) / self.xy_res_m))))
        giy = max(0, min(self.ny - 1, int(floor((gy - self.y_min) / self.xy_res_m))))

        pts = [(self.x_min + (ix + 0.5) * self.xy_res_m, self.y_min + (iy + 0.5) * self.xy_res_m)]
        visited = {(ix, iy)}
        for _ in range(250):
            if (ix, iy) == (gix, giy):
                break
            best_n = None
            best_v = 1e9
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx_, ny_ = ix + dx, iy + dy
                    if 0 <= nx_ < self.nx and 0 <= ny_ < self.ny and (nx_, ny_) not in visited:
                        if h2d[ny_, nx_] < best_v:
                            best_v = h2d[ny_, nx_]
                            best_n = (nx_, ny_)
            if best_n is None or best_v >= 1e5:
                break
            ix, iy = best_n
            visited.add((ix, iy))
            pts.append((self.x_min + (ix + 0.5) * self.xy_res_m, self.y_min + (iy + 0.5) * self.xy_res_m))

        # Audit the 2D polyline as a physical car (tangent heading + curvature + OBB collision)
        obb_collisions = 0
        max_kappa = 0.0
        total_len = 0.0
        path_out = []
        yaws = []
        for i in range(len(pts)):
            if i + 1 < len(pts):
                hdg = atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0])
            else:
                hdg = yaws[-1] if yaws else start[2]
            yaws.append(hdg)
            if i > 0:
                seg = hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
                total_len += seg
                if seg > 1e-4:
                    max_kappa = max(max_kappa, abs(_wrap(yaws[i] - yaws[i - 1])) / seg)
            if not self.is_pose_collision_free(pts[i][0], pts[i][1], hdg):
                obb_collisions += 1
            path_out.append({"x": round(pts[i][0], 3), "y": round(pts[i][1], 3), "yaw": round(hdg, 3), "gear": 1})

        return {
            "success": (ix, iy) == (gix, giy),
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "path_length_m": round(total_len, 2),
            "gear_switches": 0,
            "max_curvature_inv_m": round(max_kappa, 4),
            "curvature_limit_inv_m": round(self.geom.max_curvature_inv_m, 4),
            "curvature_feasible": bool(max_kappa <= self.geom.max_curvature_inv_m + 1e-6),
            "obb_collisions": obb_collisions,
            "final_pos_err_m": round(hypot(pts[-1][0] - gx, pts[-1][1] - gy), 3),
            "final_yaw_err_deg": round(float(np.degrees(abs(_wrap(yaws[-1] - gyaw)))), 2),
            "path": path_out,
        }


def benchmark_hybrid_astar_curbside_dropoff() -> dict[str, Any]:
    """Compare Naive 2D Grid A* vs Kinodynamic Hybrid A* on a tight parallel urban curbside drop-off bay."""
    # Parked vehicles framing a tight 7.8 m curbside drop-off bay centered at (x=15.0, y=1.35)
    # Plus an oncoming-lane parked delivery truck further ahead
    obstacles = [
        OBB2D(cx=8.2, cy=1.35, half_l=2.25, half_w=0.95, yaw=0.0, label="parked_rear_car"),
        OBB2D(cx=21.8, cy=1.35, half_l=2.25, half_w=0.95, yaw=0.0, label="parked_front_car"),
        OBB2D(cx=14.0, cy=8.1, half_l=3.0, half_w=1.1, yaw=0.0, label="opposite_lane_van"),
    ]
    planner = HybridAStarPlanner(obstacles, bounds_xy=(0.0, 32.0, 0.0, 9.5))
    # Rear-axle start in main driving lane (past the rear parked car, ready to parallel-park or pull in)
    start = (5.0, 4.5, 0.0)
    # Rear-axle goal aligned cleanly inside the curbside drop-off bay (center at x=14.95, y=1.35)
    goal = (13.6, 1.35, 0.0)

    res_2d = planner.plan_naive_2d_grid_astar(start, goal)
    res_hyb = planner.plan_hybrid_astar(start, goal)

    return {
        "protocol": "drivesense-hybrid-astar-curbside-v1",
        "bay_gap_m": round((21.8 - 2.25) - (8.2 + 2.25), 2),
        "start_pose": list(start),
        "goal_pose": list(goal),
        "obstacles": [
            {"label": o.label, "cx": o.cx, "cy": o.cy, "half_l": o.half_l, "half_w": o.half_w, "yaw": o.yaw}
            for o in obstacles
        ],
        "summary": [
            {k: v for k, v in res_2d.items() if k != "path"} | {"planner": "naive_2d_grid_astar"},
            {k: v for k, v in res_hyb.items() if k != "path"} | {"planner": "kinodynamic_hybrid_astar_ours"},
        ],
        "naive_2d_path": res_2d["path"],
        "hybrid_astar_path": res_hyb["path"],
    }
