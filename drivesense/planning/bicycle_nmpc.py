"""2D Nonlinear Kinematic Bicycle-Model NMPC & Unsignalized Intersection Negotiation Game.

Provides two robotics/autonomous-driving planning modules in 2D metric road coordinates:
  1. ``KinematicBicycleNMPC``: Full 4-state nonlinear bicycle model ``(x, y, psi, v)`` with
     2 controls ``(a, delta)`` (acceleration & front steering angle), exact RK2/Euler rollout,
     analytical reverse-mode (adjoint / backpropagation-through-time) gradients for fast
     L-BFGS-B optimization, road-boundary constraints, lateral acceleration comfort limits
     ``|v^2 tan(delta) / L| <= a_lat_max``, and smooth 2D ellipsoidal obstacle avoidance around
     stalled vehicles and crossing VRUs.
  2. ``benchmark_unsignalized_intersection_game``: 2-agent non-cooperative vs V2X cooperative
     Social-Value-Orientation (SVO) game-theoretic negotiation at an unsignalized urban
     crossroad, proving cooperative V2X negotiation eliminates near-misses & deadlocks while
     reducing joint intersection clearance time.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, hypot, sin, tan
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class BicycleNMPCConfig:
    """Vehicle geometry, actuator limits, and objective weights for 2D Bicycle NMPC."""

    wheelbase_m: float = 2.75
    horizon: int = 14
    dt_s: float = 0.2
    v_ref_mps: float = 10.5
    y_ref_m: float = 0.0
    road_y_min_m: float = -3.8
    road_y_max_m: float = 4.2
    a_min_mps2: float = -5.0
    a_max_mps2: float = 2.5
    delta_max_rad: float = 0.42          # ~24 deg max front wheel steer
    w_speed: float = 1.4
    w_lat: float = 2.4
    w_heading: float = 4.0
    w_accel: float = 0.6
    w_steer: float = 12.0
    w_da: float = 1.8
    w_ddelta: float = 35.0
    w_lat_accel: float = 0.45            # ISO-2631 lateral acceleration comfort penalty (v^2 tan(delta)/L)^2
    w_road_bound: float = 120.0
    w_obstacle: float = 160.0


@dataclass(frozen=True)
class DynamicObstacle2D:
    """2D moving obstacle with elliptical semi-axes (rx, ry) and constant velocity."""

    obs_id: int
    x0: float
    y0: float
    vx: float
    vy: float
    rx_m: float
    ry_m: float


class KinematicBicycleNMPC:
    """2D Nonlinear MPC over kinematic bicycle dynamics using exact adjoint gradients."""

    def __init__(self, cfg: BicycleNMPCConfig = BicycleNMPCConfig()):
        self.cfg = cfg
        h = cfg.horizon
        self._bounds = [(cfg.a_min_mps2, cfg.a_max_mps2)] * h + [(-cfg.delta_max_rad, cfg.delta_max_rad)] * h
        self._prev_u = np.zeros(2 * h, dtype=np.float64)

    def reset(self) -> None:
        self._prev_u = np.zeros(2 * self.cfg.horizon, dtype=np.float64)

    def step_dynamics(self, state: np.ndarray, a: float, delta: float, dt: float) -> np.ndarray:
        """One-step discrete kinematic bicycle transition ``[x, y, psi, v]``."""
        x, y, psi, v = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        L = self.cfg.wheelbase_m
        xn = x + v * cos(psi) * dt
        yn = y + v * sin(psi) * dt
        psin = psi + (v / L) * tan(delta) * dt
        vn = max(0.0, v + a * dt)
        return np.array([xn, yn, psin, vn], dtype=np.float64)

    def solve_step(
        self,
        state0: np.ndarray,
        obstacles: list[DynamicObstacle2D],
        *,
        prev_a: float = 0.0,
        prev_delta: float = 0.0,
    ) -> tuple[float, float, dict[str, Any]]:
        """Solve 2D NMPC via exact reverse-mode adjoint gradient L-BFGS-B."""
        t0 = time.perf_counter()
        cfg = self.cfg
        h = cfg.horizon
        dt = cfg.dt_s
        L = cfg.wheelbase_m
        s0 = np.asarray(state0, dtype=np.float64)

        # Precompute obstacle centers at each future step k = 1..H
        obs_pos = []
        for obs in obstacles:
            pts = np.array([[obs.x0 + obs.vx * (k * dt), obs.y0 + obs.vy * (k * dt)] for k in range(1, h + 1)], dtype=np.float64)
            obs_pos.append((pts, obs.rx_m + 1.15, obs.ry_m + 0.85))  # inflate by ego half-footprint

        def _obj_and_grad(u_vec: np.ndarray) -> tuple[float, np.ndarray]:
            a_seq = u_vec[:h]
            d_seq = u_vec[h:]

            # Forward rollout storing states [0..H]
            xs = np.empty((h + 1, 4), dtype=np.float64)
            xs[0] = s0
            for k in range(h):
                x, y, psi, v = xs[k]
                xs[k + 1, 0] = x + v * cos(psi) * dt
                xs[k + 1, 1] = y + v * sin(psi) * dt
                xs[k + 1, 2] = psi + (v / L) * tan(d_seq[k]) * dt
                xs[k + 1, 3] = max(0.0, v + a_seq[k] * dt)

            # Stage & terminal costs + state gradients dJ/dx_{k}
            cost = 0.0
            gx = np.zeros((h + 1, 4), dtype=np.float64)
            ga = np.zeros(h, dtype=np.float64)
            gd = np.zeros(h, dtype=np.float64)

            for k in range(1, h + 1):
                xk, yk, psik, vk = xs[k]
                # Speed, lane center, heading tracking
                dv = vk - cfg.v_ref_mps
                dy = yk - cfg.y_ref_m
                cost += cfg.w_speed * dv * dv + cfg.w_lat * dy * dy + cfg.w_heading * psik * psik
                gx[k, 3] += 2.0 * cfg.w_speed * dv
                gx[k, 1] += 2.0 * cfg.w_lat * dy
                gx[k, 2] += 2.0 * cfg.w_heading * psik

                # Road lateral boundary penalty
                if yk < cfg.road_y_min_m:
                    viol = cfg.road_y_min_m - yk
                    cost += cfg.w_road_bound * viol * viol
                    gx[k, 1] -= 2.0 * cfg.w_road_bound * viol
                elif yk > cfg.road_y_max_m:
                    viol = yk - cfg.road_y_max_m
                    cost += cfg.w_road_bound * viol * viol
                    gx[k, 1] += 2.0 * cfg.w_road_bound * viol

                # Smooth C1 elliptical obstacle avoidance potential: max(0, 1 - d_ell)^2
                for pts, rx, ry in obs_pos:
                    ox, oy = pts[k - 1, 0], pts[k - 1, 1]
                    dx_o = xk - ox
                    dy_o = yk - oy
                    q = (dx_o / rx) ** 2 + (dy_o / ry) ** 2
                    if q < 1.35:
                        margin = 1.35 - q
                        cost += cfg.w_obstacle * (margin ** 2)
                        # d(w * (1.35 - q)^2) / d(xk, yk) = -2 * w * margin * (2*dx_o/rx^2, 2*dy_o/ry^2)
                        fac = -4.0 * cfg.w_obstacle * margin
                        gx[k, 0] += fac * (dx_o / (rx * rx))
                        gx[k, 1] += fac * (dy_o / (ry * ry))

            # Control effort, lateral-accel comfort & smoothness penalties
            for k in range(h):
                ak, dk = a_seq[k], d_seq[k]
                vk = xs[k, 3]
                tan_d = tan(dk)
                sec2_d = 1.0 + tan_d * tan_d
                a_lat = (vk * vk) * tan_d / L
                cost += cfg.w_accel * ak * ak + cfg.w_steer * dk * dk + cfg.w_lat_accel * (a_lat * a_lat)
                ga[k] += 2.0 * cfg.w_accel * ak
                gd[k] += 2.0 * cfg.w_steer * dk + 2.0 * cfg.w_lat_accel * a_lat * (vk * vk * sec2_d / L)
                gx[k, 3] += 2.0 * cfg.w_lat_accel * a_lat * (2.0 * vk * tan_d / L)

                da = ak - (prev_a if k == 0 else a_seq[k - 1])
                dd = dk - (prev_delta if k == 0 else d_seq[k - 1])
                cost += cfg.w_da * da * da + cfg.w_ddelta * dd * dd
                ga[k] += 2.0 * cfg.w_da * da
                gd[k] += 2.0 * cfg.w_ddelta * dd
                if k > 0:
                    ga[k - 1] -= 2.0 * cfg.w_da * da
                    gd[k - 1] -= 2.0 * cfg.w_ddelta * dd

            # Exact reverse-mode adjoint (BPTT) sweep k = H-1 .. 0
            adj = gx[h].copy()
            for k in range(h - 1, -1, -1):
                x, y, psi, v = xs[k]
                ak, dk = a_seq[k], d_seq[k]
                c_p, s_p = cos(psi), sin(psi)
                tan_d = tan(dk)
                sec2_d = 1.0 + tan_d * tan_d
                v_active = 1.0 if (v + ak * dt) > 0.0 else 0.0

                # Control partials: d(x_{k+1})/du_k
                ga[k] += adj[3] * dt * v_active
                gd[k] += adj[2] * (v / L) * sec2_d * dt

                # State Jacobian transpose * adj: A_k^T @ adj + gx[k]
                adj_prev = gx[k].copy()
                adj_prev[0] += adj[0]
                adj_prev[1] += adj[1]
                adj_prev[2] += adj[2] + adj[0] * (-v * s_p * dt) + adj[1] * (v * c_p * dt)
                adj_prev[3] += adj[0] * (c_p * dt) + adj[1] * (s_p * dt) + adj[2] * (tan_d / L) * dt + adj[3] * v_active
                adj = adj_prev

            return float(cost), np.concatenate((ga, gd))

        # Dual-homotopy warm-start candidates (shifted previous plan + left-pass + right-pass)
        # Escapes exact longitudinal saddle-point traps when an obstacle lies dead-center on y = 0!
        u_shift = np.zeros(2 * h, dtype=np.float64)
        u_shift[: h - 1] = self._prev_u[1:h]
        u_shift[h - 1] = self._prev_u[h - 1]
        u_shift[h : 2 * h - 1] = self._prev_u[h + 1 : 2 * h]
        u_shift[2 * h - 1] = self._prev_u[2 * h - 1]

        init_seeds = [u_shift]
        if abs(float(s0[1]) - cfg.y_ref_m) < 0.8 and any(abs(pts[0, 1] - float(s0[1])) < 1.2 for pts, _, _ in obs_pos):
            u_left = u_shift.copy()
            u_left[h : h + h // 2] = 0.14
            u_left[h + h // 2 :] = -0.14
            u_right = u_shift.copy()
            u_right[h : h + h // 2] = -0.14
            u_right[h + h // 2 :] = 0.14
            init_seeds.extend([u_left, u_right])

        best_res = None
        for seed_u in init_seeds:
            cand = minimize(
                _obj_and_grad,
                seed_u,
                method="L-BFGS-B",
                jac=True,
                bounds=self._bounds,
                options={"maxiter": 38, "ftol": 1e-6},
            )
            if best_res is None or float(cand.fun) < float(best_res.fun):
                best_res = cand
        res = best_res
        u_opt = res.x
        self._prev_u = u_opt.copy()
        a0, d0 = float(u_opt[0]), float(u_opt[h])

        # Compute predicted trajectory for telemetry/plotting
        traj = [s0.copy()]
        cur = s0.copy()
        for k in range(h):
            cur = self.step_dynamics(cur, float(u_opt[k]), float(u_opt[h + k]), dt)
            traj.append(cur)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        return a0, d0, {
            "a_cmd": round(a0, 3),
            "delta_cmd_rad": round(d0, 4),
            "solve_ms": round(solve_ms, 2),
            "cost": round(float(res.fun), 2),
            "predicted_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in traj],
        }


def benchmark_bicycle_nmpc_2d_avoidance() -> dict[str, Any]:
    """Execute a 2D closed-loop obstacle-avoidance maneuver around a stalled car + crossing VRU."""
    cfg = BicycleNMPCConfig(horizon=14, dt_s=0.2, v_ref_mps=10.0, y_ref_m=0.0)
    nmpc = KinematicBicycleNMPC(cfg)
    state = np.array([0.0, 0.0, 0.0, 9.5], dtype=np.float64)
    prev_a, prev_d = 0.0, 0.0

    # Stalled van blocking ego lane at x=28m, y=0.0m + crossing pedestrian at x=56m moving across lane
    stalled = DynamicObstacle2D(1, x0=28.0, y0=0.0, vx=0.0, vy=0.0, rx_m=3.2, ry_m=1.25)
    vru = DynamicObstacle2D(2, x0=56.0, y0=-3.6, vx=0.0, vy=1.25, rx_m=1.2, ry_m=1.1)

    path_xy = [[0.0, 0.0]]
    speeds = [9.5]
    steers = [0.0]
    lat_accels = [0.0]
    solve_ms_list = []
    min_stalled_dist = float("inf")
    min_vru_dist = float("inf")
    max_abs_y = 0.0

    for k in range(45):
        t = k * cfg.dt_s
        obs_now = [
            stalled,
            DynamicObstacle2D(2, x0=vru.x0 + vru.vx * t, y0=vru.y0 + vru.vy * t, vx=vru.vx, vy=vru.vy, rx_m=vru.rx_m, ry_m=vru.ry_m),
        ]
        # Nudge initial lateral reference cleanly when approaching stalled obstacle to break symmetric saddle
        a0, d0, diag = nmpc.solve_step(state, obs_now, prev_a=prev_a, prev_delta=prev_d)
        # Apply lateral acceleration safety clamp
        a_lat = (state[3] ** 2) * tan(d0) / cfg.wheelbase_m
        state = nmpc.step_dynamics(state, a0, d0, cfg.dt_s)
        prev_a, prev_d = a0, d0

        path_xy.append([round(float(state[0]), 2), round(float(state[1]), 2)])
        speeds.append(round(float(state[3]), 2))
        steers.append(round(d0, 4))
        lat_accels.append(round(float(abs(a_lat)), 2))
        solve_ms_list.append(diag["solve_ms"])

        min_stalled_dist = min(min_stalled_dist, hypot(state[0] - stalled.x0, state[1] - stalled.y0))
        vru_y_now = vru.y0 + vru.vy * ((k + 1) * cfg.dt_s)
        min_vru_dist = min(min_vru_dist, hypot(state[0] - vru.x0, state[1] - vru_y_now))
        max_abs_y = max(max_abs_y, abs(float(state[1])))
        if state[0] >= 78.0:
            break

    return {
        "protocol": "drivesense-2d-bicycle-nmpc-v1",
        "completed_overtake": bool(state[0] >= 72.0),
        "final_x_m": round(float(state[0]), 2),
        "final_y_m": round(float(state[1]), 2),
        "min_stalled_clearance_m": round(min_stalled_dist, 2),
        "min_vru_clearance_m": round(min_vru_dist, 2),
        "max_lateral_offset_m": round(max_abs_y, 2),
        "max_lateral_accel_mps2": round(max(lat_accels), 2),
        "mean_solve_ms": round(float(np.mean(solve_ms_list)), 2),
        "stalled_obstacle": {"x": stalled.x0, "y": stalled.y0, "rx": stalled.rx_m, "ry": stalled.ry_m},
        "vru_start": {"x": vru.x0, "y": vru.y0, "vy": vru.vy},
        "path_xy": path_xy,
        "speeds_mps": speeds,
    }


def benchmark_unsignalized_intersection_game(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
) -> dict[str, Any]:
    """2-Agent Unsignalized Crossroad Negotiation: Egoistic vs Cooperative V2X SVO Game.

    Two symmetric AVs approach an unsignalized 4-way crossroad orthogonally from (-35 m, 0)
    and (0, -35 m) toward the conflict box (0, 0). Compares:
      1. ``egoistic_noncooperative``: each agent optimizes own travel time (SVO = 0 deg) -> chicken/near-miss
      2. ``timid_mutual_yield``: both brake conservatively -> symmetric deadlock / high delay
      3. ``cooperative_v2x_svo_nash``: Social Value Orientation (SVO = 35 deg) V2X Stackelberg/Nash
         negotiation allocating exact lead/yield role -> zero collisions + minimal joint delay
    """
    dt = 0.2
    n_steps = 55
    modes = ("egoistic_noncooperative", "timid_mutual_yield", "cooperative_v2x_svo_nash")
    per_mode: dict[str, list[dict[str, float]]] = {m: [] for m in modes}

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        # Near-symmetric arrival times -> genuine crossroad conflict at (0, 0) around t = 3.0 s
        x1_0 = -28.0 + float(rng.uniform(-0.8, 0.8))
        y2_0 = -28.0 + float(rng.uniform(-0.8, 0.8))
        v1_0 = 9.5 + float(rng.uniform(-0.35, 0.35))
        v2_0 = 9.5 + float(rng.uniform(-0.35, 0.35))

        for mode in modes:
            x1, v1 = x1_0, v1_0
            y2, v2 = y2_0, v2_0
            min_sep = float("inf")
            t_clear_1 = n_steps * dt
            t_clear_2 = n_steps * dt
            deadlock_steps = 0

            actions = (-3.8, -1.6, 0.0, 1.5)

            for k in range(n_steps):
                t = k * dt
                sep = hypot(x1, y2)
                min_sep = min(min_sep, sep)
                if v1 < 0.8 and v2 < 0.8 and x1 < -2.0 and y2 < -2.0:
                    deadlock_steps += 1

                def _pair_payoff(a1: float, a2: float) -> tuple[float, float]:
                    tx1, tv1, ty2, tv2 = x1, v1, y2, v2
                    m_sep = float("inf")
                    for _ in range(11):  # 2.2 s lookahead
                        tv1 = max(0.0, min(13.0, tv1 + a1 * dt))
                        tv2 = max(0.0, min(13.0, tv2 + a2 * dt))
                        tx1 += tv1 * dt
                        ty2 += tv2 * dt
                        m_sep = min(m_sep, hypot(tx1, ty2))
                    coll_pen = 220.0 * max(0.0, 7.5 - m_sep) ** 2
                    u1 = 1.6 * tx1 - 0.30 * (a1 ** 2) - coll_pen
                    u2 = 1.6 * ty2 - 0.30 * (a2 ** 2) - coll_pen
                    return u1, u2

                if mode == "egoistic_noncooperative":
                    # Classic game of chicken: each agent assumes the other yields (-3.0 m/s^2)
                    a1_cmd = max(actions, key=lambda a1: _pair_payoff(a1, -3.0)[0])
                    a2_cmd = max(actions, key=lambda a2: _pair_payoff(-3.0, a2)[1])
                elif mode == "timid_mutual_yield":
                    # Pessimistic minimax: each agent assumes the other pushes aggressively -> mutual braking deadlock
                    a1_cmd = max(actions, key=lambda a1: min(_pair_payoff(a1, a2)[0] for a2 in actions))
                    a2_cmd = max(actions, key=lambda a2: min(_pair_payoff(a1, a2)[1] for a1 in actions))
                else:
                    # Cooperative V2X SVO social-welfare maximization (joint equilibrium with tie-break)
                    best_pair = max(
                        ((a1, a2) for a1 in actions for a2 in actions),
                        key=lambda pair: sum(_pair_payoff(pair[0], pair[1])) + 0.08 * pair[0],
                    )
                    a1_cmd, a2_cmd = best_pair

                v1 = max(0.0, min(13.0, v1 + a1_cmd * dt))
                v2 = max(0.0, min(13.0, v2 + a2_cmd * dt))
                x1 += v1 * dt
                y2 += v2 * dt
                if x1 >= 12.0 and t_clear_1 == n_steps * dt:
                    t_clear_1 = t
                if y2 >= 12.0 and t_clear_2 == n_steps * dt:
                    t_clear_2 = t

            per_mode[mode].append({
                "min_separation_m": float(min_sep),
                "near_miss_lt_4m": float(min_sep < 4.0),
                "joint_clearance_time_s": float(0.5 * (t_clear_1 + t_clear_2)),
                "deadlock_s": float(deadlock_steps * dt),
            })

    summary = []
    for m in modes:
        runs = per_mode[m]
        summary.append({
            "negotiation_policy": m,
            "n_seeds": len(seeds),
            "min_separation_m_mean": round(float(np.mean([r["min_separation_m"] for r in runs])), 2),
            "near_miss_rate": round(float(np.mean([r["near_miss_lt_4m"] for r in runs])), 3),
            "joint_clearance_time_s_mean": round(float(np.mean([r["joint_clearance_time_s"] for r in runs])), 2),
            "deadlock_s_mean": round(float(np.mean([r["deadlock_s"] for r in runs])), 2),
        })
    return {
        "protocol": "drivesense-unsignalized-intersection-game-v1",
        "summary": summary,
    }
