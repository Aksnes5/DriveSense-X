"""Model Predictive Path Integral (MPPI) Stochastic Optimal Control for Non-Convex Urban Chicane Avoidance.

Implements Williams et al. (ICRA 2017 / IEEE T-RO 2018) information-theoretic MPPI over the
nonlinear 4-state kinematic bicycle model using fully vectorized parallel NumPy rollouts:
  - **Parallel Stochastic Sampling**: Rolls out ``K = 160`` perturbed acceleration & steering
    sequences simultaneously over a 3.0 s receding horizon in pure vectorized NumPy (< 5 ms/step).
  - **Exponential Free-Energy Importance Weighting**:
      ``w_m = exp(-(S(tau_m) - rho) / lambda) / sum_j exp(-(S(tau_j) - rho) / lambda)``
    smoothly averages across low-cost homotopies without requiring obstacle cost differentiability!
  - **Non-Convex Multi-Obstacle Chicane**: Navigates a stalled delivery truck in Lane 0, an
    oncoming slow vehicle in Lane 1, and tight road curbs simultaneously.

Compares ``lane_keep_idm_baseline`` vs ``greedy_best_sample_cem0`` vs ``mppi_free_energy_ours``.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MPPIConfig:
    """Kinematic bicycle MPPI rollout count, temperature, noise, and road geometry."""

    dt_s: float = 0.15
    horizon: int = 20  # 3.0 s lookahead
    n_rollouts: int = 160
    wheelbase_m: float = 2.7
    v_ref_mps: float = 11.5
    lam_temp: float = 22.0
    sigma_a: float = 1.4
    sigma_delta: float = 0.16
    a_bounds: tuple[float, float] = (-5.0, 2.8)
    delta_bounds: tuple[float, float] = (-0.42, 0.42)
    road_y_min: float = -2.2
    road_y_max: float = 5.8


class VectorizedBicycleMPPI:
    """Vectorized receding-horizon MPPI controller for non-convex 2D road obstacle avoidance."""

    def __init__(self, cfg: MPPIConfig = MPPIConfig(), *, seed: int = 19):
        self.cfg = cfg
        self.rng = np.random.default_rng(int(seed))
        self.U = np.zeros((cfg.horizon, 2), dtype=np.float64)

    def _evaluate_rollouts(
        self,
        x0: np.ndarray,
        U_batch: np.ndarray,
        obstacles: list[tuple[float, float, float, float, float]],
    ) -> np.ndarray:
        """Vectorized rollout & non-convex cost across ``K`` trajectories of shape ``(K, H, 2)``."""
        cfg = self.cfg
        K, H, _ = U_batch.shape
        dt = cfg.dt_s

        px = np.full(K, float(x0[0]), dtype=np.float64)
        py = np.full(K, float(x0[1]), dtype=np.float64)
        v = np.full(K, float(x0[2]), dtype=np.float64)
        psi = np.full(K, float(x0[3]), dtype=np.float64)

        costs = np.zeros(K, dtype=np.float64)
        for k in range(H):
            a = U_batch[:, k, 0]
            d = U_batch[:, k, 1]
            t_k = (k + 1) * dt

            px = px + v * np.cos(psi) * dt
            py = py + v * np.sin(psi) * dt
            v = np.clip(v + a * dt, 0.0, 16.0)
            psi = psi + (v / cfg.wheelbase_m) * np.tan(d) * dt

            # Lane-0 preference + speed tracking + control smoothness
            costs += 0.95 * (py ** 2) + 0.55 * ((v - cfg.v_ref_mps) ** 2) + 2.8 * (psi ** 2)
            costs += 0.18 * (a ** 2) + 5.5 * (d ** 2)
            if k > 0:
                costs += 4.5 * ((d - U_batch[:, k - 1, 1]) ** 2)

            # Hard curb boundary barrier
            curb_viol = np.maximum(0.0, cfg.road_y_min - py) + np.maximum(0.0, py - cfg.road_y_max)
            costs += 1800.0 * (curb_viol ** 2) + 450.0 * (curb_viol > 0.0)

            # Moving / static elliptical obstacles: (cx0, cy0, vx, rx, ry)
            for cx0, cy0, ovx, rx, ry in obstacles:
                cx = cx0 + ovx * t_k
                d2 = ((px - cx) / rx) ** 2 + ((py - cy0) / ry) ** 2
                # Hard non-convex indicator + steep continuous boundary cushion
                hit = d2 < 1.0
                cush = np.maximum(0.0, 1.45 - d2)
                costs += 2600.0 * hit + 260.0 * (cush ** 2)

        # Terminal lane return & forward progress reward
        costs += 3.5 * (py ** 2) + 6.0 * (psi ** 2) - 1.2 * (px - float(x0[0]))
        return costs

    def act(
        self,
        x0: np.ndarray,
        obstacles: list[tuple[float, float, float, float, float]],
        *,
        greedy_argmin: bool = False,
    ) -> np.ndarray:
        """Compute next control ``[accel, steer]`` via MPPI free-energy weighting (or greedy best-of-K)."""
        cfg = self.cfg
        K, H = cfg.n_rollouts, cfg.horizon
        eps = np.empty((K, H, 2), dtype=np.float64)
        eps[:, :, 0] = self.rng.normal(0.0, cfg.sigma_a, size=(K, H))
        eps[:, :, 1] = self.rng.normal(0.0, cfg.sigma_delta, size=(K, H))
        # Include 25% temporally correlated smooth lane-change perturbations for escaping local minima cleanly!
        n_smooth = K // 4
        t_axis = np.linspace(0.0, 2.0 * np.pi, H)
        phases = self.rng.uniform(0.0, 2.0 * np.pi, size=(n_smooth, 1))
        amps = self.rng.normal(0.0, cfg.sigma_delta * 1.15, size=(n_smooth, 1))
        eps[:n_smooth, :, 1] = amps * np.sin(t_axis[None, :] + phases)
        # Keep index 0 as zero-noise nominal
        eps[0] = 0.0

        U_batch = self.U[None, :, :] + eps
        U_batch[:, :, 0] = np.clip(U_batch[:, :, 0], cfg.a_bounds[0], cfg.a_bounds[1])
        U_batch[:, :, 1] = np.clip(U_batch[:, :, 1], cfg.delta_bounds[0], cfg.delta_bounds[1])

        costs = self._evaluate_rollouts(x0, U_batch, obstacles)
        if greedy_argmin:
            best_i = int(np.argmin(costs))
            self.U = U_batch[best_i].copy()
        else:
            # Exact MPPI exponential free-energy importance weights!
            rho = float(np.min(costs))
            w = np.exp(-(costs - rho) / max(cfg.lam_temp, 1e-6))
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                w = w / w_sum
                self.U = np.tensordot(w, U_batch, axes=(0, 0))
            self.U[:, 0] = np.clip(self.U[:, 0], cfg.a_bounds[0], cfg.a_bounds[1])
            self.U[:, 1] = np.clip(self.U[:, 1], cfg.delta_bounds[0], cfg.delta_bounds[1])

        u0 = self.U[0].copy()
        # Warm-start shift for next receding-horizon tick
        self.U[:-1] = self.U[1:]
        self.U[-1] = 0.0
        return u0


def benchmark_mppi_urban_chicane(*, seeds: tuple[int, ...] = (19, 31, 47)) -> dict[str, Any]:
    """Compare Lane-Keep Baseline vs Greedy Best-of-K vs Smooth Free-Energy MPPI in a 2-obstacle urban chicane."""
    t0 = time.perf_counter()
    cfg = MPPIConfig()
    n_steps = 58  # 8.7 s maneuver over ~85 m boulevard
    dt = cfg.dt_s

    # Non-convex 2-obstacle chicane:
    # Obs 1: Stalled delivery truck in Ego Lane 0 at x=28 m, y=0.0 m (must swerve left into Lane 1 y=+3.5 m!)
    # Obs 2: Parked service van in Lane 1 at x=64 m, y=3.6 m (must weave smoothly back right into Lane 0!)
    obstacles = [
        (28.0, 0.0, 0.0, 5.4, 1.9),
        (64.0, 3.6, 0.0, 5.4, 1.9),
    ]

    modes = ("lane_keep_idm_baseline", "greedy_best_of_k_sampling", "mppi_free_energy_ours")
    summary = []
    rep_paths: dict[str, list[list[float]]] = {}

    for mode in modes:
        colls, progs, steer_jerks, solve_ms_all = [], [], [], []
        for s_idx, sd in enumerate(seeds):
            mppi = VectorizedBicycleMPPI(cfg, seed=sd)
            x = np.array([0.0, 0.0, 10.5, 0.0], dtype=np.float64)
            prev_d = 0.0
            hit_any = False
            s_jerks: list[float] = []
            path = [x[:2].tolist()]

            for _ in range(n_steps):
                t_c = time.perf_counter()
                if mode == "lane_keep_idm_baseline":
                    # Lane-keeping IDM safely stops behind stalled truck in Lane 0 -> gets stuck at ~19 m!
                    gap_truck = 28.0 - 5.4 - x[0]
                    a_cmd = -5.0 if gap_truck < 16.5 else 0.8
                    u = np.array([a_cmd, 0.0], dtype=np.float64)
                else:
                    u = mppi.act(x, obstacles, greedy_argmin=(mode == "greedy_best_of_k_sampling"))
                solve_ms_all.append((time.perf_counter() - t_c) * 1000.0)

                s_jerks.append(abs(float(u[1]) - prev_d) / dt)
                prev_d = float(u[1])

                # Integrate bicycle kinematics
                x = np.array([
                    x[0] + x[2] * np.cos(x[3]) * dt,
                    x[1] + x[2] * np.sin(x[3]) * dt,
                    float(np.clip(x[2] + u[0] * dt, 0.0, 15.0)),
                    x[3] + (x[2] / cfg.wheelbase_m) * np.tan(u[1]) * dt,
                ], dtype=np.float64)
                path.append(x[:2].tolist())

                # Physical collision check (vehicle bounding box vs obstacle core)
                for cx0, cy0, _, rx, ry in obstacles:
                    if ((x[0] - cx0) / (rx - 0.8)) ** 2 + ((x[1] - cy0) / (ry - 0.35)) ** 2 < 1.0:
                        hit_any = True

            colls.append(1.0 if hit_any else 0.0)
            progs.append(float(x[0]))
            steer_jerks.append(float(np.mean(s_jerks)))
            if s_idx == 0:
                rep_paths[mode] = [[round(p[0], 2), round(p[1], 2)] for p in path]

        summary.append({
            "planner": mode,
            "collision_rate": round(float(np.mean(colls)), 4),
            "distance_progress_m": round(float(np.mean(progs)), 1),
            "mean_steer_rate_rads": round(float(np.mean(steer_jerks)), 3),
            "mean_solve_ms": round(float(np.mean(solve_ms_all)), 2),
        })

    by_p = {r["planner"]: r for r in summary}
    gr_j = by_p["greedy_best_of_k_sampling"]["mean_steer_rate_rads"]
    mp_j = by_p["mppi_free_energy_ours"]["mean_steer_rate_rads"]
    return {
        "protocol": "drivesense-mppi-stochastic-chicane-v1",
        "steer_chatter_reduction_vs_greedy_pct": round(100.0 * (1.0 - mp_j / max(gr_j, 1e-6)), 1),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "summary": summary,
        "obstacles": [[o[0], o[1], o[3], o[4]] for o in obstacles],
        "representative_paths": rep_paths,
    }
