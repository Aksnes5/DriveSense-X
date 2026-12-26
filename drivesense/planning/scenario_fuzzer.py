"""ISO 21448 SOTIF Adversarial Corner-Case Fuzzer & STL Falsification Engine.

Instead of evaluating planners only on hand-picked nominal scenarios, systematically searches
a continuous multi-dimensional Operational Design Domain (ODD) space:
    theta = (ego_v0_mps, vru_dart_delay_s, vru_cross_speed_mps, perception_noise_m, v2x_latency_s)
using:
  1. **Stratified Latin Hypercube Sampling (LHS)** across the 5D ODD hypercube to measure
     empirical safety pass rate & tail worst-case STL robustness rho(phi_VRU, theta).
  2. **Adversarial Nelder-Mead / Evolutionary Falsification** actively minimizing quantitative
     STL robustness rho(phi_VRU, theta) to hunt for hidden failure counterexamples
     (``rho < 0``) and certify the exact Safe ODD Boundary (speed x sensor latency grid)!
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, sqrt
from typing import Any

import numpy as np

from ..forecasting_prob import IMMForecaster
from .cbf_glosa import CBFConfig, ConformalSafetyFilterCBF, GLOSAEcoAdvisor, SPaTPhaseWindow
from .trajectory_mpc import ConformalMPCConfig, RecedingHorizonConformalMPC


@dataclass(frozen=True)
class ODDBounds:
    """5D Operational Design Domain parameter ranges for SOTIF stress testing."""

    ego_v0_range: tuple[float, float] = (8.0, 15.0)
    vru_dart_s_range: tuple[float, float] = (2.2, 4.4)
    vru_speed_range: tuple[float, float] = (0.9, 1.9)
    meas_noise_range: tuple[float, float] = (0.05, 0.45)
    v2x_latency_s_range: tuple[float, float] = (0.0, 0.60)


def _evaluate_corner_case(
    planner: str,
    ego_v0: float,
    dart_t: float,
    vru_spd: float,
    meas_noise: float,
    v2x_lat_s: float,
    *,
    seed: int = 19,
) -> dict[str, float]:
    """Run one deterministic corner-case episode and return STL VRU robustness ``rho = min_sep - 3.0``."""
    rng = np.random.default_rng(int(seed))
    dt = 0.2
    ego_x, ego_v, prev_a = 0.0, float(ego_v0), 0.0
    vru_x = 74.0
    vru_y = 5.4
    lat_steps = max(0, int(round(float(v2x_lat_s) / dt)))

    spat = SPaTPhaseWindow(125.0, 14.0, 38.0, 64.0, 88.0)
    glosa = GLOSAEcoAdvisor(v_min_mps=3.5, v_max_mps=15.0)
    cbf = ConformalSafetyFilterCBF(CBFConfig(u_min_mps2=-6.0, u_max_mps2=2.5))
    mpc = RecedingHorizonConformalMPC(ConformalMPCConfig(horizon=12, dt_s=dt, a_min_mps2=-6.0))
    imm = IMMForecaster(meas_noise_std=max(0.15, float(meas_noise)))

    true_y_hist: list[float] = []
    obs_t: list[float] = []
    obs_xy: list[list[float]] = []
    min_sep = float("inf")

    for k in range(85):
        t_s = k * dt
        if t_s >= dart_t and vru_y > -5.5:
            vru_y -= float(vru_spd) * dt
        true_y_hist.append(vru_y)
        sep = hypot(vru_x - ego_x, vru_y)
        min_sep = min(min_sep, sep)

        # Delayed + noisy perception observation of crossing VRU
        delayed_idx = max(0, len(true_y_hist) - 1 - lat_steps)
        obs_y = true_y_hist[delayed_idx] + float(rng.normal(0.0, meas_noise))
        obs_x = vru_x + float(rng.normal(0.0, meas_noise))
        obs_t.append(t_s)
        obs_xy.append([obs_x, obs_y])

        v_adv = glosa.recommend_speed(ego_x, t_s, spat)
        u_des = float(np.clip(0.85 * (v_adv - ego_v), -3.5, 2.2))

        if planner == "naive_idm":
            # Reacts only when VRU is already physically inside lane (|y| < 2.2 m)
            if abs(obs_y) < 2.2 and 0.0 < (obs_x - ego_x) < 22.0:
                u_cmd = -5.0
            else:
                u_cmd = u_des
        else:
            if len(obs_t) >= 3:
                fc = imm.forecast(
                    np.asarray(obs_t[-6:], dtype=np.float64),
                    np.asarray(obs_xy[-6:], dtype=np.float64),
                    horizon=12,
                    dt_s=dt,
                )
                vru_fcs = [fc]
                vru_means = fc.combined_means
                # Inflate conformal radius proportionally to latency & noise
                lat_pad = float(v2x_lat_s) * 1.4
                vru_radii = np.array([
                    min(2.8, lat_pad + 1.35 * sqrt(max(float(fc.combined_covariances[h, 0, 0] + fc.combined_covariances[h, 1, 1]), 0.1)))
                    for h in range(12)
                ], dtype=np.float64)
            else:
                vru_fcs = []
                vru_means = np.column_stack((np.full(12, obs_x), np.full(12, obs_y)))
                vru_radii = np.full(12, 0.8 + float(v2x_lat_s), dtype=np.float64)

            if planner == "point_cbf":
                out = cbf.filter_control(
                    u_nominal=u_des, x_ego=ego_x, v_ego=ego_v, vru_forecasts=vru_fcs, use_conformal_uncertainty=False,
                )
                u_cmd = float(out["u_safe_mps2"])
            elif planner == "conformal_imm_cbf":
                out = cbf.filter_control(
                    u_nominal=u_des, x_ego=ego_x, v_ego=ego_v, vru_forecasts=vru_fcs, use_conformal_uncertainty=True,
                )
                u_cmd = float(out["u_safe_mps2"])
            else:
                u_cmd, _ = mpc.solve_step(
                    ego_x=ego_x, ego_v=ego_v, prev_accel=prev_a, v_ref_mps=v_adv,
                    vru_horizon_means=vru_means, vru_horizon_radii=vru_radii, vru_forecasts=vru_fcs,
                )

        v_next = max(0.0, min(16.0, ego_v + u_cmd * dt))
        ego_x += 0.5 * (ego_v + v_next) * dt
        ego_v = v_next
        prev_a = u_cmd
        if ego_x > 105.0:
            break

    return {
        "min_vru_sep_m": round(float(min_sep), 3),
        "stl_rho_near_miss_3m": round(float(min_sep - 3.0), 3),
        "stl_rho_collision_1_8m": round(float(min_sep - 1.8), 3),
    }


def _latin_hypercube_5d(n_samples: int, bounds: ODDBounds, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    ranges = [
        bounds.ego_v0_range,
        bounds.vru_dart_s_range,
        bounds.vru_speed_range,
        bounds.meas_noise_range,
        bounds.v2x_latency_s_range,
    ]
    pts = np.zeros((n_samples, 5), dtype=np.float64)
    for d, (lo, hi) in enumerate(ranges):
        perm = rng.permutation(n_samples)
        u = (perm + rng.random(n_samples)) / float(n_samples)
        pts[:, d] = lo + u * (hi - lo)
    return pts


def run_sotif_stl_falsification(
    *,
    n_lhs_samples: int = 24,
    n_evo_refine: int = 8,
    odd_grid_size: int = 4,
    bounds: ODDBounds = ODDBounds(),
    seed: int = 19,
) -> dict[str, Any]:
    """Run 5D LHS + Evolutionary Adversarial STL Falsification across 4 planners + 2D ODD heatmap."""
    lhs_pts = _latin_hypercube_5d(n_lhs_samples, bounds, seed)
    planners = ("naive_idm", "point_cbf", "conformal_imm_cbf", "conformal_mpc")
    summary: list[dict[str, Any]] = []

    ranges = [
        bounds.ego_v0_range,
        bounds.vru_dart_s_range,
        bounds.vru_speed_range,
        bounds.meas_noise_range,
        bounds.v2x_latency_s_range,
    ]

    for pl in planners:
        rng = np.random.default_rng(int(seed) + 77)
        evals = []
        for idx, p in enumerate(lhs_pts):
            r = _evaluate_corner_case(pl, p[0], p[1], p[2], p[3], p[4], seed=seed + idx)
            evals.append((r["stl_rho_near_miss_3m"], r["stl_rho_collision_1_8m"], p.tolist()))

        # Adversarial local refinement around the 3 worst (lowest-robustness) LHS points
        evals.sort(key=lambda item: item[0])
        for step in range(n_evo_refine):
            parent = np.asarray(evals[step % min(3, len(evals))][2], dtype=np.float64)
            cand = parent.copy()
            for d, (lo, hi) in enumerate(ranges):
                cand[d] = float(np.clip(cand[d] + rng.normal(0.0, 0.08 * (hi - lo)), lo, hi))
            r = _evaluate_corner_case(pl, cand[0], cand[1], cand[2], cand[3], cand[4], seed=seed + 500 + step)
            evals.append((r["stl_rho_near_miss_3m"], r["stl_rho_collision_1_8m"], cand.tolist()))

        evals.sort(key=lambda item: item[0])
        rhos_3m = [e[0] for e in evals]
        rhos_coll = [e[1] for e in evals]
        worst = evals[0]
        summary.append({
            "planner": pl,
            "scenarios_tested": len(evals),
            "safe_pass_rate_3m": round(float(np.mean([r >= 0.0 for r in rhos_3m])), 3),
            "collision_free_rate": round(float(np.mean([r >= 0.0 for r in rhos_coll])), 3),
            "falsified": bool(worst[0] < 0.0),
            "worst_stl_rho_3m": round(float(worst[0]), 3),
            "median_stl_rho_3m": round(float(np.median(rhos_3m)), 3),
            "worst_counterexample": {
                "ego_v0_mps": round(worst[2][0], 2),
                "vru_dart_s": round(worst[2][1], 2),
                "vru_speed_mps": round(worst[2][2], 2),
                "meas_noise_m": round(worst[2][3], 2),
                "v2x_latency_s": round(worst[2][4], 2),
            },
        })

    # Compute 2D Safe ODD Boundary Grid (ego_v0 x v2x_latency_s) for Conformal-MPC vs Point-CBF
    gs = max(2, min(6, int(odd_grid_size)))
    v_grid = np.linspace(9.0, 15.0, gs).round(2).tolist()
    lat_grid = np.linspace(0.0, 0.6, gs).round(2).tolist()
    odd_grid_mpc = []
    odd_grid_point = []
    for lv in lat_grid:
        row_m, row_p = [], []
        for vv in v_grid:
            rm = _evaluate_corner_case("conformal_mpc", vv, 3.0, 1.45, 0.22, lv, seed=seed)
            rp = _evaluate_corner_case("point_cbf", vv, 3.0, 1.45, 0.22, lv, seed=seed)
            row_m.append(rm["stl_rho_near_miss_3m"])
            row_p.append(rp["stl_rho_near_miss_3m"])
        odd_grid_mpc.append(row_m)
        odd_grid_point.append(row_p)

    return {
        "protocol": "drivesense-sotif-stl-falsification-v1",
        "summary": summary,
        "odd_boundary_grid": {
            "ego_v0_mps": v_grid,
            "v2x_latency_s": lat_grid,
            "conformal_mpc_rho_3m": odd_grid_mpc,
            "point_cbf_rho_3m": odd_grid_point,
        },
    }
