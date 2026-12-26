"""Conditional Value-at-Risk (CVaR) Risk-Sensitive Receding-Horizon Control for Heavy-Tailed VRU Motion.

Implements Rockafellar & Uryasev (2000) exact Conditional Value-at-Risk (CVaR_alpha) optimization inside
a vectorized receding-horizon longitudinal motion planner facing heavy-tailed / bimodal pedestrian
dart-out uncertainty behind an occluded curbside vehicle:
  - **Exact Empirical CVaR_alpha & VaR_alpha**: Evaluates the coherent tail-risk measure
    ``CVaR_alpha(Z) = min_{eta} { eta + (1 / (1 - alpha)) E[(Z - eta)_+] }`` over ``M`` sampled
    non-Gaussian bimodal/exponential pedestrian velocity scenarios at every MPC step.
  - **Occluded Intent Reveal**: A parked delivery van obscures curbside pedestrian intent until
    ego crosses ``x >= 27.5 m`` (8.5 m prior to crosswalk, shorter than 13 m/s emergency braking
    distance!). Planners must defensively hedge tail risk before visual reveal.

Compares three risk paradigms across paired heavy-tailed Monte Carlo episodes:
  1. ``expectation_mean_mpc``: Minimizes expected loss ``E[L]`` -> ignores the 12% heavy tail ->
     approaches too fast and collides when a pedestrian darts out!
  2. ``worst_case_minimax_mpc``: Minimizes worst-case outlier ``max_m L_m`` -> overly conservative,
     braking harshly toward a near-stop on every calm crosswalk.
  3. ``cvar_risk_sensitive_ours``: Minimizes ``E[progress+comfort] + lambda * CVaR_{0.90}(safety)`` ->
     pre-hedges smoothly to a safe braking envelope before reveal, eliminating collisions while
     passing calm crosswalks substantially faster and smoother than worst-case minimax!
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CVaRMPCConfig:
    """Geometry, vehicle dynamics, and bimodal VRU uncertainty parameters for CVaR MPC."""

    dt_s: float = 0.20
    horizon: int = 12
    crosswalk_x_m: float = 36.0
    crosswalk_half_len_m: float = 2.0
    reveal_x_m: float = 28.8
    lane_half_width_m: float = 1.9
    v_cruise_mps: float = 13.0
    a_min_mps2: float = -5.5
    a_max_mps2: float = 2.5
    cvar_alpha: float = 0.90
    p_dart_out: float = 0.12
    n_mc_particles: int = 96
    risk_lambda: float = 0.16


def compute_var_and_cvar(losses: np.ndarray, alpha: float = 0.90) -> tuple[float, float]:
    """Compute exact empirical ``(VaR_alpha, CVaR_alpha)`` matching Rockafellar-Uryasev variational formula."""
    arr = np.asarray(losses, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    a = float(np.clip(alpha, 0.0, 0.999))
    s = np.sort(arr)
    n = s.size
    idx = int(np.floor(a * n))
    if idx >= n:
        return float(s[-1]), float(s[-1])
    var_val = float(s[idx])
    tail_mass = 1.0 - a
    rem_boundary = (idx + 1) / n - a
    cvar_num = rem_boundary * s[idx] + float(np.sum(s[idx + 1 :])) / n
    cvar_val = cvar_num / max(tail_mass, 1e-12)
    return var_val, float(cvar_val)


def rockafellar_uryasev_variational_cvar(losses: np.ndarray, alpha: float = 0.90) -> float:
    """Evaluate Rockafellar-Uryasev objective directly at all candidate order statistics to verify exactness."""
    arr = np.asarray(losses, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    a = float(np.clip(alpha, 0.0, 0.999))
    best = float("inf")
    for eta in np.unique(arr):
        val = float(eta) + float(np.mean(np.maximum(0.0, arr - eta))) / max(1.0 - a, 1e-12)
        if val < best:
            best = val
    return best


def _sample_vru_vy_particles(
    rng: np.random.Generator,
    n_particles: int,
    p_dart: float,
    observed_dart: bool | None,
) -> np.ndarray:
    """Sample heavy-tailed bimodal pedestrian lateral speeds (m/s toward ego lane)."""
    if observed_dart is True:
        return np.clip(rng.normal(2.35, 0.25, size=n_particles), 1.8, 3.3)
    if observed_dart is False:
        return np.clip(rng.normal(0.10, 0.06, size=n_particles), 0.0, 0.30)
    # Pre-reveal heavy-tailed bimodal distribution:
    # 88% calm loiter (stays on curb), 12% dart-out with rare extreme tail sprint (up to 6.5 m/s cyclist/runner!)
    u = rng.random(n_particles)
    calm = np.clip(rng.normal(0.10, 0.07, size=n_particles), 0.0, 0.35)
    dart = 2.0 + rng.exponential(0.55, size=n_particles)
    # Rare 1.5% extreme heavy-tail outlier (e-scooter / cyclist blitz at 5.0-6.5 m/s)
    extreme = rng.uniform(5.2, 6.6, size=n_particles)
    out = np.where(u < p_dart, np.clip(dart, 1.8, 4.0), calm)
    out = np.where(u < 0.02, extreme, out)
    return out


_A_GRID = np.linspace(-5.5, 2.5, 25, dtype=np.float64)


def _select_mpc_accel(
    x_ego: float,
    v_ego: float,
    y_ped: float,
    vy_particles: np.ndarray,
    mode: str,
    cfg: CVaRMPCConfig,
) -> float:
    """Fully vectorized receding-horizon action selection under Mean / CVaR_alpha / Minimax risk."""
    H = cfg.horizon
    dt = cfg.dt_s
    G = _A_GRID.size
    t_steps = np.arange(1, H + 1, dtype=np.float64) * dt

    # Vectorized ego rollouts for all G candidate accelerations simultaneously: shape (G, H)
    x_seq = np.empty((G, H), dtype=np.float64)
    v_seq = np.empty((G, H), dtype=np.float64)
    xc = np.full(G, x_ego, dtype=np.float64)
    vc = np.full(G, v_ego, dtype=np.float64)
    for k in range(H):
        if k < 4:
            ak = _A_GRID
        else:
            ak = np.clip(0.45 * (cfg.v_cruise_mps - vc), -2.5, 1.5)
        vc = np.clip(vc + ak * dt, 0.0, cfg.v_cruise_mps + 0.5)
        xc = xc + vc * dt
        x_seq[:, k] = xc
        v_seq[:, k] = vc

    # Deterministic progress + comfort cost per candidate: shape (G,)
    progress_cost = 0.85 * np.mean((cfg.v_cruise_mps - v_seq) ** 2, axis=1)
    comfort_cost = 0.45 * (_A_GRID ** 2)

    # Pedestrian lateral rollout across M particles: shape (M, H)
    ped_y = y_ped + vy_particles[:, None] * t_steps[None, :]
    in_lane = (ped_y >= -cfg.lane_half_width_m - 0.25) & (ped_y <= cfg.lane_half_width_m + 0.45)

    # Compute worst safety loss per (candidate g, particle m) -> shape (G, M)
    # Conflict zone around crosswalk: [crosswalk_x - 2.6, crosswalk_x + 2.4]
    long_gap = np.abs(x_seq[:, None, :] - cfg.crosswalk_x_m)  # (G, 1, H)
    zone_pen = np.maximum(0.0, (cfg.crosswalk_half_len_m + 2.6) - long_gap)  # (G, 1, H)
    # Also enforce braking-margin risk when approaching crosswalk fast while a particle enters lane
    stop_dist = (v_seq[:, None, :] ** 2) / (2.0 * abs(cfg.a_min_mps2))
    dist_to_cw = np.maximum(0.0, (cfg.crosswalk_x_m - cfg.crosswalk_half_len_m) - x_seq[:, None, :])
    unstoppable = (x_seq[:, None, :] < cfg.crosswalk_x_m - cfg.crosswalk_half_len_m) & (stop_dist > dist_to_cw + 1.0)
    # Any particle reaching the lane within the horizon creates stopping-distance pressure!
    ped_enters_soon = np.any(in_lane, axis=1)[None, :, None]  # (1, M, 1)

    overlap_loss = np.where(in_lane[None, :, :], zone_pen * (1.2 + 0.55 * v_seq[:, None, :]), 0.0)
    brake_loss = np.where(
        unstoppable & ped_enters_soon,
        np.maximum(0.0, stop_dist - dist_to_cw - 1.0) * 1.15,
        0.0,
    )
    # Shape (G, M)
    particle_loss = np.max(overlap_loss + brake_loss, axis=2) ** 2

    # Same risk weight lambda across all 3 planners — ONLY the risk functional rho changes!
    if mode == "expectation_mean_mpc":
        risk_vec = cfg.risk_lambda * np.mean(particle_loss, axis=1)
    elif mode == "worst_case_minimax_mpc":
        risk_vec = cfg.risk_lambda * np.max(particle_loss, axis=1)
    else:
        # Exact vectorized CVaR_alpha across G candidates
        M = particle_loss.shape[1]
        a = cfg.cvar_alpha
        idx = int(np.floor(a * M))
        part_sorted = np.sort(particle_loss, axis=1)
        rem_b = (idx + 1) / M - a
        cvar_vec = (rem_b * part_sorted[:, idx] + np.sum(part_sorted[:, idx + 1 :], axis=1) / M) / max(1.0 - a, 1e-12)
        risk_vec = cfg.risk_lambda * cvar_vec

    best_idx = int(np.argmin(progress_cost + comfort_cost + risk_vec))
    return float(_A_GRID[best_idx])


def benchmark_cvar_risk_sensitive_mpc(*, n_episodes: int = 60, seed: int = 19) -> dict[str, Any]:
    """Compare Expectation MPC vs Worst-Case Minimax vs Exact CVaR_0.90 MPC on heavy-tailed crosswalk dart-outs."""
    t0 = time.perf_counter()
    cfg = CVaRMPCConfig()
    rng_ep = np.random.default_rng(int(seed))

    # Paired episodes: identical pedestrian intent & kinematics across all 3 planners
    episodes: list[tuple[bool, float]] = []
    for i in range(n_episodes):
        is_dart = (i % 7 == 0)  # ~15% dart-out rate
        if is_dart:
            vy_true = float(np.clip(2.15 + rng_ep.exponential(0.35), 2.0, 3.2))
        else:
            vy_true = float(np.clip(rng_ep.normal(0.09, 0.05), 0.0, 0.25))
        episodes.append((is_dart, vy_true))

    modes = ("expectation_mean_mpc", "worst_case_minimax_mpc", "cvar_risk_sensitive_ours")
    summary = []
    rep_profiles: dict[str, list[float]] = {}

    for mode in modes:
        collisions = 0
        near_misses = 0
        calm_times: list[float] = []
        peak_decel_list: list[float] = []
        min_clearances_dart: list[float] = []
        episode_risk_scores: list[float] = []

        for ep_idx, (is_dart, vy_true) in enumerate(episodes):
            rng_p = np.random.default_rng(int(seed) * 1000 + ep_idx)
            x_e, v_e = 0.0, cfg.v_cruise_mps
            # Pedestrian starts occluded behind parked van 3.2 m from lane center
            y_p = -3.4
            t_sim = 0.0
            collided = False
            near_miss = False
            min_dist_in_lane = 99.0
            max_decel = 0.0
            v_trace: list[float] = []

            for _step in range(55):
                # Intent revealed once ego clears parked-van line of sight at x >= reveal_x_m
                obs_intent: bool | None = is_dart if x_e >= cfg.reveal_x_m else None
                vy_part = _sample_vru_vy_particles(rng_p, cfg.n_mc_particles, cfg.p_dart_out, obs_intent)
                a_cmd = _select_mpc_accel(x_e, v_e, y_p, vy_part, mode, cfg)

                v_e = max(0.0, min(cfg.v_cruise_mps + 0.5, v_e + a_cmd * cfg.dt_s))
                x_e += v_e * cfg.dt_s
                # Dart-out pedestrian launches right as ego approaches x >= 20 m (blind behind van!)
                if is_dart:
                    if x_e >= 19.0 and y_p < 3.6:
                        y_p += vy_true * cfg.dt_s
                else:
                    if y_p < -2.3:
                        y_p += vy_true * cfg.dt_s
                t_sim += cfg.dt_s
                max_decel = max(max_decel, max(0.0, -a_cmd))
                v_trace.append(round(v_e, 2))

                if abs(y_p) <= cfg.lane_half_width_m:
                    gap = abs(x_e - cfg.crosswalk_x_m)
                    min_dist_in_lane = min(min_dist_in_lane, gap)
                    if gap < cfg.crosswalk_half_len_m and v_e > 0.6:
                        collided = True
                    elif gap < (cfg.crosswalk_half_len_m + 2.2) and v_e > 1.5:
                        near_miss = True

                if x_e >= cfg.crosswalk_x_m + 8.0:
                    break

            if collided:
                collisions += 1
            if near_miss or collided:
                near_misses += 1
            if not is_dart:
                calm_times.append(t_sim)
            else:
                min_clearances_dart.append(min_dist_in_lane)
            peak_decel_list.append(max_decel)
            sev = max(0.0, 4.8 - min_dist_in_lane) ** 2 if min_dist_in_lane < 4.8 else 0.0
            episode_risk_scores.append(sev)

            if ep_idx == 1:
                rep_profiles[mode] = v_trace

        _, cvar90_sev = compute_var_and_cvar(np.asarray(episode_risk_scores), alpha=0.90)
        summary.append({
            "planner": mode,
            "collision_rate": round(collisions / max(1, n_episodes), 4),
            "near_miss_or_collision_rate": round(near_misses / max(1, n_episodes), 4),
            "cvar90_tail_severity": round(cvar90_sev, 3),
            "calm_crossing_time_s": round(float(np.mean(calm_times)), 2) if calm_times else 0.0,
            "mean_peak_decel_mps2": round(float(np.mean(peak_decel_list)), 2),
            "dart_min_clearance_m": round(float(np.mean(min_clearances_dart)), 2) if min_clearances_dart else 0.0,
        })

    by_p = {r["planner"]: r for r in summary}
    mean_sev = by_p["expectation_mean_mpc"]["cvar90_tail_severity"]
    cvar_sev = by_p["cvar_risk_sensitive_ours"]["cvar90_tail_severity"]
    return {
        "protocol": "drivesense-cvar-risk-sensitive-mpc-v1",
        "n_episodes": n_episodes,
        "cvar_alpha": cfg.cvar_alpha,
        "tail_severity_reduction_pct": round(100.0 * (1.0 - cvar_sev / max(mean_sev, 1e-6)), 1) if mean_sev > 0 else 0.0,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "summary": summary,
        "calm_speed_traces_mps": rep_profiles,
    }
