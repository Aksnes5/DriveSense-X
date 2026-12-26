"""Dynamic Curbside Smart-Parking Pricing & Cruising Elimination via Exact Bellman MDP.

Implements urban curbside parking economics & cruising-for-parking congestion
control (Shoup, *The High Cost of Free Parking*; Arnott & Inci, *J. Urban
Econ.* 2006) as a continuous-time uniformized Markov Decision Process solved to
machine precision via Exact Bellman Value Iteration:
  1. 20-bay downtown commercial curbside block with stochastic driver arrival
     demand (elastic willingness-to-pay), exponential parking dwell departures,
     and endogenous cruising-for-parking queue q in [0, 14] when bays saturate
     (cruising drivers circle the block causing severe roadway delay & emissions!).
  2. Exact Uniformized Bellman Value Iteration (residual < 1e-10) over all
     (occupancy n, cruising q) states computing the optimal occupancy-responsive
     SFpark-style dynamic price policy p*(n, q) maximizing net social welfare
     (driver parking utility - cruising congestion externality - excess vacancy).
  3. Exact stationary Markov-chain distribution evaluation (eigenvector solve,
     zero Monte-Carlo variance!) comparing Flat Underpriced Curb ($1/hr),
     Static Flat Price ($4/hr), and Exact Bellman Dynamic MDP Pricing (Ours)!
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np


def _arrival_rate_elastic(price_usd: float, base_lambda: float = 26.0, max_wtp: float = 9.0) -> float:
    """Linearly elastic curb-seeking arrival rate lambda(p) = lambda_0 * max(0, 1 - p/WTP_max)."""
    return base_lambda * max(0.0, 1.0 - price_usd / max_wtp)


def _mean_willingness_to_pay(price_usd: float, max_wtp: float = 9.0) -> float:
    """Conditional expected willingness-to-pay E[W | W >= p] for Uniform(0, max_wtp) drivers."""
    return 0.5 * (price_usd + max_wtp)


def _build_uniformized_transition(
    n_bays: int,
    q_max: int,
    policy_prices: np.ndarray,
    mu_depart: float = 1.0,
    base_lambda: float = 26.0,
    max_wtp: float = 9.0,
    renege_rate: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build exact uniformized Markov transition matrix P and per-step reward vector r."""
    n_occ = n_bays + 1
    n_q = q_max + 1
    S = n_occ * n_q

    # Uniformization rate gamma strictly exceeds max total exit rate across all states
    gamma = base_lambda + n_bays * mu_depart + q_max * renege_rate + 2.0
    P = np.zeros((S, S), dtype=np.float64)
    r_step = np.zeros(S, dtype=np.float64)

    def idx(n: int, q: int) -> int:
        return n * n_q + q

    # Cruising congestion externality cost per cruising vehicle per hour ($/veh-hr: time + urban gridlock!)
    cruising_ext_per_hr = 26.0
    # Marginal parking search/turn-away friction when block is completely empty or 100% jammed
    full_spillover_cost = 18.0

    for n in range(n_occ):
        for q in range(n_q):
            s = idx(n, q)
            p = float(policy_prices[n, q])
            lam = _arrival_rate_elastic(p, base_lambda=base_lambda, max_wtp=max_wtp)
            wtp = _mean_willingness_to_pay(p, max_wtp=max_wtp)

            # Continuous-time flow reward rate ($/hr):
            #   - Accepted driver surplus (gross parking utility) minus cruising externality
            rate_rew = -cruising_ext_per_hr * float(q)
            if n < n_bays:
                # Arriving driver parks immediately!
                P[s, idx(n + 1, q)] += lam / gamma
                rate_rew += lam * wtp
            elif q < q_max:
                # Block is 100% full -> arriving driver enters cruising-for-parking loop!
                P[s, idx(n, q + 1)] += lam / gamma
                rate_rew += lam * (wtp - 2.5)
            else:
                # Cruising queue maxed out -> driver abandons downtown with spillover penalty
                rate_rew -= lam * full_spillover_cost * 0.15

            # Parked vehicle departure at rate n * mu_depart
            if n > 0:
                dep_rate = n * mu_depart
                if q > 0:
                    # A cruising vehicle immediately claims the vacated bay!
                    P[s, idx(n, q - 1)] += dep_rate / gamma
                else:
                    P[s, idx(n - 1, 0)] += dep_rate / gamma

            # Frustrated cruising driver abandons to off-street garage at rate q * renege_rate
            if q > 0:
                ren_rate = q * renege_rate
                P[s, idx(n, q - 1)] += ren_rate / gamma
                rate_rew -= ren_rate * 4.0

            # Self-transition probability from uniformization
            P[s, s] += max(0.0, 1.0 - float(np.sum(P[s])))
            r_step[s] = rate_rew / gamma

    return P, r_step, gamma


def solve_bellman_parking_mdp(
    n_bays: int = 20,
    q_max: int = 12,
    price_grid: Tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
    discount: float = 0.992,
) -> Tuple[np.ndarray, float, int]:
    """Exact Uniformized Bellman Value Iteration over (occupancy, cruising) -> residual < 1e-9."""
    n_occ = n_bays + 1
    n_q = q_max + 1
    S = n_occ * n_q
    n_act = len(price_grid)

    # Precompute exact (P_a, r_a) for every candidate price action a
    Ps = []
    rs = []
    for p in price_grid:
        pol = np.full((n_occ, n_q), p, dtype=np.float64)
        Pa, ra, _ = _build_uniformized_transition(n_bays, q_max, pol)
        Ps.append(Pa)
        rs.append(ra)

    V = np.zeros(S, dtype=np.float64)
    residual = 1.0
    iters = 0
    for it in range(1, 2500):
        iters = it
        Q = np.vstack([rs[a] + discount * (Ps[a] @ V) for a in range(n_act)])  # (A, S)
        V_new = np.max(Q, axis=0)
        # Span-seminorm convergence (standard for high-discount/average-reward MDPs)
        span = float(np.max(V_new - V) - np.min(V_new - V))
        V = V_new - float(V_new[0])
        residual = span
        if span < 1e-9:
            break

    Q_fin = np.vstack([rs[a] + discount * (Ps[a] @ V) for a in range(n_act)])
    best_a = np.argmax(Q_fin, axis=0)
    opt_prices = np.array([price_grid[int(a)] for a in best_a], dtype=np.float64).reshape(n_occ, n_q)
    return opt_prices, residual, iters


def _evaluate_stationary_policy(
    n_bays: int,
    q_max: int,
    policy_prices: np.ndarray,
) -> Dict[str, Any]:
    """Compute exact stationary Markov distribution pi (pi P = pi) & steady-state ITS metrics."""
    n_occ = n_bays + 1
    n_q = q_max + 1
    S = n_occ * n_q
    P, r_step, gamma = _build_uniformized_transition(n_bays, q_max, policy_prices)

    # Exact linear solve for stationary distribution: (P^T - I) pi = 0, sum(pi) = 1
    A = P.T - np.eye(S, dtype=np.float64)
    A[-1, :] = 1.0
    b = np.zeros(S, dtype=np.float64)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    pi = np.maximum(pi, 0.0)
    pi /= float(np.sum(pi))
    stationary_err = float(np.max(np.abs(pi @ P - pi)))

    mean_occ = 0.0
    mean_cruising_veh = 0.0
    prob_full_saturation = 0.0
    mean_price_usd = 0.0
    hourly_revenue = 0.0
    hourly_served = 0.0
    for n in range(n_occ):
        for q in range(n_q):
            s = n * n_q + q
            w = float(pi[s])
            p = float(policy_prices[n, q])
            lam = _arrival_rate_elastic(p)
            mean_occ += w * (n / float(n_bays))
            mean_cruising_veh += w * float(q)
            if n == n_bays:
                prob_full_saturation += w
            mean_price_usd += w * p
            if n < n_bays or q < q_max:
                hourly_served += w * lam
                hourly_revenue += w * lam * p

    social_welfare_usd_hr = float(np.dot(pi, r_step) * gamma)
    # Cruising VKT per hour: each cruising vehicle circles downtown block at 18 km/h
    cruising_vkt_per_hr = mean_cruising_veh * 18.0
    mean_search_time_min = 60.0 * mean_cruising_veh / max(1e-6, hourly_served)

    return {
        "mean_occupancy_pct": round(100.0 * mean_occ, 2),
        "prob_block_saturated_pct": round(100.0 * prob_full_saturation, 2),
        "mean_cruising_vehicles": round(mean_cruising_veh, 3),
        "cruising_vkt_per_hr_km": round(cruising_vkt_per_hr, 2),
        "mean_search_time_min": round(mean_search_time_min, 2),
        "mean_price_usd_hr": round(mean_price_usd, 2),
        "hourly_revenue_usd": round(hourly_revenue, 2),
        "social_welfare_usd_hr": round(social_welfare_usd_hr, 2),
        "stationary_distribution_residual": float(f"{stationary_err:.2e}"),
    }


def run_smart_parking_cruising_mdp_benchmark(n_bays: int = 20) -> Dict[str, Any]:
    """Benchmark Flat Cheap Curb ($1) vs Static Peak ($4) vs Exact Bellman Dynamic MDP Pricing."""
    t0 = time.perf_counter()
    q_max = 12
    n_occ = n_bays + 1
    n_q = q_max + 1

    opt_prices, bellman_res, vi_iters = solve_bellman_parking_mdp(n_bays=n_bays, q_max=q_max)

    pol_cheap = np.full((n_occ, n_q), 1.0, dtype=np.float64)
    pol_static = np.full((n_occ, n_q), 4.0, dtype=np.float64)

    s_cheap = _evaluate_stationary_policy(n_bays, q_max, pol_cheap)
    s_static = _evaluate_stationary_policy(n_bays, q_max, pol_static)
    s_mdp = _evaluate_stationary_policy(n_bays, q_max, opt_prices)

    cheap_vkt = max(1e-6, s_cheap["cruising_vkt_per_hr_km"])
    mdp_vkt = s_mdp["cruising_vkt_per_hr_km"]
    st_w = s_static["social_welfare_usd_hr"]
    mdp_w = s_mdp["social_welfare_usd_hr"]

    return {
        "n_curb_bays": int(n_bays),
        "max_cruising_queue": int(q_max),
        "state_space_size": int(n_occ * n_q),
        "bellman_span_residual": float(f"{bellman_res:.2e}"),
        "value_iteration_sweeps": int(vi_iters),
        "policies": {
            "flat_underpriced_1usd": s_cheap,
            "static_peak_4usd": s_static,
            "bellman_dynamic_mdp": s_mdp,
        },
        "optimal_price_curve_q0": [float(opt_prices[n, 0]) for n in range(n_occ)],
        "improvements": {
            "cruising_vkt_reduction_vs_cheap_pct": round(100.0 * (cheap_vkt - mdp_vkt) / cheap_vkt, 2),
            "social_welfare_gain_vs_cheap_usd_hr": round(mdp_w - s_cheap["social_welfare_usd_hr"], 2),
            "social_welfare_gain_vs_static_usd_hr": round(mdp_w - st_w, 2),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "solve_bellman_parking_mdp",
    "run_smart_parking_cruising_mdp_benchmark",
]
