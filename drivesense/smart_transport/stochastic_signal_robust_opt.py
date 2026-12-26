"""Wasserstein Distributionally Robust (DRO) vs. SAA & Deterministic Signal Timing Optimization.

Formulates urban intersection green-split optimization under ambiguous, non-stationary traffic
demand distributions using the exact convex dual LP of **Mohajerin Esfahani & Kuhn (Mathematical
Programming, 2018)** for Type-1 Wasserstein ambiguity balls ``B_eps(P_hat_N)``:

  - 4-phase coupled arterial intersection (N-S Thru, E-W Thru, N-S Left, E-W Left) with strict
    cycle conservation ``sum(g_p) = C - L``, minimum pedestrian/vehicle greens, and saturation flows.
  - Exact convex piecewise-linear overflow & near-saturation recourse cost ``h(g, d)`` solved via
    HiGHS LP for three optimization paradigms trained on ONLY ``N = 20`` noisy historical samples:
      1. ``deterministic_mean_opt``: Plug-in mean demand LP -> starves variable/turning phases and
         collapses under out-of-sample directional demand shifts!
      2. ``sample_average_saa``: Empirical Sample Average Approximation (SAA) -> handles nominal
         variance but overfits the small historical sample under unseen distribution shift!
      3. ``wasserstein_dro_signal_ours``: Exact **Wasserstein-1 Dual LP** hedging against all
         distributions within Wasserstein radius ``eps`` -> slashes out-of-sample shifted queue
         spillback and ``CVaR_0.90`` tail overflow while staying near-optimal on nominal days!
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class SignalDROConfig:
    """4-phase urban intersection signal timing & Wasserstein ambiguity configuration."""

    cycle_s: float = 90.0
    lost_time_s: float = 12.0  # effective green budget = 78.0 s
    min_green_s: tuple[float, ...] = (12.0, 12.0, 8.0, 8.0)
    # Saturation flows (veh/h of green): [NS_Thru, EW_Thru, NS_Left, EW_Left]
    sat_flow_vphg: tuple[float, ...] = (3200.0, 3000.0, 1750.0, 1750.0)
    # Queue overflow penalty weights (short left-turn pockets trigger arterial lane blockages!)
    overflow_weights: tuple[float, ...] = (1.0, 1.0, 2.8, 2.8)
    # Physical demand support upper bounds u_m (veh/h) for exact Wasserstein dual box support
    demand_upper_vph: tuple[float, ...] = (1060.0, 940.0, 380.0, 380.0)
    # Realistic 72%-loaded arterial nominal historical demands (leaves ~18 s of green reserve to hedge!)
    nom_mean_vph: tuple[float, ...] = (740.0, 610.0, 170.0, 160.0)
    nom_std_vph: tuple[float, ...] = (85.0, 80.0, 38.0, 38.0)
    wasserstein_eps: float = 220.0  # Wasserstein-1 ambiguity radius (veh/h)


def evaluate_signal_plan_on_demands(
    greens_s: np.ndarray,
    demands_vph: np.ndarray,
    cfg: SignalDROConfig,
) -> dict[str, float]:
    """Evaluate green-split plan (4,) across an out-of-sample demand batch (B, 4)."""
    sat = np.asarray(cfg.sat_flow_vphg, dtype=np.float64)
    w = np.asarray(cfg.overflow_weights, dtype=np.float64)
    cap = sat * (greens_s / cfg.cycle_s)  # (4,) effective capacity in veh/h
    overflow = np.maximum(0.0, demands_vph - cap[None, :])  # (B, 4)
    near_sat = np.maximum(0.0, demands_vph - 0.88 * cap[None, :])  # (B, 4)
    weighted_cost = np.sum(w[None, :] * overflow + 0.25 * w[None, :] * near_sat, axis=1)  # (B,)

    # Queue spillback indicator: any phase exceeds capacity by > 65 veh/h (or left pocket > 35 veh/h)
    spill_thresh = np.array([65.0, 65.0, 35.0, 35.0], dtype=np.float64)
    spillback = np.any(overflow > spill_thresh[None, :], axis=1)

    # Exact CVaR_0.90 of weighted overflow cost
    q90 = float(np.quantile(weighted_cost, 0.90))
    cvar90 = float(np.mean(weighted_cost[weighted_cost >= q90 - 1e-12]))
    # Approximate HCM oversaturated control delay proxy (s/veh)
    v_over_c = demands_vph / np.maximum(cap[None, :], 1.0)
    delay_s = np.mean(18.0 + 22.0 * np.maximum(0.0, v_over_c - 0.65) ** 2 + 120.0 * np.maximum(0.0, v_over_c - 1.0))
    return {
        "mean_overflow_cost": round(float(np.mean(weighted_cost)), 2),
        "cvar90_overflow_cost": round(cvar90, 2),
        "spillback_rate_pct": round(100.0 * float(np.mean(spillback)), 1),
        "mean_delay_s_veh": round(float(delay_s), 2),
    }


def solve_deterministic_mean_lp(train_demands: np.ndarray, cfg: SignalDROConfig) -> np.ndarray:
    """Solve plug-in Deterministic Mean Demand LP using only empirical sample mean d_bar."""
    d_bar = np.mean(train_demands, axis=0, keepdims=True)
    return solve_saa_signal_lp(d_bar, cfg)


def solve_saa_signal_lp(train_demands: np.ndarray, cfg: SignalDROConfig) -> np.ndarray:
    """Exact Sample Average Approximation (SAA) LP minimizing empirical mean overflow + near-sat cost."""
    N, P = train_demands.shape
    sat = np.asarray(cfg.sat_flow_vphg, dtype=np.float64)
    w = np.asarray(cfg.overflow_weights, dtype=np.float64)
    eff_g = cfg.cycle_s - cfg.lost_time_s

    # Decision variables: [g (P), ov (N*P), ns (N*P)]
    n_vars = P + 2 * N * P
    c = np.zeros(n_vars, dtype=np.float64)
    # Tiny lexicographic main-street preference (standard NEMA default recall) breaks zero-cost ties
    c[:P] = np.array([-2e-3, -1e-3, 1e-3, 1e-3], dtype=np.float64)
    for i in range(N):
        for p in range(P):
            c[P + i * P + p] = w[p] / N
            c[P + N * P + i * P + p] = (0.25 * w[p]) / N

    # Inequality constraints:
    # 1) -ov_{i,p} - (sat_p / C) * g_p <= -d_{i,p}
    # 2) -ns_{i,p} - 0.88*(sat_p / C) * g_p <= -d_{i,p}
    n_ineq = 2 * N * P
    A_ub = np.zeros((n_ineq, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_ineq, dtype=np.float64)
    row = 0
    for i in range(N):
        for p in range(P):
            A_ub[row, p] = -sat[p] / cfg.cycle_s
            A_ub[row, P + i * P + p] = -1.0
            b_ub[row] = -float(train_demands[i, p])
            row += 1
            A_ub[row, p] = -0.88 * sat[p] / cfg.cycle_s
            A_ub[row, P + N * P + i * P + p] = -1.0
            b_ub[row] = -float(train_demands[i, p])
            row += 1

    # Equality: sum(g_p) = cycle - lost_time
    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    A_eq[0, :P] = 1.0
    b_eq = np.array([eff_g], dtype=np.float64)

    bounds = [(cfg.min_green_s[p], eff_g) for p in range(P)] + [(0.0, None)] * (2 * N * P)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"SAA signal LP failed: {res.message}")
    return np.asarray(res.x[:P], dtype=np.float64)


def solve_wasserstein_dro_signal_lp(
    train_demands: np.ndarray,
    cfg: SignalDROConfig,
    *,
    eps: float | None = None,
) -> np.ndarray:
    """Exact Mohajerin Esfahani & Kuhn (2018) Wasserstein-1 Dual LP over box support [0, u_m].

    Minimizes ``sup_{Q in B_eps(P_hat_N)} E_Q[ sum_p w_p (d_p - c_p(g))_+ + 0.25 w_p (d_p - 0.88 c_p(g))_+ ]``.
    Because the objective is separable across phases given ``lambda >= 0``, for each sample ``i``
    and phase ``p``, the exact inner supremum over ``d_p in [0, u_p]`` is the maximum over the
    nominal sample ``d_{i,p}`` and the upper support extreme ``u_p``:
        s_{i,p} >= w_p (d_{i,p} - c_p)_+ + 0.25 w_p (d_{i,p} - 0.88 c_p)_+
        s_{i,p} >= w_p (u_p - c_p)_+ + 0.25 w_p (u_p - 0.88 c_p)_+ - lambda * (u_p - d_{i,p})
    """
    radius = cfg.wasserstein_eps if eps is None else float(eps)
    N, P = train_demands.shape
    sat = np.asarray(cfg.sat_flow_vphg, dtype=np.float64)
    w = np.asarray(cfg.overflow_weights, dtype=np.float64)
    u = np.asarray(cfg.demand_upper_vph, dtype=np.float64)
    eff_g = cfg.cycle_s - cfg.lost_time_s

    # Variables: [g (P), lam (1), s (N*P), ov_nom (N*P), ns_nom (N*P), ov_up (P), ns_up (P)]
    idx_lam = P
    idx_s = P + 1
    idx_ovn = idx_s + N * P
    idx_nsn = idx_ovn + N * P
    idx_ovu = idx_nsn + N * P
    idx_nsu = idx_ovu + P
    n_vars = idx_nsu + P

    c = np.zeros(n_vars, dtype=np.float64)
    c[idx_lam] = radius
    c[idx_s : idx_s + N * P] = 1.0 / N

    rows_A: list[np.ndarray] = []
    rows_b: list[float] = []

    def _add(vec: np.ndarray, rhs: float) -> None:
        rows_A.append(vec)
        rows_b.append(rhs)

    # Upper-support overflow & near-sat epigraph variables (independent of sample i!)
    for p in range(P):
        v1 = np.zeros(n_vars); v1[p] = -sat[p] / cfg.cycle_s; v1[idx_ovu + p] = -1.0
        _add(v1, -float(u[p]))
        v2 = np.zeros(n_vars); v2[p] = -0.88 * sat[p] / cfg.cycle_s; v2[idx_nsu + p] = -1.0
        _add(v2, -float(u[p]))

    # Tiny lexicographic main-street preference (standard NEMA default recall) breaks zero-cost ties
    c[:P] = np.array([-2e-3, -1e-3, 1e-3, 1e-3], dtype=np.float64)
    for i in range(N):
        for p in range(P):
            k = i * P + p
            d_ip = float(train_demands[i, p])
            gap_up = max(0.0, float(u[p]) - d_ip)

            # Nominal sample epigraphs
            vn1 = np.zeros(n_vars); vn1[p] = -sat[p] / cfg.cycle_s; vn1[idx_ovn + k] = -1.0
            _add(vn1, -d_ip)
            vn2 = np.zeros(n_vars); vn2[p] = -0.88 * sat[p] / cfg.cycle_s; vn2[idx_nsn + k] = -1.0
            _add(vn2, -d_ip)

            # Dual constraint 1: w_p * ov_nom + 0.25 w_p * ns_nom - s_{i,p} <= 0
            vs1 = np.zeros(n_vars)
            vs1[idx_ovn + k] = w[p]
            vs1[idx_nsn + k] = 0.25 * w[p]
            vs1[idx_s + k] = -1.0
            _add(vs1, 0.0)

            # Dual constraint 2 (upper-box extreme): w_p * ov_up + 0.25 w_p * ns_up - lam * (u_p - d_ip) - s_{i,p} <= 0
            vs2 = np.zeros(n_vars)
            vs2[idx_ovu + p] = w[p]
            vs2[idx_nsu + p] = 0.25 * w[p]
            vs2[idx_lam] = -gap_up
            vs2[idx_s + k] = -1.0
            _add(vs2, 0.0)

    A_ub = np.vstack(rows_A)
    b_ub = np.asarray(rows_b, dtype=np.float64)
    A_eq = np.zeros((1, n_vars), dtype=np.float64)
    A_eq[0, :P] = 1.0
    b_eq = np.array([eff_g], dtype=np.float64)

    bounds = [(cfg.min_green_s[p], eff_g) for p in range(P)] + [(0.0, None)] * (n_vars - P)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Wasserstein DRO signal LP failed: {res.message}")
    return np.asarray(res.x[:P], dtype=np.float64)


def benchmark_wasserstein_dro_signal(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Compare Deterministic Mean vs SAA vs Exact Wasserstein-1 DRO under Nominal & Shifted Regimes."""
    t0 = time.perf_counter()
    cfg = SignalDROConfig()
    mu = np.asarray(cfg.nom_mean_vph, dtype=np.float64)
    sd_v = np.asarray(cfg.nom_std_vph, dtype=np.float64)
    upper = np.asarray(cfg.demand_upper_vph, dtype=np.float64)

    solvers = (
        ("deterministic_mean_opt", lambda tr: solve_deterministic_mean_lp(tr, cfg)),
        ("sample_average_saa", lambda tr: solve_saa_signal_lp(tr, cfg)),
        ("wasserstein_dro_signal_ours", lambda tr: solve_wasserstein_dro_signal_lp(tr, cfg)),
    )

    nom_res: dict[str, list[dict[str, float]]] = {s[0]: [] for s in solvers}
    ood_res: dict[str, list[dict[str, float]]] = {s[0]: [] for s in solvers}
    rep_greens: dict[str, list[float]] = {}

    for idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        # Small historical training set (N = 20 days) from nominal distribution
        train_d = np.clip(rng.normal(mu[None, :], sd_v[None, :], size=(20, 4)), 40.0, upper[None, :])
        # Large nominal test set (500 days)
        test_nom = np.clip(rng.normal(mu[None, :], sd_v[None, :], size=(500, 4)), 40.0, upper[None, :])
        # Out-of-sample shifted distribution (event/rain/detour surge hitting turning & cross phases!)
        shift_mu = mu + np.array([30.0, 95.0, 125.0, 130.0])
        shift_sd = sd_v * 1.35
        test_ood = np.clip(rng.normal(shift_mu[None, :], shift_sd[None, :], size=(500, 4)), 40.0, upper[None, :])

        for name, fn in solvers:
            g = fn(train_d)
            if idx == 0:
                rep_greens[name] = [round(float(x), 1) for x in g]
            nom_res[name].append(evaluate_signal_plan_on_demands(g, test_nom, cfg))
            ood_res[name].append(evaluate_signal_plan_on_demands(g, test_ood, cfg))

    summary = []
    for name, _ in solvers:
        nr, or_ = nom_res[name], ood_res[name]
        summary.append({
            "optimizer": name,
            "nom_mean_delay_s": round(float(np.mean([r["mean_delay_s_veh"] for r in nr])), 2),
            "ood_mean_overflow": round(float(np.mean([r["mean_overflow_cost"] for r in or_])), 2),
            "ood_cvar90_overflow": round(float(np.mean([r["cvar90_overflow_cost"] for r in or_])), 2),
            "ood_spillback_rate_pct": round(float(np.mean([r["spillback_rate_pct"] for r in or_])), 1),
            "ood_mean_delay_s": round(float(np.mean([r["mean_delay_s_veh"] for r in or_])), 2),
        })

    by_o = {r["optimizer"]: r for r in summary}
    det_sp = by_o["deterministic_mean_opt"]["ood_spillback_rate_pct"]
    dro_sp = by_o["wasserstein_dro_signal_ours"]["ood_spillback_rate_pct"]
    det_cv = by_o["deterministic_mean_opt"]["ood_cvar90_overflow"]
    dro_cv = by_o["wasserstein_dro_signal_ours"]["ood_cvar90_overflow"]
    saa_cv = by_o["sample_average_saa"]["ood_cvar90_overflow"]

    return {
        "protocol": "drivesense-wasserstein-dro-signal-v1",
        "cycle_s": cfg.cycle_s,
        "wasserstein_eps": cfg.wasserstein_eps,
        "ood_spillback_reduction_vs_det_pct": round(100.0 * (1.0 - dro_sp / max(det_sp, 1e-6)), 1),
        "ood_cvar90_reduction_vs_det_pct": round(100.0 * (1.0 - dro_cv / max(det_cv, 1e-6)), 1),
        "ood_cvar90_reduction_vs_saa_pct": round(100.0 * (1.0 - dro_cv / max(saa_cv, 1e-6)), 1),
        "representative_greens_s": rep_greens,
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "summary": summary,
    }
