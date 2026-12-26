"""Dynamic Origin-Destination (OD) Matrix Estimation from Sparse Camera/Loop Link Counts.

Solves the classical underdetermined transportation demand inverse problem (Cascetta 1984;
Bell 1991; Spiess 1990): given a stale historical prior OD demand vector ``x_0`` and noisy
observed link traffic counts ``y = A x + eps`` on a subset of monitored links (e.g., DriveSense-X
virtual camera loops):
  1. **Generalized Least Squares (GLS / Bayesian MAP)** via L-BFGS-B box-constrained QP:
     ``min_{x >= 0} (A x - y)^T W_y^{-1} (A x - y) + lambda (x - x_0)^T W_0^{-1} (x - x_0)``
  2. **Maximum-Entropy / Information-Minimizing Multiplicative Bregman IPF**:
     ``min_{x >= 0} KL(x || x_0)`` subject to observed link count consistency via iterative
     proportional scaling ``x <- x * prod_a (y_a / (Ax)_a)^{eta A_{a,k}}``
  3. **Official UK/US DOT GEH Statistic Validation**:
     ``GEH = sqrt(2 (M - C)^2 / (M + C))``, reporting percentage of links achieving the
     highway engineering standard ``GEH < 5.0``, alongside true OD matrix RMSE/MAPE!
"""

from __future__ import annotations

from math import sqrt
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .network_assignment import UrbanRoadNetwork, build_urban_grid_network


def compute_geh_statistic(modeled: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Official DOT GEH traffic-volume validation statistic: ``sqrt(2 (M - C)^2 / (M + C))``."""
    m = np.maximum(0.0, np.asarray(modeled, dtype=np.float64))
    c = np.maximum(0.0, np.asarray(observed, dtype=np.float64))
    denom = np.maximum(m + c, 1e-6)
    return np.sqrt(2.0 * ((m - c) ** 2) / denom)


def build_logit_assignment_matrix(
    net: UrbanRoadNetwork,
    od_pairs: list[tuple[int, int]],
    *,
    theta_logit: float = 0.25,
    k_paths: int = 3,
) -> np.ndarray:
    """Construct proportional assignment matrix ``A`` (n_links x n_od) via k-path Dial/Logit route split."""
    n_links = len(net.links)
    n_od = len(od_pairs)
    a_mat = np.zeros((n_links, n_od), dtype=np.float64)

    # Enumerate up to k_paths loopless shortest paths via Yen-style link-penalty perturbation
    base_costs = np.array([lk.free_flow_min for lk in net.links], dtype=np.float64)

    for j, (orig, dest) in enumerate(od_pairs):
        found_paths: list[tuple[list[int], float]] = []
        seen_sigs: set[tuple[int, ...]] = set()
        pen = np.ones(n_links, dtype=np.float64)

        for _ in range(k_paths * 3):
            path_idx = net.shortest_path_links(orig, dest, base_costs * pen)
            if not path_idx:
                break
            sig = tuple(path_idx)
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                true_c = float(np.sum(base_costs[path_idx]))
                found_paths.append((path_idx, true_c))
                if len(found_paths) >= k_paths:
                    break
            # Penalize used links slightly to discover alternative arterial paths
            for li in path_idx:
                pen[li] *= 1.38

        if not found_paths:
            continue
        costs = np.array([c for _, c in found_paths], dtype=np.float64)
        c_min = float(np.min(costs))
        weights = np.exp(-theta_logit * (costs - c_min))
        probs = weights / max(float(np.sum(weights)), 1e-12)
        for (path_idx, _), p in zip(found_paths, probs):
            for li in path_idx:
                a_mat[li, j] += float(p)

    return a_mat


def estimate_od_gls(
    a_obs: np.ndarray,
    y_obs: np.ndarray,
    x_prior: np.ndarray,
    *,
    prior_weight: float = 0.12,
    obs_sigma_rel: float = 0.05,
) -> np.ndarray:
    """Non-negative Generalized Least Squares (Bayesian MAP) OD estimator via analytical L-BFGS-B."""
    n_od = len(x_prior)
    w_y = 1.0 / np.maximum((obs_sigma_rel * np.maximum(y_obs, 40.0)) ** 2, 1.0)
    w_0 = float(prior_weight) / np.maximum((0.35 * np.maximum(x_prior, 50.0)) ** 2, 1.0)

    def _obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        res_y = a_obs @ x - y_obs
        res_0 = x - x_prior
        val = float(np.dot(w_y * res_y, res_y) + np.dot(w_0 * res_0, res_0))
        grad = 2.0 * (a_obs.T @ (w_y * res_y) + w_0 * res_0)
        return val, grad

    bounds = [(0.0, None)] * n_od
    res = minimize(_obj_and_grad, x_prior.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 180})
    return np.maximum(0.0, res.x)


def estimate_od_entropy_ipf(
    a_obs: np.ndarray,
    y_obs: np.ndarray,
    x_prior: np.ndarray,
    *,
    n_iters: int = 80,
    damping: float = 0.65,
) -> np.ndarray:
    """Information-Minimizing Multiplicative Bregman / Entropy IPF OD estimator (Bell 1991)."""
    x = np.maximum(1.0, np.asarray(x_prior, dtype=np.float64).copy())
    y = np.maximum(1.0, np.asarray(y_obs, dtype=np.float64))
    col_sum = np.maximum(np.sum(a_obs, axis=0), 1e-6)

    for _ in range(n_iters):
        y_hat = np.maximum(1e-3, a_obs @ x)
        ratios = np.clip(y / y_hat, 0.25, 4.0)
        # Geometric weighted multiplicative update (guaranteed strictly positive & KL-monotone)
        log_mult = (a_obs.T @ np.log(ratios)) / col_sum
        x = x * np.exp(damping * log_mult)
    return x


def benchmark_dynamic_od_estimation(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    sensor_coverage_frac: float = 0.58,
    count_noise_rel: float = 0.04,
) -> dict[str, Any]:
    """5-seed OD Matrix Estimation benchmark on the 12-Node Urban Grid under 35% demand shift + sparse camera loops."""
    net = build_urban_grid_network()
    # Select 14 realistic multi-corridor OD pairs across the 12-node urban grid (eastbound/north-south)
    od_pairs = [
        (0, 11), (0, 10), (0, 7), (0, 3), (1, 11),
        (1, 7), (1, 10), (4, 11), (4, 7), (4, 3),
        (5, 11), (5, 7), (8, 3), (8, 7),
    ]
    a_full = build_logit_assignment_matrix(net, od_pairs)
    n_links, n_od = a_full.shape

    # Informative sensor link subset: greedy leverage/coverage selection maximizing OD observability
    n_sensors = max(6, int(round(sensor_coverage_frac * n_links)))
    selected_links: list[int] = []
    covered_od = np.zeros(n_od, dtype=np.float64)
    for _ in range(n_sensors):
        best_l, best_gain = -1, -1.0
        for li in range(n_links):
            if li in selected_links:
                continue
            # Diminishing-returns observability gain: log(1 + a_li / (1 + covered_od))
            gain = float(np.sum(np.log1p(a_full[li] / (1.0 + covered_od))))
            if gain > best_gain:
                best_gain = gain
                best_l = li
        if best_l >= 0:
            selected_links.append(best_l)
            covered_od += a_full[best_l]
    selected_links.sort()
    a_obs = a_full[selected_links]

    methods = ("stale_prior_od", "entropy_bregman_ipf", "gls_bayesian_map_ours")
    grouped: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rep_comparison: dict[str, Any] = {}

    for sd_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        # Stale historical prior OD demand (veh/hr)
        x_prior = rng.uniform(220.0, 560.0, size=n_od)
        # True shifted peak-hour OD demand (surge on eastbound CBD corridors + drop on periphery)
        shift_factor = np.array([1.48, 1.35, 1.42, 1.28, 0.78, 1.45, 1.32, 0.82, 1.25, 0.75, 1.38, 1.20, 0.72, 1.30])
        x_true = x_prior * shift_factor * rng.uniform(0.92, 1.08, size=n_od)

        y_true_full = a_full @ x_true
        y_obs = np.maximum(10.0, y_true_full[selected_links] * (1.0 + rng.normal(0.0, count_noise_rel, size=n_sensors)))

        t0 = time.perf_counter()
        x_ipf = estimate_od_entropy_ipf(a_obs, y_obs, x_prior)
        ms_ipf = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        x_gls = estimate_od_gls(a_obs, y_obs, x_prior, prior_weight=0.14)
        ms_gls = (time.perf_counter() - t1) * 1000.0

        for name, x_est, ms in (
            ("stale_prior_od", x_prior, 0.0),
            ("entropy_bregman_ipf", x_ipf, ms_ipf),
            ("gls_bayesian_map_ours", x_gls, ms_gls),
        ):
            od_rmse = sqrt(float(np.mean((x_est - x_true) ** 2)))
            od_mape = float(np.mean(np.abs(x_est - x_true) / np.maximum(x_true, 1.0))) * 100.0
            y_pred_full = a_full @ x_est
            geh_all = compute_geh_statistic(y_pred_full, y_true_full)
            geh_lt_5 = float(np.mean(geh_all < 5.0))
            unobs_idx = [i for i in range(n_links) if i not in selected_links]
            unobs_geh_lt_5 = float(np.mean(geh_all[unobs_idx] < 5.0)) if unobs_idx else 1.0
            grouped[name].append({
                "od_rmse_vph": od_rmse,
                "od_mape_pct": od_mape,
                "mean_geh_all_links": float(np.mean(geh_all)),
                "geh_lt_5_compliance_all": geh_lt_5,
                "geh_lt_5_unobserved_links": unobs_geh_lt_5,
                "solve_ms": ms,
            })

        if sd_idx == 0:
            rep_comparison = {
                "od_labels": [f"{o}->{d}" for o, d in od_pairs],
                "x_true": np.round(x_true, 1).tolist(),
                "x_prior": np.round(x_prior, 1).tolist(),
                "x_gls": np.round(x_gls, 1).tolist(),
                "x_ipf": np.round(x_ipf, 1).tolist(),
            }

    summary = []
    for m in methods:
        runs = grouped[m]
        row: dict[str, Any] = {"method": m, "n_seeds": len(seeds)}
        for k in ("od_rmse_vph", "od_mape_pct", "mean_geh_all_links", "geh_lt_5_compliance_all", "geh_lt_5_unobserved_links", "solve_ms"):
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 3)
        summary.append(row)

    prior_rmse = summary[0]["od_rmse_vph_mean"]
    gls_rmse = summary[2]["od_rmse_vph_mean"]
    return {
        "protocol": "drivesense-dynamic-od-estimation-v1",
        "n_links_total": n_links,
        "n_monitored_links": n_sensors,
        "n_od_pairs": n_od,
        "od_rmse_reduction_pct": round(100.0 * (1.0 - gls_rmse / max(prior_rmse, 1e-6)), 1),
        "summary": summary,
        "representative_od": rep_comparison,
    }
