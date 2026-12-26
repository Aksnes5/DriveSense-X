"""Streaming RSU Telemetry Byzantine/FDI Detection via Graph Laplacian & Vovk Conformal Martingale.

Implements distribution-free sequential anomaly detection & compromised-node
localization for connected roadside sensor networks (Vovk et al., ICML 2003;
Shuman et al., *IEEE SPM* 2013 Graph Signal Processing):
  1. 16-RSU connected 4x4 urban arterial telemetry graph with exact Graph
     Laplacian L = D - A and low-frequency spatio-temporal rush-hour waves
     (large natural temporal variance ~10 kph, tight spatial smoothness ~0.8 kph).
  2. Stealthy False-Data Injection (FDI) attacks injecting +/-7.5 kph biases on
     compromised RSUs — completely hidden inside univariate 3-sigma temporal
     thresholds, yet violating spatial graph smoothness!
  3. Exact Graph-Laplacian Spatial Residual + Vovk Conformal Power Martingale
     (M_t = prod eps * p_k^(eps - 1), guaranteed P(sup M_t >= 1/alpha) <= alpha
     under exchangeability by Ville's Inequality) with exact RSU localization,
     benchmarked against Univariate 3-Sigma Z-Score and Global Hotelling T^2!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def build_rsu_grid_graph(rows: int = 4, cols: int = 4) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 4x4 connected RSU adjacency A, degree D, and random-walk Laplacian L_rw = I - D^-1 A."""
    n = rows * cols
    A = np.zeros((n, n), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    v = nr * cols + nc
                    A[u, v] = 1.0
    deg = np.sum(A, axis=1)
    D = np.diag(deg)
    L_rw = np.eye(n, dtype=np.float64) - np.diag(1.0 / np.maximum(deg, 1.0)) @ A
    return A, D, L_rw


def _simulate_rsu_stream(
    A: np.ndarray,
    D: np.ndarray,
    n_steps: int,
    attack_step: int,
    attack_nodes: Tuple[int, ...],
    attack_bias_kph: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate spatially smooth corridor speed stream X (n_steps, 16) with optional stealthy FDI."""
    n = len(A)
    L = D - A
    eigvals, eigvecs = np.linalg.eigh(L)
    # Keep only the 3 smoothest low-frequency graph Fourier modes (regional rush-hour waves)
    U_low = eigvecs[:, :3]
    X = np.zeros((n_steps, n), dtype=np.float64)
    phase = rng.uniform(0.0, 2.0 * math.pi)
    base_amp = rng.uniform(9.5, 13.5)

    for t in range(n_steps):
        # Corridor-wide temporal rush wave + slow spatial gradient
        c0 = (45.0 + base_amp * math.sin(2.0 * math.pi * t / 48.0 + phase)) * math.sqrt(n)
        c1 = rng.normal(0.0, 3.2)
        c2 = rng.normal(0.0, 2.4)
        smooth_field = U_low @ np.array([c0, c1, c2], dtype=np.float64)
        X[t] = smooth_field + rng.normal(0.0, 0.75, size=n)
        if attack_step >= 0 and t >= attack_step:
            for idx_k, node in enumerate(attack_nodes):
                sign = 1.0 if idx_k % 2 == 0 else -1.0
                X[t, node] += sign * attack_bias_kph
    return X


def conformal_p_value(score: float, cal_scores: np.ndarray, rng: np.random.Generator) -> float:
    """Exact smoothed conformal p-value in (0, 1] ensuring Uniform(0, 1) under exchangeability."""
    n_cal = len(cal_scores)
    greater = int(np.sum(cal_scores > score))
    equal = int(np.sum(np.abs(cal_scores - score) <= 1e-12))
    tau = float(rng.uniform(0.0, 1.0))
    return (greater + tau * (equal + 1.0)) / float(n_cal + 1)


def run_conformal_martingale_guard(
    X_stream: np.ndarray,
    L_rw: np.ndarray,
    cal_scores: np.ndarray,
    alpha: float = 0.01,
    eps: float = 0.85,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run exact Vovk Power Martingale over Graph-Laplacian spatial residuals (Ville threshold 1/alpha)."""
    rng = np.random.default_rng(seed)
    threshold = 1.0 / alpha  # Ville's inequality guarantee: P(sup M_t >= 1/alpha) <= alpha!
    M = 1.0
    alarm_step = -1
    max_M = 1.0
    m_trace: List[float] = []
    localized_nodes: List[int] = []

    for t in range(len(X_stream)):
        res = L_rw @ X_stream[t]
        score = float(np.max(np.abs(res)))
        p_t = max(1e-6, conformal_p_value(score, cal_scores, rng))
        # Exact power martingale betting function f_eps(p) = eps * p^(eps - 1), E_U[f_eps(U)] == 1!
        bet = eps * (p_t ** (eps - 1.0))
        M = min(1e9, M * bet)
        max_M = max(max_M, M)
        m_trace.append(round(float(math.log10(max(M, 1e-6))), 3))
        if alarm_step < 0 and M >= threshold:
            alarm_step = t
            # Localize compromised nodes from largest spatial Laplacian innovation magnitude
            order = np.argsort(-np.abs(res))
            localized_nodes = [int(order[0]), int(order[1])]

    return {
        "alarm_triggered": bool(alarm_step >= 0),
        "alarm_step": int(alarm_step),
        "max_martingale": float(max_M),
        "threshold": float(threshold),
        "localized_top2_nodes": localized_nodes,
        "log10_martingale_trace": m_trace,
    }


def run_conformal_telemetry_anomaly_benchmark(
    n_streams_per_class: int = 20,
    attack_bias_kph: float = 7.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark Univariate 3-Sigma vs Hotelling T^2 vs Graph-Laplacian Conformal Martingale."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    A, D, L_rw = build_rsu_grid_graph(rows=4, cols=4)

    # 1. Clean historical calibration buffer (240 timesteps across 4 clean corridors)
    cal_blocks = [
        _simulate_rsu_stream(A, D, n_steps=60, attack_step=-1, attack_nodes=(), attack_bias_kph=0.0, rng=rng)
        for _ in range(4)
    ]
    X_cal = np.vstack(cal_blocks)
    mu_cal = np.mean(X_cal, axis=0)
    std_cal = np.maximum(np.std(X_cal, axis=0), 1e-3)

    # Calibration residuals for Graph-Laplacian Conformal Martingale
    res_cal = (L_rw @ X_cal.T).T
    cal_graph_scores = np.max(np.abs(res_cal), axis=1)

    # Calibration covariance for PCA Hotelling T^2 (top-4 principal subspace -> misses stealthy high-freq residual!)
    Xc = X_cal - mu_cal
    _, S_vals, Vt = np.linalg.svd(Xc, full_matrices=False)
    V_top = Vt[:4].T
    Z_cal = Xc @ V_top
    var_z = np.maximum(np.var(Z_cal, axis=0), 1e-3)
    t2_cal = np.sum((Z_cal ** 2) / var_z, axis=1)
    t2_thresh = float(np.percentile(t2_cal, 99.5))

    attack_step = 40
    n_steps = 75
    methods = ("univariate_3sigma_zscore", "pca_hotelling_t2", "graph_laplacian_conformal_martingale")
    stats: Dict[str, Dict[str, List[float]]] = {
        m: {"fp": [], "tp": [], "delay": [], "loc_hit": []} for m in methods
    }
    sample_trace: Dict[str, Any] = {}

    # 2. Evaluate on Null Clean Streams (measure exact empirical False Alarm Rate)
    for s_idx in range(n_streams_per_class):
        X_null = _simulate_rsu_stream(A, D, n_steps=n_steps, attack_step=-1, attack_nodes=(), attack_bias_kph=0.0, rng=rng)
        # Univariate 3-sigma
        z_max = np.max(np.abs((X_null - mu_cal) / std_cal), axis=1)
        stats["univariate_3sigma_zscore"]["fp"].append(1.0 if bool(np.any(z_max > 3.0)) else 0.0)
        # PCA Hotelling T^2
        Z_n = (X_null - mu_cal) @ V_top
        t2_n = np.sum((Z_n ** 2) / var_z, axis=1)
        stats["pca_hotelling_t2"]["fp"].append(1.0 if bool(np.any(t2_n > t2_thresh)) else 0.0)
        # Graph-Laplacian Conformal Martingale (Ville alpha = 0.02 -> threshold = 50.0)
        mg = run_conformal_martingale_guard(X_null, L_rw, cal_graph_scores, alpha=0.02, eps=0.85, seed=seed + 100 + s_idx)
        stats["graph_laplacian_conformal_martingale"]["fp"].append(1.0 if mg["alarm_triggered"] else 0.0)

    # 3. Evaluate on Stealthy FDI Attack Streams (compromise 2 non-adjacent RSUs at t=40)
    for s_idx in range(n_streams_per_class):
        n1 = int(rng.integers(0, 8))
        n2 = int(rng.integers(8, 16))
        atk_nodes = (n1, n2)
        X_atk = _simulate_rsu_stream(
            A, D, n_steps=n_steps, attack_step=attack_step, attack_nodes=atk_nodes, attack_bias_kph=attack_bias_kph, rng=rng
        )

        # Univariate 3-sigma
        z_arr = np.abs((X_atk - mu_cal) / std_cal)
        z_max = np.max(z_arr, axis=1)
        z_hits = np.where(z_max[attack_step:] > 3.0)[0]
        if len(z_hits) > 0:
            stats["univariate_3sigma_zscore"]["tp"].append(1.0)
            stats["univariate_3sigma_zscore"]["delay"].append(float(z_hits[0]))
            t_al = attack_step + int(z_hits[0])
            top2 = set(np.argsort(-z_arr[t_al])[:2].tolist())
            stats["univariate_3sigma_zscore"]["loc_hit"].append(len(top2 & set(atk_nodes)) / 2.0)
        else:
            stats["univariate_3sigma_zscore"]["tp"].append(0.0)
            stats["univariate_3sigma_zscore"]["loc_hit"].append(0.0)

        # PCA Hotelling T^2
        Z_a = (X_atk - mu_cal) @ V_top
        t2_a = np.sum((Z_a ** 2) / var_z, axis=1)
        t2_hits = np.where(t2_a[attack_step:] > t2_thresh)[0]
        if len(t2_hits) > 0:
            stats["pca_hotelling_t2"]["tp"].append(1.0)
            stats["pca_hotelling_t2"]["delay"].append(float(t2_hits[0]))
            stats["pca_hotelling_t2"]["loc_hit"].append(0.0)  # Global PCA subspace lacks node localization
        else:
            stats["pca_hotelling_t2"]["tp"].append(0.0)
            stats["pca_hotelling_t2"]["loc_hit"].append(0.0)

        # Graph-Laplacian Conformal Martingale (Ours)
        mg = run_conformal_martingale_guard(X_atk, L_rw, cal_graph_scores, alpha=0.02, eps=0.85, seed=seed + 500 + s_idx)
        if mg["alarm_triggered"] and mg["alarm_step"] >= attack_step:
            stats["graph_laplacian_conformal_martingale"]["tp"].append(1.0)
            stats["graph_laplacian_conformal_martingale"]["delay"].append(float(mg["alarm_step"] - attack_step))
            loc_acc = len(set(mg["localized_top2_nodes"]) & set(atk_nodes)) / 2.0
            stats["graph_laplacian_conformal_martingale"]["loc_hit"].append(loc_acc)
        else:
            stats["graph_laplacian_conformal_martingale"]["tp"].append(0.0)
            stats["graph_laplacian_conformal_martingale"]["loc_hit"].append(0.0)

        if s_idx == 0:
            sample_trace = {
                "attack_step": attack_step,
                "true_compromised_rsus": list(atk_nodes),
                "localized_rsus": mg["localized_top2_nodes"],
                "alarm_step": mg["alarm_step"],
                "log10_martingale_trace": mg["log10_martingale_trace"],
                "log10_ville_threshold": round(math.log10(mg["threshold"]), 3),
                "max_zscore_trace": [round(float(v), 3) for v in z_max],
            }

    summary: Dict[str, Any] = {}
    for m_name in methods:
        dels = stats[m_name]["delay"]
        summary[m_name] = {
            "stealthy_fdi_recall": round(float(np.mean(stats[m_name]["tp"])), 4),
            "null_false_alarm_rate": round(float(np.mean(stats[m_name]["fp"])), 4),
            "mean_detection_delay_steps": round(float(np.mean(dels)), 2) if dels else None,
            "rsu_localization_accuracy": round(float(np.mean(stats[m_name]["loc_hit"])), 4),
        }

    return {
        "n_rsus": 16,
        "n_streams_per_class": int(n_streams_per_class),
        "attack_bias_kph": float(attack_bias_kph),
        "ville_alpha_bound": 0.02,
        "methods": summary,
        "sample_attack_trace": sample_trace,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "build_rsu_grid_graph",
    "conformal_p_value",
    "run_conformal_martingale_guard",
    "run_conformal_telemetry_anomaly_benchmark",
]
