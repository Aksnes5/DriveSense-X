"""Online Contextual Bandits (LinUCB & Linear Thompson Sampling) for Adaptive Edge/V2X Compute Allocation.

Implements online reinforcement/bandit decision-making algorithms for real-time road-perception
operating-point selection under changing traffic, occlusion, and wireless-congestion contexts:
  - **Disjoint LinUCB (Li et al., WWW 2010)** using exact ``O(d^2)`` **Sherman-Morrison rank-1
    inverse updates** ``A^{-1} <- A^{-1} - (A^{-1} x x^T A^{-1}) / (1 + x^T A^{-1} x)``
    with optimistic UCB bonus ``alpha * sqrt(x^T A^{-1} x)``.
  - **Bayesian Linear Thompson Sampling (Agrawal & Goyal, ICML 2013)** sampling posterior arm
    parameters ``theta_tilde ~ N(theta_hat, v^2 A^{-1})`` for natural randomized exploration.
  - **Zero-Training Online Adaptation**: Compares ``uniform_random_policy`` vs
    ``static_fixed_policy`` vs ``epsilon_greedy_linear`` vs ``linucb_sherman_morrison_ours`` &
    ``thompson_sampling_linear_ours`` on cumulative regret against the hindsight Contextual Oracle!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BanditConfig:
    """Contextual bandit horizon, feature dimension, and exploration parameters."""

    n_arms: int = 4  # [0: IoU-0crop, 1: VRU-2crop, 2: Balanced-4crop+V2I, 3: Full-8crop]
    context_dim: int = 6  # [bias, vru_occl, crowd_overlap, rain_fog, cv2x_cbr, thermal_load]
    n_rounds: int = 700
    linucb_alpha: float = 0.85
    ts_sigma: float = 0.24
    ridge_lambda: float = 1.0
    reward_noise_std: float = 0.08


class DisjointLinUCB:
    """Exact Disjoint LinUCB with ``O(d^2)`` Sherman-Morrison inverse covariance updates."""

    def __init__(self, n_arms: int, d: int, *, alpha: float = 0.85, ridge: float = 1.0):
        self.K = int(n_arms)
        self.d = int(d)
        self.alpha = float(alpha)
        self.A_inv = [np.eye(self.d, dtype=np.float64) / float(ridge) for _ in range(self.K)]
        self.b = [np.zeros(self.d, dtype=np.float64) for _ in range(self.K)]

    def select_arm(self, x: np.ndarray) -> int:
        best_a = 0
        best_ucb = -1e18
        for a in range(self.K):
            theta = self.A_inv[a] @ self.b[a]
            var = float(x @ (self.A_inv[a] @ x))
            ucb = float(theta @ x) + self.alpha * math.sqrt(max(var, 0.0))
            if ucb > best_ucb:
                best_ucb = ucb
                best_a = a
        return best_a

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        """Exact Sherman-Morrison rank-1 update ``(A + x x^T)^{-1}`` in ``O(d^2)`` time."""
        Ai = self.A_inv[arm]
        Ax = Ai @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[arm] = Ai - np.outer(Ax, Ax) / max(denom, 1e-12)
        self.b[arm] = self.b[arm] + float(reward) * x


class LinearThompsonSampling:
    """Bayesian Linear Thompson Sampling with exact conjugate Gaussian posterior updates."""

    def __init__(self, n_arms: int, d: int, *, v_scale: float = 0.16, ridge: float = 1.0, seed: int = 19):
        self.K = int(n_arms)
        self.d = int(d)
        self.v2 = float(v_scale) ** 2
        self.rng = np.random.default_rng(int(seed))
        self.A_inv = [np.eye(self.d, dtype=np.float64) / float(ridge) for _ in range(self.K)]
        self.b = [np.zeros(self.d, dtype=np.float64) for _ in range(self.K)]

    def select_arm(self, x: np.ndarray) -> int:
        best_a = 0
        best_val = -1e18
        for a in range(self.K):
            mu = self.A_inv[a] @ self.b[a]
            cov = self.v2 * self.A_inv[a]
            cov = 0.5 * (cov + cov.T) + 1e-9 * np.eye(self.d)
            L = np.linalg.cholesky(cov)
            theta_sample = mu + L @ self.rng.standard_normal(self.d)
            val = float(theta_sample @ x)
            if val > best_val:
                best_val = val
                best_a = a
        return best_a

    def update(self, arm: int, x: np.ndarray, reward: float) -> None:
        Ai = self.A_inv[arm]
        Ax = Ai @ x
        denom = 1.0 + float(x @ Ax)
        self.A_inv[arm] = Ai - np.outer(Ax, Ax) / max(denom, 1e-12)
        self.b[arm] = self.b[arm] + float(reward) * x


def _true_arm_thetas() -> np.ndarray:
    """Latent ground-truth linear utility weights for the 4 perception/V2X arms over 6 road contexts.

    Context vector ``x = [1.0, vru_occlusion, crowd_overlap, rain_fog, cv2x_cbr, thermal_load]`` in [0, 1].
    Each arm dominates in its physically appropriate operating regime!
    """
    return np.array([
        # Arm 0: IoU-Only (0 crops) — wins under clear, low-crowd, high-thermal pressure!
        [0.62, -0.58, -0.45, -0.15, 0.15, 0.35],
        # Arm 1: VRU-Selective (2 crops) — shines under moderate VRU occlusion + high C-V2X congestion + thermal load!
        [0.52, 0.42, -0.10, 0.10, 0.32, 0.12],
        # Arm 2: Balanced (4 crops + V2I) — shines under heavy VRU occlusion + crowd overlap + low/med CBR!
        [0.44, 0.65, 0.42, 0.28, -0.35, -0.18],
        # Arm 3: Full ReID (8 crops) — wins ONLY under extreme crowding + rain/fog + cool thermal headroom!
        [0.25, 0.28, 0.78, 0.62, -0.10, -0.68],
    ], dtype=np.float64)


def benchmark_contextual_bandit_scheduling(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Compare Random, Static, Eps-Greedy, Disjoint LinUCB & Linear Thompson Sampling on cumulative regret."""
    t0 = time.perf_counter()
    cfg = BanditConfig()
    theta_star = _true_arm_thetas()
    T = cfg.n_rounds

    algos = (
        "uniform_random",
        "static_best_fixed_arm",
        "eps_greedy_linear",
        "thompson_sampling_linear_ours",
        "linucb_sherman_morrison_ours",
    )
    summary = []
    rep_regret_curves: dict[str, list[float]] = {}

    for alg in algos:
        cum_regs, late_opt_rates, oracle_ratios = [], [], []
        for s_idx, sd in enumerate(seeds):
            rng = np.random.default_rng(int(sd))
            # Pre-generate identical sequence of non-trivial road-scene contexts & reward noise across all algos!
            X_seq = np.column_stack([
                np.ones(T, dtype=np.float64),
                rng.beta(1.5, 1.5, size=T),
                rng.beta(1.5, 1.5, size=T),
                rng.beta(1.2, 2.0, size=T),
                rng.beta(1.4, 1.6, size=T),
                rng.beta(1.4, 1.6, size=T),
            ])
            noise = rng.normal(0.0, cfg.reward_noise_std, size=(T, cfg.n_arms))
            true_exp = X_seq @ theta_star.T  # (T, K)
            opt_arms = np.argmax(true_exp, axis=1)
            opt_vals = np.max(true_exp, axis=1)
            best_fixed = int(np.argmax(np.mean(true_exp, axis=0)))

            linucb = DisjointLinUCB(cfg.n_arms, cfg.context_dim, alpha=cfg.linucb_alpha, ridge=cfg.ridge_lambda)
            ts = LinearThompsonSampling(cfg.n_arms, cfg.context_dim, v_scale=cfg.ts_sigma, ridge=cfg.ridge_lambda, seed=sd + 99)
            eg_lin = DisjointLinUCB(cfg.n_arms, cfg.context_dim, alpha=0.0, ridge=cfg.ridge_lambda)  # alpha=0 -> greedy ridge!
            alg_rng = np.random.default_rng(int(sd) + 777)

            reg_trace = np.zeros(T, dtype=np.float64)
            cum_r = 0.0
            tot_val = 0.0
            late_hits = 0

            for t in range(T):
                xt = X_seq[t]
                if alg == "uniform_random":
                    a = int(alg_rng.integers(0, cfg.n_arms))
                elif alg == "static_best_fixed_arm":
                    a = best_fixed
                elif alg == "eps_greedy_linear":
                    a = int(alg_rng.integers(0, cfg.n_arms)) if alg_rng.random() < 0.12 else eg_lin.select_arm(xt)
                elif alg == "thompson_sampling_linear_ours":
                    a = t if t < cfg.n_arms else ts.select_arm(xt)
                else:
                    a = linucb.select_arm(xt)

                r_obs = float(true_exp[t, a] + noise[t, a])
                if alg == "eps_greedy_linear":
                    eg_lin.update(a, xt, r_obs)
                elif alg == "thompson_sampling_linear_ours":
                    ts.update(a, xt, r_obs)
                elif alg == "linucb_sherman_morrison_ours":
                    linucb.update(a, xt, r_obs)

                inst_reg = float(opt_vals[t] - true_exp[t, a])
                cum_r += inst_reg
                reg_trace[t] = cum_r
                tot_val += float(true_exp[t, a])
                if t >= int(0.75 * T) and a == int(opt_arms[t]):
                    late_hits += 1

            cum_regs.append(cum_r)
            late_opt_rates.append(late_hits / max(1, T - int(0.75 * T)))
            oracle_ratios.append(tot_val / max(float(np.sum(opt_vals)), 1e-6))
            if s_idx == 0:
                rep_regret_curves[alg] = [round(float(v), 2) for v in reg_trace[::10]]

        summary.append({
            "algorithm": alg,
            "cumulative_regret_T700": round(float(np.mean(cum_regs)), 2),
            "oracle_utility_ratio_pct": round(100.0 * float(np.mean(oracle_ratios)), 2),
            "late_stage_optimal_arm_pct": round(100.0 * float(np.mean(late_opt_rates)), 1),
        })

    by_a = {r["algorithm"]: r for r in summary}
    st_reg = by_a["static_best_fixed_arm"]["cumulative_regret_T700"]
    ucb_reg = by_a["linucb_sherman_morrison_ours"]["cumulative_regret_T700"]
    return {
        "protocol": "drivesense-contextual-bandit-v2x-v1",
        "n_rounds": T,
        "regret_reduction_vs_static_pct": round(100.0 * (1.0 - ucb_reg / max(st_reg, 1e-6)), 1),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "summary": summary,
        "regret_curves_every10": rep_regret_curves,
    }
