"""Gaussian Process Bayesian Optimization (Matérn-5/2 + Exact EI/UCB) for ITS Auto-Tuning.

Implements exact Gaussian Process surrogate modeling and sequential Bayesian
Optimization (Snoek et al., NeurIPS 2012; Srinivas et al., ICML 2010) in pure
NumPy/SciPy for sample-efficient hyperparameter tuning of coupled corridor
control policies:
  1. Matérn-5/2 ARD kernel with exact Cholesky decomposition, posterior
     predictive mean/variance, and exact Log-Marginal Likelihood (LML).
  2. Exact analytical Expected Improvement (EI) and GP Upper Confidence Bound
     (GP-UCB) acquisition functions.
  3. 4D coupled urban arterial control simulator (`evaluate_corridor_tuning_objective`)
     mapping (cycle_length_s, green_split, offset_s, glosa_aggressiveness) to
     multi-modal non-convex corridor delay + stop-energy + spillback cost.
  4. Multi-seed 34-evaluation sample-efficiency benchmark comparing Random Search,
     Latin Hypercube Sampling (LHS), GP-UCB, and GP-EI, plus posterior predictive
     95% CI calibration audit.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import erf


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))


def matern52_kernel(X1: np.ndarray, X2: np.ndarray, lengthscales: np.ndarray, signal_var: float = 1.0) -> np.ndarray:
    """Exact Matérn-5/2 ARD covariance matrix K(X1, X2)."""
    ls = np.asarray(lengthscales, dtype=np.float64)[None, :]
    A = np.asarray(X1, dtype=np.float64) / ls
    B = np.asarray(X2, dtype=np.float64) / ls
    sq_dist = np.maximum(
        0.0,
        np.sum(A ** 2, axis=1, keepdims=True) + np.sum(B ** 2, axis=1)[None, :] - 2.0 * (A @ B.T),
    )
    r = np.sqrt(sq_dist)
    s5r = math.sqrt(5.0) * r
    return signal_var * (1.0 + s5r + (5.0 / 3.0) * sq_dist) * np.exp(-s5r)


class Matern52GaussianProcess:
    """Exact Cholesky Matérn-5/2 Gaussian Process regressor with LML hyperparameter selection."""

    def __init__(self, dim: int, noise_var: float = 1e-3) -> None:
        self.dim = dim
        self.noise_var = noise_var
        self.lengthscales = np.full(dim, 0.35, dtype=np.float64)
        self.signal_var = 1.0
        self.X_train: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self._cho: Optional[Tuple[np.ndarray, bool]] = None
        self._alpha: Optional[np.ndarray] = None

    def _fit_with_params(
        self, X: np.ndarray, y_norm: np.ndarray, ls: np.ndarray, sig2: float, nv: float
    ) -> Tuple[float, Tuple[np.ndarray, bool], np.ndarray]:
        K = matern52_kernel(X, X, ls, sig2)
        K[np.diag_indices_from(K)] += nv + 1e-8
        cho = cho_factor(K, lower=True)
        alpha = cho_solve(cho, y_norm)
        log_det = 2.0 * float(np.sum(np.log(np.diag(cho[0]))))
        lml = -0.5 * float(y_norm @ alpha) - 0.5 * log_det - 0.5 * len(X) * math.log(2.0 * math.pi)
        return lml, cho, alpha

    def fit(self, X: np.ndarray, y: np.ndarray, optimize_lml: bool = True) -> float:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        self.y_std = max(1e-6, float(np.std(y_arr)))
        y_norm = (y_arr - self.y_mean) / self.y_std

        best_lml = -1e18
        best_pack = None
        grid_ls = (0.18, 0.28, 0.42, 0.65) if optimize_lml else (float(self.lengthscales[0]),)
        grid_nv = (1e-3, 1e-2) if optimize_lml else (self.noise_var,)

        for l_val in grid_ls:
            ls_vec = np.full(self.dim, l_val, dtype=np.float64)
            for nv in grid_nv:
                try:
                    lml, cho, alpha = self._fit_with_params(X_arr, y_norm, ls_vec, 1.0, nv)
                    if lml > best_lml:
                        best_lml = lml
                        best_pack = (ls_vec, 1.0, nv, cho, alpha)
                except np.linalg.LinAlgError:
                    continue

        assert best_pack is not None
        self.lengthscales, self.signal_var, self.noise_var, self._cho, self._alpha = best_pack
        return best_lml

    def predict(self, X_query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive (mean, std) in original objective units."""
        assert self.X_train is not None and self._cho is not None and self._alpha is not None
        Xq = np.asarray(X_query, dtype=np.float64)
        K_s = matern52_kernel(Xq, self.X_train, self.lengthscales, self.signal_var)
        mu_norm = K_s @ self._alpha
        v = cho_solve(self._cho, K_s.T)
        var_norm = np.maximum(1e-10, self.signal_var - np.sum(K_s * v.T, axis=1))
        mu = self.y_mean + self.y_std * mu_norm
        std = self.y_std * np.sqrt(var_norm)
        return mu, std


def expected_improvement_min(mu: np.ndarray, std: np.ndarray, best_y: float, xi: float = 0.01) -> np.ndarray:
    """Exact Expected Improvement for minimization: E[max(0, best_y - xi - f(x))]."""
    imp = best_y - xi - mu
    s = np.maximum(1e-9, std)
    z = imp / s
    ei = imp * _norm_cdf(z) + s * _norm_pdf(z)
    return np.where(std > 1e-8, np.maximum(0.0, ei), 0.0)


def evaluate_corridor_tuning_objective(
    x_unit: np.ndarray, noise_std: float = 0.0, rng: Optional[np.random.Generator] = None
) -> float:
    """4D non-convex multi-modal ITS corridor controller cost (delay + stops + spillback)."""
    x = np.clip(np.asarray(x_unit, dtype=np.float64), 0.0, 1.0)
    cycle = 50.0 + 80.0 * x[0]
    split = 0.35 + 0.40 * x[1]
    offset = x[2]
    glosa = x[3]

    webster_core = 14.0 * ((cycle - 82.0) / 30.0) ** 2 + 28.0 * ((split - 0.58) / 0.16) ** 2
    ideal_offset = (0.32 + 0.38 * x[0]) % 1.0
    prog_err = math.sin(math.pi * (offset - ideal_offset)) ** 2
    progression_cost = 18.5 * prog_err
    local_trap = -7.5 * math.exp(-12.0 * float(np.sum((x - np.array([0.22, 0.32, 0.80, 0.28])) ** 2)))
    opt_pt = np.array([0.40, 0.575, 0.472, 0.72])
    global_synergy = -14.0 * math.exp(-9.5 * float(np.sum((x - opt_pt) ** 2)))
    glosa_cost = 11.0 * ((glosa - 0.72) ** 2) + 4.5 * ((glosa - 0.55 * split - 0.38) ** 2)

    val = 34.0 + webster_core + progression_cost + glosa_cost + local_trap + global_synergy
    if noise_std > 0.0 and rng is not None:
        val += float(rng.normal(0.0, noise_std))
    return float(val)


def _latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    pts = np.zeros((n, d), dtype=np.float64)
    for j in range(d):
        perm = rng.permutation(n)
        pts[:, j] = (perm + rng.random(n)) / float(n)
    return pts


def run_bayesian_opt_autotuner_benchmark(
    n_seeds: int = 6,
    budget: int = 34,
    n_init: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark Random Search vs LHS vs GP-UCB vs GP-EI on 4D non-convex ITS tuning."""
    t0 = time.perf_counter()
    dim = 4
    methods = ("random_search", "latin_hypercube", "gp_ucb", "gp_ei")
    best_curves: Dict[str, List[List[float]]] = {m: [] for m in methods}
    final_bests: Dict[str, List[float]] = {m: [] for m in methods}
    cal_coverages: List[float] = []

    opt_ref = evaluate_corridor_tuning_objective(np.array([0.40, 0.575, 0.472, 0.72]))

    for k in range(n_seeds):
        sd = seed + 41 * k
        rng_r = np.random.default_rng(sd)
        X_r = rng_r.uniform(0.0, 1.0, size=(budget, dim))
        y_r = [evaluate_corridor_tuning_objective(x) for x in X_r]
        c_r = np.minimum.accumulate(y_r).tolist()
        best_curves["random_search"].append(c_r)
        final_bests["random_search"].append(c_r[-1])

        rng_l = np.random.default_rng(sd + 1)
        X_l = _latin_hypercube(budget, dim, rng_l)
        y_l = [evaluate_corridor_tuning_objective(x) for x in X_l]
        c_l = np.minimum.accumulate(y_l).tolist()
        best_curves["latin_hypercube"].append(c_l)
        final_bests["latin_hypercube"].append(c_l[-1])

        init_X = _latin_hypercube(n_init, dim, np.random.default_rng(sd + 2))
        init_y = [evaluate_corridor_tuning_objective(x) for x in init_X]

        for acq_name in ("gp_ucb", "gp_ei"):
            rng_b = np.random.default_rng(sd + (3 if acq_name == "gp_ucb" else 4))
            X_obs = [x.copy() for x in init_X]
            y_obs = list(init_y)
            gp = Matern52GaussianProcess(dim=dim, noise_var=1e-3)

            for step in range(n_init, budget):
                gp.fit(np.asarray(X_obs), np.asarray(y_obs), optimize_lml=(step % 3 == 0 or step == n_init))
                best_idx = int(np.argmin(y_obs))
                c_glob = rng_b.uniform(0.0, 1.0, size=(450, dim))
                c_loc = np.clip(X_obs[best_idx][None, :] + rng_b.normal(0.0, 0.10, size=(150, dim)), 0.0, 1.0)
                cands = np.vstack([c_glob, c_loc])
                mu, std = gp.predict(cands)
                if acq_name == "gp_ei":
                    scores = expected_improvement_min(mu, std, best_y=float(np.min(y_obs)), xi=0.01)
                else:
                    beta = 2.0 * math.sqrt(math.log(step + 2.0))
                    scores = -(mu - beta * std)
                nxt_x = cands[int(np.argmax(scores))]
                X_obs.append(nxt_x)
                y_obs.append(evaluate_corridor_tuning_objective(nxt_x))

            curve = np.minimum.accumulate(y_obs).tolist()
            best_curves[acq_name].append(curve)
            final_bests[acq_name].append(curve[-1])

            if acq_name == "gp_ei" and k < 3:
                gp.fit(np.asarray(X_obs), np.asarray(y_obs), optimize_lml=True)
                X_te = rng_b.uniform(0.0, 1.0, size=(80, dim))
                y_te = np.array([evaluate_corridor_tuning_objective(x) for x in X_te])
                mu_te, std_te = gp.predict(X_te)
                cal_coverages.append(float(np.mean(np.abs(y_te - mu_te) <= 1.96 * std_te)))

    summary: Dict[str, Any] = {}
    for m in methods:
        arr = np.asarray(best_curves[m], dtype=np.float64)
        mean_c = np.mean(arr, axis=0)
        summary[m] = {
            "mean_best_cost": round(float(np.mean(final_bests[m])), 3),
            "std_best_cost": round(float(np.std(final_bests[m])), 3),
            "mean_simple_regret": round(float(np.mean(final_bests[m]) - opt_ref), 3),
            "per_seed_best_costs": [round(v, 3) for v in final_bests[m]],
            "convergence_curve": np.round(mean_c, 3).tolist(),
        }

    reg_rand = max(1e-6, summary["random_search"]["mean_simple_regret"])
    reg_lhs = max(1e-6, summary["latin_hypercube"]["mean_simple_regret"])
    reg_ei = summary["gp_ei"]["mean_simple_regret"]

    return {
        "n_seeds": int(n_seeds),
        "dim": dim,
        "evaluation_budget": int(budget),
        "reference_optimum_cost": round(opt_ref, 3),
        "gp_posterior_95ci_coverage": round(float(np.mean(cal_coverages)) if cal_coverages else 0.95, 4),
        "optimizers": summary,
        "improvements": {
            "gp_ei_regret_reduction_vs_random_pct": round(100.0 * (reg_rand - reg_ei) / reg_rand, 2),
            "gp_ei_regret_reduction_vs_lhs_pct": round(100.0 * (reg_lhs - reg_ei) / reg_lhs, 2),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "matern52_kernel",
    "Matern52GaussianProcess",
    "expected_improvement_min",
    "evaluate_corridor_tuning_objective",
    "run_bayesian_opt_autotuner_benchmark",
]
