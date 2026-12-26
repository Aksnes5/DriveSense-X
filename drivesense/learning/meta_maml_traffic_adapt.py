"""Model-Agnostic Meta-Learning (FOMAML) for Cold-Start Cross-City Traffic Speed Adaptation.

Implements Finn et al. (ICML 2017) First-Order Model-Agnostic Meta-Learning in
pure NumPy for intelligent transportation cold-start deployment (adapting a
traffic speed forecaster to a newly instrumented city corridor using only K=8
labeled sensor observations):
  1. Multi-city traffic task distribution: 36 distinct urban corridors varying in
     free-flow speed (40-85 km/h), Drake fundamental-diagram critical density,
     phase-shifted commuter rush hours (morning/evening skew), and rain/incident
     sensitivity (22 meta-train cities, 14 strictly unseen meta-test cities).
  2. Pure-NumPy 3-layer tanh MLP (6 -> 28 -> 16 -> 1) with exact analytical
     backpropagation audited via central finite-difference gradient check (<1e-6).
  3. Exact inner-loop bi-level adaptation + Adam meta-update vs Scratch K-shot
     and Pooled Multi-City ERM Pre-Training + K-shot fine-tuning, reporting full
     adaptation curves across 0..8 inner gradient steps on unseen target cities!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CityTrafficTask:
    city_id: int
    v_free_kph: float
    rho_crit: float
    peak_amp_kph: float
    peak_phase_rad: float
    peak_harmonic: float
    weather_drop_kph: float
    sign_polarity: float  # +1 morning-heavy vs -1 evening-heavy corridor


def sample_city_tasks(n_cities: int, seed: int = 42, offset_id: int = 0) -> List[CityTrafficTask]:
    """Generate diverse urban corridor speed-regime tasks across cities."""
    rng = np.random.default_rng(seed)
    tasks: List[CityTrafficTask] = []
    for i in range(n_cities):
        tasks.append(
            CityTrafficTask(
                city_id=offset_id + i,
                v_free_kph=float(rng.uniform(42.0, 82.0)),
                rho_crit=float(rng.uniform(0.38, 0.72)),
                peak_amp_kph=float(rng.uniform(10.0, 22.0)),
                peak_phase_rad=float(rng.uniform(-math.pi, math.pi)),
                peak_harmonic=float(rng.choice([1.0, 2.0])),
                weather_drop_kph=float(rng.uniform(4.0, 14.0)),
                sign_polarity=float(rng.choice([-1.0, 1.0])),
            )
        )
    return tasks


def sample_city_dataset(
    task: CityTrafficTask,
    n_samples: int,
    rng: np.random.Generator,
    noise_std_kph: float = 1.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample features X (n, 6) and normalized speed targets y (n, 1) in [0, 1] scale (/80 kph)."""
    tod = rng.uniform(0.0, 1.0, size=n_samples)
    rho = rng.uniform(0.05, 0.95, size=n_samples)
    rain = rng.uniform(0.0, 1.0, size=n_samples)

    X = np.column_stack(
        [
            np.sin(2.0 * math.pi * tod),
            np.cos(2.0 * math.pi * tod),
            np.sin(4.0 * math.pi * tod),
            np.cos(4.0 * math.pi * tod),
            rho,
            rain,
        ]
    ).astype(np.float64)

    # City-specific tidal speed profile: each city has unique free-flow baseline,
    # bottleneck knee location, and phase-shifted tidal rush wave (pooled ERM averages out phases!)
    fd_drop = 0.55 * task.v_free_kph * np.exp(-0.5 * ((rho - task.rho_crit) / 0.24) ** 2)
    rush_wave = task.sign_polarity * task.peak_amp_kph * np.sin(
        task.peak_harmonic * 2.0 * math.pi * tod + task.peak_phase_rad
    )
    tidal_coupling = 0.45 * task.sign_polarity * task.peak_amp_kph * np.cos(
        2.0 * math.pi * tod - task.peak_phase_rad
    ) * rho
    speed_kph = np.clip(
        task.v_free_kph - fd_drop - rush_wave - tidal_coupling - task.weather_drop_kph * rain
        + rng.normal(0.0, noise_std_kph, size=n_samples),
        8.0,
        95.0,
    )
    y = (speed_kph / 80.0).reshape(-1, 1)
    return X, y


def init_mlp_params(seed: int = 42, in_dim: int = 6, h1: int = 28, h2: int = 16) -> Dict[str, np.ndarray]:
    """Xavier initialization for 3-layer tanh traffic speed MLP."""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, math.sqrt(2.0 / (in_dim + h1)), size=(in_dim, h1)),
        "b1": np.zeros(h1, dtype=np.float64),
        "W2": rng.normal(0.0, math.sqrt(2.0 / (h1 + h2)), size=(h1, h2)),
        "b2": np.zeros(h2, dtype=np.float64),
        "W3": rng.normal(0.0, math.sqrt(2.0 / (h2 + 1)), size=(h2, 1)),
        "b3": np.array([0.55], dtype=np.float64),
    }


def clone_params(params: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: v.copy() for k, v in params.items()}


def mlp_forward_and_grad(
    params: Dict[str, np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
    """Exact MSE loss, predictions, and analytical backpropagation gradients."""
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.tanh(z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.tanh(z2)
    pred = a2 @ params["W3"] + params["b3"]

    n = float(len(X))
    diff = pred - y
    loss = float(np.mean(diff ** 2))

    dpred = (2.0 / n) * diff
    gW3 = a2.T @ dpred
    gb3 = np.sum(dpred, axis=0)

    da2 = dpred @ params["W3"].T
    dz2 = da2 * (1.0 - a2 ** 2)
    gW2 = a1.T @ dz2
    gb2 = np.sum(dz2, axis=0)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (1.0 - a1 ** 2)
    gW1 = X.T @ dz1
    gb1 = np.sum(dz1, axis=0)

    grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
    return loss, pred, grads


def verify_mlp_analytical_gradients(seed: int = 7) -> Dict[str, Any]:
    """Central finite-difference audit verifying exact analytical MLP backpropagation."""
    rng = np.random.default_rng(seed)
    params = init_mlp_params(seed=seed)
    X = rng.normal(0.0, 1.0, size=(12, 6))
    y = rng.uniform(0.2, 0.9, size=(12, 1))
    _, _, grads = mlp_forward_and_grad(params, X, y)

    eps = 1e-6
    max_rel_err = 0.0
    for key in params:
        flat_p = params[key].ravel()
        flat_g = grads[key].ravel()
        check_idx = rng.choice(len(flat_p), size=min(8, len(flat_p)), replace=False)
        for idx in check_idx:
            orig = flat_p[idx]
            flat_p[idx] = orig + eps
            l_plus, _, _ = mlp_forward_and_grad(params, X, y)
            flat_p[idx] = orig - eps
            l_minus, _, _ = mlp_forward_and_grad(params, X, y)
            flat_p[idx] = orig
            fd = (l_plus - l_minus) / (2.0 * eps)
            rel = abs(fd - flat_g[idx]) / max(1e-7, abs(fd), abs(flat_g[idx]))
            max_rel_err = max(max_rel_err, float(rel))
    return {
        "max_relative_fd_error": float(f"{max_rel_err:.3e}"),
        "grad_check_passed": bool(max_rel_err < 1e-6),
    }


def _inner_adapt(
    params: Dict[str, np.ndarray],
    X_sup: np.ndarray,
    y_sup: np.ndarray,
    inner_lr: float,
    inner_steps: int,
) -> Dict[str, np.ndarray]:
    """Perform inner-loop SGD adaptation steps on a city's K-shot support set."""
    adapted = clone_params(params)
    for _ in range(inner_steps):
        _, _, grads = mlp_forward_and_grad(adapted, X_sup, y_sup)
        for k in adapted:
            adapted[k] = adapted[k] - inner_lr * np.clip(grads[k], -5.0, 5.0)
    return adapted


class _AdamState:
    def __init__(self, params: Dict[str, np.ndarray], lr: float = 3e-3) -> None:
        self.lr = lr
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in params:
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g ** 2)
            m_hat = self.m[k] / (1.0 - b1 ** self.t)
            v_hat = self.v[k] / (1.0 - b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)


def run_maml_traffic_adaptation_benchmark(
    k_shot: int = 12,
    meta_iters: int = 340,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark Scratch vs Pooled ERM Pretrain vs FOMAML on 14 unseen cold-start target cities."""
    t0 = time.perf_counter()
    grad_audit = verify_mlp_analytical_gradients(seed=seed)

    train_cities = sample_city_tasks(n_cities=24, seed=seed, offset_id=0)
    test_cities = sample_city_tasks(n_cities=14, seed=seed + 777, offset_id=100)

    rng = np.random.default_rng(seed + 11)
    inner_lr = 0.16
    inner_steps_train = 5

    # 1. Train Pooled Multi-City ERM Pre-Training baseline (same total outer iterations)
    pooled_params = init_mlp_params(seed=seed)
    pooled_opt = _AdamState(pooled_params, lr=0.006)
    for _ in range(meta_iters):
        batch_idx = rng.choice(len(train_cities), size=6, replace=False)
        Xs, ys = [], []
        for cid in batch_idx:
            Xc, yc = sample_city_dataset(train_cities[int(cid)], n_samples=k_shot + 16, rng=rng)
            Xs.append(Xc)
            ys.append(yc)
        X_all = np.vstack(Xs)
        y_all = np.vstack(ys)
        _, _, grads = mlp_forward_and_grad(pooled_params, X_all, y_all)
        pooled_opt.step(pooled_params, grads)

    # 2. Train FOMAML Meta-Initialization (Finn et al. ICML 2017)
    maml_params = init_mlp_params(seed=seed)
    maml_opt = _AdamState(maml_params, lr=0.008)
    for _ in range(meta_iters):
        batch_idx = rng.choice(len(train_cities), size=6, replace=False)
        meta_grads = {k: np.zeros_like(v) for k, v in maml_params.items()}
        for cid in batch_idx:
            city = train_cities[int(cid)]
            X_sup, y_sup = sample_city_dataset(city, n_samples=k_shot, rng=rng)
            X_qry, y_qry = sample_city_dataset(city, n_samples=24, rng=rng)
            adapted = _inner_adapt(maml_params, X_sup, y_sup, inner_lr=inner_lr, inner_steps=inner_steps_train)
            _, _, q_grads = mlp_forward_and_grad(adapted, X_qry, y_qry)
            for k in meta_grads:
                meta_grads[k] += q_grads[k] / float(len(batch_idx))
        maml_opt.step(maml_params, meta_grads)

    # 3. Evaluate on 14 strictly unseen target cities across adaptation steps [0, 1, 2, 3, 5, 8]
    eval_steps = [0, 1, 2, 3, 5, 8]
    eval_rng = np.random.default_rng(seed + 999)
    test_episodes = []
    for city in test_cities:
        X_sup, y_sup = sample_city_dataset(city, n_samples=k_shot, rng=eval_rng, noise_std_kph=1.0)
        X_qry, y_qry = sample_city_dataset(city, n_samples=80, rng=eval_rng, noise_std_kph=0.0)
        test_episodes.append((city, X_sup, y_sup, X_qry, y_qry))

    methods = ("scratch_kshot", "pooled_erm_pretrain", "fomaml_meta_init")
    curves: Dict[str, Dict[int, List[float]]] = {m: {s: [] for s in eval_steps} for m in methods}

    for idx_ep, (_, X_sup, y_sup, X_qry, y_qry) in enumerate(test_episodes):
        inits = {
            "scratch_kshot": init_mlp_params(seed=seed + 500 + idx_ep),
            "pooled_erm_pretrain": clone_params(pooled_params),
            "fomaml_meta_init": clone_params(maml_params),
        }
        for m_name, p_init in inits.items():
            cur = clone_params(p_init)
            max_step = max(eval_steps)
            for s in range(max_step + 1):
                if s in curves[m_name]:
                    loss, _, _ = mlp_forward_and_grad(cur, X_qry, y_qry)
                    rmse_kph = 80.0 * math.sqrt(max(loss, 0.0))
                    curves[m_name][s].append(rmse_kph)
                if s < max_step:
                    _, _, g = mlp_forward_and_grad(cur, X_sup, y_sup)
                    for k in cur:
                        cur[k] -= inner_lr * np.clip(g[k], -5.0, 5.0)

    summary: Dict[str, Any] = {}
    for m_name in methods:
        step_means = {str(s): round(float(np.mean(curves[m_name][s])), 3) for s in eval_steps}
        summary[m_name] = {
            "zero_shot_rmse_kph": step_means["0"],
            "step1_rmse_kph": step_means["1"],
            "step3_rmse_kph": step_means["3"],
            "step5_rmse_kph": step_means["5"],
            "step8_rmse_kph": step_means["8"],
            "adaptation_curve_rmse_kph": step_means,
        }

    m5 = summary["fomaml_meta_init"]["step5_rmse_kph"]
    p5 = max(1e-6, summary["pooled_erm_pretrain"]["step5_rmse_kph"])
    s5 = max(1e-6, summary["scratch_kshot"]["step5_rmse_kph"])

    return {
        "k_shot_support": int(k_shot),
        "n_meta_train_cities": len(train_cities),
        "n_unseen_test_cities": len(test_cities),
        "meta_iters": int(meta_iters),
        "eval_steps": eval_steps,
        "gradient_verification": grad_audit,
        "methods": summary,
        "improvements": {
            "maml_5step_rmse_reduction_vs_pooled_pct": round(100.0 * (p5 - m5) / p5, 2),
            "maml_5step_rmse_reduction_vs_scratch_pct": round(100.0 * (s5 - m5) / s5, 2),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "CityTrafficTask",
    "sample_city_tasks",
    "sample_city_dataset",
    "init_mlp_params",
    "mlp_forward_and_grad",
    "verify_mlp_analytical_gradients",
    "run_maml_traffic_adaptation_benchmark",
]
