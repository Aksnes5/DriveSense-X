"""Energy-Based Out-of-Distribution (OOD) Urban Maneuver & Sensor-Shift Detector (NeurIPS 2020).

Implements Helmholtz Free-Energy OOD detection & energy-bounded margin training
(Liu et al., NeurIPS 2020, "Energy-based Out-of-distribution Detection") in pure
NumPy for ISO 21448 SOTIF perception/behavior runtime safety monitoring:
  1. 5-class urban maneuver classifier (cruise, lane_change_left, lane_change_right,
     yield_pedestrian, emergency_brake) on 8D kinematic/context features, tested
     against 3 strictly unseen hazardous OOD regimes (wrong-way vehicle, icy
     spinout skid, sensor dropout spike) where standard softmax classifiers suffer
     high-confidence linear-ray extrapolation failures.
  2. Exact Helmholtz Free Energy E(x; T) = -T log sum_c exp(f_c(x)/T) AND exact
     analytical backpropagation for joint Cross-Entropy + Squared-Hinge Energy
     Margin Loss (Liu et al. Eq. 7), audited via central finite differences (< 1e-6).
  3. Exact AUROC (Mann-Whitney U), FPR@95%TPR, and ID Classification Accuracy
     comparing Max Softmax Probability (MSP), Predictive Entropy, Post-Hoc Energy,
     and Energy-Regularized EBM (trained only with generic ambient noise outliers,
     strictly disjoint from the 3 unseen test OOD regimes)!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def _logsumexp(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(logits - m), axis=axis, keepdims=True))).squeeze(axis)


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(logits - m)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def helmholtz_free_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Exact Helmholtz free energy E(x; T) = -T * log sum_c exp(f_c(x) / T). Higher = more OOD."""
    return -temperature * _logsumexp(logits / temperature, axis=-1)


def _generate_id_maneuvers(n_per_class: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 5 realistic in-distribution urban driving maneuver clusters in 8D feature space."""
    rng = np.random.default_rng(seed)
    # Features: [vx_norm, vy_norm, ax_norm, ay_norm, yaw_rate, lat_offset, ttc_inv, vru_prox]
    centers = np.array(
        [
            [1.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1],     # 0: cruise
            [1.1, 0.9, 0.1, 0.7, 0.6, 0.8, 0.2, 0.15],    # 1: lane_change_left
            [1.1, -0.9, 0.1, -0.7, -0.6, -0.8, 0.2, 0.15],# 2: lane_change_right
            [0.3, 0.05, -0.8, 0.0, 0.05, 0.1, 0.7, 1.3],  # 3: yield_pedestrian
            [0.4, 0.0, -1.6, 0.0, 0.0, 0.0, 1.5, 0.4],    # 4: emergency_brake
        ],
        dtype=np.float64,
    )
    Xs, ys = [], []
    for c in range(5):
        xc = centers[c] + rng.normal(0.0, 0.34, size=(n_per_class, 8))
        Xs.append(xc)
        ys.append(np.full(n_per_class, c, dtype=np.int32))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def _generate_unseen_test_ood(n_per_shift: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 3 strictly unseen safety-critical OOD shift regimes (never seen during training!)."""
    rng = np.random.default_rng(seed)
    # 1. Wrong-way oncoming vehicle (far along negative vx & positive yaw ray -> fools MSP!)
    x_wrong = np.array([-3.2, 1.4, 1.8, -1.2, 1.5, 2.4, 2.2, 0.2]) + rng.normal(0.0, 0.55, size=(n_per_shift, 8))
    # 2. Icy spinout / hydroplane skid (high yaw rate & lateral slip out of normal friction ellipse)
    x_skid = np.array([2.4, -2.8, -1.9, 2.6, 3.1, -2.1, 0.5, 0.1]) + rng.normal(0.0, 0.55, size=(n_per_shift, 8))
    # 3. Corrupted sensor dropout / radar ghosting burst
    x_corrupt = np.array([3.6, 2.5, 2.4, 1.9, -2.4, 2.2, -1.8, 2.6]) + rng.normal(0.0, 0.65, size=(n_per_shift, 8))
    X_ood = np.vstack([x_wrong, x_skid, x_corrupt])
    shift_ids = np.concatenate(
        [np.zeros(n_per_shift, dtype=np.int32), np.ones(n_per_shift, dtype=np.int32), np.full(n_per_shift, 2, dtype=np.int32)]
    )
    return X_ood, shift_ids


def _generate_generic_ambient_oe(n_samples: int, seed: int) -> np.ndarray:
    """Generic spherical shell ambient outlier exposure (zero knowledge of test OOD shift classes!)."""
    rng = np.random.default_rng(seed)
    dirs = rng.normal(0.0, 1.0, size=(n_samples, 8))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    radii = rng.uniform(3.2, 6.2, size=(n_samples, 1))
    return dirs * radii


def _init_ebm_mlp(seed: int = 42, in_dim: int = 8, h1: int = 32, h2: int = 20, n_cls: int = 5) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, math.sqrt(2.0 / (in_dim + h1)), size=(in_dim, h1)),
        "b1": np.zeros(h1, dtype=np.float64),
        "W2": rng.normal(0.0, math.sqrt(2.0 / (h1 + h2)), size=(h1, h2)),
        "b2": np.zeros(h2, dtype=np.float64),
        "W3": rng.normal(0.0, math.sqrt(2.0 / (h2 + n_cls)), size=(h2, n_cls)),
        "b3": np.zeros(n_cls, dtype=np.float64),
    }


def _forward_logits(params: Dict[str, np.ndarray], X: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    a1 = np.tanh(X @ params["W1"] + params["b1"])
    a2 = np.tanh(a1 @ params["W2"] + params["b2"])
    logits = a2 @ params["W3"] + params["b3"]
    return logits, (a1, a2)


def _backward_from_dlogits(
    params: Dict[str, np.ndarray],
    X: np.ndarray,
    cache: Tuple[np.ndarray, np.ndarray],
    dlogits: np.ndarray,
) -> Dict[str, np.ndarray]:
    a1, a2 = cache
    gW3 = a2.T @ dlogits
    gb3 = np.sum(dlogits, axis=0)

    da2 = dlogits @ params["W3"].T
    dz2 = da2 * (1.0 - a2 ** 2)
    gW2 = a1.T @ dz2
    gb2 = np.sum(dz2, axis=0)

    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (1.0 - a1 ** 2)
    gW1 = X.T @ dz1
    gb1 = np.sum(dz1, axis=0)
    return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}


def ebm_loss_and_grad(
    params: Dict[str, np.ndarray],
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_oe: np.ndarray | None = None,
    lambda_energy: float = 0.0,
    m_in: float = -6.0,
    m_out: float = -1.5,
    weight_decay: float = 1e-4,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """Exact CE + Liu et al. (NeurIPS 2020) Squared-Hinge Energy Margin loss & analytical grads."""
    logits_id, cache_id = _forward_logits(params, X_id)
    probs_id = _softmax(logits_id)
    n_id = float(len(X_id))

    # 1. Cross-Entropy loss + exact gradient
    ce_loss = -float(np.mean(np.log(np.maximum(probs_id[np.arange(len(y_id)), y_id], 1e-12))))
    dlogits_id = probs_id.copy()
    dlogits_id[np.arange(len(y_id)), y_id] -= 1.0
    dlogits_id /= n_id

    total_loss = ce_loss

    # 2. Energy-bounded margin loss on ID & ambient OE (T = 1.0):
    #    E(x) = -logsumexp(f(x)),  dE/df = -softmax(f(x))!
    if lambda_energy > 0.0:
        E_id = helmholtz_free_energy(logits_id, temperature=1.0)
        h_in = np.maximum(0.0, E_id - m_in)
        l_in = float(np.mean(h_in ** 2))
        # d(l_in)/dE_id = (2 / n_id) * h_in;  dE_id/df = -probs_id
        dE_in = (2.0 * lambda_energy / n_id) * h_in
        dlogits_id += (-dE_in[:, None]) * probs_id
        total_loss += lambda_energy * l_in

    grads = _backward_from_dlogits(params, X_id, cache_id, dlogits_id)

    if lambda_energy > 0.0 and X_oe is not None and len(X_oe) > 0:
        logits_oe, cache_oe = _forward_logits(params, X_oe)
        probs_oe = _softmax(logits_oe)
        E_oe = helmholtz_free_energy(logits_oe, temperature=1.0)
        n_oe = float(len(X_oe))
        h_out = np.maximum(0.0, m_out - E_oe)
        l_out = float(np.mean(h_out ** 2))
        total_loss += lambda_energy * l_out
        # d(l_out)/dE_oe = -(2 / n_oe) * h_out; dE_oe/df = -probs_oe => product is +probs_oe * (2/n_oe)*h_out
        dlogits_oe = ((2.0 * lambda_energy / n_oe) * h_out)[:, None] * probs_oe
        g_oe = _backward_from_dlogits(params, X_oe, cache_oe, dlogits_oe)
        for k in grads:
            grads[k] += g_oe[k]

    # L2 weight decay
    for k in ("W1", "W2", "W3"):
        total_loss += 0.5 * weight_decay * float(np.sum(params[k] ** 2))
        grads[k] += weight_decay * params[k]

    return total_loss, grads


def verify_ebm_analytical_gradients(seed: int = 11) -> Dict[str, Any]:
    """Central finite-difference audit verifying exact CE + Helmholtz Energy Margin gradients."""
    rng = np.random.default_rng(seed)
    params = _init_ebm_mlp(seed=seed)
    X_id, y_id = _generate_id_maneuvers(n_per_class=4, seed=seed)
    X_oe = _generate_generic_ambient_oe(n_samples=16, seed=seed + 1)
    _, grads = ebm_loss_and_grad(params, X_id, y_id, X_oe=X_oe, lambda_energy=0.15)

    eps = 1e-6
    max_rel_err = 0.0
    for k in params:
        fp = params[k].ravel()
        fg = grads[k].ravel()
        idxs = rng.choice(len(fp), size=min(8, len(fp)), replace=False)
        for idx in idxs:
            orig = fp[idx]
            fp[idx] = orig + eps
            lp, _ = ebm_loss_and_grad(params, X_id, y_id, X_oe=X_oe, lambda_energy=0.15)
            fp[idx] = orig - eps
            lm, _ = ebm_loss_and_grad(params, X_id, y_id, X_oe=X_oe, lambda_energy=0.15)
            fp[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            rel = abs(fd - fg[idx]) / max(1e-7, abs(fd), abs(fg[idx]))
            max_rel_err = max(max_rel_err, float(rel))
    return {
        "max_relative_fd_error": float(f"{max_rel_err:.3e}"),
        "grad_check_passed": bool(max_rel_err < 1e-6),
    }


def _train_model(
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_oe: np.ndarray | None,
    lambda_energy: float,
    epochs: int = 180,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    params = _init_ebm_mlp(seed=seed)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    lr = 0.015
    for t in range(1, epochs + 1):
        _, grads = ebm_loss_and_grad(params, X_id, y_id, X_oe=X_oe, lambda_energy=lambda_energy)
        for k in params:
            g = np.clip(grads[k], -5.0, 5.0)
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
            mh = m[k] / (1.0 - 0.9 ** t)
            vh = v[k] / (1.0 - 0.999 ** t)
            params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return params


def compute_auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> Tuple[float, float]:
    """Exact AUROC (Mann-Whitney U) and FPR@95%TPR where HIGHER score = more OOD."""
    # Exact pairwise AUROC via sorting
    n_id = len(id_scores)
    n_ood = len(ood_scores)
    # Count pairs where ood > id (+ 0.5 for ties)
    diff = ood_scores[:, None] - id_scores[None, :]
    auroc = float(np.mean((diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)))
    # Threshold achieving 95% OOD recall (5th percentile of OOD scores)
    thresh_95 = float(np.quantile(ood_scores, 0.05))
    fpr95 = float(np.mean(id_scores >= thresh_95))
    return auroc, fpr95


def run_energy_ood_detection_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Benchmark MSP vs Predictive Entropy vs Post-Hoc Energy vs Energy-Regularized EBM on unseen OOD."""
    t0 = time.perf_counter()
    grad_audit = verify_ebm_analytical_gradients(seed=seed)

    X_train, y_train = _generate_id_maneuvers(n_per_class=160, seed=seed)
    X_test_id, y_test_id = _generate_id_maneuvers(n_per_class=90, seed=seed + 101)
    X_oe_train = _generate_generic_ambient_oe(n_samples=320, seed=seed + 202)
    X_test_ood, shift_ids = _generate_unseen_test_ood(n_per_shift=120, seed=seed + 303)

    # 1. Standard Cross-Entropy Classifier (lambda_energy = 0)
    ce_params = _train_model(X_train, y_train, X_oe=None, lambda_energy=0.0, epochs=180, seed=seed)
    # 2. Energy-Regularized EBM Classifier (Liu et al. NeurIPS 2020, trained only with generic spherical OE)
    ebm_params = _train_model(X_train, y_train, X_oe=X_oe_train, lambda_energy=0.12, epochs=180, seed=seed)

    ce_logits_id, _ = _forward_logits(ce_params, X_test_id)
    ce_logits_ood, _ = _forward_logits(ce_params, X_test_ood)
    ce_probs_id = _softmax(ce_logits_id)
    ce_probs_ood = _softmax(ce_logits_ood)
    ce_id_acc = float(np.mean(np.argmax(ce_logits_id, axis=1) == y_test_id))

    ebm_logits_id, _ = _forward_logits(ebm_params, X_test_id)
    ebm_logits_ood, _ = _forward_logits(ebm_params, X_test_ood)
    ebm_id_acc = float(np.mean(np.argmax(ebm_logits_id, axis=1) == y_test_id))

    # Score functions (higher = more OOD)
    scorers = {
        "max_softmax_msp": (
            1.0 - np.max(ce_probs_id, axis=1),
            1.0 - np.max(ce_probs_ood, axis=1),
            ce_id_acc,
        ),
        "predictive_entropy": (
            -np.sum(ce_probs_id * np.log(np.maximum(ce_probs_id, 1e-12)), axis=1),
            -np.sum(ce_probs_ood * np.log(np.maximum(ce_probs_ood, 1e-12)), axis=1),
            ce_id_acc,
        ),
        "posthoc_helmholtz_energy": (
            helmholtz_free_energy(ce_logits_id, temperature=1.0),
            helmholtz_free_energy(ce_logits_ood, temperature=1.0),
            ce_id_acc,
        ),
        "energy_regularized_ebm": (
            helmholtz_free_energy(ebm_logits_id, temperature=1.0),
            helmholtz_free_energy(ebm_logits_ood, temperature=1.0),
            ebm_id_acc,
        ),
    }

    summary: Dict[str, Any] = {}
    for m_name, (id_sc, ood_sc, acc) in scorers.items():
        auroc, fpr95 = compute_auroc_and_fpr95(id_sc, ood_sc)
        per_shift_auroc = {}
        for sid, sname in ((0, "wrong_way"), (1, "icy_spinout"), (2, "sensor_dropout")):
            au_s, _ = compute_auroc_and_fpr95(id_sc, ood_sc[shift_ids == sid])
            per_shift_auroc[sname] = round(au_s, 4)
        summary[m_name] = {
            "id_classification_accuracy": round(acc, 4),
            "ood_auroc": round(auroc, 4),
            "ood_fpr_at_95tpr": round(fpr95, 4),
            "mean_id_score": round(float(np.mean(id_sc)), 4),
            "mean_ood_score": round(float(np.mean(ood_sc)), 4),
            "per_shift_auroc": per_shift_auroc,
        }

    msp_fpr = max(1e-6, summary["max_softmax_msp"]["ood_fpr_at_95tpr"])
    ebm_fpr = summary["energy_regularized_ebm"]["ood_fpr_at_95tpr"]

    return {
        "n_id_test": int(len(X_test_id)),
        "n_ood_test": int(len(X_test_ood)),
        "unseen_ood_shifts": ["wrong_way", "icy_spinout", "sensor_dropout"],
        "gradient_verification": grad_audit,
        "methods": summary,
        "improvements": {
            "ebm_fpr95_reduction_vs_msp_pct": round(100.0 * (msp_fpr - ebm_fpr) / msp_fpr, 2),
            "ebm_auroc_gain_vs_msp_pp": round(
                100.0 * (summary["energy_regularized_ebm"]["ood_auroc"] - summary["max_softmax_msp"]["ood_auroc"]), 2
            ),
            "id_accuracy_delta_pp": round(100.0 * (ebm_id_acc - ce_id_acc), 2),
        },
        "energy_histogram_preview": {
            "ebm_id_energies": [round(float(v), 3) for v in scorers["energy_regularized_ebm"][0][:120]],
            "ebm_ood_energies": [round(float(v), 3) for v in scorers["energy_regularized_ebm"][1][:120]],
            "msp_id_scores": [round(float(v), 4) for v in scorers["max_softmax_msp"][0][:120]],
            "msp_ood_scores": [round(float(v), 4) for v in scorers["max_softmax_msp"][1][:120]],
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "helmholtz_free_energy",
    "ebm_loss_and_grad",
    "verify_ebm_analytical_gradients",
    "compute_auroc_and_fpr95",
    "run_energy_ood_detection_benchmark",
]
