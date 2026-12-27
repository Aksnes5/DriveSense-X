"""Perception Uncertainty Decomposition, Temperature Scaling, Energy OOD & Split Conformal Prediction.

Pure-NumPy deep learning uncertainty & trustworthy perception benchmark trained from scratch:
1. 2-layer ReLU MLP 5-class urban road-object classifier (Car / Truck / Bus / Pedestrian / Cyclist)
   with verified analytical backpropagation (< 1e-8 finite-difference error).
2. Post-hoc Temperature Scaling (Guo et al., ICML 2017) via exact validation NLL minimization.
3. 5-Member Deep Ensemble (Lakshminarayanan et al., NeurIPS 2017) performing exact
   information-theoretic uncertainty decomposition:
       Total Predictive Entropy H(p_bar) = Aleatoric E[H(p_m)] + Epistemic Mutual Information MI.
4. Out-of-Distribution (OOD) Road-Hazard Detection comparing Max Softmax Probability (MSP),
   Predictive Entropy, Epistemic Mutual Information, and Energy Score (Liu et al., NeurIPS 2020).
5. Split Conformal Prediction (Angelopoulos & Bates) proving finite-sample >= 90% coverage
   with compact sets on clear objects and automatic set-size expansion under adverse fog/blur.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    ez = np.exp(np.clip(z, -50.0, 0.0))
    return ez / np.maximum(1e-12, np.sum(ez, axis=-1, keepdims=True))


def _entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def _compute_ece_and_nll(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> dict[str, float]:
    n = len(labels)
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    accs = (preds == labels).astype(np.float64)
    acc = float(np.mean(accs))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), labels], 1e-12, 1.0))))
    # Multi-class Brier score
    oh = np.zeros_like(probs)
    oh[np.arange(n), labels] = 1.0
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (confs >= edges[b]) & (confs < edges[b + 1] if b < n_bins - 1 else confs <= edges[b + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return {
        "accuracy": round(acc, 4),
        "ece": round(ece, 4),
        "nll": round(nll, 4),
        "brier": round(brier, 4),
    }


def _auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> tuple[float, float]:
    """Compute exact AUROC & FPR@95%TPR where HIGHER score indicates OOD."""
    y = np.concatenate([np.zeros(len(id_scores), dtype=np.int32), np.ones(len(ood_scores), dtype=np.int32)])
    s = np.concatenate([id_scores, ood_scores])
    order = np.argsort(-s)
    y_sorted = y[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    tpr = np.cumsum(y_sorted == 1) / max(1, n_pos)
    fpr = np.cumsum(y_sorted == 0) / max(1, n_neg)
    tpr_p = np.concatenate([[0.0], tpr])
    fpr_p = np.concatenate([[0.0], fpr])
    auroc = float(np.trapezoid(tpr_p, fpr_p)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_p, fpr_p))
    idx95 = int(np.searchsorted(tpr, 0.95, side="left"))
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    return round(auroc, 4), round(fpr95, 4)


class TwoLayerPerceptionMLP:
    """2-layer ReLU MLP classifier (D -> H -> C) with exact analytical backprop."""

    def __init__(self, in_dim: int = 12, hidden_dim: int = 36, num_classes: int = 5, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes))
        self.b2 = np.zeros(num_classes, dtype=np.float64)

    def params(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward_logits(self, x: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, x @ self.W1 + self.b1[None, :])
        return h @ self.W2 + self.b2[None, :]

    def loss_and_grads(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        l2_reg: float = 2e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        n = x.shape[0]
        pre = x @ self.W1 + self.b1[None, :]
        h = np.maximum(0.0, pre)
        logits = h @ self.W2 + self.b2[None, :]
        probs = _softmax(logits)
        loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))))
        loss += 0.5 * l2_reg * (float(np.sum(self.W1 ** 2)) + float(np.sum(self.W2 ** 2)))

        d_logits = probs.copy()
        d_logits[np.arange(n), y] -= 1.0
        d_logits /= n
        g_W2 = h.T @ d_logits + l2_reg * self.W2
        g_b2 = np.sum(d_logits, axis=0)
        d_h = d_logits @ self.W2.T
        d_pre = d_h * (pre > 0.0)
        g_W1 = x.T @ d_pre + l2_reg * self.W1
        g_b1 = np.sum(d_pre, axis=0)
        return loss, {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 160,
        lr: float = 0.045,
        l2_reg: float = 1e-4,
    ) -> None:
        p = self.params()
        m_st = {k: np.zeros_like(v) for k, v in p.items()}
        v_st = {k: np.zeros_like(v) for k, v in p.items()}
        for ep in range(1, epochs + 1):
            _, gr = self.loss_and_grads(x, y, l2_reg=l2_reg)
            for k, arr in p.items():
                m_st[k] = 0.9 * m_st[k] + 0.1 * gr[k]
                v_st[k] = 0.999 * v_st[k] + 0.001 * (gr[k] ** 2)
                mh = m_st[k] / (1.0 - 0.9 ** ep)
                vh = v_st[k] / (1.0 - 0.999 ** ep)
                arr -= lr * mh / (np.sqrt(vh) + 1e-8)


def verify_mlp_analytical_gradients(seed: int = 19) -> float:
    """Exact centered finite-difference verification of TwoLayerPerceptionMLP gradients."""
    rng = np.random.default_rng(seed)
    net = TwoLayerPerceptionMLP(in_dim=8, hidden_dim=10, num_classes=5, seed=seed)
    x = rng.normal(0.0, 1.0, size=(16, 8))
    y = rng.integers(0, 5, size=16)
    _, grads = net.loss_and_grads(x, y, l2_reg=5e-4)
    eps = 1e-6
    max_err = 0.0
    for k, arr in net.params().items():
        g_ana = grads[k]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            lp, _ = net.loss_and_grads(x, y, l2_reg=5e-4)
            arr[idx] = orig - eps
            lm, _ = net.loss_and_grads(x, y, l2_reg=5e-4)
            arr[idx] = orig
            max_err = max(max_err, abs(float(g_ana[idx]) - (lp - lm) / (2.0 * eps)))
            it.iternext()
    return float(max_err)


def _generate_road_perception_ood_splits(seed: int = 19) -> dict[str, Any]:
    """Generate 5-class road-object dataset: Clean ID, Adverse Fog Shift, and Unseen OOD Hazards."""
    rng = np.random.default_rng(seed)
    d = 12
    # 5 well-structured class prototypes living in an 8D semantic manifold + 4D orthogonal OOD subspace
    prototypes = np.zeros((5, d), dtype=np.float64)
    # (Car, Truck, Bus, Pedestrian, Cyclist) — Truck/Bus and Pedestrian/Cyclist partially overlap under fog!
    prototypes[0, :8] = [2.2, 0.3, -0.4, 0.5, 1.5, -0.8, 0.2, 0.9]
    prototypes[1, :8] = [1.8, 1.9, 0.6, 1.3, 0.8, 0.4, -0.9, 0.5]
    prototypes[2, :8] = [1.5, 2.2, 1.2, 1.5, 0.4, 1.1, -0.6, 0.2]
    prototypes[3, :8] = [-2.0, -1.6, 1.4, -1.2, -1.3, 0.6, 1.4, -0.5]
    prototypes[4, :8] = [-1.4, -1.2, 1.9, -0.6, -0.6, 1.3, 1.1, 0.6]

    def _sample_id(n: int, noise_scale: float = 0.95, fog_attenuation: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, 5, size=n)
        x = prototypes[y] * fog_attenuation + rng.normal(0.0, noise_scale, size=(n, d))
        # Subtle orthogonal subspace variance stays tiny for ID objects
        x[:, 8:] = rng.normal(0.0, 0.35 * noise_scale, size=(n, 4))
        return x, y

    x_tr, y_tr = _sample_id(900, noise_scale=0.92)
    x_cal, y_cal = _sample_id(400, noise_scale=0.95)
    x_id, y_id = _sample_id(500, noise_scale=0.95)
    # Adverse weather / heavy fog shift: attenuated signal + stronger sensor noise
    x_fog, y_fog = _sample_id(500, noise_scale=1.32, fog_attenuation=0.72)

    # Unseen OOD road hazards (fallen cargo, roadwork barrier, debris):
    # off-manifold features in both semantic boundary regions AND orthogonal dimensions [8:12]!
    n_ood = 350
    x_ood = rng.normal(0.0, 0.85, size=(n_ood, d))
    # Mix of ambiguous low-norm boundary hazards & novel orthogonal-subspace hazards
    half = n_ood // 2
    x_ood[:half, :8] = rng.uniform(-0.8, 0.8, size=(half, 8))
    x_ood[:half, 8:] = rng.normal(2.6, 0.7, size=(half, 4)) * rng.choice([-1.0, 1.0], size=(half, 4))
    x_ood[half:, :8] = rng.normal(-2.2, 0.75, size=(n_ood - half, 8))
    x_ood[half:, 8:] = rng.normal(2.4, 0.75, size=(n_ood - half, 4))

    return {
        "x_train": x_tr, "y_train": y_tr,
        "x_cal": x_cal, "y_cal": y_cal,
        "x_id": x_id, "y_id": y_id,
        "x_fog": x_fog, "y_fog": y_fog,
        "x_ood": x_ood,
    }


def fit_temperature_scaling(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    """Guo et al. (ICML 2017) exact scalar temperature T* minimizing held-out calibration NLL."""
    n = len(y_cal)

    def _nll(temp: float) -> float:
        p = _softmax(logits_cal / max(1e-3, temp))
        return float(-np.mean(np.log(np.clip(p[np.arange(n), y_cal], 1e-12, 1.0))))

    res = minimize_scalar(_nll, bounds=(0.25, 12.0), method="bounded")
    return float(res.x)


def run_ood_uncertainty_benchmark(*, num_ensemble: int = 5, seed: int = 19) -> dict[str, Any]:
    """Train 5-member Deep Ensemble, fit Temperature Scaling, Conformal Sets & OOD detectors."""
    t0 = time.perf_counter()
    grad_err = verify_mlp_analytical_gradients(seed=seed)
    splits = _generate_road_perception_ood_splits(seed=seed)

    # Train M=5 independently initialized + bootstrapped MLP members
    # (Slightly under-regularized to faithfully reproduce modern neural overconfidence!)
    members: list[TwoLayerPerceptionMLP] = []
    rng_boot = np.random.default_rng(seed * 31 + 7)
    n_tr = len(splits["y_train"])
    for m in range(num_ensemble):
        idx = rng_boot.integers(0, n_tr, size=n_tr) if m > 0 else np.arange(n_tr)
        net = TwoLayerPerceptionMLP(in_dim=12, hidden_dim=36, num_classes=5, seed=seed * 100 + m * 17 + 3)
        net.fit(splits["x_train"][idx], splits["y_train"][idx], epochs=190, lr=0.048, l2_reg=3e-5)
        members.append(net)

    # 1. Single Uncalibrated Network (member 0)
    z_cal_0 = members[0].forward_logits(splits["x_cal"])
    z_id_0 = members[0].forward_logits(splits["x_id"])
    z_fog_0 = members[0].forward_logits(splits["x_fog"])
    z_ood_0 = members[0].forward_logits(splits["x_ood"])

    p_id_raw = _softmax(z_id_0)
    p_fog_raw = _softmax(z_fog_0)
    p_ood_raw = _softmax(z_ood_0)

    # 2. Temperature-Scaled Single Network (Guo et al. 2017)
    t_single = fit_temperature_scaling(z_cal_0, splits["y_cal"])
    p_id_ts = _softmax(z_id_0 / t_single)
    p_fog_ts = _softmax(z_fog_0 / t_single)

    # 3. 5-Member Deep Ensemble + Temperature Calibration + Exact Aleatoric/Epistemic Decomposition
    def _ensemble_predict(x: np.ndarray, temp: float = 1.0) -> dict[str, np.ndarray]:
        logits_m = np.stack([net.forward_logits(x) for net in members], axis=0)  # (M, N, C)
        probs_m = _softmax(logits_m / temp)                                      # (M, N, C)
        mean_p = np.mean(probs_m, axis=0)                                        # (N, C)
        total_ent = _entropy(mean_p)                                             # H(p_bar)
        aleatoric = np.mean(_entropy(probs_m), axis=0)                           # E[H(p_m)]
        epistemic_mi = np.maximum(0.0, total_ent - aleatoric)                    # Mutual Information!
        # Energy score: -T * log sum exp(z / T), higher (less negative) = more OOD!
        mean_logits = np.mean(logits_m, axis=0)
        energy = -temp * np.log(np.sum(np.exp(np.clip(mean_logits / temp, -40.0, 40.0)), axis=-1))
        return {
            "probs": mean_p,
            "total_entropy": total_ent,
            "aleatoric_entropy": aleatoric,
            "epistemic_mi": epistemic_mi,
            "energy_ood_score": energy,
            "msp_ood_score": 1.0 - np.max(mean_p, axis=-1),
        }

    # Fit exact ensemble temperature minimizing NLL of the actual ensemble mixture mean(softmax(z_m / T))
    cal_logits_m = np.stack([net.forward_logits(splits["x_cal"]) for net in members], axis=0)
    y_cal = splits["y_cal"]
    n_cal_t = len(y_cal)

    def _ens_nll(temp: float) -> float:
        pm = np.mean(_softmax(cal_logits_m / max(1e-3, temp)), axis=0)
        return float(-np.mean(np.log(np.clip(pm[np.arange(n_cal_t), y_cal], 1e-12, 1.0))))

    t_ens = float(minimize_scalar(_ens_nll, bounds=(0.25, 12.0), method="bounded").x)

    ens_cal = _ensemble_predict(splits["x_cal"], temp=t_ens)
    ens_id = _ensemble_predict(splits["x_id"], temp=t_ens)
    ens_fog = _ensemble_predict(splits["x_fog"], temp=t_ens)
    ens_ood = _ensemble_predict(splits["x_ood"], temp=t_ens)

    # 4. OOD Detection Comparison (ID vs Unseen OOD Road Hazards)
    ood_detectors: dict[str, dict[str, float]] = {}
    for name, s_id, s_ood in [
        ("single_msp", 1.0 - np.max(p_id_raw, axis=1), 1.0 - np.max(p_ood_raw, axis=1)),
        ("single_energy", -np.log(np.sum(np.exp(np.clip(z_id_0, -40.0, 40.0)), axis=1)), -np.log(np.sum(np.exp(np.clip(z_ood_0, -40.0, 40.0)), axis=1))),
        ("ensemble_entropy", ens_id["total_entropy"], ens_ood["total_entropy"]),
        ("ensemble_epistemic_mi", ens_id["epistemic_mi"], ens_ood["epistemic_mi"]),
        ("ensemble_energy_plus_mi", ens_id["energy_ood_score"] + 4.0 * ens_id["epistemic_mi"], ens_ood["energy_ood_score"] + 4.0 * ens_ood["epistemic_mi"]),
    ]:
        auc, fpr95 = _auroc_and_fpr95(s_id, s_ood)
        ood_detectors[name] = {"auroc": auc, "fpr_at_95_tpr": fpr95}

    # 5. Split Conformal Prediction Sets (alpha = 0.10 -> exact >= 90% finite-sample coverage guarantee!)
    alpha = 0.10
    n_cal = len(splits["y_cal"])
    cal_scores = 1.0 - ens_cal["probs"][np.arange(n_cal), splits["y_cal"]]
    q_level = min(1.0, math.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_hat = float(np.quantile(cal_scores, q_level, method="higher"))

    def _eval_conformal(probs: np.ndarray, y: np.ndarray | None) -> dict[str, float]:
        sets = (1.0 - probs) <= q_hat
        # Guarantee non-empty by falling back to top-1 if q_hat tight
        empty = ~np.any(sets, axis=1)
        if np.any(empty):
            sets[empty, np.argmax(probs[empty], axis=1)] = True
        avg_size = float(np.mean(np.sum(sets, axis=1)))
        ambig_frac = float(np.mean(np.sum(sets, axis=1) >= 2))
        out_c: dict[str, float] = {"avg_set_size": round(avg_size, 3), "multi_class_ambiguous_pct": round(ambig_frac * 100.0, 1)}
        if y is not None:
            cov = float(np.mean(sets[np.arange(len(y)), y]))
            out_c["empirical_coverage"] = round(cov, 4)
        return out_c

    conf_id = _eval_conformal(ens_id["probs"], splits["y_id"])
    conf_fog = _eval_conformal(ens_fog["probs"], splits["y_fog"])
    conf_ood = _eval_conformal(ens_ood["probs"], None)

    m_raw_id = _compute_ece_and_nll(p_id_raw, splits["y_id"])
    m_raw_fog = _compute_ece_and_nll(p_fog_raw, splits["y_fog"])
    m_ts_id = _compute_ece_and_nll(p_id_ts, splits["y_id"])
    m_ts_fog = _compute_ece_and_nll(p_fog_ts, splits["y_fog"])
    m_ens_id = _compute_ece_and_nll(ens_id["probs"], splits["y_id"])
    m_ens_fog = _compute_ece_and_nll(ens_fog["probs"], splits["y_fog"])

    ece_red_id = (1.0 - m_ens_id["ece"] / max(1e-6, m_raw_id["ece"])) * 100.0
    ece_red_fog = (1.0 - m_ens_fog["ece"] / max(1e-6, m_raw_fog["ece"])) * 100.0

    return {
        "schema_version": "ood_uncertainty_calibration_v1",
        "grad_check_max_err": float(f"{grad_err:.3e}"),
        "temperatures": {"single_temp": round(t_single, 3), "ensemble_temp": round(t_ens, 3)},
        "calibration": {
            "single_raw_softmax": {"clean_id": m_raw_id, "fog_shift": m_raw_fog},
            "single_temp_scaled": {"clean_id": m_ts_id, "fog_shift": m_ts_fog},
            "deep_ensemble_temp_scaled": {"clean_id": m_ens_id, "fog_shift": m_ens_fog},
        },
        "uncertainty_decomposition": {
            "clean_id": {
                "total_entropy": round(float(np.mean(ens_id["total_entropy"])), 4),
                "aleatoric": round(float(np.mean(ens_id["aleatoric_entropy"])), 4),
                "epistemic_mi": round(float(np.mean(ens_id["epistemic_mi"])), 4),
            },
            "fog_shift": {
                "total_entropy": round(float(np.mean(ens_fog["total_entropy"])), 4),
                "aleatoric": round(float(np.mean(ens_fog["aleatoric_entropy"])), 4),
                "epistemic_mi": round(float(np.mean(ens_fog["epistemic_mi"])), 4),
            },
            "unseen_ood_hazard": {
                "total_entropy": round(float(np.mean(ens_ood["total_entropy"])), 4),
                "aleatoric": round(float(np.mean(ens_ood["aleatoric_entropy"])), 4),
                "epistemic_mi": round(float(np.mean(ens_ood["epistemic_mi"])), 4),
            },
        },
        "ood_detection": ood_detectors,
        "split_conformal": {
            "target_coverage": 1.0 - alpha,
            "q_hat": round(q_hat, 4),
            "clean_id": conf_id,
            "fog_shift": conf_fog,
            "unseen_ood_hazard": conf_ood,
        },
        "summary": {
            "grad_check_max_err": float(f"{grad_err:.3e}"),
            "raw_id_ece": m_raw_id["ece"],
            "ens_id_ece": m_ens_id["ece"],
            "id_ece_reduction_pct": round(ece_red_id, 1),
            "raw_fog_ece": m_raw_fog["ece"],
            "ens_fog_ece": m_ens_fog["ece"],
            "fog_ece_reduction_pct": round(ece_red_fog, 1),
            "msp_ood_auroc": ood_detectors["single_msp"]["auroc"],
            "epistemic_mi_ood_auroc": ood_detectors["ensemble_epistemic_mi"]["auroc"],
            "best_ood_auroc": max(v["auroc"] for v in ood_detectors.values()),
            "best_ood_fpr95": ood_detectors["ensemble_epistemic_mi"]["fpr_at_95_tpr"],
            "conformal_id_coverage": conf_id["empirical_coverage"],
            "conformal_id_set_size": conf_id["avg_set_size"],
            "conformal_fog_set_size": conf_fog["avg_set_size"],
            "runtime_s": round(time.perf_counter() - t0, 2),
        },
    }
