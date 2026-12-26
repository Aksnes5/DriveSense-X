"""Byzantine-Robust Federated Learning (FedAvg / FedProx / Trimmed-Mean) for Multi-RSU Road Perception.

Addresses privacy-preserving, bandwidth-constrained collaborative learning across municipal
Roadside Units (RSUs) deployed in heterogeneous urban districts (CBD, highway ramp, school zone,
night arterial) where raw video cannot be uploaded and compromised RSUs may send poisoned updates:
  1. **Local-Only District Models**: Overfit on small single-RSU distributions, failing on cross-district shift.
  2. **Standard FedAvg** (McMahan et al., AISTATS 2017): Vulnerable to sign-flip / Gaussian Byzantine RSU poisoning.
  3. **FedProx** (Li et al., MLSys 2020): Proximal drift stabilizer ``(mu/2)||w - w^t||^2`` under non-IID clients.
  4. **Byzantine-Robust Coordinate-Wise Trimmed-Mean FedProx (Ours, Yin et al. ICML 2018)**:
     Discards extreme coordinate updates per round (trimming ``beta`` fraction from both tails)
     with proximal regularization — converging reliably despite 25% poisoned RSUs while slashing
     uplink bandwidth by >1,000x compared to raw video upload!
"""

from __future__ import annotations

from math import log
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U statistic)."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = s[y > 0.5]
    neg = s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorized pairwise comparison
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _binary_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _generate_non_iid_rsu_districts(
    *,
    n_clients: int = 8,
    n_features: int = 12,
    n_train_per_client: int = 120,
    n_test_global: int = 800,
    seed: int = 19,
) -> dict[str, Any]:
    """Synthesize 8 heterogeneous urban RSU road-risk classification datasets (non-IID feature & prior shift)."""
    rng = np.random.default_rng(int(seed))
    # Ground-truth underlying road-conflict risk hyperplane (e.g., TTC, DRAC, VRU proximity, occlusion, speed, rain)
    w_true = np.array([1.45, -1.20, 1.10, 0.95, -0.85, 0.75, 0.65, -0.60, 0.50, -0.45, 0.40, 0.35], dtype=np.float64)[:n_features]
    b_true = -0.35

    clients = []
    for cid in range(n_clients):
        # Non-IID district shift: different mean feature regimes (e.g., CBD vs Highway vs Night Arterial)
        shift = rng.normal(0.0, 0.85, size=n_features)
        scale = rng.uniform(0.6, 1.5, size=n_features)
        X = rng.normal(0.0, 1.0, size=(n_train_per_client, n_features)) * scale + shift
        # Slight local nuisance variation + label noise
        logits = X @ w_true + b_true + rng.normal(0.0, 0.35, size=n_train_per_client)
        y = (rng.random(n_train_per_client) < _sigmoid(logits)).astype(np.float64)
        clients.append({"client_id": cid, "X": X, "y": y})

    # Balanced multi-district held-out test set drawn across all 8 district regimes
    X_test_list, y_test_list = [], []
    per_c = n_test_global // n_clients
    for cid in range(n_clients):
        shift = np.mean(clients[cid]["X"], axis=0)
        scale = np.std(clients[cid]["X"], axis=0) + 1e-3
        Xt = rng.normal(0.0, 1.0, size=(per_c, n_features)) * scale + shift
        lt = Xt @ w_true + b_true + rng.normal(0.0, 0.35, size=per_c)
        yt = (rng.random(per_c) < _sigmoid(lt)).astype(np.float64)
        X_test_list.append(Xt)
        y_test_list.append(yt)

    return {
        "clients": clients,
        "X_test": np.vstack(X_test_list),
        "y_test": np.concatenate(y_test_list),
        "n_features": n_features,
    }


def _local_prox_sgd(
    X: np.ndarray,
    y: np.ndarray,
    w_global: np.ndarray,
    *,
    lr: float = 0.08,
    local_epochs: int = 8,
    mu_prox: float = 0.0,
    l2_reg: float = 1e-3,
) -> np.ndarray:
    """Run local logistic regression SGD with optional FedProx proximal term ``(mu/2)||w - w_global||^2``."""
    w = w_global.copy()
    n = len(X)
    Xb = np.column_stack((X, np.ones(n, dtype=np.float64)))
    for _ in range(local_epochs):
        p = _sigmoid(Xb @ w)
        grad = (Xb.T @ (p - y)) / max(1, n) + l2_reg * w + mu_prox * (w - w_global)
        w = w - lr * grad
    return w


def coordinate_trimmed_mean(updates: np.ndarray, *, trim_k: int = 2) -> np.ndarray:
    """Yin et al. (ICML 2018) coordinate-wise trimmed mean discarding ``trim_k`` smallest & largest values."""
    m = len(updates)
    tk = min(int(trim_k), max(0, (m - 1) // 2))
    sorted_u = np.sort(updates, axis=0)
    if tk == 0:
        return np.mean(sorted_u, axis=0)
    return np.mean(sorted_u[tk : m - tk], axis=0)


def benchmark_federated_rsu_learning(
    *,
    seeds: tuple[int, ...] = (19, 31, 47),
    n_clients: int = 8,
    n_byzantine: int = 2,
    n_rounds: int = 28,
) -> dict[str, Any]:
    """Compare Local-Only vs FedAvg vs FedProx vs Byzantine-Robust Trimmed-Mean FedProx under 25% poisoned RSUs."""
    methods = ("local_only_rsu", "fedavg_under_byzantine", "fedprox_under_byzantine", "trimmed_fedprox_ours")
    grouped: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rep_curves: dict[str, list[float]] = {m: [] for m in methods}

    for sd_idx, sd in enumerate(seeds):
        data = _generate_non_iid_rsu_districts(n_clients=n_clients, seed=sd)
        clients = data["clients"]
        X_te, y_te = data["X_test"], data["y_test"]
        Xb_te = np.column_stack((X_te, np.ones(len(X_te), dtype=np.float64)))
        d = data["n_features"] + 1
        byz_ids = set(range(n_clients - n_byzantine, n_clients))  # Last 2 RSUs are compromised Byzantine nodes!

        # 1. Local-only (mean performance of honest individual RSU models evaluated on global test)
        local_aucs, local_nlls = [], []
        for c in clients:
            if c["client_id"] in byz_ids:
                continue
            w_loc = _local_prox_sgd(c["X"], c["y"], np.zeros(d), lr=0.10, local_epochs=60, mu_prox=0.0)
            pr = _sigmoid(Xb_te @ w_loc)
            local_aucs.append(_binary_auroc(y_te, pr))
            local_nlls.append(_binary_nll(y_te, pr))
        grouped["local_only_rsu"].append({"auroc": float(np.mean(local_aucs)), "nll": float(np.mean(local_nlls))})
        if sd_idx == 0:
            rep_curves["local_only_rsu"] = [round(float(np.mean(local_aucs)), 4)] * n_rounds

        # 2–4. Federated rounds (FedAvg, FedProx, Trimmed-Mean FedProx)
        for m, mu, use_trim in (
            ("fedavg_under_byzantine", 0.0, False),
            ("fedprox_under_byzantine", 0.12, False),
            ("trimmed_fedprox_ours", 0.12, True),
        ):
            w_g = np.zeros(d, dtype=np.float64)
            curve = []
            for rnd in range(n_rounds):
                deltas = []
                for c in clients:
                    w_loc = _local_prox_sgd(c["X"], c["y"], w_g, lr=0.12, local_epochs=6, mu_prox=mu)
                    delta = w_loc - w_g
                    if c["client_id"] in byz_ids:
                        # Sophisticated Byzantine sign-flip & amplification poisoning attack!
                        delta = -6.5 * delta
                    deltas.append(delta)
                d_arr = np.asarray(deltas, dtype=np.float64)
                agg = coordinate_trimmed_mean(d_arr, trim_k=n_byzantine) if use_trim else np.mean(d_arr, axis=0)
                w_g = np.clip(w_g + agg, -12.0, 12.0)
                pr = _sigmoid(Xb_te @ w_g)
                curve.append(round(_binary_auroc(y_te, pr), 4))
            pr_fin = _sigmoid(Xb_te @ w_g)
            grouped[m].append({"auroc": _binary_auroc(y_te, pr_fin), "nll": _binary_nll(y_te, pr_fin)})
            if sd_idx == 0:
                rep_curves[m] = curve

    # Communication cost comparison: model parameter vector (13 * 4B = 52 B/round * 28 = 1.46 KB) vs 120 raw JPEG frames (~9.6 MB)
    fl_uplink_kb = round((d * 4 * n_rounds) / 1024.0, 2)
    raw_video_kb = 120 * 80.0  # 120 frames x 80 KB/frame

    summary = []
    for m in methods:
        runs = grouped[m]
        summary.append({
            "method": m,
            "n_seeds": len(seeds),
            "global_auroc_mean": round(float(np.mean([r["auroc"] for r in runs])), 4),
            "global_nll_mean": round(float(np.mean([r["nll"] for r in runs])), 4),
            "uplink_kb_per_rsu": 0.0 if m == "local_only_rsu" else fl_uplink_kb,
        })

    return {
        "protocol": "drivesense-byzantine-federated-rsu-v1",
        "n_rsu_clients": n_clients,
        "n_byzantine_poisoned": n_byzantine,
        "raw_video_uplink_kb_per_rsu": raw_video_kb,
        "bandwidth_compression_vs_raw_x": round(raw_video_kb / max(fl_uplink_kb, 1e-3), 0),
        "summary": summary,
        "representative_auroc_curves": rep_curves,
    }
