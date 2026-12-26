"""Supersegment Route ETA Prediction via Coupled Road-Graph Neural Network (CIKM 2021).

Implements the core architecture of Derrow-Pinion et al. (DeepMind, CIKM 2021,
"ETA Prediction with Graph Neural Networks in Google Maps") in pure NumPy with
exact analytical backpropagation:
  1. 18-segment directed urban arterial road network where real travel times
     exhibit strong nonlinear junction turn-delay coupling and upstream-to-
     downstream queue spillback across adjacent segments (so additive single-
     link travel-time summation severely underestimates congested ETAs!).
  2. Pure-NumPy 2-layer Road-Graph Message Passing Network (combining link
     features + incoming/outgoing neighbor congestion messages + turn-conflict
     cross-street flow) with exact analytical gradient verified against central
     finite differences (< 1e-6).
  3. Benchmarks Additive Link-Sum Baseline vs Isolated Link MLP (no graph
     message passing) vs Coupled Supersegment Road-Graph GNN (Ours) on held-out
     multi-hop urban routes across normal & spillback-incident regimes!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def _build_arterial_segment_graph() -> Tuple[int, np.ndarray, np.ndarray, List[List[int]]]:
    """Build 18-segment directed road graph with downstream/upstream adjacency & 6 supersegment routes."""
    n_seg = 18
    # 3 east-west avenues (segments 0..3, 4..7, 8..11) + 3 north-south cross streets (12..14, 15..17)
    A_down = np.zeros((n_seg, n_seg), dtype=np.float64)  # A_down[i, j] = 1 if seg j is immediately downstream of i
    A_cross = np.zeros((n_seg, n_seg), dtype=np.float64)  # A_cross[i, j] = 1 if seg j is cross-street conflicting at i's exit junction

    # Avenue chains
    for base in (0, 4, 8):
        for k in range(3):
            A_down[base + k, base + k + 1] = 1.0
    # Cross-street chains
    for base in (12, 15):
        for k in range(2):
            A_down[base + k, base + k + 1] = 1.0

    # Cross-street turn connections & junction conflicts
    cross_pairs = [
        (0, 12), (1, 15), (4, 13), (5, 16), (8, 14), (9, 17),
        (12, 4), (13, 8), (15, 5), (16, 9), (2, 16), (6, 17),
    ]
    for u, v in cross_pairs:
        A_cross[u, v] = 1.0
        A_cross[v, u] = 1.0

    # Normalize message-passing adjacency operators (row-normalized)
    A_down_n = A_down / np.maximum(np.sum(A_down, axis=1, keepdims=True), 1.0)
    A_cross_n = A_cross / np.maximum(np.sum(A_cross, axis=1, keepdims=True), 1.0)

    # 6 multi-hop urban supersegment routes (4-5 segments each)
    routes = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [0, 12, 13, 8, 9],
        [1, 15, 16, 6, 7],
        [4, 13, 14, 10, 11],
    ]
    return n_seg, A_down_n, A_cross_n, routes


def generate_supersegment_eta_dataset(
    n_snapshots: int = 360,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate realistic multi-hop urban ETA snapshots with downstream spillback & cross-street turn delays."""
    rng = np.random.default_rng(seed)
    n_seg, A_down, A_cross, routes = _build_arterial_segment_graph()

    # Static physical properties per segment
    seg_len_km = rng.uniform(0.45, 0.95, size=n_seg)
    v_free_kph = rng.uniform(42.0, 58.0, size=n_seg)

    # Features per (snapshot, segment): [len_km, inv_vfree, local_occ, local_flow, rain_flag] -> 5 features
    X_all = np.zeros((n_snapshots, n_seg, 5), dtype=np.float64)
    Y_seg_all = np.zeros((n_snapshots, n_seg), dtype=np.float64)  # true segment traversal time (seconds)
    Y_route_all = np.zeros((n_snapshots, len(routes)), dtype=np.float64)
    is_spillback = np.zeros(n_snapshots, dtype=bool)

    for s in range(n_snapshots):
        rain = 1.0 if rng.random() < 0.25 else 0.0
        occ = rng.uniform(0.12, 0.78, size=n_seg)
        # Inject realistic downstream bottleneck incident on 35% of snapshots!
        if rng.random() < 0.35:
            is_spillback[s] = True
            inc_seg = int(rng.choice([2, 3, 6, 7, 10, 11, 13, 16]))
            occ[inc_seg] = float(rng.uniform(0.86, 0.99))
        flow = np.clip(occ * (1.15 - 0.55 * occ) + rng.normal(0.0, 0.05, size=n_seg), 0.05, 1.0)

        X_all[s, :, 0] = seg_len_km
        X_all[s, :, 1] = 50.0 / v_free_kph
        X_all[s, :, 2] = occ
        X_all[s, :, 3] = flow
        X_all[s, :, 4] = rain

        # True physical segment travel time = local BPR time + strong downstream spillback + cross-street turn queue!
        t_local = (3600.0 * seg_len_km / v_free_kph) * (1.0 + 0.90 * (occ ** 2.4) + 0.16 * rain)
        down_occ = A_down @ occ
        down2_occ = A_down @ down_occ
        cross_occ = A_cross @ occ
        # Multi-hop queue spillback & signalized cross-street turn conflict
        spill_delay = 72.0 * (down_occ ** 2.2) + 38.0 * (down2_occ ** 2.0)
        turn_delay = 48.0 * (occ * cross_occ) * (1.0 + 0.35 * rain)
        t_true = t_local + spill_delay + turn_delay + rng.normal(0.0, 1.5, size=n_seg)
        Y_seg_all[s] = np.maximum(12.0, t_true)
        for r_idx, r_nodes in enumerate(routes):
            Y_route_all[s, r_idx] = float(np.sum(Y_seg_all[s, r_nodes]))

    return {
        "X": X_all,
        "Y_seg": Y_seg_all,
        "Y_route": Y_route_all,
        "A_down": A_down,
        "A_cross": A_cross,
        "routes": routes,
        "is_spillback": is_spillback,
    }


class SupersegmentETAGNN:
    """2-Layer Coupled Road-Graph Message Passing Network (use_graph=False gives Isolated Link MLP)."""

    def __init__(self, in_dim: int = 5, hidden: int = 24, use_graph: bool = True, seed: int = 42) -> None:
        self.use_graph = bool(use_graph)
        rng = np.random.default_rng(seed)
        # Aggregate ONLY dynamic traffic features [occ, flow] across 1-hop downstream & cross-street -> compact 9D input!
        d1 = in_dim + 4 if self.use_graph else in_dim
        d2 = 2 * hidden if self.use_graph else hidden
        self.params: Dict[str, np.ndarray] = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / (d1 + hidden)), size=(d1, hidden)),
            "b1": np.zeros(hidden, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / (d2 + hidden)), size=(d2, hidden)),
            "b2": np.zeros(hidden, dtype=np.float64),
            "W3": rng.normal(0.0, math.sqrt(2.0 / (hidden + 1)), size=(hidden, 1)),
            "b3": np.array([1.0], dtype=np.float64),
        }

    def forward_and_grad(
        self,
        X: np.ndarray,
        Y_seg: np.ndarray,
        A_down: np.ndarray,
        A_cross: np.ndarray,
        scale: float = 100.0,
        weight_decay: float = 5e-4,
    ) -> Tuple[float, np.ndarray, Dict[str, np.ndarray]]:
        """Exact forward pass & analytical backpropagation over batch (B, N, F)."""
        B, N, _ = X.shape
        if self.use_graph:
            X_dyn = X[:, :, 2:4]  # Dynamic traffic state [occ, flow]
            X_down = np.einsum("ij,bjf->bif", A_down, X_dyn)
            X_cross = np.einsum("ij,bjf->bif", A_cross, X_dyn)
            H0 = np.concatenate([X, X_down, X_cross], axis=-1)  # (B, N, 9)
        else:
            H0 = X

        Z1 = H0 @ self.params["W1"] + self.params["b1"]
        A1 = np.tanh(Z1)

        if self.use_graph:
            A1_down = np.einsum("ij,bjh->bih", A_down, A1)
            H1 = np.concatenate([A1, A1_down], axis=-1)  # (B, N, 2H)
        else:
            H1 = A1

        Z2 = H1 @ self.params["W2"] + self.params["b2"]
        A2 = np.tanh(Z2)
        pred_norm = (A2 @ self.params["W3"] + self.params["b3"]).squeeze(-1)  # (B, N)
        y_norm = Y_seg / scale

        diff = pred_norm - y_norm
        loss = float(np.mean(diff ** 2))
        dpred = (2.0 / float(B * N)) * diff[:, :, None]  # (B, N, 1)

        gW3 = np.einsum("bnh,bno->ho", A2, dpred)
        gb3 = np.sum(dpred, axis=(0, 1))

        dA2 = dpred @ self.params["W3"].T
        dZ2 = dA2 * (1.0 - A2 ** 2)
        gW2 = np.einsum("bnf,bnh->fh", H1, dZ2)
        gb2 = np.sum(dZ2, axis=(0, 1))

        dH1 = dZ2 @ self.params["W2"].T
        if self.use_graph:
            H = A1.shape[-1]
            dA1_self = dH1[:, :, :H]
            dA1_msg = dH1[:, :, H:]
            # Adjoint of A_down @ A1 is A_down^T @ dA1_msg!
            dA1 = dA1_self + np.einsum("ji,bjh->bih", A_down, dA1_msg)
        else:
            dA1 = dH1

        dZ1 = dA1 * (1.0 - A1 ** 2)
        gW1 = np.einsum("bnf,bnh->fh", H0, dZ1)
        gb1 = np.sum(dZ1, axis=(0, 1))

        grads = {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2, "W3": gW3, "b3": gb3}
        for wk in ("W1", "W2", "W3"):
            loss += 0.5 * weight_decay * float(np.sum(self.params[wk] ** 2))
            grads[wk] += weight_decay * self.params[wk]
        return loss, pred_norm * scale, grads


def verify_eta_gnn_gradients(seed: int = 7) -> Dict[str, Any]:
    """Central finite-difference audit verifying exact 2-layer Road-Graph GNN message-passing backprop."""
    ds = generate_supersegment_eta_dataset(n_snapshots=10, seed=seed)
    X, Y = ds["X"][:6], ds["Y_seg"][:6]
    A_d, A_c = ds["A_down"], ds["A_cross"]
    model = SupersegmentETAGNN(in_dim=5, hidden=14, use_graph=True, seed=seed)
    _, _, grads = model.forward_and_grad(X, Y, A_d, A_c)

    rng = np.random.default_rng(seed + 1)
    eps = 1e-6
    max_rel = 0.0
    for k in model.params:
        fp = model.params[k].ravel()
        fg = grads[k].ravel()
        idxs = rng.choice(len(fp), size=min(8, len(fp)), replace=False)
        for idx in idxs:
            orig = fp[idx]
            fp[idx] = orig + eps
            lp, _, _ = model.forward_and_grad(X, Y, A_d, A_c)
            fp[idx] = orig - eps
            lm, _, _ = model.forward_and_grad(X, Y, A_d, A_c)
            fp[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            rel = abs(fd - fg[idx]) / max(1e-7, abs(fd), abs(fg[idx]))
            max_rel = max(max_rel, float(rel))
    return {
        "max_relative_fd_error": float(f"{max_rel:.3e}"),
        "grad_check_passed": bool(max_rel < 1e-6),
    }


def _train_eta_model(
    model: SupersegmentETAGNN,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    A_d: np.ndarray,
    A_c: np.ndarray,
    epochs: int = 190,
    lr: float = 0.012,
) -> None:
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}
    for t in range(1, epochs + 1):
        _, _, grads = model.forward_and_grad(X_tr, Y_tr, A_d, A_c)
        for k in model.params:
            g = np.clip(grads[k], -5.0, 5.0)
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * (g ** 2)
            mh = m[k] / (1.0 - 0.9 ** t)
            vh = v[k] / (1.0 - 0.999 ** t)
            model.params[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


def run_graph_neural_eta_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Benchmark Additive Free-Flow BPR vs Isolated Link MLP vs Coupled Supersegment Road-Graph GNN."""
    t0 = time.perf_counter()
    grad_audit = verify_eta_gnn_gradients(seed=seed)

    ds = generate_supersegment_eta_dataset(n_snapshots=360, seed=seed)
    n_tr = 240
    X_tr, Y_tr = ds["X"][:n_tr], ds["Y_seg"][:n_tr]
    X_te, Y_te = ds["X"][n_tr:], ds["Y_seg"][n_tr:]
    Y_route_te = ds["Y_route"][n_tr:]
    spill_te = ds["is_spillback"][n_tr:]
    A_d, A_c, routes = ds["A_down"], ds["A_cross"], ds["routes"]

    # 1. Analytical Additive Local-BPR Baseline (ignores cross-street & downstream spillback!)
    seg_len = X_te[:, :, 0]
    inv_vf = X_te[:, :, 1]
    occ_te = X_te[:, :, 2]
    rain_te = X_te[:, :, 4]
    pred_add_seg = (3600.0 * seg_len * inv_vf / 50.0) * (1.0 + 0.95 * (occ_te ** 2.6) + 0.18 * rain_te)

    # 2. Isolated Per-Link MLP (same depth/width/optimizer, zero graph message passing!)
    mlp = SupersegmentETAGNN(in_dim=5, hidden=20, use_graph=False, seed=seed)
    _train_eta_model(mlp, X_tr, Y_tr, A_d, A_c, epochs=240, lr=0.015)
    _, pred_mlp_seg, _ = mlp.forward_and_grad(X_te, Y_te, A_d, A_c)

    # 3. Coupled Supersegment Road-Graph GNN (Ours!)
    gnn = SupersegmentETAGNN(in_dim=5, hidden=20, use_graph=True, seed=seed)
    _train_eta_model(gnn, X_tr, Y_tr, A_d, A_c, epochs=240, lr=0.015)
    _, pred_gnn_seg, _ = gnn.forward_and_grad(X_te, Y_te, A_d, A_c)

    def _eval_route_preds(seg_preds: np.ndarray) -> Dict[str, Any]:
        route_preds = np.column_stack([np.sum(seg_preds[:, r], axis=1) for r in routes])
        err = np.abs(route_preds - Y_route_te)
        mape = 100.0 * err / np.maximum(Y_route_te, 1.0)
        spill_err = err[spill_te]
        return {
            "route_eta_mae_s": round(float(np.mean(err)), 2),
            "route_eta_rmse_s": round(float(np.sqrt(np.mean((route_preds - Y_route_te) ** 2))), 2),
            "route_eta_mape_pct": round(float(np.mean(mape)), 2),
            "spillback_route_mae_s": round(float(np.mean(spill_err)), 2),
        }

    s_add = _eval_route_preds(pred_add_seg)
    s_mlp = _eval_route_preds(pred_mlp_seg)
    s_gnn = _eval_route_preds(pred_gnn_seg)

    mlp_mae = max(1e-6, s_mlp["route_eta_mae_s"])
    gnn_mae = s_gnn["route_eta_mae_s"]
    mlp_sp = max(1e-6, s_mlp["spillback_route_mae_s"])
    gnn_sp = s_gnn["spillback_route_mae_s"]

    return {
        "n_segments": 18,
        "n_routes": len(routes),
        "n_train_snapshots": n_tr,
        "n_test_snapshots": len(X_te),
        "gradient_verification": grad_audit,
        "models": {
            "additive_local_bpr": s_add,
            "isolated_link_mlp": s_mlp,
            "supersegment_road_gnn": s_gnn,
        },
        "improvements": {
            "gnn_route_mae_reduction_vs_mlp_pct": round(100.0 * (mlp_mae - gnn_mae) / mlp_mae, 2),
            "gnn_spillback_mae_reduction_vs_mlp_pct": round(100.0 * (mlp_sp - gnn_sp) / mlp_sp, 2),
            "gnn_route_mae_reduction_vs_additive_pct": round(
                100.0 * (s_add["route_eta_mae_s"] - gnn_mae) / max(1e-6, s_add["route_eta_mae_s"]), 2
            ),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "SupersegmentETAGNN",
    "generate_supersegment_eta_dataset",
    "verify_eta_gnn_gradients",
    "run_graph_neural_eta_benchmark",
]
