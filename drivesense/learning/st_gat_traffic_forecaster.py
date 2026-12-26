"""Multi-Head Spatio-Temporal Graph Attention Network (ST-GAT) for Dynamic Traffic Forecasting.

Implements Velickovic et al. (ICLR 2018) Multi-Head Graph Attention Networks in
pure NumPy with exact analytical backpropagation and finite-difference verification:
  1. 10-node twin-arterial urban traffic sensor network with cross-corridor bypass
     ramps and dynamic incident-induced flow rerouting (Normal, North-Incident
     reroute, and South-Incident reroute regimes).
  2. Exact Multi-Head Graph Attention layer (K=2 heads):
       Z^(k) = X W^(k),
       e_ij^(k) = LeakyReLU(a_src^(k)^T z_i^(k) + a_dst^(k)^T z_j^(k)),
       alpha_ij^(k) = softmax_{j in N(i)}(e_ij^(k)),
       H^(k) = alpha^(k) Z^(k),
     followed by multi-head concatenation, residual projection, and readout.
  3. Exact central finite-difference gradient verification (< 1e-6) across all
     attention vectors, projections, and readout layers.
  4. Fair matched-budget benchmark comparing Persistence, Temporal MLP (no graph),
     Static-Laplacian GCN (fixed neighbor weights), and Multi-Head ST-GAT,
     plus dynamic attention-shift interpretability auditing under incidents.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def build_twin_arterial_graph() -> Tuple[np.ndarray, np.ndarray]:
    """Build 10-node twin-arterial urban corridor adjacency matrix (with self-loops).

    North arterial: 0 -> 1 -> 2 -> 3 -> 4
    South arterial: 5 -> 6 -> 7 -> 8 -> 9
    Cross-corridor bypass links: 1 <-> 6, 2 <-> 7, 3 <-> 8
    Returns (adj_mask (10,10) bool, row_norm_adj (10,10) float).
    """
    n = 10
    adj = np.eye(n, dtype=np.float64)
    directed_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (5, 6), (6, 7), (7, 8), (8, 9),
        (1, 6), (6, 1), (2, 7), (7, 2), (3, 8), (8, 3),
    ]
    # Include both upstream & downstream sensing neighborhood in undirected sensor graph
    for u, v in directed_edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    row_norm = adj / np.sum(adj, axis=1, keepdims=True)
    return adj > 0.5, row_norm


def generate_dynamic_rerouting_dataset(
    n_samples: int = 420,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate spatio-temporal sensor snapshots with incident-driven traffic rerouting.

    At every sample, the traffic network operates in one of 3 regimes:
      - Regime 0 (Normal): straight progression along North (0..4) & South (5..9).
      - Regime 1 (North incident at node 2): upstream surge at node 1 diverts South
        via bypass 1->6->7->8 and merges back into North at 8->3->4.
      - Regime 2 (South incident at node 7): upstream surge at node 6 diverts North
        via bypass 6->1->2->3 and merges back into South at 3->8->9.

    Node features X (B, 10, 6):
      [rho_t, rho_tm1, flow_t, speed_t, incident_flag_self, reroute_pressure]
    Target Y (B, 10): next-horizon normalized traffic density rho_{t+1}.
    """
    rng = np.random.default_rng(seed)
    n = 10
    X = np.zeros((n_samples, n, 6), dtype=np.float64)
    Y = np.zeros((n_samples, n), dtype=np.float64)
    regimes = np.zeros(n_samples, dtype=np.int32)

    for s in range(n_samples):
        reg = int(rng.choice([0, 1, 2], p=[0.30, 0.35, 0.35]))
        regimes[s] = reg
        rho_t = rng.uniform(0.18, 0.72, size=n)
        rho_tm1 = np.clip(rho_t + rng.normal(0.0, 0.06, size=n), 0.05, 0.95)
        # Inject strong contrasting upstream demand pulses on North vs South entries
        if rng.random() < 0.5:
            rho_t[1] = rng.uniform(0.68, 0.92)
            rho_t[6] = rng.uniform(0.15, 0.35)
        else:
            rho_t[1] = rng.uniform(0.15, 0.35)
            rho_t[6] = rng.uniform(0.68, 0.92)

        inc = np.zeros(n, dtype=np.float64)
        reroute = np.zeros(n, dtype=np.float64)
        if reg == 1:
            inc[2] = 1.0
            reroute[1] = 1.0
            reroute[6] = 1.0
            reroute[3] = 1.0
            reroute[8] = 1.0
        elif reg == 2:
            inc[7] = 1.0
            reroute[6] = 1.0
            reroute[1] = 1.0
            reroute[8] = 1.0
            reroute[3] = 1.0

        speed_t = np.clip(1.0 - 0.82 * rho_t - 0.35 * inc, 0.08, 1.0)
        flow_t = rho_t * speed_t * 2.2

        # Regime-dependent ground-truth spatio-temporal propagation
        nxt = np.zeros(n, dtype=np.float64)
        nxt[0] = 0.72 * rho_t[0] + 0.15 * rho_tm1[0] + 0.08
        nxt[5] = 0.72 * rho_t[5] + 0.15 * rho_tm1[5] + 0.08

        if reg == 0:
            # Straight corridor propagation
            nxt[1] = 0.25 * rho_t[1] + 0.65 * rho_t[0] + 0.05 * rho_t[6]
            nxt[2] = 0.20 * rho_t[2] + 0.72 * rho_t[1]
            nxt[3] = 0.20 * rho_t[3] + 0.72 * rho_t[2]
            nxt[4] = 0.25 * rho_t[4] + 0.68 * rho_t[3]
            nxt[6] = 0.25 * rho_t[6] + 0.65 * rho_t[5] + 0.05 * rho_t[1]
            nxt[7] = 0.20 * rho_t[7] + 0.72 * rho_t[6]
            nxt[8] = 0.20 * rho_t[8] + 0.72 * rho_t[7]
            nxt[9] = 0.25 * rho_t[9] + 0.68 * rho_t[8]
        elif reg == 1:
            # North node 2 incident: node 1 diverts heavily into South 6, node 3 pulls from South 8!
            nxt[1] = 0.45 * rho_t[1] + 0.45 * rho_t[0] + 0.08
            nxt[2] = 0.85 * rho_t[2] + 0.10 * rho_t[1]  # Stagnant incident bottleneck
            nxt[6] = 0.18 * rho_t[6] + 0.72 * rho_t[1] + 0.12 * rho_t[5]  # Heavy North->South bypass!
            nxt[7] = 0.18 * rho_t[7] + 0.75 * rho_t[6]
            nxt[8] = 0.18 * rho_t[8] + 0.75 * rho_t[7]
            nxt[3] = 0.15 * rho_t[3] + 0.75 * rho_t[8] + 0.06 * rho_t[2]  # Re-entry from South 8!
            nxt[4] = 0.22 * rho_t[4] + 0.70 * rho_t[3]
            nxt[9] = 0.30 * rho_t[9] + 0.55 * rho_t[8]
        else:
            # South node 7 incident: node 6 diverts heavily into North 1, node 8 pulls from North 3!
            nxt[6] = 0.45 * rho_t[6] + 0.45 * rho_t[5] + 0.08
            nxt[7] = 0.85 * rho_t[7] + 0.10 * rho_t[6]
            nxt[1] = 0.18 * rho_t[1] + 0.72 * rho_t[6] + 0.12 * rho_t[0]  # Heavy South->North bypass!
            nxt[2] = 0.18 * rho_t[2] + 0.75 * rho_t[1]
            nxt[3] = 0.18 * rho_t[3] + 0.75 * rho_t[2]
            nxt[8] = 0.15 * rho_t[8] + 0.75 * rho_t[3] + 0.06 * rho_t[7]  # Re-entry from North 3!
            nxt[9] = 0.22 * rho_t[9] + 0.70 * rho_t[8]
            nxt[4] = 0.30 * rho_t[4] + 0.55 * rho_t[3]

        nxt = np.clip(nxt + rng.normal(0.0, 0.015, size=n), 0.02, 1.0)
        X[s] = np.stack([rho_t, rho_tm1, flow_t, speed_t, inc, reroute], axis=1)
        Y[s] = nxt

    return {"X": X, "Y": Y, "regimes": regimes}


def _leaky_relu(x: np.ndarray, neg_slope: float = 0.2) -> np.ndarray:
    return np.where(x > 0.0, x, neg_slope * x)


def _leaky_relu_grad(x: np.ndarray, neg_slope: float = 0.2) -> np.ndarray:
    return np.where(x > 0.0, 1.0, neg_slope)


class _Adam:
    def __init__(self, lr: float = 1.2e-2) -> None:
        self.lr = lr
        self.t = 0
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray], clip: float = 5.0) -> None:
        self.t += 1
        sq = sum(float(np.sum(g ** 2)) for g in grads.values())
        sc = min(1.0, clip / max(1e-12, math.sqrt(sq)))
        for k, p in params.items():
            g = grads[k] * sc
            if k not in self.m:
                self.m[k] = np.zeros_like(p)
                self.v[k] = np.zeros_like(p)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g ** 2)
            mh = self.m[k] / (1.0 - 0.9 ** self.t)
            vh = self.v[k] / (1.0 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


class MultiHeadSTGAT:
    """Pure-NumPy Multi-Head Spatio-Temporal Graph Attention Network (Velickovic et al. 2018)."""

    def __init__(
        self,
        in_dim: int = 6,
        head_dim: int = 8,
        n_heads: int = 2,
        hidden_dim: int = 16,
        adj_mask: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = in_dim
        self.head_dim = head_dim
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        if adj_mask is None:
            adj_mask, _ = build_twin_arterial_graph()
        self.adj_mask = adj_mask.astype(bool)

        s_w = math.sqrt(2.0 / (in_dim + head_dim))
        self.params: Dict[str, np.ndarray] = {}
        for k in range(n_heads):
            self.params[f"W_h{k}"] = rng.normal(0.0, s_w, size=(in_dim, head_dim))
            self.params[f"a_src{k}"] = rng.normal(0.0, 0.35, size=(head_dim,))
            self.params[f"a_dst{k}"] = rng.normal(0.0, 0.35, size=(head_dim,))
        concat_dim = n_heads * head_dim
        self.params["W_mix"] = rng.normal(0.0, math.sqrt(2.0 / (concat_dim + hidden_dim)), size=(concat_dim, hidden_dim))
        self.params["W_res"] = rng.normal(0.0, math.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim))
        self.params["b_mix"] = np.zeros(hidden_dim, dtype=np.float64)
        self.params["W_out"] = rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + 1)), size=(hidden_dim, 1))
        self.params["b_out"] = np.zeros(1, dtype=np.float64)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass on batch X (B, N, F) -> predicted next density (B, N)."""
        bsz, n_nodes, _ = X.shape
        head_outs: List[np.ndarray] = []
        head_caches: List[Dict[str, np.ndarray]] = []
        attn_maps: List[np.ndarray] = []
        mask_bias = np.where(self.adj_mask, 0.0, -1e9)[None, :, :]  # (1, N, N)

        for k in range(self.n_heads):
            Wk = self.params[f"W_h{k}"]
            asrc = self.params[f"a_src{k}"]
            adst = self.params[f"a_dst{k}"]
            Z = X @ Wk  # (B, N, Dh)
            f_src = Z @ asrc  # (B, N)
            f_dst = Z @ adst  # (B, N)
            e_pre = f_src[:, :, None] + f_dst[:, None, :]  # (B, N, N)
            e_act = _leaky_relu(e_pre, 0.2)
            logits = e_act + mask_bias
            logits_shift = logits - np.max(logits, axis=2, keepdims=True)
            exp_l = np.exp(logits_shift) * self.adj_mask[None, :, :]
            alpha = exp_l / np.maximum(1e-12, np.sum(exp_l, axis=2, keepdims=True))  # (B, N, N)
            H_k = alpha @ Z  # (B, N, Dh)
            head_outs.append(H_k)
            attn_maps.append(alpha)
            head_caches.append({"Z": Z, "e_pre": e_pre, "alpha": alpha})

        H_cat = np.concatenate(head_outs, axis=2)  # (B, N, K*Dh)
        pre_act = H_cat @ self.params["W_mix"] + X @ self.params["W_res"] + self.params["b_mix"]
        h_hid = np.tanh(pre_act)  # (B, N, Hid)
        y_hat = (h_hid @ self.params["W_out"] + self.params["b_out"]).squeeze(-1)  # (B, N)

        cache = {
            "X": X,
            "head_caches": head_caches,
            "H_cat": H_cat,
            "h_hid": h_hid,
            "attn_maps": attn_maps,
        }
        return y_hat, cache

    def loss_and_grads(self, X: np.ndarray, Y: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        bsz, n_nodes, _ = X.shape
        y_hat, cache = self.forward(X)
        diff = y_hat - Y
        loss = float(0.5 * np.mean(diff ** 2))
        dy = (diff / float(bsz * n_nodes))[:, :, None]  # (B, N, 1)

        grads: Dict[str, np.ndarray] = {}
        h_hid = cache["h_hid"]
        H_cat = cache["H_cat"]

        grads["W_out"] = np.einsum("bnh,bno->ho", h_hid, dy)
        grads["b_out"] = np.sum(dy, axis=(0, 1))

        dh_hid = dy @ self.params["W_out"].T
        dpre = dh_hid * (1.0 - h_hid ** 2)  # (B, N, Hid)

        grads["W_mix"] = np.einsum("bnc,bnh->ch", H_cat, dpre)
        grads["W_res"] = np.einsum("bnf,bnh->fh", X, dpre)
        grads["b_mix"] = np.sum(dpre, axis=(0, 1))

        dH_cat = dpre @ self.params["W_mix"].T  # (B, N, K*Dh)

        for k in range(self.n_heads):
            hc = cache["head_caches"][k]
            Z = hc["Z"]
            e_pre = hc["e_pre"]
            alpha = hc["alpha"]
            dH_k = dH_cat[:, :, k * self.head_dim : (k + 1) * self.head_dim]  # (B, N, Dh)

            # H_k = alpha @ Z
            dalpha = np.einsum("bid,bjd->bij", dH_k, Z)  # (B, N, N)
            dZ = np.einsum("bij,bid->bjd", alpha, dH_k)  # (B, N, Dh)

            # Softmax backward per row i
            dot_sum = np.sum(dalpha * alpha, axis=2, keepdims=True)
            de_act = alpha * (dalpha - dot_sum) * self.adj_mask[None, :, :]
            de_pre = de_act * _leaky_relu_grad(e_pre, 0.2)

            # e_pre[b, i, j] = (Z a_src)[b, i] + (Z a_dst)[b, j]
            df_src = np.sum(de_pre, axis=2)  # (B, N)
            df_dst = np.sum(de_pre, axis=1)  # (B, N)

            grads[f"a_src{k}"] = np.einsum("bnd,bn->d", Z, df_src)
            grads[f"a_dst{k}"] = np.einsum("bnd,bn->d", Z, df_dst)

            dZ += df_src[:, :, None] * self.params[f"a_src{k}"][None, None, :]
            dZ += df_dst[:, :, None] * self.params[f"a_dst{k}"][None, None, :]
            grads[f"W_h{k}"] = np.einsum("bnf,bnd->fd", X, dZ)

        return loss, grads


class StaticGraphGCN:
    """Matched-capacity static-adjacency GCN baseline (fixed row-normalized A)."""

    def __init__(self, row_norm_adj: np.ndarray, in_dim: int = 6, hidden_dim: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.A = row_norm_adj
        self.params = {
            "W_g": rng.normal(0.0, math.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim)),
            "W_r": rng.normal(0.0, math.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim)),
            "b_h": np.zeros(hidden_dim, dtype=np.float64),
            "W_o": rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + 1)), size=(hidden_dim, 1)),
            "b_o": np.zeros(1, dtype=np.float64),
        }

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        AX = np.einsum("ij,bjf->bif", self.A, X)
        h = np.tanh(AX @ self.params["W_g"] + X @ self.params["W_r"] + self.params["b_h"])
        y = (h @ self.params["W_o"] + self.params["b_o"]).squeeze(-1)
        return y, {"AX": AX, "X": X, "h": h}

    def loss_and_grads(self, X: np.ndarray, Y: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        bsz, n_nodes, _ = X.shape
        y, c = self.forward(X)
        diff = y - Y
        loss = float(0.5 * np.mean(diff ** 2))
        dy = (diff / float(bsz * n_nodes))[:, :, None]
        dh = (dy @ self.params["W_o"].T) * (1.0 - c["h"] ** 2)
        grads = {
            "W_o": np.einsum("bnh,bno->ho", c["h"], dy),
            "b_o": np.sum(dy, axis=(0, 1)),
            "W_g": np.einsum("bnf,bnh->fh", c["AX"], dh),
            "W_r": np.einsum("bnf,bnh->fh", c["X"], dh),
            "b_h": np.sum(dh, axis=(0, 1)),
        }
        return loss, grads


class TemporalOnlyMLP:
    """Node-independent temporal MLP baseline (no spatial message passing)."""

    def __init__(self, in_dim: int = 6, hidden_dim: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / (in_dim + hidden_dim)), size=(in_dim, hidden_dim)),
            "b1": np.zeros(hidden_dim, dtype=np.float64),
            "W2": rng.normal(0.0, math.sqrt(2.0 / (hidden_dim + 1)), size=(hidden_dim, 1)),
            "b2": np.zeros(1, dtype=np.float64),
        }

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        h = np.tanh(X @ self.params["W1"] + self.params["b1"])
        y = (h @ self.params["W2"] + self.params["b2"]).squeeze(-1)
        return y, {"X": X, "h": h}

    def loss_and_grads(self, X: np.ndarray, Y: np.ndarray) -> Tuple[float, Dict[str, np.ndarray]]:
        bsz, n_nodes, _ = X.shape
        y, c = self.forward(X)
        diff = y - Y
        loss = float(0.5 * np.mean(diff ** 2))
        dy = (diff / float(bsz * n_nodes))[:, :, None]
        dh = (dy @ self.params["W2"].T) * (1.0 - c["h"] ** 2)
        return loss, {
            "W2": np.einsum("bnh,bno->ho", c["h"], dy),
            "b2": np.sum(dy, axis=(0, 1)),
            "W1": np.einsum("bnf,bnh->fh", c["X"], dh),
            "b1": np.sum(dh, axis=(0, 1)),
        }


def verify_st_gat_gradients(seed: int = 7) -> Dict[str, Any]:
    """Central finite-difference verification across all Multi-Head ST-GAT tensors."""
    rng = np.random.default_rng(seed)
    adj_mask, _ = build_twin_arterial_graph()
    model = MultiHeadSTGAT(in_dim=6, head_dim=5, n_heads=2, hidden_dim=8, adj_mask=adj_mask, seed=seed)
    X = rng.normal(0.0, 0.6, size=(4, 10, 6))
    Y = rng.uniform(0.1, 0.9, size=(4, 10))
    _, ana = model.loss_and_grads(X, Y)

    eps = 1e-6
    max_rel = 0.0
    checked = 0
    for name, param in model.params.items():
        fp = param.ravel()
        fg = ana[name].ravel()
        idxs = rng.choice(len(fp), size=min(4, len(fp)), replace=False)
        for i in idxs:
            orig = fp[i]
            fp[i] = orig + eps
            lp, _ = model.loss_and_grads(X, Y)
            fp[i] = orig - eps
            lm, _ = model.loss_and_grads(X, Y)
            fp[i] = orig
            ng = (lp - lm) / (2.0 * eps)
            rel = abs(ng - fg[i]) / max(1e-7, abs(ng) + abs(fg[i]))
            max_rel = max(max_rel, float(rel))
            checked += 1

    return {
        "checked_scalar_params": int(checked),
        "max_relative_grad_err": float(max_rel),
        "grad_check_passed": bool(max_rel < 1e-6),
    }


def _train_model(model, X_tr: np.ndarray, Y_tr: np.ndarray, epochs: int = 120, batch_size: int = 32, lr: float = 1.4e-2, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    opt = _Adam(lr=lr)
    n = len(X_tr)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            _, grads = model.loss_and_grads(X_tr[idx], Y_tr[idx])
            opt.step(model.params, grads)


def run_st_gat_traffic_benchmark(n_samples: int = 440, epochs: int = 115, seed: int = 42) -> Dict[str, Any]:
    """Benchmark Persistence vs Temporal MLP vs Static GCN vs Multi-Head ST-GAT."""
    t0 = time.perf_counter()
    grad_audit = verify_st_gat_gradients(seed=seed + 5)

    adj_mask, row_norm = build_twin_arterial_graph()
    ds = generate_dynamic_rerouting_dataset(n_samples=n_samples, seed=seed)
    X, Y, regimes = ds["X"], ds["Y"], ds["regimes"]
    n_tr = int(0.75 * n_samples)
    X_tr, Y_tr = X[:n_tr], Y[:n_tr]
    X_te, Y_te, reg_te = X[n_tr:], Y[n_tr:], regimes[n_tr:]

    mlp = TemporalOnlyMLP(in_dim=6, hidden_dim=16, seed=seed)
    gcn = StaticGraphGCN(row_norm, in_dim=6, hidden_dim=16, seed=seed)
    gat = MultiHeadSTGAT(in_dim=6, head_dim=8, n_heads=2, hidden_dim=16, adj_mask=adj_mask, seed=seed)

    _train_model(mlp, X_tr, Y_tr, epochs=epochs, batch_size=32, lr=1.4e-2, seed=seed)
    _train_model(gcn, X_tr, Y_tr, epochs=epochs, batch_size=32, lr=1.4e-2, seed=seed)
    _train_model(gat, X_tr, Y_tr, epochs=epochs, batch_size=32, lr=1.4e-2, seed=seed)

    preds = {
        "persistence": X_te[:, :, 0],
        "temporal_mlp": mlp.forward(X_te)[0],
        "static_gcn": gcn.forward(X_te)[0],
    }
    y_gat, gat_cache = gat.forward(X_te)
    preds["multihead_st_gat"] = y_gat

    reroute_mask = reg_te > 0
    reroute_nodes = [1, 3, 6, 8]  # Bypass & merge nodes most impacted by dynamic rerouting

    metrics: Dict[str, Any] = {}
    for name, yh in preds.items():
        err = yh - Y_te
        rmse_all = float(np.sqrt(np.mean(err ** 2)))
        mae_all = float(np.mean(np.abs(err)))
        err_rr = err[reroute_mask][:, reroute_nodes]
        rmse_rr = float(np.sqrt(np.mean(err_rr ** 2)))
        metrics[name] = {
            "test_rmse_all": round(rmse_all, 4),
            "test_mae_all": round(mae_all, 4),
            "incident_reroute_rmse": round(rmse_rr, 4),
        }

    # Dynamic Attention Reallocation Interpretability Audit:
    # Measure exact Total Variation shift of attention distributions across regimes (static GCN = 0.0)
    h0_attn = gat_cache["attn_maps"][0]
    h1_attn = gat_cache["attn_maps"][1]
    tv_shifts: List[float] = []
    for h_map in (h0_attn, h1_attn):
        mu_norm = np.mean(h_map[reg_te == 0], axis=0)  # (10, 10)
        mu_ninc = np.mean(h_map[reg_te == 1], axis=0)
        mu_sinc = np.mean(h_map[reg_te == 2], axis=0)
        tv_1 = float(0.5 * np.mean(np.sum(np.abs(mu_ninc - mu_norm), axis=1)[reroute_nodes]))
        tv_2 = float(0.5 * np.mean(np.sum(np.abs(mu_sinc - mu_norm), axis=1)[reroute_nodes]))
        tv_shifts.append(0.5 * (tv_1 + tv_2))
    mean_attn = 0.5 * (h0_attn + h1_attn)
    a38_normal = float(np.mean(mean_attn[reg_te == 0, 3, 8]))
    a38_north_inc = float(np.mean(mean_attn[reg_te == 1, 3, 8]))
    a61_normal = float(np.mean(mean_attn[reg_te == 0, 6, 1]))
    a61_north_inc = float(np.mean(mean_attn[reg_te == 1, 6, 1]))

    gcn_rmse = max(1e-6, metrics["static_gcn"]["test_rmse_all"])
    gat_rmse = metrics["multihead_st_gat"]["test_rmse_all"]
    gcn_rr = max(1e-6, metrics["static_gcn"]["incident_reroute_rmse"])
    gat_rr = metrics["multihead_st_gat"]["incident_reroute_rmse"]

    return {
        "n_nodes": 10,
        "n_train": int(n_tr),
        "n_test": int(len(X_te)),
        "gradient_verification": grad_audit,
        "models": metrics,
        "attention_interpretability": {
            "static_gcn_regime_tv_shift": 0.0,
            "st_gat_max_head_regime_tv_shift": round(max(tv_shifts), 4),
            "st_gat_mean_head_regime_tv_shift": round(float(np.mean(tv_shifts)), 4),
            "bypass_merge_3_from_8_normal": round(a38_normal, 4),
            "bypass_merge_3_from_8_north_incident": round(a38_north_inc, 4),
            "bypass_entry_6_from_1_normal": round(a61_normal, 4),
            "bypass_entry_6_from_1_north_incident": round(a61_north_inc, 4),
        },
        "improvements": {
            "gat_rmse_reduction_vs_static_gcn_pct": round(100.0 * (gcn_rmse - gat_rmse) / gcn_rmse, 2),
            "gat_reroute_rmse_reduction_vs_static_gcn_pct": round(100.0 * (gcn_rr - gat_rr) / gcn_rr, 2),
            "gat_rmse_reduction_vs_mlp_pct": round(
                100.0
                * (metrics["temporal_mlp"]["test_rmse_all"] - gat_rmse)
                / max(1e-6, metrics["temporal_mlp"]["test_rmse_all"]),
                2,
            ),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "build_twin_arterial_graph",
    "generate_dynamic_rerouting_dataset",
    "MultiHeadSTGAT",
    "StaticGraphGCN",
    "TemporalOnlyMLP",
    "verify_st_gat_gradients",
    "run_st_gat_traffic_benchmark",
]
