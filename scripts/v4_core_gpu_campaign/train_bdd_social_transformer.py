#!/usr/bin/env python3
"""Real RTX A6000 BDD100K Multi-Agent Social Attention Trajectory Forecasting Trainer.

Extracts real multi-agent trajectory windows from BDD100K MOT annotations strictly obeying
the frozen sequence split policy (train -> fit, development -> eval, ZERO final access),
then trains and benchmarks 4 forecasting models across 3 seeds on GPU (AMP FP16):
  1. Linear Constant-Velocity (CV) analytical baseline
  2. Non-Social LSTM Encoder-Decoder
  3. Non-Social Temporal Transformer
  4. DriveSense-X Social Attention Transformer (Temporal Self-Attn + Neighbor Cross-Attn
     + Bivariate Gaussian NLL uncertainty head)

Outputs real BDD100K ADE / FDE (pixels on 1280x720), Gaussian NLL, 90% Elliptical Coverage,
VRU vs Vehicle stratified errors, per-model checkpoints, and an ONNX FP32 artifact.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.bdd100k import TRACK_CLASSES, boxes_for, frames, track_annotations
from drivesense.datasets.common import digest_file, write_json
from drivesense.datasets.partitions import load_policy
from scripts.v4_core_gpu_campaign.resume_guard import guard_run


VRU_CLASSES = {"pedestrian", "rider"}
IMG_W = 1280.0
IMG_H = 720.0


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [v4-social-traj] {msg}", flush=True)


def extract_bdd_mot_trajectory_windows(
    *,
    bdd_root: Path,
    split_policy: Path,
    split: str,
    role: str,
    t_obs: int = 8,
    t_pred: int = 10,
    max_neighbors: int = 8,
    stride: int = 3,
    max_windows: int = 90000,
    seed: int = 19,
) -> dict[str, np.ndarray]:
    """Extract ego-centered multi-agent trajectory windows strictly for ``policy[role]``."""
    if role == "final":
        raise ValueError("Refusing to extract trajectory windows from sealed final split")
    policy = load_policy(split_policy)
    allowed = set(policy[role])
    forbidden = {s.casefold() for s in policy["final"]}

    ann_map = track_annotations(bdd_root, split)
    selected_seqs = sorted(seq for seq in ann_map if seq in allowed)
    for seq in selected_seqs:
        if seq.casefold() in forbidden:
            raise AssertionError(f"Leakage violation: final sequence {seq} in {role}")

    total_len = t_obs + t_pred
    hist_list: list[np.ndarray] = []
    fut_list: list[np.ndarray] = []
    nbr_list: list[np.ndarray] = []
    nbr_mask_list: list[np.ndarray] = []
    vru_flags: list[int] = []

    skipped: Counter[str] = Counter()
    # Cap windows per sequence so all 1,400 train videos are represented without RAM bloat
    per_seq_cap = max(120, int(math.ceil(max_windows / max(1, len(selected_seqs)))) + 24)
    rng_seq = np.random.default_rng(seed)

    for seq in selected_seqs:
        raw_frames = frames(ann_map[seq])
        # Guarantee strict chronological frame order (matches drivesense/datasets/bdd100k.py)
        seq_frames = sorted(
            raw_frames,
            key=lambda r: (
                int(r["frameIndex"]) if isinstance(r.get("frameIndex"), int)
                else (int(r["index"]) if isinstance(r.get("index"), int) else 0),
                str(r.get("name", "")),
            ),
        )
        # Build per-frame lookup and per-track dense timeline
        frame_agents: list[dict[str, tuple[float, float, float, float, int]]] = []
        track_frames: dict[str, list[tuple[int, float, float, float, float, int]]] = {}
        for f_idx, row in enumerate(seq_frames):
            boxes = boxes_for(row, classes=TRACK_CLASSES, size=(int(IMG_W), int(IMG_H)), skipped=skipped, tracking=True)
            f_dict: dict[str, tuple[float, float, float, float, int]] = {}
            for b in boxes:
                if b.identity is None:
                    continue
                x1, y1, x2, y2 = b.xyxy
                cx = 0.5 * (x1 + x2) / IMG_W
                cy = 0.5 * (y1 + y2) / IMG_H
                bw = (x2 - x1) / IMG_W
                bh = (y2 - y1) / IMG_H
                is_vru = 1 if b.category in VRU_CLASSES else 0
                f_dict[b.identity] = (cx, cy, bw, bh, is_vru)
                track_frames.setdefault(b.identity, []).append((f_idx, cx, cy, bw, bh, is_vru))
            frame_agents.append(f_dict)

        seq_windows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        for tid, pts in track_frames.items():
            if len(pts) < total_len:
                continue
            pts.sort(key=lambda r: r[0])
            # Extract contiguous windows (exact consecutive frame indices)
            for start in range(0, len(pts) - total_len + 1, stride):
                win = pts[start : start + total_len]
                if win[-1][0] - win[0][0] != total_len - 1:
                    continue
                anchor_f, ax, ay, aw, ah, is_vru = win[t_obs - 1]
                # Target history features: (dx, dy, vx, vy, bw, bh, is_vru)
                hist = np.zeros((t_obs, 7), dtype=np.float32)
                for k in range(t_obs):
                    _, cx, cy, bw, bh, _ = win[k]
                    vx = (cx - win[k - 1][1]) if k > 0 else 0.0
                    vy = (cy - win[k - 1][2]) if k > 0 else 0.0
                    hist[k] = [cx - ax, cy - ay, vx, vy, bw, bh, float(is_vru)]

                # Future relative displacement targets: (dx, dy)
                fut = np.zeros((t_pred, 2), dtype=np.float32)
                for k in range(t_pred):
                    _, cx, cy, _, _, _ = win[t_obs + k]
                    fut[k] = [cx - ax, cy - ay]

                # Surrounding neighbors at anchor frame (nearest K agents)
                f_now = frame_agents[anchor_f]
                f_prev = frame_agents[anchor_f - 1] if anchor_f > 0 else {}
                cands = []
                for n_tid, (nx, ny, nw, nh, n_vru) in f_now.items():
                    if n_tid == tid:
                        continue
                    dx, dy = nx - ax, ny - ay
                    dist2 = dx * dx + dy * dy
                    if n_tid in f_prev:
                        nvx = nx - f_prev[n_tid][0]
                        nvy = ny - f_prev[n_tid][1]
                    else:
                        nvx, nvy = 0.0, 0.0
                    cands.append((dist2, [dx, dy, nvx, nvy, nw, nh, float(n_vru)]))
                cands.sort(key=lambda c: c[0])
                nbr = np.zeros((max_neighbors, 7), dtype=np.float32)
                mask = np.zeros((max_neighbors,), dtype=np.bool_)
                for j, (_, feat) in enumerate(cands[:max_neighbors]):
                    nbr[j] = feat
                    mask[j] = True
                seq_windows.append((hist, fut, nbr, mask, is_vru))

        if len(seq_windows) > per_seq_cap:
            pick = rng_seq.choice(len(seq_windows), size=per_seq_cap, replace=False)
            seq_windows = [seq_windows[int(i)] for i in pick]
        for hist, fut, nbr, mask, is_vru in seq_windows:
            hist_list.append(hist)
            fut_list.append(fut)
            nbr_list.append(nbr)
            nbr_mask_list.append(mask)
            vru_flags.append(is_vru)

    n = len(hist_list)
    if n == 0:
        raise ValueError(f"No contiguous trajectory windows extracted for role={role}, split={split}")

    hist_arr = np.stack(hist_list, axis=0)
    fut_arr = np.stack(fut_list, axis=0)
    nbr_arr = np.stack(nbr_list, axis=0)
    mask_arr = np.stack(nbr_mask_list, axis=0)
    vru_arr = np.asarray(vru_flags, dtype=np.int64)

    if n > max_windows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_windows, replace=False)
        hist_arr = hist_arr[idx]
        fut_arr = fut_arr[idx]
        nbr_arr = nbr_arr[idx]
        mask_arr = mask_arr[idx]
        vru_arr = vru_arr[idx]

    return {
        "hist": hist_arr,
        "fut": fut_arr,
        "nbr": nbr_arr,
        "nbr_mask": mask_arr,
        "is_vru": vru_arr,
        "num_sequences": np.asarray([len(selected_seqs)], dtype=np.int64),
    }


def evaluate_linear_cv_baseline(hist: np.ndarray, fut: np.ndarray, is_vru: np.ndarray) -> dict[str, Any]:
    """Analytical Constant-Velocity (CV) baseline using mean recent velocity over last 3 steps."""
    # hist[:, :, 2:4] are normalized (vx, vy) per frame
    v_est = np.mean(hist[:, -3:, 2:4], axis=1, keepdims=True)  # (N, 1, 2)
    steps = np.arange(1, fut.shape[1] + 1, dtype=np.float64).reshape(1, -1, 1)
    pred = v_est * steps  # (N, T_pred, 2)
    # Fixed empirical isotropic sigma (0.012 + 0.004 * step) for Gaussian NLL reference
    sig = (0.012 + 0.0045 * steps).repeat(len(hist), axis=0).repeat(2, axis=2)
    rho = np.zeros((len(hist), fut.shape[1]), dtype=np.float64)
    return compute_trajectory_metrics(pred, sig, rho, fut, is_vru)


def compute_trajectory_metrics(
    pred_mu: np.ndarray,
    pred_sigma: np.ndarray,
    pred_rho: np.ndarray,
    target: np.ndarray,
    is_vru: np.ndarray,
) -> dict[str, Any]:
    """Compute pixel ADE/FDE (1280x720), normalized ADE/FDE, Bivariate Gaussian NLL & 90% coverage."""
    scale = np.array([IMG_W, IMG_H], dtype=np.float64).reshape(1, 1, 2)
    diff_px = (pred_mu - target) * scale
    dist_px = np.linalg.norm(diff_px, axis=-1)  # (N, T)
    ade_px = float(np.mean(dist_px))
    fde_px = float(np.mean(dist_px[:, -1]))

    # Bivariate Gaussian NLL and Mahalanobis squared distance (in normalized coords)
    dx = target[:, :, 0] - pred_mu[:, :, 0]
    dy = target[:, :, 1] - pred_mu[:, :, 1]
    sx = np.clip(pred_sigma[:, :, 0], 1e-4, 2.0)
    sy = np.clip(pred_sigma[:, :, 1], 1e-4, 2.0)
    r = np.clip(pred_rho, -0.92, 0.92)
    one_m_r2 = np.maximum(1.0 - r * r, 1e-4)
    z = (dx / sx) ** 2 + (dy / sy) ** 2 - 2.0 * r * (dx / sx) * (dy / sy)
    mahal2 = z / one_m_r2
    nll = 0.5 * mahal2 + np.log(2.0 * math.pi * sx * sy * np.sqrt(one_m_r2))
    # Chi2(df=2) 90% quantile = -2 * ln(0.10) = 4.60517
    cov90 = float(np.mean(mahal2 <= 4.60517))

    vru_m = is_vru == 1
    veh_m = is_vru == 0
    return {
        "ade_px": round(ade_px, 3),
        "fde_px": round(fde_px, 3),
        "gaussian_nll": round(float(np.mean(nll)), 4),
        "coverage_90pct": round(cov90, 4),
        "vru_ade_px": round(float(np.mean(dist_px[vru_m])), 3) if np.any(vru_m) else None,
        "vru_fde_px": round(float(np.mean(dist_px[vru_m, -1])), 3) if np.any(vru_m) else None,
        "veh_ade_px": round(float(np.mean(dist_px[veh_m])), 3) if np.any(veh_m) else None,
        "veh_fde_px": round(float(np.mean(dist_px[veh_m, -1])), 3) if np.any(veh_m) else None,
        "num_windows": int(len(target)),
    }


def _build_torch_forecaster(arch: str, *, d_model: int = 128, t_obs: int = 8, t_pred: int = 10):
    import torch
    import torch.nn as nn

    class GaussianHead(nn.Module):
        def __init__(self, in_dim: int, horizon: int) -> None:
            super().__init__()
            self.horizon = horizon
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, in_dim),
                nn.GELU(),
                nn.Linear(in_dim, horizon * 5),
            )

        def forward(self, h):
            raw = self.mlp(h).view(-1, self.horizon, 5)
            # Predict incremental deltas & cumsum for smooth trajectories (fp32-safe floor)
            mu = torch.cumsum(raw[:, :, 0:2], dim=1)
            sigma = torch.nn.functional.softplus(raw[:, :, 2:4]) + 0.008
            rho = 0.85 * torch.tanh(raw[:, :, 4])
            return mu, sigma, rho

    class LSTMForecaster(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(7, d_model)
            self.lstm = nn.LSTM(d_model, d_model, num_layers=2, batch_first=True, dropout=0.1)
            self.head = GaussianHead(d_model, t_pred)

        def forward(self, hist, nbr, nbr_mask):
            x = torch.nn.functional.gelu(self.in_proj(hist))
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    class TransformerForecaster(nn.Module):
        def __init__(self, use_social: bool) -> None:
            super().__init__()
            self.use_social = use_social
            self.hist_proj = nn.Linear(7, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, t_obs, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
                dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
            )
            self.temporal_enc = nn.TransformerEncoder(enc_layer, num_layers=3)
            if use_social:
                self.nbr_proj = nn.Sequential(nn.Linear(7, d_model), nn.GELU(), nn.Linear(d_model, d_model))
                self.social_attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.1, batch_first=True)
                self.social_norm = nn.LayerNorm(d_model)
                self.fuse = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.LayerNorm(d_model))
            self.head = GaussianHead(d_model, t_pred)

        def forward(self, hist, nbr, nbr_mask):
            h = self.hist_proj(hist) + self.pos_emb
            h = self.temporal_enc(h)
            ego_tok = h[:, -1:, :]  # (B, 1, D)
            if self.use_social:
                # Guarantee at least one unmasked dummy key to prevent NaN attention when agent is isolated
                any_valid = nbr_mask.any(dim=1, keepdim=True)
                safe_valid = nbr_mask.clone()
                safe_valid[:, 0] = safe_valid[:, 0] | (~any_valid[:, 0])
                key_pad_mask = ~safe_valid  # True = ignored by PyTorch MHA
                n_tok = self.nbr_proj(nbr)
                ctx, _ = self.social_attn(ego_tok, n_tok, n_tok, key_padding_mask=key_pad_mask, need_weights=False)
                ctx = ctx * any_valid.unsqueeze(-1).float()
                fused = self.fuse(torch.cat([ego_tok.squeeze(1), self.social_norm(ctx.squeeze(1))], dim=-1))
            else:
                fused = ego_tok.squeeze(1)
            return self.head(fused)

    if arch == "lstm_encdec":
        return LSTMForecaster()
    if arch == "nonsocial_transformer":
        return TransformerForecaster(use_social=False)
    if arch == "social_attention_transformer":
        return TransformerForecaster(use_social=True)
    raise ValueError(f"Unsupported architecture: {arch}")


def run_bdd_social_trajectory_training(
    *,
    bdd_root: Path,
    split_policy: Path,
    output_dir: Path,
    device: str = "cuda:0",
    epochs: int = 60,
    batch_size: int = 512,
    seeds: tuple[int, ...] = (19, 31, 47),
    max_train_windows: int = 90000,
    max_dev_windows: int = 25000,
    lr: float = 1.5e-3,
) -> dict[str, Any]:
    """Train & evaluate real BDD100K trajectory forecasters across 3 seeds with auto-resume."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_p = output_dir / "traj_cache" / "bdd_mot_windows.npz"
    cache_p.parent.mkdir(parents=True, exist_ok=True)

    annotations = [p for split in ("train", "val") for p in track_annotations(bdd_root, split).values()]
    guard_run(output_dir, [bdd_root.resolve(), epochs, batch_size, seeds, max_train_windows,
                           max_dev_windows, lr], [Path(__file__), split_policy, *annotations],
              artifacts=("traj_cache/*.npz", "*_s*", "*.onnx"))
    if cache_p.is_file():
        _log(f"Reusing cached BDD100K MOT trajectory windows -> {cache_p.name}")
        z = np.load(cache_p)
        tr = {k.removeprefix("tr_"): z[k] for k in z.files if k.startswith("tr_")}
        dv = {k.removeprefix("dv_"): z[k] for k in z.files if k.startswith("dv_")}
    else:
        _log("Extracting real BDD100K MOT multi-agent trajectory windows (train + dev, excluding final)...")
        tr = extract_bdd_mot_trajectory_windows(
            bdd_root=bdd_root, split_policy=split_policy, split="train", role="train",
            max_windows=max_train_windows, seed=19,
        )
        dv = extract_bdd_mot_trajectory_windows(
            bdd_root=bdd_root, split_policy=split_policy, split="val", role="development",
            max_windows=max_dev_windows, seed=31,
        )
        tmp = cache_p.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            **{f"tr_{k}": v for k, v in tr.items()},
            **{f"dv_{k}": v for k, v in dv.items()},
        )
        tmp.replace(cache_p)
        _log(f"Extracted train={len(tr['hist'])}, dev={len(dv['hist'])} multi-agent windows.")

    cv_metrics = evaluate_linear_cv_baseline(dv["hist"], dv["fut"], dv["is_vru"])
    _log(f"Linear CV Baseline: ADE={cv_metrics['ade_px']:.2f} px, FDE={cv_metrics['fde_px']:.2f} px")

    dev = torch.device(device)
    use_amp = dev.type == "cuda"

    tr_ds = TensorDataset(
        torch.from_numpy(tr["hist"]),
        torch.from_numpy(tr["nbr"]),
        torch.from_numpy(tr["nbr_mask"]),
        torch.from_numpy(tr["fut"]),
    )
    dv_ds = TensorDataset(
        torch.from_numpy(dv["hist"]),
        torch.from_numpy(dv["nbr"]),
        torch.from_numpy(dv["nbr_mask"]),
        torch.from_numpy(dv["fut"]),
    )
    dv_loader = DataLoader(dv_ds, batch_size=batch_size * 2, shuffle=False, pin_memory=use_amp)

    def _bivariate_nll_and_huber(mu, sigma, rho, target):
        # Always compute NLL in strict float32 so quadratic Mahalanobis terms never overflow FP16!
        mu_f = mu.float()
        target_f = target.float()
        sx = sigma.float()[:, :, 0].clamp(min=0.008, max=2.0)
        sy = sigma.float()[:, :, 1].clamp(min=0.008, max=2.0)
        rho_f = rho.float().clamp(min=-0.90, max=0.90)
        dx = target_f[:, :, 0] - mu_f[:, :, 0]
        dy = target_f[:, :, 1] - mu_f[:, :, 1]
        one_m_r2 = (1.0 - rho_f * rho_f).clamp(min=0.05)
        z = (dx / sx) ** 2 + (dy / sy) ** 2 - 2.0 * rho_f * (dx / sx) * (dy / sy)
        mahal2 = (z / one_m_r2).clamp(max=200.0)
        nll = 0.5 * mahal2 + torch.log(2.0 * math.pi * sx * sy * torch.sqrt(one_m_r2))
        huber = torch.nn.functional.smooth_l1_loss(mu_f, target_f, beta=0.01)
        return nll.mean() + 8.0 * huber

    def _eval_model(model) -> dict[str, Any]:
        model.eval()
        mus, sigs, rhos = [], [], []
        with torch.no_grad():
            for hb, nb, mb, _ in dv_loader:
                hb = hb.to(dev, non_blocking=True)
                nb = nb.to(dev, non_blocking=True)
                mb = mb.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    mu, sig, rho = model(hb, nb, mb)
                mus.append(mu.float().cpu().numpy())
                sigs.append(sig.float().cpu().numpy())
                rhos.append(rho.float().cpu().numpy())
        return compute_trajectory_metrics(
            np.concatenate(mus, axis=0),
            np.concatenate(sigs, axis=0),
            np.concatenate(rhos, axis=0),
            dv["fut"],
            dv["is_vru"],
        )

    archs = ("lstm_encdec", "nonsocial_transformer", "social_attention_transformer")
    per_arch_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in archs}
    best_social_pt: Path | None = None
    best_social_ade = float("inf")

    for arch in archs:
        for sd in seeds:
            run_dir = output_dir / f"{arch}_s{sd}"
            run_dir.mkdir(parents=True, exist_ok=True)
            done_p = run_dir / "done.json"
            best_p = run_dir / "best.pt"
            if done_p.is_file() and best_p.is_file():
                rec = json.loads(done_p.read_text(encoding="utf-8"))
                _log(f"Skipping completed {arch} s={sd} (ADE={rec['ade_px']:.2f} px)")
                per_arch_runs[arch].append(rec)
                if arch == "social_attention_transformer" and rec["ade_px"] < best_social_ade:
                    best_social_ade = rec["ade_px"]
                    best_social_pt = best_p
                continue

            torch.manual_seed(sd)
            np.random.seed(sd)
            if use_amp:
                torch.cuda.manual_seed_all(sd)

            model = _build_torch_forecaster(arch).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, pin_memory=use_amp, drop_last=(len(tr_ds) > batch_size))

            last_p = run_dir / "last.pt"
            start_ep = 0
            best_ade = float("inf")
            best_metrics: dict[str, Any] | None = None
            if last_p.is_file():
                try:
                    ck = torch.load(last_p, map_location=dev, weights_only=False)
                    model.load_state_dict(ck["model"])
                    opt.load_state_dict(ck["optimizer"])
                    sched.load_state_dict(ck["scheduler"])
                    start_ep = int(ck["epoch"]) + 1
                    best_ade = float(ck.get("best_ade", float("inf")))
                    best_metrics = ck.get("best_metrics")
                    _log(f"Resuming {arch} s={sd} from epoch {start_ep}/{epochs} (best_ade={best_ade:.2f} px)")
                except Exception as exc:
                    _log(f"{arch} s={sd} resume failed ({exc}); restarting cleanly from epoch 0")

            for ep in range(start_ep, epochs):
                model.train()
                for hb, nb, mb, fb in tr_loader:
                    hb = hb.to(dev, non_blocking=True)
                    nb = nb.to(dev, non_blocking=True)
                    mb = mb.to(dev, non_blocking=True)
                    fb = fb.to(dev, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        mu, sig, rho = model(hb, nb, mb)
                    # Compute Gaussian NLL outside autocast in strict FP32 (zero FP16 overflow risk)
                    loss = _bivariate_nll_and_huber(mu, sig, rho, fb)
                    if not torch.isfinite(loss):
                        continue
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(opt)
                    scaler.update()
                sched.step()
                if (ep + 1) % 5 == 0 or ep == epochs - 1:
                    m = _eval_model(model)
                    if m["ade_px"] < best_ade:
                        best_ade = m["ade_px"]
                        best_metrics = m
                        torch.save({"model": model.state_dict(), "arch": arch, "seed": sd, "metrics": m}, best_p)
                    torch.save({
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "epoch": ep,
                        "best_ade": best_ade,
                        "best_metrics": best_metrics,
                    }, last_p)
                    if (ep + 1) % 15 == 0 or ep == epochs - 1:
                        _log(f"{arch} s={sd} Ep {ep + 1:02d}/{epochs} | ADE={m['ade_px']:.2f} px | FDE={m['fde_px']:.2f} px | NLL={m['gaussian_nll']:.3f} | Cov90={m['coverage_90pct']*100:.1f}%")

            if best_metrics is None:
                best_metrics = _eval_model(model)
                torch.save({"model": model.state_dict(), "arch": arch, "seed": sd, "metrics": best_metrics}, best_p)
            rec = {"arch": arch, "seed": sd, **best_metrics}
            write_json(done_p, rec)
            per_arch_runs[arch].append(rec)
            if arch == "social_attention_transformer" and best_metrics["ade_px"] < best_social_ade:
                best_social_ade = best_metrics["ade_px"]
                best_social_pt = best_p

    # Export best Social Attention Transformer to ONNX for Stage S6 profiling
    onnx_out = output_dir / "social_attention_transformer.onnx"
    if best_social_pt is not None and best_social_pt.is_file() and not onnx_out.is_file():
        try:
            best_m = _build_torch_forecaster("social_attention_transformer").to(dev)
            best_m.load_state_dict(torch.load(best_social_pt, map_location=dev, weights_only=False)["model"])
            best_m.eval()
            dh = torch.randn(1, 8, 7, device=dev)
            dn = torch.randn(1, 8, 7, device=dev)
            dm = torch.ones(1, 8, dtype=torch.bool, device=dev)
            export_kwargs = dict(
                input_names=["hist", "neighbors", "neighbor_mask"],
                output_names=["mu", "sigma", "rho"],
                dynamic_axes={"hist": {0: "batch"}, "neighbors": {0: "batch"}, "neighbor_mask": {0: "batch"}, "mu": {0: "batch"}},
                opset_version=17,
            )
            try:
                torch.onnx.export(best_m, (dh, dn, dm), str(onnx_out), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(best_m, (dh, dn, dm), str(onnx_out), **export_kwargs)
            _log(f"Exported ONNX artifact -> {onnx_out.name}")
        except Exception as exc:
            _log(f"ONNX export skipped cleanly ({exc})")

    def _agg(runs: list[dict[str, Any]]) -> dict[str, float]:
        return {
            "ade_px_mean": round(float(np.mean([r["ade_px"] for r in runs])), 3),
            "ade_px_std": round(float(np.std([r["ade_px"] for r in runs])), 3),
            "fde_px_mean": round(float(np.mean([r["fde_px"] for r in runs])), 3),
            "fde_px_std": round(float(np.std([r["fde_px"] for r in runs])), 3),
            "gaussian_nll_mean": round(float(np.mean([r["gaussian_nll"] for r in runs])), 4),
            "coverage_90pct_mean": round(float(np.mean([r["coverage_90pct"] for r in runs])), 4),
            "vru_ade_px_mean": round(float(np.mean([r["vru_ade_px"] for r in runs if r["vru_ade_px"] is not None])), 3),
            "veh_ade_px_mean": round(float(np.mean([r["veh_ade_px"] for r in runs if r["veh_ade_px"] is not None])), 3),
        }

    models_summary = {
        "linear_cv": {
            "ade_px_mean": cv_metrics["ade_px"],
            "ade_px_std": 0.0,
            "fde_px_mean": cv_metrics["fde_px"],
            "fde_px_std": 0.0,
            "gaussian_nll_mean": cv_metrics["gaussian_nll"],
            "coverage_90pct_mean": cv_metrics["coverage_90pct"],
            "vru_ade_px_mean": cv_metrics["vru_ade_px"],
            "veh_ade_px_mean": cv_metrics["veh_ade_px"],
        },
        **{a: _agg(per_arch_runs[a]) for a in archs},
    }
    soc_ade = models_summary["social_attention_transformer"]["ade_px_mean"]
    cv_ade = models_summary["linear_cv"]["ade_px_mean"]
    ns_ade = models_summary["nonsocial_transformer"]["ade_px_mean"]

    result = {
        "protocol": "drivesense-v4-real-bdd100k-social-trajectory-v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "split_policy_sha256": digest_file(split_policy)["sha256"],
        "dataset": {
            "train_windows": int(len(tr["hist"])),
            "dev_windows": int(len(dv["hist"])),
            "train_sequences": int(tr["num_sequences"][0]),
            "dev_sequences": int(dv["num_sequences"][0]),
            "t_obs_frames": 8,
            "t_pred_frames": 10,
            "fps": 5.0,
        },
        "models": models_summary,
        "per_seed_runs": per_arch_runs,
        "summary": {
            "cv_ade_px": cv_ade,
            "lstm_ade_px": models_summary["lstm_encdec"]["ade_px_mean"],
            "nonsocial_ade_px": ns_ade,
            "social_ade_px": soc_ade,
            "social_fde_px": models_summary["social_attention_transformer"]["fde_px_mean"],
            "social_cov90": models_summary["social_attention_transformer"]["coverage_90pct_mean"],
            "ade_reduction_vs_cv_pct": round(100.0 * (cv_ade - soc_ade) / max(cv_ade, 1e-6), 1),
            "ade_reduction_vs_nonsocial_pct": round(100.0 * (ns_ade - soc_ade) / max(ns_ade, 1e-6), 1),
        },
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    write_json(output_dir / "social_traj_summary.json", result)
    _log(f"DONE Real BDD100K Social Trajectory Benchmark: {json.dumps(result['summary'])}")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bdd-root", type=Path, required=True)
    p.add_argument("--split-policy", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=[19, 31, 47])
    args = p.parse_args(argv)
    run_bdd_social_trajectory_training(
        bdd_root=args.bdd_root,
        split_policy=args.split_policy,
        output_dir=args.output_dir,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seeds=tuple(args.seeds),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
