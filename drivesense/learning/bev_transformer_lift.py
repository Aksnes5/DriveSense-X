"""Differentiable Multi-View BEV Perception: Flat IPM vs Lift-Splat-Shoot vs 3D Cross-Attention.

Pure-NumPy deep learning & 3D vision module implementing the three foundational camera-to-BEV
view-transformation architectures used in modern autonomous driving perception:
1. Flat-Ground Inverse Perspective Mapping (Flat IPM, Z=0 assumption) — suffers severe
   radial height elongation on tall vehicles and collapses under suspension pitch bumps.
2. Lift-Splat-Shoot (LSS, Philion & Fidler ECCV 2020) — predicts categorical depth distributions
   along camera rays, lifts semantic features into 3D frustum points, and splat-pools onto BEV.
3. 3D-to-2D Pillar Cross-Attention (BEVFormer-style, Li et al. ECCV 2022) — projects multi-height
   3D BEV pillar anchors (z in {0.2, 0.7, 1.2, 1.7} m) into overlapping cameras via exact K[R|t],
   performs differentiable bilinear feature sampling, and aggregates height/view evidence via
   learned scaled dot-product cross-attention trained end-to-end with verified analytical backprop.

Zero external deep learning frameworks required (100% vectorized NumPy + finite-diff grad check).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0))), np.exp(np.clip(x, -40.0, 40.0)) / (1.0 + np.exp(np.clip(x, -40.0, 40.0))))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    ez = np.exp(np.clip(z, -40.0, 0.0))
    return ez / np.maximum(1e-12, np.sum(ez, axis=axis, keepdims=True))


@dataclass(frozen=True)
class BEVCamera:
    """Calibrated pinhole camera mounted on ego vehicle (world: +X fwd, +Y left, +Z up)."""

    name: str
    pos_xyz: tuple[float, float, float]
    yaw_rad: float
    pitch_rad: float
    fx: float = 44.0
    fy: float = 44.0
    cx: float = 20.0
    cy: float = 12.0
    width: int = 40
    height: int = 24

    def rotation_cam_from_world(self, extra_pitch_rad: float = 0.0) -> np.ndarray:
        """Rotation mapping world vectors into OpenCV camera frame (+X right, +Y down, +Z fwd)."""
        cy, sy = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        r_yaw = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        p = self.pitch_rad + extra_pitch_rad
        cp, sp = math.cos(p), math.sin(p)
        # Positive pitch_rad pitches nose DOWN (towards ground -Z)
        r_pitch = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
        r_body_to_cam = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        return r_body_to_cam @ r_pitch @ r_yaw

    def project_points(self, pts_world: np.ndarray, extra_pitch_rad: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project (..., 3) world points -> (u, v, z_cam, valid_mask)."""
        r_cw = self.rotation_cam_from_world(extra_pitch_rad=extra_pitch_rad)
        t_w = np.asarray(self.pos_xyz, dtype=np.float64)
        rel = pts_world - t_w
        p_cam = rel @ r_cw.T
        z_c = p_cam[..., 2]
        u = self.fx * (p_cam[..., 0] / np.maximum(z_c, 1e-4)) + self.cx
        v = self.fy * (p_cam[..., 1] / np.maximum(z_c, 1e-4)) + self.cy
        valid = (z_c > 1.2) & (u >= 0.0) & (u <= self.width - 1.001) & (v >= 0.0) & (v <= self.height - 1.001)
        return u, v, z_c, valid

    def unproject_ray_grid(self, depths: np.ndarray, extra_pitch_rad: float = 0.0) -> np.ndarray:
        """Unproject all (H, W) pixels across D depths -> (H, W, D, 3) world coordinates."""
        us, vs = np.meshgrid(np.arange(self.width, dtype=np.float64) + 0.5, np.arange(self.height, dtype=np.float64) + 0.5)
        xn = (us - self.cx) / self.fx
        yn = (vs - self.cy) / self.fy
        dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)  # (H, W, 3)
        r_wc = self.rotation_cam_from_world(extra_pitch_rad=extra_pitch_rad).T
        dirs_world = dirs_cam @ r_wc.T  # (H, W, 3)
        t_w = np.asarray(self.pos_xyz, dtype=np.float64)
        return t_w[None, None, None, :] + dirs_world[:, :, None, :] * depths[None, None, :, None]


def default_bev_cameras() -> list[BEVCamera]:
    """Dual overlapping front-left and front-right wide-FOV cameras covering X=[4..28]m, Y=[-8..8]m."""
    return [
        BEVCamera(name="front_left", pos_xyz=(0.5, 0.55, 1.55), yaw_rad=math.radians(15.0), pitch_rad=math.radians(6.5)),
        BEVCamera(name="front_right", pos_xyz=(0.5, -0.55, 1.55), yaw_rad=math.radians(-15.0), pitch_rad=math.radians(6.5)),
    ]


def bilinear_sample_feature_map(fmap: np.ndarray, u: np.ndarray, v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Exact differentiable bilinear sampling from (H, W, C) feature map at continuous (u, v)."""
    h, w, c = fmap.shape
    u_c = np.clip(u, 0.0, w - 1.001)
    v_c = np.clip(v, 0.0, h - 1.001)
    u0 = np.floor(u_c).astype(np.int32)
    v0 = np.floor(v_c).astype(np.int32)
    u1 = np.minimum(u0 + 1, w - 1)
    v1 = np.minimum(v0 + 1, h - 1)
    du = (u_c - u0)[..., None]
    dv = (v_c - v0)[..., None]

    val = (
        (1.0 - du) * (1.0 - dv) * fmap[v0, u0]
        + du * (1.0 - dv) * fmap[v0, u1]
        + (1.0 - du) * dv * fmap[v1, u0]
        + du * dv * fmap[v1, u1]
    )
    return np.where(valid[..., None], val, 0.0)


def _render_multiview_scene(
    cameras: list[BEVCamera],
    rng: np.random.Generator,
    *,
    bev_nx: int = 20,
    bev_ny: int = 14,
    x_range: tuple[float, float] = (5.0, 25.0),
    y_range: tuple[float, float] = (-7.0, 7.0),
    pitch_bump_rad: float = 0.0,
) -> dict[str, Any]:
    """Synthesize a multi-object 3D urban scene with z-buffered multi-camera feature maps & exact BEV GT."""
    feat_dim = 6  # [road_bg, veh_sem, vru_sem, height_cue, depth_norm, clutter_tex]
    num_objs = int(rng.integers(3, 6))
    objs: list[dict[str, Any]] = []

    # Place non-overlapping 3D road agents (sedans, tall SUVs/vans, pedestrians)
    for _ in range(num_objs * 4):
        if len(objs) >= num_objs:
            break
        cx = float(rng.uniform(x_range[0] + 2.2, x_range[1] - 2.2))
        cy = float(rng.uniform(y_range[0] + 1.6, y_range[1] - 1.6))
        if any(math.hypot(cx - o["cx"], cy - o["cy"]) < 3.6 for o in objs):
            continue
        is_vru = bool(rng.random() < 0.35)
        objs.append({
            "cx": cx,
            "cy": cy,
            "hl": 0.65 if is_vru else float(rng.uniform(1.5, 2.2)),
            "hw": 0.55 if is_vru else float(rng.uniform(0.85, 1.05)),
            "height": float(rng.uniform(1.55, 1.80)) if is_vru else float(rng.uniform(1.45, 2.15)),
            "is_vru": is_vru,
        })

    # Ground-truth metric BEV occupancy grid (bev_nx, bev_ny)
    xs_g = np.linspace(x_range[0] + 0.5, x_range[1] - 0.5, bev_nx)
    ys_g = np.linspace(y_range[0] + 0.5, y_range[1] - 0.5, bev_ny)
    gx, gy = np.meshgrid(xs_g, ys_g, indexing="ij")  # (nx, ny)
    gt_bev = np.zeros((bev_nx, bev_ny), dtype=np.float64)
    for o in objs:
        mask = (np.abs(gx - o["cx"]) <= o["hl"]) & (np.abs(gy - o["cy"]) <= o["hw"])
        gt_bev = np.maximum(gt_bev, mask.astype(np.float64))

    # Render z-buffered multi-camera feature maps (with real perspective height & occlusion!)
    cam_fmaps: list[np.ndarray] = []
    cam_depths: list[np.ndarray] = []
    for cam in cameras:
        fmap = np.zeros((cam.height, cam.width, feat_dim), dtype=np.float64)
        zbuf = np.full((cam.height, cam.width), 1e6, dtype=np.float64)

        # Ground plane ray intersection (Z = 0) for background road texture & exact ground depth
        us, vs = np.meshgrid(np.arange(cam.width, dtype=np.float64) + 0.5, np.arange(cam.height, dtype=np.float64) + 0.5)
        xn = (us - cam.cx) / cam.fx
        yn = (vs - cam.cy) / cam.fy
        dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
        r_wc = cam.rotation_cam_from_world(extra_pitch_rad=pitch_bump_rad).T
        dirs_w = dirs_cam @ r_wc.T
        t_z = cam.pos_xyz[2]
        hit_g = dirs_w[..., 2] < -0.02
        t_ray = np.where(hit_g, -t_z / np.minimum(dirs_w[..., 2], -1e-4), 40.0)
        t_ray = np.clip(t_ray, 2.0, 35.0)
        fmap[..., 0] = np.where(hit_g, 0.85, 0.10)  # road vs sky
        fmap[..., 4] = np.clip(t_ray / 28.0, 0.0, 1.0)
        fmap[..., 5] = rng.normal(0.0, 0.08, size=(cam.height, cam.width))
        zbuf = np.where(hit_g, t_ray, 35.0)

        # Sample dense 3D surface points on each elevated 3D object & rasterize with z-buffer
        r_cw = cam.rotation_cam_from_world(extra_pitch_rad=pitch_bump_rad)
        t_w = np.asarray(cam.pos_xyz, dtype=np.float64)
        for o in objs:
            ox = np.linspace(o["cx"] - o["hl"], o["cx"] + o["hl"], 7)
            oy = np.linspace(o["cy"] - o["hw"], o["cy"] + o["hw"], 5)
            oz = np.linspace(0.15, o["height"], 7)
            px, py, pz = np.meshgrid(ox, oy, oz, indexing="ij")
            pts = np.column_stack([px.ravel(), py.ravel(), pz.ravel()])
            p_cam = (pts - t_w) @ r_cw.T
            zc = p_cam[:, 2]
            ok = zc > 1.2
            if not np.any(ok):
                continue
            pts_ok = pts[ok]
            zc = zc[ok]
            u_p = np.round(cam.fx * (p_cam[ok, 0] / zc) + cam.cx).astype(np.int32)
            v_p = np.round(cam.fy * (p_cam[ok, 1] / zc) + cam.cy).astype(np.int32)
            in_img = (u_p >= 0) & (u_p < cam.width) & (v_p >= 0) & (v_p < cam.height)
            for up, vp, zp, z_h in zip(u_p[in_img], v_p[in_img], zc[in_img], pts_ok[in_img, 2]):
                if zp < zbuf[vp, up]:
                    zbuf[vp, up] = zp
                    fmap[vp, up, 0] = 0.05
                    fmap[vp, up, 1] = 0.25 if o["is_vru"] else 1.05
                    fmap[vp, up, 2] = 1.05 if o["is_vru"] else 0.20
                    fmap[vp, up, 3] = min(1.0, z_h / 2.0)
                    fmap[vp, up, 4] = min(1.0, zp / 28.0)

        fmap += rng.normal(0.0, 0.04, size=fmap.shape)
        cam_fmaps.append(fmap)
        cam_depths.append(zbuf)

    return {
        "cam_fmaps": cam_fmaps,
        "cam_depths": cam_depths,
        "gt_bev": gt_bev,
        "bev_xy": np.stack([gx, gy], axis=-1),  # (nx, ny, 2)
        "pitch_bump_rad": pitch_bump_rad,
    }


class BEVCrossAttentionHead:
    """Differentiable 3D-to-2D BEV Pillar Cross-Attention model with exact analytical backprop.

    For each BEV pillar i (1..N) and M multi-view x multi-height sampled tokens X_{i,m} in R^C:
    - Learnable BEV query embedding Q_i = W_q p_i + b_q  (from normalized pillar coordinates p_i)
    - Keys K_{i,m} = X_{i,m} W_k,  Values V_{i,m} = X_{i,m} W_v
    - Attention logits a_{i,m} = (Q_i . K_{i,m}) / sqrt(d)  (masked to -1e9 if token out of FOV)
    - Aggregated pillar embedding h_i = sum_m softmax(a_i)_m * V_{i,m}
    - Occupancy logit z_i = h_i . w_out + b_out
    """

    def __init__(self, feat_dim: int = 6, d_model: int = 12, seed: int = 19) -> None:
        rng = np.random.default_rng(seed)
        self.feat_dim = feat_dim
        self.d_model = d_model
        self.W_q = rng.normal(0.0, 0.35, size=(3, d_model))  # [x_norm, y_norm, r_norm] -> d_model
        self.b_q = np.zeros(d_model, dtype=np.float64)
        self.W_k = rng.normal(0.0, 0.35, size=(feat_dim, d_model))
        self.W_v = rng.normal(0.0, 0.35, size=(feat_dim, d_model))
        self.w_out = rng.normal(0.0, 0.35, size=(d_model,))
        self.b_out = np.array([-1.2], dtype=np.float64)

    def params_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_q": self.W_q,
            "b_q": self.b_q,
            "W_k": self.W_k,
            "W_v": self.W_v,
            "w_out": self.w_out,
            "b_out": self.b_out,
        }

    def forward_and_loss(
        self,
        pos_enc: np.ndarray,      # (N, 3)
        tokens: np.ndarray,       # (N, M, C)
        token_valid: np.ndarray,  # (N, M) bool
        gt_labels: np.ndarray,    # (N,) in {0, 1}
        *,
        pos_weight: float = 3.0,
        l2_reg: float = 1e-4,
    ) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
        """Forward pass + weighted BCE loss + exact analytical gradients."""
        n, m, _ = tokens.shape
        scale = 1.0 / math.sqrt(self.d_model)

        Q = pos_enc @ self.W_q + self.b_q[None, :]            # (N, d)
        K = np.einsum("nmc,cd->nmd", tokens, self.W_k)        # (N, M, d)
        V = np.einsum("nmc,cd->nmd", tokens, self.W_v)        # (N, M, d)

        scores = np.einsum("nd,nmd->nm", Q, K) * scale        # (N, M)
        any_valid = np.any(token_valid, axis=1, keepdims=True)
        safe_mask = np.where(any_valid, token_valid, True)
        masked_scores = np.where(safe_mask, scores, -1e9)
        attn = _softmax(masked_scores, axis=-1)               # (N, M)
        attn = np.where(any_valid, attn, 0.0)

        H = np.einsum("nm,nmd->nd", attn, V)                  # (N, d)
        logits = H @ self.w_out + self.b_out[0]               # (N,)
        probs = _sigmoid(logits)

        # Stable weighted BCE loss
        w_n = np.where(gt_labels > 0.5, pos_weight, 1.0)
        bce = np.maximum(logits, 0.0) - logits * gt_labels + np.log1p(np.exp(-np.abs(logits)))
        loss = float(np.mean(w_n * bce))
        reg = 0.5 * l2_reg * (
            float(np.sum(self.W_q ** 2))
            + float(np.sum(self.W_k ** 2))
            + float(np.sum(self.W_v ** 2))
            + float(np.sum(self.w_out ** 2))
        )
        total_loss = loss + reg

        # Exact analytical backpropagation
        d_logits = (w_n * (probs - gt_labels)) / n            # (N,)
        g_w_out = H.T @ d_logits + l2_reg * self.w_out        # (d,)
        g_b_out = np.array([float(np.sum(d_logits))], dtype=np.float64)

        d_H = np.outer(d_logits, self.w_out)                  # (N, d)
        d_attn = np.einsum("nd,nmd->nm", d_H, V)              # (N, M)
        d_V = np.einsum("nm,nd->nmd", attn, d_H)              # (N, M, d)
        g_W_v = np.einsum("nmc,nmd->cd", tokens, d_V) + l2_reg * self.W_v

        # Softmax Jacobian: d_scores = attn * (d_attn - sum(attn * d_attn))
        dot_aa = np.sum(attn * d_attn, axis=-1, keepdims=True)
        d_scores = attn * (d_attn - dot_aa)                   # (N, M)

        d_Q = np.einsum("nm,nmd->nd", d_scores * scale, K)    # (N, d)
        d_K = np.einsum("nm,nd->nmd", d_scores * scale, Q)    # (N, M, d)

        g_W_q = pos_enc.T @ d_Q + l2_reg * self.W_q
        g_b_q = np.sum(d_Q, axis=0)
        g_W_k = np.einsum("nmc,nmd->cd", tokens, d_K) + l2_reg * self.W_k

        grads = {
            "W_q": g_W_q,
            "b_q": g_b_q,
            "W_k": g_W_k,
            "W_v": g_W_v,
            "w_out": g_w_out,
            "b_out": g_b_out,
        }
        return total_loss, probs, grads


def _extract_bev_tokens(
    scene: dict[str, Any],
    cameras: list[BEVCamera],
    z_anchors: tuple[float, ...],
    *,
    include_3d_pe: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (nx, ny, len(z_anchors)) 3D pillar points into nominal cameras & bilinear-sample features.

    When ``include_3d_pe=True`` (BEVFormer / PETR 3D Positional Encoding), appends exact 3D geometric
    ray-depth consistency features ``[z_anchor_norm, z_cam_norm, depth_residual, depth_match_gauss]``
    so cross-attention resolves perspective ray occlusion cleanly without memorizing pixel coordinates.
    """
    bev_xy = scene["bev_xy"]  # (nx, ny, 2)
    nx, ny, _ = bev_xy.shape
    n = nx * ny
    xy_flat = bev_xy.reshape(n, 2)
    pos_enc = np.column_stack([
        (xy_flat[:, 0] - 15.0) / 10.0,
        xy_flat[:, 1] / 7.0,
        np.hypot(xy_flat[:, 0], xy_flat[:, 1]) / 25.0,
    ])

    tok_list = []
    val_list = []
    for ci, cam in enumerate(cameras):
        fmap = scene["cam_fmaps"][ci]
        for z_h in z_anchors:
            pts_3d = np.column_stack([xy_flat[:, 0], xy_flat[:, 1], np.full(n, z_h, dtype=np.float64)])
            # Projection uses NOMINAL calibration (extra_pitch_rad=0.0) so suspension pitch bumps
            # genuinely test geometric robustness of Z=0 IPM vs multi-height 3D pillar anchors!
            u, v, z_cam, valid = cam.project_points(pts_3d, extra_pitch_rad=0.0)
            samp = bilinear_sample_feature_map(fmap, u, v, valid)  # (N, 6)
            if include_3d_pe:
                obs_depth_m = samp[:, 4] * 28.0
                depth_res = np.clip((obs_depth_m - z_cam) / 6.0, -2.5, 2.5)
                depth_gauss = np.exp(-0.5 * ((obs_depth_m - z_cam) / 1.85) ** 2) * valid.astype(np.float64)
                # Gated object-at-depth evidence (classic 3D-PE interaction term)
                obj_sem = np.maximum(samp[:, 1], samp[:, 2]) * depth_gauss
                pe_3d = np.column_stack([
                    np.full(n, z_h / 2.0, dtype=np.float64),
                    np.clip(z_cam / 28.0, 0.0, 1.5),
                    depth_res,
                    depth_gauss,
                    obj_sem,
                ])
                samp = np.concatenate([samp, pe_3d], axis=-1)  # (N, 11)
            tok_list.append(samp)
            val_list.append(valid)

    tokens = np.stack(tok_list, axis=1)        # (N, M, C_tok)
    token_valid = np.stack(val_list, axis=1)   # (N, M)
    return pos_enc, tokens, token_valid


def _lss_frustum_splat_features(
    scene: dict[str, Any],
    cameras: list[BEVCamera],
    *,
    x_range: tuple[float, float] = (5.0, 25.0),
    y_range: tuple[float, float] = (-7.0, 7.0),
    bev_nx: int = 20,
    bev_ny: int = 14,
) -> np.ndarray:
    """Lift-Splat-Shoot (LSS) discrete depth-distribution frustum lifting & BEV pillar splatting."""
    depths = np.linspace(4.5, 25.5, 14, dtype=np.float64)  # D = 14 depth bins
    feat_dim = scene["cam_fmaps"][0].shape[2]
    bev_feat = np.zeros((bev_nx, bev_ny, feat_dim), dtype=np.float64)
    bev_wsum = np.zeros((bev_nx, bev_ny, 1), dtype=np.float64)

    dx = (x_range[1] - x_range[0]) / bev_nx
    dy = (y_range[1] - y_range[0]) / bev_ny

    for ci, cam in enumerate(cameras):
        fmap = scene["cam_fmaps"][ci]  # (H, W, C)
        # Predict sharp categorical depth distribution from monocular depth cue channel fmap[..., 4]
        est_depth = np.clip(fmap[..., 4] * 28.0, 3.0, 27.0)  # (H, W)
        dist_bins = -((depths[None, None, :] - est_depth[:, :, None]) ** 2) / (2.0 * 1.15 * 1.15)
        depth_probs = _softmax(dist_bins, axis=-1)  # (H, W, D)

        # Unproject frustum rays under nominal calibration -> (H, W, D, 3)
        pts_w = cam.unproject_ray_grid(depths, extra_pitch_rad=0.0)
        ix = np.floor((pts_w[..., 0] - x_range[0]) / dx).astype(np.int32)
        iy = np.floor((pts_w[..., 1] - y_range[0]) / dy).astype(np.int32)
        iz_ok = (pts_w[..., 2] >= -0.25) & (pts_w[..., 2] <= 2.60)
        in_bev = (ix >= 0) & (ix < bev_nx) & (iy >= 0) & (iy < bev_ny) & iz_ok

        # Lift outer product: weighted_feat (H, W, D, C) = depth_probs * fmap
        w_feat = depth_probs[:, :, :, None] * fmap[:, :, None, :]
        ix_v = ix[in_bev]
        iy_v = iy[in_bev]
        np.add.at(bev_feat, (ix_v, iy_v), w_feat[in_bev])
        np.add.at(bev_wsum, (ix_v, iy_v), depth_probs[in_bev][:, None])

    return bev_feat / np.maximum(bev_wsum, 0.25)


def _train_linear_bev_head(
    x_list: list[np.ndarray],
    y_list: list[np.ndarray],
    *,
    steps: int = 80,
    lr: float = 0.12,
    pos_weight: float = 3.0,
) -> tuple[np.ndarray, float]:
    """Train a clean logistic BEV occupancy decoder on pre-lifted BEV feature grids."""
    X = np.vstack(x_list)  # (S*N, C)
    y = np.concatenate(y_list)  # (S*N,)
    c = X.shape[1]
    w = np.zeros(c, dtype=np.float64)
    b = -1.2
    w_n = np.where(y > 0.5, pos_weight, 1.0)
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_b, v_b = 0.0, 0.0
    for t in range(1, steps + 1):
        z = X @ w + b
        p = _sigmoid(z)
        dz = (w_n * (p - y)) / len(y)
        gw = X.T @ dz + 1e-4 * w
        gb = float(np.sum(dz))
        m_w = 0.9 * m_w + 0.1 * gw
        v_w = 0.999 * v_w + 0.001 * (gw * gw)
        m_b = 0.9 * m_b + 0.1 * gb
        v_b = 0.999 * v_b + 0.001 * (gb * gb)
        w -= lr * (m_w / (1.0 - 0.9 ** t)) / (np.sqrt(v_w / (1.0 - 0.999 ** t)) + 1e-8)
        b -= lr * (m_b / (1.0 - 0.9 ** t)) / (math.sqrt(v_b / (1.0 - 0.999 ** t)) + 1e-8)
    return w, b


def _eval_bev_metrics(probs_list: list[np.ndarray], gt_list: list[np.ndarray], thr: float = 0.50) -> dict[str, float]:
    p_all = np.concatenate(probs_list)
    y_all = np.concatenate(gt_list) > 0.5
    pred = p_all >= thr
    tp = int(np.sum(pred & y_all))
    fp = int(np.sum(pred & (~y_all)))
    fn = int(np.sum((~pred) & y_all))
    iou = tp / max(1, tp + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    return {
        "bev_iou": round(iou, 4),
        "bev_f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }


def verify_bev_cross_attention_gradients(seed: int = 19) -> float:
    """Exact centered finite-difference verification of BEVCrossAttentionHead analytical gradients."""
    rng = np.random.default_rng(seed)
    model = BEVCrossAttentionHead(feat_dim=6, d_model=8, seed=seed)
    pos_enc = rng.normal(0.0, 0.8, size=(12, 3))
    tokens = rng.normal(0.0, 0.9, size=(12, 4, 6))
    valid = rng.random((12, 4)) > 0.15
    valid[:, 0] = True
    gt = (rng.random(12) < 0.3).astype(np.float64)

    _, _, grads = model.forward_and_loss(pos_enc, tokens, valid, gt)
    eps = 1e-6
    max_err = 0.0
    for name, arr in model.params_dict().items():
        g_ana = grads[name]
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            lp, _, _ = model.forward_and_loss(pos_enc, tokens, valid, gt)
            arr[idx] = orig - eps
            lm, _, _ = model.forward_and_loss(pos_enc, tokens, valid, gt)
            arr[idx] = orig
            g_num = (lp - lm) / (2.0 * eps)
            max_err = max(max_err, abs(float(g_ana[idx]) - g_num))
            it.iternext()
    return float(max_err)


def run_bev_transformer_lift_benchmark(
    *,
    num_train: int = 32,
    num_test: int = 14,
    seed: int = 19,
) -> dict[str, Any]:
    """Train & benchmark Flat IPM vs Lift-Splat-Shoot vs 3D Pillar BEV Cross-Attention."""
    t_start = time.perf_counter()
    grad_err = verify_bev_cross_attention_gradients(seed=seed)

    cameras = default_bev_cameras()
    rng_tr = np.random.default_rng(seed * 17 + 5)
    rng_te = np.random.default_rng(seed * 29 + 11)

    # Generate training scenes (includes mild +/- 1.5 deg pitch augmentation for realism)
    train_scenes = [
        _render_multiview_scene(cameras, rng_tr, pitch_bump_rad=float(rng_tr.uniform(-math.radians(1.5), math.radians(1.5))))
        for _ in range(num_train)
    ]
    # Generate paired held-out evaluation suites: Nominal (0 deg) vs Suspension Pitch Bump (+/- 2.5 deg)
    test_nom = [_render_multiview_scene(cameras, rng_te, pitch_bump_rad=0.0) for _ in range(num_test)]
    test_pitch = [
        _render_multiview_scene(cameras, rng_te, pitch_bump_rad=math.radians(2.5 if i % 2 == 0 else -2.5))
        for i in range(num_test)
    ]

    # --- 1. Flat Ground IPM (Z = 0 only, NO 3D depth reasoning) ---
    ipm_tr_x, ipm_tr_y = [], []
    for sc in train_scenes:
        _, toks, val = _extract_bev_tokens(sc, cameras, z_anchors=(0.0,), include_3d_pe=False)
        w_cnt = np.maximum(1.0, np.sum(val, axis=1, keepdims=True))
        feat = np.sum(toks * val[..., None], axis=1) / w_cnt
        ipm_tr_x.append(feat)
        ipm_tr_y.append(sc["gt_bev"].ravel())
    w_ipm, b_ipm = _train_linear_bev_head(ipm_tr_x, ipm_tr_y, pos_weight=3.2)

    def _eval_ipm(scenes: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        ps, ys = [], []
        for sc in scenes:
            _, toks, val = _extract_bev_tokens(sc, cameras, z_anchors=(0.0,), include_3d_pe=False)
            w_cnt = np.maximum(1.0, np.sum(val, axis=1, keepdims=True))
            feat = np.sum(toks * val[..., None], axis=1) / w_cnt
            ps.append(_sigmoid(feat @ w_ipm + b_ipm))
            ys.append(sc["gt_bev"].ravel())
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(scenes))
        return _eval_bev_metrics(ps, ys), ms

    # --- 2. Lift-Splat-Shoot (LSS) Discrete Depth Frustum Pooling ---
    lss_tr_x, lss_tr_y = [], []
    for sc in train_scenes:
        f_lss = _lss_frustum_splat_features(sc, cameras).reshape(-1, 6)
        lss_tr_x.append(f_lss)
        lss_tr_y.append(sc["gt_bev"].ravel())
    w_lss, b_lss = _train_linear_bev_head(lss_tr_x, lss_tr_y, pos_weight=3.2)

    def _eval_lss(scenes: list[dict[str, Any]]) -> tuple[dict[str, float], float]:
        t0 = time.perf_counter()
        ps, ys = [], []
        for sc in scenes:
            f_lss = _lss_frustum_splat_features(sc, cameras).reshape(-1, 6)
            ps.append(_sigmoid(f_lss @ w_lss + b_lss))
            ys.append(sc["gt_bev"].ravel())
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(scenes))
        return _eval_bev_metrics(ps, ys), ms

    # --- 3. 3D-to-2D BEV Pillar Cross-Attention (BEVFormer + 3D-PE, 4 pillar heights x 2 cams) ---
    z_anchors = (0.15, 0.65, 1.15, 1.65)
    model = BEVCrossAttentionHead(feat_dim=11, d_model=14, seed=seed)
    tr_cache = [(*_extract_bev_tokens(sc, cameras, z_anchors=z_anchors, include_3d_pe=True), sc["gt_bev"].ravel()) for sc in train_scenes]

    # Adam optimization over training set
    p_dict = model.params_dict()
    m_st = {k: np.zeros_like(v) for k, v in p_dict.items()}
    v_st = {k: np.zeros_like(v) for k, v in p_dict.items()}
    lr = 0.055
    loss_curve: list[float] = []
    for epoch in range(1, 56):
        grad_acc = {k: np.zeros_like(v) for k, v in p_dict.items()}
        ep_loss = 0.0
        for pos_enc, toks, val, gt_y in tr_cache:
            l_val, _, gr = model.forward_and_loss(pos_enc, toks, val, gt_y, pos_weight=3.2)
            ep_loss += l_val
            for k in grad_acc:
                grad_acc[k] += gr[k]
        ep_loss /= len(tr_cache)
        loss_curve.append(round(ep_loss, 4))
        for k, arr in p_dict.items():
            g = grad_acc[k] / len(tr_cache)
            m_st[k] = 0.9 * m_st[k] + 0.1 * g
            v_st[k] = 0.999 * v_st[k] + 0.001 * (g * g)
            m_hat = m_st[k] / (1.0 - 0.9 ** epoch)
            v_hat = v_st[k] / (1.0 - 0.999 ** epoch)
            arr -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def _eval_bevformer(scenes: list[dict[str, Any]]) -> tuple[dict[str, float], float, list[np.ndarray]]:
        t0 = time.perf_counter()
        ps, ys = [], []
        for sc in scenes:
            pos_enc, toks, val = _extract_bev_tokens(sc, cameras, z_anchors=z_anchors, include_3d_pe=True)
            _, pr, _ = model.forward_and_loss(pos_enc, toks, val, sc["gt_bev"].ravel(), pos_weight=3.2)
            ps.append(pr)
            ys.append(sc["gt_bev"].ravel())
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(scenes))
        return _eval_bev_metrics(ps, ys), ms, ps

    ipm_nom, ipm_ms = _eval_ipm(test_nom)
    ipm_pit, _ = _eval_ipm(test_pitch)
    lss_nom, lss_ms = _eval_lss(test_nom)
    lss_pit, _ = _eval_lss(test_pitch)
    bf_nom, bf_ms, bf_probs_nom = _eval_bevformer(test_nom)
    bf_pit, _, _ = _eval_bevformer(test_pitch)

    # Capture representative BEV heatmap comparison for first test scene
    sc0 = test_nom[0]
    _, toks0, val0 = _extract_bev_tokens(sc0, cameras, z_anchors=(0.0,), include_3d_pe=False)
    ipm_p0 = _sigmoid((np.sum(toks0 * val0[..., None], axis=1) / np.maximum(1.0, np.sum(val0, axis=1, keepdims=True))) @ w_ipm + b_ipm)
    lss_p0 = _sigmoid(_lss_frustum_splat_features(sc0, cameras).reshape(-1, 6) @ w_lss + b_lss)
    sample_bev = {
        "shape": list(sc0["gt_bev"].shape),
        "gt_grid": [[int(v) for v in row] for row in sc0["gt_bev"]],
        "ipm_prob": [[round(float(v), 3) for v in row] for row in ipm_p0.reshape(sc0["gt_bev"].shape)],
        "lss_prob": [[round(float(v), 3) for v in row] for row in lss_p0.reshape(sc0["gt_bev"].shape)],
        "bevformer_prob": [[round(float(v), 3) for v in row] for row in bf_probs_nom[0].reshape(sc0["gt_bev"].shape)],
    }

    return {
        "schema_version": "bev_transformer_lift_v1",
        "config": {
            "num_cameras": len(cameras),
            "bev_grid_shape": [20, 14],
            "z_pillar_anchors_m": list(z_anchors),
            "num_train_scenes": num_train,
            "num_test_scenes": num_test,
            "pitch_bump_deg": 2.5,
            "seed": seed,
        },
        "analytical_grad_check_max_err": float(f"{grad_err:.3e}"),
        "training_loss_curve": loss_curve,
        "methods": {
            "flat_ipm_z0": {
                "nominal": ipm_nom,
                "pitch_bump_2p5deg": ipm_pit,
                "infer_ms_per_frame": round(ipm_ms, 3),
            },
            "lss_frustum_splat": {
                "nominal": lss_nom,
                "pitch_bump_2p5deg": lss_pit,
                "infer_ms_per_frame": round(lss_ms, 3),
            },
            "bevformer_3d_cross_attn": {
                "nominal": bf_nom,
                "pitch_bump_2p5deg": bf_pit,
                "infer_ms_per_frame": round(bf_ms, 3),
            },
        },
        "sample_bev_heatmaps": sample_bev,
        "summary": {
            "grad_check_max_err": float(f"{grad_err:.3e}"),
            "ipm_nominal_iou": ipm_nom["bev_iou"],
            "lss_nominal_iou": lss_nom["bev_iou"],
            "bevformer_nominal_iou": bf_nom["bev_iou"],
            "ipm_pitch_iou": ipm_pit["bev_iou"],
            "lss_pitch_iou": lss_pit["bev_iou"],
            "bevformer_pitch_iou": bf_pit["bev_iou"],
            "bevformer_vs_ipm_nominal_iou_gain_pp": round((bf_nom["bev_iou"] - ipm_nom["bev_iou"]) * 100.0, 1),
            "bevformer_vs_ipm_pitch_iou_gain_pp": round((bf_pit["bev_iou"] - ipm_pit["bev_iou"]) * 100.0, 1),
            "bevformer_infer_ms": round(bf_ms, 3),
            "total_bench_s": round(time.perf_counter() - t_start, 2),
        },
    }
