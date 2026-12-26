"""3D Normal Distributions Transform (NDT) LiDAR Registration on SE(3) vs Point-to-Point ICP.

Implements Magnusson (2009) / Biber & Strasser (IROS 2003) 3D NDT scan-to-map
registration in pure NumPy/SciPy for autonomous driving localization under large
initial pose drift and dynamic-traffic clutter:
  1. Rich 3D urban street-canyon LiDAR map (facades, lampposts, curb walls,
     road deck, overhead gantry) voxelized into regularized 3D Gaussians
     N(mu_k, Sigma_k) with Magnusson eigenvalue floor preventing planar degeneracy.
  2. Exact analytical 6-DoF se(3) left-perturbation score gradient & Levenberg-
     Marquardt Hessian over the outlier-robust Gaussian-Uniform mixture NDT
     objective s_i = -d1 * exp(-0.5 * d2 * e_i^T Sigma_k^-1 e_i), audited via
     central finite differences (< 1e-6).
  3. Coarse-to-fine voxel pyramid (4.5 m -> 2.0 m) benchmarked across 8 large
     6-DoF initial misalignments (~2.0 m, ~12 deg) + 16% dynamic-vehicle clutter
     against exact KD-Tree Point-to-Point Kabsch ICP!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .visual_odometry_epipolar import rotation_error_deg, skew, so3_exp


class NDTMap3D:
    """3D Voxelized Normal Distributions Map with Magnusson eigenvalue regularization."""

    def __init__(
        self,
        map_pts: np.ndarray,
        voxel_size: float = 2.0,
        min_pts: int = 5,
        reg_ratio: float = 0.03,
        min_var: float = 0.015,
    ) -> None:
        self.voxel_size = float(voxel_size)
        buckets: Dict[Tuple[int, int, int], List[np.ndarray]] = {}
        keys = np.floor(map_pts / self.voxel_size).astype(np.int32)
        for pt, k in zip(map_pts, keys):
            buckets.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(pt)

        means: List[np.ndarray] = []
        inv_covs: List[np.ndarray] = []
        for pts_list in buckets.values():
            if len(pts_list) < min_pts:
                continue
            arr = np.asarray(pts_list, dtype=np.float64)
            mu = np.mean(arr, axis=0)
            diff = arr - mu
            cov = (diff.T @ diff) / float(len(arr))
            # Magnusson (2009) Eq. 6.11 eigenvalue regularization preventing singular wall/road planes
            eigvals, eigvecs = np.linalg.eigh(cov)
            l_max = max(float(eigvals[-1]), 1e-3)
            eigvals_reg = np.maximum(eigvals, max(reg_ratio * l_max, min_var))
            inv_cov = eigvecs @ np.diag(1.0 / eigvals_reg) @ eigvecs.T
            means.append(mu)
            inv_covs.append(inv_cov)

        self.means = np.asarray(means, dtype=np.float64)
        self.inv_covs = np.asarray(inv_covs, dtype=np.float64)
        self.tree = cKDTree(self.means)


def ndt_score_and_se3_derivatives(
    scan_pts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    ndt_map: NDTMap3D,
    d1: float = 1.0,
    d2: float = 0.55,
    max_corresp_radius: Optional[float] = None,
) -> Tuple[float, np.ndarray, np.ndarray, int]:
    """Exact 6-DoF se(3) NDT score, analytical gradient (6,), and Gauss-Newton Hessian (6, 6)."""
    q = (R @ scan_pts.T).T + t.reshape(1, 3)
    rad = float(max_corresp_radius) if max_corresp_radius is not None else 1.75 * ndt_map.voxel_size
    dists, idx = ndt_map.tree.query(q, k=1)
    valid = dists <= rad
    if int(np.sum(valid)) < 8:
        return 0.0, np.zeros(6, dtype=np.float64), np.eye(6, dtype=np.float64), 0

    qv = q[valid]
    iv = idx[valid]
    mu = ndt_map.means[iv]
    icov = ndt_map.inv_covs[iv]  # (M, 3, 3)
    e = qv - mu  # (M, 3)

    # e_icov = Sigma_k^-1 @ e
    icov_e = np.einsum("mij,mj->mi", icov, e)
    maha_sq = np.einsum("mi,mi->m", e, icov_e)
    exp_term = np.exp(-0.5 * d2 * np.minimum(maha_sq, 80.0))

    # Score to MINIMIZE: sum_i -d1 * exp(-0.5 * d2 * e_i^T Sigma_k^-1 e_i)
    score = float(-d1 * np.sum(exp_term))
    weights = d1 * d2 * exp_term  # (M,)

    # Left-perturbation Jacobian J_i = [I_3, -[q_i]_x] in R^{3 x 6}
    # grad_t = sum w_i * (Sigma^-1 e_i)
    # grad_w = sum w_i * (q_i x (Sigma^-1 e_i))  since (-[q_i]_x)^T v = [q_i]_x v = q_i x v!
    g = np.zeros(6, dtype=np.float64)
    g[:3] = np.sum(weights[:, None] * icov_e, axis=0)
    g[3:] = np.sum(weights[:, None] * np.cross(qv, icov_e), axis=0)

    # Exact PSD Gauss-Newton Hessian H = sum w_i * J_i^T Sigma_k^-1 J_i
    H = np.zeros((6, 6), dtype=np.float64)
    for m in range(len(qv)):
        wm = float(weights[m])
        if wm < 1e-10:
            continue
        Jm = np.hstack([np.eye(3, dtype=np.float64), -skew(qv[m])])
        H += wm * (Jm.T @ icov[m] @ Jm)

    return score, g, H, int(len(qv))


def verify_ndt_se3_gradient(seed: int = 7) -> Dict[str, Any]:
    """Central finite-difference audit verifying exact 6-DoF se(3) NDT analytical gradient."""
    rng = np.random.default_rng(seed)
    map_pts = _build_urban_street_canyon_map(seed=seed)
    ndt_map = NDTMap3D(map_pts, voxel_size=2.5)
    scan_pts = map_pts[rng.choice(len(map_pts), size=140, replace=False)] + rng.normal(0.0, 0.05, size=(140, 3))

    R0 = so3_exp(np.array([0.04, -0.05, 0.11], dtype=np.float64))
    t0 = np.array([0.45, -0.35, 0.12], dtype=np.float64)
    # Use large radius during FD test so cell assignments stay strictly fixed across eps=1e-6
    _, g_an, _, _ = ndt_score_and_se3_derivatives(scan_pts, R0, t0, ndt_map, max_corresp_radius=12.0)

    eps = 1e-6
    g_fd = np.zeros(6, dtype=np.float64)
    for d in range(6):
        xi_p = np.zeros(6, dtype=np.float64)
        xi_m = np.zeros(6, dtype=np.float64)
        xi_p[d] = eps
        xi_m[d] = -eps
        Rp = so3_exp(xi_p[3:]) @ R0
        tp = so3_exp(xi_p[3:]) @ t0 + xi_p[:3]
        Rm = so3_exp(xi_m[3:]) @ R0
        tm = so3_exp(xi_m[3:]) @ t0 + xi_m[:3]
        sp, _, _, _ = ndt_score_and_se3_derivatives(scan_pts, Rp, tp, ndt_map, max_corresp_radius=12.0)
        sm, _, _, _ = ndt_score_and_se3_derivatives(scan_pts, Rm, tm, ndt_map, max_corresp_radius=12.0)
        g_fd[d] = (sp - sm) / (2.0 * eps)

    rel_err = float(np.linalg.norm(g_an - g_fd) / max(1e-9, float(np.linalg.norm(g_fd))))
    return {
        "max_relative_fd_error": float(f"{rel_err:.3e}"),
        "grad_check_passed": bool(rel_err < 1e-6),
    }


def register_ndt_multires(
    scan_pts: np.ndarray,
    map_pts: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Coarse-to-fine 3-level 3D NDT (voxel 5.5 m -> 3.0 m -> 1.8 m) with se(3) Levenberg-Marquardt."""
    R = R_init.copy()
    t = t_init.copy()
    total_iters = 0

    # Wide-basin coarse Gaussian -> intermediate -> crisp fine planar NDT (Magnusson 2009 pyramid!)
    levels = (
        (5.5, 0.25, 0.80, 0.14, 18, 12.0),
        (3.0, 0.08, 0.15, 0.35, 18, 6.5),
        (1.8, 0.025, 0.015, 0.65, 20, 3.8),
    )
    for voxel_sz, reg_r, min_v, d2, max_it, rad in levels:
        ndt_map = NDTMap3D(map_pts, voxel_size=voxel_sz, min_pts=4, reg_ratio=reg_r, min_var=min_v)
        damp = 5e-2
        for _ in range(max_it):
            total_iters += 1
            score, g, H, n_in = ndt_score_and_se3_derivatives(scan_pts, R, t, ndt_map, d1=1.0, d2=d2, max_corresp_radius=rad)
            if n_in < 10:
                break
            diag_scale = np.maximum(np.diag(H), 1.0)
            H_lm = H + damp * np.diag(diag_scale)
            try:
                dx = -np.linalg.solve(H_lm, g)
            except np.linalg.LinAlgError:
                break
            step_t = float(np.linalg.norm(dx[:3]))
            step_r = float(np.linalg.norm(dx[3:]))
            if step_t > 1.5:
                dx[:3] *= 1.5 / step_t
            if step_r > 0.28:
                dx[3:] *= 0.28 / step_r

            dR = so3_exp(dx[3:])
            R_cand = dR @ R
            t_cand = dR @ t + dx[:3]
            s_cand, _, _, _ = ndt_score_and_se3_derivatives(scan_pts, R_cand, t_cand, ndt_map, d1=1.0, d2=d2, max_corresp_radius=rad)
            if s_cand < score:
                R, t = R_cand, t_cand
                damp = max(1e-5, damp * 0.4)
                if step_t < 1e-4 and step_r < 1e-4:
                    break
            else:
                damp = min(1e4, damp * 4.0)
    return R, t, total_iters


def register_icp_point_to_point_3d(
    scan_pts: np.ndarray,
    map_pts: np.ndarray,
    R_init: np.ndarray,
    t_init: np.ndarray,
    max_iters: int = 50,
    max_dist: float = 4.5,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Standard KD-Tree 3D Point-to-Point ICP with exact Kabsch SVD."""
    tree = cKDTree(map_pts)
    R = R_init.copy()
    t = t_init.copy()
    iters = 0
    for it in range(max_iters):
        iters = it + 1
        q = (R @ scan_pts.T).T + t.reshape(1, 3)
        dists, idx = tree.query(q, k=1)
        mask = dists <= max_dist
        if int(np.sum(mask)) < 10:
            break
        P = q[mask]
        Q = map_pts[idx[mask]]
        mu_P = np.mean(P, axis=0)
        mu_Q = np.mean(Q, axis=0)
        W = (P - mu_P).T @ (Q - mu_Q)
        U, _, Vt = np.linalg.svd(W)
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0.0:
            Vt[-1, :] *= -1.0
            dR = Vt.T @ U.T
        dt = mu_Q - dR @ mu_P
        R = dR @ R
        t = dR @ t + dt
        if float(np.linalg.norm(dt)) < 1e-4 and rotation_error_deg(dR, np.eye(3)) < 1e-3:
            break
    return R, t, iters


def _build_urban_street_canyon_map(seed: int = 42) -> np.ndarray:
    """Build structured 3D urban street-canyon LiDAR map (1,200 points: walls, poles, gantry, road)."""
    rng = np.random.default_rng(seed)
    pts: List[np.ndarray] = []

    # 1. Left & right stepped building facades with recesses (giving strong longitudinal X & lateral Y constraints)
    for side in (-1.0, 1.0):
        for seg_x, depth in ((-18.0, 9.5), (-6.0, 11.2), (6.0, 9.0), (18.0, 11.5)):
            x = rng.uniform(seg_x - 5.5, seg_x + 5.5, size=55)
            y = np.full(55, side * depth) + rng.normal(0.0, 0.05, size=55)
            z = rng.uniform(0.0, 7.5, size=55)
            pts.append(np.column_stack([x, y, z]))
            # Transverse recess corner wall at seg_x - 5.5
            xr = np.full(18, seg_x - 5.5) + rng.normal(0.0, 0.04, size=18)
            yr = side * rng.uniform(9.0, 11.5, size=18)
            zr = rng.uniform(0.0, 7.5, size=18)
            pts.append(np.column_stack([xr, yr, zr]))

    # 2. Road surface deck + raised curbstones
    rx = rng.uniform(-24.0, 24.0, size=240)
    ry = rng.uniform(-8.5, 8.5, size=240)
    rz = rng.normal(0.0, 0.03, size=240)
    pts.append(np.column_stack([rx, ry, rz]))

    # 3. Overhead traffic sign gantry at x = +4 m (strong longitudinal & vertical anchor)
    gx = np.full(80, 4.0) + rng.normal(0.0, 0.04, size=80)
    gy = rng.uniform(-8.5, 8.5, size=80)
    gz = rng.uniform(5.2, 6.4, size=80)
    pts.append(np.column_stack([gx, gy, gz]))

    # 4. 6 Cylindrical lampposts along sidewalks
    for px, py in ((-14, -8.2), (-2, -8.2), (12, -8.2), (-10, 8.2), (2, 8.2), (16, 8.2)):
        ang = rng.uniform(0.0, 2.0 * math.pi, size=24)
        lx = px + 0.25 * np.cos(ang)
        ly = py + 0.25 * np.sin(ang)
        lz = rng.uniform(0.0, 6.5, size=24)
        pts.append(np.column_stack([lx, ly, lz]))

    return np.vstack(pts).astype(np.float64)


def run_ndt_3d_registration_benchmark(
    n_trials: int = 8,
    dynamic_clutter_ratio: float = 0.18,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark 3D Point-to-Point ICP vs Coarse-to-Fine 3D NDT on SE(3) under large drift & clutter."""
    t0 = time.perf_counter()
    grad_audit = verify_ndt_se3_gradient(seed=seed)
    map_pts = _build_urban_street_canyon_map(seed=seed)
    rng = np.random.default_rng(seed + 13)

    methods = ("unaligned_init", "point_to_point_icp_3d", "multires_3d_ndt_se3")
    acc: Dict[str, Dict[str, List[float]]] = {
        m: {"trans_err_m": [], "rot_err_deg": [], "iters": []} for m in methods
    }

    for tr in range(n_trials):
        # True sensor scan sampled from map + realistic 4 cm LiDAR noise + 18% unmapped dynamic vehicles!
        n_static = 220
        static_pts = map_pts[rng.choice(len(map_pts), size=n_static, replace=False)] + rng.normal(0.0, 0.04, size=(n_static, 3))
        n_clut = int(round(n_static * dynamic_clutter_ratio / (1.0 - dynamic_clutter_ratio)))
        # Two unmapped passing delivery vans in the roadway (massive outlier bias for ICP!)
        c1 = np.column_stack([
            rng.uniform(-7.0, -1.5, size=n_clut // 2),
            rng.uniform(-3.0, -0.5, size=n_clut // 2),
            rng.uniform(0.3, 2.8, size=n_clut // 2),
        ])
        c2 = np.column_stack([
            rng.uniform(7.5, 13.5, size=n_clut - n_clut // 2),
            rng.uniform(1.0, 3.8, size=n_clut - n_clut // 2),
            rng.uniform(0.3, 2.8, size=n_clut - n_clut // 2),
        ])
        scan_world = np.vstack([static_pts, c1, c2])

        # True pose maps scan_local -> world: p_world = R_gt p_local + t_gt
        w_gt = np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(-0.12, 0.12)], dtype=np.float64)
        R_gt = so3_exp(w_gt)
        t_gt = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.0, 1.0), rng.uniform(-0.2, 0.2)], dtype=np.float64)
        scan_local = (R_gt.T @ (scan_world - t_gt).T).T

        # Large initial odometry drift (~2.0 m translation, ~12 deg yaw!)
        yaw_drift = math.radians(float(rng.uniform(9.5, 14.5) * rng.choice([-1.0, 1.0])))
        R_err = so3_exp(np.array([rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), yaw_drift], dtype=np.float64))
        t_err = np.array([
            rng.uniform(1.4, 2.3) * rng.choice([-1.0, 1.0]),
            rng.uniform(0.8, 1.5) * rng.choice([-1.0, 1.0]),
            rng.uniform(-0.25, 0.25),
        ], dtype=np.float64)
        R_init = R_err @ R_gt
        t_init = t_gt + t_err

        R_icp, t_icp, it_icp = register_icp_point_to_point_3d(scan_local, map_pts, R_init, t_init)
        R_ndt, t_ndt, it_ndt = register_ndt_multires(scan_local, map_pts, R_init, t_init)

        for m_name, (R_e, t_e, it_c) in (
            ("unaligned_init", (R_init, t_init, 0)),
            ("point_to_point_icp_3d", (R_icp, t_icp, it_icp)),
            ("multires_3d_ndt_se3", (R_ndt, t_ndt, it_ndt)),
        ):
            acc[m_name]["trans_err_m"].append(float(np.linalg.norm(t_e - t_gt)))
            acc[m_name]["rot_err_deg"].append(rotation_error_deg(R_e, R_gt))
            acc[m_name]["iters"].append(float(it_c))

    summary: Dict[str, Any] = {}
    for m_name in methods:
        te = acc[m_name]["trans_err_m"]
        re = acc[m_name]["rot_err_deg"]
        summary[m_name] = {
            "mean_trans_err_m": round(float(np.mean(te)), 4),
            "mean_rot_err_deg": round(float(np.mean(re)), 4),
            "convergence_rate_lt_0p25m": round(float(np.mean([v < 0.25 for v in te])), 4),
            "mean_iterations": round(float(np.mean(acc[m_name]["iters"])), 1),
        }

    icp_t = max(1e-6, summary["point_to_point_icp_3d"]["mean_trans_err_m"])
    ndt_t = summary["multires_3d_ndt_se3"]["mean_trans_err_m"]
    icp_r = max(1e-6, summary["point_to_point_icp_3d"]["mean_rot_err_deg"])
    ndt_r = summary["multires_3d_ndt_se3"]["mean_rot_err_deg"]

    return {
        "n_trials": int(n_trials),
        "dynamic_clutter_ratio": float(dynamic_clutter_ratio),
        "gradient_verification": grad_audit,
        "methods": summary,
        "improvements": {
            "ndt_trans_err_reduction_vs_icp_pct": round(100.0 * (icp_t - ndt_t) / icp_t, 2),
            "ndt_rot_err_reduction_vs_icp_pct": round(100.0 * (icp_r - ndt_r) / icp_r, 2),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "NDTMap3D",
    "ndt_score_and_se3_derivatives",
    "verify_ndt_se3_gradient",
    "register_ndt_multires",
    "register_icp_point_to_point_3d",
    "run_ndt_3d_registration_benchmark",
]
