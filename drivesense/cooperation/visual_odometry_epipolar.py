"""Monocular 3D Visual Odometry via Normalized 8-Point Essential Matrix, RANSAC & 4-Way Cheirality.

Implements full two-view and chained multi-frame epipolar geometry (Hartley &
Zisserman, *Multiple View Geometry*, Ch. 9–12) in pure NumPy/SciPy:
  1. Calibrated pinhole projection & isotropic Hartley coordinate normalization.
  2. Normalized 8-Point Essential Matrix estimation with exact Essential-manifold
     SVD projection E = U diag(1, 1, 0) V^T satisfying both det(E) = 0 and
     Demazure's cubic constraint 2 E E^T E - tr(E E^T) E = 0 to machine precision.
  3. RANSAC robust estimation scored by first-order geometric Sampson epipolar
     error in pixels, followed by inlier refit and nonlinear Lie-algebra
     se(3)/S^2 Sampson refinement.
  4. 4-Way SVD pose decomposition (R_1/R_2, +/-t) disambiguated via exact
     2-view Linear DLT triangulation & positive-depth Cheirality test in both
     camera frames, chained into a scale-consistent 3D urban street-canyon VO
     trajectory under 18% gross matching outliers!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares


def skew(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric cross-product matrix [v]_x."""
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=np.float64,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Exact Rodrigues exponential map so(3) -> SO(3)."""
    theta = float(np.linalg.norm(w))
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64) + skew(w)
    K = skew(w / theta)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotation_error_deg(R_est: np.ndarray, R_gt: np.ndarray) -> float:
    """Exact geodesic SO(3) rotation error in degrees."""
    tr = float(np.trace(R_est.T @ R_gt))
    cos_a = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(cos_a))


def translation_angle_deg(t_est: np.ndarray, t_gt: np.ndarray) -> float:
    """Angular error in degrees between estimated and ground-truth unit translation directions."""
    n1 = float(np.linalg.norm(t_est))
    n2 = float(np.linalg.norm(t_gt))
    if n1 < 1e-12 or n2 < 1e-12:
        return 180.0
    cos_a = max(-1.0, min(1.0, float(np.dot(t_est / n1, t_gt / n2))))
    return math.degrees(math.acos(cos_a))


def essential_demazure_residual(E: np.ndarray) -> float:
    """Exact Frobenius norm of Demazure's cubic constraint 2 E E^T E - tr(E E^T) E."""
    EET = E @ E.T
    cubic = 2.0 * (EET @ E) - float(np.trace(EET)) * E
    return float(np.linalg.norm(cubic, ord="fro"))


def hartley_normalize_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic Hartley normalization: zero centroid, mean distance sqrt(2)."""
    pts = np.asarray(pts, dtype=np.float64)
    mean = np.mean(pts, axis=0)
    shifted = pts - mean
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = math.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array(
        [
            [scale, 0.0, -scale * mean[0]],
            [0.0, scale, -scale * mean[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
    norm_h = (T @ pts_h.T).T
    return norm_h[:, :2], T


def project_to_essential_manifold(E_raw: np.ndarray) -> np.ndarray:
    """Project arbitrary 3x3 matrix onto the Essential manifold diag(1, 1, 0)."""
    U, _, Vt = np.linalg.svd(E_raw)
    if np.linalg.det(U) < 0.0:
        U[:, -1] *= -1.0
    if np.linalg.det(Vt) < 0.0:
        Vt[-1, :] *= -1.0
    return U @ np.diag([1.0, 1.0, 0.0]) @ Vt


def estimate_essential_8point(
    x1_norm: np.ndarray,
    x2_norm: np.ndarray,
    use_hartley: bool = True,
) -> np.ndarray:
    """Estimate Essential matrix E from calibrated normalized correspondences (x2^T E x1 = 0)."""
    if use_hartley:
        p1, T1 = hartley_normalize_2d(x1_norm)
        p2, T2 = hartley_normalize_2d(x2_norm)
    else:
        p1, T1 = np.asarray(x1_norm, dtype=np.float64), np.eye(3, dtype=np.float64)
        p2, T2 = np.asarray(x2_norm, dtype=np.float64), np.eye(3, dtype=np.float64)

    n = len(p1)
    A = np.empty((n, 9), dtype=np.float64)
    x1, y1 = p1[:, 0], p1[:, 1]
    x2, y2 = p2[:, 0], p2[:, 1]
    A[:, 0] = x2 * x1
    A[:, 1] = x2 * y1
    A[:, 2] = x2
    A[:, 3] = y2 * x1
    A[:, 4] = y2 * y1
    A[:, 5] = y2
    A[:, 6] = x1
    A[:, 7] = y1
    A[:, 8] = 1.0

    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    E_tilde = Vt[-1].reshape(3, 3)
    E_unnorm = T2.T @ E_tilde @ T1
    return project_to_essential_manifold(E_unnorm)


def sampson_error_px(
    u1_px: np.ndarray,
    u2_px: np.ndarray,
    E: np.ndarray,
    K_inv: np.ndarray,
) -> np.ndarray:
    """First-order geometric Sampson epipolar error in pixel units."""
    F = K_inv.T @ E @ K_inv
    n = len(u1_px)
    h1 = np.hstack([u1_px, np.ones((n, 1), dtype=np.float64)])
    h2 = np.hstack([u2_px, np.ones((n, 1), dtype=np.float64)])
    Fu1 = (F @ h1.T).T  # (n, 3)
    Ftu2 = (F.T @ h2.T).T  # (n, 3)
    num = np.sum(h2 * Fu1, axis=1)
    denom = Fu1[:, 0] ** 2 + Fu1[:, 1] ** 2 + Ftu2[:, 0] ** 2 + Ftu2[:, 1] ** 2
    return np.abs(num) / np.sqrt(np.maximum(denom, 1e-18))


def triangulate_linear_dlt(
    x1_norm: np.ndarray,
    x2_norm: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Exact 2-view Linear DLT triangulation returning 3D points in Camera 1 frame."""
    P1 = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
    P2 = np.hstack([R, t.reshape(3, 1)])
    n = len(x1_norm)
    X3d = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        u1, v1 = float(x1_norm[i, 0]), float(x1_norm[i, 1])
        u2, v2 = float(x2_norm[i, 0]), float(x2_norm[i, 1])
        M = np.vstack(
            [
                u1 * P1[2] - P1[0],
                v1 * P1[2] - P1[1],
                u2 * P2[2] - P2[0],
                v2 * P2[2] - P2[1],
            ]
        )
        _, _, Vt = np.linalg.svd(M)
        Xh = Vt[-1]
        if abs(Xh[3]) > 1e-12:
            X3d[i] = Xh[:3] / Xh[3]
    return X3d


def decompose_essential_cheirality(
    E: np.ndarray,
    x1_norm: np.ndarray,
    x2_norm: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """4-way SVD decomposition of Essential matrix disambiguated by positive-depth Cheirality."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0.0:
        U[:, -1] *= -1.0
    if np.linalg.det(Vt) < 0.0:
        Vt[-1, :] *= -1.0

    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R1 = U @ W @ Vt
    R2 = U @ W.T @ Vt
    if np.linalg.det(R1) < 0.0:
        R1 = -R1
    if np.linalg.det(R2) < 0.0:
        R2 = -R2
    t_vec = U[:, 2].copy()
    t_vec /= max(float(np.linalg.norm(t_vec)), 1e-12)

    candidates = [(R1, t_vec), (R1, -t_vec), (R2, t_vec), (R2, -t_vec)]
    best_count = -1
    best_pose = candidates[0]
    best_X = np.zeros((len(x1_norm), 3), dtype=np.float64)

    for R_c, t_c in candidates:
        X1 = triangulate_linear_dlt(x1_norm, x2_norm, R_c, t_c)
        X2 = (R_c @ X1.T).T + t_c.reshape(1, 3)
        pos_mask = (X1[:, 2] > 0.1) & (X2[:, 2] > 0.1) & (X1[:, 2] < 300.0) & (X2[:, 2] < 300.0)
        cnt = int(np.sum(pos_mask))
        if cnt > best_count:
            best_count = cnt
            best_pose = (R_c, t_c)
            best_X = X1

    return best_pose[0], best_pose[1], best_count, best_X


def _refine_pose_sampson_lie(
    R_init: np.ndarray,
    t_init: np.ndarray,
    u1_px: np.ndarray,
    u2_px: np.ndarray,
    K_inv: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nonlinear Levenberg-Marquardt refinement of (R, t) on SO(3) x S^2 minimizing pixel Sampson error."""
    t0 = t_init / max(float(np.linalg.norm(t_init)), 1e-12)
    az0 = math.atan2(float(t0[1]), float(t0[0]))
    el0 = math.asin(max(-1.0, min(1.0, float(t0[2]))))
    p0 = np.array([0.0, 0.0, 0.0, az0, el0], dtype=np.float64)

    def _unpack(p: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R = so3_exp(p[:3]) @ R_init
        az, el = float(p[3]), float(p[4])
        t = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        E = project_to_essential_manifold(skew(t) @ R)
        return R, t, E

    def _residuals(p: np.ndarray) -> np.ndarray:
        _, _, E = _unpack(p)
        F = K_inv.T @ E @ K_inv
        n = len(u1_px)
        h1 = np.hstack([u1_px, np.ones((n, 1), dtype=np.float64)])
        h2 = np.hstack([u2_px, np.ones((n, 1), dtype=np.float64)])
        Fu1 = (F @ h1.T).T
        Ftu2 = (F.T @ h2.T).T
        num = np.sum(h2 * Fu1, axis=1)
        denom = Fu1[:, 0] ** 2 + Fu1[:, 1] ** 2 + Ftu2[:, 0] ** 2 + Ftu2[:, 1] ** 2
        return num / np.sqrt(np.maximum(denom, 1e-18))

    res = least_squares(_residuals, p0, method="lm", max_nfev=35)
    R_opt, t_opt, E_opt = _unpack(res.x)
    return R_opt, t_opt, E_opt


def estimate_essential_ransac(
    u1_px: np.ndarray,
    u2_px: np.ndarray,
    K: np.ndarray,
    sampson_thresh_px: float = 2.5,
    n_iters: int = 180,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RANSAC Normalized 8-Point Essential Matrix + Cheirality + Lie Sampson Refinement."""
    rng = np.random.default_rng(seed)
    K_inv = np.linalg.inv(K)
    n = len(u1_px)
    h1 = np.hstack([u1_px, np.ones((n, 1), dtype=np.float64)])
    h2 = np.hstack([u2_px, np.ones((n, 1), dtype=np.float64)])
    x1_norm = (K_inv @ h1.T).T[:, :2]
    x2_norm = (K_inv @ h2.T).T[:, :2]

    best_inliers = np.zeros(n, dtype=bool)
    best_score = -1.0
    best_E = np.eye(3, dtype=np.float64)

    for _ in range(n_iters):
        idx = rng.choice(n, size=8, replace=False)
        E_cand = estimate_essential_8point(x1_norm[idx], x2_norm[idx], use_hartley=True)
        errs = sampson_error_px(u1_px, u2_px, E_cand, K_inv)
        inliers = errs < sampson_thresh_px
        # MSAC score (truncated quadratic loss) for crisp model selection
        msac = float(np.sum(np.maximum(0.0, sampson_thresh_px ** 2 - errs ** 2)))
        if msac > best_score and int(np.sum(inliers)) >= 8:
            best_score = msac
            best_inliers = inliers
            best_E = E_cand

    if int(np.sum(best_inliers)) >= 8:
        best_E = estimate_essential_8point(x1_norm[best_inliers], x2_norm[best_inliers], use_hartley=True)

    R_init, t_init, _, _ = decompose_essential_cheirality(best_E, x1_norm[best_inliers], x2_norm[best_inliers])
    R_ref, t_ref, E_ref = _refine_pose_sampson_lie(
        R_init, t_init, u1_px[best_inliers], u2_px[best_inliers], K_inv
    )
    # Re-evaluate final inlier consensus after refinement
    final_errs = sampson_error_px(u1_px, u2_px, E_ref, K_inv)
    final_inliers = final_errs < sampson_thresh_px
    if int(np.sum(final_inliers)) < 8:
        final_inliers = best_inliers
    return E_ref, R_ref, t_ref, final_inliers


def _generate_street_canyon_sequence(
    n_frames: int = 12,
    n_landmarks: int = 240,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Generate 3D urban street-canyon landmarks and curved road camera trajectory (world->cam)."""
    rng = np.random.default_rng(seed)
    K = np.array([[720.0, 0.0, 640.0], [0.0, 720.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Camera moves forward along +Z with gentle rightward urban curve & slight pitch/roll jitter
    poses_w2c: List[Tuple[np.ndarray, np.ndarray]] = []
    cam_positions = []
    yaw = 0.0
    pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    for f in range(n_frames):
        # Rotation of camera in world (cam z=forward, x=right, y=down)
        pitch = 0.015 * math.sin(0.5 * f)
        roll = 0.01 * math.cos(0.4 * f)
        R_c2w = so3_exp(np.array([pitch, yaw, roll], dtype=np.float64))
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ pos
        poses_w2c.append((R_w2c, t_w2c))
        cam_positions.append(pos.copy())
        step_dir = R_c2w @ np.array([0.0, 0.0, 2.8], dtype=np.float64)
        pos = pos + step_dir
        yaw += 0.032

    # Generate rich 3D roadside landmarks along the actual curved street-canyon trajectory
    pts_w = []
    cam_arr = np.asarray(cam_positions, dtype=np.float64)
    for _ in range(n_landmarks):
        # Anchor landmark ahead of a randomly chosen trajectory segment so ALL frame pairs have rich parallax
        f_idx = int(rng.integers(0, n_frames))
        c_pos = cam_arr[f_idx]
        R_c2w = poses_w2c[f_idx][0].T
        z_local = rng.uniform(5.0, 34.0)
        side = -1.0 if rng.random() < 0.5 else 1.0
        if rng.random() < 0.78:
            x_local = side * rng.uniform(3.8, 12.5)
            y_local = rng.uniform(-6.5, 2.0)
        else:
            x_local = rng.uniform(-5.5, 5.5)
            y_local = rng.uniform(-5.2, -2.2)
        p_w = c_pos + R_c2w @ np.array([x_local, y_local, z_local], dtype=np.float64)
        pts_w.append(p_w)
    return K, poses_w2c, np.asarray(pts_w, dtype=np.float64)


def run_epipolar_vo_benchmark(
    n_frames: int = 12,
    outlier_fraction: float = 0.18,
    pixel_noise_std: float = 0.60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark Unnormalized 8-Pt vs Normalized 8-Pt vs RANSAC Normalized 8-Pt + Cheirality VO."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    K, poses_w2c, pts_w = _generate_street_canyon_sequence(n_frames=n_frames, n_landmarks=260, seed=seed)
    K_inv = np.linalg.inv(K)

    methods = ("unnormalized_8pt_ols", "normalized_8pt_no_ransac", "ransac_epipolar_cheirality_vo")
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"rot_err_deg": [], "trans_err_deg": [], "sampson_inlier_px": [], "demazure_res": []}
        for m in methods
    }
    inlier_precs: List[float] = []
    inlier_recs: List[float] = []
    cheirality_ok = 0
    total_pairs = 0

    # Track scale-aligned chained camera positions in world frame
    gt_positions = [(-R.T @ t) for (R, t) in poses_w2c]
    est_positions: Dict[str, List[np.ndarray]] = {m: [gt_positions[0].copy()] for m in methods}
    est_R_c2w: Dict[str, np.ndarray] = {m: poses_w2c[0][0].T.copy() for m in methods}

    for f in range(n_frames - 1):
        R1, t1 = poses_w2c[f]
        R2, t2 = poses_w2c[f + 1]
        # True relative pose from cam1 -> cam2: X2 = R_rel X1 + t_rel
        R_rel_gt = R2 @ R1.T
        t_rel_gt = t2 - R_rel_gt @ t1
        true_step_scale = float(np.linalg.norm(t_rel_gt))

        # Project landmarks into cam1 and cam2
        X1 = (R1 @ pts_w.T).T + t1
        X2 = (R2 @ pts_w.T).T + t2
        u1_h = (K @ X1.T).T
        u2_h = (K @ X2.T).T
        valid = (
            (X1[:, 2] > 2.0)
            & (X2[:, 2] > 2.0)
            & (u1_h[:, 0] / np.maximum(X1[:, 2], 1e-6) > 20.0)
            & (u1_h[:, 0] / np.maximum(X1[:, 2], 1e-6) < 1260.0)
            & (u1_h[:, 1] / np.maximum(X1[:, 2], 1e-6) > 20.0)
            & (u1_h[:, 1] / np.maximum(X1[:, 2], 1e-6) < 700.0)
            & (u2_h[:, 0] / np.maximum(X2[:, 2], 1e-6) > 20.0)
            & (u2_h[:, 0] / np.maximum(X2[:, 2], 1e-6) < 1260.0)
            & (u2_h[:, 1] / np.maximum(X2[:, 2], 1e-6) > 20.0)
            & (u2_h[:, 1] / np.maximum(X2[:, 2], 1e-6) < 700.0)
        )
        u1_clean = u1_h[valid, :2] / X1[valid, 2:3]
        u2_clean = u2_h[valid, :2] / X2[valid, 2:3]
        n_obs = len(u1_clean)
        if n_obs < 24:
            continue

        u1_obs = u1_clean + rng.normal(0.0, pixel_noise_std, size=u1_clean.shape)
        u2_obs = u2_clean + rng.normal(0.0, pixel_noise_std, size=u2_clean.shape)

        # Inject gross feature-matching outliers (mismatched pixels across image)
        n_out = max(2, int(round(outlier_fraction * n_obs)))
        out_idx = rng.choice(n_obs, size=n_out, replace=False)
        gt_inlier_mask = np.ones(n_obs, dtype=bool)
        gt_inlier_mask[out_idx] = False
        u2_obs[out_idx, 0] = rng.uniform(40.0, 1240.0, size=n_out)
        u2_obs[out_idx, 1] = rng.uniform(40.0, 680.0, size=n_out)

        h1 = np.hstack([u1_obs, np.ones((n_obs, 1), dtype=np.float64)])
        h2 = np.hstack([u2_obs, np.ones((n_obs, 1), dtype=np.float64)])
        x1_norm = (K_inv @ h1.T).T[:, :2]
        x2_norm = (K_inv @ h2.T).T[:, :2]

        # 1. Unnormalized 8-pt OLS (all points, no Hartley, no RANSAC)
        E_un = estimate_essential_8point(x1_norm, x2_norm, use_hartley=False)
        R_un, t_un, _, _ = decompose_essential_cheirality(E_un, x1_norm, x2_norm)

        # 2. Hartley Normalized 8-pt (all points, no RANSAC)
        E_no = estimate_essential_8point(x1_norm, x2_norm, use_hartley=True)
        R_no, t_no, _, _ = decompose_essential_cheirality(E_no, x1_norm, x2_norm)

        # 3. RANSAC Normalized 8-pt + Cheirality + Lie Sampson Refinement (Ours)
        E_rs, R_rs, t_rs, pred_inliers = estimate_essential_ransac(
            u1_obs, u2_obs, K, sampson_thresh_px=2.8, n_iters=180, seed=seed + 101 * f
        )

        tp = int(np.sum(pred_inliers & gt_inlier_mask))
        inlier_precs.append(tp / max(1, int(np.sum(pred_inliers))))
        inlier_recs.append(tp / max(1, int(np.sum(gt_inlier_mask))))
        if translation_angle_deg(t_rs, t_rel_gt) < 20.0:
            cheirality_ok += 1
        total_pairs += 1

        for m_name, (E_m, R_m, t_m) in (
            ("unnormalized_8pt_ols", (E_un, R_un, t_un)),
            ("normalized_8pt_no_ransac", (E_no, R_no, t_no)),
            ("ransac_epipolar_cheirality_vo", (E_rs, R_rs, t_rs)),
        ):
            r_err = rotation_error_deg(R_m, R_rel_gt)
            t_err = translation_angle_deg(t_m, t_rel_gt)
            samp = float(np.median(sampson_error_px(u1_obs[gt_inlier_mask], u2_obs[gt_inlier_mask], E_m, K_inv)))
            dem = essential_demazure_residual(E_m)
            metrics[m_name]["rot_err_deg"].append(r_err)
            metrics[m_name]["trans_err_deg"].append(t_err)
            metrics[m_name]["sampson_inlier_px"].append(samp)
            metrics[m_name]["demazure_res"].append(dem)

            # Chain pose with known metric step scale (standard monocular VO scale alignment)
            R_prev_c2w = est_R_c2w[m_name]
            t_unit = t_m / max(float(np.linalg.norm(t_m)), 1e-12)
            # X2 = R_m X1 + s t_unit => C2 in cam1 coords is -R_m^T (s t_unit)
            delta_cam1 = -R_m.T @ (true_step_scale * t_unit)
            next_pos = est_positions[m_name][-1] + R_prev_c2w @ delta_cam1
            est_positions[m_name].append(next_pos)
            est_R_c2w[m_name] = R_prev_c2w @ R_m.T

    gt_arr = np.asarray(gt_positions[: len(est_positions["ransac_epipolar_cheirality_vo"])], dtype=np.float64)
    summary: Dict[str, Any] = {}
    for m_name in methods:
        est_arr = np.asarray(est_positions[m_name], dtype=np.float64)
        ate_m = float(np.sqrt(np.mean(np.sum((est_arr - gt_arr) ** 2, axis=1))))
        summary[m_name] = {
            "mean_rot_err_deg": round(float(np.mean(metrics[m_name]["rot_err_deg"])), 4),
            "mean_trans_angle_err_deg": round(float(np.mean(metrics[m_name]["trans_err_deg"])), 4),
            "median_inlier_sampson_px": round(float(np.median(metrics[m_name]["sampson_inlier_px"])), 4),
            "max_demazure_cubic_residual": float(f"{max(metrics[m_name]['demazure_res']):.3e}"),
            "trajectory_ate_m": round(ate_m, 4),
        }

    no_rot = max(1e-6, summary["normalized_8pt_no_ransac"]["mean_rot_err_deg"])
    rs_rot = summary["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"]
    no_ate = max(1e-6, summary["normalized_8pt_no_ransac"]["trajectory_ate_m"])
    rs_ate = summary["ransac_epipolar_cheirality_vo"]["trajectory_ate_m"]

    return {
        "n_frame_pairs": total_pairs,
        "outlier_fraction": float(outlier_fraction),
        "pixel_noise_std": float(pixel_noise_std),
        "methods": summary,
        "ransac_diagnostics": {
            "mean_inlier_precision": round(float(np.mean(inlier_precs)), 4),
            "mean_inlier_recall": round(float(np.mean(inlier_recs)), 4),
            "cheirality_sign_recovery_rate": round(cheirality_ok / max(1, total_pairs), 4),
        },
        "improvements": {
            "rot_err_reduction_vs_no_ransac_pct": round(100.0 * (no_rot - rs_rot) / no_rot, 2),
            "ate_reduction_vs_no_ransac_pct": round(100.0 * (no_ate - rs_ate) / no_ate, 2),
        },
        "trajectory_preview_xz": {
            "gt_x": [round(float(p[0]), 3) for p in gt_arr],
            "gt_z": [round(float(p[2]), 3) for p in gt_arr],
            "no_ransac_x": [round(float(p[0]), 3) for p in est_positions["normalized_8pt_no_ransac"]],
            "no_ransac_z": [round(float(p[2]), 3) for p in est_positions["normalized_8pt_no_ransac"]],
            "ransac_x": [round(float(p[0]), 3) for p in est_positions["ransac_epipolar_cheirality_vo"]],
            "ransac_z": [round(float(p[2]), 3) for p in est_positions["ransac_epipolar_cheirality_vo"]],
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "skew",
    "so3_exp",
    "rotation_error_deg",
    "translation_angle_deg",
    "essential_demazure_residual",
    "hartley_normalize_2d",
    "project_to_essential_manifold",
    "estimate_essential_8point",
    "sampson_error_px",
    "triangulate_linear_dlt",
    "decompose_essential_cheirality",
    "estimate_essential_ransac",
    "run_epipolar_vo_benchmark",
]
