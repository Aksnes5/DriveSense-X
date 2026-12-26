"""Manifold SE(2) Factor-Graph Pose-Landmark Optimizer for Multi-RSU Extrinsic Calibration.

Simultaneously optimizes a network of roadside unit (RSU) poses ``T_i in SE(2)`` and
shared dynamic/static road-user landmark positions ``L_j in R^2`` via Levenberg-Marquardt
on the SE(2) Lie group with exact analytical Jacobians and Huber robust M-estimation:

    min_{T_1..T_M, L_1..L_K}
        sum_{(i,j)} rho_Huber( || R(theta_i) z_{ij} + t_i - L_j ||^2_{Sigma_{ij}^{-1}} )
      + sum_{(i,k)} rho_Huber( || log_SE2( T_{ik,meas}^{-1} T_i^{-1} T_k ) ||^2_{Omega_{ik}} )
      + sum_i       || log_SE2( T_{i,prior}^{-1} T_i ) ||^2_{Omega_{i,prior}}

Key properties:
  - Gauge anchoring on Ego/Reference frame (T_0 = I) eliminates null-space drift
  - Exact analytical 2x3 and 2x2 Jacobians on the SE(2) tangent space (no finite differences)
  - Adaptive Levenberg-Marquardt damping guarantees monotonic cost decrease
  - Huber IRLS reweighting rejects cross-sensor false associations / outliers automatically
  - Recovers posterior marginal pose covariance via inverse Gauss-Newton Hessian (Cramer-Rao)
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, hypot, radians, sin, sqrt
from typing import Any

import numpy as np

from .calibration_online import estimate_se2_irls, estimate_se2_kabsch
from .extrinsics import SE2Pose


def _wrap_angle(theta: float) -> float:
    return float((theta + np.pi) % (2.0 * np.pi) - np.pi)


def se2_compose(a: SE2Pose, b: SE2Pose) -> SE2Pose:
    """Group composition ``a (+) b`` on SE(2)."""
    c, s = cos(a.yaw), sin(a.yaw)
    return SE2Pose(
        x=a.x + c * b.x - s * b.y,
        y=a.y + s * b.x + c * b.y,
        yaw=_wrap_angle(a.yaw + b.yaw),
    )


def se2_inverse(a: SE2Pose) -> SE2Pose:
    """Group inverse ``a^{-1}`` on SE(2)."""
    c, s = cos(a.yaw), sin(a.yaw)
    return SE2Pose(
        x=-(c * a.x + s * a.y),
        y=-(-s * a.x + c * a.y),
        yaw=_wrap_angle(-a.yaw),
    )


def se2_between(a: SE2Pose, b: SE2Pose) -> SE2Pose:
    """Relative SE(2) transform ``a^{-1} b``."""
    return se2_compose(se2_inverse(a), b)


def se2_boxplus(pose: SE2Pose, delta: np.ndarray) -> SE2Pose:
    """Retraction on SE(2): updates translation directly and yaw on SO(2)."""
    return SE2Pose(
        x=pose.x + float(delta[0]),
        y=pose.y + float(delta[1]),
        yaw=_wrap_angle(pose.yaw + float(delta[2])),
    )


def se2_boxminus(a: SE2Pose, b: SE2Pose) -> np.ndarray:
    """Local chart residual ``a (-) b`` in R^3."""
    return np.array([a.x - b.x, a.y - b.y, _wrap_angle(a.yaw - b.yaw)], dtype=np.float64)


def _robust_weight_and_cost(norm_res: float, delta: float, kernel: str = "dcs") -> tuple[float, float]:
    """Robust M-estimator weight & cost (Huber or redescending Cauchy / DCS)."""
    r2 = norm_res * norm_res
    if kernel == "huber":
        if norm_res <= delta or norm_res <= 1e-12:
            return 1.0, 0.5 * r2
        return float(delta / norm_res), float(delta * (norm_res - 0.5 * delta))
    # Default: Dynamic Covariance Scaling (DCS, Agarwal et al. ICRA 2013) / Cauchy-like redescending
    phi = delta * delta
    if r2 <= phi:
        return 1.0, 0.5 * r2
    s = (2.0 * phi) / (phi + r2)
    return float(s * s), float(0.5 * phi * (1.0 + 2.0 * np.log(0.5 * (1.0 + r2 / phi))))


@dataclass(frozen=True)
class ObservationFactor:
    """Sensor ``pose_id`` observes road landmark ``landmark_id`` at local ``(zx, zy)``."""

    pose_id: int
    landmark_id: int
    z_local: tuple[float, float]
    sigma_m: float = 0.25


@dataclass(frozen=True)
class RelativePoseFactor:
    """Odometry / loop-closure constraint between two poses ``i -> j``."""

    pose_i: int
    pose_j: int
    rel_pose: SE2Pose
    sigma_xy_m: float = 0.35
    sigma_yaw_rad: float = 0.03


@dataclass(frozen=True)
class PriorPoseFactor:
    """Weak GPS/mounting prior on pose ``pose_id``."""

    pose_id: int
    prior_pose: SE2Pose
    sigma_xy_m: float = 2.0
    sigma_yaw_rad: float = 0.12


class SE2FactorGraphOptimizer:
    """Levenberg-Marquardt nonlinear least-squares SE(2) Pose-Landmark Factor Graph."""

    def __init__(
        self,
        *,
        huber_delta: float = 2.5,
        robust_kernel: str = "dcs",
        max_iterations: int = 40,
        init_lambda: float = 1e-3,
        tol: float = 1e-7,
    ):
        self.huber_delta = float(huber_delta)
        self.robust_kernel = str(robust_kernel)
        self.max_iterations = int(max_iterations)
        self.init_lambda = float(init_lambda)
        self.tol = float(tol)

    def optimize(
        self,
        initial_poses: dict[int, SE2Pose],
        initial_landmarks: dict[int, tuple[float, float]],
        obs_factors: list[ObservationFactor],
        *,
        rel_factors: list[RelativePoseFactor] = (),
        prior_factors: list[PriorPoseFactor] = (),
        fixed_pose_ids: tuple[int, ...] = (0,),
    ) -> dict[str, Any]:
        """Jointly optimize free SE(2) poses and 2D landmarks via damped Gauss-Newton / LM."""
        fixed_set = set(fixed_pose_ids)
        free_poses = sorted(pid for pid in initial_poses if pid not in fixed_set)
        free_lms = sorted(initial_landmarks.keys())

        pose_idx = {pid: 3 * k for k, pid in enumerate(free_poses)}
        lm_base = 3 * len(free_poses)
        lm_idx = {lid: lm_base + 2 * k for k, lid in enumerate(free_lms)}
        n_dim = lm_base + 2 * len(free_lms)

        poses = {pid: initial_poses[pid] for pid in initial_poses}
        lms = {lid: np.array(initial_landmarks[lid], dtype=np.float64) for lid in initial_landmarks}

        def _evaluate(cur_poses: dict[int, SE2Pose], cur_lms: dict[int, np.ndarray], build_system: bool):
            h_mat = np.zeros((n_dim, n_dim), dtype=np.float64) if build_system else None
            g_vec = np.zeros(n_dim, dtype=np.float64) if build_system else None
            total_cost = 0.0
            inliers = 0

            # 1. Pose-to-Landmark observation factors: r = R(th_i) z + t_i - L_j
            for f in obs_factors:
                p = cur_poses[f.pose_id]
                lm = cur_lms[f.landmark_id]
                c, s = cos(p.yaw), sin(p.yaw)
                zx, zy = float(f.z_local[0]), float(f.z_local[1])
                rzx = c * zx - s * zy
                rzy = s * zx + c * zy
                pred = np.array([p.x + rzx, p.y + rzy], dtype=np.float64)
                inv_sig = 1.0 / max(float(f.sigma_m), 1e-6)
                r = (pred - lm) * inv_sig
                nr = float(np.linalg.norm(r))
                w, c_val = _robust_weight_and_cost(nr, self.huber_delta, self.robust_kernel)
                total_cost += c_val
                if nr <= self.huber_delta:
                    inliers += 1

                if build_system:
                    # Analytical Jacobians:
                    #   dr / d(tx, ty, th) = inv_sig * [[1, 0, -rzy], [0, 1, rzx]]
                    #   dr / d(Lx, Ly)     = -inv_sig * I_2
                    jp = inv_sig * np.array([[1.0, 0.0, -rzy], [0.0, 1.0, rzx]], dtype=np.float64)
                    jl = -inv_sig * np.eye(2, dtype=np.float64)
                    pi = pose_idx.get(f.pose_id)
                    li = lm_idx.get(f.landmark_id)
                    if pi is not None:
                        h_mat[pi:pi + 3, pi:pi + 3] += w * (jp.T @ jp)
                        g_vec[pi:pi + 3] += w * (jp.T @ r)
                    if li is not None:
                        h_mat[li:li + 2, li:li + 2] += w * (jl.T @ jl)
                        g_vec[li:li + 2] += w * (jl.T @ r)
                    if pi is not None and li is not None:
                        cross = w * (jp.T @ jl)
                        h_mat[pi:pi + 3, li:li + 2] += cross
                        h_mat[li:li + 2, pi:pi + 3] += cross.T

            # 2. Relative SE(2) pose-to-pose factors:
            #    r_xy = R_i^T (t_j - t_i) - t_meas,  r_th = wrap(th_j - th_i - th_meas)
            for f in rel_factors:
                pi_pose = cur_poses[f.pose_i]
                pj_pose = cur_poses[f.pose_j]
                ci, si = cos(pi_pose.yaw), sin(pi_pose.yaw)
                dx = pj_pose.x - pi_pose.x
                dy = pj_pose.y - pi_pose.y
                # R_i^T * [dx, dy]
                rx_loc = ci * dx + si * dy
                ry_loc = -si * dx + ci * dy
                raw_r = np.array([
                    rx_loc - f.rel_pose.x,
                    ry_loc - f.rel_pose.y,
                    _wrap_angle(pj_pose.yaw - pi_pose.yaw - f.rel_pose.yaw),
                ], dtype=np.float64)
                inv_s = np.array([1.0 / max(f.sigma_xy_m, 1e-6), 1.0 / max(f.sigma_xy_m, 1e-6), 1.0 / max(f.sigma_yaw_rad, 1e-6)])
                r = raw_r * inv_s
                nr = float(np.linalg.norm(r))
                w, c_val = _robust_weight_and_cost(nr, self.huber_delta, self.robust_kernel)
                total_cost += c_val

                if build_system:
                    # Exact analytical derivatives of R_i^T(t_j - t_i) wrt (tx_i, ty_i, th_i) and (tx_j, ty_j, th_j)
                    # d(ci*dx + si*dy)/d(th_i) = -si*dx + ci*dy = ry_loc
                    # d(-si*dx + ci*dy)/d(th_i) = -ci*dx - si*dy = -rx_loc
                    ji = np.array([
                        [-ci, -si, ry_loc],
                        [si, -ci, -rx_loc],
                        [0.0, 0.0, -1.0],
                    ], dtype=np.float64) * inv_s[:, None]
                    jj = np.array([
                        [ci, si, 0.0],
                        [-si, ci, 0.0],
                        [0.0, 0.0, 1.0],
                    ], dtype=np.float64) * inv_s[:, None]
                    ii = pose_idx.get(f.pose_i)
                    ij = pose_idx.get(f.pose_j)
                    if ii is not None:
                        h_mat[ii:ii + 3, ii:ii + 3] += w * (ji.T @ ji)
                        g_vec[ii:ii + 3] += w * (ji.T @ r)
                    if ij is not None:
                        h_mat[ij:ij + 3, ij:ij + 3] += w * (jj.T @ jj)
                        g_vec[ij:ij + 3] += w * (jj.T @ r)
                    if ii is not None and ij is not None:
                        cross = w * (ji.T @ jj)
                        h_mat[ii:ii + 3, ij:ij + 3] += cross
                        h_mat[ij:ij + 3, ii:ii + 3] += cross.T

            # 3. Prior pose factors (Gaussian anchoring)
            for f in prior_factors:
                p = cur_poses[f.pose_id]
                inv_s = np.array([1.0 / max(f.sigma_xy_m, 1e-6), 1.0 / max(f.sigma_xy_m, 1e-6), 1.0 / max(f.sigma_yaw_rad, 1e-6)])
                r = se2_boxminus(p, f.prior_pose) * inv_s
                total_cost += 0.5 * float(np.dot(r, r))
                if build_system:
                    pi = pose_idx.get(f.pose_id)
                    if pi is not None:
                        h_mat[pi:pi + 3, pi:pi + 3] += np.diag(inv_s ** 2)
                        g_vec[pi:pi + 3] += inv_s * r

            return total_cost, inliers, h_mat, g_vec

        lam = self.init_lambda
        cost, inliers, h_mat, g_vec = _evaluate(poses, lms, True)
        cost_history = [round(cost, 4)]
        converged = False
        iters_done = 0

        if n_dim > 0:
            for it in range(self.max_iterations):
                iters_done = it + 1
                diag = np.maximum(np.diag(h_mat), 1e-6)
                accepted = False
                for _ in range(10):
                    h_damped = h_mat + lam * np.diag(diag)
                    try:
                        step = -np.linalg.solve(h_damped, g_vec)
                    except np.linalg.LinAlgError:
                        lam *= 10.0
                        continue

                    cand_poses = dict(poses)
                    for pid in free_poses:
                        idx = pose_idx[pid]
                        cand_poses[pid] = se2_boxplus(poses[pid], step[idx:idx + 3])
                    cand_lms = dict(lms)
                    for lid in free_lms:
                        idx = lm_idx[lid]
                        cand_lms[lid] = lms[lid] + step[idx:idx + 2]

                    cand_cost, cand_inl, _, _ = _evaluate(cand_poses, cand_lms, False)
                    if cand_cost <= cost + 1e-12:
                        step_norm = float(np.linalg.norm(step))
                        poses, lms, cost, inliers = cand_poses, cand_lms, cand_cost, cand_inl
                        cost_history.append(round(cost, 4))
                        lam = max(1e-7, lam * 0.35)
                        accepted = True
                        if step_norm < self.tol:
                            converged = True
                        break
                    lam = min(1e8, lam * 5.0)

                if not accepted or converged:
                    break
                cost, inliers, h_mat, g_vec = _evaluate(poses, lms, True)

        # Recover marginal pose covariances via regularized inverse Gauss-Newton Hessian
        pose_std: dict[int, dict[str, float]] = {}
        if n_dim > 0:
            _, _, h_final, _ = _evaluate(poses, lms, True)
            cov_full = np.linalg.pinv(h_final + 1e-9 * np.eye(n_dim))
            for pid in free_poses:
                idx = pose_idx[pid]
                c3 = cov_full[idx:idx + 3, idx:idx + 3]
                pose_std[pid] = {
                    "sigma_x_m": round(sqrt(max(float(c3[0, 0]), 0.0)), 4),
                    "sigma_y_m": round(sqrt(max(float(c3[1, 1]), 0.0)), 4),
                    "sigma_yaw_deg": round(degrees(sqrt(max(float(c3[2, 2]), 0.0))), 4),
                }

        return {
            "poses": poses,
            "landmarks": {lid: (float(v[0]), float(v[1])) for lid, v in lms.items()},
            "pose_marginal_std": pose_std,
            "initial_cost": cost_history[0],
            "final_cost": cost_history[-1],
            "cost_history": cost_history,
            "iterations": iters_done,
            "converged": converged,
            "obs_inlier_ratio": round(inliers / max(1, len(obs_factors)), 4),
        }


def benchmark_multi_rsu_factor_graph_calibration(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    outlier_fraction: float = 0.22,
) -> dict[str, Any]:
    """Benchmark 4-node multi-RSU corridor self-calibration under 22% false associations.

    A 3-RSU smart corridor (RSU-1, RSU-2, RSU-3 anchored to Ego/World Frame 0) suffers
    mounting wind/thermal drift up to (1.4 m, 5.5 deg) AND 22% mismatched cross-sensor
    correspondences. Compares:
      1. ``uncalibrated_initial``: drifted nominal mounting extrinsics
      2. ``pairwise_kabsch_chain``: naive L2 Kabsch pairwise chaining (breaks on outliers)
      3. ``pairwise_huber_irls_chain``: robust pairwise RANSAC+Huber-IRLS chaining (accumulates chain error)
      4. ``joint_se2_factor_graph``: full global SE(2) Pose-Landmark Factor Graph with loop closures
    """
    true_poses = {
        0: SE2Pose(0.0, 0.0, 0.0),
        1: SE2Pose(45.0, 8.5, radians(3.2)),
        2: SE2Pose(95.0, -8.0, radians(-4.5)),
        3: SE2Pose(145.0, 9.0, radians(5.1)),
    }
    methods = ("uncalibrated_initial", "pairwise_kabsch_chain", "pairwise_huber_irls_chain", "joint_se2_factor_graph")
    per_method: dict[str, list[dict[str, float]]] = {m: [] for m in methods}

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        # Generate 36 road-user landmark observations distributed across overlapping RSU zones
        landmarks_true: dict[int, np.ndarray] = {}
        for j in range(36):
            lx = 10.0 + (j / 35.0) * 145.0
            ly = float(rng.uniform(-6.5, 6.5))
            landmarks_true[j] = np.array([lx, ly], dtype=np.float64)

        # Initial drifted poses (unknown to optimizer)
        init_poses = {0: true_poses[0]}
        for pid in (1, 2, 3):
            tp = true_poses[pid]
            init_poses[pid] = SE2Pose(
                x=tp.x + float(rng.uniform(-1.5, 1.5)),
                y=tp.y + float(rng.uniform(-1.3, 1.3)),
                yaw=_wrap_angle(tp.yaw + radians(float(rng.uniform(-5.8, 5.8)))),
            )

        # Sensor visibility ranges (overlapping pairs: 0-1, 1-2, 2-3, plus long-range ego-RSU2 loop!)
        sensor_ranges = {
            0: (0.0, 80.0),
            1: (15.0, 105.0),
            2: (55.0, 145.0),
            3: (95.0, 165.0),
        }
        obs_factors: list[ObservationFactor] = []
        by_pair: dict[tuple[int, int], tuple[list[np.ndarray], list[np.ndarray]]] = {
            (0, 1): ([], []),
            (1, 2): ([], []),
            (2, 3): ([], []),
        }
        init_lms: dict[int, tuple[float, float]] = {}

        for lid, l_true in landmarks_true.items():
            vis_local: dict[int, np.ndarray] = {}
            for pid, (x_lo, x_hi) in sensor_ranges.items():
                if not (x_lo <= l_true[0] <= x_hi):
                    continue
                inv_p = se2_inverse(true_poses[pid])
                c, s = cos(inv_p.yaw), sin(inv_p.yaw)
                z = np.array([
                    c * l_true[0] - s * l_true[1] + inv_p.x,
                    s * l_true[0] + c * l_true[1] + inv_p.y,
                ], dtype=np.float64)
                # Inject Gaussian measurement noise or severe cross-sensor mismatch outlier on non-anchor nodes
                if pid != 0 and rng.random() < outlier_fraction:
                    z = z + rng.uniform(5.0, 12.0, size=2) * rng.choice([-1.0, 1.0], size=2)
                else:
                    z = z + rng.normal(0.0, 0.22, size=2)
                vis_local[pid] = z
                obs_factors.append(ObservationFactor(pose_id=pid, landmark_id=lid, z_local=(float(z[0]), float(z[1])), sigma_m=0.25))

            if len(vis_local) >= 2:
                # Initialize landmark from lowest-ID observing sensor's initial pose
                first_pid = min(vis_local.keys())
                fp = init_poses[first_pid]
                c, s = cos(fp.yaw), sin(fp.yaw)
                z0 = vis_local[first_pid]
                init_lms[lid] = (float(fp.x + c * z0[0] - s * z0[1]), float(fp.y + s * z0[0] + c * z0[1]))
                for a, b in ((0, 1), (1, 2), (2, 3)):
                    if a in vis_local and b in vis_local:
                        by_pair[(a, b)][0].append(vis_local[a])
                        by_pair[(a, b)][1].append(vis_local[b])

        # Filter obs_factors to landmarks observed by >= 2 sensors
        obs_factors = [f for f in obs_factors if f.landmark_id in init_lms]

        # Weak inter-RSU loop-closure relative-pose constraints (e.g., survey / patrol vehicle odometry)
        # Note: pairwise chaining only uses sequential edges (0-1, 1-2, 2-3); global factor graph also
        # fuses non-sequential multi-hop observations (0-2, 1-3) and loop-closure odometry (0-3)!
        rel_factors = []
        for a, b, s_xy, s_deg in ((0, 1, 0.40, 1.0), (1, 2, 0.40, 1.0), (2, 3, 0.40, 1.0), (0, 2, 0.45, 1.0), (0, 3, 0.35, 0.8)):
            gt_rel = se2_between(true_poses[a], true_poses[b])
            noisy_rel = SE2Pose(
                x=gt_rel.x + float(rng.normal(0.0, s_xy * 0.5)),
                y=gt_rel.y + float(rng.normal(0.0, s_xy * 0.5)),
                yaw=_wrap_angle(gt_rel.yaw + radians(float(rng.normal(0.0, s_deg * 0.5)))),
            )
            rel_factors.append(RelativePoseFactor(a, b, noisy_rel, sigma_xy_m=s_xy, sigma_yaw_rad=radians(s_deg)))

        prior_factors = [
            PriorPoseFactor(pid, init_poses[pid], sigma_xy_m=15.0, sigma_yaw_rad=radians(20.0))
            for pid in (1, 2, 3)
        ]

        def _pose_errors(est: dict[int, SE2Pose]) -> dict[str, float]:
            t_errs = [hypot(est[p].x - true_poses[p].x, est[p].y - true_poses[p].y) for p in (1, 2, 3)]
            y_errs = [abs(degrees(_wrap_angle(est[p].yaw - true_poses[p].yaw))) for p in (1, 2, 3)]
            return {
                "mean_trans_err_m": float(np.mean(t_errs)),
                "max_trans_err_m": float(np.max(t_errs)),
                "mean_yaw_err_deg": float(np.mean(y_errs)),
            }

        # 1. Uncalibrated
        per_method["uncalibrated_initial"].append(_pose_errors(init_poses))

        # 2. Pairwise Kabsch chain (0 -> 1 -> 2 -> 3)
        est_kabsch = {0: true_poses[0]}
        for a, b in ((0, 1), (1, 2), (2, 3)):
            pts_a, pts_b = by_pair[(a, b)]
            if len(pts_a) >= 3:
                rel_ab = estimate_se2_kabsch(np.asarray(pts_b), np.asarray(pts_a))
                est_kabsch[b] = se2_compose(est_kabsch[a], rel_ab)
            else:
                est_kabsch[b] = init_poses[b]
        per_method["pairwise_kabsch_chain"].append(_pose_errors(est_kabsch))

        # 3. Pairwise Huber-IRLS chain (0 -> 1 -> 2 -> 3)
        est_irls = {0: true_poses[0]}
        for a, b in ((0, 1), (1, 2), (2, 3)):
            pts_a, pts_b = by_pair[(a, b)]
            if len(pts_a) >= 3:
                al = estimate_se2_irls(np.asarray(pts_b), np.asarray(pts_a), huber_delta_m=0.8)
                est_irls[b] = se2_compose(est_irls[a], al.pose)
            else:
                est_irls[b] = init_poses[b]
        per_method["pairwise_huber_irls_chain"].append(_pose_errors(est_irls))

        # 4. Joint SE(2) Factor-Graph Pose-Landmark Optimizer with DCS redescending robust kernel
        opt = SE2FactorGraphOptimizer(huber_delta=2.4, robust_kernel="dcs", max_iterations=45)
        # Robustly initialize landmarks from RANSAC-seeded poses & gate out gross discordant 2-view outliers
        lm_views: dict[int, list[tuple[int, np.ndarray, ObservationFactor]]] = {}
        for f in obs_factors:
            p = est_irls[f.pose_id]
            c, s = cos(p.yaw), sin(p.yaw)
            pt = np.array([p.x + c * f.z_local[0] - s * f.z_local[1], p.y + s * f.z_local[0] + c * f.z_local[1]], dtype=np.float64)
            lm_views.setdefault(f.landmark_id, []).append((f.pose_id, pt, f))

        refined_init_lms = {}
        clean_obs_factors: list[ObservationFactor] = []
        for lid, views in lm_views.items():
            pts = np.stack([v[1] for v in views], axis=0)
            # Consensus seed: anchor view if present, else spatial median
            anchor = [v[1] for v in views if v[0] == 0]
            seed_pt = anchor[0] if anchor else np.median(pts, axis=0)
            # Keep observations mutually consistent within 2.5 m of consensus seed
            inlier_views = [v for v in views if float(np.linalg.norm(v[1] - seed_pt)) <= 2.5]
            if len(inlier_views) >= 2:
                refined_init_lms[lid] = (
                    float(np.mean([v[1][0] for v in inlier_views])),
                    float(np.mean([v[1][1] for v in inlier_views])),
                )
                clean_obs_factors.extend(v[2] for v in inlier_views)

        fg_res = opt.optimize(
            est_irls, refined_init_lms, clean_obs_factors,
            rel_factors=rel_factors, prior_factors=prior_factors, fixed_pose_ids=(0,),
        )
        per_method["joint_se2_factor_graph"].append(_pose_errors(fg_res["poses"]))

    summary = []
    for m in methods:
        runs = per_method[m]
        summary.append({
            "method": m,
            "n_seeds": len(seeds),
            "mean_trans_err_m": round(float(np.mean([r["mean_trans_err_m"] for r in runs])), 4),
            "max_trans_err_m": round(float(np.mean([r["max_trans_err_m"] for r in runs])), 4),
            "mean_yaw_err_deg": round(float(np.mean([r["mean_yaw_err_deg"] for r in runs])), 4),
        })

    return {
        "protocol": "drivesense-se2-factor-graph-calib-v1",
        "outlier_fraction": float(outlier_fraction),
        "n_rsu_nodes": 3,
        "summary": summary,
    }
