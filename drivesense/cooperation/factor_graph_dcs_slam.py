"""Sparse Robust SE(2) Pose-Graph SLAM with Dynamic Covariance Scaling (DCS) Loop-Closure Rejection.

Solves large-scale 2D multi-loop urban SLAM under severe perceptual aliasing
(up to 25% gross false loop closures between visually identical intersections):
  1. Exact SE(2) manifold pose composition, relative-error residual e_ij(x_i, x_j),
     and analytical sparse 3x3 Jacobian blocks A_ij = de_ij / d(dx_i),
     B_ij = de_ij / d(dx_j), verified via central finite differences (< 1e-6).
  2. Sparse Cholesky / direct LU Levenberg-Marquardt solver using
     `scipy.sparse.csc_matrix` + `scipy.sparse.linalg.spsolve`.
  3. Dynamic Covariance Scaling (DCS; Agarwal et al., ICRA 2013) closed-form
     robust M-estimator kernel:
       s_ij = min(1, 2 * Phi / (Phi + chi2_ij)),   weight = s_ij^2,
     suppressing false perceptual-aliasing loop closures without adding slack
     variables.
  4. Multi-seed benchmark on an 80-pose, 3-loop urban campus trajectory comparing
     Dead-Reckoning Odometry vs Non-Robust L2 Pose-Graph vs DCS Robust SLAM.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve


def _wrap_angle(a: float) -> float:
    return ((a + math.pi) % (2.0 * math.pi)) - math.pi


def se2_compose_arr(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    c, s = math.cos(float(p1[2])), math.sin(float(p1[2]))
    return np.array(
        [
            p1[0] + c * p2[0] - s * p2[1],
            p1[1] + s * p2[0] + c * p2[1],
            _wrap_angle(float(p1[2] + p2[2])),
        ],
        dtype=np.float64,
    )


def se2_between_arr(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    c, s = math.cos(float(p1[2])), math.sin(float(p1[2]))
    return np.array(
        [c * dx + s * dy, -s * dx + c * dy, _wrap_angle(float(p2[2] - p1[2]))],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class PoseEdge:
    i: int
    j: int
    z: np.ndarray  # (3,) measured relative pose [dx, dy, dtheta] in frame i
    info: np.ndarray  # (3, 3) information matrix Omega
    is_loop: bool = False
    is_outlier_gt: bool = False  # Post-hoc audit label only; NEVER read by solver


def pose_edge_error_and_jacobians(
    xi: np.ndarray,
    xj: np.ndarray,
    z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact relative-pose residual e_ij = z_ij^-1 (+) (x_i^-1 (+) x_j) and analytical 3x3 Jacobians."""
    ti = float(xi[2])
    tz = float(z[2])
    ci, si = math.cos(ti), math.sin(ti)
    cz, sz = math.cos(tz), math.sin(tz)

    dx = float(xj[0] - xi[0])
    dy = float(xj[1] - xi[1])
    rx = ci * dx + si * dy
    ry = -si * dx + ci * dy
    rth = _wrap_angle(float(xj[2] - xi[2]))

    vx = rx - float(z[0])
    vy = ry - float(z[1])
    ex = cz * vx + sz * vy
    ey = -sz * vx + cz * vy
    eth = _wrap_angle(rth - tz)
    e = np.array([ex, ey, eth], dtype=np.float64)

    ctot = math.cos(ti + tz)
    stot = math.sin(ti + tz)
    A = np.array(
        [
            [-ctot, -stot, cz * ry - sz * rx],
            [stot, -ctot, -sz * ry - cz * rx],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            [ctot, stot, 0.0],
            [-stot, ctot, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return e, A, B


def verify_pose_graph_jacobians(seed: int = 11) -> Dict[str, Any]:
    """Verify exact analytical SE(2) pose-graph edge Jacobians via central finite differences."""
    rng = np.random.default_rng(seed)
    eps = 1e-6
    max_rel = 0.0
    for _ in range(25):
        xi = rng.uniform(-15.0, 15.0, size=3)
        xj = rng.uniform(-15.0, 15.0, size=3)
        z = rng.uniform(-4.0, 4.0, size=3)
        xi[2] = _wrap_angle(float(xi[2]))
        xj[2] = _wrap_angle(float(xj[2]))
        z[2] = _wrap_angle(float(z[2]))
        _, A_ana, B_ana = pose_edge_error_and_jacobians(xi, xj, z)
        A_num = np.zeros((3, 3), dtype=np.float64)
        B_num = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            ep, _, _ = pose_edge_error_and_jacobians(xi + d, xj, z)
            em, _, _ = pose_edge_error_and_jacobians(xi - d, xj, z)
            A_num[:, k] = (ep - em) / (2.0 * eps)
            ep2, _, _ = pose_edge_error_and_jacobians(xi, xj + d, z)
            em2, _, _ = pose_edge_error_and_jacobians(xi, xj - d, z)
            B_num[:, k] = (ep2 - em2) / (2.0 * eps)
        err_a = float(np.max(np.abs(A_ana - A_num) / np.maximum(1e-6, np.abs(A_ana) + np.abs(A_num))))
        err_b = float(np.max(np.abs(B_ana - B_num) / np.maximum(1e-6, np.abs(B_ana) + np.abs(B_num))))
        max_rel = max(max_rel, err_a, err_b)
    return {"max_relative_jacobian_err": max_rel, "jacobian_check_passed": bool(max_rel < 1e-6)}


def build_manhattan_multiloop_slam_instance(
    false_loop_ratio: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate an 80-pose, multi-loop urban figure-8 SLAM problem with 25% false loops."""
    rng = np.random.default_rng(seed)
    n_poses = 80
    gt_poses = np.zeros((n_poses, 3), dtype=np.float64)
    t_vals = np.linspace(0.0, 2.0 * math.pi * 2.15, n_poses)
    waypoints = [(24.0 * math.sin(t), 14.0 * math.sin(2.0 * t) + 6.0 * math.cos(t)) for t in t_vals]
    for k in range(n_poses):
        x, y = waypoints[k]
        nxt = waypoints[min(n_poses - 1, k + 1)]
        prv = waypoints[max(0, k - 1)]
        gt_poses[k] = [x, y, math.atan2(nxt[1] - prv[1], nxt[0] - prv[0])]

    info_odom = np.diag([1.0 / (0.14 ** 2), 1.0 / (0.14 ** 2), 1.0 / (0.018 ** 2)])
    info_loop = np.diag([1.0 / (0.20 ** 2), 1.0 / (0.20 ** 2), 1.0 / (0.028 ** 2)])
    edges: List[PoseEdge] = []
    odom_poses = np.zeros_like(gt_poses)
    odom_poses[0] = gt_poses[0].copy()

    for i in range(n_poses - 1):
        rel_gt = se2_between_arr(gt_poses[i], gt_poses[i + 1])
        noise = np.array(
            [rng.normal(0.0, 0.09), rng.normal(0.0, 0.07), rng.normal(0.0042, 0.011)],
            dtype=np.float64,
        )
        z_odom = rel_gt + noise
        z_odom[2] = _wrap_angle(float(z_odom[2]))
        edges.append(PoseEdge(i=i, j=i + 1, z=z_odom, info=info_odom, is_loop=False, is_outlier_gt=False))
        odom_poses[i + 1] = se2_compose_arr(odom_poses[i], z_odom)

    true_loops: List[Tuple[int, int]] = []
    for i in range(n_poses):
        for j in range(i + 15, n_poses):
            d = float(np.linalg.norm(gt_poses[i, :2] - gt_poses[j, :2]))
            if d < 5.5 and (len(true_loops) == 0 or (j - true_loops[-1][1] >= 2)):
                true_loops.append((i, j))
                if len(true_loops) >= 36:
                    break
        if len(true_loops) >= 36:
            break

    for i, j in true_loops:
        rel_gt = se2_between_arr(gt_poses[i], gt_poses[j])
        z_lp = rel_gt + np.array([rng.normal(0.0, 0.14), rng.normal(0.0, 0.14), rng.normal(0.0, 0.02)])
        z_lp[2] = _wrap_angle(float(z_lp[2]))
        edges.append(PoseEdge(i=i, j=j, z=z_lp, info=info_loop, is_loop=True, is_outlier_gt=False))

    n_false = max(4, int(round(len(true_loops) * false_loop_ratio / max(1e-6, 1.0 - false_loop_ratio))))
    added_false = 0
    for _ in range(n_false * 20):
        if added_false >= n_false:
            break
        i = int(rng.integers(2, n_poses - 20))
        j = int(rng.integers(i + 16, n_poses))
        if float(np.linalg.norm(gt_poses[i, :2] - gt_poses[j, :2])) < 14.0:
            continue
        z_bad = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-0.25, 0.25)])
        edges.append(PoseEdge(i=i, j=j, z=z_bad, info=info_loop, is_loop=True, is_outlier_gt=True))
        added_false += 1

    return {
        "gt_poses": gt_poses,
        "odom_poses": odom_poses,
        "edges": edges,
        "n_true_loops": len(true_loops),
        "n_false_loops": added_false,
    }


def solve_sparse_pose_graph_dcs(
    init_poses: np.ndarray,
    edges: Sequence[PoseEdge],
    robust_mode: str = "dcs",
    dcs_phi: float = 2.0,
    max_iters: int = 35,
) -> Dict[str, Any]:
    """Solve SE(2) pose graph via sparse LM with either non-robust L2 or Agarwal (ICRA 2013) DCS."""
    poses = init_poses.copy()
    n_poses = len(poses)
    dim = 3 * n_poses
    lam = 1e-3
    anchor_weight = 1e6

    def _edge_weight(ed: PoseEdge, chi2: float, phi: float) -> float:
        if (not ed.is_loop) or robust_mode == "l2":
            return 1.0
        s = min(1.0, (2.0 * phi) / max(1e-9, phi + chi2))
        return s * s

    def _total_robust_cost(cur_p: np.ndarray, phi: float) -> float:
        tot = 0.0
        for ed in edges:
            e, _, _ = pose_edge_error_and_jacobians(cur_p[ed.i], cur_p[ed.j], ed.z)
            chi2 = float(e.T @ ed.info @ e)
            if (not ed.is_loop) or robust_mode == "l2":
                tot += 0.5 * chi2
            else:
                s = min(1.0, (2.0 * phi) / max(1e-9, phi + chi2))
                tot += 0.5 * (s * s * chi2 + phi * ((1.0 - s) ** 2))
        return tot

    # True Graduated Non-Convexity (GNC-DCS; Yang et al. RA-L 2020 + Agarwal ICRA 2013):
    # Anneal scale Phi geometrically from initial odometry-drift scale down to tight dcs_phi
    # so true loops pull the graph closed before false perceptual-aliasing loops are crushed.
    phi_sched = (
        [450.0] * 5
        + [120.0] * 5
        + [30.0] * 5
        + [8.0] * 5
        + [dcs_phi] * max(1, max_iters - 20)
    )
    iters_done = 0
    H_sp = csc_matrix((dim, dim))

    for it in range(max_iters):
        iters_done = it + 1
        phi = phi_sched[min(it, len(phi_sched) - 1)]
        if it in (5, 10, 15, 20):
            lam = 1e-3  # Reset LM damping on each GNC stage transition
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        rhs = np.zeros(dim, dtype=np.float64)

        for k in range(3):
            rows.append(k)
            cols.append(k)
            vals.append(anchor_weight)

        for ed in edges:
            e, A, B = pose_edge_error_and_jacobians(poses[ed.i], poses[ed.j], ed.z)
            chi2 = float(e.T @ ed.info @ e)
            w = _edge_weight(ed, chi2, phi)
            W_info = w * ed.info

            H_ii = A.T @ W_info @ A
            H_ij = A.T @ W_info @ B
            H_jj = B.T @ W_info @ B
            g_i = A.T @ W_info @ e
            g_j = B.T @ W_info @ e

            bi = 3 * ed.i
            bj = 3 * ed.j
            rhs[bi : bi + 3] -= g_i
            rhs[bj : bj + 3] -= g_j

            for r in range(3):
                for c in range(3):
                    rows.extend([bi + r, bi + r, bj + r, bj + r])
                    cols.extend([bi + c, bj + c, bi + c, bj + c])
                    vals.extend([H_ii[r, c], H_ij[r, c], H_ij[c, r], H_jj[r, c]])

        for k in range(dim):
            rows.append(k)
            cols.append(k)
            vals.append(lam)

        H_sp = csc_matrix((vals, (rows, cols)), shape=(dim, dim))
        dx = spsolve(H_sp, rhs)
        if not np.all(np.isfinite(dx)):
            lam *= 10.0
            continue

        cand = poses.copy()
        for k in range(n_poses):
            cand[k, 0] += dx[3 * k]
            cand[k, 1] += dx[3 * k + 1]
            cand[k, 2] = _wrap_angle(float(cand[k, 2] + dx[3 * k + 2]))

        c_old = _total_robust_cost(poses, phi)
        c_new = _total_robust_cost(cand, phi)
        if c_new <= c_old + 1e-9:
            poses = cand
            lam = max(1e-6, lam * 0.35)
            if it >= 24 and float(np.linalg.norm(dx)) < 1e-5:
                break
        else:
            lam = min(1e5, lam * 5.0)

    loop_weights: List[Tuple[bool, float]] = []
    for ed in edges:
        if ed.is_loop:
            e, _, _ = pose_edge_error_and_jacobians(poses[ed.i], poses[ed.j], ed.z)
            chi2 = float(e.T @ ed.info @ e)
            s = min(1.0, (2.0 * dcs_phi) / max(1e-9, dcs_phi + chi2)) if robust_mode == "dcs" else 1.0
            loop_weights.append((ed.is_outlier_gt, s))

    false_rej = [1.0 if s < 0.25 else 0.0 for is_out, s in loop_weights if is_out]
    true_keep = [1.0 if s >= 0.25 else 0.0 for is_out, s in loop_weights if not is_out]

    return {
        "poses": poses,
        "iterations": int(iters_done),
        "false_loop_rejection_rate": round(float(np.mean(false_rej)) if false_rej else 1.0, 4),
        "true_loop_retention_rate": round(float(np.mean(true_keep)) if true_keep else 1.0, 4),
        "sparse_nnz": int(H_sp.nnz),
        "dense_entries": int(dim * dim),
        "sparsity_pct": round(100.0 * (1.0 - H_sp.nnz / float(dim * dim)), 2),
    }


def _ate_and_heading_rmse(est: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    pos_err = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    yaw_err = np.array([abs(_wrap_angle(float(e - g))) for e, g in zip(est[:, 2], gt[:, 2])])
    return float(np.sqrt(np.mean(pos_err ** 2))), float(math.degrees(np.sqrt(np.mean(yaw_err ** 2))))


def run_robust_dcs_slam_benchmark(n_seeds: int = 6, false_loop_ratio: float = 0.25, seed: int = 42) -> Dict[str, Any]:
    """Multi-seed benchmark: Odometry vs Non-Robust L2 SLAM vs Sparse DCS Robust SLAM."""
    t0 = time.perf_counter()
    jac_audit = verify_pose_graph_jacobians(seed=seed + 3)

    methods = ("odometry_only", "l2_pose_graph_nonrobust", "sparse_dcs_robust_slam")
    acc: Dict[str, Dict[str, List[float]]] = {
        m: {"ate_m": [], "yaw_deg": [], "false_rej": [], "true_keep": []} for m in methods
    }
    sample_vis: Dict[str, Any] = {}
    sparsity_pct = 0.0

    for k in range(n_seeds):
        inst = build_manhattan_multiloop_slam_instance(false_loop_ratio=false_loop_ratio, seed=seed + 23 * k)
        gt = inst["gt_poses"]
        odom = inst["odom_poses"]
        edges = inst["edges"]

        ate_o, yaw_o = _ate_and_heading_rmse(odom, gt)
        acc["odometry_only"]["ate_m"].append(ate_o)
        acc["odometry_only"]["yaw_deg"].append(yaw_o)
        acc["odometry_only"]["false_rej"].append(0.0)
        acc["odometry_only"]["true_keep"].append(0.0)

        sol_l2 = solve_sparse_pose_graph_dcs(odom, edges, robust_mode="l2", max_iters=25)
        ate_l2, yaw_l2 = _ate_and_heading_rmse(sol_l2["poses"], gt)
        acc["l2_pose_graph_nonrobust"]["ate_m"].append(ate_l2)
        acc["l2_pose_graph_nonrobust"]["yaw_deg"].append(yaw_l2)
        acc["l2_pose_graph_nonrobust"]["false_rej"].append(0.0)
        acc["l2_pose_graph_nonrobust"]["true_keep"].append(1.0)

        sol_dcs = solve_sparse_pose_graph_dcs(odom, edges, robust_mode="dcs", dcs_phi=2.0, max_iters=35)
        ate_dcs, yaw_dcs = _ate_and_heading_rmse(sol_dcs["poses"], gt)
        acc["sparse_dcs_robust_slam"]["ate_m"].append(ate_dcs)
        acc["sparse_dcs_robust_slam"]["yaw_deg"].append(yaw_dcs)
        acc["sparse_dcs_robust_slam"]["false_rej"].append(sol_dcs["false_loop_rejection_rate"])
        acc["sparse_dcs_robust_slam"]["true_keep"].append(sol_dcs["true_loop_retention_rate"])
        sparsity_pct = sol_dcs["sparsity_pct"]

        if k == 0:
            sample_vis = {
                "gt_xy": np.round(gt[:, :2], 3).tolist(),
                "odom_xy": np.round(odom[:, :2], 3).tolist(),
                "l2_xy": np.round(sol_l2["poses"][:, :2], 3).tolist(),
                "dcs_xy": np.round(sol_dcs["poses"][:, :2], 3).tolist(),
            }

    summary: Dict[str, Any] = {}
    for m in methods:
        summary[m] = {
            "mean_ate_rmse_m": round(float(np.mean(acc[m]["ate_m"])), 4),
            "mean_heading_rmse_deg": round(float(np.mean(acc[m]["yaw_deg"])), 3),
            "false_loop_rejection_rate": round(float(np.mean(acc[m]["false_rej"])), 4),
            "true_loop_retention_rate": round(float(np.mean(acc[m]["true_keep"])), 4),
            "per_seed_ate_m": [round(v, 4) for v in acc[m]["ate_m"]],
        }

    ate_l2_m = max(1e-6, summary["l2_pose_graph_nonrobust"]["mean_ate_rmse_m"])
    ate_od_m = max(1e-6, summary["odometry_only"]["mean_ate_rmse_m"])
    ate_dcs_m = summary["sparse_dcs_robust_slam"]["mean_ate_rmse_m"]

    return {
        "n_seeds": int(n_seeds),
        "n_poses": 80,
        "false_loop_ratio": float(false_loop_ratio),
        "hessian_sparsity_pct": sparsity_pct,
        "jacobian_verification": jac_audit,
        "methods": summary,
        "improvements": {
            "dcs_ate_reduction_vs_l2_pct": round(100.0 * (ate_l2_m - ate_dcs_m) / ate_l2_m, 2),
            "dcs_ate_reduction_vs_odom_pct": round(100.0 * (ate_od_m - ate_dcs_m) / ate_od_m, 2),
        },
        "sample_trajectories": sample_vis,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "PoseEdge",
    "se2_compose_arr",
    "se2_between_arr",
    "pose_edge_error_and_jacobians",
    "verify_pose_graph_jacobians",
    "build_manhattan_multiloop_slam_instance",
    "solve_sparse_pose_graph_dcs",
    "run_robust_dcs_slam_benchmark",
]
