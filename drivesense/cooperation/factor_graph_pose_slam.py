"""Full 2D SE(2) Pose-Graph SLAM with Loop Closures & Dynamic Covariance Scaling (DCS) Outlier Rejection.

Implements nonlinear least-squares SE(2) Pose-Graph optimization on the Lie manifold
(Grisetti et al., IEEE T-RO 2010; Agarwal et al., ICRA 2013 DCS) for long-horizon urban
autonomous vehicle localization under perceptual-aliasing false-positive loop closures:
  - Builds exact analytical 3x3 Lie-algebra Jacobians for relative pose constraints
    ``e_ij = log(T_ij^{-1} (T_i^{-1} T_j))``
  - Solves the full ``3N x 3N`` Levenberg-Marquardt normal equations anchoring ``T_0``
  - Applies redescending Dynamic Covariance Scaling (DCS) weights ``s_ij = min(1, 2*Phi/(Phi + chi^2))``
    to automatically nullify catastrophic false-positive loop closures caused by repetitive
    urban facades while retaining true loop closures for sub-meter trajectory closure!
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin, sqrt
import time
from typing import Any

import numpy as np


def _wrap(a: float) -> float:
    return (a + pi) % (2.0 * pi) - pi


def se2_compose_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c, s = cos(float(a[2])), sin(float(a[2]))
    return np.array([
        a[0] + c * b[0] - s * b[1],
        a[1] + s * b[0] + c * b[1],
        _wrap(float(a[2] + b[2])),
    ], dtype=np.float64)


def se2_between_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute relative pose ``T_a^{-1} T_b``."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    c, s = cos(float(a[2])), sin(float(a[2]))
    return np.array([
        c * dx + s * dy,
        -s * dx + c * dy,
        _wrap(float(b[2] - a[2])),
    ], dtype=np.float64)


@dataclass(frozen=True)
class PoseEdge:
    """Relative SE(2) constraint between pose ``i`` and pose ``j``."""

    i: int
    j: int
    meas: tuple[float, float, float]
    info_diag: tuple[float, float, float]
    is_loop_closure: bool = False
    is_true_edge: bool = True


def _edge_residual_and_jacobians(
    xi: np.ndarray,
    xj: np.ndarray,
    zij: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact residual ``e = T_z^{-1} (T_i^{-1} T_j)`` and analytical 3x3 Jacobians ``(A_i, B_j)``."""
    ci, si = cos(float(xi[2])), sin(float(xi[2]))
    cz, sz = cos(float(zij[2])), sin(float(zij[2]))
    dx = xj[0] - xi[0]
    dy = xj[1] - xi[1]

    # Relative translation in frame i: p_ij = R_i^T (t_j - t_i)
    px = ci * dx + si * dy
    py = -si * dx + ci * dy
    ex_i = px - zij[0]
    ey_i = py - zij[1]

    # Rotate error into measurement frame z for standard g2o SE(2) residual
    e = np.array([
        cz * ex_i + sz * ey_i,
        -sz * ex_i + cz * ey_i,
        _wrap(float(xj[2] - xi[2] - zij[2])),
    ], dtype=np.float64)

    # Combined rotation R_z^T R_i^T = R(theta_i + theta_z)^T
    th_iz = float(xi[2] + zij[2])
    ciz, siz = cos(th_iz), sin(th_iz)

    # d(e) / d(xi)
    dpx_dthi = -si * dx + ci * dy
    dpy_dthi = -ci * dx - si * dy
    de0_dthi = cz * dpx_dthi + sz * dpy_dthi
    de1_dthi = -sz * dpx_dthi + cz * dpy_dthi

    A = np.array([
        [-ciz, -siz, de0_dthi],
        [siz, -ciz, de1_dthi],
        [0.0, 0.0, -1.0],
    ], dtype=np.float64)
    B = np.array([
        [ciz, siz, 0.0],
        [-siz, ciz, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return e, A, B


def pairwise_consistency_filter(
    odom_poses: np.ndarray,
    edges: list[PoseEdge],
    *,
    trans_tol_m: float = 3.5,
    yaw_tol_rad: float = 0.35,
) -> set[int]:
    """Mangelson et al. (ICRA 2018) Pairwise Consistency Maximization (PCM) for loop-closure outlier rejection.

    Two loop closures ``e1=(i1, j1, z1)`` and ``e2=(i2, j2, z2)`` are pairwise consistent iff the
    closed SE(2) cycle ``T_odom(i1->i2) * z2 * T_odom(j2->j1) * z1^{-1}`` is close to identity
    (independent of global dead-reckoning drift!). Returns the set of edge indices belonging to
    the maximum-consistency clique (or greedy max-degree consistent set).
    """
    lc_indices = [idx for idx, e in enumerate(edges) if e.is_loop_closure]
    m = len(lc_indices)
    if m <= 1:
        return set(lc_indices)

    def _se2_inv(p: np.ndarray) -> np.ndarray:
        c, s = cos(float(p[2])), sin(float(p[2]))
        return np.array([-(c * p[0] + s * p[1]), s * p[0] - c * p[1], _wrap(-float(p[2]))], dtype=np.float64)

    adj = np.zeros((m, m), dtype=np.bool_)
    for a in range(m):
        ea = edges[lc_indices[a]]
        za = np.asarray(ea.meas, dtype=np.float64)
        for b in range(a + 1, m):
            eb = edges[lc_indices[b]]
            zb = np.asarray(eb.meas, dtype=np.float64)
            # Local odometry transform along short segments i_a -> i_b and j_b -> j_a
            t_ia_ib = se2_between_vec(odom_poses[ea.i], odom_poses[eb.i])
            t_jb_ja = se2_between_vec(odom_poses[eb.j], odom_poses[ea.j])
            loop = se2_compose_vec(se2_compose_vec(se2_compose_vec(t_ia_ib, zb), t_jb_ja), _se2_inv(za))
            if hypot(float(loop[0]), float(loop[1])) <= trans_tol_m and abs(float(loop[2])) <= yaw_tol_rad:
                adj[a, b] = True
                adj[b, a] = True

    # Greedy exact-clique extraction seeded by highest-degree consistent loop closure
    degrees = np.sum(adj, axis=1)
    best_clique: list[int] = []
    for seed in np.argsort(-degrees):
        if degrees[seed] < len(best_clique):
            break
        clique = [int(seed)]
        cands = [j for j in range(m) if adj[seed, j]]
        cands.sort(key=lambda j: -int(degrees[j]))
        for c in cands:
            if all(adj[c, k] for k in clique):
                clique.append(c)
        if len(clique) > len(best_clique):
            best_clique = clique

    if len(best_clique) <= 1:
        return set()
    return {lc_indices[k] for k in best_clique}


def optimize_pose_graph_se2(
    init_poses: np.ndarray,
    edges: list[PoseEdge],
    *,
    use_dcs: bool = True,
    dcs_phi: float = 2.5,
    max_iters: int = 25,
    lm_lambda: float = 1e-2,
) -> dict[str, Any]:
    """Solve full 2D SE(2) Pose-Graph SLAM via PCM + GNC-DCS Levenberg-Marquardt."""
    t0 = time.perf_counter()
    poses = np.asarray(init_poses, dtype=np.float64).copy()
    n = len(poses)
    dim = 3 * n

    # Stage 1 (when robust mode enabled): Pairwise Consistency Maximization (PCM) rejects aliased outliers
    pcm_accepted = pairwise_consistency_filter(poses, edges) if use_dcs else {i for i, e in enumerate(edges) if e.is_loop_closure}
    # Stage 2: Graduated Non-Convexity (GNC) schedule annealing DCS scale Phi from wide -> tight!
    phi_schedule = (5000.0, 250.0, 20.0, dcs_phi) if use_dcs else (1e9,)

    def _edge_weight(idx: int, ed: PoseEdge, chi2: float, phi: float) -> float:
        if not ed.is_loop_closure:
            return 1.0
        if use_dcs and idx not in pcm_accepted:
            return 0.0
        if not use_dcs:
            return 1.0
        s = min(1.0, (2.0 * phi) / (phi + chi2))
        return s * s

    def _eval_total_cost(p_arr: np.ndarray, phi: float) -> tuple[float, list[float]]:
        tot = 0.0
        ws: list[float] = []
        for idx, ed in enumerate(edges):
            e, _, _ = _edge_residual_and_jacobians(p_arr[ed.i], p_arr[ed.j], np.asarray(ed.meas, dtype=np.float64))
            om = np.asarray(ed.info_diag, dtype=np.float64)
            chi2 = float(np.sum(om * (e ** 2)))
            w_eff = _edge_weight(idx, ed, chi2, phi)
            ws.append(w_eff)
            if use_dcs and ed.is_loop_closure and idx in pcm_accepted:
                s = sqrt(w_eff)
                tot += w_eff * chi2 + phi * ((1.0 - s) ** 2)
            elif w_eff > 0.0:
                tot += chi2
        return tot, ws

    iters_done = 0
    last_ws: list[float] = [1.0] * len(edges)
    cur_cost = 0.0
    per_stage = max(6, max_iters // len(phi_schedule))

    for phi in phi_schedule:
        lam = float(lm_lambda)
        cur_cost, last_ws = _eval_total_cost(poses, phi)
        for _ in range(per_stage):
            iters_done += 1
            H = np.zeros((dim, dim), dtype=np.float64)
            b = np.zeros(dim, dtype=np.float64)
            H[0:3, 0:3] += np.eye(3) * 1e6

            for idx, ed in enumerate(edges):
                e, A, B = _edge_residual_and_jacobians(poses[ed.i], poses[ed.j], np.asarray(ed.meas, dtype=np.float64))
                om_vec = np.asarray(ed.info_diag, dtype=np.float64)
                chi2 = float(np.sum(om_vec * (e ** 2)))
                w_eff = _edge_weight(idx, ed, chi2, phi)
                if w_eff < 1e-8:
                    continue
                Om = np.diag(om_vec * w_eff)
                ii = slice(3 * ed.i, 3 * ed.i + 3)
                jj = slice(3 * ed.j, 3 * ed.j + 3)
                H[ii, ii] += A.T @ Om @ A
                H[ii, jj] += A.T @ Om @ B
                H[jj, ii] += B.T @ Om @ A
                H[jj, jj] += B.T @ Om @ B
                b[ii] += A.T @ (Om @ e)
                b[jj] += B.T @ (Om @ e)

            H_damp = H + lam * (np.diag(np.maximum(np.diag(H), 1.0)))
            try:
                dx = -np.linalg.solve(H_damp, b)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue

            cand = poses.copy()
            for k in range(n):
                cand[k, 0] += dx[3 * k]
                cand[k, 1] += dx[3 * k + 1]
                cand[k, 2] = _wrap(float(cand[k, 2] + dx[3 * k + 2]))

            new_cost, new_ws = _eval_total_cost(cand, phi)
            if new_cost <= cur_cost + 1e-9:
                poses = cand
                cur_cost = new_cost
                last_ws = new_ws
                lam = max(1e-5, lam * 0.45)
                if float(np.linalg.norm(dx)) < 1e-4:
                    break
            else:
                lam = min(1e4, lam * 4.5)

    # Audit loop-closure rejection diagnostics
    true_lc_ws = [w for ed, w in zip(edges, last_ws) if ed.is_loop_closure and ed.is_true_edge]
    false_lc_ws = [w for ed, w in zip(edges, last_ws) if ed.is_loop_closure and not ed.is_true_edge]

    return {
        "poses": poses,
        "iterations": iters_done,
        "final_cost": round(cur_cost, 3),
        "solve_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "true_lc_mean_weight": round(float(np.mean(true_lc_ws)), 3) if true_lc_ws else 1.0,
        "false_lc_mean_weight": round(float(np.mean(false_lc_ws)), 4) if false_lc_ws else 0.0,
        "false_lc_rejected_frac": round(float(np.mean([w < 0.05 for w in false_lc_ws])), 3) if false_lc_ws else 1.0,
    }


def benchmark_pose_graph_slam_loop_closure(
    *,
    seeds: tuple[int, ...] = (19, 31, 47),
    n_poses: int = 44,
    n_false_loop_closures: int = 4,
) -> dict[str, Any]:
    """Benchmark Odometry vs Naive L2 Pose-Graph SLAM vs Robust DCS Pose-Graph SLAM under false loop closures."""
    # Construct closed urban city-block loop (110 m x 80 m rectangle with rounded corners -> revisit origin!)
    gt_list = []
    # Bottom edge (0 -> 11), Right edge (11 -> 22), Top edge (22 -> 33), Left edge returning to start (33 -> 43)
    for k in range(n_poses):
        u = (k / (n_poses - 4)) * 4.0  # slightly > 1 full lap so last 4 poses overlap poses 0..3!
        u_mod = u % 4.0
        if u_mod < 1.0:
            gt_list.append([u_mod * 90.0, 0.0, 0.0])
        elif u_mod < 2.0:
            gt_list.append([90.0, (u_mod - 1.0) * 65.0, 0.5 * pi])
        elif u_mod < 3.0:
            gt_list.append([90.0 - (u_mod - 2.0) * 90.0, 65.0, pi])
        else:
            gt_list.append([0.0, 65.0 - (u_mod - 3.0) * 65.0, -0.5 * pi])
    gt = np.asarray(gt_list, dtype=np.float64)

    methods = ("dead_reckoning_odom", "naive_l2_pose_graph", "robust_dcs_pose_graph_ours")
    grouped: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rep_trajs: dict[str, Any] = {}

    for sd_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        edges: list[PoseEdge] = []
        odom_poses = np.zeros_like(gt)
        odom_poses[0] = gt[0]

        # 1. Sequential noisy odometry edges (realistic scale + slight systematic yaw drift!)
        for k in range(n_poses - 1):
            rel_gt = se2_between_vec(gt[k], gt[k + 1])
            rel_noisy = rel_gt + np.array([
                rng.normal(0.06, 0.16),
                rng.normal(0.0, 0.10),
                rng.normal(0.011, 0.010),  # systematic gyro bias -> accumulates ~10+ m loop gap!
            ])
            edges.append(PoseEdge(k, k + 1, (float(rel_noisy[0]), float(rel_noisy[1]), float(rel_noisy[2])), (18.0, 25.0, 220.0), False, True))
            odom_poses[k + 1] = se2_compose_vec(odom_poses[k], rel_noisy)

        # 2. 6 True Loop Closures (revisiting start corridor & cross-block landmarks)
        true_pairs = [(0, n_poses - 4), (1, n_poses - 3), (2, n_poses - 2), (3, n_poses - 1), (0, n_poses - 3), (2, n_poses - 1)]
        for i, j in true_pairs:
            rel_gt = se2_between_vec(gt[i], gt[j])
            rel_z = rel_gt + np.array([rng.normal(0.0, 0.12), rng.normal(0.0, 0.12), rng.normal(0.0, 0.012)])
            edges.append(PoseEdge(i, j, (float(rel_z[0]), float(rel_z[1]), float(rel_z[2])), (45.0, 45.0, 350.0), True, True))

        # 3. Severe Perceptual-Aliasing False-Positive Loop Closures (wrong street corners claiming 0 relative offset!)
        false_pairs = [(5, 25), (8, 30), (13, 35), (17, 29)][:n_false_loop_closures]
        for i, j in false_pairs:
            bad_z = (float(rng.normal(0.0, 0.5)), float(rng.normal(0.0, 0.5)), float(rng.normal(0.0, 0.08)))
            edges.append(PoseEdge(i, j, bad_z, (45.0, 45.0, 350.0), True, False))

        res_l2 = optimize_pose_graph_se2(odom_poses, edges, use_dcs=False, max_iters=25)
        res_dcs = optimize_pose_graph_se2(odom_poses, edges, use_dcs=True, dcs_phi=2.5, max_iters=30)

        for name, p_est, info in (
            ("dead_reckoning_odom", odom_poses, {"solve_ms": 0.0, "false_lc_rejected_frac": 0.0}),
            ("naive_l2_pose_graph", res_l2["poses"], res_l2),
            ("robust_dcs_pose_graph_ours", res_dcs["poses"], res_dcs),
        ):
            ate = sqrt(float(np.mean(np.sum((p_est[:, :2] - gt[:, :2]) ** 2, axis=1))))
            end_err = hypot(float(p_est[-1, 0] - gt[-1, 0]), float(p_est[-1, 1] - gt[-1, 1]))
            yaw_deg = float(np.degrees(sqrt(float(np.mean([_wrap(float(p_est[k, 2] - gt[k, 2])) ** 2 for k in range(n_poses)])))))
            grouped[name].append({
                "ate_rmse_m": ate,
                "loop_closure_err_m": end_err,
                "yaw_rmse_deg": yaw_deg,
                "false_lc_rejected_frac": float(info["false_lc_rejected_frac"]),
                "solve_ms": float(info["solve_ms"]),
            })
            if sd_idx == 0:
                rep_trajs[name] = np.round(p_est[:, :2], 2).tolist()
        if sd_idx == 0:
            rep_trajs["ground_truth"] = np.round(gt[:, :2], 2).tolist()

    summary = []
    for m in methods:
        runs = grouped[m]
        row: dict[str, Any] = {"method": m, "n_seeds": len(seeds)}
        for k in ("ate_rmse_m", "loop_closure_err_m", "yaw_rmse_deg", "false_lc_rejected_frac", "solve_ms"):
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 3)
        summary.append(row)

    return {
        "protocol": "drivesense-se2-pose-graph-slam-dcs-v1",
        "n_poses": n_poses,
        "n_true_loop_closures": 6,
        "n_false_loop_closures": n_false_loop_closures,
        "summary": summary,
        "representative_trajectories": rep_trajs,
    }
