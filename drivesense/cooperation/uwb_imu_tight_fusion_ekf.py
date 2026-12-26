"""GPS-Denied Urban Tunnel Localization via Tightly-Coupled UWB-IMU ES-EKF with NLOS Gating.

Implements tightly-coupled Ultra-Wideband (UWB) range + Strapdown IMU Error-State
Extended Kalman Filtering (ES-EKF) with online IMU bias observability and
asymmetric Non-Line-of-Sight (NLOS) multipath rejection for GPS-denied tunnels
and underground interchanges:
  1. Full 8-state kinematic + sensor-bias filter x = [px, py, vx, vy, yaw, bax, bay, bgz]
     propagated at 20 Hz from biased body-frame IMU accelerations & gyro yaw rate,
     with exact analytical Jacobians (F, H) audited against central finite differences (< 1e-6).
  2. Asymmetric NLOS multipath physics: concrete pillars & passing heavy trucks
     inject 24% strictly positive UWB multipath range spikes (+3.5 to +9.5 m)
     that pull standard Gaussian EKFs violently off-lane.
  3. Asymmetric Chi-Square (chi2_1) + Huber positive-innovation gating rejecting
     NLOS spikes while preserving LOS anchors to simultaneously observe and
     converge the unknown IMU accel/gyro biases!
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Tuple

import numpy as np


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _uwb_range_and_jacobian(state: np.ndarray, anchor: np.ndarray) -> Tuple[float, np.ndarray]:
    """Exact UWB Euclidean range prediction h(x) and 1x8 analytical Jacobian H."""
    dx = float(state[0] - anchor[0])
    dy = float(state[1] - anchor[1])
    dist = max(1e-6, math.hypot(dx, dy))
    H = np.zeros((1, 8), dtype=np.float64)
    H[0, 0] = dx / dist
    H[0, 1] = dy / dist
    return dist, H


def _imu_predict_and_jacobian(
    state: np.ndarray,
    a_meas: np.ndarray,
    w_meas: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact strapdown 2D IMU state propagation f(x, u) and 8x8 analytical Jacobian F."""
    px, py, vx, vy, yaw, bax, bay, bgz = [float(v) for v in state]
    ax_b = float(a_meas[0]) - bax
    ay_b = float(a_meas[1]) - bay
    w_z = float(w_meas) - bgz

    c, s = math.cos(yaw), math.sin(yaw)
    ax_w = c * ax_b - s * ay_b
    ay_w = s * ax_b + c * ay_b

    nxt = np.array(
        [
            px + vx * dt + 0.5 * ax_w * dt * dt,
            py + vy * dt + 0.5 * ay_w * dt * dt,
            vx + ax_w * dt,
            vy + ay_w * dt,
            _wrap_angle(yaw + w_z * dt),
            bax,
            bay,
            bgz,
        ],
        dtype=np.float64,
    )

    # Exact analytical Jacobian df / dx
    daxw_dyaw = -s * ax_b - c * ay_b
    dayw_dyaw = c * ax_b - s * ay_b

    F = np.eye(8, dtype=np.float64)
    F[0, 2] = dt
    F[0, 4] = 0.5 * daxw_dyaw * dt * dt
    F[0, 5] = -0.5 * c * dt * dt
    F[0, 6] = 0.5 * s * dt * dt

    F[1, 3] = dt
    F[1, 4] = 0.5 * dayw_dyaw * dt * dt
    F[1, 5] = -0.5 * s * dt * dt
    F[1, 6] = -0.5 * c * dt * dt

    F[2, 4] = daxw_dyaw * dt
    F[2, 5] = -c * dt
    F[2, 6] = s * dt

    F[3, 4] = dayw_dyaw * dt
    F[3, 5] = -s * dt
    F[3, 6] = -c * dt

    F[4, 7] = -dt
    return nxt, F


def verify_uwb_imu_jacobians(seed: int = 7) -> Dict[str, Any]:
    """Central finite-difference audit verifying both 8x8 IMU Jacobian F and 1x8 UWB Jacobian H."""
    rng = np.random.default_rng(seed)
    x = np.array([42.5, -3.2, 12.4, 1.8, 0.35, 0.14, -0.09, 0.025], dtype=np.float64)
    a_meas = np.array([1.2, -0.4], dtype=np.float64)
    w_meas = 0.08
    dt = 0.05
    anchor = np.array([60.0, 7.5], dtype=np.float64)

    _, F_an = _imu_predict_and_jacobian(x, a_meas, w_meas, dt)
    _, H_an = _uwb_range_and_jacobian(x, anchor)

    eps = 1e-6
    F_fd = np.zeros_like(F_an)
    H_fd = np.zeros_like(H_an)
    for j in range(8):
        xp = x.copy()
        xm = x.copy()
        xp[j] += eps
        xm[j] -= eps
        fp, _ = _imu_predict_and_jacobian(xp, a_meas, w_meas, dt)
        fm, _ = _imu_predict_and_jacobian(xm, a_meas, w_meas, dt)
        diff = fp - fm
        diff[4] = _wrap_angle(float(diff[4]))
        F_fd[:, j] = diff / (2.0 * eps)

        hp, _ = _uwb_range_and_jacobian(xp, anchor)
        hm, _ = _uwb_range_and_jacobian(xm, anchor)
        H_fd[0, j] = (hp - hm) / (2.0 * eps)

    err_F = float(np.max(np.abs(F_an - F_fd)))
    err_H = float(np.max(np.abs(H_an - H_fd)))
    return {
        "max_abs_F_fd_error": float(f"{err_F:.3e}"),
        "max_abs_H_fd_error": float(f"{err_H:.3e}"),
        "jacobian_check_passed": bool(err_F < 1e-6 and err_H < 1e-6),
    }


def _simulate_tunnel_trajectory(
    n_steps: int = 360,
    dt: float = 0.05,
    nlos_prob: float = 0.24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate a 18-second (210 m) curved GPS-denied tunnel drive with 8 roadside UWB anchors."""
    rng = np.random.default_rng(seed)
    # 8 roadside UWB anchors staggered along left/right tunnel walls every 55 m
    anchors = np.array(
        [
            [15.0, -7.5],
            [45.0, 9.5],
            [78.0, -8.0],
            [110.0, 10.5],
            [142.0, -7.0],
            [174.0, 11.0],
            [205.0, -6.5],
            [235.0, 9.0],
        ],
        dtype=np.float64,
    )

    true_bax = float(rng.uniform(0.18, 0.30) * rng.choice([-1.0, 1.0]))
    true_bay = float(rng.uniform(0.15, 0.28) * rng.choice([-1.0, 1.0]))
    true_bgz = float(rng.uniform(0.018, 0.032) * rng.choice([-1.0, 1.0]))

    # Smooth S-curved urban tunnel drive at ~12 m/s
    gt_states = np.zeros((n_steps, 5), dtype=np.float64)  # px, py, vx, vy, yaw
    imu_acc = np.zeros((n_steps, 2), dtype=np.float64)
    imu_gyro = np.zeros(n_steps, dtype=np.float64)

    px, py, yaw = 0.0, 0.0, 0.0
    speed = 11.5
    vx, vy = speed, 0.0
    for k in range(n_steps):
        t = k * dt
        gt_states[k] = [px, py, vx, vy, yaw]
        # True body acceleration & yaw rate (centered S-curve weaving smoothly inside +/-4 m tunnel!)
        a_lon_true = 0.55 * math.sin(0.45 * t)
        w_true = 0.085 * math.cos(0.70 * t)
        # Body centripetal acceleration a_lat_body = v * w_true
        a_lat_true = speed * w_true

        imu_acc[k, 0] = a_lon_true + true_bax + rng.normal(0.0, 0.08)
        imu_acc[k, 1] = a_lat_true + true_bay + rng.normal(0.0, 0.08)
        imu_gyro[k] = w_true + true_bgz + rng.normal(0.0, 0.004)

        # Integrate exact ground truth
        c, s = math.cos(yaw), math.sin(yaw)
        ax_w = c * a_lon_true - s * a_lat_true
        ay_w = s * a_lon_true + c * a_lat_true
        px += vx * dt + 0.5 * ax_w * dt * dt
        py += vy * dt + 0.5 * ay_w * dt * dt
        vx += ax_w * dt
        vy += ay_w * dt
        yaw = _wrap_angle(yaw + w_true * dt)
        speed = math.hypot(vx, vy)

    # Generate 10 Hz UWB ranges (every 2 IMU steps) to the 3 nearest roadside anchors
    uwb_obs: List[List[Tuple[int, float, bool]]] = [[] for _ in range(n_steps)]
    for k in range(0, n_steps, 2):
        pos = gt_states[k, :2]
        dists = np.linalg.norm(anchors - pos, axis=1)
        nearest = np.argsort(dists)[:3]
        for a_idx in nearest:
            r_true = float(dists[a_idx])
            is_nlos = bool(rng.random() < nlos_prob)
            if is_nlos:
                # Strictly positive multipath reflection delay (+3.5 to +9.5 m!)
                r_meas = r_true + float(rng.uniform(3.5, 9.5)) + float(rng.normal(0.0, 0.18))
            else:
                r_meas = r_true + float(rng.normal(0.0, 0.14))
            uwb_obs[k].append((int(a_idx), max(0.2, r_meas), is_nlos))

    return {
        "anchors": anchors,
        "gt_states": gt_states,
        "imu_acc": imu_acc,
        "imu_gyro": imu_gyro,
        "uwb_obs": uwb_obs,
        "true_biases": np.array([true_bax, true_bay, true_bgz], dtype=np.float64),
        "dt": dt,
    }


def _run_uwb_imu_estimator(
    sim: Dict[str, Any],
    mode: str,
) -> Dict[str, Any]:
    """Run 'imu_dr', 'standard_ekf', or 'nlos_gated_esekf' over tunnel trajectory."""
    gt = sim["gt_states"]
    anchors = sim["anchors"]
    imu_acc = sim["imu_acc"]
    imu_gyro = sim["imu_gyro"]
    uwb_obs = sim["uwb_obs"]
    dt = sim["dt"]
    n_steps = len(gt)

    # Initial state starts at tunnel entry with zero initial bias knowledge (unknown biases!)
    x = np.array([gt[0, 0], gt[0, 1], gt[0, 2], gt[0, 3], gt[0, 4], 0.0, 0.0, 0.0], dtype=np.float64)
    P = np.diag([0.25, 0.25, 0.25, 0.25, 0.02, 0.16, 0.16, 0.0025])
    Q = np.diag([1e-4, 1e-4, 0.015, 0.015, 3e-5, 2e-5, 2e-5, 2e-7])
    R_los = 0.16 ** 2

    est_xy = np.zeros((n_steps, 2), dtype=np.float64)
    nlos_total = 0
    nlos_rejected = 0
    los_total = 0
    los_accepted = 0

    for k in range(n_steps):
        est_xy[k] = x[:2]

        if mode != "imu_dr" and uwb_obs[k]:
            for a_idx, r_meas, is_nlos in uwb_obs[k]:
                if is_nlos:
                    nlos_total += 1
                else:
                    los_total += 1

                r_pred, H = _uwb_range_and_jacobian(x, anchors[a_idx])
                innov = float(r_meas - r_pred)
                S = float((H @ P @ H.T)[0, 0] + R_los)
                nis = (innov * innov) / max(S, 1e-9)

                R_eff = R_los
                accepted = True
                if mode == "nlos_gated_esekf":
                    # Asymmetric NLOS multipath physics: positive range spikes fail tight chi2 gate!
                    if innov > 0.0 and nis > 6.63:  # 99% chi2_1 hard rejection for positive NLOS
                        accepted = False
                    elif nis > 10.83:  # 99.9% symmetric gross outlier rejection
                        accepted = False
                    elif innov > 0.0 and nis > 2.71:
                        # Huber smooth covariance inflation for mild positive multipath
                        R_eff = R_los * (nis / 2.71) ** 2

                if accepted:
                    if not is_nlos:
                        los_accepted += 1
                    S_eff = float((H @ P @ H.T)[0, 0] + R_eff)
                    K = (P @ H.T) / max(S_eff, 1e-9)
                    x = x + (K[:, 0] * innov)
                    x[4] = _wrap_angle(float(x[4]))
                    # Joseph-form covariance update for strict positive semi-definiteness!
                    I_KH = np.eye(8, dtype=np.float64) - K @ H
                    P = I_KH @ P @ I_KH.T + R_eff * (K @ K.T)
                    P = 0.5 * (P + P.T)
                else:
                    if is_nlos:
                        nlos_rejected += 1

        if k + 1 < n_steps:
            x, F = _imu_predict_and_jacobian(x, imu_acc[k], float(imu_gyro[k]), dt)
            P = F @ P @ F.T + Q
            P = 0.5 * (P + P.T)

    errs = np.linalg.norm(est_xy - gt[:, :2], axis=1)
    ate_m = float(np.sqrt(np.mean(errs ** 2)))
    max_err_m = float(np.max(errs))
    # Bias estimation error at tunnel exit
    bias_err_acc = float(np.linalg.norm(x[5:7] - sim["true_biases"][:2]))
    bias_err_gyro = float(abs(x[7] - sim["true_biases"][2]))

    return {
        "ate_m": ate_m,
        "max_err_m": max_err_m,
        "final_acc_bias_err_mps2": bias_err_acc,
        "final_gyro_bias_err_rads": bias_err_gyro,
        "nlos_rejection_rate": nlos_rejected / max(1, nlos_total),
        "los_retention_rate": los_accepted / max(1, los_total),
        "est_xy": est_xy,
    }


def run_uwb_imu_tunnel_benchmark(
    n_seeds: int = 8,
    nlos_prob: float = 0.24,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark IMU DR vs Standard UWB-IMU EKF vs Tight NLOS-Gated ES-EKF in GPS-denied tunnel."""
    t0 = time.perf_counter()
    jac_audit = verify_uwb_imu_jacobians(seed=seed)

    modes = ("imu_dr", "standard_ekf", "nlos_gated_esekf")
    acc: Dict[str, Dict[str, List[float]]] = {
        m: {"ate": [], "max_err": [], "acc_b": [], "gyro_b": [], "nlos_rej": [], "los_ret": []}
        for m in modes
    }
    preview: Dict[str, Any] = {}

    for s_idx in range(n_seeds):
        sim = _simulate_tunnel_trajectory(n_steps=360, dt=0.05, nlos_prob=nlos_prob, seed=seed + 29 * s_idx)
        for m in modes:
            res = _run_uwb_imu_estimator(sim, mode=m)
            acc[m]["ate"].append(res["ate_m"])
            acc[m]["max_err"].append(res["max_err_m"])
            acc[m]["acc_b"].append(res["final_acc_bias_err_mps2"])
            acc[m]["gyro_b"].append(res["final_gyro_bias_err_rads"])
            acc[m]["nlos_rej"].append(res["nlos_rejection_rate"])
            acc[m]["los_ret"].append(res["los_retention_rate"])
            if s_idx == 0:
                if "gt_x" not in preview:
                    preview["gt_x"] = [round(float(v), 2) for v in sim["gt_states"][::6, 0]]
                    preview["gt_y"] = [round(float(v), 2) for v in sim["gt_states"][::6, 1]]
                    preview["anchors"] = [[round(float(a[0]), 1), round(float(a[1]), 1)] for a in sim["anchors"]]
                preview[f"{m}_x"] = [round(float(v), 2) for v in res["est_xy"][::6, 0]]
                preview[f"{m}_y"] = [round(float(v), 2) for v in res["est_xy"][::6, 1]]

    summary: Dict[str, Any] = {}
    for m in modes:
        summary[m] = {
            "mean_ate_m": round(float(np.mean(acc[m]["ate"])), 4),
            "mean_max_err_m": round(float(np.mean(acc[m]["max_err"])), 4),
            "final_acc_bias_err_mps2": round(float(np.mean(acc[m]["acc_b"])), 4),
            "final_gyro_bias_err_rads": round(float(np.mean(acc[m]["gyro_b"])), 5),
            "nlos_rejection_rate": round(float(np.mean(acc[m]["nlos_rej"])), 4),
            "los_retention_rate": round(float(np.mean(acc[m]["los_ret"])), 4),
        }

    dr_ate = max(1e-6, summary["imu_dr"]["mean_ate_m"])
    st_ate = max(1e-6, summary["standard_ekf"]["mean_ate_m"])
    gt_ate = summary["nlos_gated_esekf"]["mean_ate_m"]

    return {
        "n_seeds": int(n_seeds),
        "nlos_multipath_prob": float(nlos_prob),
        "jacobian_verification": jac_audit,
        "methods": summary,
        "improvements": {
            "ate_reduction_vs_standard_ekf_pct": round(100.0 * (st_ate - gt_ate) / st_ate, 2),
            "ate_reduction_vs_imu_dr_pct": round(100.0 * (dr_ate - gt_ate) / dr_ate, 2),
        },
        "tunnel_preview": preview,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "verify_uwb_imu_jacobians",
    "run_uwb_imu_tunnel_benchmark",
]
