"""Heterogeneous Multi-Modal Camera + 4D mmWave Radar + Delayed RSU EKF with OOSM Retrodiction.

Addresses the fundamental sensing physics of real autonomous vehicles & roadside ITS nodes:
  1. **Monocular Camera**: Accurate lateral bearing, but quadratic range uncertainty
     (sigma_x ~ 0.25 + 0.0022 * r^2) that degrades sharply in rain/glare.
  2. **4D Automotive mmWave Radar**: Polar range ``r``, azimuth ``phi``, AND direct
     radial Doppler velocity ``r_dot = (px*vx + py*vy) / r`` — nonlinear measurement model
     fused via an Extended Kalman Filter (EKF) using the exact analytical 3x4 Jacobian!
  3. **Delayed Roadside RSU (OOSM — Out-of-Sequence Measurement)**: Arrives 120–280 ms late
     over wireless V2X. Instead of discarding late packets or naively fusing stale positions
     at the current timestamp (which causes lag bias!), maintains a bounded state-history
     ring buffer and performs exact **rewind-and-replay OOSM fusion**.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt
from typing import Any

import numpy as np


def _wrap_angle(theta: float) -> float:
    return float((theta + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class HeteroMeasurement:
    """Stamped heterogeneous sensor observation for a tracked road user."""

    timestamp_s: float
    modality: str  # "camera", "radar", "rsu_bev"
    z: np.ndarray  # camera/rsu: [x, y]; radar: [range, azimuth_rad, radial_vel_mps]
    R: np.ndarray  # 2x2 or 3x3 measurement covariance


def radar_measurement_model(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact nonlinear radar observation h(x) = [r, phi, r_dot] and 3x4 Jacobian H(x).

    State vector: x = [px, py, vx, vy]^T in sensor-ego coordinates.
    """
    px, py, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    r2 = max(px * px + py * py, 1e-4)
    r = sqrt(r2)
    r3 = r2 * r
    phi = atan2(py, px)
    r_dot = (px * vx + py * vy) / r

    # Analytical Jacobian d[r, phi, r_dot] / d[px, py, vx, vy]:
    #   dr/dpx = px/r,  dr/dpy = py/r
    #   dphi/dpx = -py/r^2,  dphi/dpy = px/r^2
    #   d(r_dot)/dpx = py*(vx*py - vy*px) / r^3
    #   d(r_dot)/dpy = px*(vy*px - vx*py) / r^3
    #   d(r_dot)/dvx = px/r,  d(r_dot)/dvy = py/r
    cross = vx * py - vy * px
    h_jac = np.array([
        [px / r, py / r, 0.0, 0.0],
        [-py / r2, px / r2, 0.0, 0.0],
        [(py * cross) / r3, -(px * cross) / r3, px / r, py / r],
    ], dtype=np.float64)
    return np.array([r, phi, r_dot], dtype=np.float64), h_jac


class HeterogeneousOOSMEKF:
    """Asynchronous Camera + Polar-Doppler Radar + Delayed-RSU EKF with exact OOSM replay."""

    def __init__(
        self,
        init_state: np.ndarray,
        init_cov: np.ndarray,
        init_time_s: float = 0.0,
        *,
        process_accel_std: float = 2.0,
        history_len: int = 20,
    ):
        self.process_accel_std = float(process_accel_std)
        self.x = np.asarray(init_state, dtype=np.float64).copy()
        self.P = np.asarray(init_cov, dtype=np.float64).copy()
        self.t = float(init_time_s)
        # Bounded checkpoint ring buffer storing (timestamp, x_prior, P_prior, list[HeteroMeasurement])
        self._history: deque[tuple[float, np.ndarray, np.ndarray, list[HeteroMeasurement]]] = deque(maxlen=history_len)
        self._history.append((self.t, self.x.copy(), self.P.copy(), []))
        self.last_nis: float = 0.0
        self.oosm_updates_applied: int = 0

    def _predict_state(self, x: np.ndarray, P: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if dt <= 1e-6:
            return x.copy(), P.copy()
        f_mat = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        q = self.process_accel_std ** 2
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        q_mat = q * np.array([
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ], dtype=np.float64)
        x_p = f_mat @ x
        p_p = f_mat @ P @ f_mat.T + q_mat
        return x_p, 0.5 * (p_p + p_p.T)

    def _apply_measurement(self, x: np.ndarray, P: np.ndarray, meas: HeteroMeasurement) -> tuple[np.ndarray, np.ndarray, float]:
        if meas.modality in ("camera", "rsu_bev"):
            h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
            innov = meas.z - h_mat @ x
        elif meas.modality == "radar":
            h_pred, h_mat = radar_measurement_model(x)
            innov = meas.z - h_pred
            innov[1] = _wrap_angle(float(innov[1]))
        else:
            raise ValueError(f"Unknown sensor modality: {meas.modality!r}")

        s_mat = h_mat @ P @ h_mat.T + meas.R
        s_inv = np.linalg.inv(s_mat)
        nis = float(innov @ s_inv @ innov)
        k_gain = P @ h_mat.T @ s_inv
        x_upd = x + k_gain @ innov
        i_kh = np.eye(4) - k_gain @ h_mat
        # Joseph stabilized covariance update preserves strict symmetry & positive definiteness
        p_upd = i_kh @ P @ i_kh.T + k_gain @ meas.R @ k_gain.T
        p_upd = 0.5 * (p_upd + p_upd.T)
        return x_upd, p_upd, nis

    def predict_to(self, timestamp_s: float) -> None:
        t_new = float(timestamp_s)
        if t_new > self.t + 1e-6:
            self.x, self.P = self._predict_state(self.x, self.P, t_new - self.t)
            self.t = t_new
            self._history.append((self.t, self.x.copy(), self.P.copy(), []))

    def update(self, meas: HeteroMeasurement, *, allow_oosm_replay: bool = True) -> float:
        """Fuse in-sequence or delayed out-of-sequence measurement and return NIS."""
        tm = float(meas.timestamp_s)
        if tm >= self.t - 1e-6:
            # Standard in-sequence update
            self.predict_to(tm)
            self.x, self.P, nis = self._apply_measurement(self.x, self.P, meas)
            self.last_nis = nis
            self._history[-1][3].append(meas)
            return nis

        # Out-of-Sequence Measurement (tm < self.t)
        if not allow_oosm_replay:
            # Naive baseline: fuse stale measurement directly at current time (causes lag error!)
            self.x, self.P, nis = self._apply_measurement(self.x, self.P, meas)
            self.last_nis = nis
            return nis

        # Find latest checkpoint at or before tm inside ring buffer and rewind-and-replay exactly
        hist_list = list(self._history)
        anchor_idx = -1
        for idx in range(len(hist_list) - 1, -1, -1):
            if hist_list[idx][0] <= tm + 1e-6:
                anchor_idx = idx
                break
        if anchor_idx < 0:
            # Measurement older than ring buffer -> safely ignore
            return 0.0

        # Collect all measurements from anchor_idx onward + insert delayed OOSM in chronological order
        t_cur, x_cur, p_cur, _ = hist_list[anchor_idx]
        x_cur, p_cur = x_cur.copy(), p_cur.copy()
        events: list[HeteroMeasurement] = [meas]
        for idx in range(anchor_idx, len(hist_list)):
            events.extend(hist_list[idx][3])
        events.sort(key=lambda m: m.timestamp_s)

        # Re-propagate through exact sorted timeline back to self.t
        target_t = self.t
        last_nis = 0.0
        new_tail: list[tuple[float, np.ndarray, np.ndarray, list[HeteroMeasurement]]] = []
        # Rebuild checkpoints cleanly from anchor_idx onward
        t_grid = sorted({t_cur, target_t} | {m.timestamp_s for m in events})
        ev_by_t: dict[float, list[HeteroMeasurement]] = {}
        for m in events:
            ev_by_t.setdefault(m.timestamp_s, []).append(m)

        for tg in t_grid:
            if tg > t_cur + 1e-6:
                x_cur, p_cur = self._predict_state(x_cur, p_cur, tg - t_cur)
                t_cur = tg
            x_prior, p_prior = x_cur.copy(), p_cur.copy()
            step_ms = ev_by_t.get(tg, [])
            for m in step_ms:
                x_cur, p_cur, nis = self._apply_measurement(x_cur, p_cur, m)
                if m is meas:
                    last_nis = nis
            new_tail.append((t_cur, x_prior, p_prior, step_ms))

        self.x, self.P, self.t = x_cur, p_cur, target_t
        self.last_nis = last_nis
        self.oosm_updates_applied += 1

        # Refresh ring buffer tail
        rebuilt = hist_list[:anchor_idx] + new_tail
        self._history = deque(rebuilt[-self._history.maxlen:], maxlen=self._history.maxlen)
        return last_nis


def benchmark_heterogeneous_oosm_fusion(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    rain_degradation: bool = True,
) -> dict[str, Any]:
    """Benchmark Camera-Only vs Radar-Only vs Naive Delayed Fusion vs OOSM Camera+Radar+RSU EKF.

    Tracks a braking & accelerating target (range 25..65 m) under rainy monocular camera
    range degradation (2.4x range jitter), 4D radar Doppler velocity measurements, and
    200 ms delayed wireless RSU BEV observations over 60 steps (12 s at 5 Hz).
    """
    dt = 0.2
    n_steps = 60
    rsu_delay_s = 0.20  # 1-frame / 200 ms V2X arrival latency
    modes = ("camera_only", "radar_only_ekf", "naive_delayed_fusion", "hetero_oosm_ekf_ours")
    per_mode: dict[str, list[dict[str, float]]] = {m: [] for m in modes}

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        # Generate nonlinear maneuvering ground truth (braking then accelerating + lateral lane drift)
        gt = np.zeros((n_steps, 4), dtype=np.float64)
        gt[0] = np.array([28.0, 2.2, 11.5, -0.35], dtype=np.float64)
        for k in range(1, n_steps):
            t = k * dt
            ax = -3.4 if 2.0 <= t < 5.0 else (2.2 if 6.0 <= t < 9.0 else 0.0)
            ay = 0.45 * sin(0.7 * t)
            vx_n = max(1.5, gt[k - 1, 2] + ax * dt)
            vy_n = gt[k - 1, 3] + ay * dt
            gt[k, 0] = gt[k - 1, 0] + 0.5 * (gt[k - 1, 2] + vx_n) * dt
            gt[k, 1] = gt[k - 1, 1] + 0.5 * (gt[k - 1, 3] + vy_n) * dt
            gt[k, 2] = vx_n
            gt[k, 3] = vy_n

        # Generate paired CRN measurements for all 3 modalities
        cam_ms, rad_ms, rsu_ms = [], [], []
        rain_fac = 2.4 if rain_degradation else 1.0
        for k in range(n_steps):
            t = k * dt
            px, py, vx, vy = gt[k]
            # 1. Monocular camera (quadratic range noise amplified by rain)
            sx_c = rain_fac * (0.25 + 0.0014 * (px ** 2))
            sy_c = 0.16 + 0.006 * px
            r_cam = np.diag([sx_c ** 2, sy_c ** 2])
            z_cam = np.array([px + rng.normal(0.0, sx_c), py + rng.normal(0.0, sy_c)])
            cam_ms.append(HeteroMeasurement(t, "camera", z_cam, r_cam))

            # 2. 4D mmWave radar (accurate range & Doppler r_dot, coarser azimuth angle)
            h_true, _ = radar_measurement_model(gt[k])
            s_r, s_phi, s_rdot = 0.25, 0.032, 0.18
            r_rad = np.diag([s_r ** 2, s_phi ** 2, s_rdot ** 2])
            z_rad = h_true + np.array([rng.normal(0.0, s_r), rng.normal(0.0, s_phi), rng.normal(0.0, s_rdot)])
            rad_ms.append(HeteroMeasurement(t, "radar", z_rad, r_rad))

            # 3. Roadside RSU BEV observation (sharp overhead accuracy, arrives 200 ms late!)
            s_rsu = 0.30
            r_rsu = np.diag([s_rsu ** 2, s_rsu ** 2])
            z_rsu = np.array([px + rng.normal(0.0, s_rsu), py + rng.normal(0.0, s_rsu)])
            rsu_ms.append(HeteroMeasurement(t, "rsu_bev", z_rsu, r_rsu))

        init_x = gt[0] + np.array([1.2, -0.4, -1.5, 0.2])
        init_p = np.diag([4.0, 1.5, 6.0, 2.0])

        for mode in modes:
            ekf = HeterogeneousOOSMEKF(init_x, init_p, init_time_s=0.0, process_accel_std=2.2)
            pos_sq, vel_sq = [], []
            for k in range(n_steps):
                t = k * dt
                ekf.predict_to(t)
                if mode == "camera_only":
                    ekf.update(cam_ms[k])
                elif mode == "radar_only_ekf":
                    ekf.update(rad_ms[k])
                elif mode == "naive_delayed_fusion":
                    ekf.update(cam_ms[k])
                    ekf.update(rad_ms[k])
                    # Delayed RSU packet arrives at k from k - 1 (200 ms old), naively fused as if current!
                    if k >= 1:
                        ekf.update(rsu_ms[k - 1], allow_oosm_replay=False)
                else:
                    ekf.update(cam_ms[k])
                    ekf.update(rad_ms[k])
                    # Delayed RSU packet arrives at k from k - 1 -> exact OOSM rewind-and-replay!
                    if k >= 1:
                        ekf.update(rsu_ms[k - 1], allow_oosm_replay=True)

                if k >= 5:
                    pos_sq.append((ekf.x[0] - gt[k, 0]) ** 2 + (ekf.x[1] - gt[k, 1]) ** 2)
                    vel_sq.append((ekf.x[2] - gt[k, 2]) ** 2 + (ekf.x[3] - gt[k, 3]) ** 2)

            per_mode[mode].append({
                "pos_rmse_m": sqrt(float(np.mean(pos_sq))),
                "vel_rmse_mps": sqrt(float(np.mean(vel_sq))),
                "oosm_replays": float(ekf.oosm_updates_applied),
            })

    summary = []
    for m in modes:
        runs = per_mode[m]
        summary.append({
            "fusion_mode": m,
            "n_seeds": len(seeds),
            "pos_rmse_m_mean": round(float(np.mean([r["pos_rmse_m"] for r in runs])), 3),
            "vel_rmse_mps_mean": round(float(np.mean([r["vel_rmse_mps"] for r in runs])), 3),
            "oosm_replays_mean": round(float(np.mean([r["oosm_replays"] for r in runs])), 1),
        })
    return {
        "protocol": "drivesense-hetero-oosm-ekf-v1",
        "rain_degradation": rain_degradation,
        "rsu_delay_ms": round(rsu_delay_s * 1000.0, 1),
        "summary": summary,
    }
