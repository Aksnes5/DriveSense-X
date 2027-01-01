"""Nonlinear 5-State CTRA Extended Kalman Filter with Polar Doppler Radar Fusion & Chi-Square Outlier Gating.

Implements canonical autonomous-driving nonlinear sensor fusion in pure NumPy:
  - **5-State Nonlinear CTRV/CTRA Process Model**: ``x = [px, py, v, psi, omega]^T`` with
    exact singularity-free curved-arc integration (switching smoothly to the exact Taylor limit
    when ``|omega| < 1e-4 rad/s``) and exact analytical Jacobian ``F_k = df/dx``.
  - **Heterogeneous Asynchronous Multi-Sensor Fusion**:
      1. 20 Hz LiDAR Cartesian 2D position ``[px, py]``
      2. 10 Hz Automotive Polar Doppler Radar ``[range, bearing, radial_velocity]`` with exact
         analytical 3x5 Jacobian ``H_radar = dh/dx`` and angle-wrapped bearing innovation
      3. 5 Hz Monocular Camera heading cue ``[psi]``
  - **Numerical Stability & Robustness**:
      - Joseph-form covariance update ``(I - K H) P (I - K H)^T + K R K^T`` guaranteeing
        symmetric positive-definite ``P`` across hundreds of updates.
      - Chi-Square (``chi^2``) Mahalanobis innovation gating rejecting multipath radar/LiDAR
        glitches before they corrupt the vehicle state.
      - Normalized Innovation Squared (NIS) statistical consistency check against theoretical
        95% chi-square quantiles.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

# Theoretical 99% chi-square rejection gates for 1, 2, 3 measurement DoF
CHI2_GATE_99: dict[int, float] = {1: 6.635, 2: 9.210, 3: 11.345}
# Theoretical 95% chi-square consistency bounds (NIS calibration check)
CHI2_CONSISTENCY_95: dict[int, float] = {1: 3.841, 2: 5.991, 3: 7.815}


def _wrap_angle(rad: float) -> float:
    return float((rad + math.pi) % (2.0 * math.pi) - math.pi)


def _vector(value, size):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"Expected {size} finite components")
    return vector


def _covariance(value, size, *, initial=False):
    matrix = np.asarray(value, dtype=np.float64)
    if (matrix.shape != (size, size) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=0, atol=1e-10)):
        raise ValueError(f"Expected a finite symmetric {size}x{size} covariance")
    matrix = (matrix + matrix.T) / 2
    smallest = np.linalg.eigvalsh(matrix)[0]
    if smallest < 0 or (not initial and smallest == 0):
        raise ValueError("Invalid state or measurement covariance")
    return matrix


def ctra_predict_state_and_jacobian(x: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact singularity-free 5-state CTRV/CTRA motion transition and analytical Jacobian ``F = df/dx``."""
    px, py, v, psi, omega = _vector(x, 5)
    if not math.isfinite(dt) or dt < 0:
        raise ValueError("Expected a finite nonnegative time interval")
    # Express the arc as a chord at the midpoint heading. Using the
    # dimensionless half-angle keeps both position and its yaw-rate
    # derivative continuous as the turn rate approaches zero.
    half = omega * dt / 2
    if abs(half) < 1e-3:
        sinc = 1 - half**2 / 6 + half**4 / 120
        slope = -half / 3 + half**3 / 30 - half**5 / 840
    else:
        sinc = math.sin(half) / half
        slope = (math.cos(half) - sinc) / half
    c, s = math.cos(psi + half), math.sin(psi + half)
    chord = v * dt * sinc
    px_n, py_n = px + chord * c, py + chord * s
    psi_n = _wrap_angle(psi + 2 * half)
    F = np.eye(5)
    F[0, 2], F[1, 2] = dt * sinc * c, dt * sinc * s
    F[0, 3], F[1, 3] = -chord * s, chord * c
    F[0, 4] = v * dt**2 / 2 * (slope * c - sinc * s)
    F[1, 4] = v * dt**2 / 2 * (slope * s + sinc * c)
    F[3, 4] = dt

    x_pred = np.array([px_n, py_n, v, psi_n, omega], dtype=np.float64)
    return x_pred, F


def radar_measurement_and_jacobian(
    x: np.ndarray,
    radar_origin_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear automotive polar Doppler radar model ``h(x) = [rho, phi, rho_dot]^T`` and exact 3x5 Jacobian."""
    px, py, v, psi, _ = [float(val) for val in x]
    dx = px - radar_origin_xy[0]
    dy = py - radar_origin_xy[1]
    r2 = max(1e-6, dx * dx + dy * dy)
    r = math.sqrt(r2)
    r3 = r * r2

    c_psi, s_psi = math.cos(psi), math.sin(psi)
    vx, vy = v * c_psi, v * s_psi
    phi = math.atan2(dy, dx)
    rho_dot = (dx * vx + dy * vy) / r

    h = np.array([r, phi, rho_dot], dtype=np.float64)
    H = np.zeros((3, 5), dtype=np.float64)
    # drho / d[px, py]
    H[0, 0] = dx / r
    H[0, 1] = dy / r
    # dphi / d[px, py]
    H[1, 0] = -dy / r2
    H[1, 1] = dx / r2
    # drho_dot / d[px, py, v, psi]
    H[2, 0] = dy * (vx * dy - vy * dx) / r3
    H[2, 1] = dx * (vy * dx - vx * dy) / r3
    H[2, 2] = (dx * c_psi + dy * s_psi) / r
    H[2, 3] = v * (-dx * s_psi + dy * c_psi) / r
    return h, H


@dataclass
class CTRAEKFConfig:
    sigma_accel_mps2: float = 1.6
    sigma_yaw_accel_rad_s2: float = 0.55
    use_chi2_gating: bool = True
    gate_scale: float = 1.0

    def __post_init__(self):
        if (not math.isfinite(self.gate_scale) or self.gate_scale <= 0
                or any(not math.isfinite(s) or s < 0
                       for s in (self.sigma_accel_mps2, self.sigma_yaw_accel_rad_s2))):
            raise ValueError("Invalid gate scale or process noise")


class CTRAExtendedKalmanFilter:
    """5-State Nonlinear CTRA EKF with Joseph-form update, polar Doppler radar & chi-square gating."""

    def __init__(self, x0: np.ndarray, P0: np.ndarray, cfg: CTRAEKFConfig | None = None):
        self.x = _vector(x0, 5).copy()
        self.P = _covariance(P0, 5, initial=True)
        self.cfg = cfg or CTRAEKFConfig()
        self.nis_history: dict[str, list[float]] = {"lidar": [], "radar": [], "camera": []}
        self.accepted_updates = 0
        self.rejected_outliers = 0

    def predict(self, dt: float) -> None:
        if dt == 0:
            return
        psi = float(self.x[3])
        x_pred, F = ctra_predict_state_and_jacobian(self.x, dt)
        G = np.array(
            [
                [0.5 * dt * dt * math.cos(psi), 0.0],
                [0.5 * dt * dt * math.sin(psi), 0.0],
                [dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        Q_nu = np.diag([self.cfg.sigma_accel_mps2 ** 2, self.cfg.sigma_yaw_accel_rad_s2 ** 2])
        Q = G @ Q_nu @ G.T
        self.x = x_pred
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _joseph_update(
        self,
        sensor_name: str,
        y_innov: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
    ) -> tuple[bool, float]:
        y_innov = _vector(y_innov, H.shape[0])
        R = _covariance(R, H.shape[0])
        S = H @ self.P @ H.T + R
        nis = float(y_innov @ np.linalg.solve(S, y_innov))
        dof = len(y_innov)
        gate = CHI2_GATE_99[dof] * self.cfg.gate_scale

        if not math.isfinite(nis):
            raise ValueError("Nonfinite normalized innovation")
        # NIS is a pre-gate diagnostic. Accepted samples alone are a
        # truncated distribution and overstate apparent consistency.
        self.nis_history[sensor_name].append(nis)
        if self.cfg.use_chi2_gating and nis > gate:
            self.rejected_outliers += 1
            return False, nis

        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y_innov
        self.x[3] = _wrap_angle(float(self.x[3]))
        self.x[2] = max(0.0, float(self.x[2]))
        I5 = np.eye(5, dtype=np.float64)
        IKH = I5 - K @ H
        # Joseph stabilized covariance update guarantees symmetry & positive-definiteness
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.accepted_updates += 1
        return True, nis

    def update_lidar(self, z_xy: np.ndarray, R_lidar: np.ndarray) -> tuple[bool, float]:
        H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        y = _vector(z_xy, 2) - H @ self.x
        return self._joseph_update("lidar", y, H, R_lidar)

    def update_radar(
        self,
        z_polar: np.ndarray,
        R_radar: np.ndarray,
        radar_origin_xy: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[bool, float]:
        h, H = radar_measurement_and_jacobian(self.x, radar_origin_xy=radar_origin_xy)
        y = _vector(z_polar, 3) - h
        y[1] = _wrap_angle(float(y[1]))
        return self._joseph_update("radar", y, H, R_radar)

    def update_camera_yaw(self, z_yaw: float, R_cam: np.ndarray) -> tuple[bool, float]:
        H = np.array([[0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        y = np.array([_wrap_angle(float(z_yaw) - float(self.x[3]))], dtype=np.float64)
        return self._joseph_update("camera", y, H, R_cam)


class _LinearCVKalmanFilter:
    """Classical 4-state linear constant-velocity Kalman Filter baseline [px, py, vx, vy]."""

    def __init__(self, x0_4: np.ndarray, P0_4: np.ndarray, sigma_a: float = 2.0):
        self.x = np.asarray(x0_4, dtype=np.float64).copy()
        self.P = np.asarray(P0_4, dtype=np.float64).copy()
        self.sigma_a = sigma_a

    def predict(self, dt: float) -> None:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q = self.sigma_a ** 2
        dt2, dt3, dt4 = dt * dt, dt ** 3, dt ** 4
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update_lidar(self, z_xy: np.ndarray, R_lidar: np.ndarray) -> float:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        y = np.asarray(z_xy, dtype=np.float64) - H @ self.x
        S = H @ self.P @ H.T + R_lidar
        S_inv = np.linalg.inv(S)
        nis = float(y.T @ S_inv @ y)
        K = self.P @ H.T @ S_inv
        self.x = self.x + K @ y
        I4 = np.eye(4, dtype=np.float64)
        IKH = I4 - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_lidar @ K.T
        return nis


class CTRAUnscentedKalmanFilter:
    """5-State Nonlinear CTRA Unscented Kalman Filter (Merwe 2n+1=11 Sigma Points + Circular Mean + Chi2 Gate)."""

    def __init__(
        self,
        x0: np.ndarray,
        P0: np.ndarray,
        cfg: CTRAEKFConfig | None = None,
        *,
        alpha: float = 0.35,
        beta: float = 2.0,
        kappa: float = 0.0,
    ):
        self.x = _vector(x0, 5).copy()
        self.P = _covariance(P0, 5, initial=True)
        self.cfg = cfg or CTRAEKFConfig()
        self.n = 5
        if not all(map(math.isfinite, (alpha, beta, kappa))) or alpha <= 0 or kappa <= -self.n:
            raise ValueError("Invalid sigma point scaling")
        lam = alpha * alpha * (self.n + kappa) - self.n
        if self.n + lam <= 0 or not math.isfinite(lam):
            raise ValueError("Degenerate sigma points")
        self.gamma = math.sqrt(self.n + lam)
        self.wm = np.full(2 * self.n + 1, 0.5 / (self.n + lam), dtype=np.float64)
        self.wc = self.wm.copy()
        self.wm[0] = lam / (self.n + lam)
        self.wc[0] = self.wm[0] + (1.0 - alpha * alpha + beta)
        self.nis_history: dict[str, list[float]] = {"lidar": [], "radar": [], "camera": []}
        self.rejected_outliers = 0
        self.accepted_updates = 0

    def _sigma_points(self) -> np.ndarray:
        P_sym = 0.5 * (self.P + self.P.T) + 1e-9 * np.eye(self.n)
        try:
            L = np.linalg.cholesky(P_sym)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(P_sym)
            L = vecs @ np.diag(np.sqrt(np.maximum(vals, 1e-8)))
        sigmas = np.zeros((2 * self.n + 1, self.n), dtype=np.float64)
        sigmas[0] = self.x
        for i in range(self.n):
            col = self.gamma * L[:, i]
            sigmas[1 + i] = self.x + col
            sigmas[1 + self.n + i] = self.x - col
            sigmas[1 + i, 3] = _wrap_angle(float(sigmas[1 + i, 3]))
            sigmas[1 + self.n + i, 3] = _wrap_angle(float(sigmas[1 + self.n + i, 3]))
        return sigmas

    @staticmethod
    def _mean_state(sigmas: np.ndarray, wm: np.ndarray) -> np.ndarray:
        mean = wm @ sigmas
        # Exact circular mean for yaw state (index 3)
        sin_m = float(np.dot(wm, np.sin(sigmas[:, 3])))
        cos_m = float(np.dot(wm, np.cos(sigmas[:, 3])))
        mean[3] = math.atan2(sin_m, cos_m)
        return mean

    def predict(self, dt: float) -> None:
        if dt == 0:
            return
        sigmas = self._sigma_points()
        prop = np.zeros_like(sigmas)
        for i in range(len(sigmas)):
            prop[i], _ = ctra_predict_state_and_jacobian(sigmas[i], dt)
        x_mean = self._mean_state(prop, self.wm)

        psi = float(x_mean[3])
        G = np.array(
            [
                [0.5 * dt * dt * math.cos(psi), 0.0],
                [0.5 * dt * dt * math.sin(psi), 0.0],
                [dt, 0.0],
                [0.0, 0.5 * dt * dt],
                [0.0, dt],
            ],
            dtype=np.float64,
        )
        Q = G @ np.diag([self.cfg.sigma_accel_mps2 ** 2, self.cfg.sigma_yaw_accel_rad_s2 ** 2]) @ G.T
        P_new = Q.copy()
        for i in range(len(prop)):
            diff = prop[i] - x_mean
            diff[3] = _wrap_angle(float(diff[3]))
            P_new += self.wc[i] * np.outer(diff, diff)
        self.x = x_mean
        self.P = 0.5 * (P_new + P_new.T)

    def _ukf_update(
        self,
        sensor_name: str,
        z: np.ndarray,
        meas_fn: Any,
        R: np.ndarray,
        angle_indices: tuple[int, ...] = (),
    ) -> tuple[bool, float]:
        sigmas = self._sigma_points()
        z_sig = np.array([meas_fn(s) for s in sigmas], dtype=np.float64)
        z_pred = self.wm @ z_sig
        for a_idx in angle_indices:
            z_pred[a_idx] = math.atan2(
                float(np.dot(self.wm, np.sin(z_sig[:, a_idx]))),
                float(np.dot(self.wm, np.cos(z_sig[:, a_idx]))),
            )

        m = len(z_pred)
        z = _vector(z, m)
        S = _covariance(R, m)
        T_xz = np.zeros((self.n, m), dtype=np.float64)
        for i in range(len(sigmas)):
            dz = z_sig[i] - z_pred
            for a_idx in angle_indices:
                dz[a_idx] = _wrap_angle(float(dz[a_idx]))
            dx = sigmas[i] - self.x
            dx[3] = _wrap_angle(float(dx[3]))
            S += self.wc[i] * np.outer(dz, dz)
            T_xz += self.wc[i] * np.outer(dx, dz)

        S = 0.5 * (S + S.T)
        y_innov = _vector(z - z_pred, m)
        for a_idx in angle_indices:
            y_innov[a_idx] = _wrap_angle(float(y_innov[a_idx]))
        nis = float(y_innov @ np.linalg.solve(S, y_innov))
        gate = CHI2_GATE_99[m] * self.cfg.gate_scale
        if not math.isfinite(nis):
            raise ValueError("Nonfinite normalized innovation")
        # NIS is a pre-gate diagnostic. Accepted samples alone are a
        # truncated distribution and overstate apparent consistency.
        self.nis_history[sensor_name].append(nis)
        if self.cfg.use_chi2_gating and nis > gate:
            self.rejected_outliers += 1
            return False, nis

        K = np.linalg.solve(S, T_xz.T).T
        self.x = self.x + K @ y_innov
        self.x[3] = _wrap_angle(float(self.x[3]))
        self.x[2] = max(0.0, float(self.x[2]))
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        # Ensure strict PSD floor
        vals, vecs = np.linalg.eigh(self.P)
        if float(np.min(vals)) < 1e-8:
            self.P = vecs @ np.diag(np.maximum(vals, 1e-8)) @ vecs.T
        self.accepted_updates += 1
        return True, nis

    def update_lidar(self, z_xy: np.ndarray, R_lidar: np.ndarray) -> tuple[bool, float]:
        return self._ukf_update("lidar", z_xy, lambda s: s[:2], R_lidar)

    def update_radar(
        self,
        z_polar: np.ndarray,
        R_radar: np.ndarray,
        radar_origin_xy: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[bool, float]:
        return self._ukf_update(
            "radar",
            z_polar,
            lambda s: radar_measurement_and_jacobian(s, radar_origin_xy)[0],
            R_radar,
            angle_indices=(1,),
        )

    def update_camera_yaw(self, z_yaw: float, R_cam: np.ndarray) -> tuple[bool, float]:
        return self._ukf_update("camera", np.array([z_yaw]), lambda s: np.array([s[3]]), R_cam, angle_indices=(0,))


def run_ctra_ekf_sensor_fusion_benchmark(
    *,
    n_steps: int = 120,
    dt_s: float = 0.05,
    outlier_rate: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark Linear CV KF vs Ungated CTRA EKF vs Chi-Square Gated Multi-Sensor CTRA EKF."""
    if (not isinstance(n_steps, int) or n_steps <= 0 or not math.isfinite(dt_s)
            or dt_s <= 0 or not 0 <= outlier_rate <= 1):
        raise ValueError("Invalid sensor simulation length, time step or outlier probability")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    radar_origin = (0.0, -4.0)

    # 1. Generate realistic curved urban intersection left-turn + S-recovery ground-truth trajectory
    gt_states = np.zeros((n_steps, 5), dtype=np.float64)
    px, py, v, psi, omega = 12.0, 2.0, 9.5, 0.0, 0.0
    for k in range(n_steps):
        t = k * dt_s
        if 1.0 <= t < 3.1:
            omega = 0.52  # sharp intersection left turn
            a_long = -0.35
        elif 3.1 <= t < 4.7:
            omega = -0.44  # S-curve lane alignment
            a_long = 0.45
        else:
            omega = 0.0
            a_long = 0.0
        gt_states[k] = [px, py, v, psi, omega]
        x_next, _ = ctra_predict_state_and_jacobian(np.array([px, py, v, psi, omega]), dt_s)
        px, py, _, psi, _ = [float(val) for val in x_next]
        v = max(4.0, v + a_long * dt_s)

    # 2. Sensor noise covariances & asynchronous measurement generation with multipath glitches
    R_lidar = np.diag([0.22 ** 2, 0.22 ** 2])
    R_radar = np.diag([0.32 ** 2, math.radians(1.1) ** 2, 0.28 ** 2])
    R_cam = np.array([[math.radians(4.0) ** 2]])

    lidar_meas: list[tuple[np.ndarray, bool]] = []
    radar_meas: list[tuple[np.ndarray | None, bool]] = []
    cam_meas: list[tuple[float | None, bool]] = []

    total_outliers = 0
    for k in range(n_steps):
        st = gt_states[k]
        # 20 Hz LiDAR (every step)
        is_out_l = k >= 5 and bool(rng.random() < outlier_rate)
        z_l = st[:2] + rng.normal(0.0, 0.22, size=2)
        if is_out_l:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            mag = float(rng.uniform(4.0, 7.5))
            z_l = z_l + np.array([mag * math.cos(ang), mag * math.sin(ang)])
            total_outliers += 1
        lidar_meas.append((z_l, is_out_l))

        # 10 Hz Polar Doppler Radar (every 2nd step)
        if k % 2 == 0:
            is_out_r = k >= 6 and bool(rng.random() < outlier_rate)
            h_true, _ = radar_measurement_and_jacobian(st, radar_origin)
            z_r = h_true + np.array([
                float(rng.normal(0.0, 0.32)),
                float(rng.normal(0.0, math.radians(1.1))),
                float(rng.normal(0.0, 0.28)),
            ])
            if is_out_r:
                z_r[0] += float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 8.5))
                z_r[2] += float(rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 8.0))
                total_outliers += 1
            radar_meas.append((z_r, is_out_r))
        else:
            radar_meas.append((None, False))

        # 5 Hz Monocular Camera Heading (every 4th step)
        if k % 4 == 0:
            z_c = _wrap_angle(float(st[3]) + float(rng.normal(0.0, math.radians(4.0))))
            cam_meas.append((z_c, False))
        else:
            cam_meas.append((None, False))

    # 3. Run all 3 estimators on the EXACT same noisy asynchronous multi-sensor stream
    x0_ekf = gt_states[0] + np.array([0.2, -0.2, 0.3, 0.04, 0.0])
    P0_ekf = np.diag([0.5, 0.5, 1.0, 0.1, 0.2])
    x0_cv = np.array([x0_ekf[0], x0_ekf[1], x0_ekf[2] * math.cos(x0_ekf[3]), x0_ekf[2] * math.sin(x0_ekf[3])])
    P0_cv = np.diag([0.5, 0.5, 1.5, 1.5])

    kf_cv = _LinearCVKalmanFilter(x0_cv, P0_cv)
    ekf_raw = CTRAExtendedKalmanFilter(x0_ekf, P0_ekf, CTRAEKFConfig(use_chi2_gating=False))
    ekf_gated = CTRAExtendedKalmanFilter(x0_ekf, P0_ekf, CTRAEKFConfig(use_chi2_gating=True))
    ukf_gated = CTRAUnscentedKalmanFilter(x0_ekf, P0_ekf, CTRAEKFConfig(use_chi2_gating=True))

    est_cv = np.zeros((n_steps, 4), dtype=np.float64)
    est_raw = np.zeros((n_steps, 5), dtype=np.float64)
    est_gated = np.zeros((n_steps, 5), dtype=np.float64)
    est_ukf = np.zeros((n_steps, 5), dtype=np.float64)

    cv_nis: list[float] = []
    gated_tp_rej = 0
    gated_step_us: list[float] = []
    ukf_tp_rej = 0
    ukf_step_us: list[float] = []

    for k in range(n_steps):
        if k > 0:
            kf_cv.predict(dt_s)
            ekf_raw.predict(dt_s)

        z_l, is_out_l = lidar_meas[k]
        z_r, is_out_r = radar_meas[k]
        z_c, _ = cam_meas[k]

        cv_nis.append(kf_cv.update_lidar(z_l, R_lidar))
        ekf_raw.update_lidar(z_l, R_lidar)
        if z_r is not None:
            ekf_raw.update_radar(z_r, R_radar, radar_origin)
        if z_c is not None:
            ekf_raw.update_camera_yaw(z_c, R_cam)

        ts = time.perf_counter()
        if k > 0:
            ekf_gated.predict(dt_s)
        acc_l, _ = ekf_gated.update_lidar(z_l, R_lidar)
        if not acc_l and is_out_l:
            gated_tp_rej += 1
        if z_r is not None:
            acc_r, _ = ekf_gated.update_radar(z_r, R_radar, radar_origin)
            if not acc_r and is_out_r:
                gated_tp_rej += 1
        if z_c is not None:
            ekf_gated.update_camera_yaw(z_c, R_cam)
        gated_step_us.append((time.perf_counter() - ts) * 1e6)

        tu = time.perf_counter()
        if k > 0:
            ukf_gated.predict(dt_s)
        u_acc_l, _ = ukf_gated.update_lidar(z_l, R_lidar)
        if not u_acc_l and is_out_l:
            ukf_tp_rej += 1
        if z_r is not None:
            u_acc_r, _ = ukf_gated.update_radar(z_r, R_radar, radar_origin)
            if not u_acc_r and is_out_r:
                ukf_tp_rej += 1
        if z_c is not None:
            ukf_gated.update_camera_yaw(z_c, R_cam)
        ukf_step_us.append((time.perf_counter() - tu) * 1e6)

        est_cv[k] = kf_cv.x
        est_raw[k] = ekf_raw.x
        est_gated[k] = ekf_gated.x
        est_ukf[k] = ukf_gated.x

    def _summarize(pos_est: np.ndarray, vel_est: np.ndarray, yaw_est: np.ndarray, nis_lidar: list[float]) -> dict[str, Any]:
        pos_err = np.hypot(pos_est[:, 0] - gt_states[:, 0], pos_est[:, 1] - gt_states[:, 1])
        vel_err = np.abs(vel_est - gt_states[:, 2])
        yaw_err_deg = np.array([abs(math.degrees(_wrap_angle(float(ye - yg)))) for ye, yg in zip(yaw_est, gt_states[:, 3])])
        nis_arr = np.asarray(nis_lidar, dtype=np.float64)
        within_95 = float(np.mean(nis_arr <= CHI2_CONSISTENCY_95[2])) if len(nis_arr) else 0.0
        return {
            "pos_rmse_m": round(float(np.sqrt(np.mean(pos_err ** 2))), 4),
            "pos_max_err_m": round(float(np.max(pos_err)), 4),
            "vel_rmse_mps": round(float(np.sqrt(np.mean(vel_err ** 2))), 4),
            "yaw_rmse_deg": round(float(np.sqrt(np.mean(yaw_err_deg ** 2))), 3),
            "mean_lidar_nis": round(float(np.mean(nis_arr)) if len(nis_arr) else 0.0, 3),
            "lidar_nis_within_95_pct": round(within_95 * 100.0, 1),
        }

    cv_vel = np.hypot(est_cv[:, 2], est_cv[:, 3])
    cv_yaw = np.arctan2(est_cv[:, 3], est_cv[:, 2])
    m_cv = _summarize(est_cv[:, :2], cv_vel, cv_yaw, cv_nis)
    m_raw = _summarize(est_raw[:, :2], est_raw[:, 2], est_raw[:, 3], ekf_raw.nis_history["lidar"])
    m_gated = _summarize(est_gated[:, :2], est_gated[:, 2], est_gated[:, 3], ekf_gated.nis_history["lidar"])
    m_gated["outlier_recall_pct"] = round((gated_tp_rej / max(1, total_outliers)) * 100.0, 1)
    m_gated["false_rejection_count"] = int(ekf_gated.rejected_outliers - gated_tp_rej)
    m_gated["mean_step_us"] = round(float(np.mean(gated_step_us)), 1)

    m_ukf = _summarize(est_ukf[:, :2], est_ukf[:, 2], est_ukf[:, 3], ukf_gated.nis_history["lidar"])
    # Evaluate the nominal noise model on labelled, non-injected
    # measurements. Keep genuine false rejections in this denominator.
    # Labels are available to the synthetic benchmark only after filtering.
    clean = np.array([not injected for _, injected in lidar_meas], dtype=bool)
    for metrics, tracker in ((m_gated, ekf_gated), (m_ukf, ukf_gated)):
        innovations = np.asarray(tracker.nis_history["lidar"])
        metrics["lidar_nis_count"] = len(innovations)
        metrics["lidar_inlier_count"] = int(clean.sum())
        coverage = np.mean(innovations[clean] <= CHI2_CONSISTENCY_95[2])
        metrics["lidar_inlier_nis_within_95_pct"] = round(float(coverage * 100), 1)
    m_ukf["outlier_recall_pct"] = round((ukf_tp_rej / max(1, total_outliers)) * 100.0, 1)
    m_ukf["false_rejection_count"] = int(ukf_gated.rejected_outliers - ukf_tp_rej)
    m_ukf["mean_step_us"] = round(float(np.mean(ukf_step_us)), 1)

    return {
        "protocol": "drivesense-ctra-ekf-sensor-fusion-v2",
        "n_steps": n_steps,
        "dt_s": dt_s,
        "total_injected_outliers": int(total_outliers),
        "methods": {
            "linear_cv_kf_lidar_only": m_cv,
            "ctra_ekf_ungated": m_raw,
            "ctra_ekf_chi2_gated_ours": m_gated,
            "ctra_ukf_chi2_gated_ours": m_ukf,
        },
        "summary": {
            "pos_rmse_reduction_vs_cv_kf_pct": round((1.0 - m_gated["pos_rmse_m"] / max(1e-6, m_cv["pos_rmse_m"])) * 100.0, 1),
            "pos_rmse_reduction_vs_ungated_ekf_pct": round((1.0 - m_gated["pos_rmse_m"] / max(1e-6, m_raw["pos_rmse_m"])) * 100.0, 1),
            "yaw_rmse_reduction_vs_cv_kf_pct": round((1.0 - m_gated["yaw_rmse_deg"] / max(1e-6, m_cv["yaw_rmse_deg"])) * 100.0, 1),
            "outlier_rejection_recall_pct": m_gated["outlier_recall_pct"],
            "lidar_nis_within_95_pct": m_gated["lidar_nis_within_95_pct"],
            "lidar_inlier_nis_within_95_pct": m_gated["lidar_inlier_nis_within_95_pct"],
            "mean_step_us": m_gated["mean_step_us"],
            "ukf_pos_rmse_m": m_ukf["pos_rmse_m"],
            "ukf_mean_step_us": m_ukf["mean_step_us"],
        },
        "series": {
            "gt_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in gt_states[:, :2]],
            "cv_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in est_cv[:, :2]],
            "raw_ekf_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in est_raw[:, :2]],
            "gated_ekf_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in est_gated[:, :2]],
            "gated_ukf_xy": [[round(float(x), 2), round(float(y), 2)] for x, y in est_ukf[:, :2]],
            "gated_lidar_nis": [round(float(v), 3) for v in ekf_gated.nis_history["lidar"]],
            "gated_radar_nis": [round(float(v), 3) for v in ekf_gated.nis_history["radar"]],
        },
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


__all__ = [
    "CHI2_CONSISTENCY_95",
    "CHI2_GATE_99",
    "CTRAEKFConfig",
    "CTRAExtendedKalmanFilter",
    "CTRAUnscentedKalmanFilter",
    "ctra_predict_state_and_jacobian",
    "radar_measurement_and_jacobian",
    "run_ctra_ekf_sensor_fusion_benchmark",
]
