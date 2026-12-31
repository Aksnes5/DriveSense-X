"""Probabilistic Interacting Multiple Model (IMM) trajectory forecasting & conformal calibration.

Implements:
- 3-mode Bayesian Interacting Multiple Model (IMM) filter & multi-horizon Gaussian mixture
  forecaster (Constant Velocity, Constant Acceleration/Braking, Coordinated Turn/Maneuver)
- Finite-sample Split-Conformal Multi-Horizon Calibrator targeting nominal coverage at each
  horizon step without requiring neural network retraining
- Analytical Gaussian-mixture collision probability over future prediction horizons
- Standard probabilistic forecasting evaluation suite: ADE, FDE, minADE_K, minFDE_K, Gaussian NLL,
  empirical coverage, and 90% predictive ellipse area
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, cos, exp, isfinite, log, pi, sin, sqrt
from typing import Any, Iterable

import numpy as np


CHI2_2_90 = -2.0 * log(1.0 - 0.90)  # 4.605170185988092
MODE_NAMES = ("constant_velocity", "constant_acceleration", "coordinated_turn")


@dataclass(frozen=True)
class ModeForecast:
    mode: str
    probability: float
    means: np.ndarray        # (H, 2)
    covariances: np.ndarray  # (H, 2, 2)


@dataclass(frozen=True)
class MultiModalForecast:
    horizon: int
    dt_s: float
    modes: tuple[ModeForecast, ...]
    combined_means: np.ndarray        # (H, 2)
    combined_covariances: np.ndarray  # (H, 2, 2)

    def to_serializable(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "dt_s": self.dt_s,
            "mode_probabilities": {m.mode: round(float(m.probability), 4) for m in self.modes},
            "combined_means": self.combined_means.tolist(),
            "combined_covariances": self.combined_covariances.tolist(),
            "modes": [
                {"mode": m.mode, "probability": round(float(m.probability), 4), "means": m.means.tolist()}
                for m in self.modes
            ],
        }


def _ensure_spd(mat: np.ndarray, floor: float = 1e-5) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, floor)
    return (eigvecs * eigvals) @ eigvecs.T


def _transition_cv(dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant velocity in 6D state [x, y, vx, vy, ax, ay] (decays acceleration strongly)."""
    f = np.eye(6, dtype=np.float64)
    f[0, 2] = dt
    f[1, 3] = dt
    f[4, 4] = exp(-dt / 0.15)
    f[5, 5] = exp(-dt / 0.15)
    sigma_a = 0.65
    g = np.array([
        [0.5 * dt * dt, 0.0],
        [0.0, 0.5 * dt * dt],
        [dt, 0.0],
        [0.0, dt],
        [0.2, 0.0],
        [0.0, 0.2],
    ], dtype=np.float64)
    q = (sigma_a ** 2) * (g @ g.T) + np.diag([1e-4, 1e-4, 1e-3, 1e-3, 1e-2, 1e-2])
    return f, q


def _transition_ca(dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Constant acceleration / braking in 6D state [x, y, vx, vy, ax, ay]."""
    f = np.eye(6, dtype=np.float64)
    f[0, 2] = dt
    f[1, 3] = dt
    f[0, 4] = 0.5 * dt * dt
    f[1, 5] = 0.5 * dt * dt
    f[2, 4] = dt
    f[3, 5] = dt
    # Mild damping prevents runaway unphysical acceleration at long horizons
    f[4, 4] = exp(-dt / 2.2)
    f[5, 5] = exp(-dt / 2.2)
    sigma_j = 1.8  # jerk std [m/s^3]
    g = np.array([
        [(dt ** 3) / 6.0, 0.0],
        [0.0, (dt ** 3) / 6.0],
        [0.5 * dt * dt, 0.0],
        [0.0, 0.5 * dt * dt],
        [dt, 0.0],
        [0.0, dt],
    ], dtype=np.float64)
    q = (sigma_j ** 2) * (g @ g.T) + np.diag([1e-4, 1e-4, 1e-3, 1e-3, 5e-2, 5e-2])
    return f, q


def _transition_ct(dt: float, turn_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Coordinated Turn / lateral maneuver model in 6D state."""
    f = np.eye(6, dtype=np.float64)
    w = float(np.clip(turn_rate, -1.2, 1.2))
    if abs(w) < 1e-3:
        f[0, 2] = dt
        f[1, 3] = dt
    else:
        sw, cw = sin(w * dt), cos(w * dt)
        f[0, 2] = sw / w
        f[0, 3] = -(1.0 - cw) / w
        f[1, 2] = (1.0 - cw) / w
        f[1, 3] = sw / w
        f[2, 2] = cw
        f[2, 3] = -sw
        f[3, 2] = sw
        f[3, 3] = cw
    f[4, 4] = exp(-dt / 0.4)
    f[5, 5] = exp(-dt / 0.4)
    sigma_m = 1.65
    g = np.array([
        [0.5 * dt * dt, 0.0],
        [0.0, 0.5 * dt * dt],
        [dt, 0.0],
        [0.0, dt],
        [0.5, 0.0],
        [0.0, 0.5],
    ], dtype=np.float64)
    q = (sigma_m ** 2) * (g @ g.T) + np.diag([1e-4, 1e-4, 5e-3, 5e-3, 5e-2, 5e-2])
    return f, q


class IMMForecaster:
    """3-Mode Bayesian Interacting Multiple Model filter & Gaussian-mixture forecaster."""

    def __init__(
        self,
        *,
        meas_noise_std: float = 0.30,
        transition_matrix: np.ndarray | None = None,
        initial_probs: tuple[float, float, float] = (0.50, 0.30, 0.20),
    ):
        if not isfinite(meas_noise_std) or meas_noise_std <= 0:
            raise ValueError("Measurement noise std must be positive")
        self.r_mat = np.eye(2, dtype=np.float64) * (float(meas_noise_std) ** 2)
        self.h_mat = np.zeros((2, 6), dtype=np.float64)
        self.h_mat[0, 0] = 1.0
        self.h_mat[1, 1] = 1.0
        if transition_matrix is None:
            self.pi_mat = np.array([
                [0.86, 0.08, 0.06],
                [0.10, 0.84, 0.06],
                [0.10, 0.06, 0.84],
            ], dtype=np.float64)
        else:
            self.pi_mat = np.asarray(transition_matrix, dtype=np.float64)
            if self.pi_mat.shape != (3, 3) or not np.allclose(self.pi_mat.sum(axis=1), 1.0, atol=1e-6):
                raise ValueError("IMM transition matrix must be row-stochastic of shape (3, 3)")
        probs = np.asarray(initial_probs, dtype=np.float64)
        if probs.shape != (3,) or np.any(probs <= 0):
            raise ValueError("Initial mode probabilities must be 3 positive numbers")
        self.initial_probs = probs / probs.sum()

    def _estimate_turn_rate(self, times: np.ndarray, positions: np.ndarray) -> float:
        """Estimate yaw turn rate omega = (vx*ay - vy*ax) / (vx^2 + vy^2) via WLS quadratic fit.

        Fitting a 2D quadratic polynomial over the recent trajectory window avoids the
        1/dt^2 noise amplification of adjacent finite differences on noisy track positions.
        """
        n = len(times)
        if n < 4:
            return 0.0
        # Use up to the last 10 observations anchored at t_end = 0
        w_len = min(n, 10)
        t_rel = times[-w_len:] - times[-1]
        pts = positions[-w_len:]
        if float(t_rel[-1] - t_rel[0]) < 0.25:
            return 0.0
        # Design matrix [1, t, 0.5*t^2] with mild recency weighting
        weights = np.exp(0.35 * t_rel)
        design = np.column_stack((np.ones(w_len), t_rel, 0.5 * (t_rel ** 2)))
        dw = design * weights[:, None]
        try:
            cx, *_ = np.linalg.lstsq(dw, pts[:, 0] * weights, rcond=None)
            cy, *_ = np.linalg.lstsq(dw, pts[:, 1] * weights, rcond=None)
        except np.linalg.LinAlgError:
            return 0.0
        vx, ax = float(cx[1]), float(cx[2])
        vy, ay = float(cy[1]), float(cy[2])
        speed_sq = vx * vx + vy * vy
        if speed_sq < 0.8:
            return 0.0
        omega = (vx * ay - vy * ax) / speed_sq
        return float(np.clip(omega, -0.75, 0.75))

    def filter_history(self, times: Iterable[float], positions: Iterable[Iterable[float]]) -> dict[str, Any]:
        """Run the full IMM filtering pass over a timestamped 2D trajectory history."""
        ts = np.asarray(list(times), dtype=np.float64)
        pos = np.asarray(list(positions), dtype=np.float64)
        if ts.ndim != 1 or pos.ndim != 2 or pos.shape[1] != 2 or len(ts) != len(pos) or len(ts) < 2:
            raise ValueError("IMM filter requires >= 2 paired (timestamp, [x, y]) observations")
        if not np.isfinite(ts).all() or not np.isfinite(pos).all():
            raise ValueError("History times and positions must be finite")
        if np.any(np.diff(ts) <= 0):
            raise ValueError("History timestamps must be strictly increasing")

        dt0 = float(ts[1] - ts[0])
        v0 = (pos[1] - pos[0]) / dt0
        a0 = np.zeros(2, dtype=np.float64)
        if len(ts) >= 3:
            dt1 = float(ts[2] - ts[1])
            v1 = (pos[2] - pos[1]) / dt1
            a0 = np.clip((v1 - v0) / max(0.5 * (dt0 + dt1), 1e-3), -5.0, 5.0)

        x0 = np.array([pos[0, 0], pos[0, 1], v0[0], v0[1], a0[0], a0[1]], dtype=np.float64)
        p0 = np.diag([1.0, 1.0, 4.0, 4.0, 4.0, 4.0])
        means = [x0.copy() for _ in range(3)]
        covs = [p0.copy() for _ in range(3)]
        mu = self.initial_probs.copy()

        for step in range(1, len(ts)):
            dt = float(ts[step] - ts[step - 1])
            z = pos[step]
            turn_rate = self._estimate_turn_rate(ts[: step + 1], pos[: step + 1])

            # 1. Interaction / Mixing
            c_bar = self.pi_mat.T @ mu
            c_bar = np.maximum(c_bar, 1e-9)
            mix_means = []
            mix_covs = []
            for j in range(3):
                w_ij = (self.pi_mat[:, j] * mu) / c_bar[j]
                mj = sum(w_ij[i] * means[i] for i in range(3))
                pj = np.zeros((6, 6), dtype=np.float64)
                for i in range(3):
                    diff = (means[i] - mj)[:, None]
                    pj += w_ij[i] * (covs[i] + diff @ diff.T)
                mix_means.append(mj)
                mix_covs.append(_ensure_spd(pj, floor=1e-5))

            # 2. Mode-matched Kalman prediction + update + Gaussian likelihood
            transitions = (_transition_cv(dt), _transition_ca(dt), _transition_ct(dt, turn_rate))
            likelihoods = np.zeros(3, dtype=np.float64)
            new_means, new_covs = [], []
            for j, (f_mat, q_mat) in enumerate(transitions):
                x_pred = f_mat @ mix_means[j]
                p_pred = _ensure_spd(f_mat @ mix_covs[j] @ f_mat.T + q_mat, floor=1e-5)
                innov = z - self.h_mat @ x_pred
                s_mat = _ensure_spd(self.h_mat @ p_pred @ self.h_mat.T + self.r_mat, floor=1e-5)
                s_inv = np.linalg.inv(s_mat)
                k_gain = p_pred @ self.h_mat.T @ s_inv
                x_upd = x_pred + k_gain @ innov
                i_kh = np.eye(6, dtype=np.float64) - k_gain @ self.h_mat
                # Joseph stabilized covariance update
                p_upd = _ensure_spd(i_kh @ p_pred @ i_kh.T + k_gain @ self.r_mat @ k_gain.T, floor=1e-5)

                det_s = max(float(np.linalg.det(s_mat)), 1e-12)
                d2 = float(innov @ s_inv @ innov)
                likelihoods[j] = exp(-0.5 * min(d2, 80.0)) / (2.0 * pi * sqrt(det_s))
                new_means.append(x_upd)
                new_covs.append(p_upd)

            # 3. Bayesian mode probability update
            unnorm = likelihoods * c_bar
            if float(unnorm.sum()) <= 1e-30:
                mu = c_bar / c_bar.sum()
            else:
                mu = unnorm / unnorm.sum()
            mu = np.maximum(mu, 1e-3)
            mu = mu / mu.sum()
            means, covs = new_means, new_covs

        return {
            "means": means,
            "covs": covs,
            "mode_probs": mu,
            "turn_rate": self._estimate_turn_rate(ts, pos),
        }

    def forecast(
        self,
        times: Iterable[float],
        positions: Iterable[Iterable[float]],
        *,
        horizon: int = 10,
        dt_s: float = 0.2,
        horizon_scales: np.ndarray | None = None,
    ) -> MultiModalForecast:
        """Produce H-step multi-modal probabilistic trajectory forecast with optional conformal scaling."""
        if (isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer))
                or horizon < 1 or not isfinite(dt_s) or dt_s <= 0):
            raise ValueError("Horizon must be >= 1 and dt_s positive")
        state = self.filter_history(times, positions)
        mu = state["mode_probs"]
        turn_rate = state["turn_rate"]
        scales = np.ones(horizon, dtype=np.float64) if horizon_scales is None else np.asarray(horizon_scales, dtype=np.float64)
        if scales.shape != (horizon,) or not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError(f"Expected positive finite horizon_scales of shape ({horizon},), got {scales.shape}")

        transitions = (_transition_cv(dt_s), _transition_ca(dt_s), _transition_ct(dt_s, turn_rate))
        mode_forecasts = []
        for j, (name, (f_mat, q_mat)) in enumerate(zip(MODE_NAMES, transitions)):
            x = state["means"][j].copy()
            p = state["covs"][j].copy()
            v_init = x[2:4].copy()
            v_init_norm = float(np.linalg.norm(v_init))
            m_means = np.zeros((horizon, 2), dtype=np.float64)
            m_covs = np.zeros((horizon, 2, 2), dtype=np.float64)
            for h in range(horizon):
                previous = x
                x = f_mat @ previous
                # Integrate only until the forward component of velocity reaches
                # zero. A full CA step followed by zeroing v can move backwards.
                if j == 1 and v_init_norm > 0.5 and np.dot(x[2:4], v_init) <= 0.0:
                    speed = float(previous[2:4] @ v_init)
                    if speed > 0.0:
                        stop = dt_s * speed / (speed - float(x[2:4] @ v_init))
                        x[:2] = previous[:2] + previous[2:4] * stop + 0.5 * previous[4:6] * stop**2
                    x[2:6] = 0.0
                p = _ensure_spd(f_mat @ p @ f_mat.T + q_mat, floor=1e-5)
                m_means[h] = x[:2]
                m_covs[h] = p[:2, :2]
            mode_forecasts.append(ModeForecast(name, float(mu[j]), m_means, m_covs))

        # Moment-matched combined Gaussian per horizon step
        comb_means = np.zeros((horizon, 2), dtype=np.float64)
        comb_covs = np.zeros((horizon, 2, 2), dtype=np.float64)
        for h in range(horizon):
            mean_h = sum(mf.probability * mf.means[h] for mf in mode_forecasts)
            cov_h = np.zeros((2, 2), dtype=np.float64)
            for mf in mode_forecasts:
                diff = (mf.means[h] - mean_h)[:, None]
                cov_h += mf.probability * (mf.covariances[h] + diff @ diff.T)
            comb_means[h] = mean_h
            comb_covs[h] = _ensure_spd(cov_h, floor=1e-5)

        result = MultiModalForecast(
            horizon=horizon,
            dt_s=dt_s,
            modes=tuple(mode_forecasts),
            combined_means=comb_means,
            combined_covariances=comb_covs,
        )
        return result if horizon_scales is None else _scale_forecast(result, scales)


def _validate_targets(forecasts, ground_truths):
    if not forecasts or len(forecasts) != len(ground_truths):
        raise ValueError("Expected nonempty paired forecasts and ground truths")
    horizon = forecasts[0].horizon
    for fc, target in zip(forecasts, ground_truths):
        xy = np.asarray(target, dtype=np.float64)
        if fc.horizon != horizon or xy.shape != (horizon, 2) or not np.isfinite(xy).all():
            raise ValueError("Expected finite (horizon, 2) targets and a common horizon")
    return horizon


class ConformalHorizonCalibrator:
    """Finite-sample Split-Conformal covariance scaling per forecast horizon step."""

    def __init__(self, target_coverage: float = 0.90, max_scale: float = 4.0):
        if not 0.0 < target_coverage < 1.0 or not isfinite(max_scale) or max_scale <= 0.5:
            raise ValueError("Invalid conformal target_coverage or max_scale")
        self.target_coverage = float(target_coverage)
        self.max_scale = float(max_scale)
        self.chi2_gate = -2.0 * log(1.0 - self.target_coverage)
        self.horizon_scales: np.ndarray | None = None

    def fit(self, forecasts: list[MultiModalForecast], ground_truths: list[np.ndarray]) -> np.ndarray:
        horizon = _validate_targets(forecasts, ground_truths)
        n = len(forecasts)
        scales = np.ones(horizon, dtype=np.float64)
        # Finite-sample conformal quantile level ceil((n + 1) * (1 - alpha)) / n
        q_idx = min(n - 1, int(np.ceil((n + 1) * self.target_coverage)) - 1)
        for h in range(horizon):
            scores = []
            for fc, gt in zip(forecasts, ground_truths):
                err = np.asarray(gt[h], dtype=np.float64) - fc.combined_means[h]
                d2 = float(err @ np.linalg.solve(fc.combined_covariances[h], err))
                scores.append(max(0.0, d2))
            scores.sort()
            q_val = scores[q_idx]
            scale = sqrt(max(q_val, 1e-6) / self.chi2_gate)
            scales[h] = float(np.clip(scale, 0.5, self.max_scale))
        self.horizon_scales = scales
        return scales

    def apply(self, forecast: MultiModalForecast) -> MultiModalForecast:
        if self.horizon_scales is None:
            raise ValueError("Call fit() before applying conformal horizon calibration")
        if len(self.horizon_scales) != forecast.horizon:
            raise ValueError("Calibrator horizon does not match forecast horizon")
        return _scale_forecast(forecast, self.horizon_scales)


def _scale_forecast(forecast: MultiModalForecast, scales: np.ndarray) -> MultiModalForecast:
    """Calibrate the combined ellipse as well as each mode after moment matching."""
    s2 = scales ** 2
    scaled_modes = tuple(
        ModeForecast(
            m.mode,
            m.probability,
            m.means.copy(),
            np.stack([_ensure_spd(m.covariances[h] * s2[h]) for h in range(forecast.horizon)]),
        )
        for m in forecast.modes
    )
    scaled_comb = np.stack([_ensure_spd(forecast.combined_covariances[h] * s2[h]) for h in range(forecast.horizon)])
    return MultiModalForecast(
        horizon=forecast.horizon,
        dt_s=forecast.dt_s,
        modes=scaled_modes,
        combined_means=forecast.combined_means.copy(),
        combined_covariances=scaled_comb,
    )


def _disk_gaussian_prob(mean_xy: np.ndarray, cov_2x2: np.ndarray, radius_m: float) -> float:
    """Deterministic polar quadrature for P(||X|| <= R) where X ~ N(mean_xy, cov_2x2)."""
    dist = float(np.linalg.norm(mean_xy))
    max_std = sqrt(max(float(np.linalg.eigvalsh(cov_2x2)[-1]), 1e-9))
    if dist > radius_m + 5.5 * max_std:
        return 0.0
    # 5 radial x 12 angular midpoint cells inside disk of radius R
    n_r, n_th = 6, 12
    dr = radius_m / n_r
    dth = 2.0 * pi / n_th
    r_mids = (np.arange(n_r) + 0.5) * dr
    th_mids = (np.arange(n_th) + 0.5) * dth
    rr, tt = np.meshgrid(r_mids, th_mids, indexing="ij")
    pts = np.stack((rr * np.cos(tt), rr * np.sin(tt)), axis=-1).reshape(-1, 2)
    cell_areas = (rr * dr * dth).reshape(-1)
    diff = pts - mean_xy[None, :]
    inv_cov = np.linalg.inv(cov_2x2)
    det_cov = max(float(np.linalg.det(cov_2x2)), 1e-12)
    quad = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
    pdf = np.exp(-0.5 * np.minimum(quad, 80.0)) / (2.0 * pi * sqrt(det_cov))
    return float(np.clip(np.sum(pdf * cell_areas), 0.0, 1.0))


def collision_probability_horizon(
    forecast_a: MultiModalForecast,
    forecast_b: MultiModalForecast,
    *,
    collision_radius_m: float = 2.2,
) -> dict[str, Any]:
    """Compute time-indexed multi-modal collision probability P_coll(t + h*dt) across all mode pairs."""
    if not isfinite(collision_radius_m) or collision_radius_m <= 0:
        raise ValueError("collision_radius_m must be finite and positive")
    if not np.isclose(forecast_a.dt_s, forecast_b.dt_s, atol=0, rtol=1e-9):
        raise ValueError("Collision forecasts require the same time step")
    horizon = min(forecast_a.horizon, forecast_b.horizon)
    probs = []
    min_seps = []
    for h in range(horizon):
        p_h = 0.0
        for ma in forecast_a.modes:
            for mb in forecast_b.modes:
                rel_mean = mb.means[h] - ma.means[h]
                rel_cov = _ensure_spd(ma.covariances[h] + mb.covariances[h], floor=1e-4)
                p_h += ma.probability * mb.probability * _disk_gaussian_prob(rel_mean, rel_cov, collision_radius_m)
        probs.append(float(np.clip(p_h, 0.0, 1.0)))
        min_seps.append(float(np.linalg.norm(forecast_b.combined_means[h] - forecast_a.combined_means[h])))

    peak_idx = int(np.argmax(probs)) if probs else 0
    return {
        "horizon_probabilities": probs,
        "expected_separations_m": min_seps,
        "max_collision_probability": probs[peak_idx] if probs else 0.0,
        "peak_risk_step": peak_idx + 1,
        "peak_risk_time_s": round((peak_idx + 1) * forecast_a.dt_s, 3),
        "cumulative_collision_risk": float(1.0 - np.prod([1.0 - p for p in probs])) if probs else 0.0,
    }


def evaluate_probabilistic_forecaster(
    forecasts: list[MultiModalForecast],
    ground_truths: list[np.ndarray],
    *,
    coverage_level: float = 0.90,
) -> dict[str, Any]:
    """Evaluate ADE, FDE, minADE_K, minFDE_K, Gaussian NLL, empirical coverage & ellipse area."""
    if not 0 < coverage_level < 1:
        raise ValueError("coverage_level must be in (0, 1)")
    horizon = _validate_targets(forecasts, ground_truths)
    gate = -2.0 * log(1.0 - coverage_level)
    ades, fdes, min_ades, min_fdes, nlls, areas = [], [], [], [], [], []
    hits_by_h = [[] for _ in range(horizon)]

    for fc, gt in zip(forecasts, ground_truths):
        gt_arr = np.asarray(gt, dtype=np.float64)
        errs = np.linalg.norm(gt_arr - fc.combined_means, axis=1)
        ades.append(float(np.mean(errs)))
        fdes.append(float(errs[-1]))

        mode_ades = [float(np.mean(np.linalg.norm(gt_arr - m.means, axis=1))) for m in fc.modes]
        mode_fdes = [float(np.linalg.norm(gt_arr[-1] - m.means[-1])) for m in fc.modes]
        min_ades.append(min(mode_ades))
        min_fdes.append(min(mode_fdes))

        for h in range(horizon):
            diff = gt_arr[h] - fc.combined_means[h]
            cov = fc.combined_covariances[h]
            d2 = float(diff @ np.linalg.solve(cov, diff))
            det = max(float(np.linalg.det(cov)), 1e-12)
            nlls.append(0.5 * (d2 + log(det) + 2.0 * log(2.0 * pi)))
            hits_by_h[h].append(d2 <= gate)
            areas.append(float(pi * sqrt(det) * gate))

    per_h_cov = [float(np.mean(col)) for col in hits_by_h]
    return {
        "samples": len(forecasts),
        "horizon": horizon,
        "ADE_m": float(np.mean(ades)),
        "FDE_m": float(np.mean(fdes)),
        "minADE_K_m": float(np.mean(min_ades)),
        "minFDE_K_m": float(np.mean(min_fdes)),
        "gaussian_nll": float(np.mean(nlls)),
        "empirical_coverage": float(np.mean(per_h_cov)),
        "coverage_by_horizon": per_h_cov,
        "mean_ellipse_area_m2": float(np.mean(areas)),
    }


def benchmark_maneuver_forecasting(seed: int = 19) -> dict[str, Any]:
    """Compare CV vs. IMM-Raw vs. IMM-Conformal on mixed cruising, braking & turning road trajectories."""
    rng = np.random.default_rng(seed)
    dt = 0.2
    hist_len, horizon = 8, 10
    total_len = hist_len + horizon

    def _gen_dataset(n_traj: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        data = []
        for idx in range(n_traj):
            kind = idx % 3
            ts = np.arange(total_len, dtype=np.float64) * dt
            pos = np.zeros((total_len, 2), dtype=np.float64)
            vx = float(rng.uniform(7.0, 14.0))
            vy = 0.0
            ax = 0.0
            yaw_rate = 0.0
            if kind == 1:
                # Hard braking approaching signalized intersection
                ax = float(rng.uniform(-3.2, -1.6))
            elif kind == 2:
                # Intersection turn / lane change maneuver
                yaw_rate = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.35))
            x, y = 0.0, 0.0
            for k in range(total_len):
                pos[k] = [x, y]
                if kind == 1 and k >= 3:
                    vx = max(0.0, vx + ax * dt)
                elif kind == 2 and k >= 3:
                    c, s = cos(yaw_rate * dt), sin(yaw_rate * dt)
                    vx, vy = c * vx - s * vy, s * vx + c * vy
                x += vx * dt
                y += vy * dt
            noisy_hist = pos[:hist_len] + rng.normal(0.0, 0.25, size=(hist_len, 2))
            data.append((ts[:hist_len], noisy_hist, pos[hist_len:]))
        return data

    cal_set = _gen_dataset(60)
    eval_set = _gen_dataset(90)

    imm = IMMForecaster(meas_noise_std=0.28)
    # Single-mode CV baseline uses identical measurement noise with 99.8% weight on CV mode
    cv_only = IMMForecaster(
        meas_noise_std=0.28,
        transition_matrix=np.array([[0.998, 0.001, 0.001], [0.998, 0.001, 0.001], [0.998, 0.001, 0.001]]),
        initial_probs=(0.998, 0.001, 0.001),
    )

    cal_fcs = [imm.forecast(t, h, horizon=horizon, dt_s=dt) for t, h, _ in cal_set]
    cal_gts = [gt for _, _, gt in cal_set]
    calibrator = ConformalHorizonCalibrator(target_coverage=0.90)
    scales = calibrator.fit(cal_fcs, cal_gts)

    cv_fcs = [cv_only.forecast(t, h, horizon=horizon, dt_s=dt) for t, h, _ in eval_set]
    imm_raw_fcs = [imm.forecast(t, h, horizon=horizon, dt_s=dt) for t, h, _ in eval_set]
    imm_cal_fcs = [calibrator.apply(fc) for fc in imm_raw_fcs]
    eval_gts = [gt for _, _, gt in eval_set]

    return {
        "horizon_steps": horizon,
        "dt_s": dt,
        "conformal_scales": [round(float(s), 4) for s in scales],
        "cv_baseline": evaluate_probabilistic_forecaster(cv_fcs, eval_gts),
        "imm_raw": evaluate_probabilistic_forecaster(imm_raw_fcs, eval_gts),
        "imm_conformal": evaluate_probabilistic_forecaster(imm_cal_fcs, eval_gts),
    }
