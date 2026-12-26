"""Online Adaptive Conformal Inference (ACI & AgACI) for Non-Stationary Road Distribution Shifts.

Standard split conformal prediction assumes i.i.d. / exchangeable data and silently loses
coverage whenever road conditions shift (e.g., sudden rain/glare noise spikes, sensor
degradation, or aggressive maneuvering). This module implements:
  1. **Online ACI** (Gibbs & Candes, NeurIPS 2021): dynamically updates the miscoverage
     level alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t)) over a sliding window of
     recent IMM Mahalanobis nonconformity scores, guaranteeing finite-sample long-run
     coverage |mean(err) - alpha| <= O(1 / (gamma * T)) under arbitrary distribution shift.
  2. **AgACI** (Zaffran et al., ICML 2022): aggregates a bank of multi-scale ACI experts
     (gamma in {0.01, 0.03, 0.08, 0.16}) via Exponentially Weighted Average (EWA) on the
     pinball loss so coverage recovers rapidly during sudden shocks while shrinking back
     to tight, efficient ellipses once nominal conditions resume.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, log, pi, sqrt
from typing import Any

import numpy as np

from ..forecasting_prob import IMMForecaster


@dataclass(frozen=True)
class ACIConfig:
    """Configuration for Online Adaptive Conformal Inference."""

    target_coverage: float = 0.90
    gamma: float = 0.06
    window_size: int = 45
    alpha_min: float = 0.002
    alpha_max: float = 0.45
    init_quantile: float = 2.15  # nominal sqrt(chi2_2(0.90)) = 2.146


def _pinball_loss(y: float, q: float, alpha: float) -> float:
    """Standard (1 - alpha)-quantile pinball loss."""
    diff = y - q
    return float((1.0 - alpha) * diff if diff >= 0.0 else -alpha * diff)


class AdaptiveConformalCalibrator:
    """Single-step-size Online Adaptive Conformal Inference (Gibbs & Candes 2021)."""

    def __init__(self, cfg: ACIConfig = ACIConfig()):
        if not 0.5 <= cfg.target_coverage < 0.999:
            raise ValueError("target_coverage must be in [0.5, 0.999)")
        if cfg.gamma <= 0.0:
            raise ValueError("ACI learning rate gamma must be positive")
        self.cfg = cfg
        self.alpha_target = 1.0 - cfg.target_coverage
        self.reset()

    def reset(self, seed_scores: np.ndarray | None = None) -> None:
        self.alpha_t = float(self.alpha_target)
        self._scores: deque[float] = deque(maxlen=self.cfg.window_size)
        if seed_scores is not None:
            for s in np.asarray(seed_scores, dtype=np.float64).ravel():
                self._scores.append(float(max(0.0, s)))
        self.n_steps = 0
        self.n_errors = 0

    def current_quantile(self) -> float:
        """Return current adaptive conformal multiplier q_t for Mahalanobis radius."""
        if len(self._scores) < 5:
            return float(self.cfg.init_quantile)
        arr = np.asarray(self._scores, dtype=np.float64)
        # Finite-sample conformal quantile level 1 - alpha_t
        q_lvl = float(np.clip(1.0 - self.alpha_t, 0.05, 0.995))
        q_val = float(np.quantile(arr, q_lvl, method="higher"))
        # If alpha_t hit floor (persistent extreme shock), smoothly inflate above window max
        if self.alpha_t <= self.cfg.alpha_min + 1e-6:
            q_val = max(q_val, float(np.max(arr)) * 1.12)
        return float(max(0.5, q_val))

    def update(self, nonconformity_score: float) -> dict[str, float]:
        """Evaluate coverage of ``nonconformity_score`` against q_t and adapt alpha_{t+1}."""
        s = float(max(0.0, nonconformity_score))
        q_t = self.current_quantile()
        err = 1.0 if s > q_t else 0.0
        self.n_steps += 1
        self.n_errors += int(err)

        # Gibbs & Candes online update
        self.alpha_t = float(np.clip(
            self.alpha_t + self.cfg.gamma * (self.alpha_target - err),
            self.cfg.alpha_min,
            self.cfg.alpha_max,
        ))
        self._scores.append(s)
        return {
            "q_t": q_t,
            "covered": 1.0 - err,
            "alpha_next": self.alpha_t,
            "pinball_loss": _pinball_loss(s, q_t, self.alpha_target),
        }


class AggregatedAdaptiveConformal:
    """Multi-Scale Aggregated ACI (AgACI, Zaffran et al. ICML 2022) via pinball-loss EWA."""

    def __init__(
        self,
        *,
        target_coverage: float = 0.90,
        gammas: tuple[float, ...] = (0.015, 0.04, 0.09, 0.18),
        window_size: int = 45,
        eta: float = 0.35,
    ):
        self.target_coverage = float(target_coverage)
        self.alpha_target = 1.0 - self.target_coverage
        self.gammas = tuple(float(g) for g in gammas)
        self.eta = float(eta)
        self.experts = [
            AdaptiveConformalCalibrator(
                ACIConfig(target_coverage=self.target_coverage, gamma=g, window_size=window_size)
            )
            for g in self.gammas
        ]
        self.weights = np.full(len(self.experts), 1.0 / len(self.experts), dtype=np.float64)

    def reset(self, seed_scores: np.ndarray | None = None) -> None:
        for exp_i in self.experts:
            exp_i.reset(seed_scores)
        self.weights = np.full(len(self.experts), 1.0 / len(self.experts), dtype=np.float64)

    def current_quantile(self) -> float:
        qs = np.array([e.current_quantile() for e in self.experts], dtype=np.float64)
        return float(np.dot(self.weights, qs))

    def update(self, nonconformity_score: float) -> dict[str, Any]:
        s = float(max(0.0, nonconformity_score))
        q_agg = self.current_quantile()
        covered = 1.0 if s <= q_agg else 0.0
        agg_pinball = _pinball_loss(s, q_agg, self.alpha_target)

        # Update every expert and reweight via Exponentially Weighted Average on pinball loss
        losses = np.zeros(len(self.experts), dtype=np.float64)
        for idx, expert in enumerate(self.experts):
            res = expert.update(s)
            losses[idx] = res["pinball_loss"]

        # Stabilized exponential weighting with small mixing floor (fixed-share) for regime recovery
        log_w = np.log(np.maximum(self.weights, 1e-12)) - self.eta * losses
        log_w -= float(np.max(log_w))
        w_new = np.exp(log_w)
        w_new /= float(np.sum(w_new))
        # Fixed-share mixing (0.04 uniform) prevents weight collapse across regime transitions
        self.weights = 0.96 * w_new + 0.04 * (1.0 / len(self.experts))

        return {
            "q_t": q_agg,
            "covered": covered,
            "pinball_loss": agg_pinball,
            "expert_weights": [round(float(w), 4) for w in self.weights],
        }


def benchmark_nonstationary_conformal_shift(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    target_coverage: float = 0.90,
) -> dict[str, Any]:
    """Benchmark IMM forecasting uncertainty across 4 abrupt non-stationary road regimes.

    320 online forecasting episodes (4 regimes x 80 steps each) evaluated at 1.0 s horizon:
      - Regime 0 (0..79):   Clear dry cruising (matches static calibration split)
      - Regime 1 (80..159): Heavy rain + sensor glare shock (2.7x noise + sudden braking)
      - Regime 2 (160..239): Aggressive urban lane-weaving maneuvers (2.2x lateral acceleration)
      - Regime 3 (240..319): Return to clear arterial cruising (tests interval recovery tightness)

    Compares:
      1. ``raw_gaussian_imm``: uncalibrated analytical chi^2(0.90) ellipse
      2. ``static_split_conformal``: frozen quantile calibrated on Regime 0 dry data
      3. ``online_aci``: single-gamma Gibbs & Candes Adaptive Conformal Inference
      4. ``online_agaci``: multi-scale EWA Aggregated Adaptive Conformal Inference
    """
    dt = 0.2
    hist_len = 6
    horizon = 5  # 1.0 s lookahead
    chi2_90_radius = sqrt(-2.0 * log(1.0 - target_coverage))
    methods = ("raw_gaussian_imm", "static_split_conformal", "online_aci", "online_agaci")
    per_method: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rep_trace: dict[str, Any] = {}

    imm = IMMForecaster(meas_noise_std=0.20)

    def _sample_episode(rng: np.random.Generator, regime: int) -> tuple[float, float]:
        """Generate one real IMM forecast episode and return ``(mahalanobis_score, base_ellipse_area_m2)``."""
        ts = np.arange(hist_len + horizon, dtype=np.float64) * dt
        pos = np.zeros((hist_len + horizon, 2), dtype=np.float64)
        v0 = float(rng.uniform(7.5, 11.5))

        if regime in (0, 3):
            meas_std = 0.16
            ax = float(rng.normal(0.0, 0.35))
            ay = float(rng.normal(0.0, 0.12))
            for k in range(1, len(ts)):
                t = ts[k]
                pos[k, 0] = v0 * t + 0.5 * ax * (t ** 2)
                pos[k, 1] = 0.5 * ay * (t ** 2)
        elif regime == 1:
            # Rain + glare sensor noise spike + unannounced hard braking after observation window
            meas_std = 0.48
            dec = float(rng.uniform(-4.4, -2.6))
            vx = v0
            for k in range(1, len(ts)):
                a_now = dec if k >= hist_len else float(rng.normal(0.0, 0.4))
                vx_n = max(0.0, vx + a_now * dt)
                pos[k, 0] = pos[k - 1, 0] + 0.5 * (vx + vx_n) * dt
                pos[k, 1] = pos[k - 1, 1] + float(rng.normal(0.0, 0.08))
                vx = vx_n
        else:
            # Aggressive lane-weave / sharp evasive turn initiating right at forecast boundary
            meas_std = 0.32
            lat_a = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.2, 3.6))
            for k in range(1, len(ts)):
                pos[k, 0] = v0 * ts[k]
                t_post = max(0.0, ts[k] - ts[hist_len - 1])
                pos[k, 1] = 0.5 * lat_a * (t_post ** 2)

        obs_hist = pos[:hist_len] + rng.normal(0.0, meas_std, size=(hist_len, 2))
        fc = imm.forecast(ts[:hist_len], obs_hist, horizon=horizon, dt_s=dt)
        mu = fc.combined_means[-1]
        cov = fc.combined_covariances[-1]
        gt = pos[-1]
        diff = gt - mu
        maha = sqrt(max(0.0, float(diff @ np.linalg.solve(cov, diff))))
        base_area = pi * sqrt(max(float(np.linalg.det(cov)), 1e-12))
        return maha, base_area

    for sd_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        # Dry calibration split (60 episodes in Regime 0)
        cal_scores = np.array([_sample_episode(rng, 0)[0] for _ in range(60)], dtype=np.float64)
        static_q = float(np.quantile(cal_scores, min(0.99, (len(cal_scores) + 1) * target_coverage / len(cal_scores)), method="higher"))

        # Shared online test stream (320 steps: 4 regimes x 80 steps)
        stream_regimes = [0] * 80 + [1] * 80 + [2] * 80 + [3] * 80
        stream_data = [_sample_episode(rng, reg) for reg in stream_regimes]

        aci = AdaptiveConformalCalibrator(ACIConfig(target_coverage=target_coverage, gamma=0.07, window_size=40))
        aci.reset(cal_scores[-40:])
        agaci = AggregatedAdaptiveConformal(target_coverage=target_coverage, window_size=40)
        agaci.reset(cal_scores[-40:])

        traces: dict[str, dict[str, list[float]]] = {
            m: {"cov": [], "q": [], "area": [], "pinball": []} for m in methods
        }

        for score, base_area in stream_data:
            # 1. Raw Gaussian chi2(0.90)
            c_raw = 1.0 if score <= chi2_90_radius else 0.0
            traces["raw_gaussian_imm"]["cov"].append(c_raw)
            traces["raw_gaussian_imm"]["q"].append(chi2_90_radius)
            traces["raw_gaussian_imm"]["area"].append(base_area * (chi2_90_radius ** 2))
            traces["raw_gaussian_imm"]["pinball"].append(_pinball_loss(score, chi2_90_radius, 1.0 - target_coverage))

            # 2. Static split conformal
            c_st = 1.0 if score <= static_q else 0.0
            traces["static_split_conformal"]["cov"].append(c_st)
            traces["static_split_conformal"]["q"].append(static_q)
            traces["static_split_conformal"]["area"].append(base_area * (static_q ** 2))
            traces["static_split_conformal"]["pinball"].append(_pinball_loss(score, static_q, 1.0 - target_coverage))

            # 3. Online ACI
            r_aci = aci.update(score)
            traces["online_aci"]["cov"].append(r_aci["covered"])
            traces["online_aci"]["q"].append(r_aci["q_t"])
            traces["online_aci"]["area"].append(base_area * (r_aci["q_t"] ** 2))
            traces["online_aci"]["pinball"].append(r_aci["pinball_loss"])

            # 4. Online AgACI (Multi-Scale Experts)
            r_ag = agaci.update(score)
            traces["online_agaci"]["cov"].append(r_ag["covered"])
            traces["online_agaci"]["q"].append(r_ag["q_t"])
            traces["online_agaci"]["area"].append(base_area * (r_ag["q_t"] ** 2))
            traces["online_agaci"]["pinball"].append(r_ag["pinball_loss"])

        for m in methods:
            cov_arr = np.asarray(traces[m]["cov"], dtype=np.float64)
            area_arr = np.asarray(traces[m]["area"], dtype=np.float64)
            pb_arr = np.asarray(traces[m]["pinball"], dtype=np.float64)
            reg_covs = [float(np.mean(cov_arr[r * 80 : (r + 1) * 80])) for r in range(4)]
            per_method[m].append({
                "overall_coverage": float(np.mean(cov_arr)),
                "shock_regimes_coverage": float(np.mean(cov_arr[80:240])),
                "worst_regime_coverage": float(min(reg_covs)),
                "recovery_regime_area_m2": float(np.mean(area_arr[260:320])),
                "mean_pinball_loss": float(np.mean(pb_arr)),
            })

        if sd_idx == 0:
            # Compute 20-step rolling coverage for plotting on representative seed
            win = 20
            rep_trace = {
                "steps": list(range(len(stream_regimes))),
                "regimes": stream_regimes,
                "rolling_cov": {
                    m: [round(float(np.mean(traces[m]["cov"][max(0, i - win + 1) : i + 1])), 3) for i in range(len(stream_regimes))]
                    for m in methods
                },
                "q_trace": {m: [round(v, 3) for v in traces[m]["q"]] for m in methods},
            }

    summary = []
    for m in methods:
        runs = per_method[m]
        row: dict[str, Any] = {"method": m, "n_seeds": len(seeds)}
        for k in runs[0]:
            vals = np.array([r[k] for r in runs], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary.append(row)

    return {
        "protocol": "drivesense-online-aci-distribution-shift-v1",
        "target_coverage": target_coverage,
        "summary": summary,
        "representative_trace": rep_trace,
    }
