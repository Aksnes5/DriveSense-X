"""Closed-loop online EW-RLS + PI adaptive deadline controller for real-time crop budgeting.

Replaces brittle bang-bang latency throttling (oscillating between 0 and full crops)
with online hardware latency identification and proportional-integral tail-risk control:
  1. Exponentially Weighted Recursive Least Squares (EW-RLS) identifies per-frame fixed
     overhead theta_0 (detector + tracking) and marginal per-crop cost theta_1 online
     without requiring an offline hardware profiling table.
  2. A PI safety-margin controller regulates the observed deadline-miss rate toward a
     configurable target alpha (e.g., 2%), adapting smoothly to dense intersection bursts
     or GPU thermal throttling.
  3. Emits a smooth integer crop cap k_t in [0, max_crops] every frame.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor, isfinite
from numbers import Integral
from typing import Any

import numpy as np


def _count(n: int) -> bool:
    return isinstance(n, Integral) and not isinstance(n, bool) and n >= 0


@dataclass(frozen=True)
class DeadlineControllerConfig:
    """Configuration for the online EW-RLS + PI real-time deadline controller."""

    target_deadline_ms: float = 33.3
    target_miss_rate: float = 0.02
    max_crops: int = 32
    min_crops: int = 0
    forgetting_factor: float = 0.96
    kp_ms: float = 18.0
    ki_ms: float = 6.0
    base_margin_ms: float = 2.5
    init_fixed_ms: float = 12.0
    init_per_crop_ms: float = 3.2
    ema_alpha: float = 0.12

    def __post_init__(self):
        if not isfinite(self.target_deadline_ms) or self.target_deadline_ms <= 1.0:
            raise ValueError("target_deadline_ms must be finite and > 1.0 ms")
        if not 0.0 <= self.target_miss_rate < 0.5:
            raise ValueError("target_miss_rate must be in [0, 0.5)")
        if not _count(self.min_crops) or not _count(self.max_crops) or self.max_crops < self.min_crops:
            raise ValueError("Require 0 <= min_crops <= max_crops")
        if not 0.80 <= self.forgetting_factor <= 0.999:
            raise ValueError("forgetting_factor must be in [0.80, 0.999]")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in (0, 1]")
        if any(not isfinite(v) or v < 0 for v in (self.kp_ms, self.ki_ms, self.base_margin_ms)):
            raise ValueError("PI gains and margin must be finite and nonnegative")
        if not (isfinite(self.init_fixed_ms) and isfinite(self.init_per_crop_ms)
                and self.init_fixed_ms >= 0 and self.init_per_crop_ms > 0):
            raise ValueError("Initial latency priors must be valid positive numbers")


class AdaptiveDeadlineController:
    """Online EW-RLS latency identifier paired with a PI safety-margin crop allocator."""

    def __init__(self, config: DeadlineControllerConfig = DeadlineControllerConfig()):
        self.config = config
        self.reset()

    def reset(self) -> None:
        cfg = self.config
        self.theta = np.array([cfg.init_fixed_ms, cfg.init_per_crop_ms], dtype=np.float64)
        self.p_mat = np.diag([25.0, 4.0]).astype(np.float64)
        self.miss_ema = 0.0
        self.integral_ms = 0.0
        self.residual_std_ms = 1.0
        self.margin_ms = cfg.base_margin_ms
        self.frames_observed = 0
        self.missed_frames = 0
        self.last_cap: int | None = None
        self._delta_total = 0
        self._delta_count = 0

    def recommend_crop_cap(self, *, remaining_budget_ms: float | None = None) -> int:
        """Compute smooth integer crop budget for the upcoming frame."""
        cfg = self.config
        deadline = float(remaining_budget_ms) if remaining_budget_ms is not None else cfg.target_deadline_ms
        if not isfinite(deadline) or deadline < 0:
            raise ValueError("remaining_budget_ms must be finite and nonnegative")
        avail_ms = deadline - float(self.theta[0]) - float(self.margin_ms)
        slope = max(0.25, float(self.theta[1]))
        raw_cap = int(floor(avail_ms / slope)) if avail_ms > 0.0 else 0
        cap = max(cfg.min_crops, min(cfg.max_crops, raw_cap))
        if self.last_cap is not None:
            self._delta_total += abs(cap - self.last_cap)
            self._delta_count += 1
        self.last_cap = cap
        return cap

    def observe(self, *, executed_crops: int, total_frame_ms: float, detect_ms: float | None = None) -> dict[str, Any]:
        """Update online EW-RLS latency model and PI safety margin from measured frame timing."""
        cfg = self.config
        if not _count(executed_crops):
            raise ValueError("executed_crops must be a nonnegative integer")
        if detect_ms is not None and (not isfinite(detect_ms) or detect_ms < 0):
            raise ValueError("detect_ms must be finite and nonnegative")
        crops = int(executed_crops)
        lat = float(total_frame_ms)
        if not isfinite(lat) or lat < 0.0:
            raise ValueError("Measured total_frame_ms must be finite and nonnegative")

        self.frames_observed += 1
        missed = lat > cfg.target_deadline_ms
        if missed:
            self.missed_frames += 1

        # 1. Prediction residual before update (measures true hardware jitter & regime shifts)
        phi = np.array([1.0, float(crops)], dtype=np.float64)
        pred_ms = float(phi @ self.theta)
        err = lat - pred_ms
        # Variable Forgetting Factor (VFF-RLS, Fortescue 1981): drop lambda temporarily when a
        # sudden hardware/resolution regime shift occurs so parameters re-converge in ~4 frames.
        sigma_ref = max(0.8, self.residual_std_ms)
        if abs(err) > 2.8 * sigma_ref and self.frames_observed >= 5:
            lam = max(0.72, cfg.forgetting_factor - 0.20)
            self.p_mat = self.p_mat + np.diag([4.0, 0.5])
        else:
            lam = cfg.forgetting_factor
        self.residual_std_ms = (1.0 - cfg.ema_alpha) * self.residual_std_ms + cfg.ema_alpha * abs(err)

        # 2. VFF-RLS update with mild covariance floor to stay responsive to regime shifts
        p_phi = self.p_mat @ phi
        denom = lam + float(phi @ p_phi)
        gain = p_phi / max(denom, 1e-9)
        self.theta = self.theta + gain * err
        self.p_mat = (self.p_mat - np.outer(gain, p_phi)) / lam
        self.p_mat = 0.5 * (self.p_mat + self.p_mat.T)
        # Limit uncertainty without breaking positive definiteness. Clipping only
        # the diagonal can leave |P01| > sqrt(P00 * P11) under constant load.
        # Scale rows and columns together, then add any missing diagonal floor.
        for i, upper in enumerate((60.0, 12.0)):
            variance = self.p_mat[i, i]
            if variance > upper:
                scale = (upper / variance) ** 0.5
                self.p_mat[i, :] *= scale
                self.p_mat[:, i] *= scale
            elif variance < 0.05:
                self.p_mat[i, i] = 0.05

        # Physical parameter projection
        fixed_floor = max(0.5, float(detect_ms) * 0.5) if detect_ms is not None else 0.5
        self.theta[0] = float(np.clip(self.theta[0], fixed_floor, cfg.target_deadline_ms * 1.5))
        self.theta[1] = float(np.clip(self.theta[1], 0.25, 25.0))

        # 3. PI margin update regulating tail miss rate around target_miss_rate
        self.miss_ema = (1.0 - cfg.ema_alpha) * self.miss_ema + cfg.ema_alpha * float(missed)
        rate_err = self.miss_ema - cfg.target_miss_rate
        self.integral_ms = float(np.clip(
            self.integral_ms + cfg.ki_ms * rate_err,
            -0.4 * cfg.base_margin_ms,
            0.55 * cfg.target_deadline_ms,
        ))
        raw_margin = cfg.base_margin_ms + cfg.kp_ms * rate_err + self.integral_ms + 1.15 * self.residual_std_ms
        self.margin_ms = float(np.clip(raw_margin, 0.5, 0.65 * cfg.target_deadline_ms))

        return {
            "frame": self.frames_observed,
            "executed_crops": crops,
            "total_frame_ms": round(lat, 3),
            "predicted_ms": round(pred_ms, 3),
            "missed_deadline": missed,
            "theta_fixed_ms": round(float(self.theta[0]), 3),
            "theta_per_crop_ms": round(float(self.theta[1]), 3),
            "margin_ms": round(float(self.margin_ms), 3),
            "miss_ema": round(float(self.miss_ema), 4),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "frames_observed": self.frames_observed,
            "missed_frames": self.missed_frames,
            "miss_rate": self.missed_frames / max(1, self.frames_observed),
            "estimated_fixed_ms": float(self.theta[0]),
            "estimated_per_crop_ms": float(self.theta[1]),
            "final_margin_ms": float(self.margin_ms),
            "mean_cap_oscillation": self._delta_total / max(1, self._delta_count),
        }


def benchmark_deadline_controllers(
    *,
    deadline_ms: float = 33.3,
    n_frames: int = 240,
    seed: int = 19,
    hardware_fixed_ms: float = 10.5,
    hardware_per_crop_ms: float = 3.2,
    thermal_shift_ms: float = 10.5,
) -> dict[str, Any]:
    """Compare Uncontrolled, Static Cap, Bang-Bang Throttle, and VFF-RLS+PI on non-stationary load.

    Phase 1 (frames 0–119): nominal GPU overhead (10.5ms base + 3.2ms/crop -> up to 6 crops fit).
    Phase 2 (frames 120–239): +10.5ms thermal/resolution contention shift (21.0ms base -> only 3 crops fit).
    Demonstrates why static caps either waste headroom in Phase 1 or miss deadlines in Phase 2,
    while bang-bang oscillates and VFF-RLS+PI adapts smoothly across both regimes.
    """
    if not _count(n_frames) or not n_frames:
        raise ValueError("n_frames must be a positive integer")
    if not _count(seed):
        raise ValueError("seed must be a nonnegative integer")
    if any(not isfinite(v) or v < 0 for v in (hardware_fixed_ms, hardware_per_crop_ms, thermal_shift_ms)):
        raise ValueError("Simulated hardware costs must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    eligible = []
    urgent = []
    noise_ms = rng.normal(0.0, 0.9, size=n_frames)
    for f in range(n_frames):
        if 35 <= f < 105:
            # Dense signalized intersection burst under nominal hardware
            n_elig = int(rng.integers(10, 18))
            n_urg = int(rng.integers(5, 8))
        elif 120 <= f < 210:
            # Dense traffic under GPU thermal / resolution contention shift
            n_elig = int(rng.integers(8, 16))
            n_urg = int(rng.integers(3, 6))
        else:
            n_elig = int(rng.integers(3, 8))
            n_urg = int(rng.integers(1, 4))
        eligible.append(n_elig)
        urgent.append(min(n_elig, n_urg))

    def _sim_latency(frame_idx: int, crops: int) -> float:
        drift = thermal_shift_ms if frame_idx >= 120 else 0.0
        return max(2.0, hardware_fixed_ms + drift + hardware_per_crop_ms * crops + float(noise_ms[frame_idx]))

    strategies = ("uncontrolled_full", "static_cap_4", "bang_bang_legacy", "ew_rls_pi_controller")
    results: dict[str, Any] = {}

    for strat in strategies:
        ctrl = AdaptiveDeadlineController(DeadlineControllerConfig(
            target_deadline_ms=deadline_ms,
            target_miss_rate=0.04,
            max_crops=24,
            base_margin_ms=1.8,
            init_fixed_ms=13.0,      # intentionally perturbed prior so VFF-RLS must learn online
            init_per_crop_ms=2.5,
        ))
        lats, caps_used, crops_exec = [], [], []
        theta_fixed_trace, theta_crop_trace, margin_trace = [], [], []
        urgent_covered = 0
        urgent_total = sum(urgent)
        prev_lat = 0.0

        for f in range(n_frames):
            if strat == "uncontrolled_full":
                cap = 24
            elif strat == "static_cap_4":
                cap = 4
            elif strat == "bang_bang_legacy":
                cap = 0 if prev_lat > deadline_ms else 24
            else:
                cap = ctrl.recommend_crop_cap()

            actual_crops = min(eligible[f], cap)
            lat = _sim_latency(f, actual_crops)
            if strat == "ew_rls_pi_controller":
                step_info = ctrl.observe(executed_crops=actual_crops, total_frame_ms=lat)
                theta_fixed_trace.append(step_info["theta_fixed_ms"])
                theta_crop_trace.append(step_info["theta_per_crop_ms"])
                margin_trace.append(step_info["margin_ms"])

            lats.append(lat)
            caps_used.append(cap)
            crops_exec.append(actual_crops)
            urgent_covered += min(urgent[f], actual_crops)
            prev_lat = lat

        lat_arr = np.asarray(lats, dtype=np.float64)
        timely = int(np.sum(lat_arr <= deadline_ms))
        osc = float(np.mean(np.abs(np.diff(crops_exec)))) if len(crops_exec) > 1 else 0.0
        results[strat] = {
            "strategy": strat,
            "deadline_ms": deadline_ms,
            "timely_rate": timely / n_frames,
            "miss_rate": 1.0 - timely / n_frames,
            "p50_ms": float(np.percentile(lat_arr, 50)),
            "p95_ms": float(np.percentile(lat_arr, 95)),
            "p99_ms": float(np.percentile(lat_arr, 99)),
            "total_crops": int(sum(crops_exec)),
            "urgent_coverage_rate": urgent_covered / max(1, urgent_total),
            "crop_oscillation_mean": osc,
            "latencies_ms": [round(float(v), 2) for v in lats],
            "caps_used": caps_used,
            "executed_crops": crops_exec,
            "theta_fixed_trace_ms": theta_fixed_trace if strat == "ew_rls_pi_controller" else None,
            "theta_per_crop_trace_ms": theta_crop_trace if strat == "ew_rls_pi_controller" else None,
            "margin_trace_ms": margin_trace if strat == "ew_rls_pi_controller" else None,
            "controller_state": ctrl.summary() if strat == "ew_rls_pi_controller" else None,
        }

    return {
        "protocol": "drivesense-deadline-controller-benchmark-v1",
        "deadline_ms": deadline_ms,
        "n_frames": n_frames,
        "seed": seed,
        "hardware_fixed_ms": hardware_fixed_ms,
        "hardware_per_crop_ms": hardware_per_crop_ms,
        "thermal_shift_frame": 120,
        "thermal_shift_ms": thermal_shift_ms,
        "eligible_crops": eligible,
        "urgent_crops": urgent,
        "strategies": results,
    }


def benchmark_deadline_controllers_multiseed(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 73, 101),
    deadline_ms: float = 33.3,
    n_frames: int = 240,
    hardware_fixed_ms: float = 10.5,
    hardware_per_crop_ms: float = 3.2,
    thermal_shift_ms: float = 10.5,
) -> dict[str, Any]:
    """Run paired multi-seed evaluation of deadline controllers with 95% confidence intervals."""
    from scipy.stats import t

    if not seeds or any(not _count(sd) for sd in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must contain distinct nonnegative integers")
    critical = float(t.ppf(0.975, len(seeds) - 1)) if len(seeds) > 1 else None
    runs = [
        benchmark_deadline_controllers(
            deadline_ms=deadline_ms,
            n_frames=n_frames,
            seed=int(sd),
            hardware_fixed_ms=hardware_fixed_ms,
            hardware_per_crop_ms=hardware_per_crop_ms,
            thermal_shift_ms=thermal_shift_ms,
        )
        for sd in seeds
    ]
    metric_keys = (
        "timely_rate",
        "miss_rate",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "total_crops",
        "urgent_coverage_rate",
        "crop_oscillation_mean",
    )
    summary = {}
    for strat in ("uncontrolled_full", "static_cap_4", "bang_bang_legacy", "ew_rls_pi_controller"):
        entry: dict[str, Any] = {"strategy": strat, "n_seeds": len(seeds)}
        for k in metric_keys:
            vals = np.array([r["strategies"][strat][k] for r in runs], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = critical * std / len(vals) ** 0.5 if critical is not None else None
            entry[f"{k}_mean"] = mean
            entry[f"{k}_ci95"] = ci95
        summary[strat] = entry

    return {
        "protocol": "drivesense-deadline-controller-multiseed-v1",
        "ci95_method": "Student t half-width across seeds (null for one seed)",
        "seeds": list(seeds),
        "deadline_ms": deadline_ms,
        "n_frames": n_frames,
        "thermal_shift_frame": 120,
        "thermal_shift_ms": thermal_shift_ms,
        "hardware_fixed_ms": hardware_fixed_ms,
        "hardware_per_crop_ms": hardware_per_crop_ms,
        "summary": summary,
        "representative_run": runs[0],
    }
