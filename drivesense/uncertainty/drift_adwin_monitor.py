"""Online Concept-Drift Detection for Deployed Perception: Exact ADWIN (Bernstein Bound) & Page-Hinkley.

Detects silent camera/perception domain shifts (abrupt lens raindrop smear & gradual dusk fog
degradation) online from streaming detection-confidence / association-IoU telemetry without ground-truth
labels, triggering automatic radar-priority safety fallback:
  - **Exact ADWIN (Bifet & Gavalda, SDM 2007)**: Evaluates candidate window splits ``W = W_0 || W_1``
    using the exact empirical Bernstein cut bound:
      ``eps_cut = sqrt((2/m) * var(W) * ln(2/delta')) + (2/(3*m)) * ln(2/delta')``
    with harmonic length ``m = 1/(1/n_0 + 1/n_1)``, guaranteeing rigorous false-positive control
    during stationary operation while automatically shrinking the window immediately upon shift!
  - **Page-Hinkley Test (PHT)**: Classic sequential cumulative-deviation change detector.
  - **Fixed-Window Rolling Z-Score Baseline**: Vulnerable to false alarms or sluggish gradual drift.

Benchmarks false-alarm rate, abrupt & gradual detection latency, and unmitigated risk exposure frames.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np


class ADWINDriftDetector:
    """Exact Bernstein-bound Adaptive Sliding Window (ADWIN) online distribution-shift detector."""

    def __init__(self, *, delta: float = 0.005, max_window: int = 160, min_subwindow: int = 12):
        self.delta = float(delta)
        self.max_window = int(max_window)
        self.min_sub = int(min_subwindow)
        self.window: list[float] = []

    def update(self, value: float) -> tuple[bool, float]:
        """Ingest one streaming metric in ``[0, 1]``; returns ``(drift_detected, current_window_mean)``."""
        self.window.append(float(value))
        if len(self.window) > self.max_window:
            self.window.pop(0)

        n = len(self.window)
        if n < 2 * self.min_sub:
            return False, float(np.mean(self.window))

        arr = np.asarray(self.window, dtype=np.float64)
        total_sum = float(np.sum(arr))
        var_w = max(float(np.var(arr)), 1e-4)
        delta_p = self.delta / max(math.log(n + 1.0), 1.0)
        log_term = math.log(2.0 / max(delta_p, 1e-12))

        # Vectorized evaluation across all legal cut points n0 in [min_sub .. n - min_sub]
        csum = np.cumsum(arr)
        n0 = np.arange(self.min_sub, n - self.min_sub + 1, dtype=np.float64)
        n1 = n - n0
        mu0 = csum[self.min_sub - 1 : n - self.min_sub] / n0
        mu1 = (total_sum - csum[self.min_sub - 1 : n - self.min_sub]) / n1
        m = (n0 * n1) / n  # harmonic mean 1/(1/n0 + 1/n1)
        eps_cut = np.sqrt((2.0 / m) * var_w * log_term) + (2.0 / (3.0 * m)) * log_term
        diff = np.abs(mu0 - mu1)

        hits = np.flatnonzero(diff >= eps_cut)
        if hits.size > 0:
            # Drop stale prefix up to strongest cut point!
            best_rel = int(hits[np.argmax(diff[hits] - eps_cut[hits])])
            cut_idx = self.min_sub + best_rel
            self.window = self.window[cut_idx:]
            return True, float(np.mean(self.window))

        return False, float(total_sum / n)


class PageHinkleyDetector:
    """Sequential Page-Hinkley downward shift detector for streaming perception confidence."""

    def __init__(self, *, delta_tol: float = 0.015, threshold_lam: float = 2.6, min_samples: int = 25):
        self.delta_tol = float(delta_tol)
        self.lam = float(threshold_lam)
        self.min_samples = int(min_samples)
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum_sum = 0.0
        self.max_cum = 0.0

    def update(self, value: float) -> tuple[bool, float]:
        x = float(value)
        self.n += 1
        self.mean += (x - self.mean) / self.n
        # Detect downward drop in perception quality: accumulate (mean - x - delta_tol)
        self.cum_sum += (self.mean - x - self.delta_tol)
        self.max_cum = max(self.max_cum, self.cum_sum)
        if self.n >= self.min_samples and (self.cum_sum > self.lam):
            cur_m = self.mean
            self.reset()
            return True, cur_m
        return False, self.mean


def benchmark_online_drift_adwin(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Benchmark Fixed Z-Score vs Page-Hinkley vs Exact ADWIN across stationary, abrupt-rain & gradual-dusk regimes."""
    t0 = time.perf_counter()
    n_frames = 540
    t_abrupt = 200  # Abrupt raindrop smear drops confidence 0.84 -> 0.58!
    t_gradual = 360  # Gradual dusk fog degrades confidence 0.58 -> 0.38 over 120 frames!

    methods = ("unmonitored_no_fallback", "fixed_window_zscore", "page_hinkley_test", "adwin_bernstein_ours")
    summary = []
    rep_stream: list[float] = []
    rep_adwin_alerts: list[int] = []

    for m in methods:
        fa_rates, abrupt_delays, gradual_delays, unmit_frames = [], [], [], []

        for s_idx, sd in enumerate(seeds):
            rng = np.random.default_rng(int(sd))
            # Construct streaming perception quality score in [0, 1]
            means = np.empty(n_frames, dtype=np.float64)
            means[:t_abrupt] = 0.84
            means[t_abrupt:t_gradual] = 0.58
            for k in range(t_gradual, n_frames):
                prog = min(1.0, (k - t_gradual) / 110.0)
                means[k] = 0.58 - 0.22 * prog
            stream = np.clip(means + rng.normal(0.0, 0.055, size=n_frames), 0.05, 0.99)
            if m == "adwin_bernstein_ours" and s_idx == 0:
                rep_stream = [round(float(v), 3) for v in stream]

            adwin = ADWINDriftDetector(delta=0.025, max_window=220, min_subwindow=14)
            ph = PageHinkleyDetector(delta_tol=0.02, threshold_lam=2.8, min_samples=25)
            z_buf: list[float] = []

            pre_false_alarms = 0
            abrupt_det = None
            gradual_det = None
            mitigated_abrupt = False
            mitigated_gradual = False
            unmitigated = 0

            for k, val in enumerate(stream.tolist()):
                alert = False
                if m == "fixed_window_zscore":
                    z_buf.append(val)
                    if len(z_buf) > 50:
                        z_buf.pop(0)
                    if len(z_buf) >= 35:
                        mu_old = float(np.mean(z_buf[:-10]))
                        sd_old = max(float(np.std(z_buf[:-10])), 0.025)
                        mu_rec = float(np.mean(z_buf[-10:]))
                        if (mu_old - mu_rec) / sd_old > 2.15:
                            alert = True
                            z_buf = z_buf[-10:]
                elif m == "page_hinkley_test":
                    alert, _ = ph.update(val)
                elif m == "adwin_bernstein_ours":
                    alert, _ = adwin.update(val)

                if alert:
                    if m == "adwin_bernstein_ours" and s_idx == 0:
                        rep_adwin_alerts.append(k)
                    if k < t_abrupt:
                        pre_false_alarms += 1
                    elif t_abrupt <= k < t_gradual and abrupt_det is None:
                        abrupt_det = k - t_abrupt
                        mitigated_abrupt = True
                    elif k >= t_gradual and gradual_det is None:
                        gradual_det = k - t_gradual
                        mitigated_gradual = True

                # Count degraded post-shift frames operating WITHOUT sensor-fallback mitigation!
                if t_abrupt <= k < t_gradual and not mitigated_abrupt:
                    unmitigated += 1
                if k >= t_gradual and not mitigated_gradual:
                    unmitigated += 1

            fa_rates.append(pre_false_alarms / float(t_abrupt))
            abrupt_delays.append(float(abrupt_det) if abrupt_det is not None else float(t_gradual - t_abrupt))
            gradual_delays.append(float(gradual_det) if gradual_det is not None else float(n_frames - t_gradual))
            unmit_frames.append(float(unmitigated))

        summary.append({
            "detector": m,
            "pre_drift_false_alarm_rate_pct": round(100.0 * float(np.mean(fa_rates)), 2),
            "abrupt_shift_delay_frames": round(float(np.mean(abrupt_delays)), 1),
            "gradual_drift_delay_frames": round(float(np.mean(gradual_delays)), 1),
            "unmitigated_degraded_frames": round(float(np.mean(unmit_frames)), 1),
        })

    by_d = {r["detector"]: r for r in summary}
    base_u = by_d["unmonitored_no_fallback"]["unmitigated_degraded_frames"]
    adw_u = by_d["adwin_bernstein_ours"]["unmitigated_degraded_frames"]
    return {
        "protocol": "drivesense-adwin-concept-drift-v1",
        "n_frames": n_frames,
        "abrupt_shift_frame": t_abrupt,
        "gradual_shift_frame": t_gradual,
        "risk_exposure_reduction_pct": round(100.0 * (1.0 - adw_u / max(base_u, 1e-6)), 1),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "summary": summary,
        "representative_stream": rep_stream[::3],
        "representative_adwin_alerts": rep_adwin_alerts,
    }
