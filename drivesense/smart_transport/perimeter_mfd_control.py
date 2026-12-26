"""Two-Region Urban Macroscopic Fundamental Diagram (MFD) Perimeter Gating Model Predictive Control.

Implements Geroliminis, Haddad & Ramezani (IEEE T-ITS 2013) city-scale perimeter traffic
metering between a dense CBD inner core (Region 1) and an outer urban arterial ring (Region 2):
  - Exact 4-state coupled conservation ODEs ``(n11, n12, n21, n22)`` where ``n_ij`` denotes
    vehicles currently inside Region ``i`` destined for Region ``j``
  - Realistic asymmetric cubic-exponential MFD production curves ``G_i(n_i)`` capturing
    catastrophic CBD gridlock collapse past critical accumulation ``n_crit``
  - Receding-horizon nonlinear MPC (L-BFGS-B) optimizing smooth perimeter signal gating
    ratios ``(u21, u12) in [u_min, 1.0]`` to maximize cumulative trip completions and minimize
    network-wide Total Time Spent (TTS, veh-h) without causing outer-ring spillback.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class TwoRegionMFDConfig:
    """Physical 2-region urban network MFD parameters (Region 1 = CBD, Region 2 = Outer Ring)."""

    dt_s: float = 60.0            # 1-minute macroscopic control step
    horizon_steps: int = 90       # 90-minute morning rush peak
    n_jam_1: float = 9000.0       # CBD gridlock jam accumulation (veh)
    n_crit_1: float = 3200.0      # CBD sweet-spot critical accumulation (veh)
    g_max_1_vps: float = 1.85     # CBD peak trip production (6,660 veh/h)
    n_jam_2: float = 17500.0      # Outer ring jam accumulation (veh)
    n_crit_2: float = 6800.0      # Outer ring critical accumulation (veh)
    g_max_2_vps: float = 3.20     # Outer ring peak production (11,520 veh/h)
    u_min: float = 0.20           # Minimum perimeter green split (prevents total starvation)
    u_max: float = 1.00


def mfd_production_vps(n: float, n_crit: float, n_jam: float, g_max: float) -> float:
    """Smooth unimodal asymmetric urban MFD production function ``G(n)`` (veh/s).

    Rises smoothly from ``G(0)=0`` to exact peak ``G(n_crit)=g_max``, then collapses sharply
    in the congested branch toward near-gridlock ``G(n_jam) -> 0.04 * g_max``.
    """
    x = max(0.0, float(n))
    if x <= n_crit:
        # Concave free-flow / near-capacity rise
        r = x / max(n_crit, 1.0)
        return float(g_max * (2.0 * r - r * r))
    # Steep congested gridlock collapse past critical accumulation
    r_c = min(1.0, (x - n_crit) / max(n_jam - n_crit, 1.0))
    return float(g_max * max(0.05, (1.0 - r_c) ** 2.35))


def step_two_region_mfd(
    state: np.ndarray,
    demand_vps: np.ndarray,
    u21: float,
    u12: float,
    cfg: TwoRegionMFDConfig,
) -> tuple[np.ndarray, float]:
    """Advance ``state = [n11, n12, n21, n22]`` by ``cfg.dt_s`` using RK2 midpoint integration.

    Returns ``(next_state, completed_trips_in_step)``.
    """
    u21_c = float(np.clip(u21, cfg.u_min, cfg.u_max))
    u12_c = float(np.clip(u12, cfg.u_min, cfg.u_max))

    def _deriv(st: np.ndarray) -> tuple[np.ndarray, float]:
        n11, n12, n21, n22 = np.maximum(0.0, st)
        n1 = n11 + n12
        n2 = n21 + n22
        g1 = mfd_production_vps(n1, cfg.n_crit_1, cfg.n_jam_1, cfg.g_max_1_vps)
        g2 = mfd_production_vps(n2, cfg.n_crit_2, cfg.n_jam_2, cfg.g_max_2_vps)

        m11 = (n11 / max(n1, 1e-6)) * g1 if n1 > 1e-3 else 0.0
        m12 = u12_c * (n12 / max(n1, 1e-6)) * g1 if n1 > 1e-3 else 0.0
        m21 = u21_c * (n21 / max(n2, 1e-6)) * g2 if n2 > 1e-3 else 0.0
        m22 = (n22 / max(n2, 1e-6)) * g2 if n2 > 1e-3 else 0.0

        dn11 = demand_vps[0] + m21 - m11
        dn12 = demand_vps[1] - m12
        dn21 = demand_vps[2] - m21
        dn22 = demand_vps[3] + m12 - m22
        return np.array([dn11, dn12, dn21, dn22], dtype=np.float64), (m11 + m22)

    dt = cfg.dt_s
    k1, comp1 = _deriv(state)
    mid = np.maximum(0.0, state + 0.5 * dt * k1)
    k2, comp2 = _deriv(mid)
    nxt = np.maximum(0.0, state + dt * k2)
    # Cap at physical regional jam capacity
    if nxt[0] + nxt[1] > cfg.n_jam_1:
        scale = cfg.n_jam_1 / (nxt[0] + nxt[1])
        nxt[0] *= scale
        nxt[1] *= scale
    if nxt[2] + nxt[3] > cfg.n_jam_2:
        scale = cfg.n_jam_2 / (nxt[2] + nxt[3])
        nxt[2] *= scale
        nxt[3] *= scale
    return nxt, 0.5 * (comp1 + comp2) * dt


def _morning_peak_demand_profile(cfg: TwoRegionMFDConfig) -> np.ndarray:
    """Heavy inbound morning rush hour (outer ring -> CBD surge) over 90 minutes."""
    n = cfg.horizon_steps
    q = np.zeros((n, 4), dtype=np.float64)
    for t in range(n):
        # Asymmetric rush surge peaking at minutes 12–48 (heavily pushing CBD past n_crit without gating!)
        surge = float(np.exp(-0.5 * ((t - 28.0) / 15.0) ** 2))
        q[t, 0] = 0.55 + 0.65 * surge      # q11: internal CBD trips
        q[t, 1] = 0.22 + 0.14 * surge      # q12: CBD -> outer ring
        q[t, 2] = 0.55 + 1.45 * surge      # q21: HEAVY outer ring -> CBD morning commute!
        q[t, 3] = 0.65 + 0.55 * surge      # q22: internal outer-ring trips
    return q


class MFDPerimeterMPC:
    """Receding-horizon nonlinear MPC for 2-region urban MFD perimeter gating."""

    def __init__(self, cfg: TwoRegionMFDConfig, *, mpc_horizon: int = 8):
        self.cfg = cfg
        self.h = int(mpc_horizon)
        self._prev_u = np.ones(2 * self.h, dtype=np.float64)

    def solve_step(self, state: np.ndarray, demand_window: np.ndarray, prev_u21: float, prev_u12: float) -> tuple[float, float]:
        cfg = self.cfg
        h = min(self.h, len(demand_window))
        bounds = [(cfg.u_min, cfg.u_max)] * (2 * h)
        u0 = np.empty(2 * h, dtype=np.float64)
        u0[:h] = np.clip(self._prev_u[:h], cfg.u_min, cfg.u_max)
        u0[h:] = np.clip(self._prev_u[self.h : self.h + h], cfg.u_min, cfg.u_max)

        def _cost(u_vec: np.ndarray) -> float:
            st = state.copy()
            u21_seq = u_vec[:h]
            u12_seq = u_vec[h:]
            total_veh_steps = 0.0
            total_completed = 0.0
            smooth_pen = 0.0
            gridlock_pen = 0.0
            p21, p12 = prev_u21, prev_u12
            for k in range(h):
                st, comp = step_two_region_mfd(st, demand_window[k], float(u21_seq[k]), float(u12_seq[k]), cfg)
                n1 = float(st[0] + st[1])
                n2 = float(st[2] + st[3])
                total_veh_steps += (n1 + n2)
                total_completed += comp
                # Strong penalty for letting CBD slip into the congested gridlock branch n1 > n_crit_1
                if n1 > cfg.n_crit_1 * 0.96:
                    over1 = (n1 - cfg.n_crit_1 * 0.96) / 1000.0
                    gridlock_pen += 6500.0 * (over1 ** 2)
                if n2 > cfg.n_crit_2 * 1.05:
                    over2 = (n2 - cfg.n_crit_2 * 1.05) / 1000.0
                    gridlock_pen += 2200.0 * (over2 ** 2)
                smooth_pen += 900.0 * ((u21_seq[k] - p21) ** 2 + (u12_seq[k] - p12) ** 2)
                p21, p12 = float(u21_seq[k]), float(u12_seq[k])
            return total_veh_steps - 18.0 * total_completed + gridlock_pen + smooth_pen

        res = minimize(_cost, u0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 35, "ftol": 1e-4})
        u_opt = res.x
        self._prev_u[:h] = u_opt[:h]
        self._prev_u[self.h : self.h + h] = u_opt[h:]
        return float(u_opt[0]), float(u_opt[h])


def benchmark_mfd_perimeter_control(cfg: TwoRegionMFDConfig = TwoRegionMFDConfig()) -> dict[str, Any]:
    """Compare Unregulated vs Bang-Bang Perimeter Gating vs Receding-Horizon MFD MPC on a 90-min rush hour."""
    demands = _morning_peak_demand_profile(cfg)
    init_state = np.array([1200.0, 400.0, 1400.0, 1800.0], dtype=np.float64)

    controllers = ("no_control_unregulated", "bang_bang_perimeter_gating", "mfd_perimeter_mpc_ours")
    summary = []
    traces: dict[str, Any] = {}

    for ctrl in controllers:
        t0 = time.perf_counter()
        st = init_state.copy()
        mpc = MFDPerimeterMPC(cfg, mpc_horizon=8) if ctrl == "mfd_perimeter_mpc_ours" else None
        n1_hist, n2_hist, u21_hist, comp_hist = [], [], [], []
        prev_u21, prev_u12 = 1.0, 1.0
        tts_veh_s = 0.0
        total_completed = 0.0
        u_tv = 0.0

        for k in range(cfg.horizon_steps):
            n1 = float(st[0] + st[1])
            n2 = float(st[2] + st[3])
            if ctrl == "no_control_unregulated":
                u21, u12 = 1.0, 1.0
            elif ctrl == "bang_bang_perimeter_gating":
                # Reactive bang-bang gate with hysteresis around n_crit_1
                u21 = cfg.u_min if n1 > cfg.n_crit_1 else 1.0
                u12 = 1.0
            else:
                win = demands[k : min(cfg.horizon_steps, k + 8)]
                if len(win) < 8:
                    pad = np.repeat(demands[-1:], 8 - len(win), axis=0)
                    win = np.vstack([win, pad])
                u21, u12 = mpc.solve_step(st, win, prev_u21, prev_u12)  # type: ignore[union-attr]

            if k > 0:
                u_tv += abs(u21 - prev_u21)
            prev_u21, prev_u12 = u21, u12

            st, comp = step_two_region_mfd(st, demands[k], u21, u12, cfg)
            tts_veh_s += float(np.sum(st)) * cfg.dt_s
            total_completed += comp
            n1_hist.append(round(float(st[0] + st[1]), 1))
            n2_hist.append(round(float(st[2] + st[3]), 1))
            u21_hist.append(round(u21, 3))
            comp_hist.append(round(total_completed, 1))

        solve_ms = (time.perf_counter() - t0) * 1000.0
        tts_veh_h = tts_veh_s / 3600.0
        cbd_peak = max(n1_hist)
        cbd_gridlock_mins = sum(1 for v in n1_hist if v > cfg.n_crit_1 * 1.15)
        summary.append({
            "controller": ctrl,
            "total_time_spent_veh_h": round(tts_veh_h, 1),
            "completed_trips": round(total_completed, 1),
            "cbd_peak_accumulation_veh": round(cbd_peak, 1),
            "cbd_gridlock_minutes": cbd_gridlock_mins,
            "control_total_variation": round(u_tv, 2),
            "solve_ms_total": round(solve_ms, 1),
        })
        traces[ctrl] = {"n1_cbd": n1_hist, "n2_outer": n2_hist, "u21": u21_hist, "cum_completed": comp_hist}

    tts_base = summary[0]["total_time_spent_veh_h"]
    tts_mpc = summary[2]["total_time_spent_veh_h"]
    comp_base = summary[0]["completed_trips"]
    comp_mpc = summary[2]["completed_trips"]
    return {
        "protocol": "drivesense-two-region-mfd-perimeter-mpc-v1",
        "n_crit_cbd_veh": cfg.n_crit_1,
        "tts_reduction_vs_unregulated_pct": round(100.0 * (1.0 - tts_mpc / max(tts_base, 1e-6)), 1),
        "throughput_gain_vs_unregulated_pct": round(100.0 * (comp_mpc / max(comp_base, 1e-6) - 1.0), 1),
        "summary": summary,
        "traces": traces,
    }
