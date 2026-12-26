"""Electric Transit Fleet Vehicle-to-Grid (V2G) Smart-Grid Co-Optimization via Exact LP.

Co-optimizes 24-hour depot charging, valley-filling, peak-demand shaving, and
bidirectional Vehicle-to-Grid (V2G) energy arbitrage for a 10-bus electric
transit fleet via exact HiGHS Linear Programming (`scipy.optimize.linprog`):
  1. Multi-group urban bus duty schedules (morning, midday, and evening service
     blocks with hard route energy withdrawals and depot availability masks).
  2. Realistic Time-of-Use (TOU) dynamic electricity tariff (overnight valley,
     midday solar dip, evening super-peak), V2G feed-in tariff, battery cycling
     degradation cost, substation transformer feeder limit, and epigraph daily
     peak-demand charge.
  3. Exact comparison of three operational paradigms:
     - Uncontrolled Immediate Depot Charging (`dumb_charge`): causes substation
       peak overload and high evening energy + demand bills.
     - Smart Unidirectional V1G Valley-Filling LP (`smart_v1g_lp`): strictly
       enforces transformer limits and shifts charging to off-peak valleys.
     - Bidirectional V2G Smart-Grid LP (`smart_v2g_lp`): discharges resting
       depot batteries during evening super-peak hours while guaranteeing 100%
       cyclic next-morning SoC and zero route interruptions.
  4. Independent step-by-step battery physics & transformer limit verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix


@dataclass(frozen=True)
class V2GFleetConfig:
    n_buses: int = 10
    horizon_h: int = 24
    battery_kwh: float = 320.0
    soc_min_frac: float = 0.20
    soc_max_frac: float = 0.95
    soc_init_frac: float = 0.72
    p_chg_max_kw: float = 90.0
    p_dis_max_kw: float = 70.0
    eta_chg: float = 0.94
    eta_dis: float = 0.94
    degradation_usd_per_kwh: float = 0.025
    transformer_cap_kw: float = 520.0
    demand_charge_usd_per_kw_day: float = 1.15


def build_tou_tariff_and_schedules(cfg: V2GFleetConfig) -> Dict[str, np.ndarray]:
    """Construct 24-hour TOU tariffs and staggered 10-bus urban transit duty schedules."""
    H = cfg.horizon_h
    buy_price = np.zeros(H, dtype=np.float64)
    sell_price = np.zeros(H, dtype=np.float64)
    for h in range(H):
        if 0 <= h <= 5:
            buy_price[h], sell_price[h] = 0.08, 0.06
        elif 11 <= h <= 13:
            buy_price[h], sell_price[h] = 0.10, 0.07
        elif 18 <= h <= 20:
            buy_price[h], sell_price[h] = 0.58, 0.50
        elif h in (17, 21):
            buy_price[h], sell_price[h] = 0.38, 0.32
        else:
            buy_price[h], sell_price[h] = 0.18, 0.14

    # Non-fleet transit-terminal + depot HVAC base load (kW) peaking in evening rush
    base_load_kw = np.array(
        [
            45, 42, 40, 40, 44, 58, 88, 120, 145, 130, 118, 110,
            108, 115, 135, 165, 210, 265, 345, 360, 325, 230, 120, 68,
        ],
        dtype=np.float64,
    )

    on_route = np.zeros((cfg.n_buses, H), dtype=bool)
    route_kwh = np.zeros((cfg.n_buses, H), dtype=np.float64)

    for b in range(cfg.n_buses):
        if b < 4:
            # Group A (4 buses): morning rush + afternoon shift; at depot during 18-21 super-peak!
            for h in (7, 8, 9):
                on_route[b, h] = True
                route_kwh[b, h] = 44.0
            for h in (14, 15, 16):
                on_route[b, h] = True
                route_kwh[b, h] = 38.0
        elif b < 7:
            # Group B (3 buses): mid-morning + early evening rush; at depot 19-23!
            for h in (8, 9, 10):
                on_route[b, h] = True
                route_kwh[b, h] = 42.0
            for h in (16, 17, 18):
                on_route[b, h] = True
                route_kwh[b, h] = 40.0
        else:
            # Group C (3 buses): midday + late afternoon; at depot during 19-23!
            for h in (10, 11, 12, 13):
                on_route[b, h] = True
                route_kwh[b, h] = 36.0
            for h in (17, 18):
                on_route[b, h] = True
                route_kwh[b, h] = 42.0

    return {
        "buy_price": buy_price,
        "sell_price": sell_price,
        "base_load_kw": base_load_kw,
        "on_route": on_route,
        "route_kwh": route_kwh,
    }


def _audit_fleet_dispatch(
    cfg: V2GFleetConfig,
    sched: Dict[str, np.ndarray],
    p_chg: np.ndarray,
    p_dis: np.ndarray,
) -> Dict[str, Any]:
    """Independently simulate battery SoC trajectory, costs, and grid compliance."""
    B, H = cfg.n_buses, cfg.horizon_h
    e_min = cfg.soc_min_frac * cfg.battery_kwh
    e_max = cfg.soc_max_frac * cfg.battery_kwh
    e_init = cfg.soc_init_frac * cfg.battery_kwh

    soc = np.zeros((B, H + 1), dtype=np.float64)
    soc[:, 0] = e_init
    soc_violations = 0
    route_charger_violations = 0

    for t in range(H):
        for b in range(B):
            if sched["on_route"][b, t] and (p_chg[b, t] > 1e-4 or p_dis[b, t] > 1e-4):
                route_charger_violations += 1
            e_next = (
                soc[b, t]
                + cfg.eta_chg * p_chg[b, t]
                - (1.0 / cfg.eta_dis) * p_dis[b, t]
                - sched["route_kwh"][b, t]
            )
            soc[b, t + 1] = e_next
            if e_next < e_min - 1e-3 or e_next > e_max + 1e-3:
                soc_violations += 1

    cyclic_ok = bool(np.all(soc[:, H] >= e_init - 1e-2))
    net_fleet_kw = np.sum(p_chg - p_dis, axis=0)
    total_grid_kw = sched["base_load_kw"] + net_fleet_kw
    peak_grid_kw = float(np.max(np.maximum(0.0, total_grid_kw)))
    evening_peak_kw = float(np.max(np.maximum(0.0, total_grid_kw[18:21])))
    transformer_violations = int(np.sum(total_grid_kw > cfg.transformer_cap_kw + 1e-2))

    energy_buy_usd = float(np.sum(np.sum(p_chg, axis=0) * sched["buy_price"]))
    v2g_credit_usd = float(np.sum(np.sum(p_dis, axis=0) * sched["sell_price"]))
    degrad_usd = float(np.sum(p_dis) * cfg.degradation_usd_per_kwh)
    demand_charge_usd = peak_grid_kw * cfg.demand_charge_usd_per_kw_day
    net_total_cost_usd = energy_buy_usd - v2g_credit_usd + degrad_usd + demand_charge_usd

    return {
        "net_total_cost_usd": round(net_total_cost_usd, 2),
        "energy_buy_usd": round(energy_buy_usd, 2),
        "v2g_revenue_usd": round(v2g_credit_usd, 2),
        "battery_degradation_usd": round(degrad_usd, 2),
        "demand_charge_usd": round(demand_charge_usd, 2),
        "peak_grid_load_kw": round(peak_grid_kw, 2),
        "evening_superpeak_load_kw": round(evening_peak_kw, 2),
        "total_charged_kwh": round(float(np.sum(p_chg)), 2),
        "total_v2g_discharged_kwh": round(float(np.sum(p_dis)), 2),
        "transformer_overload_hours": int(transformer_violations),
        "soc_violations": int(soc_violations),
        "route_charger_violations": int(route_charger_violations),
        "cyclic_soc_preserved": bool(cyclic_ok),
        "physics_verified": bool(
            soc_violations == 0 and route_charger_violations == 0 and cyclic_ok
        ),
        "hourly_grid_load_kw": np.round(total_grid_kw, 2).tolist(),
        "hourly_v2g_discharge_kw": np.round(np.sum(p_dis, axis=0), 2).tolist(),
    }


def simulate_uncontrolled_depot_charging(cfg: V2GFleetConfig, sched: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Uncontrolled immediate max-power charging upon return to depot (targets 88% SoC)."""
    B, H = cfg.n_buses, cfg.horizon_h
    e_init = cfg.soc_init_frac * cfg.battery_kwh
    e_target = 0.88 * cfg.battery_kwh
    soc = np.full(B, e_init, dtype=np.float64)
    p_chg = np.zeros((B, H), dtype=np.float64)
    p_dis = np.zeros((B, H), dtype=np.float64)

    for t in range(H):
        for b in range(B):
            if sched["on_route"][b, t]:
                soc[b] -= sched["route_kwh"][b, t]
            else:
                deficit = max(0.0, e_target - soc[b])
                req_kw = min(cfg.p_chg_max_kw, deficit / cfg.eta_chg)
                p_chg[b, t] = req_kw
                soc[b] += cfg.eta_chg * req_kw

    return _audit_fleet_dispatch(cfg, sched, p_chg, p_dis)


def solve_fleet_v2g_lp(
    cfg: V2GFleetConfig,
    sched: Dict[str, np.ndarray],
    allow_v2g: bool = True,
) -> Dict[str, Any]:
    """Solve exact global-optimum V1G or bidirectional V2G fleet dispatch via HiGHS LP."""
    B, H = cfg.n_buses, cfg.horizon_h
    n_bh = B * H
    # Decision vector: [p_chg (B*H), p_dis (B*H), E (B*(H+1)), P_peak (1)]
    off_c = 0
    off_d = n_bh
    off_e = 2 * n_bh
    off_pk = 2 * n_bh + B * (H + 1)
    n_vars = off_pk + 1

    def idx_c(b: int, t: int) -> int:
        return off_c + b * H + t

    def idx_d(b: int, t: int) -> int:
        return off_d + b * H + t

    def idx_e(b: int, t: int) -> int:
        return off_e + b * (H + 1) + t

    c = np.zeros(n_vars, dtype=np.float64)
    for b in range(B):
        for t in range(H):
            c[idx_c(b, t)] = sched["buy_price"][t]
            c[idx_d(b, t)] = -sched["sell_price"][t] + cfg.degradation_usd_per_kwh
    c[off_pk] = cfg.demand_charge_usd_per_kw_day

    # Variable bounds
    e_min = cfg.soc_min_frac * cfg.battery_kwh
    e_max = cfg.soc_max_frac * cfg.battery_kwh
    e_init = cfg.soc_init_frac * cfg.battery_kwh
    bounds: List[Tuple[float, Optional[float]]] = [(0.0, 0.0)] * n_vars

    for b in range(B):
        for t in range(H):
            if sched["on_route"][b, t]:
                bounds[idx_c(b, t)] = (0.0, 0.0)
                bounds[idx_d(b, t)] = (0.0, 0.0)
            else:
                bounds[idx_c(b, t)] = (0.0, cfg.p_chg_max_kw)
                bounds[idx_d(b, t)] = (0.0, cfg.p_dis_max_kw if allow_v2g else 0.0)
        for t in range(H + 1):
            if t == 0:
                bounds[idx_e(b, t)] = (e_init, e_init)
            elif t == H:
                bounds[idx_e(b, t)] = (e_init, e_max)
            else:
                bounds[idx_e(b, t)] = (e_min, e_max)
    bounds[off_pk] = (0.0, cfg.transformer_cap_kw)

    # Equality constraints: SoC transition E[b,t+1] - E[b,t] - eta_c*p_c + (1/eta_d)*p_d = -route_kwh
    eq_rows: List[int] = []
    eq_cols: List[int] = []
    eq_vals: List[float] = []
    b_eq = np.zeros(n_bh, dtype=np.float64)
    r = 0
    for b in range(B):
        for t in range(H):
            eq_rows.extend([r, r, r, r])
            eq_cols.extend([idx_e(b, t + 1), idx_e(b, t), idx_c(b, t), idx_d(b, t)])
            eq_vals.extend([1.0, -1.0, -cfg.eta_chg, 1.0 / cfg.eta_dis])
            b_eq[r] = -sched["route_kwh"][b, t]
            r += 1
    A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_bh, n_vars))

    # Inequality constraints:
    #   (1) base_load[t] + sum_b (p_c[b,t] - p_d[b,t]) - P_peak <= 0   (H rows)
    #   (2) base_load[t] + sum_b (p_c[b,t] - p_d[b,t]) <= transformer_cap_kw (H rows)
    ub_rows: List[int] = []
    ub_cols: List[int] = []
    ub_vals: List[float] = []
    b_ub = np.zeros(2 * H, dtype=np.float64)
    for t in range(H):
        # Row t: epigraph peak constraint
        for b in range(B):
            ub_rows.extend([t, t])
            ub_cols.extend([idx_c(b, t), idx_d(b, t)])
            ub_vals.extend([1.0, -1.0])
        ub_rows.append(t)
        ub_cols.append(off_pk)
        ub_vals.append(-1.0)
        b_ub[t] = -sched["base_load_kw"][t]

        # Row H + t: substation feeder capacity limit
        r2 = H + t
        for b in range(B):
            ub_rows.extend([r2, r2])
            ub_cols.extend([idx_c(b, t), idx_d(b, t)])
            ub_vals.extend([1.0, -1.0])
        b_ub[r2] = cfg.transformer_cap_kw - sched["base_load_kw"][t]
    A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(2 * H, n_vars))

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"V2G LP failed: {res.message}")

    p_chg = res.x[off_c:off_d].reshape(B, H)
    p_dis = res.x[off_d:off_e].reshape(B, H)
    out = _audit_fleet_dispatch(cfg, sched, p_chg, p_dis)
    out["lp_optimal_objective_usd"] = round(float(res.fun), 2)
    return out


def run_ev_fleet_v2g_benchmark() -> Dict[str, Any]:
    """Compare Uncontrolled Charging vs Smart V1G LP vs Bidirectional V2G LP."""
    t0 = time.perf_counter()
    cfg = V2GFleetConfig()
    sched = build_tou_tariff_and_schedules(cfg)

    dumb = simulate_uncontrolled_depot_charging(cfg, sched)
    v1g = solve_fleet_v2g_lp(cfg, sched, allow_v2g=False)
    v2g = solve_fleet_v2g_lp(cfg, sched, allow_v2g=True)

    c_dumb = max(1e-6, dumb["net_total_cost_usd"])
    c_v1g = max(1e-6, v1g["net_total_cost_usd"])
    c_v2g = v2g["net_total_cost_usd"]
    p_dumb = max(1e-6, dumb["peak_grid_load_kw"])
    p_v2g = v2g["peak_grid_load_kw"]

    return {
        "n_buses": cfg.n_buses,
        "transformer_cap_kw": cfg.transformer_cap_kw,
        "total_daily_route_energy_kwh": round(float(np.sum(sched["route_kwh"])), 2),
        "strategies": {
            "uncontrolled_charging": dumb,
            "smart_v1g_lp": v1g,
            "bidirectional_v2g_lp": v2g,
        },
        "improvements": {
            "v2g_cost_reduction_vs_uncontrolled_pct": round(100.0 * (c_dumb - c_v2g) / c_dumb, 2),
            "v2g_cost_reduction_vs_v1g_pct": round(100.0 * (c_v1g - c_v2g) / c_v1g, 2),
            "v2g_peak_load_reduction_vs_uncontrolled_pct": round(100.0 * (p_dumb - p_v2g) / p_dumb, 2),
            "v2g_peak_load_reduction_vs_v1g_pct": round(
                100.0 * (v1g["peak_grid_load_kw"] - p_v2g) / max(1e-6, v1g["peak_grid_load_kw"]), 2
            ),
        },
        "hourly_buy_tariff_usd_kwh": sched["buy_price"].tolist(),
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "V2GFleetConfig",
    "build_tou_tariff_and_schedules",
    "simulate_uncontrolled_depot_charging",
    "solve_fleet_v2g_lp",
    "run_ev_fleet_v2g_benchmark",
]
