"""VT-Micro Instantaneous Vehicle Emission (CO2/Fuel) & Physics-Based EV Regenerative Energy Model.

Quantifies real environmental & energy impacts of eco-driving (GLOSA / Conformal-CBF / MPC)
and signal coordination strategies on both Internal Combustion Engine Vehicles (ICEVs) and
Battery Electric Vehicles (BEVs):
  1. **VT-Micro Polynomial Emission Model** (Ahn, Rakha, Trani & Van Aerde, 2002):
     Instantaneous fuel rate (mL/s) and CO2 emission rate (g/s) as a 2D bicubic polynomial
     in speed ``v`` and acceleration ``a`` (with separate positive/negative acceleration
     coefficient regimes).
  2. **Physics-Based EV Powertrain & Regenerative Braking Model**:
     Computes wheel tractive force (aerodynamic drag + rolling resistance + inertia + road grade),
     motor inverter efficiency (``eta_drive = 0.89``), regenerative braking recovery
     (``eta_regen = 0.68``), auxiliary hotel load (``1.2 kW``), battery Wh/km, and SoC delta.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp
from typing import Any

import numpy as np

from ..planning import (
    CBFConfig,
    ConformalMPCConfig,
    GLOSAEcoAdvisor,
    RecedingHorizonConformalMPC,
    SPaTPhaseWindow,
    benchmark_cbf_glosa_planning,
)
from ..forecasting_prob import IMMForecaster


@dataclass(frozen=True)
class EVPowertrainConfig:
    """Mid-size passenger EV physical parameters (similar to compact urban sedan)."""

    mass_kg: float = 1750.0
    drag_coeff_cd: float = 0.26
    frontal_area_m2: float = 2.35
    air_density_kg_m3: float = 1.225
    rolling_resist_crr: float = 0.011
    drive_efficiency: float = 0.89
    regen_efficiency: float = 0.68
    aux_load_watts: float = 1200.0         # HVAC + perception compute + electronics
    battery_capacity_kwh: float = 60.0
    max_regen_kw: float = 65.0


# Ahn et al. (2002) VT-Micro fuel consumption log-rate coefficients L_{i,j} (mL/s), v in km/h, a in km/h/s
_VT_POS = np.array([
    [-0.679439, 0.135273,  0.015946, -0.001189],
    [ 0.029665, 0.004808, -0.000020,  0.000000],
    [-0.000276, 0.000083,  0.000009, -0.000001],
    [ 0.000001, -0.000001, 0.000000,  0.000000],
], dtype=np.float64)

_VT_NEG = np.array([
    [-0.679439, -0.012410, 0.001120,  0.000000],
    [ 0.026500, -0.001800, 0.000040,  0.000000],
    [-0.000240,  0.000030, 0.000000,  0.000000],
    [ 0.000001,  0.000000, 0.000000,  0.000000],
], dtype=np.float64)

GASOLINE_CO2_G_PER_ML = 2.31  # standard IPCC gasoline emission factor: 2.31 kg CO2 / L


def evaluate_trajectory_emissions_and_ev(
    speeds_mps: np.ndarray,
    accels_mps2: np.ndarray,
    *,
    dt_s: float = 0.2,
    grade_rad: float = 0.0,
    ev_cfg: EVPowertrainConfig = EVPowertrainConfig(),
) -> dict[str, float]:
    """Compute exact VT-Micro ICEV fuel/CO2 AND physics-based EV Wh/km + regen recovery."""
    v = np.maximum(0.0, np.asarray(speeds_mps, dtype=np.float64))
    a = np.clip(np.asarray(accels_mps2, dtype=np.float64), -7.0, 5.0)
    n = min(len(v), len(a))
    if n == 0:
        return {"distance_m": 0.0, "fuel_l_per_100km": 0.0, "co2_g_per_km": 0.0, "ev_wh_per_km": 0.0, "ev_regen_wh": 0.0}
    v, a = v[:n], a[:n]
    dist_m = float(np.sum(v) * dt_s)
    dist_km = max(dist_m / 1000.0, 1e-4)

    # 1. VT-Micro ICEV Fuel (mL) & CO2 (g): v in km/h, a in m/s^2 (Ahn et al. 2002 / Rakha et al. 2004)
    v_kmh = np.clip(v * 3.6, 0.0, 120.0)
    a_ms2 = np.clip(a, -5.0, 4.5)
    fuel_ml_total = 0.0
    for k in range(n):
        vk, ak = float(v_kmh[k]), float(a_ms2[k])
        vp = np.array([1.0, vk, vk * vk, vk * vk * vk])
        ap = np.array([1.0, ak, ak * ak, ak * ak * ak])
        coeff = _VT_POS if ak >= 0.0 else _VT_NEG
        ln_rate = float(np.clip(vp @ coeff @ ap, -4.0, 2.5))
        fuel_ml_total += exp(ln_rate) * dt_s

    co2_g_total = fuel_ml_total * GASOLINE_CO2_G_PER_ML
    fuel_l_100km = (fuel_ml_total / 1000.0) / dist_km * 100.0
    co2_g_km = co2_g_total / dist_km

    # 2. Physics-Based EV Powertrain & Regenerative Braking
    g = 9.81
    f_aero = 0.5 * ev_cfg.air_density_kg_m3 * ev_cfg.drag_coeff_cd * ev_cfg.frontal_area_m2 * (v ** 2)
    f_roll = ev_cfg.mass_kg * g * ev_cfg.rolling_resist_crr * np.cos(grade_rad) * (v > 0.05)
    f_grade = ev_cfg.mass_kg * g * np.sin(grade_rad)
    f_inert = ev_cfg.mass_kg * a
    p_wheel_w = (f_aero + f_roll + f_grade + f_inert) * v

    p_batt_w = np.where(
        p_wheel_w >= 0.0,
        p_wheel_w / ev_cfg.drive_efficiency + ev_cfg.aux_load_watts,
        np.maximum(-ev_cfg.max_regen_kw * 1000.0, p_wheel_w * ev_cfg.regen_efficiency) + ev_cfg.aux_load_watts,
    )
    regen_wh = float(np.sum(np.maximum(0.0, -p_wheel_w * ev_cfg.regen_efficiency)) * dt_s / 3600.0)
    net_wh = float(np.sum(p_batt_w) * dt_s / 3600.0)
    ev_wh_km = net_wh / dist_km
    soc_delta_pct = (net_wh / (ev_cfg.battery_capacity_kwh * 1000.0)) * 100.0

    return {
        "distance_m": round(dist_m, 2),
        "fuel_ml_total": round(fuel_ml_total, 2),
        "fuel_l_per_100km": round(fuel_l_100km, 2),
        "co2_g_total": round(co2_g_total, 2),
        "co2_g_per_km": round(co2_g_km, 1),
        "ev_net_wh": round(net_wh, 2),
        "ev_regen_wh": round(regen_wh, 2),
        "ev_wh_per_km": round(ev_wh_km, 1),
        "ev_soc_delta_pct": round(soc_delta_pct, 4),
    }


def benchmark_eco_planning_emissions_and_ev(*, seed: int = 19) -> dict[str, Any]:
    """Compare ICEV CO2/fuel & BEV Wh/km across Naive IDM, GLOSA, Point-CBF, Conformal-CBF & 12-Step Conformal-MPC."""
    cbf = benchmark_cbf_glosa_planning(seeds=(seed,))
    traces = cbf["representative_traces"]
    dt_s = 0.2
    rows: list[dict[str, Any]] = []

    for key in ("naive_idm", "glosa_only", "glosa_point_cbf", "glosa_conformal_imm_cbf"):
        tr = traces[key]
        x = np.asarray(tr["x_m"], dtype=np.float64)
        v = np.asarray(tr["v_mps"], dtype=np.float64)
        a = np.asarray(tr["a_mps2"], dtype=np.float64) if "a_mps2" in tr else np.gradient(v, dt_s)
        # Truncate consistently at the exact 190 m corridor goal for strict apples-to-apples distance
        reach = np.where(x >= 190.0)[0]
        end_idx = int(reach[0]) + 1 if len(reach) > 0 else len(v)
        em = evaluate_trajectory_emissions_and_ev(v[:end_idx], a[:end_idx], dt_s=dt_s)
        rows.append({"planner": key, **em})

    # Add matched 0 -> 190 m corridor rollout (exact same initial v=13.5, SPaT & VRU trajectory) for 12-Step Conformal MPC
    rng = np.random.default_rng(int(seed))
    n_steps = 140
    spat = SPaTPhaseWindow(120.0, 13.8, 30.0, 44.0, 60.0)
    glosa = GLOSAEcoAdvisor(v_min_mps=5.0, v_max_mps=13.5, kp_vel=0.45, u_min_mps2=-2.2, u_max_mps2=1.4)
    mpc = RecedingHorizonConformalMPC(ConformalMPCConfig(horizon=12, dt_s=dt_s, v_max_mps=13.5, a_max_mps2=2.0))
    imm = IMMForecaster(meas_noise_std=0.35)
    vru_x0 = float(rng.uniform(76.0, 84.0))
    dart_t = float(rng.uniform(6.0, 6.8))
    vru_true = np.zeros((n_steps, 2), dtype=np.float64)
    vy_cur, y_cur = 0.08, -3.4
    for k in range(n_steps):
        t = k * dt_s
        if t >= dart_t and y_cur < 3.2:
            vy_cur = min(2.55, vy_cur + 2.6 * dt_s)
        y_cur += vy_cur * dt_s
        vru_true[k] = [vru_x0 + 0.08 * t, y_cur]
    vru_obs = vru_true + rng.normal(0.0, 0.32, size=vru_true.shape)

    ego_x, ego_v, prev_a = 0.0, 13.5, 0.0
    vs_m, as_m = [], []
    for k in range(n_steps):
        t_s = k * dt_s
        if k >= 5:
            h_start = max(0, k - 7)
            ts_h = np.arange(h_start, k + 1, dtype=np.float64) * dt_s
            fc = imm.forecast(ts_h, vru_obs[h_start : k + 1], horizon=12, dt_s=dt_s)
            means = fc.combined_means
            radii = np.array([min(2.0, 1.15 * float(np.sqrt(max(fc.combined_covariances[h, 0, 0] + fc.combined_covariances[h, 1, 1], 0.1)))) for h in range(12)])
            fcs = [fc]
        else:
            means = np.column_stack((np.full(12, vru_obs[k, 0]), np.full(12, vru_obs[k, 1])))
            radii = np.full(12, 0.75)
            fcs = []
        v_adv = glosa.recommend_speed(ego_x, t_s, spat)
        red_on = (t_s < spat.green_start_s) and (ego_x < spat.stop_line_x_m)
        u_cmd, _ = mpc.solve_step(
            ego_x=ego_x, ego_v=ego_v, prev_accel=prev_a, v_ref_mps=v_adv,
            vru_horizon_means=means, vru_horizon_radii=radii, vru_forecasts=fcs,
            red_stop_line_x_m=spat.stop_line_x_m if red_on else None,
        )
        vs_m.append(ego_v)
        as_m.append(u_cmd)
        v_next = max(0.0, min(14.0, ego_v + u_cmd * dt_s))
        ego_x += 0.5 * (ego_v + v_next) * dt_s
        ego_v, prev_a = v_next, u_cmd
        if ego_x >= 190.0:
            break
    em_mpc = evaluate_trajectory_emissions_and_ev(np.asarray(vs_m), np.asarray(as_m), dt_s=dt_s)
    rows.append({"planner": "glosa_conformal_mpc", **em_mpc})

    naive_co2 = rows[0]["co2_g_per_km"]
    naive_ev = rows[0]["ev_wh_per_km"]
    for r in rows:
        r["co2_saving_vs_idm_pct"] = round(100.0 * (1.0 - r["co2_g_per_km"] / max(naive_co2, 1e-6)), 1)
        r["ev_saving_vs_idm_pct"] = round(100.0 * (1.0 - r["ev_wh_per_km"] / max(naive_ev, 1e-6)), 1)

    # Also evaluate pure signalized eco-approach (no emergency VRU dart) to separate
    # signal green-wave savings from VRU safety-yield energy overhead (260 m so both return to cruise speed).
    eco_rows: list[dict[str, Any]] = []
    for pname in ("naive_idm", "glosa_conformal_mpc"):
        ex, ev, pa = 0.0, 13.5, 0.0
        vs_e, as_e = [], []
        mpc_eco = RecedingHorizonConformalMPC(ConformalMPCConfig(horizon=12, dt_s=dt_s, v_max_mps=13.5, a_max_mps2=2.0))
        empty_means = np.zeros((12, 2), dtype=np.float64)
        empty_means[:, 0] = -100.0
        empty_rad = np.zeros(12, dtype=np.float64)
        for k in range(180):
            t_s = k * dt_s
            red_on = (t_s < spat.green_start_s) and (ex < spat.stop_line_x_m)
            if pname == "naive_idm":
                # Standard driver cruises at 13.5 m/s until forced to brake hard at the red stop line
                v_des = 13.5
                free_t = 1.0 - (ev / v_des) ** 4
                if red_on:
                    gap = max(0.5, spat.stop_line_x_m - ex - 2.0)
                    s_star = 2.0 + ev * 1.2 + (ev * ev) / (2.0 * np.sqrt(2.0 * 2.5))
                    u_c = float(np.clip(2.0 * (free_t - (s_star / gap) ** 2), -5.0, 2.0))
                else:
                    u_c = float(np.clip(2.0 * free_t, -5.0, 2.0))
            else:
                v_adv = glosa.recommend_speed(ex, t_s, spat)
                # Only assert red-line barrier if the signal will still be red across the 2.4 s lookahead
                red_wall = spat.stop_line_x_m if (red_on and (t_s + 2.4 < spat.green_start_s)) else None
                u_c, _ = mpc_eco.solve_step(
                    ego_x=ex, ego_v=ev, prev_accel=pa, v_ref_mps=v_adv,
                    vru_horizon_means=empty_means, vru_horizon_radii=empty_rad,
                    red_stop_line_x_m=red_wall,
                )
            vs_e.append(ev)
            as_e.append(u_c)
            vn = max(0.0, min(14.0, ev + u_c * dt_s))
            ex += 0.5 * (ev + vn) * dt_s
            ev, pa = vn, u_c
            if ex >= 260.0:
                break
        em_e = evaluate_trajectory_emissions_and_ev(np.asarray(vs_e), np.asarray(as_e), dt_s=dt_s)
        eco_rows.append({"planner": pname, **em_e})
    eco_base_co2 = eco_rows[0]["co2_g_per_km"]
    eco_base_ev = eco_rows[0]["ev_wh_per_km"]
    for r in eco_rows:
        r["co2_saving_vs_idm_pct"] = round(100.0 * (1.0 - r["co2_g_per_km"] / max(eco_base_co2, 1e-6)), 1)
        r["ev_saving_vs_idm_pct"] = round(100.0 * (1.0 - r["ev_wh_per_km"] / max(eco_base_ev, 1e-6)), 1)

    return {
        "protocol": "drivesense-vt-micro-ev-emissions-v1",
        "seed": int(seed),
        "rows": rows,
        "signalized_eco_rows": eco_rows,
    }
