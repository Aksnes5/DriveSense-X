"""Tests for GLOSA + Conformal-IMM CBF, Mobileye RSS, 3D Risk Fields & Lattice Trajectory Planning."""

from __future__ import annotations

import numpy as np
import pytest

from drivesense.forecasting_prob import IMMForecaster
from drivesense.planning import (
    CBFConfig,
    ConformalMPCConfig,
    ConformalSafetyFilterCBF,
    GLOSAEcoAdvisor,
    LatticeTrajectorySelector,
    RSSParams,
    RecedingHorizonConformalMPC,
    SPaTPhaseWindow,
    audit_rss_safety_envelope,
    benchmark_cbf_glosa_planning,
    benchmark_mpc_vs_cbf_comfort,
    compute_probabilistic_risk_field,
    rss_safe_lateral_distance,
    rss_safe_longitudinal_distance,
)


def test_mobileye_rss_longitudinal_and_lateral_monotonicity():
    p = RSSParams(response_time_s=0.6)
    # Closed-form Mobileye RSS stationary worst-case: 0.5*a_acc*rho^2 + (a_acc*rho)^2/(2*a_min_brake)
    expected_zero = 0.5 * p.a_max_accel_mps2 * (p.response_time_s ** 2) + (
        (p.a_max_accel_mps2 * p.response_time_s) ** 2
    ) / (2.0 * p.a_min_brake_mps2)
    assert abs(rss_safe_longitudinal_distance(0.0, 0.0, p) - expected_zero) < 1e-9
    d_slow = rss_safe_longitudinal_distance(8.0, 6.0, p)
    d_fast = rss_safe_longitudinal_distance(16.0, 6.0, p)
    d_faster_lead = rss_safe_longitudinal_distance(16.0, 14.0, p)
    assert expected_zero < d_slow < d_fast
    assert d_faster_lead < d_fast

    lat_ab = rss_safe_lateral_distance(1.2, 0.4, p)
    lat_ba = rss_safe_lateral_distance(0.4, 1.2, p)
    assert abs(lat_ab - lat_ba) < 1e-12
    assert lat_ab > p.lat_fluctuation_m


def test_rss_audit_flags_tailgating_and_passes_safe_gap():
    safe_objs = [{"track_id": 1, "class_id": 2, "x_m": 60.0, "y_m": 0.0, "vx_mps": 10.0, "vy_mps": 0.0}]
    res_safe = audit_rss_safety_envelope(0.0, 0.0, 10.0, 0.0, safe_objs)
    assert res_safe["rss_compliant"] is True
    assert res_safe["violation_count"] == 0
    assert res_safe["min_rss_margin_m"] > 0.0

    risky_objs = [{"track_id": 2, "class_id": 0, "x_m": 10.0, "y_m": 0.2, "vx_mps": 0.0, "vy_mps": 0.0}]
    res_bad = audit_rss_safety_envelope(0.0, 0.0, 12.0, 0.0, risky_objs)
    assert res_bad["rss_compliant"] is False
    assert res_bad["violation_count"] == 1
    assert res_bad["min_rss_margin_m"] < 0.0


def test_glosa_eco_advisor_targets_green_window():
    spat = SPaTPhaseWindow(
        stop_line_x_m=120.0,
        green_start_s=10.0,
        green_end_s=30.0,
        next_green_start_s=60.0,
        next_green_end_s=80.0,
    )
    glosa = GLOSAEcoAdvisor(v_min_mps=3.5, v_max_mps=15.0)
    # 100 m to go, 10 s until green -> ideal target speed is ~10.0 m/s
    v_adv = glosa.recommend_speed(x_ego=20.0, t_now=0.0, spat=spat)
    assert 8.5 <= v_adv <= 11.0
    # Once past stop line, resumes max speed
    assert glosa.recommend_speed(x_ego=125.0, t_now=12.0, spat=spat) == glosa.v_max_mps


def test_conformal_cbf_enforces_braking_against_imminent_vru():
    cbf = ConformalSafetyFilterCBF(CBFConfig(u_min_mps2=-6.0, u_max_mps2=2.5, gamma_vru=1.35))
    imm = IMMForecaster(meas_noise_std=0.15)
    ts = np.arange(5, dtype=np.float64) * 0.2
    vru_hist = np.column_stack((np.full(5, 42.0), np.linspace(1.2, 0.2, 5)))
    fc = imm.forecast(ts, vru_hist, horizon=6, dt_s=0.2)
    out = cbf.filter_control(
        u_nominal=1.5,
        x_ego=30.0,
        v_ego=12.0,
        vru_forecasts=[fc],
        use_conformal_uncertainty=True,
    )
    assert out["cbf_intervened"] is True
    assert out["u_safe_mps2"] < 0.0
    assert out["u_safe_mps2"] >= -6.0


def test_receding_horizon_conformal_mpc_cuts_jerk_and_energy_vs_reactive_cbf():
    mpc = RecedingHorizonConformalMPC(ConformalMPCConfig(horizon=12, dt_s=0.2))
    means = np.column_stack((np.full(12, 42.0), np.linspace(1.5, -0.5, 12)))
    radii = np.linspace(0.6, 2.0, 12)
    u0, diag = mpc.solve_step(
        ego_x=26.0, ego_v=11.0, prev_accel=0.0, v_ref_mps=11.0,
        vru_horizon_means=means, vru_horizon_radii=radii,
    )
    assert -5.5 <= u0 < 0.0
    assert diag["solve_ms"] < 100.0
    assert len(diag["horizon_x"]) == 12

    bench = benchmark_mpc_vs_cbf_comfort(seeds=(19, 31))
    by_p = {r["planner"]: r for r in bench["summary"]}
    cbf_r = by_p["glosa_conformal_imm_cbf"]
    mpc_r = by_p["glosa_conformal_mpc"]
    assert mpc_r["vru_near_miss_lt_3m_mean"] == 0.0
    assert mpc_r["vru_collision_lt_1_8m_mean"] == 0.0
    assert mpc_r["peak_jerk_mps3_mean"] < cbf_r["peak_jerk_mps3_mean"] * 0.45
    assert mpc_r["rms_jerk_mps3_mean"] < cbf_r["rms_jerk_mps3_mean"] * 0.45
    assert mpc_r["traction_energy_j_per_kg_mean"] < cbf_r["traction_energy_j_per_kg_mean"]


def test_cbf_glosa_benchmark_zero_near_misses_and_conformal_margin_gain():
    res = benchmark_cbf_glosa_planning(seeds=(19, 31, 47))
    by_p = {r["planner"]: r for r in res["summary"]}
    naive = by_p["naive_idm"]
    point = by_p["glosa_point_cbf"]
    conf = by_p["glosa_conformal_imm_cbf"]

    assert conf["vru_collision_lt_1_8m_mean"] == 0.0
    assert conf["vru_near_miss_lt_3m_mean"] == 0.0
    assert conf["min_vru_separation_m_mean"] > point["min_vru_separation_m_mean"]
    assert conf["min_vru_separation_m_mean"] > naive["min_vru_separation_m_mean"] + 2.5


def test_probabilistic_risk_field_and_lattice_selector_steer_away_from_vru():
    dt = 0.2
    ts = np.arange(6, dtype=np.float64) * dt
    imm = IMMForecaster(meas_noise_std=0.15)
    # Crossing VRU walking directly into ego lane at x = 14 m
    vru_hist = np.column_stack((np.full(6, 14.0), np.linspace(3.4, 2.0, 6)))
    fc_vru = imm.forecast(ts, vru_hist, horizon=8, dt_s=dt)
    # Slow lead vehicle far ahead
    lead_hist = np.column_stack((np.linspace(24.0, 29.0, 6), np.zeros(6)))
    fc_lead = imm.forecast(ts, lead_hist, horizon=8, dt_s=dt)

    rf = compute_probabilistic_risk_field([fc_vru, fc_lead], [0, 2], x_bounds=(0.0, 40.0), y_bounds=(-6.0, 6.0), nx=32, ny=14)
    tensor = rf["risk_tensor"]
    assert tensor.shape == (8, 14, 32)
    assert float(np.min(tensor)) >= 0.0 and float(np.max(tensor)) <= 1.0
    assert rf["peak_risk"] > 0.55

    # Empty forecast list returns clean zero field
    rf_empty = compute_probabilistic_risk_field([], [], nx=8, ny=6)
    assert rf_empty["peak_risk"] == 0.0

    # Lattice trajectory planner must avoid high-risk cruise
    planner = LatticeTrajectorySelector()
    plan = planner.select_maneuver(ego_x=0.0, ego_y=0.0, ego_v=11.0, forecasts=[fc_vru, fc_lead], agent_classes=[0, 2], horizon=8, dt_s=dt)
    cruise = next(c for c in plan["candidates"] if c["maneuver"] == "keep_lane_cruise")
    sel = plan["selected"]
    assert sel["maneuver"] != "keep_lane_cruise"
    assert sel["max_risk"] < cruise["max_risk"] * 0.5
    assert sel["total_cost"] <= cruise["total_cost"]
