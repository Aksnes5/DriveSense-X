"""Tests for LiDAR BEV ICP Odometry, EV RCSP & Convex Smart Charging, Werling Frenet Lattice, Calibration/CRC, and AID."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    benchmark_lidar_bev_icp_odometry,
    icp_point_to_plane,
    transform_points_se2,
)
from drivesense.planning import (
    QuarticPolynomial,
    QuinticPolynomial,
    benchmark_frenet_optimal_lattice_curved_road,
)
from drivesense.smart_transport import (
    benchmark_ev_charging_and_routing,
    benchmark_traffic_incident_detection,
)
from drivesense.uncertainty import (
    PAVIsotonicCalibrator,
    TemperatureScaler,
    benchmark_calibration_and_crc,
    compute_calibration_metrics,
    conformal_risk_control_fnr,
)


def test_lidar_bev_icp_trimmed_p2pl_eliminates_dynamic_drift():
    # Exact synthetic recovery test on noise-free L-corner point cloud
    wall = np.vstack([
        np.column_stack((np.linspace(0, 12, 35), np.zeros(35))),
        np.column_stack((np.zeros(35), np.linspace(0, 12, 35))),
    ])
    true_pose = (0.45, -0.35, 0.12)
    tgt = transform_points_se2(wall, true_pose)
    est, _ = icp_point_to_plane(wall, tgt, init_pose=(0.0, 0.0, 0.0), max_iters=30)
    assert np.hypot(est[0] - true_pose[0], est[1] - true_pose[1]) < 0.05
    assert abs(est[2] - true_pose[2]) < 0.02

    bench = benchmark_lidar_bev_icp_odometry(seeds=(19, 31), n_frames=20)
    rows = {r["method"]: r for r in bench["summary"]}
    assert rows["trimmed_huber_p2pl_icp_ours"]["ate_rmse_m_mean"] < 0.15
    assert rows["trimmed_huber_p2pl_icp_ours"]["ate_rmse_m_mean"] < rows["noisy_wheel_odom"]["ate_rmse_m_mean"] * 0.1
    assert rows["trimmed_huber_p2pl_icp_ours"]["ate_rmse_m_mean"] < rows["point_to_point_icp"]["ate_rmse_m_mean"] * 0.1


def test_ev_rcsp_eco_routing_and_convex_smart_charging():
    res = benchmark_ev_charging_and_routing(seeds=(19, 31))
    rt = {r["router"]: r for r in res["ev_routing_summary"]}
    assert rt["fastest_time_naive"]["stranding_rate"] > 0.15
    assert rt["soc_constrained_rcsp_ours"]["stranding_rate"] == 0.0
    assert rt["soc_constrained_rcsp_ours"]["mean_energy_kwh"] <= rt["fastest_time_naive"]["mean_energy_kwh"] + 0.2

    ch = {r["strategy"]: r for r in res["smart_charging_summary"]}
    assert ch["uncoordinated_plug_in"]["feeder_overload_hours"] > 0
    assert ch["naive_tou_cost_only"]["feeder_overload_hours"] > 0
    assert ch["convex_valley_filling_ours"]["feeder_overload_hours"] == 0
    assert ch["convex_valley_filling_ours"]["peak_substation_kw"] < ch["uncoordinated_plug_in"]["peak_substation_kw"] * 0.7
    assert ch["convex_valley_filling_ours"]["charging_cost_usd"] < ch["uncoordinated_plug_in"]["charging_cost_usd"] * 0.5
    assert ch["convex_valley_filling_ours"]["soc_fulfillment_pct"] >= 98.5


def test_werling_frenet_optimal_lattice_polynomials_and_overtake():
    # Exact boundary-value verification for Quintic & Quartic polynomials
    q5 = QuinticPolynomial(0.0, 0.2, -0.1, 3.5, 0.0, 0.0, 4.0)
    p, v, a, _ = q5.eval_all(np.array([0.0, 4.0]))
    assert abs(p[0] - 0.0) < 1e-9 and abs(p[1] - 3.5) < 1e-9
    assert abs(v[1] - 0.0) < 1e-9 and abs(a[1] - 0.0) < 1e-9

    q4 = QuarticPolynomial(10.0, 8.0, 0.5, 12.5, 0.0, 4.0)
    p4, v4, a4, _ = q4.eval_all(np.array([0.0, 4.0]))
    assert abs(p4[0] - 10.0) < 1e-9 and abs(v4[1] - 12.5) < 1e-9 and abs(a4[1] - 0.0) < 1e-9

    bench = benchmark_frenet_optimal_lattice_curved_road()
    assert bench["completed_overtake"] is True
    rows = {r["planner"]: r for r in bench["summary"]}
    ours = rows["werling_frenet_lattice_ours"]
    idm = rows["lane_keeping_idm_baseline"]
    assert ours["collisions"] == 0
    assert ours["overtook_slow_truck"] is True
    assert ours["mean_speed_mps"] > idm["mean_speed_mps"] + 3.5
    assert ours["max_lat_accel_mps2"] < 3.5


def test_posthoc_calibration_pav_and_conformal_risk_control():
    # Exact monotone invariant of PAV isotonic regression
    rng = np.random.default_rng(7)
    sc = rng.uniform(0.0, 1.0, size=200)
    y = (rng.random(200) < sc).astype(np.float64)
    iso = PAVIsotonicCalibrator().fit(sc, y)
    grid = np.linspace(0.0, 1.0, 50)
    preds = iso.predict_proba(grid)
    assert np.all(np.diff(preds) >= -1e-9)

    bench = benchmark_calibration_and_crc(seeds=(19, 31, 47))
    cal = {r["method"]: r for r in bench["calibration_summary"]}
    assert cal["temperature_scaling"]["adaptive_ece_mean"] < cal["raw_uncalibrated"]["adaptive_ece_mean"] * 0.4
    assert cal["pav_isotonic_ours"]["adaptive_ece_mean"] < cal["raw_uncalibrated"]["adaptive_ece_mean"] * 0.45
    assert cal["temperature_scaling"]["nll_mean"] < cal["raw_uncalibrated"]["nll_mean"] - 0.15

    crc = bench["conformal_risk_control_fnr"]
    assert crc["crc_satisfies_alpha_bound"] is True
    assert crc["crc_guaranteed_test_fnr"] <= 0.055


def test_automatic_incident_detection_ctm_cusum():
    res = benchmark_traffic_incident_detection(n_incident_eps=18, n_normal_eps=12, seed=19)
    rows = {r["detector"]: r for r in res["summary"]}
    ours = rows["ctm_residual_cusum_ours"]
    assert ours["detection_rate_pct"] >= 90.0
    assert ours["false_alarm_rate_pct"] <= 5.0
    assert ours["f1_score"] > rows["california_algo7"]["f1_score"]
    assert ours["f1_score"] > rows["mcmaster_catastrophe"]["f1_score"]
    assert ours["mttd_s"] <= rows["california_algo7"]["mttd_s"]
