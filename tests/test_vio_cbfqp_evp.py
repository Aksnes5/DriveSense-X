"""Regression tests for Pillar R: VIO ES-EKF Tunnel Localization, Exact KKT CBF-QP Platoon Safety, & V2I EVP Routing."""

from __future__ import annotations

from drivesense.cooperation import benchmark_vio_esekf_tunnel_localization
from drivesense.planning import (
    PlatoonCBFConfig,
    benchmark_cbf_qp_platoon_safety,
    solve_cbf_qp_exact_kkt,
)
from drivesense.smart_transport import benchmark_emergency_evp_corridor


def test_vio_esekf_tunnel_localization_and_bias_recovery() -> None:
    """7-state ES-EKF+VO+ZUPT slashes 11s GPS-blackout tunnel RMSE >92% with consistent NEES & gyro bias lock."""
    res = benchmark_vio_esekf_tunnel_localization(seeds=(19, 31))
    by_m = {r["method"]: r for r in res["summary"]}
    imu = by_m["raw_imu_dead_reckoning"]
    gnss = by_m["gnss_cv_tunnel_extrap"]
    ekf = by_m["esekf_vio_zupt_ours"]

    assert res["tunnel_rmse_reduction_vs_imu_pct"] >= 92.0
    assert ekf["tunnel_rmse_m"] < 2.0
    assert ekf["tunnel_rmse_m"] < gnss["tunnel_rmse_m"] * 0.10
    assert ekf["gyro_bias_err_rads"] < imu["gyro_bias_err_rads"] * 0.25
    assert ekf["tunnel_mean_2d_nees"] <= 3.5


def test_cbf_qp_exact_kkt_and_forward_invariant_platoon_safety() -> None:
    """Active-set CBF-QP satisfies exact KKT complementarity & enforces collision-free forward invariance h >= 0."""
    cfg = PlatoonCBFConfig()
    # Active constraint case: nominal asks for +2.0 m/s^2 while close to slower lead vehicle
    qp = solve_cbf_qp_exact_kkt(2.0, gap_m=8.0, v_ego=18.0, v_lead=14.0, a_lead_est=-3.0, cfg=cfg)
    assert qp["u_star"] < 0.0
    assert qp["lambda_cbf"] > 0.0
    assert qp["kkt_complementarity_err"] < 1e-11

    res = benchmark_cbf_qp_platoon_safety()
    by_c = {r["controller"]: r for r in res["summary"]}
    nom = by_c["nominal_cacc_unfiltered"]
    aeb = by_c["reactive_aeb_threshold"]
    cbf = by_c["cbf_qp_safety_filter_ours"]

    assert nom["collision_free"] is False
    assert aeb["collision_free"] is False
    assert cbf["collision_free"] is True
    assert cbf["collision_steps"] == 0
    assert cbf["min_interveh_gap_m"] >= 2.0
    assert cbf["min_barrier_h_m"] >= -1e-6  # exact forward invariance!
    assert cbf["max_kkt_residual"] < 1e-10
    assert res["jerk_reduction_vs_aeb_pct"] >= 50.0


def test_v2i_emergency_green_corridor_evp_routing() -> None:
    """Connected V2I EVP + TD-A* eliminates red stops, hits 100% 5-min golden window, and cuts response time >40%."""
    res = benchmark_emergency_evp_corridor(seeds=(19, 31, 47, 61))
    by_s = {r["strategy"]: r for r in res["summary"]}
    st = by_s["static_shortest_no_preempt"]
    td = by_s["congestion_td_astar"]
    evp = by_s["v2i_green_corridor_evp_ours"]

    assert td["mean_response_time_s"] < st["mean_response_time_s"]
    assert res["response_time_reduction_pct"] >= 40.0
    assert evp["mean_red_stops"] == 0.0
    assert evp["golden_5min_compliance_pct"] == 100.0
    assert evp["side_street_recovery_s_per_int"] > 0.0  # honest accounting of civilian recovery!
