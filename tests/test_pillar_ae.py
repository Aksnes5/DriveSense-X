"""Unit, mathematical invariant, and benchmark tests for Pillar AE.

Covers:
  - 6-DoF LiDAR-Camera se(3) GNC IRLS Extrinsic Calibration & Frustum Fusion
  - Continuous-Time Neural ODE with exact RK4 adjoint backprop on irregular V2X probes
  - Electric Transit Fleet Vehicle-to-Grid (V2G) Smart-Grid Co-Optimization LP
"""

from __future__ import annotations

from drivesense.cooperation.lidar_camera_extrinsic_calib import (
    run_lidar_camera_extrinsic_benchmark,
    verify_se3_projection_jacobian,
)
from drivesense.learning.neural_ode_traffic_surrogate import (
    run_neural_ode_traffic_benchmark,
    verify_neural_ode_gradients,
)
from drivesense.smart_transport.ev_fleet_v2g_dispatch import run_ev_fleet_v2g_benchmark


def test_lidar_camera_se3_gnc_calibration_and_frustum_fusion():
    jac = verify_se3_projection_jacobian(seed=13)
    assert jac["jacobian_check_passed"] is True
    assert jac["max_relative_jacobian_err"] < 1e-6

    res = run_lidar_camera_extrinsic_benchmark(n_trials=6, seed=42)
    m = res["methods"]
    assert m["gnc_se3_irls"]["mean_rot_err_deg"] < 0.10
    assert m["gnc_se3_irls"]["mean_trans_err_m"] < 0.025
    assert m["gnc_se3_irls"]["mean_rot_err_deg"] < m["l2_gauss_newton"]["mean_rot_err_deg"] * 0.20
    assert m["gnc_se3_irls"]["frustum_2d_3d_match_acc"] >= 0.98
    assert m["uncalibrated"]["frustum_2d_3d_match_acc"] < 0.25
    assert m["gnc_se3_irls"]["gross_outlier_rejection_rate"] >= 0.95


def test_neural_ode_exact_rk4_backprop_and_ood_dropout_generalization():
    g = verify_neural_ode_gradients(seed=17)
    assert g["grad_check_passed"] is True
    assert g["max_relative_grad_err"] < 1e-6

    res = run_neural_ode_traffic_benchmark(seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    id_m = res["in_dist_irregular_dt"]
    ood_m = res["ood_2x_dropout_dt"]
    assert id_m["neural_ode_rk4"]["gap_rmse_m"] < id_m["discrete_resnet"]["gap_rmse_m"] * 0.25
    assert ood_m["neural_ode_rk4"]["gap_rmse_m"] < ood_m["discrete_resnet"]["gap_rmse_m"] * 0.30
    assert ood_m["neural_ode_rk4"]["gap_rmse_m"] < ood_m["constant_velocity"]["gap_rmse_m"] * 0.45
    assert ood_m["neural_ode_rk4"]["vel_rmse_mps"] < ood_m["discrete_resnet"]["vel_rmse_mps"] * 0.60


def test_ev_fleet_v2g_smart_grid_lp_peak_shaving_and_arbitrage():
    res = run_ev_fleet_v2g_benchmark()
    st = res["strategies"]
    for name in ("uncontrolled_charging", "smart_v1g_lp", "bidirectional_v2g_lp"):
        assert st[name]["physics_verified"] is True

    assert st["uncontrolled_charging"]["transformer_overload_hours"] >= 1
    assert st["smart_v1g_lp"]["transformer_overload_hours"] == 0
    assert st["bidirectional_v2g_lp"]["transformer_overload_hours"] == 0

    assert st["bidirectional_v2g_lp"]["total_v2g_discharged_kwh"] > 100.0
    assert st["bidirectional_v2g_lp"]["net_total_cost_usd"] < st["smart_v1g_lp"]["net_total_cost_usd"] * 0.94
    assert st["bidirectional_v2g_lp"]["net_total_cost_usd"] < st["uncontrolled_charging"]["net_total_cost_usd"] * 0.45
    assert st["bidirectional_v2g_lp"]["peak_grid_load_kw"] < st["smart_v1g_lp"]["peak_grid_load_kw"]
    assert st["bidirectional_v2g_lp"]["peak_grid_load_kw"] < st["uncontrolled_charging"]["peak_grid_load_kw"] * 0.45
    assert st["bidirectional_v2g_lp"]["evening_superpeak_load_kw"] < st["smart_v1g_lp"]["evening_superpeak_load_kw"]
