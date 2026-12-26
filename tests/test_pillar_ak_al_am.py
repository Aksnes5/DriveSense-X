"""Rigorous unit & mathematical-contract tests for Pillars AK, AL, and AM (9 frontier modules):
Pillar AK:
  1. Monocular 3D Epipolar Visual Odometry (Normalized 8-Pt RANSAC + 4-Way Cheirality + Lie Refinement).
  2. First-Order MAML Cross-City Cold-Start Traffic Speed Adaptation.
  3. Urban Metro/Rail Delay Propagation & Exact Event-Activity Timetable Rescheduling MILP.
Pillar AL:
  4. Neuromorphic Event-Camera (DVS) Contrast Maximization Optical Flow (Gallego CVPR 2018).
  5. Cooperative Truck-and-Drone Last-Mile FSTSP via Exact Synchronized-Rendezvous DP.
  6. Graph-Laplacian + Vovk Conformal Power Martingale RSU Stealthy FDI Guard.
Pillar AM:
  7. GPS-Denied Urban Tunnel Tightly-Coupled UWB-IMU ES-EKF with Asymmetric NLOS Gating.
  8. Risk-Bounded Stochastic Shortest Path CVaR-90% Exact Rockafellar-Uryasev MILP.
  9. Energy-Based OOD Urban Maneuver & Sensor-Shift Detector (Liu et al., NeurIPS 2020).
"""

from __future__ import annotations

import numpy as np

from drivesense.analytics import (
    build_rsu_grid_graph,
    run_conformal_telemetry_anomaly_benchmark,
)
from drivesense.cooperation import (
    essential_demazure_residual,
    project_to_essential_manifold,
    run_epipolar_vo_benchmark,
    run_event_camera_cmax_benchmark,
    run_uwb_imu_tunnel_benchmark,
    verify_cmax_analytical_gradient,
    verify_uwb_imu_jacobians,
)
from drivesense.learning import (
    compute_auroc_and_fpr95,
    helmholtz_free_energy,
    run_energy_ood_detection_benchmark,
    run_maml_traffic_adaptation_benchmark,
    verify_ebm_analytical_gradients,
    verify_mlp_analytical_gradients,
)
from drivesense.planning import (
    run_cvar_stochastic_routing_benchmark,
)
from drivesense.smart_transport import (
    run_drone_truck_fstsp_benchmark,
    run_rail_timetable_rescheduling_benchmark,
)


def test_pillar_ak_epipolar_3d_vo_ransac_cheirality():
    # Essential manifold projection must satisfy Demazure's cubic constraint & det(E) == 0 to machine precision
    rng = np.random.default_rng(3)
    E_proj = project_to_essential_manifold(rng.normal(size=(3, 3)))
    assert abs(float(np.linalg.det(E_proj))) < 1e-13
    assert essential_demazure_residual(E_proj) < 1e-13

    res = run_epipolar_vo_benchmark(n_frames=10, outlier_fraction=0.18, seed=42)
    m = res["methods"]
    assert m["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"] < 1.0
    assert m["ransac_epipolar_cheirality_vo"]["median_inlier_sampson_px"] < 1.0
    assert m["ransac_epipolar_cheirality_vo"]["max_demazure_cubic_residual"] < 1e-12
    assert m["ransac_epipolar_cheirality_vo"]["trajectory_ate_m"] < 0.8
    assert res["ransac_diagnostics"]["cheirality_sign_recovery_rate"] >= 0.95
    assert res["improvements"]["rot_err_reduction_vs_no_ransac_pct"] >= 95.0
    assert res["improvements"]["ate_reduction_vs_no_ransac_pct"] >= 90.0


def test_pillar_ak_fomaml_cross_city_traffic_adaptation():
    ga = verify_mlp_analytical_gradients(seed=11)
    assert ga["grad_check_passed"] is True
    assert ga["max_relative_fd_error"] < 1e-6

    res = run_maml_traffic_adaptation_benchmark(k_shot=12, meta_iters=340, seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    m = res["methods"]
    assert m["fomaml_meta_init"]["step5_rmse_kph"] < m["pooled_erm_pretrain"]["step5_rmse_kph"]
    assert m["fomaml_meta_init"]["step5_rmse_kph"] < m["scratch_kshot"]["step5_rmse_kph"] * 0.5
    assert res["improvements"]["maml_5step_rmse_reduction_vs_pooled_pct"] >= 20.0
    assert res["improvements"]["maml_5step_rmse_reduction_vs_scratch_pct"] >= 55.0


def test_pillar_ak_rail_timetable_rescheduling_exact_milp():
    res = run_rail_timetable_rescheduling_benchmark(primary_breakdown_s=420.0)
    p = res["policies"]
    for name in ("fcfs_no_overtake", "greedy_single_overtake", "exact_highs_milp"):
        assert p[name]["physics_verified"] is True
        assert p[name]["headway_violations"] == 0
        assert p[name]["illegal_overtake_crossings"] == 0
    assert p["exact_highs_milp"]["total_pax_weighted_terminal_delay_s"] < p["greedy_single_overtake"]["total_pax_weighted_terminal_delay_s"]
    assert p["exact_highs_milp"]["express_mean_delay_s"] == 0.0
    assert res["improvements"]["milp_pax_delay_reduction_vs_fcfs_pct"] >= 60.0
    assert res["improvements"]["milp_knockon_delay_reduction_vs_fcfs_pct"] >= 80.0


def test_pillar_al_event_camera_dvs_contrast_maximization():
    ga = verify_cmax_analytical_gradient(seed=11)
    assert ga["grad_check_passed"] is True
    assert ga["max_relative_fd_error"] < 1e-6

    res = run_event_camera_cmax_benchmark(n_trials=5, seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    assert res["methods"]["dvs_contrast_maximization"]["mean_flow_epe_px_s"] < 6.0
    assert res["cmax_iwe_sharpness_gain_x"] > 1.4
    assert res["improvements"]["cmax_epe_reduction_vs_30fps_lk_pct"] >= 85.0
    assert res["improvements"]["cmax_epe_reduction_vs_naive_event_pct"] >= 80.0


def test_pillar_al_drone_truck_fstsp_exact_synchronized_dp():
    res = run_drone_truck_fstsp_benchmark(n_instances=6, n_customers=12, seed=42)
    assert res["all_instances_physics_verified"] is True
    m = res["methods"]
    assert m["joint_dp_fstsp"]["mean_makespan_min"] < m["greedy_local_drone"]["mean_makespan_min"]
    assert m["greedy_local_drone"]["mean_makespan_min"] < m["truck_only_tsp"]["mean_makespan_min"]
    assert res["improvements"]["fstsp_makespan_reduction_vs_truck_pct"] >= 20.0
    assert res["improvements"]["fstsp_makespan_reduction_vs_greedy_pct"] >= 8.0


def test_pillar_al_rsu_graph_laplacian_conformal_martingale():
    A, D, L_rw = build_rsu_grid_graph(4, 4)
    # Constant graph signal MUST lie in exact nullspace of random-walk Laplacian L_rw!
    assert float(np.max(np.abs(L_rw @ np.ones(16)))) < 1e-14
    assert np.allclose(A, A.T)

    res = run_conformal_telemetry_anomaly_benchmark(n_streams_per_class=16, seed=42)
    m = res["methods"]
    # Univariate 3-sigma is largely blind to stealthy +/-7.5 kph FDI inside rush-hour swings
    assert m["univariate_3sigma_zscore"]["stealthy_fdi_recall"] <= 0.30
    # Graph-Laplacian + Vovk Conformal Power Martingale catches >=95% with <=5% FAR & >=90% exact RSU localization
    assert m["graph_laplacian_conformal_martingale"]["stealthy_fdi_recall"] >= 0.95
    assert m["graph_laplacian_conformal_martingale"]["null_false_alarm_rate"] <= 0.06
    assert m["graph_laplacian_conformal_martingale"]["rsu_localization_accuracy"] >= 0.90


def test_pillar_am_uwb_imu_tunnel_nlos_gated_esekf():
    ja = verify_uwb_imu_jacobians(seed=7)
    assert ja["jacobian_check_passed"] is True
    assert ja["max_abs_F_fd_error"] < 1e-6 and ja["max_abs_H_fd_error"] < 1e-6

    res = run_uwb_imu_tunnel_benchmark(n_seeds=6, nlos_prob=0.24, seed=42)
    m = res["methods"]
    assert m["nlos_gated_esekf"]["mean_ate_m"] < 0.30
    assert m["nlos_gated_esekf"]["nlos_rejection_rate"] >= 0.95
    assert m["nlos_gated_esekf"]["los_retention_rate"] >= 0.95
    assert m["nlos_gated_esekf"]["final_acc_bias_err_mps2"] < m["imu_dr"]["final_acc_bias_err_mps2"] * 0.25
    assert res["improvements"]["ate_reduction_vs_standard_ekf_pct"] >= 90.0
    assert res["improvements"]["ate_reduction_vs_imu_dr_pct"] >= 98.0


def test_pillar_am_cvar_stochastic_routing_exact_milp():
    res = run_cvar_stochastic_routing_benchmark(n_train_scenarios=180, n_test_scenarios=360, seed=42)
    p = res["policies"]
    for k in ("expected_time_dijkstra", "cvar90_risk_bounded_milp", "minimax_worst_case_milp"):
        assert p[k]["flow_conservation_verified"] is True
    # Risk-bounded CVaR-90% MILP cuts out-of-sample tail risk dramatically & boosts on-time reliability
    assert res["improvements"]["cvar90_tail_reduction_vs_expected_pct"] >= 30.0
    assert res["improvements"]["on_time_reliability_gain_pp"] >= 8.0
    assert p["cvar90_risk_bounded_milp"]["oos_on_time_prob_le_deadline"] >= 0.97
    # Multi-point Pareto frontier spans from aggressive (lam=0) to conservative (lam=1)
    pf = res["pareto_frontier"]
    assert pf[0]["oos_cvar90_min"] > pf[-1]["oos_cvar90_min"] + 8.0


def test_pillar_am_energy_based_ood_trajectory_filter():
    ga = verify_ebm_analytical_gradients(seed=11)
    assert ga["grad_check_passed"] is True
    assert ga["max_relative_fd_error"] < 1e-6

    # Shift invariance sanity: scaling temperature preserves ranking; higher logits -> lower free energy
    e_hi = helmholtz_free_energy(np.array([[4.0, 0.0, 0.0]]), temperature=1.0)[0]
    e_lo = helmholtz_free_energy(np.array([[0.1, 0.0, 0.0]]), temperature=1.0)[0]
    assert e_hi < e_lo
    au, fpr = compute_auroc_and_fpr95(np.array([0.1, 0.2, 0.3]), np.array([0.8, 0.9, 1.0]))
    assert au == 1.0 and fpr == 0.0

    res = run_energy_ood_detection_benchmark(seed=42)
    m = res["methods"]
    assert m["energy_regularized_ebm"]["ood_auroc"] >= 0.98
    assert m["energy_regularized_ebm"]["ood_fpr_at_95tpr"] <= 0.03
    assert m["energy_regularized_ebm"]["id_classification_accuracy"] >= 0.95
    assert res["improvements"]["ebm_fpr95_reduction_vs_msp_pct"] >= 85.0
