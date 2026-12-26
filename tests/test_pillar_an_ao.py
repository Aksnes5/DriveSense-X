"""Rigorous unit & mathematical-contract tests for Pillars AN and AO (6 frontier modules):
Pillar AN:
  1. Multi-Resolution 3D Normal Distributions Transform (NDT) Registration on SE(3) vs ICP.
  2. Coupled Supersegment Road-Graph GNN for Multi-Hop Route ETA Prediction (CIKM 2021).
  3. Dynamic Smart-Parking Pricing & Cruising-for-Parking Elimination via Exact Bellman MDP.
Pillar AO:
  4. Edge Tensor Compiler: Algebraic Operator Fusion & Static Liveness Memory-Arena Packing.
  5. Multi-Agent Reciprocal Collision Avoidance (RVO2 ORCA Half-Plane LP) for Mixed AV-VRU Plazas.
  6. Unified 5-Layer Cross-Pillar Smart-City Digital Nexus Leave-One-Out Ablation.
"""

from __future__ import annotations

from drivesense.analytics import (
    run_tensor_compiler_fusion_benchmark,
    verify_conv_bn_relu_algebraic_fusion,
)
from drivesense.cooperation import (
    run_ndt_3d_registration_benchmark,
    verify_ndt_se3_gradient,
)
from drivesense.learning import (
    run_graph_neural_eta_benchmark,
    verify_eta_gnn_gradients,
)
from drivesense.planning import (
    run_orca_multi_agent_crowd_benchmark,
)
from drivesense.simulation import (
    run_integrated_smart_corridor_nexus,
)
from drivesense.smart_transport import (
    run_smart_parking_cruising_mdp_benchmark,
)


def test_pillar_an_3d_multires_ndt_registration_vs_icp():
    ga = verify_ndt_se3_gradient(seed=7)
    assert ga["grad_check_passed"] is True
    assert ga["max_relative_fd_error"] < 1e-6

    res = run_ndt_3d_registration_benchmark(n_trials=6, dynamic_clutter_ratio=0.18, seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    m = res["methods"]
    assert m["multires_3d_ndt_se3"]["mean_trans_err_m"] < 0.12
    assert m["multires_3d_ndt_se3"]["convergence_rate_lt_0p25m"] == 1.0
    assert res["improvements"]["ndt_trans_err_reduction_vs_icp_pct"] >= 70.0


def test_pillar_an_supersegment_road_graph_eta_gnn():
    ga = verify_eta_gnn_gradients(seed=7)
    assert ga["grad_check_passed"] is True
    assert ga["max_relative_fd_error"] < 1e-6

    res = run_graph_neural_eta_benchmark(seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    m = res["models"]
    assert m["supersegment_road_gnn"]["route_eta_mae_s"] < m["isolated_link_mlp"]["route_eta_mae_s"] * 0.5
    assert m["supersegment_road_gnn"]["route_eta_mape_pct"] < 4.5
    assert res["improvements"]["gnn_route_mae_reduction_vs_mlp_pct"] >= 50.0
    assert res["improvements"]["gnn_spillback_mae_reduction_vs_mlp_pct"] >= 50.0


def test_pillar_an_smart_parking_cruising_bellman_mdp():
    res = run_smart_parking_cruising_mdp_benchmark(n_bays=20)
    assert res["bellman_span_residual"] < 1e-8
    p = res["policies"]
    for k in ("flat_underpriced_1usd", "static_peak_4usd", "bellman_dynamic_mdp"):
        assert p[k]["stationary_distribution_residual"] < 1e-13
    # Monotonic non-decreasing optimal dynamic meter price curve as occupancy fills!
    curve = res["optimal_price_curve_q0"]
    assert all(curve[i] <= curve[i + 1] + 1e-9 for i in range(len(curve) - 1))
    assert curve[-1] > curve[0]
    assert res["improvements"]["cruising_vkt_reduction_vs_cheap_pct"] >= 95.0
    assert res["improvements"]["social_welfare_gain_vs_static_usd_hr"] > 5.0
    assert 75.0 <= p["bellman_dynamic_mdp"]["mean_occupancy_pct"] <= 90.0


def test_pillar_ao_edge_tensor_compiler_fusion_and_arena_packing():
    eq = verify_conv_bn_relu_algebraic_fusion(seed=42)
    assert eq["numerical_equivalence_passed"] is True
    assert eq["max_abs_numerical_diff"] < 1e-12

    res = run_tensor_compiler_fusion_benchmark(seed=42)
    m = res["modes"]
    for k in m:
        assert m[k]["memory_safety_verified"] is True
    assert m["fused_plus_liveness_arena"]["n_kernel_launches"] < m["eager_unfused_no_reuse"]["n_kernel_launches"]
    assert res["improvements"]["peak_memory_reduction_pct"] >= 70.0
    assert res["improvements"]["dram_traffic_reduction_pct"] >= 40.0
    assert res["improvements"]["edge_speedup_x"] >= 1.7


def test_pillar_ao_orca_multi_agent_reciprocal_crowd_nav():
    res = run_orca_multi_agent_crowd_benchmark(n_seeds=4, n_agents=12, seed=42)
    p = res["policies"]
    assert p["naive_straight"]["collision_free_rate"] == 0.0
    assert p["social_force_apf"]["collision_free_rate"] == 0.0
    assert p["orca_reciprocal_lp"]["collision_free_rate"] == 1.0
    assert p["orca_reciprocal_lp"]["mean_collision_steps"] == 0.0
    assert p["orca_reciprocal_lp"]["mean_min_clearance_m"] > 0.0
    assert p["orca_reciprocal_lp"]["mean_goal_arrival_rate"] == 1.0


def test_pillar_ao_unified_5layer_smart_corridor_nexus():
    res = run_integrated_smart_corridor_nexus(seed=42)
    assert res["full_nexus_beats_all_leave_one_out_ablations"] is True
    ab = res["ablations"]
    assert ab["unprotected_baseline_stack"]["gates_passed_of_5"] == 0
    assert ab["full_5layer_drivesense_nexus"]["gates_passed_of_5"] == 5
    assert ab["full_5layer_drivesense_nexus"]["all_5_safety_gates_passed"] is True
    assert ab["full_5layer_drivesense_nexus"]["joint_end_to_end_reliability"] >= 0.85
    # Every single leave-one-out ablation must strictly fail at least 1 safety/reliability gate
    for k, v in ab.items():
        if k != "full_5layer_drivesense_nexus":
            assert v["all_5_safety_gates_passed"] is False
