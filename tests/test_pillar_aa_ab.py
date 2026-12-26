"""Unit, mathematical invariant, and benchmark tests for Pillars AA & AB.

Covers:
  - 3D LiDAR RANSAC ground segmentation, KD-Tree DBSCAN, L-Shape OBB & exact 3D IoU
  - Multi-Agent RL (CTDE VDN & QMIX hypernetwork gradients, IGM monotonicity, conservation)
  - Asymptotically Optimal RRT* & Informed RRT* prolate-ellipse sampling & SAT clearance
  - Practical Byzantine Fault-Tolerant (PBFT) RSU consensus & View-Change protocol
  - Deterministic RTOS Scheduler (Exact Joseph-Pandya RTA, Priority Inversion & PIP, DDS QoS)
  - High-Capacity Dynamic Ridesharing RTV Shareability Graph & Exact HiGHS MILP
"""

from __future__ import annotations

import math
import numpy as np

from drivesense.cooperation.lidar_3d_detection import (
    Box3D,
    convex_polygon_intersection_area,
    oriented_box_3d_iou,
    oriented_box_bev_iou,
    run_lidar_3d_detection_benchmark,
)
from drivesense.smart_transport.marl_qmix_corridor import (
    run_marl_qmix_corridor_benchmark,
    verify_qmix_gradients,
)
from drivesense.planning.kinodynamic_rrt_star import (
    OrientedRect,
    run_kinodynamic_rrt_star_benchmark,
    sample_prolate_ellipse_2d,
    sat_rect_collision,
)
from drivesense.cooperation.bft_rsu_consensus import run_bft_rsu_consensus_benchmark
from drivesense.runtime_rtos_scheduler import (
    RingBufferTopic,
    default_automotive_ecu_taskset,
    exact_response_time_analysis,
    run_rtos_pip_scheduler_benchmark,
)
from drivesense.smart_transport.ridesharing_rtv_ilp import run_ridesharing_rtv_ilp_benchmark


def test_lidar_3d_exact_oriented_iou_and_pipeline():
    # Analytical theorem: two unit squares rotated by 45 deg share an octagon of area 2*(sqrt(2)-1)
    # => exact BEV IoU = 1 / sqrt(2)
    b0 = Box3D(0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 0.0)
    b45 = Box3D(0.0, 0.0, 1.0, 1.0, 1.0, 2.0, math.pi / 4.0)
    expected_area = 2.0 * (math.sqrt(2.0) - 1.0)
    got_area = convex_polygon_intersection_area(b0.bev_corners(), b45.bev_corners())
    assert abs(got_area - expected_area) < 1e-9
    assert abs(oriented_box_bev_iou(b0, b45) - (1.0 / math.sqrt(2.0))) < 1e-9
    assert abs(oriented_box_3d_iou(b0, b0) - 1.0) < 1e-12
    assert abs(oriented_box_3d_iou(b0, b45) - oriented_box_3d_iou(b45, b0)) < 1e-12

    res = run_lidar_3d_detection_benchmark(n_frames=5, seed=42)
    gs = res["ground_segmentation"]
    assert gs["ransac_f1"] >= 0.98
    assert gs["ransac_f1"] > gs["naive_flat_z_f1"] + 0.15
    assert gs["ransac_plane_normal_err_deg"] < 0.5
    assert gs["dbscan_clutter_rejection_rate"] >= 0.90

    m = res["methods"]
    assert m["lshape_obb"]["mean_yaw_err_deg"] < m["pca_obb"]["mean_yaw_err_deg"] * 0.65
    assert m["lshape_obb"]["mean_iou_3d"] > m["aabb"]["mean_iou_3d"] * 1.30
    assert m["lshape_obb"]["ap_3d_at_05"] > m["pca_obb"]["ap_3d_at_05"] * 2.0
    assert m["lshape_obb"]["ap_3d_at_05"] >= 0.35


def test_marl_qmix_gradients_igm_and_vehicle_conservation():
    grad = verify_qmix_gradients(seed=13)
    assert grad["grad_check_passed"] is True
    assert grad["max_relative_grad_err"] < 1e-6

    res = run_marl_qmix_corridor_benchmark(n_train_episodes=80, n_eval_seeds=8, seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    assert res["igm_monotonicity_audit"]["monotonic_everywhere"] is True
    assert res["igm_monotonicity_audit"]["igm_exact_match_rate"] == 1.0

    ctrls = res["controllers"]
    for c in ctrls.values():
        assert c["max_conservation_residual"] < 1e-10

    assert ctrls["qmix"]["mean_network_queue_veh"] < ctrls["fixed_time"]["mean_network_queue_veh"] * 0.90
    assert ctrls["qmix"]["mean_network_queue_veh"] < ctrls["max_pressure"]["mean_network_queue_veh"]
    assert ctrls["qmix"]["mean_network_queue_veh"] < ctrls["iql"]["mean_network_queue_veh"] * 0.50
    assert ctrls["qmix"]["mean_exit_throughput_veh"] > ctrls["iql"]["mean_exit_throughput_veh"]
    assert ctrls["qmix"]["mean_return"] > ctrls["fixed_time"]["mean_return"]


def test_informed_rrt_star_prolate_ellipse_and_sat():
    # Exact SAT collision verification
    r1 = OrientedRect(0.0, 0.0, 4.0, 2.0, 0.0)
    r2 = OrientedRect(3.5, 0.0, 4.0, 2.0, 0.3)
    r3 = OrientedRect(10.0, 0.0, 4.0, 2.0, 0.5)
    assert sat_rect_collision(r1, r2) is True
    assert sat_rect_collision(r1, r3) is False

    # Prolate hyperspheroid analytical containment check over 400 draws
    rng = np.random.default_rng(7)
    s = np.array([2.0, 3.0])
    g = np.array([22.0, 18.0])
    c_best = 32.0
    for _ in range(400):
        x = sample_prolate_ellipse_2d(s, g, c_best, rng)
        assert float(np.linalg.norm(x - s) + np.linalg.norm(x - g)) <= c_best + 1e-9

    res = run_kinodynamic_rrt_star_benchmark(n_seeds=6, max_iters=600, seed=42)
    p = res["planners"]
    assert p["informed_rrt_star"]["success_rate"] == 1.0
    assert p["informed_rrt_star"]["sat_collision_free_rate"] == 1.0
    assert p["informed_rrt_star"]["prolate_ellipse_containment_rate"] == 1.0
    assert p["informed_rrt_star"]["mean_raw_path_length_m"] < p["rrt"]["mean_raw_path_length_m"] * 0.88
    assert p["informed_rrt_star"]["mean_raw_path_length_m"] < p["rrt_star"]["mean_raw_path_length_m"]


def test_pbft_rsu_consensus_safety_liveness_and_view_change():
    res = run_bft_rsu_consensus_benchmark(n_commands=10, seed=42)
    g = res["guarantees_verified"]
    assert g["safety_100pct_across_all_within_bound_regimes"] is True
    assert g["liveness_100pct_under_byzantine_equivocation_N4"] is True
    assert g["liveness_100pct_under_2_faults_N7"] is True
    assert g["fail_safe_halt_when_faults_exceed_f"] is True
    assert res["pbft_regimes"]["forged_signature_N4_f1"]["forged_messages_rejected"] >= 20
    assert res["pbft_regimes"]["byzantine_equivocate_N4_f1"]["total_view_changes"] >= 1
    assert res["naive_majority_under_equivocation"]["N4"]["safety_rate"] == 0.0


def test_rtos_exact_rta_priority_inversion_and_dds_qos():
    tasks = default_automotive_ecu_taskset()
    rta = exact_response_time_analysis(tasks, with_pip_blocking=True)
    assert rta["exceeds_liu_layland_but_exact_rta_needed"] is True
    assert rta["all_tasks_rta_schedulable"] is True

    res = run_rtos_pip_scheduler_benchmark(horizon_ms=600)
    assert res["rta_upper_bound_verified_empirically"] is True
    assert res["schedulers"]["rms_no_pip"]["aeb_deadline_misses"] >= 5
    assert res["schedulers"]["rms_no_pip"]["total_priority_inversion_ms"] >= 100
    assert res["schedulers"]["rms_pip"]["aeb_deadline_misses"] == 0
    assert res["schedulers"]["rms_pip"]["total_deadline_misses"] == 0
    assert res["schedulers"]["rms_pip"]["total_priority_inversion_ms"] == 0
    assert res["schedulers"]["edf_pip"]["total_deadline_misses"] == 0

    qos = res["dds_ring_buffer_qos"]
    assert qos["overwritten_keep_last"] >= 1
    assert qos["expired_lifespan"] >= 1
    assert qos["deadline_violations_detected"] >= 1

    # Direct RingBufferTopic sanity
    rb = RingBufferTopic("test/topic", depth=2, deadline_ms=20.0, lifespan_ms=50.0)
    rb.publish(0.0, {"a": 1})
    rb.publish(35.0, {"a": 2})  # deadline violation (>20ms)
    assert rb.deadline_violations == 1
    assert rb.take_fresh(now_ms=60.0).payload == {"a": 2}  # first sample expired (60-0 > 50)
    assert rb.expired_count == 1


def test_ridesharing_rtv_ilp_outperforms_taxi_and_greedy():
    res = run_ridesharing_rtv_ilp_benchmark(n_instances=6, n_requests=34, n_vehicles=14, seed=42)
    m = res["methods"]
    for name in ("single_rider_c1", "greedy_pool_c3", "rtv_ilp_c3"):
        assert m[name]["sla_verified_all_instances"] is True

    assert m["rtv_ilp_c3"]["mean_service_rate"] > m["single_rider_c1"]["mean_service_rate"] * 1.80
    assert m["rtv_ilp_c3"]["mean_service_rate"] > m["greedy_pool_c3"]["mean_service_rate"] + 0.03
    assert m["rtv_ilp_c3"]["mean_vkt_per_served_pax_km"] < m["single_rider_c1"]["mean_vkt_per_served_pax_km"] * 0.80
    assert m["rtv_ilp_c3"]["mean_vkt_per_served_pax_km"] < m["greedy_pool_c3"]["mean_vkt_per_served_pax_km"] * 0.92
    assert m["rtv_ilp_c3"]["mean_occupancy_pax_per_veh"] >= 2.0
