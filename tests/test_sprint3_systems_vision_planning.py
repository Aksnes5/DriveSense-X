"""Comprehensive unit & algorithmic-invariant tests for Sprint 3 pure-CS AD & Systems modules.

Covers all 9 Sprint 3 engines:
1. Live ONNX Runtime FP32 vs INT8 quantization & Protobuf wire serializer
2. Real-pixel 5x5 Census + 4-Dir SGM + LRC stereo depth & quadratic range law
3. 4-camera 360-deg SE(3) surround BEV feather stitching, handover & pure-Pillow GIF
4. Hierarchical AD Behavior FSM + IDM + MOBIL + C2 Quintic + DARE LQR
5. Core CS 2D Quadtree / Spatial Hash Grid, RTOS EDF/RMA Exact RTA & Zero-Copy Ring Slab
6. Crowded-occlusion NMS/WBF, exact-gradient GIoU/DIoU/CIoU & Focal/Prior-Shift
7. KLD-Adaptive Augmented AMCL particle filter & kidnapped-robot recovery
8. Vectorized Information-Theoretic MPPI sampling-based dynamic avoidance planner
9. From-scratch exact 19-threshold HOTA / CLEAR MOTA / IDF1 verifier & failure sensitivity
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from drivesense.tracking.tracker_ablation_bench import _evaluate_tracks_clear_and_idf1
from drivesense.tracking.types import Track
from drivesense.analytics.mot_metrics_verifier import (
    evaluate_clear_mot,
    evaluate_hota_exact,
    evaluate_identity_idf1,
    run_mot_metrics_verifier_benchmark,
)
from drivesense.analytics.onnx_edge_runtime import (
    ReIDONNXEngine,
    build_reid_mlp_fp32_onnx,
    build_reid_mlp_int8_onnx,
    calibrate_uint8_params,
    make_reid_mlp_weights,
    numpy_reid_mlp_forward,
    run_onnx_edge_runtime_benchmark,
)
from drivesense.analytics.realtime_systems_bench import (
    Quadtree2D,
    UniformSpatialHash2D,
    ZeroCopyTrackRingSlab,
    run_realtime_systems_benchmark,
)
from drivesense.analytics.systems_memory_roofline import run_systems_memory_roofline_benchmark
from drivesense.cooperation.amcl_particle_localization import (
    kld_sample_bound,
    run_amcl_localization_benchmark,
)
from drivesense.cooperation.distributed_consensus_slam import (
    build_v2x_topologies,
    covariance_intersection_fuse,
    graph_laplacian_fiedler,
    run_distributed_consensus_benchmark,
)
from drivesense.cooperation.imu_preintegration_vio import (
    run_imu_preintegration_vio_benchmark,
    verify_preintegration_bias_jacobians,
)
from drivesense.cooperation.stereo_depth_perception import (
    census_transform_5x5,
    run_stereo_depth_benchmark,
)
from drivesense.cooperation.surround_bev_stitcher import (
    default_surround_rig,
    render_surround_bev_gif,
    run_surround_bev_benchmark,
)
from drivesense.learning.bev_transformer_lift import (
    run_bev_transformer_lift_benchmark,
    verify_bev_cross_attention_gradients,
)
from drivesense.learning.detection_postproc_bench import (
    box_loss_and_grad,
    run_detection_postproc_benchmark,
    verify_box_loss_gradients,
)
from drivesense.learning.ood_uncertainty_calibration import (
    run_ood_uncertainty_benchmark,
    verify_mlp_analytical_gradients,
)
from drivesense.planning.behavior_idm_mobil import (
    IDMParams,
    idm_acceleration,
    quintic_lane_change,
    run_behavior_idm_mobil_benchmark,
)
from drivesense.planning.mppi_trajectory_planner import run_mppi_planner_benchmark
from drivesense.planning.spline_qp_trajectory_opt import (
    run_spline_qp_trajectory_benchmark,
    solve_friction_circle_velocity_profile,
    solve_piecewise_jerk_corridor_qp,
)
from drivesense.simulation.fault_injection_stress_bench import (
    run_fault_injection_resilience_benchmark,
    solve_ctmc_dependability,
)


# ---------- 1. Live ONNX Runtime Edge Engine ----------
def test_onnx_protobuf_fp32_and_int8_live_execution() -> None:
    ort = pytest.importorskip("onnxruntime")
    assert ort.__version__
    weights = make_reid_mlp_weights(seed=19)
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(32, 384)).astype(np.float32)

    fp32_bytes = build_reid_mlp_fp32_onnx(weights)
    eng_fp32 = ReIDONNXEngine(fp32_bytes)
    y_ort = eng_fp32.predict(x)
    y_np, _ = numpy_reid_mlp_forward(x, weights)
    assert y_ort.shape == (32, 128)
    assert float(np.max(np.abs(y_ort - y_np))) < 1e-4

    # Quantize with KL/MAD-MSE & verify binary compression > 3.5x
    int8_bytes, cal_info = build_reid_mlp_int8_onnx(weights, x, method="kl")
    assert len(fp32_bytes) / len(int8_bytes) > 3.5
    assert cal_info["method"] == "kl"

    eng_int8 = ReIDONNXEngine(int8_bytes)
    y_q = eng_int8.predict(x)
    assert y_q.shape == (32, 128)
    assert np.all(np.isfinite(y_q))


def test_onnx_edge_runtime_benchmark_fidelity_and_speedup() -> None:
    pytest.importorskip("onnxruntime")
    res = run_onnx_edge_runtime_benchmark(seed=19, repeats=15)
    s = res["summary"]
    assert s["fp32_vs_numpy_max_abs_err"] < 1e-4
    assert s["model_size_compression_x"] > 3.5
    assert s["kl_vs_minmax_sqnr_gain_db"] > 5.0
    assert res["reid_fidelity"]["int8_kl_ort"]["mean_cosine_vs_fp32"] >= 0.99
    assert s["kl_rank1_acc"] >= 0.90
    assert s["selective_plus_int8_speedup_x"] > 2.5


# ---------- 2. Real-Pixel Stereo Depth (Census + 4-Dir SGM + LRC) ----------
def test_census_transform_exact_affine_illumination_invariance() -> None:
    rng = np.random.default_rng(11)
    img = rng.uniform(10.0, 140.0, size=(36, 48)).astype(np.float64)
    img_bright = 1.35 * img + 22.0
    c1 = census_transform_5x5(img)
    c2 = census_transform_5x5(img_bright)
    assert np.array_equal(c1, c2)


def test_stereo_sgm_exposure_robustness_and_quadratic_depth_law() -> None:
    res = run_stereo_depth_benchmark(seed=19)
    s = res["summary"]
    assert s["mismatch_bad1_reduction_pct"] > 75.0
    assert s["mismatch_sgm_bad1_pct"] < 12.0
    assert s["mismatch_sgm_depth_rmse_m"] < 8.0
    assert s["sgm_3d_points"] > 10_000
    # Verify empirical quadratic depth error scaling with distance Z
    strata = res["regimes"]["exposure_mismatch"]["methods"]["census_sgm_lrc"]["depth_strata"]
    assert strata["near_lt14m"]["depth_rmse_m"] < strata["mid_14_24m"]["depth_rmse_m"] < strata["far_gt24m"]["depth_rmse_m"]


# ---------- 3. 4-Camera 360-deg SE(3) Surround BEV & Handover ----------
def test_surround_camera_se3_ground_projection_roundtrip() -> None:
    cams = default_surround_rig()
    test_pts = {
        "front": (8.5, 1.2),
        "left": (0.8, 7.2),
        "right": (-0.6, -6.8),
        "rear": (-8.0, -1.5),
    }
    for cam in cams:
        x_gt, y_gt = test_pts[cam.name]
        u, v, z = cam.project_ego_points(np.array([[x_gt, y_gt, 0.0]], dtype=np.float64))
        assert float(z[0]) > 0.25
        xy_rec = cam.unproject_ground_pixel(float(u[0]), float(v[0]))
        assert xy_rec is not None
        assert math.hypot(xy_rec[0] - x_gt, xy_rec[1] - y_gt) < 1e-10


def test_surround_bev_stitching_handover_and_gif(tmp_path: Path) -> None:
    res = run_surround_bev_benchmark(num_frames=24, seed=19)
    s = res["summary"]
    assert s["coverage_360_pct"] > 95.0
    assert s["seam_gradient_reduction_pct"] > 50.0
    assert s["idsw_reduction_pct"] >= 90.0
    assert s["duplicate_reduction_pct"] >= 90.0
    assert s["seam_handover_success_rate"] >= 0.90

    gif_path = tmp_path / "test_surround.gif"
    gif_info = render_surround_bev_gif(gif_path, num_frames=8, seed=19, fps=5.0)
    assert gif_path.is_file()
    raw = gif_path.read_bytes()
    assert raw[:6] in (b"GIF89a", b"GIF87a")
    assert 5_000 < gif_info["bytes"] < 1_500_000


# ---------- 4. Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic + DARE LQR ----------
def test_quintic_lane_change_c2_boundary_conditions_and_idm() -> None:
    duration = 3.6
    y0, y1 = 0.0, 3.5
    p0, v0, a0 = quintic_lane_change(0.0, y0, y1, duration)
    p1, v1, a1 = quintic_lane_change(duration, y0, y1, duration)
    pm, vm, _ = quintic_lane_change(duration / 2.0, y0, y1, duration)
    assert abs(p0 - y0) < 1e-12 and abs(p1 - y1) < 1e-12
    assert abs(v0) < 1e-12 and abs(v1) < 1e-12
    assert abs(a0) < 1e-12 and abs(a1) < 1e-12
    assert abs(pm - 0.5 * (y0 + y1)) < 1e-12 and vm > 0.0

    params = IDMParams()
    assert idm_acceleration(5.0, None, None, params) > 0.5
    assert idm_acceleration(14.0, 6.0, 0.0, params) < -3.0


def test_behavior_fsm_mobil_closed_loop_ablation() -> None:
    res = run_behavior_idm_mobil_benchmark(seeds=(19, 31))
    s = res["summary"]
    assert res["stacks"]["coop_v2i_fsm_mobil_lqr"]["total_collisions"] == 0
    assert res["stacks"]["kf_fsm_mobil_lqr"]["total_collisions"] == 0
    assert s["speed_gain_mobil_vs_lanekeep_pct"] > 12.0
    assert s["coop_emergency_brake_steps"] == 0.0
    assert s["coop_mean_cte_cm"] < 3.0
    assert s["jerk_reduction_coop_vs_raw_pct"] > 40.0


# ---------- 5. Core CS Spatial Indexing, RTOS Scheduler & Zero-Copy Ring Slab ----------
def test_spatial_indexing_exact_equivalence_to_brute_force() -> None:
    rng = np.random.default_rng(23)
    pts = rng.uniform(-45.0, 45.0, size=(180, 2))
    radius = 6.5
    r2 = radius * radius

    # Brute-force reference
    bf_pairs: set[tuple[int, int]] = set()
    for i in range(len(pts)):
        d2 = np.sum((pts[i + 1 :] - pts[i]) ** 2, axis=1)
        for j_off in np.where(d2 <= r2)[0]:
            bf_pairs.add((i, i + 1 + int(j_off)))

    qt = Quadtree2D(-50.0, 50.0)
    sh = UniformSpatialHash2D(cell_size=radius)
    for i, (x, y) in enumerate(pts):
        qt.insert(i, float(x), float(y))
    sh.insert_all(pts[:, 0], pts[:, 1])

    qt_pairs: set[tuple[int, int]] = set()
    sh_pairs: set[tuple[int, int]] = set()
    for i, (x, y) in enumerate(pts):
        for j in qt.query_radius(float(x), float(y), radius):
            if j > i:
                qt_pairs.add((i, j))
        for j in sh.query_radius(float(x), float(y), radius):
            if j > i:
                sh_pairs.add((i, j))

    assert qt_pairs == bf_pairs
    assert sh_pairs == bf_pairs


def test_zero_copy_ring_slab_roundtrip_and_rtos_benchmark() -> None:
    slab = ZeroCopyTrackRingSlab(capacity_frames=4, max_tracks_per_frame=6)
    tracks = [
        (101, 1, 12.5, -1.75, 8.2, 0.1, 0.94),
        (205, 2, 28.0, 1.25, 1.4, -0.8, 0.87),
    ]
    # Push 6 frames into capacity-4 ring to exercise wraparound
    for f in range(6):
        n_bytes = slab.write_frame(f, f * 200_000, tracks)
        assert n_bytes == 14 + 2 * 28
    fid, ts_us, out_trks = slab.read_slot(5 % 4)
    assert fid == 5
    assert ts_us == 1_000_000
    assert len(out_trks) == 2
    assert out_trks[0][0] == 101
    assert abs(out_trks[0][2] - 12.5) < 1e-4

    res = run_realtime_systems_benchmark(seed=19)
    s = res["summary"]
    assert s["spatial_exact_equivalence"] is True
    assert s["spatial_hash_max_speedup_x"] > 5.0
    assert s["rta_selective_utilization"] < s["rta_full_utilization"]
    assert s["edf_shed_critical_timely_pct"] == 100.0
    assert s["edf_shed_critical_missed"] == 0
    assert s["fifo_critical_missed"] > 0
    assert s["slab_speedup_vs_json_x"] > 4.0
    assert s["slab_wire_compression_vs_json_x"] > 4.0


# ---------- 6. Crowded NMS/WBF, Exact-Grad Box Losses & Focal/Prior-Shift ----------
def test_analytical_gradients_box_losses_and_focal_loss() -> None:
    grad_errs = verify_box_loss_gradients()
    for lt in ("l1", "iou", "giou", "diou"):
        assert grad_errs[lt] < 1e-9
    assert grad_errs["ciou"] < 1e-3

    pred = np.array([12.0, 20.0, 62.0, 118.0], dtype=np.float64)
    target = np.array([25.0, 32.0, 74.0, 136.0], dtype=np.float64)
    eps = 1e-6
    for kind in ("l1", "iou", "giou", "diou"):
        _, grad = box_loss_and_grad(pred, target, loss_type=kind)
        num = np.zeros(4, dtype=np.float64)
        for i in range(4):
            p_p, p_m = pred.copy(), pred.copy()
            p_p[i] += eps
            p_m[i] -= eps
            num[i] = (
                box_loss_and_grad(p_p, target, loss_type=kind)[0]
                - box_loss_and_grad(p_m, target, loss_type=kind)[0]
            ) / (2 * eps)
        assert float(np.max(np.abs(grad - num))) < 1e-8


def test_detection_postproc_and_prior_shift_benchmark() -> None:
    res = run_detection_postproc_benchmark(seed=19)
    s = res["summary"]
    assert s["wbf_ap75"] > s["greedy_nms_ap75"] + 0.08
    wbf_rec = res["crowded_nms"]["methods"]["weighted_boxes_fusion"]["crowded_pair_recall_50"]
    assert wbf_rec > s["greedy_nms_crowded_recall"] + 0.08
    assert s["soft_nms_gauss_crowded_recall"] > s["greedy_nms_crowded_recall"] + 0.08
    assert s["iou_non_overlap_final_iou"] < 0.01
    assert s["ciou_non_overlap_final_iou"] > 0.90
    assert s["focal_grad_check_max_err"] < 1e-9
    assert s["prior_shift_ece_reduction_pct"] > 65.0
    assert s["wbce_prior_corrected_f1"] > s["wbce_raw_f1"] + 0.10
    # Prior shift is monotonic in logits, so PR-AUC must be invariant
    cls_m = res["imbalanced_classification"]["methods"]
    assert abs(cls_m["weighted_bce_raw"]["pr_auc"] - cls_m["weighted_bce_prior_corrected"]["pr_auc"]) < 1e-4


# ---------- 7. KLD-Adaptive Augmented AMCL Localization ----------
def test_kld_bound_monotonic_and_amcl_kidnapped_recovery() -> None:
    n_low = kld_sample_bound(3, min_particles=64, max_particles=800)
    n_mid = kld_sample_bound(12, min_particles=64, max_particles=800)
    n_hi = kld_sample_bound(60, min_particles=64, max_particles=800)
    assert 64 <= n_low < n_mid <= n_hi <= 800

    res = run_amcl_localization_benchmark(seeds=(7, 19))
    s = res["summary"]
    assert s["rmse_reduction_vs_odom_pct"] > 95.0
    assert s["kld_amcl_rmse_m"] < 0.20
    assert s["kld_particle_reduction_pct"] > 50.0
    assert s["kidnap_fixed_sir_recovery_rate"] == 0.0
    assert s["kidnap_augmented_amcl_recovery_rate"] == 1.0
    assert s["kidnap_post_rmse_amcl_m"] < 0.60


# ---------- 8. Vectorized MPPI Sampling-Based Planner ----------
def test_vectorized_mppi_zero_collision_and_smoothness() -> None:
    res = run_mppi_planner_benchmark(seeds=(7, 19), num_samples=256, horizon=22)
    s = res["summary"]
    assert s["mppi_warm_collisions"] == 0
    assert s["mppi_warm_clearance_rate"] == 1.0
    assert s["mppi_warm_min_clearance_m"] > 0.25
    assert s["steer_rate_reduction_vs_greedy_pct"] > 60.0
    assert s["long_jerk_reduction_vs_greedy_pct"] > 60.0
    assert s["mppi_warm_solve_hz"] > 100.0
    assert res["rollout_fan_snapshot"] is not None
    assert len(res["rollout_fan_snapshot"]["samples"]) >= 20


# ---------- 9. Exact From-Scratch HOTA / CLEAR MOT / IDF1 Verifier ----------
def test_exact_mot_metrics_algebraic_identities_and_failure_sensitivity() -> None:
    res = run_mot_metrics_verifier_benchmark(num_frames=40, seed=19)
    sc = res["scenarios"]
    s = res["summary"]

    # Perfect oracle = 1.0 across all metrics
    perf = sc["perfect_oracle"]
    for mk in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1"):
        assert perf[mk] == 1.0
    assert perf["IDSW"] == 0 and perf["FP"] == 0 and perf["FN"] == 0

    # Exact HOTA(0.5) == sqrt(DetA(0.5) * AssA(0.5)) across all 6 regimes
    assert s["max_geom_identity_err"] < 1e-10

    # Proves MOTA blindness to single mid-track ID swap vs AssA/IDF1
    assert s["swap_mota_drop_pp"] < 2.0
    assert s["swap_assa_drop_pp"] > 15.0
    assert s["swap_idf1_drop_pp"] > 10.0

    # Proves single-threshold MOTA/IDF1 blindness to pure box localization jitter vs multi-alpha HOTA
    assert s["jitter_mota"] == 1.0
    assert s["jitter_idf1"] == 1.0
    assert s["jitter_hota"] < 0.70

    # Sanity check direct API on tiny 2-frame sequence
    gt = [[(1, (0.0, 0.0, 10.0, 10.0))], [(1, (2.0, 0.0, 12.0, 10.0))]]
    assert evaluate_clear_mot(gt, gt)["MOTA"] == 1.0
    assert evaluate_identity_idf1(gt, gt)["IDF1"] == 1.0
    assert evaluate_hota_exact(gt, gt)["HOTA"] == 1.0


# ---------- 10. Differentiable Multi-View BEV Cross-Attention vs LSS vs Flat IPM ----------
def test_bev_cross_attention_analytical_backprop_and_pitch_robustness() -> None:
    grad_err = verify_bev_cross_attention_gradients(seed=19)
    assert grad_err < 1e-8

    res = run_bev_transformer_lift_benchmark(num_train=24, num_test=10, seed=19)
    s = res["summary"]
    # Strict architectural hierarchy under both nominal and +/-2.5 deg pitch bump
    assert s["bevformer_nominal_iou"] > s["lss_nominal_iou"] > s["ipm_nominal_iou"]
    assert s["bevformer_pitch_iou"] > s["lss_pitch_iou"] > s["ipm_pitch_iou"]
    assert s["bevformer_vs_ipm_nominal_iou_gain_pp"] > 20.0
    assert s["bevformer_vs_ipm_pitch_iou_gain_pp"] > 20.0
    assert res["training_loss_curve"][-1] < res["training_loss_curve"][0] * 0.6


# ---------- 11. Apollo Piecewise-Jerk Corridor QP (Cholesky-ADMM) & Analytical Kamm DP ----------
def test_piecewise_jerk_qp_kkt_and_analytical_kamm_friction_circle() -> None:
    s = np.linspace(0.0, 60.0, 41)
    l_min = np.where((s >= 15.0) & (s <= 30.0), 0.8, -3.0)
    l_max = np.full_like(s, 3.0)
    l_ref = 0.5 * (l_min + l_max)
    qp = solve_piecewise_jerk_corridor_qp(s, l_min, l_max, l_ref)
    assert qp["max_bound_violation_m"] == 0.0
    assert qp["kkt_stationarity_err"] < 1e-4

    # Exact Kamm friction-circle guarantee on curved path
    kappa = 0.06 * np.sin(s / 10.0)
    vel = solve_friction_circle_velocity_profile(s, kappa, a_lat_max=2.5, a_friction_max=3.6)
    assert vel["friction_violations"] == 0
    assert vel["lat_accel_violations"] == 0

    bench = run_spline_qp_trajectory_benchmark()
    sb = bench["summary"]
    assert sb["qp_corridor_violations"] == 0
    assert sb["unconstrained_corridor_violations"] > 0
    assert sb["qp_friction_violations"] == 0
    assert sb["const_v_lat_violations"] > 10
    assert sb["peak_curvature_reduction_vs_poly_pct"] > 80.0
    assert sb["rms_jerk_reduction_vs_poly_pct"] > 90.0
    assert sb["speed_gain_vs_poly_dp_pct"] > 100.0


# ---------- 12. Distributed V2X Consensus, Covariance Intersection & Byzantine Defense ----------
def test_distributed_consensus_fiedler_ci_conservatism_and_byzantine_defense() -> None:
    topos = build_v2x_topologies(num_nodes=7)
    _, lam_chain = graph_laplacian_fiedler(topos["chain_path"])
    _, lam_mesh = graph_laplacian_fiedler(topos["cyclic_urban_mesh"])
    _, lam_dense = graph_laplacian_fiedler(topos["dense_cluster"])
    assert 0.0 < lam_chain < lam_mesh < lam_dense

    # Exact Julier-Uhlmann CI property: fused covariance inverse is convex combination -> trace(Omega) bounded!
    om1 = np.diag([4.0, 1.0])
    om2 = np.diag([1.0, 4.0])
    xf, omf = covariance_intersection_fuse([np.array([1.0, 2.0]), np.array([1.2, 1.8])], [om1, om2])
    assert xf.shape == (2,)
    assert np.all(np.linalg.eigvalsh(omf) > 0.0)
    assert float(np.trace(omf)) <= max(float(np.trace(om1)), float(np.trace(om2))) + 1e-9

    res = run_distributed_consensus_benchmark(num_trials=25, seed=19)
    s = res["summary"]
    # Cyclic naive Kalman suffers extreme overconfidence, while CI preserves >= 95% consistency
    assert s["clean_naive_kalman_95pct"] < 20.0
    assert s["clean_ci_95pct"] >= 95.0
    # Under Byzantine hub spoof attack, our geometric-median + chi2 CI isolates the attacker cleanly
    assert s["byzantine_detection_recall_pct"] >= 98.0
    assert s["honest_false_quarantine_pct"] < 5.0
    assert s["attack_rmse_reduction_vs_std_ci_pct"] > 90.0
    assert s["attack_byz_ci_95pct"] >= 90.0


# ---------- 13. Forster On-Manifold IMU Preintegration & Tightly-Coupled VIO ----------
def test_forster_imu_preintegration_jacobians_and_blackout_bridging() -> None:
    jac = verify_preintegration_bias_jacobians(seed=19)
    assert jac["max_jacobian_err"] < 1e-8

    res = run_imu_preintegration_vio_benchmark(seed=19)
    s = res["summary"]
    assert s["o1_bias_update_speedup_x"] > 20.0
    assert s["blackout_rmse_reduction_vs_vo_pct"] > 95.0
    assert s["vio_full_blackout_rmse_m"] < 0.15
    assert s["vio_full_ate_m"] < 0.15
    assert s["ba_err_mps2"] < 0.05
    assert s["bg_err_radps"] < 0.005


# ---------- 14. Deep Ensemble Uncertainty, Energy OOD & Split Conformal ----------
def test_deep_ensemble_ood_uncertainty_and_split_conformal() -> None:
    assert verify_mlp_analytical_gradients(seed=19) < 1e-8

    res = run_ood_uncertainty_benchmark(num_ensemble=5, seed=19)
    s = res["summary"]
    assert s["id_ece_reduction_pct"] > 50.0
    assert s["fog_ece_reduction_pct"] > 50.0
    assert s["epistemic_mi_ood_auroc"] > 0.95
    assert s["best_ood_fpr95"] < 0.10
    assert s["conformal_id_coverage"] >= 0.90
    # Epistemic MI must jump dramatically on unseen OOD hazards vs clean ID
    dec = res["uncertainty_decomposition"]
    assert dec["unseen_ood_hazard"]["epistemic_mi"] > 4.0 * dec["clean_id"]["epistemic_mi"]


# ---------- 15. Computer Architecture: AoS vs SoA SIMD, GEMM Roofline & SPSC Ring ----------
def test_computer_architecture_aos_soa_gemm_and_spsc_ring() -> None:
    res = run_systems_memory_roofline_benchmark(seed=19)
    s = res["summary"]
    assert s["soa_exact_match"] is True
    assert s["soa_speedup_vs_python_aos_x"] > 20.0
    assert s["soa_speedup_vs_interleaved_x"] > 1.3
    assert res["gemm_hierarchy"]["naive_python_max_err"] < 1e-5
    assert res["gemm_hierarchy"]["tiled_vs_blas_max_err"] < 1e-3
    assert s["peak_blas_gflops"] > 20.0
    assert s["spsc_torn_frames"] == 0
    assert res["threaded_spsc_ring"]["spsc_preallocated_ring"]["received"] == 800
    assert s["orin_nano_meets_30hz"] is True


# ---------- 16. End-to-End 7-Fault Injection & Compound-Fault CTMC Dependability ----------
def test_fault_injection_resilience_ctmc_and_compound_missions() -> None:
    # Exact Continuous-Time Markov Chain (CTMC) algebraic invariants & monotonicity
    c_low = solve_ctmc_dependability(
        fault_rate_per_hr=1.2, coverage=0.50, self_heal_rate_per_hr=60.0,
        mrm_escalation_rate_per_hr=10.0, mrm_reset_rate_per_hr=20.0,
    )
    c_high = solve_ctmc_dependability(
        fault_rate_per_hr=1.2, coverage=0.995, self_heal_rate_per_hr=1800.0,
        mrm_escalation_rate_per_hr=12.0, mrm_reset_rate_per_hr=60.0,
    )
    for cm in (c_low, c_high):
        assert cm["kolmogorov_residual"] < 1e-12
        prob_sum = cm["pi_nominal"] + cm["pi_degraded_healing"] + cm["pi_safe_mrm"] + cm["pi_unsafe_hazard"]
        assert abs(prob_sum - 1.0) < 1e-4
    assert c_high["mttuf_hours"] > 50.0 * c_low["mttuf_hours"]
    assert c_high["operational_availability_pct"] > 99.0

    # Full standalone live execution across all 7 fault probes + 4 compound regimes
    res = run_fault_injection_resilience_benchmark(seed=19, n_trials=12)
    s = res["summary"]
    assert s["fault_domains_tested"] == 7
    assert s["fault_sla_passed"] == 7
    assert s["drivesense_mean_survival_pct"] >= 90.0
    assert s["survival_gain_vs_baseline_pp"] > 50.0
    assert s["completion_gain_vs_static_pp"] > 50.0
    assert s["peak_lateral_err_reduction_pct"] > 80.0
    assert s["ctmc_mttuf_gain_x"] > 50.0
    assert s["ctmc_max_kolmogorov_err"] < 1e-12
    # Sample triple-compound trace verifies bounded DriveSense-X lateral offset vs baseline failure
    tb = res["sample_triple_fault_trace"]
    assert max(p["abs_ey_m"] for p in tb["drivesense_resilient_stack"]) < 0.35
    assert max(p["abs_ey_m"] for p in tb["unprotected_baseline"]) > 1.25





def _mot_box(x):
    return (x, 0., x + 10., 10.)


def _mot_score(gt, pred, pred_class=2):
    gt_frames = [[dict(gt_id=i, bbox=b, class_id=2) for i, b in f] for f in gt]
    tracks = [[Track(i, b, .9, pred_class) for i, b in f] for f in pred]
    return _evaluate_tracks_clear_and_idf1(gt_frames, tracks, iou_thresh=.5)


def test_crossing_identity_candidates_are_not_frame_winners():
    # Both predictions overlap both targets at IoU >= .5. The nearest
    # box changes, but the prior association remains geometrically valid.
    gt = [[(1, _mot_box(0)), (2, _mot_box(2))]] * 2
    pred = [[(3, _mot_box(0)), (4, _mot_box(2))], [(3, _mot_box(2)), (4, _mot_box(0))]]
    result = _mot_score(gt, pred)
    assert result["idf1"] == evaluate_identity_idf1(gt, pred)["IDF1"] == 1.
    assert result["idsw"] == evaluate_clear_mot(gt, pred)["IDSW"] == 0
    assert _mot_score(gt, pred, pred_class=1)["idf1"] == 0.
    # HOTA's sequence alignment is tied. IoU gives two perfect box
    # matches each frame, and each ID pair overlaps for one of three
    # observations in its union, giving AssA = 1/3.
    hota = evaluate_hota_exact(gt, pred)
    assert hota["hota_alpha_curve"] == [round(math.sqrt(1 / 3), 4)] * 19
    assert hota["LocA"] == hota["DetA"] == 1.


def test_fragment_and_switch_can_coincide():
    gt = [[(1, _mot_box(0)), (2, _mot_box(20))]] * 3
    pred = [[(3, _mot_box(0)), (4, _mot_box(20))], [(4, _mot_box(20))], [(5, _mot_box(0)), (4, _mot_box(20))]]
    row = _mot_score(gt, pred)
    assert row["frag"] == row["idsw"] == 1
    assert row["fn"] == 1 and row["fp"] == 0


@pytest.mark.parametrize("evaluate", [evaluate_clear_mot, evaluate_hota_exact, evaluate_identity_idf1, _mot_score])
def test_invalid_sequence_never_silently_shortens_or_double_counts(evaluate):
    track = [(1, _mot_box(0))]
    with pytest.raises(ValueError):
        evaluate([track, track], [track])
    with pytest.raises(ValueError):
        evaluate([track], [track + track])
    with pytest.raises(ValueError):
        evaluate([[(1, (0, 0, 0, 5))]], [track])


@pytest.mark.parametrize("evaluate", [evaluate_clear_mot, evaluate_identity_idf1])
@pytest.mark.parametrize("bad", [-1., 0., np.nan, 1.1])
def test_invalid_threshold(evaluate, bad):
    with pytest.raises(ValueError):
        evaluate([], [], iou_threshold=bad)


def test_hota_custom_grid_and_unmatched_convention():
    gt = [[(9, _mot_box(0))]]
    for bad in ([], [np.nan], [-1.], [[.1]], [1.01]):
        with pytest.raises(ValueError):
            evaluate_hota_exact(gt, gt, alphas=bad)
    report = evaluate_hota_exact(gt, [[]], alphas=[.125, .5])
    assert report["alphas"] == [.125, .5]
    assert report["LocA"] == 1. and report["HOTA"] == 0.
    subset = evaluate_hota_exact(gt, [[(10, _mot_box(4))]], alphas=[.1, .2])
    assert subset["HOTA"] == 1. and subset["HOTA_at_50"] == 0.
    assert evaluate_clear_mot([[]], [[]])["MOTA"] == 0.


def test_historical_mot_reference_reads_archived_trackeval(tmp_path):
    import json
    from drivesense.analytics.mot_metrics_verifier import _historical_reference

    assert _historical_reference(tmp_path) is None
    root = Path(__file__).resolve().parents[1]
    report = run_mot_metrics_verifier_benchmark()["real_bdd100k_triangulation"]
    for group in ("HUMAN", "VEHICLE"):
        row = report[f"{group.lower()}_heuristic_full"]
        assert row["sequences"] == 100
        summary = json.loads((root / row["source"]).read_text())["summary"]
        for metric in ("HOTA", "DetA", "AssA", "IDF1"):
            assert row[metric] == round(summary[f"{metric}_{group}"], 4)
        assert row["HOTA"] != row["sqrt_DetA_AssA"]
    with pytest.raises(ValueError):
        run_mot_metrics_verifier_benchmark(num_frames=0)
