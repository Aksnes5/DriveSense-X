"""Unit and invariant tests for DriveSense-X vertical-depth CS perception & edge-systems engines.

Covers:
  1. Real 100-sequence BDD100K root-cause failure diagnostics (occlusion tax, recall-HOTA r, Win/Tie/Loss).
  2. Controlled 4-regime classical MOT ablation (SORT, ByteTrack, OC-SORT, BoT-SORT, DriveSense-X Selective).
  3. 3D Camera-LiDAR 8-corner frustum fusion, monocular back-projection, drift sweep & GNC-IRLS recovery.
  4. Edge ML systems profiler: TensorRT-style KL-Divergence INT8, micro-batching, Amdahl breakdown & Graph IR proof.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from drivesense.analytics import (
    analyze_bdd_pipeline_amdahl_breakdown,
    benchmark_dynamic_crop_microbatching,
    benchmark_int8_calibration_methods,
    calibrate_int8_threshold_kl,
    export_fused_graph_ir_and_verify_arena,
    run_bdd_failure_diagnostics,
    run_edge_runtime_profiler,
)
from drivesense.cooperation import (
    Box3D,
    PinholeIntrinsics,
    R_CAM_FROM_LIDAR_NOMINAL,
    T_CAM_FROM_LIDAR_NOMINAL,
    monocular_footpoint_to_lidar_xy,
    project_box3d_to_image,
    run_camera_lidar_fusion_benchmark,
)
from drivesense.planning import (
    DiscreteLQRLateralController,
    VehicleControlParams,
    benchmark_lateral_path_tracking,
)
from drivesense.tracking import run_tracker_stress_ablation

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bdd100k_100seq_failure_diagnostics_real_data():
    res = run_bdd_failure_diagnostics(REPO_ROOT)
    assert res["sequences_audited"] == 100

    # Real BDD100K occlusion tax & low-confidence cascade rescue
    occ = res["occlusion_stratification"]
    assert 0.65 <= occ["occluded_gt_fraction"] <= 0.75
    assert occ["occluded"]["high_conf_recall"] < occ["unoccluded"]["high_conf_recall"] - 0.25
    assert occ["occluded"]["low_conf_gain"] >= 0.20

    # Consecutive miss-streak halving under low-confidence cascade
    ms = res["consecutive_miss_streaks"]
    assert ms["all_conf_p95_frames"] < ms["high_conf_p95_frames"]
    assert ms["p95_streak_reduction_pct"] >= 40.0

    # Cross-sequence Recall -> VEHICLE HOTA correlation (n=100 real videos)
    corr = res["recall_hota_correlation"]
    assert corr["vehicle_n_sequences"] == 100
    assert corr["vehicle_pearson_r"] >= 0.65
    assert corr["vehicle_pearson_p"] < 1e-10
    assert corr["top_vs_bottom_decile_vehicle_hota_gap"] >= 0.20

    # Prior-shift calibration Win / Tie / Loss across all real sequences: zero regressions on HUMAN!
    p_hum = res["paired_100seq_comparisons"]["d1_bce_prior_calibration_human"]
    assert p_hum["wins"] >= 30
    assert p_hum["losses"] == 0
    assert p_hum["win_rate_among_non_ties"] == 1.0


def test_4regime_classical_mot_stress_ablation():
    res = run_tracker_stress_ablation(n_frames=40, seed=42)
    by_reg = res["by_regime"]
    assert set(by_reg.keys()) == {
        "partial_occlusion_conf_drop",
        "crossing_reentry_occlusion",
        "dashcam_ego_shake",
        "wet_road_glare_clutter",
    }

    # Regime 1: Two-stage low-conf association (ByteTrack / DriveSense-X) beats single-threshold SORT
    r1 = {row["tracker"]: row for row in by_reg["partial_occlusion_conf_drop"]}
    assert r1["native_bytetrack"]["mota"] > r1["single_thresh_sort"]["mota"] + 0.12
    assert r1["drivesense_selective_ours"]["mota"] > r1["single_thresh_sort"]["mota"] + 0.12

    # Regime 2: Ambiguous crossing re-entry — DriveSense-X keeps 0 IDSW with selective crops
    r2 = {row["tracker"]: row for row in by_reg["crossing_reentry_occlusion"]}
    assert r2["drivesense_selective_ours"]["idsw"] == 0
    assert r2["drivesense_selective_ours"]["idf1"] >= 0.95

    # Regime 4: Glare clutter — DriveSense-X avoids false track initialization
    r4 = {row["tracker"]: row for row in by_reg["wet_road_glare_clutter"]}
    assert r4["drivesense_selective_ours"]["fp"] == 0

    # Overall: DriveSense-X cuts visual encoding crops dramatically vs full BoT-SORT
    assert res["key_takeaways"]["drivesense_crop_saving_vs_botsort_pct"] >= 65.0
    overall = {row["tracker"]: row for row in res["overall_summary"]}
    assert overall["drivesense_selective_ours"]["mean_idf1"] >= 0.95


def test_3d_camera_lidar_frustum_fusion_and_drift_recovery():
    intr = PinholeIntrinsics()
    # Geometry invariant: box behind camera must return None
    behind = Box3D(cx=-10.0, cy=0.0, cz=-1.0, length=4.5, width=1.9, height=1.5, yaw=0.0, label="car")
    assert project_box3d_to_image(behind, R_CAM_FROM_LIDAR_NOMINAL, T_CAM_FROM_LIDAR_NOMINAL, intr) is None

    # Geometry invariant: forward box projects inside image and footpoint back-projects near true (cx, cy)
    fwd = Box3D(cx=18.0, cy=1.2, cz=-1.75 + 0.75, length=4.4, width=1.9, height=1.5, yaw=0.1, label="car")
    proj = project_box3d_to_image(fwd, R_CAM_FROM_LIDAR_NOMINAL, T_CAM_FROM_LIDAR_NOMINAL, intr)
    assert proj is not None and len(proj["corners_uv"]) == 8
    xy_est = monocular_footpoint_to_lidar_xy(
        proj["bbox_uv"], R_CAM_FROM_LIDAR_NOMINAL, T_CAM_FROM_LIDAR_NOMINAL, intr, sensor_height_m=1.75
    )
    assert xy_est is not None and math.hypot(xy_est[0] - fwd.cx, xy_est[1] - fwd.cy) < 2.5

    # Full 3-way fusion benchmark + drift sensitivity + GNC-IRLS recovery
    res = run_camera_lidar_fusion_benchmark(n_frames=4, seed=42)
    cam = res["methods"]["camera_only_monocular"]
    lid = res["methods"]["lidar_only_lshape_3d"]
    fus = res["methods"]["camera_lidar_calibrated_fusion"]

    assert fus["mean_recall"] >= cam["mean_recall"] - 0.02
    assert fus["mean_recall"] > lid["mean_recall"] + 0.15
    assert fus["mean_semantic_acc"] >= 0.98
    assert fus["mean_semantic_acc"] > lid["mean_semantic_acc"] + 0.25
    assert fus["mean_pos_err_m"] < cam["mean_pos_err_m"] * 0.50

    sweep = {row["drift_deg"]: row["mean_2d_3d_match_rate"] for row in res["extrinsic_drift_sweep"]}
    assert sweep[0.0] >= 0.95
    assert sweep[4.5] < sweep[0.0] - 0.35
    assert res["gnc_recalibrated_match_rate"] >= 0.95

    # Interactive live drift vs GNC-IRLS recalibration visual projection contract
    vis_drifted = run_camera_lidar_fusion_benchmark(n_frames=1, seed=42, vis_drift_deg=4.5, vis_recalibrate=False)["sample_scene_vis"]
    vis_fixed = run_camera_lidar_fusion_benchmark(n_frames=1, seed=42, vis_drift_deg=4.5, vis_recalibrate=True)["sample_scene_vis"]
    assert vis_drifted["vis_mode"] == "drifted_uncalibrated"
    assert vis_fixed["vis_mode"] == "gnc_irls_recalibrated"
    assert vis_fixed["vis_match_rate"] >= 0.95
    assert vis_fixed["vis_match_rate"] > vis_drifted["vis_match_rate"] + 0.25


def test_edge_runtime_profiler_kl_int8_microbatching_amdahl_and_ir():
    # Direct KL threshold invariant on heavy-tailed vector
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=20000)
    x[:40] = 28.0
    kl = calibrate_int8_threshold_kl(x)
    assert 2.0 < kl["threshold"] < 12.0  # clips extreme tail while preserving bulk distribution

    # Full INT8 calibration benchmark
    cal = benchmark_int8_calibration_methods(seed=42)
    assert cal["kl_sqnr_gain_over_minmax_db"] >= 12.0
    assert cal["kl_score_mae_reduction_pct"] >= 70.0
    by_m = {s["method"]: s for s in cal["schemes"]}
    assert by_m["int8_kl_entropy_trt"]["auroc_drop"] <= 0.015

    # Dynamic crop micro-batching speedup
    mb = benchmark_dynamic_crop_microbatching(REPO_ROOT)
    assert mb["orin_nano_b8_speedup_vs_b1"] >= 2.5
    assert mb["agx_orin_b8_speedup_vs_b1"] >= 2.5

    # Real RTX A6000 Amdahl breakdown
    amd = analyze_bdd_pipeline_amdahl_breakdown(REPO_ROOT)
    assert amd["available"] is True
    assert amd["frames_measured"] == 20030
    assert amd["full_gpu_appearance_share_pct"] >= 80.0
    assert amd["selective_actual_speedup_vs_full"] >= 1.5

    # ONNX-Style Graph IR + formal O(N^2) memory-arena non-overlap proof
    ir = export_fused_graph_ir_and_verify_arena(bytes_per_elem=2)
    assert ir["fused_op_count"] < ir["unfused_op_count"]
    assert ir["formal_verification"]["zero_aliasing_proven"] is True
    assert ir["formal_verification"]["overlapping_live_pairs"] == 0
    assert ir["formal_verification"]["alignment_256b_violations"] == 0
    assert ir["arena_packing_efficiency"] >= 0.95

    # Unified entry point
    full = run_edge_runtime_profiler(REPO_ROOT)
    assert set(full.keys()) >= {
        "int8_calibration",
        "crop_microbatching",
        "bdd100k_amdahl_breakdown",
        "fused_graph_ir_proof",
    }


def test_classical_lateral_path_tracking_pure_pursuit_stanley_dare_lqr():
    # Direct DARE closed-loop asymptotic stability across speeds (4 m/s .. 22 m/s)
    lqr = DiscreteLQRLateralController(VehicleControlParams())
    for spd in (5.0, 10.0, 15.0, 20.0):
        K, rho = lqr.solve_dare_gain(spd)
        assert K.shape == (1, 3)
        assert 0.0 < rho < 0.98

    res = benchmark_lateral_path_tracking(cruise_speed_mps=13.0, seed=42)
    pp = res["controllers"]["pure_pursuit"]
    st = res["controllers"]["stanley"]
    lq = res["controllers"]["discrete_lqr_ff"]

    assert pp["completed_path"] is True
    assert st["completed_path"] is True
    assert lq["completed_path"] is True
    assert lq["steady_state_rmse_cte_m"] < 0.04
    assert res["lqr_cte_reduction_vs_pure_pursuit_pct"] >= 75.0
    assert lq["rmse_heading_deg"] < pp["rmse_heading_deg"]
    assert 0.0 < float(res["lqr_spectral_radius"]) < 0.98
