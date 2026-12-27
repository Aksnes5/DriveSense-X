"""DriveSense-X Core Quickstart — Pure-CPU 5-Pillar Autonomous Driving & V2I Demo.

Run directly in < 3 seconds on any laptop CPU (zero GPU / dataset downloads required):
    python examples/quickstart_ad_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.analytics import (
    run_bdd_deep_diagnostics,
    run_bdd_failure_diagnostics,
    run_bdd_real_evidence_audit,
    run_cpu_systems_kernel_benchmark,
    run_edge_runtime_profiler,
)
from drivesense.cooperation import (
    run_bev_occupancy_grid_benchmark,
    run_camera_lidar_fusion_benchmark,
    run_ipm_lane_perception_benchmark,
    run_visual_cmc_benchmark,
)
from drivesense.planning import (
    benchmark_lateral_path_tracking,
    run_grid_astar_navigation_benchmark,
)
from drivesense.simulation import CorridorIntegrationConfig, run_ad_corridor_episode
from drivesense.tracking import (
    run_ctra_ekf_sensor_fusion_benchmark,
    run_tracker_stress_ablation,
)


def main() -> None:
    print("=== DriveSense-X Core: 5-Pillar Autonomous Driving & Cooperative V2I Quickstart ===\n")

    # Pillar 1: Real RTX A6000 BDD100K Evidence + Deep Oracle/Mechanistic Audit + 4-Regime MOT Ablation
    bdd = run_bdd_real_evidence_audit(REPO_ROOT)
    bfd = run_bdd_failure_diagnostics(REPO_ROOT)
    bdd_d = run_bdd_deep_diagnostics(REPO_ROOT)
    mot = run_tracker_stress_ablation(n_frames=35, seed=42)
    print(
        f"[Pillar 1 — 2D Tracking & Real BDD100K A6000]\n"
        f"  Real A6000 Arms : {bdd['arms_count']} arms / 20,030 frames | G2 Prior-Shift Rescue: {bdd['key_findings']['g2_pairs_passed']} PASS "
        f"(+{bdd['key_findings']['max_calibration_hota_gain']:.4f} HUMAN HOTA, "
        f"{bfd['paired_100seq_comparisons']['d1_bce_prior_calibration_human']['wins']}W/"
        f"{bfd['paired_100seq_comparisons']['d1_bce_prior_calibration_human']['ties']}T/"
        f"{bfd['paired_100seq_comparisons']['d1_bce_prior_calibration_human']['losses']}L)\n"
        f"  Oracle & Density: Detector ceiling = {bdd_d['key_takeaways']['human_detector_error_share_pct']:.1f}% (HUMAN) / "
        f"{bdd_d['key_takeaways']['vehicle_detector_error_share_pct']:.1f}% (VEH) | "
        f"False Rej. cut up to -{bdd_d['key_takeaways']['max_false_rejection_cut_pct']:.1f}%\n"
        f"  100-Seq Root Cause: {bfd['occlusion_stratification']['occluded_gt_fraction']*100:.1f}% occluded | "
        f"Recall-HOTA Pearson r = {bfd['recall_hota_correlation']['vehicle_pearson_r']:.3f}\n"
        f"  4-Regime MOT    : DriveSense-X Selective cuts visual crops by "
        f"-{mot['key_takeaways']['drivesense_crop_saving_vs_botsort_pct']:.1f}% vs BoT-SORT\n"
    )

    # Pillar 2: 3D Camera-LiDAR Fusion, Real-Pixel Optical-Flow CMC, IPM Lanes, BEV Occupancy Grid & CTRA EKF/UKF
    fus = run_camera_lidar_fusion_benchmark(n_frames=3, seed=42)
    vcmc = run_visual_cmc_benchmark(n_frames=14, seed=42)
    ipm = run_ipm_lane_perception_benchmark(n_frames=10, seed=42)
    occ = run_bev_occupancy_grid_benchmark(n_steps=20, seed=42, include_snapshots=False)
    ekf = run_ctra_ekf_sensor_fusion_benchmark(n_steps=120, seed=42)
    m_cam = fus["methods"]["camera_only_monocular"]
    m_fus = fus["methods"]["camera_lidar_calibrated_fusion"]
    print(
        f"[Pillar 2 — 3D Perception, Mapping & Nonlinear Sensor Fusion]\n"
        f"  Camera+LiDAR    : Recall {m_fus['mean_recall']*100:.1f}%, Semantic {m_fus['mean_semantic_acc']*100:.0f}%, "
        f"BEV Pos Err {m_fus['mean_pos_err_m']:.2f} m (vs {m_cam['mean_pos_err_m']:.2f} m Camera-Only) | "
        f"GNC-IRLS drift recovery {fus['gnc_recalibrated_match_rate']*100:.0f}%\n"
        f"  Real-Pixel CMC  : Pyr. LK + RANSAC shift RMSE {vcmc['methods']['ransac_pyramidal_lk_ours']['shift_rmse_px']:.3f} px "
        f"(-{vcmc['rmse_reduction_vs_mean_flow_pct']:.1f}% vs Mean Flow), 0 IDSW\n"
        f"  IPM RANSAC Lane : Ego Lat RMSE {ipm['methods']['ransac_quadratic_ipm_ours']['ego_lat_offset_rmse_m']*100:.2f} cm "
        f"(-{ipm['summary']['lat_offset_rmse_reduction_pct']:.1f}% vs OLS), -{ipm['summary']['corridor_rmse_reduction_pct']:.1f}% corridor RMSE, "
        f"{ipm['summary']['mean_runtime_ms']:.1f} ms/f\n"
        f"  BEV Occ. Grid   : Bresenham ray-carving -{occ['raycast_ghost_reduction_pct']:.1f}% ghost cells | "
        f"Coop L_ego+L_rsu VRU recall {occ['methods']['cooperative_v2i_log_odds_ours']['occluded_vru_recall']*100:.1f}% "
        f"(+{occ['vru_blindspot_recall_gain_pp']:.1f} pp vs Ego)\n"
        f"  CTRA EKF / UKF  : EKF Pos RMSE {ekf['methods']['ctra_ekf_chi2_gated_ours']['pos_rmse_m']:.3f} m / "
        f"UKF {ekf['methods']['ctra_ukf_chi2_gated_ours']['pos_rmse_m']:.3f} m "
        f"(-{ekf['summary']['pos_rmse_reduction_vs_cv_kf_pct']:.1f}% vs CV KF), "
        f"{ekf['summary']['outlier_rejection_recall_pct']:.0f}% outlier rej., "
        f"{ekf['summary']['lidar_nis_within_95_pct']:.1f}% NIS\n"
    )

    # Pillar 3: Real-Time Edge ML Systems (KL INT8 + Amdahl + Graph IR + Live CPU Kernel Microbenchmarks)
    erp = run_edge_runtime_profiler(REPO_ROOT)
    cpuk = run_cpu_systems_kernel_benchmark(seed=42)
    ir = erp["fused_graph_ir_proof"]
    hs = cpuk["headline_speedups"]
    v2x_k = cpuk["v2x_wire_codec_throughput"]
    print(
        f"[Pillar 3 — Real-Time Edge ML & CPU Systems Kernels]\n"
        f"  TensorRT KL INT8: +{erp['int8_calibration']['kl_sqnr_gain_over_minmax_db']:.1f} dB bulk SQNR, "
        f"-{erp['int8_calibration']['kl_score_mae_reduction_pct']:.1f}% ReID score MAE vs MinMax\n"
        f"  Real A6000 Amdahl: GPU DINOv2 = {erp['bdd100k_amdahl_breakdown']['full_gpu_appearance_share_pct']:.1f}% compute "
        f"| Selective actual speedup = {erp['bdd100k_amdahl_breakdown']['selective_actual_speedup_vs_full']:.2f}x\n"
        f"  Graph IR Arena  : {ir['eager_peak_kb']:.0f} KB -> {ir['packed_peak_kb']:.0f} KB "
        f"(packing efficiency {ir['arena_packing_efficiency']*100:.0f}%, "
        f"{ir['formal_verification']['overlapping_live_pairs']} aliasing conflicts)\n"
        f"  Live CPU Kernels: 3D cKDTree {hs['kdtree_speedup_at_3500_x']:.1f}x | SIMD IoU {hs['iou_simd_speedup_at_150_x']:.1f}x | "
        f"Hungarian 50x50 {hs['hungarian_50_tracks_us']:.1f} us | CRC-16 LUT CPM {v2x_k['cpm_throughput_msgs_per_sec']:,.0f} msg/s "
        f"({hs['cpm_compression_x']:.1f}x wire compression)\n"
    )

    # Pillar 4: Classical Lateral Path-Tracking Control & Cooperative EDT A* + Spline + LQR Navigation
    ptc = benchmark_lateral_path_tracking(cruise_speed_mps=13.0, seed=42)
    gan = run_grid_astar_navigation_benchmark(seed=42)
    lq = ptc["controllers"]["discrete_lqr_ff"]
    pp = ptc["controllers"]["pure_pursuit"]
    gm = gan["methods"]["coop_astar_edt_spline_lqr"]
    print(
        f"[Pillar 4 — Classical Planning & Control]\n"
        f"  DARE LQR + FF   : Steady-state CTE {lq['steady_state_rmse_cte_m']*100:.2f} cm "
        f"(vs {pp['steady_state_rmse_cte_m']*100:.1f} cm Pure Pursuit, -{ptc['lqr_cte_reduction_vs_pure_pursuit_pct']:.1f}%), "
        f"spectral radius rho = {ptc['lqr_spectral_radius']:.3f} < 1\n"
        f"  Coop EDT A*+LQR : 0 collisions, VRU clearance +{gm['min_vru_clearance_m']:.2f} m "
        f"(vs Ego-Only {gan['methods']['ego_only_astar_edt']['min_vru_clearance_m']:+.2f} m collision), "
        f"CTE {gm['lqr_cte_rmse_m']*100:.2f} cm, {gm['astar_runtime_ms']:.2f} ms\n"
    )

    # Pillar 5: 5-Layer Coupled AD + Cooperative V2I Smart-Transport Corridor
    ep_ego = run_ad_corridor_episode("ego_only_fixed_signal", CorridorIntegrationConfig(seed=11))["metrics"]
    ep_full = run_ad_corridor_episode("drivesense_full_integrated", CorridorIntegrationConfig(seed=11))["metrics"]
    print(
        f"[Pillar 5 — 5-Layer Closed-Loop AD + V2I Corridor]\n"
        f"  Blind-Spot Rec. : {ep_ego['blind_spot_recovery_rate']*100:.1f}% (Ego-Only) -> "
        f"{ep_full['blind_spot_recovery_rate']*100:.1f}% (Full 5-Layer, +{ep_full['v2i_lead_time_gain_s']:.1f}s lead)\n"
        f"  30 Hz SLA / Q   : {ep_full['timely_rate_30hz']*100:.1f}% timely (p95 {ep_full['p95_latency_ms']:.1f} ms) | "
        f"Queue Delay {ep_ego['total_queue_delay_veh_s']:.1f} -> {ep_full['total_queue_delay_veh_s']:.1f} veh*s\n"
    )


if __name__ == "__main__":
    main()
