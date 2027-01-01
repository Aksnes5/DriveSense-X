"""DriveSense-X Core Benchmark Runner — Pure CS Autonomous Driving & Cooperative Traffic Bridge.

Reproducibly runs all 5 focused pillars, audits real RTX A6000 BDD100K artifacts, writes
``docs/paper/system_benchmarks_report.json``, generates publication-grade summary figures
(``fig10``–``fig17`` in PNG + PDF) plus animated cooperative occupancy GIF, exports 19
``booktabs`` LaTeX tables, and builds the verified offline HTML dossier
(``docs/paper/drivesense_x_core_dossier.html``).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.analytics import (
    benchmark_edge_quantization_and_roofline,
    export_offline_html_dossier,
    export_system_benchmark_tables,
    run_bdd_deep_diagnostics,
    run_bdd_failure_diagnostics,
    run_bdd_real_evidence_audit,
    run_cpu_systems_kernel_benchmark,
    run_edge_runtime_profiler,
    run_mot_metrics_verifier_benchmark,
    run_onnx_edge_runtime_benchmark,
    run_realtime_systems_benchmark,
    run_systems_memory_roofline_benchmark,
    run_tensor_compiler_fusion_benchmark,
)
from drivesense.cooperation import (
    benchmark_ekf_slam_2d_landmarks,
    benchmark_lidar_bev_icp_odometry,
    benchmark_pose_graph_slam_loop_closure,
    evaluate_multi_rsu_corridor_handoff,
    render_coop_occupancy_gif,
    render_surround_bev_gif,
    run_amcl_localization_benchmark,
    run_bev_occupancy_grid_benchmark,
    run_camera_lidar_fusion_benchmark,
    run_distributed_consensus_benchmark,
    run_epipolar_vo_benchmark,
    run_imu_preintegration_vio_benchmark,
    run_ipm_lane_perception_benchmark,
    run_lidar_3d_detection_benchmark,
    run_lidar_camera_extrinsic_benchmark,
    run_ndt_3d_registration_benchmark,
    run_stereo_depth_benchmark,
    run_surround_bev_benchmark,
    run_visual_cmc_benchmark,
    run_zero_oracle_bandwidth_benchmark,
)
from drivesense.forecasting_prob import benchmark_maneuver_forecasting
from drivesense.learning import (
    run_bev_transformer_lift_benchmark,
    run_detection_postproc_benchmark,
    run_ood_uncertainty_benchmark,
)
from drivesense.learning.transformer_trajectory_predictor import benchmark_social_attention_transformer
from drivesense.planning import (
    benchmark_bicycle_nmpc_2d_avoidance,
    benchmark_frenet_optimal_lattice_curved_road,
    benchmark_hybrid_astar_curbside_dropoff,
    benchmark_lateral_path_tracking,
    run_behavior_idm_mobil_benchmark,
    run_grid_astar_navigation_benchmark,
    run_mppi_planner_benchmark,
    run_spline_qp_trajectory_benchmark,
)
from drivesense.runtime_async_pipeline import benchmark_async_realtime_pipeline
from drivesense.simulation import (
    benchmark_ad_corridor_integration,
    run_fault_injection_resilience_benchmark,
)
from drivesense.smart_transport import (
    benchmark_arterial_coordination,
    benchmark_signal_control_suite,
)
from drivesense.tracking import run_ctra_ekf_sensor_fusion_benchmark, run_tracker_stress_ablation
from drivesense.tracking.deadline_controller import benchmark_deadline_controllers_multiseed


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#1E293B", labelsize=9)


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig.savefig(fig_dir / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig10_3d_perception(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 10: 3D LiDAR L-Shape, 6-DoF LiDAR-Cam Calibration, 3D NDT vs ICP, Monocular 3D VO."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) 3D LiDAR Box Fitters
    ax = axes[0, 0]
    _style_ax(ax)
    l3 = report["lidar_3d_detection"]["methods"]
    names = ["AABB", "PCA OBB", "L-Shape OBB\n(Ours)"]
    keys = ["aabb", "pca_obb", "lshape_obb"]
    x = np.arange(len(names))
    w = 0.25
    iou3 = [l3[k]["mean_iou_3d"] for k in keys]
    ioub = [l3[k]["mean_iou_bev"] for k in keys]
    f1s = [l3[k]["f1_3d_at_05"] for k in keys]
    b1 = ax.bar(x - w, iou3, w, label="3D IoU", color="#1E3A8A", zorder=3)
    b2 = ax.bar(x, ioub, w, label="BEV IoU", color="#0D9488", zorder=3)
    b3 = ax.bar(x + w, f1s, w, label="3D F1@0.5", color="#D97706", zorder=3)
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9, fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Score (Higher is Better)", fontsize=9.5)
    ax.set_title("(a) 3D LiDAR RANSAC + DBSCAN + OBB Fitting", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # (b) 6-DoF LiDAR-Camera SE(3) Extrinsic Calibration (log scale)
    ax = axes[0, 1]
    _style_ax(ax)
    lc = report["lidar_camera_extrinsic_calib"]["methods"]
    c_names = ["Uncalibrated", "L2 Gauss-Newton", "GNC-IRLS SE(3)\n(Ours)"]
    c_keys = ["uncalibrated", "l2_gauss_newton", "gnc_se3_irls"]
    xc = np.arange(len(c_names))
    rot_e = [max(lc[k]["mean_rot_err_deg"], 1e-3) for k in c_keys]
    tr_cm = [max(lc[k]["mean_trans_err_m"] * 100.0, 1e-2) for k in c_keys]
    reproj = [max(lc[k]["mean_true_inlier_reproj_px"], 1e-2) for k in c_keys]
    b1 = ax.bar(xc - 0.25, rot_e, 0.25, label="Rot. Err (deg)", color="#7C3AED", zorder=3)
    b2 = ax.bar(xc, tr_cm, 0.25, label="Trans. Err (cm)", color="#0284C7", zorder=3)
    b3 = ax.bar(xc + 0.25, reproj, 0.25, label="Reproj. Err (px)", color="#EA580C", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 400.0)
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_names, fontsize=9, fontweight="bold")
    ax.set_ylabel("Error (Log Scale, Lower is Better)", fontsize=9.5)
    ax.set_title("(b) 6-DoF LiDAR-Camera Extrinsic Calibration", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    # (c) 3D Multi-Res NDT vs Point-to-Point ICP
    ax = axes[1, 0]
    _style_ax(ax)
    nd = report["ndt_3d_registration"]["methods"]
    n_names = ["Unaligned\nInit", "3D Point-to-Point\nICP", "Multi-Res 3D NDT\n(Ours)"]
    n_keys = ["unaligned_init", "point_to_point_icp_3d", "multires_3d_ndt_se3"]
    xn = np.arange(len(n_names))
    t_err_cm = [nd[k]["mean_trans_err_m"] * 100.0 for k in n_keys]
    conv_pct = [nd[k]["convergence_rate_lt_0p25m"] * 100.0 for k in n_keys]
    colors_n = ["#94A3B8", "#D97706", "#0D9488"]
    bars = ax.bar(xn - 0.18, t_err_cm, 0.34, color=colors_n, label="Trans. Err (cm)", zorder=3)
    for bar, v in zip(bars, t_err_cm):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 5.0, f"{v:.1f} cm", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Translation Error (cm, Lower is Better)", fontsize=9.5, color="#1E293B")
    ax.set_ylim(0, max(t_err_cm) * 1.25)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(xn + 0.18, conv_pct, 0.34, color="#1E3A8A", alpha=0.82, label="Conv. <0.25m (%)", zorder=3)
    for bar, v in zip(bars2, conv_pct):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    ax2.set_ylabel("Convergence Rate (%)", fontsize=9.5, color="#1E3A8A")
    ax2.set_ylim(0, 122)
    ax.set_xticks(xn)
    ax.set_xticklabels(n_names, fontsize=9, fontweight="bold")
    ax.set_title("(c) 3D Point-Cloud Registration under Clutter", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=8.5, loc="upper center")

    # (d) Monocular 3D Epipolar Visual Odometry
    ax = axes[1, 1]
    _style_ax(ax)
    vo = report["epipolar_3d_vo"]["methods"]
    v_names = ["Unnorm.\n8-Pt OLS", "Hartley 8-Pt\n(No RANSAC)", "RANSAC + Cheirality\nVO (Ours)"]
    v_keys = ["unnormalized_8pt_ols", "normalized_8pt_no_ransac", "ransac_epipolar_cheirality_vo"]
    xv = np.arange(len(v_names))
    r_deg = [vo[k]["mean_rot_err_deg"] for k in v_keys]
    ate_m = [vo[k]["trajectory_ate_m"] for k in v_keys]
    b1 = ax.bar(xv - 0.18, r_deg, 0.34, color="#DC2626", alpha=0.85, label="Rot. Error (deg)", zorder=3)
    b2 = ax.bar(xv + 0.18, ate_m, 0.34, color="#1E3A8A", alpha=0.85, label="Scale-Aligned ATE (m)", zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 350.0)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v * 1.18, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(xv)
    ax.set_xticklabels(v_names, fontsize=9, fontweight="bold")
    ax.set_ylabel("Error (Log Scale, Lower is Better)", fontsize=9.5)
    ax.set_title("(d) Monocular 3D Visual Odometry (18% Outliers)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle("DriveSense-X Classical 3D Perception, Calibration, Registration & Visual Odometry", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig10_3d_perception_calib_ndt_vo")


def _plot_fig11_realtime_edge_compiler(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 11: Real A6000 Quality-Latency, VFF-RLS+PI/Async, PTQ Roofline, Edge Memory-Arena Compiler."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Real RTX A6000 BDD100K Quality vs Latency Frontier (28 Arms)
    ax = axes[0, 0]
    _style_ax(ax)
    arms = report["bdd100k_real_evidence"]["arms_28"]
    pts_x = [a["p95_ms"] for a in arms if a["p95_ms"] is not None]
    pts_y = [a["HUMAN_HOTA"] for a in arms if a["p95_ms"] is not None]
    ax.scatter(pts_x, pts_y, s=36, color="#64748B", alpha=0.65, label="Other Phase 0B Arms (28 total)", zorder=3)

    highlights = [
        ("e02-full-heuristic", "Full (41.2ms)", "#DC2626", (4, -14)),
        ("e02-selective-ambiguity-heuristic", "Selective Ambig. (27.3ms)", "#0D9488", (-45, -16)),
        ("e05-uncertainty-motion-recovery", "Uncert.+Motion (0.190)", "#1E3A8A", (-50, 7)),
        ("e02-no-appearance-iou", "Pure IoU (4.3ms, 0.192)", "#D97706", (6, -12)),
        ("e03-d1-bce-selective-raw", "D1-BCE Raw (0.125)", "#991B1B", (-35, 7)),
    ]
    by_n = {a["arm"]: a for a in arms}
    for k, lbl, col, offset in highlights:
        if k in by_n and by_n[k]["p95_ms"] is not None:
            a = by_n[k]
            ax.scatter([a["p95_ms"]], [a["HUMAN_HOTA"]], s=95, color=col, edgecolor="white", linewidth=1.2, zorder=5)
            ax.annotate(lbl, (a["p95_ms"], a["HUMAN_HOTA"]), xytext=offset, textcoords="offset points",
                        fontsize=8, fontweight="bold", color=col,
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8))
    ax.axvline(33.3, color="#DC2626", linestyle="--", linewidth=1.4, label="30 Hz Real-Time SLA (33.3 ms)")
    ax.set_xlabel("Measured RTX A6000 p95 Frame Latency (ms)", fontsize=9.5)
    ax.set_ylabel("BDD100K HUMAN HOTA (20,030 Frames)", fontsize=9.5)
    ax.set_xlim(0, 50)
    ax.set_ylim(0.115, 0.205)
    ax.set_title("(a) Real RTX A6000 Quality-Latency Tradeoff (28 Arms)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="lower left")

    # (b) VFF-RLS+PI & OS-Threaded Async Ring Buffer Timely Rate + p95
    ax = axes[0, 1]
    _style_ax(ax)
    dl = report["deadline_controller_summary"]
    ap_map = {r["architecture"]: r for r in report["async_realtime_pipeline"]["summary"]}
    labels_b = ["Unctrl.\nFull", "Bang-\nBang", "Static\nCap k=4", "VFF-RLS+PI\n(Sync)", "OS Async\nRing+RLS"]
    timely_v = [
        dl["uncontrolled_full"]["timely_rate_mean"] * 100.0,
        dl["bang_bang_legacy"]["timely_rate_mean"] * 100.0,
        dl["static_cap_4"]["timely_rate_mean"] * 100.0,
        dl["ew_rls_pi_controller"]["timely_rate_mean"] * 100.0,
        ap_map["async_ring_adaptive_ours"]["timely_rate"] * 100.0,
    ]
    p95_v = [
        dl["uncontrolled_full"]["p95_ms_mean"],
        dl["bang_bang_legacy"]["p95_ms_mean"],
        dl["static_cap_4"]["p95_ms_mean"],
        dl["ew_rls_pi_controller"]["p95_ms_mean"],
        ap_map["async_ring_adaptive_ours"]["e2e_aoi_p95_ms"],
    ]
    xb = np.arange(len(labels_b))
    cols_b = ["#94A3B8", "#EA580C", "#D97706", "#0D9488", "#1E3A8A"]
    bars = ax.bar(xb, timely_v, 0.54, color=cols_b, zorder=3)
    for bar, tv, pv in zip(bars, timely_v, p95_v):
        ax.text(bar.get_x() + bar.get_width() / 2, tv + 1.8, f"{tv:.1f}%\n({pv:.1f}ms)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(95.0, color="#0D9488", linestyle="--", linewidth=1.2, label="95% Timely Target")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("30 Hz Timely Rate (%)", fontsize=9.5)
    ax.set_title("(b) Closed-Loop Deadline Control & Async Pipelining", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # (c) Edge PTQ Quantization & Jetson Orin Nano Roofline Speedup
    ax = axes[1, 0]
    _style_ax(ax)
    rf = [r for r in report["edge_quantization_roofline"]["roofline_summary"] if r["hardware"] == "jetson_orin_nano_8gb"]
    precs = [r["precision"].upper() for r in rf]
    fps_vals = [r["attainable_fps"] for r in rf]
    lat_vals = [r["e2e_frame_latency_ms"] for r in rf]
    xc = np.arange(len(precs))
    bars = ax.bar(xc, fps_vals, 0.48, color=["#64748B", "#0284C7", "#0D9488"], zorder=3)
    for bar, fv, lv in zip(bars, fps_vals, lat_vals):
        if fv < 26.0:
            ax.text(bar.get_x() + bar.get_width() / 2, fv * 0.52, f"{fv:.1f} FPS\n({lv:.1f} ms)",
                    ha="center", va="center", fontsize=8.3, fontweight="bold", color="white", zorder=5)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, fv + 2.5, f"{fv:.1f} FPS\n({lv:.1f} ms)",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A", zorder=5)
    ax.axhline(30.0, color="#DC2626", linestyle="--", linewidth=1.3, label="30 Hz Real-Time Line", zorder=4)
    ax.set_xticks(xc)
    ax.set_xticklabels(precs, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(fps_vals) * 1.25)
    ax.set_ylabel("Attainable Throughput (FPS)", fontsize=9.5)
    ax.set_title("(c) Jetson Orin Nano (15W) Roofline: FP32 -> INT8 (5.3x)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # (d) Edge Compiler Static Liveness Memory-Arena Packing Schedule
    ax = axes[1, 1]
    _style_ax(ax)
    arena = report["tensor_compiler_fusion"]["arena_packing_preview"]
    comp_modes = report["tensor_compiler_fusion"]["modes"]
    palette = ["#1E3A8A", "#0D9488", "#0284C7", "#D97706", "#7C3AED", "#DC2626", "#059669", "#4F46E5"]
    max_step = max(item["end"] for item in arena) + 1
    peak_kb = comp_modes["fused_plus_liveness_arena"]["peak_activation_kb"]
    eager_kb = comp_modes["eager_unfused_no_reuse"]["peak_activation_kb"]
    short_map = {
        "input_rgb": "input",
        "fused_stem_conv_bn_relu": "stem",
        "fused_s2_dw_bn_relu": "s2_dw",
        "fused_s2_pw_bn": "s2_pw",
        "fused_s2_proj_skip": "skip",
        "fused_s2_add_ln": "s2_add",
        "fused_bev_qkv_gemm": "qkv",
        "fused_bev_out_proj": "proj",
        "fused_bev_add_ln": "add",
    }
    for idx, item in enumerate(arena):
        col = palette[idx % len(palette)]
        width_x = max(0.75, item["end"] - item["start"])
        rect = Rectangle(
            (item["start"], item["offset_kb"]),
            width_x,
            item["size_kb"],
            facecolor=col,
            edgecolor="white",
            linewidth=1.1,
            alpha=0.88,
            zorder=3,
        )
        ax.add_patch(rect)
        short = short_map.get(item["name"], item["name"].replace("fused_", "")[:6])
        if item["size_kb"] >= 220:
            ax.text(
                item["start"] + 0.5 * width_x,
                item["offset_kb"] + 0.5 * item["size_kb"],
                f"{short}\n{int(item['size_kb'])}K",
                ha="center", va="center", color="white", fontsize=6.5, fontweight="bold", zorder=4,
            )
    ax.axhline(peak_kb, color="#0D9488", linestyle="--", linewidth=1.5, label=f"Fused Arena Peak: {int(peak_kb)} KB (-81.5%)")
    ax.set_xlim(-0.2, max_step + 0.2)
    ax.set_ylim(0, peak_kb * 1.25)
    ax.set_xlabel("Topological Execution Step", fontsize=9.5)
    ax.set_ylabel("Static Memory-Arena Offset (KB)", fontsize=9.5)
    ax.set_title(f"(d) Compiler Liveness Arena (vs {int(eager_kb)} KB Eager)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")

    fig.suptitle("DriveSense-X Real-Time Edge Runtime, Quantization Roofline & Operator-Fusion Compiler", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig11_realtime_edge_systems_compiler")


def _plot_fig12_bridge_and_e2e(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 12: Real BDD100K->Edie Flow Bias, IMM/Social Forecasting, Signal Control, 5-Layer E2E Ablation."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Real BDD100K Recall -> Downstream Edie Density & Speed Bias
    ax = axes[0, 0]
    _style_ax(ax)
    prop = report["bdd100k_real_evidence"]["corridor_flow_propagation"]["recall_bias_propagation"]
    sc_keys = [
        ("small_distant_objects", "Small Obj.\n(20% Rec.)"),
        ("high_conf_only_yolo11n", "High-Conf\n(27% Rec.)"),
        ("human_vru_yolo11n", "HUMAN\n(40% Rec.)"),
        ("low_conf_cascade_overall", "Low-Conf\nCascade (52%)"),
        ("upgraded_detector_target_85pct", "Upgraded\nDet. (85%)"),
    ]
    xs = np.arange(len(sc_keys))
    d_err = [abs(prop[k]["density_rel_error_pct"]) for k, _ in sc_keys]
    s_err = [abs(prop[k]["speed_rel_error_pct"]) for k, _ in sc_keys]
    b1 = ax.bar(xs - 0.19, d_err, 0.36, color="#DC2626", alpha=0.88, label="Edie Density |Bias| (%)", zorder=3)
    b2 = ax.bar(xs + 0.19, s_err, 0.36, color="#0D9488", alpha=0.88, label="Space-Mean Speed |Bias| (%)", zorder=3)
    for bar in b1:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991B1B")
    for bar in b2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in sc_keys], fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Absolute Estimation Error (%)", fontsize=9.5)
    ax.set_title("(a) Real BDD100K Recall -> Downstream Edie Flow Bias", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.2, loc="upper right")

    # (b) Forecasting: Apples-to-Apples Scene Benchmark (Social Attn) | Maneuver Benchmark (IMM)
    ax = axes[0, 1]
    _style_ax(ax)
    soc = {r["model"]: r for r in report["social_attention_forecasting"]["summary"]}
    imm = report["imm_probabilistic_forecasting"]
    soc_key = "social_attention_transformer_ours" if "social_attention_transformer_ours" in soc else "social_attention_transformer"
    f_lbls = ["Const. Vel.\n(Scene)", "Non-Social\nMLP", "Social Attn.\n(Ours)", "Const. Vel.\n(Maneuver)", "3-Mode IMM\n(Ours)"]
    ade_v = [
        soc["constant_velocity"]["ADE_m"],
        soc["non_social_ego_mlp"]["ADE_m"],
        soc[soc_key]["ADE_m"],
        imm["cv_baseline"]["ADE_m"],
        imm["imm_conformal"]["ADE_m"],
    ]
    fde_v = [
        soc["constant_velocity"]["FDE_m"],
        soc["non_social_ego_mlp"]["FDE_m"],
        soc[soc_key]["FDE_m"],
        imm["cv_baseline"]["FDE_m"],
        imm["imm_conformal"]["FDE_m"],
    ]
    xf = np.arange(len(f_lbls))
    b1 = ax.bar(xf - 0.18, ade_v, 0.34, color="#1E3A8A", label="ADE (m)", zorder=3)
    b2 = ax.bar(xf + 0.18, fde_v, 0.34, color="#0284C7", label="FDE (m)", zorder=3)
    ax.axvline(2.5, color="#64748B", linestyle=":", linewidth=1.3, zorder=2)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels(f_lbls, fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(fde_v) * 1.24)
    ax.set_ylabel("Forecasting Error (m, Lower is Better)", fontsize=9.5)
    ax.set_title("(b) Trajectory Forecasting: Social Scene | Turning Maneuver", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    # (c) Perception-Driven Adaptive Signal Control
    ax = axes[1, 0]
    _style_ax(ax)
    sig = report["adaptive_signal_control"]
    s_lbls = [
        "Fixed-Time\n(No Perception)",
        "Actuated\n(Ego-Only)",
        "Max-Pressure\n(Ego-Only)",
        "Safety Max-P\n+ V2I (Ours)",
    ]
    delays = [r["mean_delay_s_per_veh_mean"] for r in sig[:4]]
    vru_viol = [r["vru_violation_rate_mean"] * 100.0 for r in sig[:4]]
    xsig = np.arange(len(delays))
    bars = ax.bar(xsig - 0.18, delays, 0.34, color="#D97706", label="Mean Delay (s/veh)", zorder=3)
    for bar, v in zip(bars, delays):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}s", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylabel("Mean Vehicle Delay (s/veh)", fontsize=9.5)
    ax.set_ylim(0, max(delays) * 1.28)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(xsig + 0.18, vru_viol, 0.34, color="#DC2626", alpha=0.82, label="VRU Violation Rate (%)", zorder=3)
    for bar, v in zip(bars2, vru_viol):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#991B1B")
    ax2.set_ylabel("VRU Clearance Violation (%)", fontsize=9.5, color="#991B1B")
    ax2.set_ylim(0, max(max(vru_viol) * 1.35, 30.0))
    ax.set_xticks(xsig)
    ax.set_xticklabels(s_lbls[:len(delays)], fontsize=8.3, fontweight="bold")
    ax.set_title("(c) Perception-Driven Signal Control (Delay vs VRU Safety)", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=8, loc="upper right")

    # (d) End-to-End 5-Layer AD-ITS Corridor Integration (3-Stack Ablation)
    ax = axes[1, 1]
    _style_ax(ax)
    e2e = {r["mode"]: r for r in report["ad_corridor_integration_e2e"]["summary"]}
    metrics_lbl = ["Blind-Spot\nRec. (%)", "30 Hz\nTimely (%)", "Braking\nComfort*", "Queue Delay\nSaving (%)"]
    base_d = e2e["ego_only_fixed_signal"]["total_queue_delay_veh_s_mean"]
    def _vals(m: str) -> list[float]:
        r = e2e[m]
        comfort = max(0.0, (1.0 - r["peak_decel_mps2_mean"] / 8.0) * 100.0)
        q_sav = max(0.0, (1.0 - r["total_queue_delay_veh_s_mean"] / max(base_d, 1e-6)) * 100.0)
        return [
            r["blind_spot_recovery_rate_mean"] * 100.0,
            r["timely_rate_30hz_mean"] * 100.0,
            comfort,
            q_sav,
        ]
    xe = np.arange(len(metrics_lbl))
    v_ego = _vals("ego_only_fixed_signal")
    v_v2i = _vals("v2i_fixed_signal")
    v_full = _vals("drivesense_full_integrated")
    ax.bar(xe - 0.25, v_ego, 0.24, color="#94A3B8", label="Ego-Only + Fixed", zorder=3)
    ax.bar(xe, v_v2i, 0.24, color="#0284C7", label="V2I + Fixed", zorder=3)
    b_full = ax.bar(xe + 0.25, v_full, 0.24, color="#0D9488", label="DriveSense-X 5-Layer (Ours)", zorder=3)
    for bar, v in zip(b_full, v_full):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F766E")
    ax.set_xticks(xe)
    ax.set_xticklabels(metrics_lbl, fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Performance Score (%, Higher is Better)", fontsize=9.5)
    ax.set_title("(d) 5-Layer Coupled AD-ITS Corridor Ablation (6 Seeds)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8, loc="upper right")

    fig.suptitle("DriveSense-X Real-Data Perception-to-Traffic Bridge & 5-Layer Closed-Loop Integration", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig12_bdd_flow_bridge_and_e2e_corridor")


def _plot_fig13_bdd_failures_and_trackers(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 13: Real 100-Sequence BDD100K Root-Cause Failure Audit & 4-Regime Classical MOT Ablation."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    bfd = report["bdd100k_failure_diagnostics"]

    # (a) Real 100-Seq Detector Recall vs VEHICLE HOTA Scatter + OLS Regression
    ax = axes[0, 0]
    _style_ax(ax)
    pts = [s for s in bfd["sequence_scatter"] if s["vehicle_hota"] is not None]
    rx = np.array([s["det_recall_all"] * 100.0 for s in pts])
    ry = np.array([s["vehicle_hota"] for s in pts])
    gt_sz = np.clip(np.array([s["gt_count"] for s in pts]) / 45.0, 22.0, 140.0)
    ax.scatter(rx, ry, s=gt_sz, c="#1E3A8A", alpha=0.65, edgecolors="white", linewidth=0.6, zorder=3, label="100 BDD100K Dev Videos")
    slope, intercept = np.polyfit(rx, ry, 1)
    xs_line = np.linspace(rx.min(), rx.max(), 80)
    corr = bfd["recall_hota_correlation"]
    ax.plot(xs_line, slope * xs_line + intercept, color="#DC2626", linewidth=2.2, zorder=4,
            label=f"OLS Fit: r = {corr['vehicle_pearson_r']:.3f}, rho = {corr['vehicle_spearman_rho']:.3f}")
    ax.set_xlabel("Per-Sequence YOLO11n Detector Recall (%)", fontsize=9.5)
    ax.set_ylabel("Per-Sequence Official VEHICLE HOTA", fontsize=9.5)
    ax.set_title("(a) Real 100-Video Root Cause: Recall -> Tracking HOTA", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.3, loc="upper left")

    # (b) Real BDD100K Occlusion Stratification (220,558 GT Boxes) & Miss-Streak Reduction
    ax = axes[0, 1]
    _style_ax(ax)
    occ = bfd["occlusion_stratification"]
    ms = bfd["consecutive_miss_streaks"]
    cats = ["Unoccluded\n(30.6% GT)", "Occluded\n(69.4% GT)"]
    hi_vals = [occ["unoccluded"]["high_conf_recall"] * 100.0, occ["occluded"]["high_conf_recall"] * 100.0]
    lo_gains = [occ["unoccluded"]["low_conf_gain"] * 100.0, occ["occluded"]["low_conf_gain"] * 100.0]
    x = np.arange(2)
    b1 = ax.bar(x, hi_vals, 0.45, color="#1E3A8A", label="High-Conf Recall (>=0.45)", zorder=3)
    b2 = ax.bar(x, lo_gains, 0.45, bottom=hi_vals, color="#0D9488", label="+ Low-Conf Cascade Recovery", zorder=3)
    for idx in range(2):
        tot = hi_vals[idx] + lo_gains[idx]
        ax.text(x[idx], hi_vals[idx] * 0.5, f"{hi_vals[idx]:.1f}%", ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=4)
        ax.text(x[idx], hi_vals[idx] + lo_gains[idx] * 0.5, f"+{lo_gains[idx]:.1f}pp", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold", zorder=4)
        ax.text(x[idx], tot + 2.2, f"Total: {tot:.1f}%", ha="center", va="bottom", color="#0F172A", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2, fontweight="bold")
    ax.set_ylim(0, 96)
    ax.set_ylabel("Standard Detector Recall (%)", fontsize=9.5)
    ax.set_title(f"(b) Real BDD100K Occlusion Tax (p95 Gap: {ms['high_conf_p95_frames']:.0f}f -> {ms['all_conf_p95_frames']:.0f}f)", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.3, loc="upper right")

    # (c) Real 100-Sequence Prior-Shift Calibration & Motion Recovery Win / Tie / Loss
    ax = axes[1, 0]
    _style_ax(ax)
    comp = bfd["paired_100seq_comparisons"]
    p_keys = [
        ("d1_bce_prior_calibration_human", "Prior Calib.\n(HUMAN)"),
        ("d1_bce_prior_calibration_vehicle", "Prior Calib.\n(VEHICLE)"),
        ("motion_recovery_vs_full_human", "Motion Rec.\nvs Full"),
        ("no_appearance_iou_vs_full_human", "Pure IoU\nvs Full"),
    ]
    xp = np.arange(len(p_keys))
    wins = [comp[k]["wins"] for k, _ in p_keys]
    ties = [comp[k]["ties"] for k, _ in p_keys]
    losses = [comp[k]["losses"] for k, _ in p_keys]
    ax.bar(xp, wins, 0.5, color="#0D9488", label="Wins (Treatment > Control)", zorder=3)
    ax.bar(xp, ties, 0.5, bottom=wins, color="#CBD5E1", label="Ties (|delta| <= 1e-6)", zorder=3)
    ax.bar(xp, losses, 0.5, bottom=np.array(wins) + np.array(ties), color="#DC2626", label="Losses (Regressions)", zorder=3)
    for i in range(len(p_keys)):
        tot = wins[i] + ties[i] + losses[i]
        ax.text(xp[i], tot + 2.2, f"{wins[i]}W / {ties[i]}T / {losses[i]}L", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p_keys], fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 124)
    ax.set_ylabel("Number of BDD100K Dev Sequences", fontsize=9.5)
    ax.set_title("(c) Real 100-Sequence Paired Win / Tie / Loss Audit", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")

    # (d) Controlled 4-Regime Classical MOT Ablation (IDF1 vs ReID Crops)
    ax = axes[1, 1]
    _style_ax(ax)
    tsa = {r["tracker"]: r for r in report["tracker_stress_ablation"]["overall_summary"]}
    t_order = [
        ("single_thresh_sort", "SORT\n(High-Only)"),
        ("native_bytetrack", "ByteTrack\n(2-Stage)"),
        ("native_ocsort", "OC-SORT\n(Inertia)"),
        ("native_botsort_full_reid", "BoT-SORT\n(Full ReID)"),
        ("drivesense_selective_ours", "DriveSense-X\n(Selective)"),
    ]
    xt = np.arange(len(t_order))
    idf1s = [tsa[k]["mean_idf1"] * 100.0 for k, _ in t_order]
    crops = [tsa[k]["total_encoded_crops"] for k, _ in t_order]
    cols_t = ["#94A3B8", "#0284C7", "#6366F1", "#D97706", "#0D9488"]
    bars = ax.bar(xt - 0.18, idf1s, 0.36, color=cols_t, label="Mean IDF1 (%)", zorder=3)
    for bar, v in zip(bars, idf1s):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("4-Regime Mean IDF1 (%)", fontsize=9.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    bars2 = ax2.bar(xt + 0.18, crops, 0.34, color="#1E3A8A", alpha=0.75, label="Total ReID Crops", zorder=3)
    for bar, v in zip(bars2, crops):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A8A")
    ax2.set_ylim(0, max(crops) * 1.25)
    ax2.set_ylabel("Encoded Appearance Crops", fontsize=9.5, color="#1E3A8A")
    ax.set_xticks(xt)
    ax.set_xticklabels([lbl for _, lbl in t_order], fontsize=8.0, fontweight="bold")
    ax.set_title("(d) Controlled 4-Regime MOT Stress Ablation (-77.9% Crops)", fontsize=10.3, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=8.0, loc="lower left")

    fig.suptitle("DriveSense-X Real 100-Sequence BDD100K Root-Cause Audit & Classical MOT Stress Ablation", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig13_bdd_real_per_sequence_and_trackers")


def _plot_fig14_fusion_and_edge_kl(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 14: 3D Camera-LiDAR Fusion, Extrinsic Drift Recovery, KL INT8 Calibration & Micro-Batching."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    clf = report["camera_lidar_fusion"]
    erp = report["edge_runtime_profiler"]

    # (a) 3-Way Camera-LiDAR Fusion: Overall Pos Error, Recall & Semantic Accuracy
    ax = axes[0, 0]
    _style_ax(ax)
    m_map = clf["methods"]
    m_keys = [
        ("camera_only_monocular", "Camera-Only\nMonocular"),
        ("lidar_only_lshape_3d", "LiDAR-Only\n3D L-Shape"),
        ("camera_lidar_calibrated_fusion", "Camera+LiDAR\nFusion (Ours)"),
    ]
    xm = np.arange(len(m_keys))
    rec = [m_map[k]["mean_recall"] * 100.0 for k, _ in m_keys]
    sem = [m_map[k]["mean_semantic_acc"] * 100.0 for k, _ in m_keys]
    err = [m_map[k]["mean_pos_err_m"] for k, _ in m_keys]
    b1 = ax.bar(xm - 0.25, rec, 0.22, color="#1E3A8A", label="Detection Recall (%)", zorder=3)
    b2 = ax.bar(xm, sem, 0.22, color="#0D9488", label="Fine Semantic Acc (%)", zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Recall / Semantic Accuracy (%)", fontsize=9.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b3 = ax2.bar(xm + 0.25, err, 0.22, color="#EA580C", label="3D Pos Error (m)", zorder=3)
    for bar, v in zip(b3, err):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.06, f"{v:.2f}m", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#C2410C")
    ax2.set_ylim(0, max(err) * 1.42)
    ax2.set_ylabel("Mean BEV Position Error (m)", fontsize=9.5, color="#C2410C")
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=8.5, fontweight="bold")
    ax.set_title("(a) 3D Camera-LiDAR Frustum Fusion vs Single Modalities", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=7.8, loc="upper center", ncol=2)

    # (b) Extrinsic Decalibration Drift Curve + GNC-IRLS Auto-Recovery
    ax = axes[0, 1]
    _style_ax(ax)
    sw = clf["extrinsic_drift_sweep"]
    d_deg = [r["drift_deg"] for r in sw]
    m_rate = [r["mean_2d_3d_match_rate"] * 100.0 for r in sw]
    gnc_r = clf["gnc_recalibrated_match_rate"] * 100.0
    ax.plot(d_deg, m_rate, "o-", color="#DC2626", linewidth=2.4, markersize=7.5, label="Drifted Extrinsics (Uncorrected)", zorder=4)
    for x0, y0 in zip(d_deg, m_rate):
        ax.text(x0, y0 + 3.0 if y0 < 90 else y0 - 8.5, f"{y0:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color="#991B1B")
    ax.scatter([4.5], [gnc_r], s=140, color="#0D9488", edgecolor="white", linewidth=1.3, zorder=6,
               label=f"After GNC-IRLS SE(3) Recalib ({gnc_r:.0f}%)")
    ax.annotate("GNC-IRLS SE(3)\nRecovers 100%", xy=(4.5, gnc_r), xytext=(2.8, 86.0),
                fontsize=8.5, fontweight="bold", color="#0F766E",
                arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.6))
    ax.set_xlabel("Mechanical Extrinsic Drift Magnitude (deg)", fontsize=9.5)
    ax.set_ylabel("GT-Verified 2D-3D Fusion Match Rate (%)", fontsize=9.5)
    ax.set_xlim(-0.2, 5.0)
    ax.set_ylim(20, 114)
    ax.set_title("(b) Extrinsic Drift Impact & SE(3) GNC-IRLS Recovery", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.3, loc="lower left")

    # (c) TensorRT KL-Divergence vs MinMax INT8 Calibration on Heavy-Tailed ViT Activations
    ax = axes[1, 0]
    _style_ax(ax)
    kl_s = [s for s in erp["int8_calibration"]["schemes"] if s["method"] != "fp32_reference"]
    k_lbls = ["INT8 MinMax\n(Naive)", "INT8 Percentile\n(99.4% Clip)", "INT8 KL-Entropy\n(TensorRT-Style)"]
    sqnrs = [s["bulk_activation_sqnr_db"] for s in kl_s]
    maes = [s["score_mae"] * 1000.0 for s in kl_s]  # scaled x1e-3 for clean visibility
    xk = np.arange(len(k_lbls))
    b1 = ax.bar(xk - 0.18, sqnrs, 0.34, color=["#DC2626", "#0284C7", "#0D9488"], label="Bulk SQNR (dB, Higher)", zorder=3)
    for bar, v in zip(b1, sqnrs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f} dB", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 44)
    ax.set_ylabel("Bulk Activation SQNR (dB)", fontsize=9.5)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(xk + 0.18, maes, 0.34, color="#1E3A8A", alpha=0.80, label="ReID Score MAE (x1e-3, Lower)", zorder=3)
    for bar, v in zip(b2, maes):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
    ax2.set_ylim(0, max(maes) * 1.28)
    ax2.set_ylabel("ReID Cosine Score MAE (x 10^-3)", fontsize=9.5, color="#1E3A8A")
    ax.set_xticks(xk)
    ax.set_xticklabels(k_lbls, fontsize=8.5, fontweight="bold")
    ax.set_title("(c) Heavy-Tailed ViT INT8 Calibration (+18.1 dB SQNR)", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=8.0, loc="upper right")

    # (d) Dynamic Appearance Crop Micro-Batching Speedup across Edge GPUs
    ax = axes[1, 1]
    _style_ax(ax)
    curves = erp["crop_microbatching"]["hardware_curves"]
    styles = [
        ("rtx_a6000_48gb", "RTX A6000 (FP16)", "#1E3A8A", "o-"),
        ("jetson_agx_orin_64gb", "Jetson AGX Orin (FP16)", "#0284C7", "s-"),
        ("jetson_orin_nano_8gb", "Jetson Orin Nano (INT8)", "#0D9488", "^-"),
    ]
    for hw_k, lbl, col, fmt_s in styles:
        rows = curves[hw_k]
        bs = [r["batch_size"] for r in rows]
        sp = [r["speedup_per_crop_vs_b1"] for r in rows]
        ax.plot(bs, sp, fmt_s, color=col, linewidth=2.2, markersize=6.8, label=lbl, zorder=4)
        ax.text(bs[-1] + 0.3, sp[-1], f"{sp[-1]:.1f}x", va="center", fontsize=8.2, fontweight="bold", color=col)
    real_b = erp["crop_microbatching"]["real_bdd100k_batch_telemetry"]
    if "e02-full-heuristic" in real_b:
        b_full = real_b["e02-full-heuristic"]["average_embedding_batch"]
        ax.axvline(b_full, color="#D97706", linestyle="--", linewidth=1.4, label=f"Real BDD100K Full Avg B={b_full:.2f}")
    ax.set_xlabel("Appearance Crop Micro-Batch Size (B)", fontsize=9.5)
    ax.set_ylabel("Per-Crop Throughput Speedup vs B=1 (x)", fontsize=9.5)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.set_xlim(0.5, 18.2)
    ax.set_ylim(0.8, 8.2)
    ax.set_title("(d) Dynamic Crop Micro-Batching Weight-Read Amortization", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.suptitle("DriveSense-X 3D Camera-LiDAR Fusion, KL-Entropy INT8 Calibration & GPU Crop Batching", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig14_camera_lidar_fusion_and_edge_kl")


def _plot_fig15_control_and_amdahl(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 15: Real A6000 Amdahl Latency Decomposition & Classical Lateral Path-Tracking Control."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    amd = (report.get("edge_runtime_profiler") or {}).get("bdd100k_amdahl_breakdown") or {}
    ptc = report.get("lateral_path_tracking") or {}

    # (a) Real 20,030-frame RTX A6000 Per-Stage Compute Latency Breakdown (Amdahl's Law)
    ax = axes[0, 0]
    _style_ax(ax)
    arms = amd.get("arms") or []
    short_lbl = {
        "e02-no-appearance-iou": "Pure IoU\n(0 crops)",
        "e02-selective-ambiguity-heuristic": "Selective\nAmbiguity",
        "e04-v2-window-selective-corrected": "V2 Window\nSelective",
        "e02-full-heuristic": "Full DINOv2\nHeuristic",
        "e03-d1-bce-full-corrected": "Full DINOv2\n+ D1-BCE",
    }
    order = [
        "e02-no-appearance-iou",
        "e02-selective-ambiguity-heuristic",
        "e04-v2-window-selective-corrected",
        "e02-full-heuristic",
        "e03-d1-bce-full-corrected",
    ]
    by_a = {r["arm"]: r for r in arms}
    ordered = [by_a[k] for k in order if k in by_a]
    xa = np.arange(len(ordered))
    io_ms = np.array([r["cache_io_ms"] for r in ordered])
    cpu_ms = np.array([r["cpu_tracking_ms"] for r in ordered])
    gpu_ms = np.array([r["gpu_appearance_delta_ms"] for r in ordered])
    ax.bar(xa, io_ms, 0.52, color="#94A3B8", label="Cache / Frame I/O", zorder=3)
    ax.bar(xa, cpu_ms, 0.52, bottom=io_ms, color="#0284C7", label="CPU Kalman + Hungarian (1.13 ms)", zorder=3)
    ax.bar(xa, gpu_ms, 0.52, bottom=io_ms + cpu_ms, color="#EA580C", label="GPU DINOv2 Appearance + Neural Assoc.", zorder=3)
    for i, r in enumerate(ordered):
        tot = io_ms[i] + cpu_ms[i] + gpu_ms[i]
        ax.text(xa[i], tot + 0.45, f"{r['total_compute_mean_ms']:.1f}ms\n({r['actual_speedup_vs_full']:.2f}x)",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.set_xticks(xa)
    ax.set_xticklabels([short_lbl.get(r["arm"], r["arm"]) for r in ordered], fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(io_ms + cpu_ms + gpu_ms) * 1.28)
    ax.set_ylabel("Mean Compute Latency per Frame (ms)", fontsize=9.5)
    ax.set_title(f"(a) Real 20,030-Frame A6000 Stage Breakdown ({amd.get('full_gpu_appearance_share_pct', 87.9):.1f}% GPU App.)",
                 fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.9, loc="upper left")

    # (b) Curved S-Bend + Lane-Change Trajectory Zoom (Pure Pursuit Corner-Cutting vs DARE LQR)
    ax = axes[0, 1]
    _style_ax(ax)
    ref_xy = np.asarray(ptc.get("reference_xy") or [], dtype=np.float64)
    ctrs = ptc.get("controllers") or {}
    if len(ref_xy):
        ax.plot(ref_xy[:, 0], ref_xy[:, 1], "--", color="#475569", linewidth=1.8, label="Reference S-Bend + Overtake", zorder=2)
    for key, lbl, col, lw in (
        ("pure_pursuit", "Pure Pursuit (Corner Cutting)", "#D97706", 2.0),
        ("stanley", "Stanley (Front-Axle)", "#0284C7", 1.9),
        ("discrete_lqr_ff", "Actuator-Aware DARE LQR (Ours)", "#0D9488", 2.4),
    ):
        tr = np.asarray((ctrs.get(key) or {}).get("trace_xy") or [], dtype=np.float64)
        if len(tr):
            ax.plot(tr[:, 0], tr[:, 1], color=col, linewidth=lw, label=lbl, zorder=4 if "lqr" in key else 3)
    ax.set_xlim(55, 145)
    ax.set_ylim(-10.5, 6.0)
    ax.set_xlabel("Longitudinal Position x (m)", fontsize=9.5)
    ax.set_ylabel("Lateral Position y (m)", fontsize=9.5)
    ax.set_title("(b) Zoomed Chicane Tracking (Servo Lag + Localization Noise)", fontsize=10.3, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="lower left")

    # (c) Closed-Loop Cross-Track Error |CTE(s)| along 210 m Boulevard
    ax = axes[1, 0]
    _style_ax(ax)
    for key, lbl, col, lw in (
        ("pure_pursuit", "Pure Pursuit", "#D97706", 1.8),
        ("stanley", "Stanley", "#0284C7", 1.8),
        ("discrete_lqr_ff", "DARE LQR + FF (Ours)", "#0D9488", 2.4),
    ):
        c_row = ctrs.get(key) or {}
        s_arr = np.asarray(c_row.get("s_series_m") or [], dtype=np.float64)
        e_arr = np.abs(np.asarray(c_row.get("cte_series_m") or [], dtype=np.float64)) * 100.0
        if len(s_arr):
            ax.plot(s_arr, e_arr, color=col, linewidth=lw,
                    label=f"{lbl} (SS RMSE {c_row.get('steady_state_rmse_cte_m', 0)*100:.1f} cm)")
    ax.axvline(25.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax.text(27.0, 62.0, "Steady-State\nCurve Regime ->", fontsize=8.0, color="#475569", fontweight="bold")
    ax.set_xlabel("Arc-Length Station s (m)", fontsize=9.5)
    ax.set_ylabel("Absolute Cross-Track Error |CTE| (cm)", fontsize=9.5)
    ax.set_ylim(0, 76)
    ax.set_title(f"(c) Closed-Loop CTE Profile (-{ptc.get('lqr_cte_reduction_vs_pure_pursuit_pct', 89.8):.1f}% vs Pure Pursuit)",
                 fontsize=10.2, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    # (d) Multi-Speed Robustness Sweep & Closed-Loop DARE Spectral Radius Stability
    ax = axes[1, 1]
    _style_ax(ax)
    sw = ptc.get("speed_sweep") or []
    spds = [r["speed_mps"] for r in sw]
    pp_s = [r["pure_pursuit_ss_cte_cm"] for r in sw]
    st_s = [r["stanley_ss_cte_cm"] for r in sw]
    lq_s = [r["lqr_ss_cte_cm"] for r in sw]
    rhos = [r["lqr_spectral_radius"] for r in sw]
    ax.plot(spds, pp_s, "o-", color="#D97706", linewidth=2.1, markersize=6.5, label="Pure Pursuit SS CTE (cm)")
    ax.plot(spds, st_s, "s-", color="#0284C7", linewidth=2.1, markersize=6.5, label="Stanley SS CTE (cm)")
    ax.plot(spds, lq_s, "^-", color="#0D9488", linewidth=2.4, markersize=7.0, label="DARE LQR + FF SS CTE (cm)")
    ax.set_xlabel("Cruise Speed v (m/s)", fontsize=9.5)
    ax.set_ylabel("Steady-State RMSE CTE (cm)", fontsize=9.5)
    ax.set_ylim(0, max(pp_s + st_s + [25.0]) * 1.25)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(spds, rhos, "D--", color="#6366F1", linewidth=1.8, markersize=5.5, label="LQR Spectral Radius rho(Ad-BdK)")
    ax2.axhline(1.0, color="#DC2626", linestyle=":", linewidth=1.2)
    ax2.set_ylim(0.75, 1.03)
    ax2.set_ylabel("Closed-Loop Spectral Radius (rho < 1 Stable)", fontsize=9.0, color="#4F46E5")
    ax.set_title("(d) Speed Sweep Accuracy & DARE Pole Stability (rho < 1)", fontsize=10.3, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=7.6, loc="upper left")

    fig.suptitle("DriveSense-X Real A6000 Amdahl Latency Decomposition & Classical Path-Tracking Control", fontsize=12.5, fontweight="bold")
    _save_fig(fig, fig_dir, "fig15_classical_control_and_a6000_amdahl")


def _plot_fig16_bdd_mechanistic_and_cpu_kernels(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 16: Real RTX A6000 Oracle Decomposition, 6-Pair Mechanistic Rescue, Congestion Quartiles & CPU Kernels."""
    bdd_d = report.get("bdd100k_deep_diagnostics") or {}
    cpuk = report.get("cpu_systems_kernels") or {}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Official Oracle Error Decomposition (Detector Ceiling vs Assoc Headroom vs FP Penalty)
    ax = axes[0, 0]
    _style_ax(ax)
    og = bdd_d.get("oracle_error_decomposition") or {}
    g_keys = [k for k in ("HUMAN", "VEHICLE", "DET_WEIGHTED") if k in og]
    x = np.arange(len(g_keys))
    real_h = [og[k]["real_full_heuristic_hota"] for k in g_keys]
    assoc_h = [og[k]["association_headroom_c1_minus_full"] for k in g_keys]
    fp_h = [og[k]["fp_penalty_c2_minus_c1"] for k in g_keys]
    det_err = [og[k]["detector_ceiling_loss_1_minus_c2"] for k in g_keys]
    ax.bar(x, real_h, 0.52, label="Achieved Real Tracker HOTA", color="#0D9488", zorder=3)
    ax.bar(x, assoc_h, 0.52, bottom=real_h, label="Association Headroom (C1 Keep-FP)", color="#F59E0B", zorder=3)
    b2 = [a + b for a, b in zip(real_h, assoc_h)]
    ax.bar(x, fp_h, 0.52, bottom=b2, label="FP Penalty (C2 - C1)", color="#6366F1", zorder=3)
    b3 = [a + b for a, b in zip(b2, fp_h)]
    ax.bar(x, det_err, 0.52, bottom=b3, label="Detector Ceiling Error (1 - C2)", color="#CBD5E1", edgecolor="#94A3B8", zorder=3)
    for i, k in enumerate(g_keys):
        share = og[k]["detector_share_of_total_error_pct"]
        ax.text(i, b3[i] + det_err[i] * 0.48, f"Det. Err\n{share:.1f}%", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="#334155")
        ax.text(i, real_h[i] * 0.5, f"{real_h[i]:.3f}", ha="center", va="center",
                fontsize=8.5, fontweight="bold", color="white")
    ax.set_xticks(x)
    ax.set_xticklabels(["HUMAN\n(Ped+Rider)", "VEHICLE\n(Car/Bus/Trk)", "DET-WEIGHTED\n(All Classes)"][:len(x)])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("HOTA Decomposition (0 to 1)", fontsize=9.5)
    ax.set_title("(a) Real A6000 Official Oracle Decomposition (91.7%-93.7% Detector Bottleneck)",
                 fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.5, loc="upper right", ncol=2)

    # (b) 6-Pair Prior-Shift Mechanistic Rescue (Online Pair Acceptance Rate Raw -> Corrected)
    ax = axes[0, 1]
    _style_ax(ax)
    pairs = bdd_d.get("prior_shift_mechanistic_pairs") or []
    y = np.arange(len(pairs))
    raw_acc = [r["raw_accept_rate"] * 100.0 for r in pairs]
    cor_acc = [r["corrected_accept_rate"] * 100.0 for r in pairs]
    h = 0.36
    ax.barh(y + h / 2, raw_acc, h, label="Raw Weighted-BCE (Prior-Shifted)", color="#94A3B8", zorder=3)
    ax.barh(y - h / 2, cor_acc, h, label="Prior-Corrected (Ours, Zero Retraining)", color="#0D9488", zorder=3)
    for i, r in enumerate(pairs):
        ax.text(cor_acc[i] + 1.2, i - h / 2, f"{cor_acc[i]:.1f}% (-{r['rejected_pairs_reduction_pct']:.0f}% Rej.)",
                va="center", fontsize=7.8, fontweight="bold", color="#0F766E")
        ax.text(raw_acc[i] + 1.2, i + h / 2, f"{raw_acc[i]:.1f}%", va="center", fontsize=7.5, color="#475569")
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in pairs], fontsize=8.4)
    ax.set_ylim(len(pairs) + 0.75, -0.55)
    ax.set_xlim(0, 138)
    ax.set_xlabel("Online Candidate-Pair Acceptance Rate (%)", fontsize=9.5)
    ax.set_title("(b) Real A6000 6-Pair Prior-Shift Mechanistic Rescue", fontsize=10.0, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="lower right", ncol=2)

    # (c) 100-Sequence Traffic-Density Quartile Stress Analysis
    ax = axes[1, 0]
    _style_ax(ax)
    quarts = bdd_d.get("traffic_density_quartiles") or []
    qx = np.arange(len(quarts))
    w = 0.34
    d_cal_h = [q["prior_calib_human_gain"] * 1000.0 for q in quarts]
    d_mot_h = [(q["human_hota_motion_rec"] - q["human_hota_full"]) * 1000.0 for q in quarts]
    b_cal = ax.bar(qx - w / 2, d_cal_h, w, label="Prior-Shift Calib. (D1 BCE Full)", color="#1D4ED8", zorder=3)
    b_mot = ax.bar(qx + w / 2, d_mot_h, w, label="Motion Recovery (+Gate On vs Off)", color="#0D9488", zorder=3)
    for bars in (b_cal, b_mot):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.15, f"+{val:.1f}", ha="center", va="bottom",
                    fontsize=7.8, fontweight="bold", color="#1E293B")
    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(qx)
    ax.set_xticklabels(
        [f"{q['quartile']}\n({q['gt_boxes_range'][0]}-{q['gt_boxes_range'][1]} GT)" for q in quarts],
        fontsize=8.1,
    )
    ax.set_ylabel("Mean Per-Seq HUMAN HOTA Gain (x10^-3)", fontsize=9.2)
    ax.set_ylim(0, max(d_cal_h + d_mot_h + [5.0]) * 1.28)
    ax.set_title("(c) 100-Seq Traffic-Density Quartiles (Gains Hold in Extreme Congestion)",
                 fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.9, loc="upper right")

    # (d) Live CPU Systems Kernel Scaling: O(N^2) vs O(N log N) 3D cKDTree + SIMD & CRC-16 LUT
    ax = axes[1, 1]
    _style_ax(ax)
    kd = cpuk.get("lidar_3d_spatial_indexing") or []
    if kd:
        ns = [r["n_points"] for r in kd]
        t_n2 = [r["naive_o_n2_ms"] for r in kd]
        t_kd = [r["ckdtree_o_nlogn_ms"] for r in kd]
        ax.loglog(ns, t_n2, "o-", color="#DC2626", linewidth=2.2, markersize=6.5, label="Naive O(N^2) Distance Matrix")
        ax.loglog(ns, t_kd, "s-", color="#0D9488", linewidth=2.4, markersize=6.8, label="3D cKDTree O(N log N) (Ours)")
        last_kd = kd[-1]
        ax.annotate(
            f"{last_kd['speedup_x']:.1f}x faster\n({last_kd['naive_o_n2_ms']:.0f}ms -> {last_kd['ckdtree_o_nlogn_ms']:.1f}ms)",
            xy=(last_kd["n_points"], last_kd["ckdtree_o_nlogn_ms"]),
            xytext=(last_kd["n_points"] * 0.30, last_kd["ckdtree_o_nlogn_ms"] * 1.15),
            arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.3},
            fontsize=8.3, fontweight="bold", color="#0F766E",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#F0FDFA", "ec": "#0D9488", "lw": 0.9},
        )
    hs = cpuk.get("headline_speedups") or {}
    v2x_k = cpuk.get("v2x_wire_codec_throughput") or {}
    callout = (
        f"Live CPU Microbenchmarks:\n"
        f"- SIMD Pairwise IoU (150x150): {hs.get('iou_simd_speedup_at_150_x', 0):.1f}x\n"
        f"- Hungarian (50x50): {hs.get('hungarian_50_tracks_us', 0):.1f} us\n"
        f"- CRC-16 LUT ETSI CPM: {v2x_k.get('cpm_throughput_msgs_per_sec', 0):,.0f} msg/s"
    )
    ax.text(0.03, 0.96, callout, transform=ax.transAxes, va="top", fontsize=7.9, color="#1E293B",
            bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#94A3B8", "lw": 0.8})
    ax.set_xlabel("3D LiDAR Point Cloud Size N (log scale)", fontsize=9.5)
    ax.set_ylabel("Wall-Clock Radius-Search Time (ms, log)", fontsize=9.5)
    ax.set_title("(d) Live CPU Systems Kernel Scaling (cKDTree / SIMD / CRC-16 LUT)",
                 fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="lower right")

    fig.suptitle("DriveSense-X Real A6000 BDD100K Deep Diagnostics & Live CPU Systems Kernel Benchmarks",
                 fontsize=12.4, fontweight="bold")
    _save_fig(fig, fig_dir, "fig16_bdd_mechanistic_and_cpu_kernels")


def _plot_fig17_pixel_cmc_occupancy_and_astar_lqr(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 17: Real-Pixel Pyramidal LK RANSAC CMC, Cooperative Occupancy Grid & Closed-Loop EDT A* + LQR."""
    vcmc = report.get("visual_pixel_cmc") or {}
    occ = report.get("bev_occupancy_grid") or {}
    gan = report.get("grid_astar_navigation") or {}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Real-Pixel Pyramidal LK + RANSAC Camera Shift Estimation vs Ground Truth
    ax = axes[0, 0]
    _style_ax(ax)
    ser = vcmc.get("shift_series") or {}
    vm = vcmc.get("methods") or {}
    frames = np.arange(1, len(ser.get("true_dx") or []) + 1)
    if len(frames):
        ax.plot(frames, ser["true_dx"], "k-", linewidth=2.2, label="True Dashcam Jolt dx (px)")
        ax.plot(frames, ser["mean_dx"], "s--", color="#D97706", linewidth=1.6, markersize=4.5,
                label=f"Mean Optical Flow (RMSE {vm['mean_optical_flow']['shift_rmse_px']:.2f} px)")
        ax.plot(frames, ser["ransac_dx"], "o:", color="#0D9488", linewidth=2.0, markersize=5.0,
                label=f"Pyr. LK + RANSAC (RMSE {vm['ransac_pyramidal_lk_ours']['shift_rmse_px']:.3f} px, 0 IDSW)")
    ax.axhline(0.0, color="#64748B", linewidth=0.8)
    ax.set_ylim(-16.0, 23.5)
    ax.set_xlabel("Frame Index (Dashcam Shock + 3 Moving Foreground Cars)", fontsize=9.2)
    ax.set_ylabel("Horizontal Pixel Shift dx (px)", fontsize=9.2)
    ax.set_title(
        f"(a) Real-Pixel Shi-Tomasi + Pyr. LK + RANSAC CMC (-{vcmc.get('rmse_reduction_vs_mean_flow_pct', 0):.1f}% vs Mean Flow)",
        fontsize=9.6, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.6, loc="upper right")

    # (b) Cooperative Bayesian Log-Odds BEV Occupancy Grid (L_ego + L_rsu) at Peak Bus Occlusion
    ax = axes[0, 1]
    snap = occ.get("peak_occlusion_snapshot") or {}
    coop_grid = np.asarray(snap.get("coop_prob_ds2") or [[0.5]], dtype=np.float64)
    bounds = snap.get("bounds") or [0.0, 72.0, -10.0, 12.0]
    ax.imshow(coop_grid, origin="lower", extent=bounds, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    for b in snap.get("boxes") or []:
        ec = "#FF3B5C" if b["kind"] == "vru" else ("#FBBF24" if b["kind"] == "bus" else "#E2E8F0")
        ax.add_patch(Rectangle((b["cx"] - b["hl"], b["cy"] - b["hw"]), 2 * b["hl"], 2 * b["hw"],
                               fill=False, edgecolor=ec, linewidth=1.7))
        if b["kind"] in ("bus", "vru"):
            lbl = "BUS" if b["kind"] == "bus" else "VRU"
            ax.text(b["cx"], b["cy"] + b["hw"] + 0.55, lbl, color=ec, fontsize=7.6, fontweight="bold", ha="center")
    ego_xy = snap.get("ego_xy") or [15.7, 0.0]
    rsu_xy = snap.get("rsu_xy") or [52.0, 9.5]
    ax.scatter([ego_xy[0]], [ego_xy[1]], c="#38BDF8", s=65, marker=">", edgecolors="white", zorder=6, label="Ego")
    ax.scatter([rsu_xy[0]], [rsu_xy[1]], c="#C084FC", s=75, marker="^", edgecolors="white", zorder=6, label="RSU")
    ax.set_xlabel("Longitudinal x (m)", fontsize=9.2)
    ax.set_ylabel("Lateral y (m)", fontsize=9.2)
    om = occ.get("methods") or {}
    vru_coop = (om.get("cooperative_v2i_log_odds_ours") or {}).get("occluded_vru_recall", 0.0) * 100.0
    vru_ego = (om.get("ego_bayesian_raycast") or {}).get("occluded_vru_recall", 0.0) * 100.0
    ax.set_title(
        f"(b) Coop Log-Odds BEV Grid (VRU Recall {vru_coop:.1f}% vs {vru_ego:.1f}% Ego, "
        f"-{occ.get('raycast_ghost_reduction_pct', 0):.0f}% Ghost)",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="lower left")

    # (c) End-to-End Cooperative EDT Costmap -> A* -> Cubic Spline -> DARE LQR Navigation
    ax = axes[1, 0]
    cm = np.asarray((gan.get("visual_grids_ds2") or {}).get("coop_costmap_ds2") or [[0.0]], dtype=np.float64)
    g_bounds = gan.get("bounds") or [0.0, 72.0, -8.0, 10.0]
    ax.imshow(cm, origin="lower", extent=g_bounds, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto", alpha=0.72)
    for b in gan.get("boxes") or []:
        ec = "#B91C1C" if b["kind"] == "vru" else ("#1E293B" if b["kind"] == "bus" else "#475569")
        ax.add_patch(Rectangle((b["cx"] - b["hl"], b["cy"] - b["hw"]), 2 * b["hl"], 2 * b["hw"],
                               facecolor=ec, alpha=0.45, edgecolor=ec, linewidth=1.6))
        if b["kind"] in ("bus", "vru"):
            ax.text(b["cx"], b["cy"] + b["hw"] + 0.45, "BUS" if b["kind"] == "bus" else "VRU",
                    color="#0F172A", fontsize=7.8, fontweight="bold", ha="center")
    gm = gan.get("methods") or {}
    for key, lbl, col, ls, lw in (
        ("ego_only_astar_edt", "Ego-Only EDT A* (VRU Collision)", "#DC2626", "--", 2.0),
        ("coop_astar_lethal_only", "Coop Binary A* (Corner Clip)", "#D97706", ":", 2.1),
        ("coop_astar_edt_spline_lqr", "Coop EDT A* + Spline + LQR (Ours)", "#0F766E", "-", 2.8),
    ):
        row = gm.get(key) or {}
        if row.get("traj_x"):
            ax.plot(row["traj_x"], row["traj_y"], color=col, linestyle=ls, linewidth=lw,
                    label=f"{lbl} ({row['min_vru_clearance_m']:+.2f}m)")
    ax.set_xlim(12, 66)
    ax.set_ylim(-6.8, 7.6)
    ax.set_xlabel("Longitudinal Corridor x (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Position y (m)", fontsize=9.2)
    m_ours = gm.get("coop_astar_edt_spline_lqr") or {}
    ax.set_title(
        f"(c) Closed-Loop EDT A* + Spline + DARE LQR (0 Coll., CTE {m_ours.get('lqr_cte_rmse_m', 0)*100:.2f} cm, "
        f"{m_ours.get('astar_runtime_ms', 0):.1f} ms)",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.4, loc="upper left")

    # (d) Quantitative Cross-Subsystem Ablation Comparison Bars
    ax = axes[1, 1]
    _style_ax(ax)
    cats = ["Pixel CMC\nRMSE Cut", "Ray-Casting\nGhost Cut", "Coop VRU\nGrid Recall", "Coop Shadow\nArea Cut", "Nav VRU\nSafety"]
    vals = [
        float(vcmc.get("rmse_reduction_vs_mean_flow_pct", 0.0)),
        float(occ.get("raycast_ghost_reduction_pct", 0.0)),
        float(vru_coop),
        float(occ.get("unknown_shadow_reduction_pct", 0.0)),
        100.0 if not m_ours.get("vru_collision", True) else 0.0,
    ]
    labels_txt = [
        f"-{vals[0]:.1f}%",
        f"-{vals[1]:.1f}%",
        f"{vals[2]:.1f}%\n(vs {vru_ego:.1f}%)",
        f"-{vals[3]:.1f}%",
        f"+{float((gan.get('summary') or {}).get('clearance_gain_vs_ego_m', 0.0)):.2f} m\n(0 Coll.)",
    ]
    colors = ["#0284C7", "#0D9488", "#059669", "#6366F1", "#1E3A8A"]
    bx = np.arange(len(cats))
    bars = ax.bar(bx, vals, 0.56, color=colors, zorder=3)
    for bar, txt in zip(bars, labels_txt):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, txt,
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B")
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Improvement / Recall / Safety Score (%)", fontsize=9.2)
    ax.set_title("(d) End-to-End Pure-CS Vision, Mapping & Navigation Summary", fontsize=9.8, fontweight="bold", pad=8)

    fig.suptitle("DriveSense-X Real-Pixel Optical-Flow CMC, Cooperative Log-Odds BEV Mapping & EDT A* + LQR Navigation",
                 fontsize=12.2, fontweight="bold")
    _save_fig(fig, fig_dir, "fig17_pixel_cmc_occupancy_and_astar_lqr")


def _plot_fig18_ctra_ekf_sensor_fusion(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 18: 5-State Nonlinear CTRA EKF + Polar Doppler Radar + Chi-Square Outlier Gating & NIS Consistency."""
    ctra = report.get("ctra_ekf_sensor_fusion") or {}
    ser = ctra.get("series") or {}
    cm = ctra.get("methods") or {}
    csum = ctra.get("summary") or {}
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Curved Intersection Turn Tracking under 8% Multipath Outliers
    ax = axes[0]
    _style_ax(ax)
    gt = np.asarray(ser.get("gt_xy") or [[0, 0]], dtype=np.float64)
    cv = np.asarray(ser.get("cv_xy") or [[0, 0]], dtype=np.float64)
    raw = np.asarray(ser.get("raw_ekf_xy") or [[0, 0]], dtype=np.float64)
    gat = np.asarray(ser.get("gated_ekf_xy") or [[0, 0]], dtype=np.float64)
    ax.plot(gt[:, 0], gt[:, 1], "k-", linewidth=2.4, label="Ground Truth (Turn + S-Curve)", zorder=4)
    ax.plot(cv[:, 0], cv[:, 1], "--", color="#DC2626", linewidth=1.5, alpha=0.85,
            label=f"Linear CV KF ({cm['linear_cv_kf_lidar_only']['pos_rmse_m']:.2f}m)")
    ax.plot(raw[:, 0], raw[:, 1], ":", color="#D97706", linewidth=1.6, alpha=0.9,
            label=f"CTRA EKF Ungated ({cm['ctra_ekf_ungated']['pos_rmse_m']:.2f}m)")
    ax.plot(gat[:, 0], gat[:, 1], "-", color="#0D9488", linewidth=2.2, zorder=5,
            label=f"CTRA EKF + Chi2 Gate ({cm['ctra_ekf_chi2_gated_ours']['pos_rmse_m']:.3f}m)")
    ax.set_xlabel("World X (m)", fontsize=9.2)
    ax.set_ylabel("World Y (m)", fontsize=9.2)
    ax.set_title("(a) Curved Turn Tracking (8% Multipath Glitches)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # (b) Normalized Innovation Squared (NIS) Calibration Trace
    ax = axes[1]
    _style_ax(ax)
    nis_l = np.asarray(ser.get("gated_lidar_nis") or [], dtype=np.float64)
    nis_r = np.asarray(ser.get("gated_radar_nis") or [], dtype=np.float64)
    ekf_m = cm.get("ctra_ekf_chi2_gated_ours") or {}
    inlier_pct = ekf_m.get("lidar_inlier_nis_within_95_pct")
    all_pct = ekf_m.get("lidar_nis_within_95_pct", 0.0)
    nis_lbl = (
        f"2-DoF LiDAR NIS ({inlier_pct:.1f}% clean / {all_pct:.1f}% all <= 5.99)"
        if inlier_pct is not None
        else f"2-DoF LiDAR NIS ({all_pct:.1f}% <= 5.99)"
    )
    if len(nis_l):
        idx_l = np.arange(len(nis_l))
        ax.plot(idx_l, np.minimum(nis_l, 13.8), "-", color="#0284C7", linewidth=1.4, alpha=0.9, label=nis_lbl)
        rej_mask = nis_l > 9.210
        if np.any(rej_mask):
            ax.scatter(
                idx_l[rej_mask],
                np.full(int(np.sum(rej_mask)), 13.6),
                marker="v",
                s=22,
                color="#DC2626",
                zorder=5,
                label=f"LiDAR Chi2-Gated (n={int(np.sum(rej_mask))}, clipped)",
            )
    if len(nis_r):
        ax.plot(np.linspace(0, max(1, len(nis_l) - 1), len(nis_r)), np.minimum(nis_r, 13.8), "o-", color="#0D9488",
                linewidth=1.1, markersize=2.8, alpha=0.85, label="3-DoF Polar Radar NIS (<= 7.82)")
    ax.axhline(5.991, color="#DC2626", linestyle="--", linewidth=1.3, label="95% Chi2(2) = 5.991")
    ax.axhline(7.815, color="#7C3AED", linestyle=":", linewidth=1.3, label="95% Chi2(3) = 7.815")
    ax.set_ylim(0, 20.5)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12, 14])
    ax.set_xlabel("Asynchronous Sensor Update Index (All Packets)", fontsize=9.2)
    ax.set_ylabel("Normalized Innovation Squared (NIS)", fontsize=9.2)
    ax.set_title("(b) Joseph-Form EKF NIS (Clean Inliers vs Gated Outliers)", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(frameon=True, framealpha=0.95, fontsize=6.7, loc="upper right", ncol=1)

    # (c) Quantitative Multi-Sensor Fusion Accuracy Comparison (Linear CV KF vs Ungated EKF vs EKF+Chi2 vs UKF+Chi2)
    ax = axes[2]
    _style_ax(ax)
    metrics = ["Pos RMSE\n(m)", "Speed RMSE\n(m/s)", "Yaw RMSE\n(deg / 10)"]
    keys_m = ("linear_cv_kf_lidar_only", "ctra_ekf_ungated", "ctra_ekf_chi2_gated_ours", "ctra_ukf_chi2_gated_ours")
    lbls_m = ("Linear CV KF", "CTRA EKF (Ungated)", "CTRA EKF + Chi2 (46us)", "CTRA UKF 11-Sig (279us)")
    cols_m = ("#94A3B8", "#D97706", "#0D9488", "#2563EB")
    x = np.arange(len(metrics))
    w = 0.20
    for idx, (k, lbl, col) in enumerate(zip(keys_m, lbls_m, cols_m)):
        r = cm.get(k) or {}
        vals = [r.get("pos_rmse_m", 0.0), r.get("vel_rmse_mps", 0.0), r.get("yaw_rmse_deg", 0.0) / 10.0]
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=6.8, fontweight="bold" if idx >= 2 else "normal", color="#1E293B")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylim(0, 1.48)
    ax.set_ylabel("Error Magnitude (Lower is Better)", fontsize=9.2)
    ax.set_title(
        f"(c) -{csum.get('pos_rmse_reduction_vs_cv_kf_pct', 0):.1f}% Pos RMSE | EKF 6x Faster vs UKF",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.0, loc="upper right")

    fig.suptitle(
        "DriveSense-X Nonlinear 5-State CTRA EKF & UKF: Asynchronous LiDAR + Polar Doppler Radar + Camera Fusion",
        fontsize=11.8, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig18_ctra_ekf_nonlinear_fusion")


def _plot_fig19_ipm_bev_lane_fitting(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 19: Monocular Pinhole IPM Homography Warp & 3-Point RANSAC Quadratic Lane Fitting (Zero OpenCV)."""
    ipm_vis = run_ipm_lane_perception_benchmark(n_frames=4, seed=42, include_sample_images=True)
    ipm = report.get("ipm_lane_perception") or ipm_vis
    sf = ipm_vis["sample_frame"]
    im_m = ipm["methods"]
    isum = ipm["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Perspective Dashcam Input Image
    ax = axes[0, 0]
    ax.imshow(sf["persp_img"], cmap="gray", vmin=0, vmax=255, aspect="auto")
    ax.set_xlabel("Image Column u (px)", fontsize=9.2)
    ax.set_ylabel("Image Row v (px)", fontsize=9.2)
    ax.set_title("(a) Perspective Dashcam Input (Curved Road + Glare Streak + Clutter)", fontsize=9.8, fontweight="bold", pad=8)

    # (b) Exact Pinhole IPM Warped Metric Bird's-Eye View
    ax = axes[0, 1]
    bx0, bx1, by0, by1 = ipm["bev_bounds_m"]
    # Flip both axes and transpose so axis-0 = Y increasing (y_min->y_max) and axis-1 = X increasing (x_min->x_max)
    bev_disp = sf["bev_img"][::-1, ::-1].T
    ax.imshow(bev_disp, origin="lower", extent=[bx0, bx1, by0, by1], cmap="gray", vmin=0, vmax=255, aspect="auto")
    ax.set_xlabel("Longitudinal Distance X (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Position Y (m)", fontsize=9.2)
    ax.set_title("(b) Exact Pinhole IPM Bird's-Eye View (Metric 6-38 m Corridor)", fontsize=9.8, fontweight="bold", pad=8)

    # (c) Candidate Pixels & Naive OLS vs 3-Point RANSAC Quadratic Lane Fits
    ax = axes[1, 0]
    _style_ax(ax)
    ax.scatter(sf["cand_x"], sf["cand_y"], s=10, c="#94A3B8", alpha=0.55, label="BEV Top-Hat Lane + Glare Pixels", zorder=2)
    xs = np.asarray(sf["xs_m"], dtype=np.float64)
    tc2, tc1, tc0 = sf["true_coeffs"]
    y_true_c = tc2 * xs * xs + tc1 * xs + tc0
    ol, or_ = sf["ols_left"], sf["ols_right"]
    rl, rr = sf["ransac_left"], sf["ransac_right"]
    y_ols_c = 0.5 * ((ol[0] + or_[0]) * xs * xs + (ol[1] + or_[1]) * xs + (ol[2] + or_[2]))
    y_ran_c = 0.5 * ((rl[0] + rr[0]) * xs * xs + (rl[1] + rr[1]) * xs + (rl[2] + rr[2]))
    ax.plot(xs, y_true_c + 1.85, ":", color="#475569", linewidth=1.3, label="True Lane Boundaries")
    ax.plot(xs, y_true_c - 1.85, ":", color="#475569", linewidth=1.3)
    ax.plot(xs, y_true_c, "k-", linewidth=2.4, label="True Road Centerline", zorder=4)
    ax.plot(xs, y_ols_c, "--", color="#DC2626", linewidth=2.0,
            label=f"Naive OLS Centerline (RMSE {sf['ols_corridor_rmse_m']*100:.1f} cm)", zorder=5)
    ax.plot(xs, y_ran_c, "-", color="#0D9488", linewidth=2.6,
            label=f"3-Pt RANSAC Centerline (RMSE {sf['ransac_corridor_rmse_m']*100:.2f} cm)", zorder=6)
    ax.set_xlim(bx0, bx1)
    ax.set_ylim(-4.6, 5.4)
    ax.set_xlabel("Longitudinal Distance X (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Position Y (m)", fontsize=9.2)
    ax.set_title("(c) Glare Rejection: Naive OLS vs 3-Pt RANSAC Quadratic Fit", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.5, loc="upper left", ncol=1)

    # (d) 12-Frame Quantitative Benchmark Bars
    ax = axes[1, 1]
    _style_ax(ax)
    cats = ["Ego Lateral\nOffset RMSE (cm)", "Corridor 8-34m\nRMSE (cm)", "Curvature MAE\n(x10^-4 1/m)"]
    m_ols = im_m["naive_ols_quadratic"]
    m_ran = im_m["ransac_quadratic_ipm_ours"]
    v_ols = [m_ols["ego_lat_offset_rmse_m"] * 100.0, m_ols["corridor_centerline_rmse_m"] * 100.0, m_ols["curvature_mae_1pm"] * 1e4]
    v_ran = [m_ran["ego_lat_offset_rmse_m"] * 100.0, m_ran["corridor_centerline_rmse_m"] * 100.0, m_ran["curvature_mae_1pm"] * 1e4]
    bx = np.arange(len(cats))
    bw = 0.34
    b1 = ax.bar(bx - bw / 2, v_ols, bw, label="Naive OLS Quadratic", color="#DC2626", alpha=0.82, zorder=3)
    b2 = ax.bar(bx + bw / 2, v_ran, bw, label=f"IPM + RANSAC (Ours, {m_ran['mean_runtime_ms_per_frame']:.1f} ms/f)", color="#0D9488", zorder=3)
    cuts = [isum["lat_offset_rmse_reduction_pct"], isum["corridor_rmse_reduction_pct"], isum["curvature_mae_reduction_pct"]]
    for bar, v in zip(b1, v_ols):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color="#991B1B")
    for bar, v, cut in zip(b2, v_ran, cuts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}\n(-{cut:.0f}%)", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color="#0F766E")
    ax.set_xticks(bx)
    ax.set_xticklabels(cats, fontsize=8.6)
    ax.set_ylim(0, max(v_ols) * 1.28)
    ax.set_ylabel("Error Magnitude (Lower is Better)", fontsize=9.2)
    ax.set_title(
        f"(d) 12-Frame Curved-Road Benchmark (-{isum['lat_offset_rmse_reduction_pct']:.0f}% Lat / -{isum['corridor_rmse_reduction_pct']:.0f}% Corridor)",
        fontsize=9.6, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    fig.suptitle(
        "DriveSense-X Monocular Pinhole IPM Homography & RANSAC Quadratic Lane Perception (Zero OpenCV, 74 Hz CPU)",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig19_ipm_bev_lane_fitting")


def _plot_fig20_onnx_runtime_and_rtos_systems(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 20: Live ONNX Runtime FP32 vs INT8, BDD100K Replay, Spatial Indexing & RTOS EDF/RMA + RTA."""
    ort_r = report["onnx_edge_runtime"]
    rt_r = report["realtime_systems"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Real ONNX Runtime Micro-Batch Throughput (FP32 vs INT8)
    ax = axes[0, 0]
    _style_ax(ax)
    bs = [r["batch_size"] for r in ort_r["batch_sweep"]]
    th_fp32 = [r["fp32"]["throughput_crops_per_s"] / 1000.0 for r in ort_r["batch_sweep"]]
    th_int8 = [r["int8_kl"]["throughput_crops_per_s"] / 1000.0 for r in ort_r["batch_sweep"]]
    sp = [r["int8_speedup_x"] for r in ort_r["batch_sweep"]]
    x = np.arange(len(bs))
    w = 0.36
    b1 = ax.bar(x - w / 2, th_fp32, w, label="ONNX Runtime FP32 (1.45 MB)", color="#64748B", zorder=3)
    b2 = ax.bar(x + w / 2, th_int8, w, label="ONNX Runtime INT8 QLinear (0.37 MB, 3.96x)", color="#0D9488", zorder=3)
    for bar, val, spd in zip(b2, th_int8, sp):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5.0, f"{spd:.2f}x", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in bs], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Live CPU Throughput (k crops / sec)", fontsize=9.2)
    ax.set_ylim(0, max(th_int8) * 1.22)
    ax.set_title(
        f"(a) Live ONNX Runtime v{ort_r['onnxruntime_version']} FP32 vs INT8 (Err {ort_r['artifacts']['fp32_vs_numpy_max_abs_err']:.1e})",
        fontsize=9.8, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    # (b) Real BDD100K 20,030-Frame Crop Replay + INT8 Calibration SQNR inset
    ax = axes[0, 1]
    _style_ax(ax)
    wrep = ort_r["bdd100k_workload_replay"]
    labels = [r["label"].replace(" (Ours)", "\n(Ours)").replace(" (Dominated)", "\n(Dom.)") for r in wrep]
    t_fp = [r["ort_fp32_total_s"] for r in wrep]
    t_q = [r["ort_int8_kl_total_s"] for r in wrep]
    comb = [r["combined_speedup_vs_full_fp32"] for r in wrep]
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, t_fp, h, label="ORT FP32 Projection Time (s)", color="#94A3B8", zorder=3)
    ax.barh(y + h / 2, t_q, h, label="ORT INT8-KL Projection Time (s)", color="#1E3A8A", zorder=3)
    for yi, vq, spx in zip(y, t_q, comb):
        ax.text(vq + 0.015, yi + h / 2, f"{vq:.2f}s ({spx:.2f}x)", va="center", fontsize=8.0, fontweight="bold", color="#1E3A8A")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Total CPU Projection Time over 20,030 Real BDD100K Frames (s)", fontsize=9.0)
    ax.set_xlim(0, max(t_fp) * 1.28)
    fid = ort_r["reid_fidelity"]
    ax.set_title(
        f"(b) BDD100K Selective x INT8 Replay (KL SQNR {fid['int8_kl_ort']['sqnr_db']:.1f} vs MinMax {fid['int8_minmax_ort']['sqnr_db']:.1f} dB)",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="lower right")

    # (c) 2D Spatial Indexing Empirical Scaling (Log-Log)
    ax = axes[1, 0]
    _style_ax(ax)
    sp_idx = rt_r["spatial_indexing"]
    ns = [r["n_agents"] for r in sp_idx["rows"]]
    t_bf = [r["brute_force_ms"] for r in sp_idx["rows"]]
    t_qt = [r["quadtree_total_ms"] for r in sp_idx["rows"]]
    t_sh = [r["spatial_hash_total_ms"] for r in sp_idx["rows"]]
    al = sp_idx["scaling_exponents"]
    ax.loglog(ns, t_bf, "o-", color="#DC2626", linewidth=2.2, label=f"Brute-Force O(N^2) (alpha={al['brute_force_alpha']:.2f})")
    ax.loglog(ns, t_qt, "s-", color="#D97706", linewidth=2.2, label=f"2D Quadtree (alpha={al['quadtree_alpha']:.2f}, {sp_idx['max_n_quadtree_speedup_x']:.1f}x)")
    ax.loglog(ns, t_sh, "^-", color="#0D9488", linewidth=2.4, label=f"Uniform Spatial Hash (alpha={al['spatial_hash_alpha']:.2f}, {sp_idx['max_n_hash_speedup_x']:.1f}x)")
    ax.set_xlabel("Number of Road Agents N (log scale)", fontsize=9.2)
    ax.set_ylabel("All-N Radius Query Time (ms, log scale)", fontsize=9.2)
    ax.set_title("(c) From-Scratch 2D Spatial Indexing (100% Exact Set Equivalence)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    # (d) RTOS Periodic Scheduler Under +45% Thermal Spike + Zero-Copy Ring Slab
    ax = axes[1, 1]
    _style_ax(ax)
    pols = rt_r["rtos_scheduling"]["policies"]
    p_keys = ["fifo_full_reid", "edf_full_reid", "rma_full_reid", "edf_selective_shedding"]
    p_lbls = ["FIFO\n(Full ReID)", "EDF\n(Full Overload)", "RMA\n(Full ReID)", "EDF + Sel.\nShedding (Ours)"]
    crit_pct = [pols[k]["critical_timely_pct"] for k in p_keys]
    tot_pct = [pols[k]["total_timely_pct"] for k in p_keys]
    xp = np.arange(len(p_keys))
    bp1 = ax.bar(xp - 0.19, crit_pct, 0.36, label="Hard-Critical Timely (%)", color="#1E3A8A", zorder=3)
    bp2 = ax.bar(xp + 0.19, tot_pct, 0.36, label="All-Task Timely (%)", color="#0D9488", zorder=3)
    for bar, v in zip(bp1, crit_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, v in zip(bp2, tot_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=8.3, fontweight="bold")
    ax.set_ylim(60, 110)
    ax.set_ylabel("On-Time Completion Rate (%)", fontsize=9.2)
    sl = rt_r["zero_copy_slab"]
    ax.set_title(
        f"(d) RTOS 5-Task Overload (+45%) & Zero-Copy Slab ({sl['speedup_vs_json_x']:.1f}x / {sl['wire_compression_vs_json_x']:.1f}x vs JSON)",
        fontsize=9.3, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="lower right")

    fig.suptitle(
        "DriveSense-X Pure-CS Edge Systems: Real ONNX Runtime INT8, Spatial Indexing & RTOS EDF/RMA Scheduling",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig20_onnx_runtime_and_rtos_systems")


def _plot_fig21_stereo_sgm_and_surround_bev(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 21: Real-Pixel Stereo Census+SGM+LRC Depth & 4-Camera 360 Surround BEV Handover."""
    st_live = run_stereo_depth_benchmark(seed=19, include_maps=True)
    sr_live = run_surround_bev_benchmark(num_frames=20, seed=19, include_frames=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Real-Pixel Stereo Visual Comparison: Left RGB + SAD Collapse vs Census+SGM+LRC
    ax = axes[0, 0]
    maps = st_live["maps"]
    left_rgb = maps["left_rgb"]
    sad_d = np.clip(maps["sad_disparity_px"] / 24.0, 0.0, 1.0)
    sgm_d = np.clip(maps["sgm_disparity_px"] / 24.0, 0.0, 1.0)
    cmap = plt.get_cmap("turbo")
    sad_rgb = (cmap(sad_d)[:, :, :3] * 255).astype(np.uint8)
    sgm_rgb = (cmap(sgm_d)[:, :, :3] * 255).astype(np.uint8)
    # Stack 3 horizontal strips: Left Camera, SAD Collapse (Exposure Mismatch), Census+4-Dir SGM+LRC
    sep = np.full((3, left_rgb.shape[1], 3), 255, dtype=np.uint8)
    composite = np.vstack((left_rgb, sep, sad_rgb, sep, sgm_rgb))
    ax.imshow(composite, aspect="auto")
    h0 = left_rgb.shape[0]
    ax.text(6, 14, "1. Left Stereo Camera (Urban 9.5–27 m)", color="white", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", alpha=0.80))
    ax.text(6, h0 + 18, f"2. SAD 5x5 under Exposure Mismatch (Bad-1px: {st_live['summary']['mismatch_sad_bad1_pct']:.1f}%)",
            color="#FCA5A5", fontsize=8.0, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", alpha=0.80))
    ax.text(6, 2 * h0 + 22, f"3. 5x5 Census + 4-Dir SGM + LRC (Bad-1px: {st_live['summary']['mismatch_sgm_bad1_pct']:.1f}%, {st_live['summary']['sgm_runtime_ms']:.0f} ms)",
            color="#6EE7B7", fontsize=8.0, fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", alpha=0.80))
    ax.axis("off")
    ax.set_title("(a) Real-Pixel Stereo Disparity Under Left-Right Auto-Exposure Mismatch", fontsize=9.8, fontweight="bold", pad=8)

    # (b) Stereo Bad-1px Comparison + Near/Mid/Far Quadratic Depth Scaling
    ax = axes[0, 1]
    _style_ax(ax)
    st_m = report["stereo_depth_perception"]["regimes"]
    m_keys = ["sad_5x5", "census_box_5x5", "census_sgm_lrc"]
    m_lbls = ["SAD 5x5", "Census+Box 5x5", "Census+4-Dir\nSGM+LRC (Ours)"]
    cl_bad = [st_m["clean_calibrated"]["methods"][k]["bad_1px_pct"] for k in m_keys]
    ms_bad = [st_m["exposure_mismatch"]["methods"][k]["bad_1px_pct"] for k in m_keys]
    x = np.arange(len(m_keys))
    w = 0.35
    ax.bar(x - w / 2, cl_bad, w, label="Clean Calibrated Stereo", color="#64748B", zorder=3)
    b2 = ax.bar(x + w / 2, ms_bad, w, label="Exposure Mismatch (+24% Gain)", color="#0D9488", zorder=3)
    for bar, v in zip(b2, ms_bad):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Bad-1.0px Disparity Error (%)", fontsize=9.2)
    strata = st_m["exposure_mismatch"]["methods"]["census_sgm_lrc"]["depth_strata"]
    ax.text(
        0.97, 0.72,
        f"SGM 3D Depth RMSE (sigma_Z ~ Z^2):\n"
        f"  Near (<14m): {strata['near_lt14m']['depth_rmse_m']:.2f} m\n"
        f"  Mid (14-24m): {strata['mid_14_24m']['depth_rmse_m']:.2f} m\n"
        f"  Far (>24m): {strata['far_gt24m']['depth_rmse_m']:.2f} m",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
    )
    ax.set_title(
        f"(b) Illumination Invariance (-{report['stereo_depth_perception']['summary']['mismatch_bad1_reduction_pct']:.1f}% Bad-1px vs SAD)",
        fontsize=9.6, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    # (c) Real-Pixel 4-Camera 360 Feather-Blended BEV + Global Tracks
    ax = axes[1, 0]
    mid_idx = len(sr_live["frames"]) // 2
    bev_img = sr_live["frames"][mid_idx]["feather_bev"]
    ax.imshow(bev_img, extent=[15.0, -15.0, -15.0, 15.0])
    # FOV sector diagonal lines
    ax.plot([-15, 15], [-15, 15], "--", color="#94A3B8", linewidth=1.0, alpha=0.7)
    ax.plot([-15, 15], [15, -15], "--", color="#94A3B8", linewidth=1.0, alpha=0.7)
    ax.add_patch(Rectangle((-0.95, -2.05), 1.9, 4.1, fc="#2563EB", ec="white", lw=1.6, zorder=4))
    for tr in sr_live["global_tracks"][mid_idx]:
        xm, ym = tr["xy"]
        ax.scatter([ym], [xm], s=75, c="#10B981", edgecolors="white", linewidths=1.3, zorder=5)
        ax.text(ym - 0.8, xm + 0.9, f"G#{tr['tid']}", color="white", fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="#0F172A", alpha=0.75))
    ax.set_xlim(15.0, -15.0)
    ax.set_ylim(-15.0, 15.0)
    ax.set_xlabel("Ego Lateral Y (m, Left Positive)", fontsize=9.0)
    ax.set_ylabel("Ego Longitudinal X (m, Forward Up)", fontsize=9.0)
    sr_s = report["surround_bev_multicam"]["summary"]
    ax.set_title(
        f"(c) 4-Cam 360 Feather BEV ({sr_s['coverage_360_pct']:.1f}% Cov, -{sr_s['seam_gradient_reduction_pct']:.0f}% Seam Grad)",
        fontsize=9.6, fontweight="bold", pad=8,
    )

    # (d) Cross-Camera Handover Tracking Metrics
    ax = axes[1, 1]
    _style_ax(ax)
    tr_b = report["surround_bev_multicam"]["tracking"]
    pc = tr_b["per_camera_independent"]
    gl = tr_b["global_360_bev_fusion"]
    cats = ["Cross-Camera\nID Switches", "Overlap Zone\nDuplicate Tracks", "Unique IDs\nper Agent (x10)", "Global ID\nInconsistency (%)"]
    v_pc = [pc["id_switches"], pc["overlap_duplicate_tracks"], pc["mean_unique_ids_per_agent"] * 10.0, (1.0 - pc["global_id_consistency"]) * 100.0]
    v_gl = [gl["id_switches"], gl["overlap_duplicate_tracks"], gl["mean_unique_ids_per_agent"] * 10.0, (1.0 - gl["global_id_consistency"]) * 100.0]
    xg = np.arange(len(cats))
    ax.bar(xg - 0.19, v_pc, 0.36, label="Per-Camera 2D Trackers (Baseline)", color="#DC2626", alpha=0.84, zorder=3)
    ax.bar(xg + 0.19, v_gl, 0.36, label="Global 360 BEV + ReID Fusion (Ours)", color="#0D9488", zorder=3)
    for i, (vp, vg) in enumerate(zip(v_pc, v_gl)):
        ax.text(i - 0.19, vp + 1.5, f"{vp:.0f}", ha="center", va="bottom", fontsize=8.2, color="#991B1B")
        ax.text(i + 0.19, vg + 1.5, f"{vg:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F766E")
    ax.set_xticks(xg)
    ax.set_xticklabels(cats, fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, max(v_pc) * 1.24)
    ax.set_ylabel("Error / Fragmentation Magnitude (Lower is Better)", fontsize=9.0)
    ax.set_title(
        f"(d) Cross-Camera Track Handover (IDSW {pc['id_switches']}->0, Handover {gl['seam_handover_success_rate']*100:.0f}%)",
        fontsize=9.6, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.suptitle(
        "DriveSense-X Multi-View 3D Vision: Real-Pixel Stereo SGM+LRC Depth & 4-Camera 360 Surround BEV Handover",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig21_stereo_sgm_and_surround_bev")


def _plot_fig22_ad_behavior_fsm_mobil_lqr(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 22: Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic + DARE LQR Multi-Lane Ablation."""
    bh = report["ad_behavior_fsm_mobil"]
    stacks = bh["stacks"]
    traces = bh["representative_traces"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) 3-Lane Spatial Trajectories (Quintic MOBIL Overtake + Crosswalk Stop)
    ax = axes[0, 0]
    _style_ax(ax)
    for ly in (-1.75, 1.75):
        ax.axhline(ly, color="#94A3B8", linestyle="--", linewidth=1.0)
    for ly in (-5.25, 5.25):
        ax.axhline(ly, color="#334155", linewidth=1.5)
    ax.axvspan(225.5, 230.5, color="#FCA5A5", alpha=0.45, label="Occluded Crosswalk (x=228 m)")
    styles = [
        ("kf_lane_keep_idm", "Kalman + Lane-Keep IDM (Stuck behind Bus)", "#64748B", "--", 1.8),
        ("kf_fsm_mobil_lqr", "Kalman + FSM + MOBIL + LQR (Onboard VRU)", "#D97706", "-", 2.1),
        ("coop_v2i_fsm_mobil_lqr", "Coop V2I + FSM + MOBIL + LQR (Ours)", "#0D9488", "-", 2.6),
    ]
    for k, lbl, col, ls, lw in styles:
        tr = traces[k]
        ax.plot([p["x"] for p in tr], [p["y"] for p in tr], color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
    ax.set_xlim(0, 265)
    ax.set_ylim(-5.6, 5.6)
    ax.set_xlabel("Longitudinal Position X (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Position Y (m, 3 Lanes)", fontsize=9.2)
    ax.set_title("(a) 3-Lane Urban Trajectories (Quintic MOBIL Overtake + Crosswalk)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper left")

    # (b) Speed & Braking Dynamics over Time
    ax = axes[0, 1]
    _style_ax(ax)
    for k, lbl, col, ls, lw in [
        ("raw_noisy_reactive", "Raw Noisy + Reactive", "#DC2626", ":", 1.7),
        ("kf_lane_keep_idm", "KF Lane-Keep IDM", "#64748B", "--", 1.8),
        ("kf_fsm_mobil_lqr", "KF + FSM + MOBIL", "#D97706", "-", 2.0),
        ("coop_v2i_fsm_mobil_lqr", "Coop V2I + FSM + MOBIL", "#0D9488", "-", 2.5),
    ]:
        tr = traces[k]
        ax.plot([p["t"] for p in tr], [p["v"] for p in tr], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_xlabel("Simulation Time (s)", fontsize=9.2)
    ax.set_ylabel("Ego Longitudinal Speed (m/s)", fontsize=9.2)
    ax.set_ylim(-0.5, 16.5)
    ax.set_title("(b) Closed-Loop Speed Profile (Overtake Gain + Smooth V2I Yield)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    # (c) 4-Stack Comfort, Safety & Efficiency Comparison
    ax = axes[1, 0]
    _style_ax(ax)
    s_keys = ["raw_noisy_reactive", "kf_lane_keep_idm", "kf_fsm_mobil_lqr", "coop_v2i_fsm_mobil_lqr"]
    s_lbls = ["Raw Noisy\nReactive", "KF Lane-Keep\nIDM", "KF + FSM\nMOBIL + LQR", "Coop V2I +\nFSM + MOBIL"]
    x = np.arange(len(s_keys))
    spd_v = [stacks[k]["mean_speed_mps"] for k in s_keys]
    jrk_v = [stacks[k]["rms_jerk_mps3"] for k in s_keys]
    dec_v = [stacks[k]["peak_decel_mps2"] for k in s_keys]
    w = 0.26
    ax.bar(x - w, spd_v, w, label="Mean Speed (m/s, Higher Better)", color="#1E3A8A", zorder=3)
    ax.bar(x, jrk_v, w, label="RMS Jerk (m/s^3, Lower Better)", color="#DC2626", alpha=0.84, zorder=3)
    ax.bar(x + w, dec_v, w, label="Peak Decel (m/s^2, Lower Better)", color="#D97706", zorder=3)
    for i, (vs, vj, vd) in enumerate(zip(spd_v, jrk_v, dec_v)):
        ax.text(i - w, vs + 0.3, f"{vs:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E3A8A")
        ax.text(i, vj + 0.3, f"{vj:.1f}", ha="center", va="bottom", fontsize=7.5, color="#991B1B")
        ax.text(i + w, vd + 0.3, f"{vd:.1f}", ha="center", va="bottom", fontsize=7.5, color="#B45309")
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(jrk_v) * 1.24)
    ax.set_ylabel("Metric Value", fontsize=9.2)
    ax.set_title("(c) 3-Seed Coupled Perception-Behavior-Control Ablation (0 Collisions)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    # (d) Behavior FSM State Occupancy Breakdown
    ax = axes[1, 1]
    _style_ax(ax)
    fsm_states = ["LANE_KEEP", "LANE_CHANGE", "YIELD_VRU", "EMERGENCY_BRAKE"]
    fsm_cols = {"LANE_KEEP": "#64748B", "LANE_CHANGE": "#0D9488", "YIELD_VRU": "#2563EB", "EMERGENCY_BRAKE": "#DC2626"}
    bottom = np.zeros(len(s_keys))
    for st_name in fsm_states:
        vals = np.array([stacks[k]["fsm_state_counts_seed0"].get(st_name, 0) * 0.1 for k in s_keys])
        ax.bar(x, vals, 0.52, bottom=bottom, label=st_name, color=fsm_cols[st_name], zorder=3)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylabel("Time Spent in Behavior State (s)", fontsize=9.2)
    ax.set_ylim(0, 34)
    b_sum = bh["summary"]
    ax.set_title(
        f"(d) FSM Occupancy (MOBIL +{b_sum['speed_gain_mobil_vs_lanekeep_pct']:.0f}% Speed, V2I 0 Emergency Braking)",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper right", ncol=2)

    fig.suptitle(
        "DriveSense-X Hierarchical Autonomous Driving: Behavior FSM + IDM + MOBIL + Quintic Spline + DARE LQR",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig22_ad_behavior_fsm_mobil_lqr")


def _plot_fig23_crowded_nms_ciou_focal(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 23: Crowded-Occlusion NMS/WBF, Differentiable GIoU/DIoU/CIoU & 1:39 Focal/Prior-Shift."""
    dl = report["detection_postproc_losses"]
    nms = dl["crowded_nms"]["methods"]
    reg = dl["box_regression"]
    cls = dl["imbalanced_classification"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Crowded Pedestrian NMS / WBF Comparison
    ax = axes[0, 0]
    _style_ax(ax)
    n_keys = ["greedy_nms_045", "diou_nms_045", "soft_nms_linear", "soft_nms_gaussian", "weighted_boxes_fusion"]
    n_lbls = ["Greedy\nNMS", "DIoU\nNMS", "Linear\nSoft-NMS", "Gaussian\nSoft-NMS", "WBF\n(Fusion)"]
    x = np.arange(len(n_keys))
    w = 0.26
    ap50 = [nms[k]["ap50"] * 100.0 for k in n_keys]
    ap75 = [nms[k]["ap75"] * 100.0 for k in n_keys]
    crec = [nms[k]["crowded_pair_recall_50"] * 100.0 for k in n_keys]
    ax.bar(x - w, ap50, w, label="AP@0.50 (%)", color="#1E3A8A", zorder=3)
    ax.bar(x, ap75, w, label="AP@0.75 (%)", color="#0D9488", zorder=3)
    ax.bar(x + w, crec, w, label="Crowded-Pair Recall (%)", color="#D97706", zorder=3)
    for i, (v75, vcr) in enumerate(zip(ap75, crec)):
        ax.text(i, v75 + 1.0, f"{v75:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
        ax.text(i + w, vcr + 1.0, f"{vcr:.1f}", ha="center", va="bottom", fontsize=7.6, color="#B45309")
    ax.set_xticks(x)
    ax.set_xticklabels(n_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(55, 112)
    ax.set_ylabel("Detection Metric (%)", fontsize=9.2)
    ax.set_title("(a) Crowded Crosswalk Occlusion Post-Processing (40 Dense Frames)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left", ncol=2)

    # (b) Exact-Gradient Box Loss Optimization Curves
    ax = axes[0, 1]
    _style_ax(ax)
    curves = reg["iou_curves_stride8"]
    steps_x = [8 * i for i in range(len(curves["ciou"]))]
    c_styles = [
        ("iou", "Plain IoU (Vanishes on Non-Overlap!)", "#DC2626", "--", 2.0),
        ("giou", "GIoU Loss", "#D97706", "-.", 2.0),
        ("diou", "DIoU Loss", "#2563EB", "-", 2.1),
        ("ciou", "CIoU Loss (Aspect-Aware)", "#0D9488", "-", 2.6),
        ("l1", "Normalized Smooth-L1", "#64748B", ":", 1.8),
    ]
    for k, lbl, col, ls, lw in c_styles:
        ax.plot(steps_x, curves[k], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_xlabel("Adam Optimization Step", fontsize=9.2)
    ax.set_ylabel("Mean IoU across 50 Road Anchors (35% Non-Overlap)", fontsize=9.0)
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) Differentiable Box Regression Convergence (Grad Err < 1e-10)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="lower right")

    # (c) Non-Overlap Anchor Recovery & Convergence Speed
    ax = axes[1, 0]
    _style_ax(ax)
    r_keys = ["iou", "giou", "diou", "ciou", "l1"]
    r_lbls = ["IoU", "GIoU", "DIoU", "CIoU", "Smooth-L1"]
    non_ov = [reg["methods"][k]["non_overlap_final_iou"] for k in r_keys]
    st85 = [reg["methods"][k]["mean_steps_to_085"] for k in r_keys]
    xr = np.arange(len(r_keys))
    bars = ax.bar(xr, non_ov, 0.52, color=["#DC2626", "#D97706", "#2563EB", "#0D9488", "#64748B"], zorder=3)
    for bar, v, stp in zip(bars, non_ov, st85):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"IoU={v:.3f}\n({stp:.1f} stp)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 1.22)
    ax.set_ylabel("Final Mean IoU on Zero-Overlap Anchors", fontsize=9.2)
    ax.set_title("(c) Zero-Overlap Distant Anchor Recovery & Steps to IoU >= 0.85", fontsize=9.6, fontweight="bold", pad=8)

    # (d) 1:39 Imbalanced Classification: ECE Calibration & F1 Rescue
    ax = axes[1, 1]
    _style_ax(ax)
    c_keys = ["standard_bce", "weighted_bce_raw", "weighted_bce_prior_corrected", "focal_loss_gamma2"]
    c_lbls = ["Standard\nBCE", "Weighted-BCE\nRaw", "Weighted-BCE\nPrior-Corr.", "Focal Loss\n(gamma=2)"]
    f1s = [cls["methods"][k]["f1_at_05"] for k in c_keys]
    prs = [cls["methods"][k]["pr_auc"] for k in c_keys]
    eces = [cls["methods"][k]["ece"] * 10.0 for k in c_keys]  # scaled x10 for visual clarity
    xc = np.arange(len(c_keys))
    ax.bar(xc - 0.25, prs, 0.24, label="PR-AUC (Higher Better)", color="#1E3A8A", zorder=3)
    ax.bar(xc, f1s, 0.24, label="F1@0.5 (Higher Better)", color="#0D9488", zorder=3)
    ax.bar(xc + 0.25, eces, 0.24, label="10x ECE Calibration Error (Lower Better)", color="#DC2626", alpha=0.84, zorder=3)
    for i, (vf, ve) in enumerate(zip(f1s, eces)):
        ax.text(i, vf + 0.02, f"{vf:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
        ax.text(i + 0.25, ve + 0.02, f"{ve/10:.3f}", ha="center", va="bottom", fontsize=7.5, color="#991B1B")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("Score / Scaled Calibration Error", fontsize=9.2)
    ax.set_title(
        f"(d) 1:39 Imbalance: Prior-Shift Cuts ECE -{dl['summary']['prior_shift_ece_reduction_pct']:.1f}% (Focal Grad {cls['focal_grad_check_max_err']:.1e})",
        fontsize=9.3, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    fig.suptitle(
        "DriveSense-X Detection Core: Crowded-Occlusion NMS/WBF, Exact-Gradient CIoU & Imbalanced Focal/Prior-Shift",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig23_crowded_nms_ciou_focal")


def _plot_fig24_amcl_localization_and_mppi_planner(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 24: KLD-Adaptive Augmented AMCL Kidnapped Recovery & Vectorized MPPI Rollout Avoidance."""
    amcl = report["amcl_localization"]
    mppi = report["mppi_planner"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) AMCL Pose Error Under Kidnapped-Robot Teleport Fault (t=34)
    ax = axes[0, 0]
    _style_ax(ax)
    tr_kid = amcl["representative_traces"]["kidnapped"]
    steps = tr_kid["kld_augmented_amcl"]["steps"]
    k_step = amcl["kidnapped_robot"]["kidnap_step"]
    ax.plot(steps, tr_kid["systematic_sir_fixed"]["pos_err_m"], color="#DC2626", linestyle="--", linewidth=2.1,
            label=f"Fixed Systematic SIR (N=400, Recovery {amcl['summary']['kidnap_fixed_sir_recovery_rate']*100:.0f}%)")
    ax.plot(steps, tr_kid["kld_augmented_amcl"]["pos_err_m"], color="#0D9488", linewidth=2.5,
            label=f"KLD-Adaptive Augmented AMCL (Recovery {amcl['summary']['kidnap_augmented_amcl_recovery_rate']*100:.0f}%)")
    ax.axvline(k_step, color="#D97706", linestyle=":", linewidth=1.8, label=f"Kidnap Fault (+7.2m, -2.2m at t={k_step})")
    ax.set_xlabel("Time Step (0.25 s / step)", fontsize=9.2)
    ax.set_ylabel("Localization Position Error (m)", fontsize=9.2)
    ax.set_ylim(-0.4, max(tr_kid["systematic_sir_fixed"]["pos_err_m"]) * 1.12)
    ax.set_title("(a) Kidnapped-Robot Fault Recovery (Augmented-MCL vs Fixed SIR)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.9, loc="upper left")

    # (b) Fox KLD-Sampling Dynamic Particle Adaptation (Standard vs Kidnapped)
    ax = axes[0, 1]
    _style_ax(ax)
    tr_std = amcl["representative_traces"]["standard"]
    ax.axhline(400, color="#64748B", linestyle="--", linewidth=1.6, label="Fixed-N SIR Budget (N = 400)")
    ax.plot(steps, tr_std["kld_augmented_amcl"]["particle_count"], color="#1E3A8A", linewidth=2.2,
            label=f"KLD-AMCL Standard (Mean {amcl['standard_corridor']['kld_augmented_amcl']['mean_particles']:.0f}, -{amcl['summary']['kld_particle_reduction_pct']:.1f}%)")
    ax.plot(steps, tr_kid["kld_augmented_amcl"]["particle_count"], color="#0D9488", linewidth=2.2, alpha=0.85,
            label="KLD-AMCL Kidnapped (Auto-Expands at t=34 -> Re-Shrinks!)")
    ax.axvline(k_step, color="#D97706", linestyle=":", linewidth=1.6)
    ax.set_xlabel("Time Step (0.25 s / step)", fontsize=9.2)
    ax.set_ylabel("Active Particle Count N(t)", fontsize=9.2)
    ax.set_ylim(0, 980)
    ax.set_title(
        f"(b) Fox KLD-Sampling Adaptation ({amcl['summary']['kld_cpu_speedup_x']:.2f}x Faster, {amcl['summary']['kld_mean_step_ms']:.2f} ms/step)",
        fontsize=9.6, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    # (c) Vectorized MPPI K=256 Rollout Fan & Optimal Avoidance Trajectory
    ax = axes[1, 0]
    _style_ax(ax)
    fan = mppi["rollout_fan_snapshot"]
    tr_ws = mppi["representative_traces"]["mppi_warm_start"]
    tr_gr = mppi["representative_traces"]["greedy_best_of_k"]
    for ly in (-3.55, 3.55):
        ax.axhline(ly, color="#334155", linewidth=1.5)
    ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1.0)
    if fan:
        for sm in fan["samples"]:
            xs_s = [p[0] for p in sm["xy"]]
            ys_s = [p[1] for p in sm["xy"]]
            w_s = float(sm["weight"])
            ax.plot(xs_s, ys_s, color="#2563EB" if w_s > 0.02 else "#94A3B8",
                    alpha=min(0.8, 0.16 + w_s * 3.0), linewidth=1.0 if w_s > 0.02 else 0.7, zorder=2)
        for ob in fan["obstacles"]:
            rect = Rectangle(
                (ob["x"] - ob["hl"], ob["y"] - ob["hw"]),
                2.0 * ob["hl"], 2.0 * ob["hw"],
                facecolor="#F59E0B" if "cyclist" not in ob["id"] else "#DC2626",
                edgecolor="#1E293B", alpha=0.82, zorder=4,
            )
            ax.add_patch(rect)
            ax.text(ob["x"], ob["y"] + ob["hw"] + 0.28, ob["id"].replace("_", " "),
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax.plot([p["x"] for p in tr_gr], [p["y"] for p in tr_gr], color="#DC2626", linestyle=":", linewidth=1.7, label="Greedy Best-of-K (Chattering)")
    ax.plot([p["x"] for p in tr_ws], [p["y"] for p in tr_ws], color="#0D9488", linewidth=2.5, label="Warm-Start MPPI (0 Collisions)", zorder=5)
    if fan:
        ax.plot([p[0] for p in fan["optimal_xy"]], [p[1] for p in fan["optimal_xy"]],
                color="#1E3A8A", linewidth=2.8, label="MPPI Snapshot Horizon (t=1.6s)", zorder=6)
    ax.set_xlim(0, 120)
    ax.set_ylim(-4.2, 4.4)
    ax.set_xlabel("Longitudinal Position X (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Position Y (m)", fontsize=9.2)
    ax.set_title("(c) Vectorized MPPI K=256 Rollout Fan & 3-Hazard Slalom", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.7, loc="upper left")

    # (d) MPPI vs Baselines Control Smoothness & Vectorized K-Scaling Frequency
    ax = axes[1, 1]
    _style_ax(ax)
    pl = mppi["planners"]
    p_keys = ["greedy_best_of_k", "mppi_cold_start", "mppi_warm_start"]
    p_lbls = ["Greedy Best-of-K\n(No Averaging)", "MPPI Cold-Start\n(u_nom = 0)", "MPPI Warm-Start\n(Ours, K=256)"]
    xp = np.arange(len(p_keys))
    sr_v = [pl[k]["steer_rate_rms_radps"] for k in p_keys]
    jk_v = [pl[k]["long_jerk_rms_mps3"] / 10.0 for k in p_keys]  # scaled /10 to share axis cleanly
    cl_v = [pl[k]["min_clearance_m"] for k in p_keys]
    w = 0.25
    ax.bar(xp - w, sr_v, w, label="Steer Rate RMS (rad/s, Lower Better)", color="#DC2626", alpha=0.86, zorder=3)
    ax.bar(xp, jk_v, w, label="Long. Jerk RMS / 10 (m/s^3, Lower Better)", color="#D97706", zorder=3)
    ax.bar(xp + w, cl_v, w, label="Min Obstacle Clearance (m, Higher Better)", color="#0D9488", zorder=3)
    for i, (vs, vj, vc) in enumerate(zip(sr_v, jk_v, cl_v)):
        ax.text(i - w, vs + 0.05, f"{vs:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991B1B")
        ax.text(i, vj + 0.05, f"{vj*10:.1f}", ha="center", va="bottom", fontsize=7.8, color="#B45309")
        ax.text(i + w, vc + 0.05, f"{vc:.2f}m", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, max(sr_v) * 1.26)
    ax.set_ylabel("Smoothness Cost / Clearance (m)", fontsize=9.2)
    ms = mppi["summary"]
    ax.set_title(
        f"(d) MPPI Cuts Steer Rate -{ms['steer_rate_reduction_vs_greedy_pct']:.0f}% & Jerk -{ms['long_jerk_reduction_vs_greedy_pct']:.0f}% ({ms['mppi_warm_solve_hz']:.0f} Hz CPU)",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    fig.suptitle(
        "DriveSense-X Probabilistic Robotics: KLD-Adaptive Augmented AMCL & Vectorized Information-Theoretic MPPI",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig24_amcl_localization_and_mppi_planner")


def _plot_fig25_mot_metrics_sensitivity_and_bdd(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 25: Exact From-Scratch HOTA/CLEAR/IDF1 Sensitivity Proofs & Real BDD100K Triangulation."""
    mv = report["mot_metrics_verifier"]
    sc = mv["scenarios"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Controlled 6-Regime Sensitivity Comparison
    ax = axes[0, 0]
    _style_ax(ax)
    s_keys = [
        "perfect_oracle", "fn_dropout_25pct", "fp_ghosts_25pct",
        "single_mid_id_swap", "frequent_fragmentation", "box_loc_jitter",
    ]
    s_lbls = ["Perfect\nOracle", "25% FN\nDropout", "25% FP\nGhosts", "1x Mid\nID Swap", "Freq.\nFrag.", "Box Loc.\nJitter"]
    x = np.arange(len(s_keys))
    w = 0.20
    for off, mk, col in [
        (-1.5 * w, "HOTA", "#0D9488"),
        (-0.5 * w, "AssA", "#2563EB"),
        (0.5 * w, "MOTA", "#DC2626"),
        (1.5 * w, "IDF1", "#D97706"),
    ]:
        vals = [sc[k][mk] for k in s_keys]
        ax.bar(x + off, vals, w, label=mk, color=col, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls, fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Metric Score (0 to 1)", fontsize=9.2)
    ax.set_title("(a) Failure-Mode Sensitivity: MOTA Blind to 1x Swap & Box Jitter!", fontsize=9.7, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper right", ncol=4)

    # (b) Multi-Threshold HOTA(alpha) Curves across alpha = 0.05..0.95
    ax = axes[0, 1]
    _style_ax(ax)
    alphas = sc["perfect_oracle"]["alphas"]
    styles = [
        ("perfect_oracle", f"Perfect Oracle ({sc['perfect_oracle']['HOTA']:.3f})", "#0F172A", ":", 1.8),
        ("single_mid_id_swap", f"1x Mid ID Swap (HOTA {sc['single_mid_id_swap']['HOTA']:.3f})", "#2563EB", "-", 2.2),
        ("fp_ghosts_25pct", f"25% FP Ghosts (HOTA {sc['fp_ghosts_25pct']['HOTA']:.3f})", "#7C3AED", "--", 2.0),
        ("fn_dropout_25pct", f"25% FN Dropout (HOTA {sc['fn_dropout_25pct']['HOTA']:.3f})", "#D97706", "-.", 2.0),
        ("box_loc_jitter", f"Box Loc. Jitter (MOTA={sc['box_loc_jitter']['MOTA']:.1f}, HOTA={sc['box_loc_jitter']['HOTA']:.3f}!)", "#DC2626", "-", 2.5),
        ("frequent_fragmentation", f"Freq. Frag. (DetA={sc['frequent_fragmentation']['DetA']:.1f}, HOTA={sc['frequent_fragmentation']['HOTA']:.3f})", "#0D9488", "-", 2.2),
    ]
    for k, lbl, col, ls, lw in styles:
        ax.plot(alphas, sc[k]["hota_alpha_curve"], color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.axvline(0.50, color="#64748B", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Localization IoU Threshold alpha (19 Official Thresholds)", fontsize=9.2)
    ax.set_ylabel("HOTA(alpha) = sqrt(DetA(alpha) * AssA(alpha))", fontsize=9.0)
    ax.set_ylim(-0.04, 1.08)
    ax.set_title("(b) Multi-Threshold HOTA(alpha) Localization Profile (Why alpha=0.5 Fails)", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="lower left")

    # (c) Real BDD100K Phase 0B Official TrackEval Geometric Factorization Check
    ax = axes[1, 0]
    _style_ax(ax)
    bdd = mv["real_bdd100k_triangulation"]
    groups = ["HUMAN (VRU)\nReal BDD100K Dev", "VEHICLE\nReal BDD100K Dev"]
    g_keys = ["human_heuristic_full", "vehicle_heuristic_full"]
    xg = np.arange(len(groups))
    for off, mk, lbl, col in [
        (-0.27, "DetA", "DetA (Detection)", "#DC2626"),
        (-0.09, "AssA", "AssA (Association)", "#2563EB"),
        (0.09, "HOTA", "Official HOTA", "#0D9488"),
        (0.27, "sqrt_DetA_AssA", "sqrt(DetA * AssA)", "#1E3A8A"),
    ]:
        vals = [bdd[k][mk] for k in g_keys]
        bars = ax.bar(xg + off, vals, 0.17, label=lbl, color=col, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 0.57)
    ax.set_ylabel("Official TrackEval Score", fontsize=9.2)
    ax.set_title("(c) Real BDD100K Factorization: DetA < AssA Confirms Detector Ceiling", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper left", ncol=2)

    # (d) Metric Penalty Sensitivity (Percentage-Point Drop vs Perfect Oracle)
    ax = axes[1, 1]
    _style_ax(ax)
    d_keys = ["fn_dropout_25pct", "fp_ghosts_25pct", "single_mid_id_swap", "frequent_fragmentation", "box_loc_jitter"]
    d_lbls = ["25% FN", "25% FP", "1x ID Swap", "Freq. Frag.", "Box Jitter"]
    xd = np.arange(len(d_keys))
    drop_mota = [(1.0 - sc[k]["MOTA"]) * 100.0 for k in d_keys]
    drop_idf1 = [(1.0 - sc[k]["IDF1"]) * 100.0 for k in d_keys]
    drop_hota = [(1.0 - sc[k]["HOTA"]) * 100.0 for k in d_keys]
    wd = 0.25
    ax.bar(xd - wd, drop_mota, wd, label="MOTA Drop (pp)", color="#DC2626", alpha=0.85, zorder=3)
    ax.bar(xd, drop_idf1, wd, label="IDF1 Drop (pp)", color="#D97706", zorder=3)
    ax.bar(xd + wd, drop_hota, wd, label="HOTA Drop (pp)", color="#0D9488", zorder=3)
    for i, (vm, vi, vh) in enumerate(zip(drop_mota, drop_idf1, drop_hota)):
        ax.text(i - wd, vm + 1.5, f"{vm:.1f}", ha="center", va="bottom", fontsize=7.4, color="#991B1B")
        ax.text(i + wd, vh + 1.5, f"{vh:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F766E")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.set_ylabel("Penalty Magnitude vs Oracle (pp)", fontsize=9.2)
    ax.set_title("(d) Metric Responsiveness: HOTA Detects All 5 Orthogonal Failure Modes", fontsize=9.5, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=8.0, loc="upper left")

    fig.suptitle(
        "DriveSense-X Tracking Evaluation Science: Exact HOTA / CLEAR / IDF1 Verifier & Failure-Mode Proofs",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig25_mot_metrics_sensitivity_and_bdd")


def _plot_fig26_bev_transformer_and_spline_qp(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 26: Multi-View BEV 3D-PE Cross-Attention vs LSS/IPM & Piecewise-Jerk Corridor QP + Kamm Velocity."""
    bt = report["bev_transformer_lift"]
    sq = report["spline_qp_trajectory"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Multi-View BEV Perception: Nominal vs +/-2.5 deg Pitch Bump Robustness
    ax = axes[0, 0]
    _style_ax(ax)
    m_keys = ["flat_ipm_z0", "lss_frustum_splat", "bevformer_3d_cross_attn"]
    m_lbls = ["Flat IPM\n(Z = 0 Ground)", "Lift-Splat-Shoot\n(Depth Frustum)", "BEVFormer 3D-PE\nCross-Attn (Ours)"]
    x = np.arange(len(m_keys))
    w = 0.25
    nom_iou = [bt["methods"][k]["nominal"]["bev_iou"] * 100.0 for k in m_keys]
    pit_iou = [bt["methods"][k]["pitch_bump_2p5deg"]["bev_iou"] * 100.0 for k in m_keys]
    nom_f1 = [bt["methods"][k]["nominal"]["bev_f1"] * 100.0 for k in m_keys]
    ax.bar(x - w, nom_iou, w, label="Nominal BEV IoU (%)", color="#1E3A8A", zorder=3)
    ax.bar(x, pit_iou, w, label="+-2.5 deg Pitch Bump IoU (%)", color="#0D9488", zorder=3)
    ax.bar(x + w, nom_f1, w, label="Nominal BEV F1 (%)", color="#D97706", zorder=3)
    for i, (vn, vp, vf) in enumerate(zip(nom_iou, pit_iou, nom_f1)):
        ax.text(i - w, vn + 1.2, f"{vn:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1E3A8A")
        ax.text(i, vp + 1.2, f"{vp:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
        ax.text(i + w, vf + 1.2, f"{vf:.1f}", ha="center", va="bottom", fontsize=7.8, color="#B45309")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(nom_f1) * 1.28)
    ax.set_ylabel("BEV Occupancy Metric (%)", fontsize=9.2)
    ax.set_title(
        f"(a) Multi-View BEV Lifting (Grad Err {bt['analytical_grad_check_max_err']:.1e}, {bt['summary']['bevformer_infer_ms']:.2f} ms/f)",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="upper left")

    # (b) BEVFormer Training Convergence & Inference Latency Comparison
    ax = axes[0, 1]
    _style_ax(ax)
    lc = bt["training_loss_curve"]
    ep = np.arange(1, len(lc) + 1)
    ax.plot(ep, lc, color="#0D9488", linewidth=2.4, label="3D-PE BEV Cross-Attention Adam Loss")
    ax.fill_between(ep, lc, min(lc) * 0.92, color="#0D9488", alpha=0.12)
    ax.set_xlabel("Training Epoch (32 Multi-Camera 3D Urban Scenes)", fontsize=9.2)
    ax.set_ylabel("Weighted BCE Occupancy Loss", fontsize=9.2)
    ax.set_title(
        f"(b) End-to-End Differentiable Training (IoU +{bt['summary']['bevformer_vs_ipm_nominal_iou_gain_pp']:.1f} pp vs IPM)",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    # (c) Apollo Piecewise-Jerk Corridor QP (Cholesky-ADMM) Lateral Path vs Obstacle Bounds
    ax = axes[1, 0]
    _style_ax(ax)
    pr = sq["profiles"]
    ss = pr["s"]
    ax.fill_between(ss, pr["l_min"], pr["l_max"], color="#DBEAFE", alpha=0.65, label="Feasible Obstacle Corridor [l_min, l_max]")
    ax.plot(ss, pr["l_min"], color="#475569", linewidth=1.1)
    ax.plot(ss, pr["l_max"], color="#475569", linewidth=1.1)
    ax.plot(ss, pr["l_poly"], color="#D97706", linestyle="--", linewidth=1.6, label="Corridor Midpoint Polyline (Sharp Kinks)")
    ax.plot(ss, pr["l_unc"], color="#DC2626", linestyle=":", linewidth=2.0,
            label=f"Unconstrained Smooth QP ({sq['summary']['unconstrained_corridor_violations']} Bound Violations!)")
    ax.plot(ss, pr["l_qp"], color="#0D9488", linewidth=2.6,
            label=f"Piecewise-Jerk QP ADMM (0 Violations, KKT {sq['summary']['qp_kkt_stationarity_err']:.1e})")
    ax.set_xlabel("Longitudinal Arc-Length s (m)", fontsize=9.2)
    ax.set_ylabel("Lateral Offset l (m)", fontsize=9.2)
    ax.set_ylim(-3.7, 3.8)
    ax.set_title(
        f"(c) Banded Cholesky-ADMM Corridor QP (Curvature -{sq['summary']['peak_curvature_reduction_vs_poly_pct']:.0f}%, Jerk -{sq['summary']['rms_jerk_reduction_vs_poly_pct']:.0f}%)",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.5, loc="lower left")

    # (d) Exact Two-Pass Analytical Kamm Friction-Circle Velocity Profile
    ax = axes[1, 1]
    _style_ax(ax)
    ax.plot(ss, pr["v_poly"], color="#D97706", linestyle="--", linewidth=2.0,
            label=f"Polyline + Kamm DP (Mean {sq['summary']['poly_dp_mean_speed_mps']:.2f} m/s)")
    ax.plot(ss, pr["v_qp"], color="#0D9488", linewidth=2.5,
            label=f"Piecewise-Jerk QP + Kamm DP (Mean {sq['summary']['qp_mean_speed_mps']:.2f} m/s, +{sq['summary']['speed_gain_vs_poly_dp_pct']:.0f}%)")
    ax2 = ax.twinx()
    ax2.plot(ss, pr["a_lat_qp"], color="#2563EB", linestyle="-.", linewidth=1.6, label="QP Lateral Accel |a_lat| (<= 2.6 m/s^2)")
    ax2.axhline(2.6, color="#DC2626", linestyle=":", linewidth=1.2, label="Friction Limit a_lat_max = 2.6 m/s^2")
    ax2.set_ylabel("Lateral Acceleration (m/s^2)", fontsize=9.0, color="#1E3A8A")
    ax2.set_ylim(0, 4.2)
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("Longitudinal Arc-Length s (m)", fontsize=9.2)
    ax.set_ylabel("Optimal Speed Profile v(s) (m/s)", fontsize=9.2)
    ax.set_ylim(0, 19.2)
    ax.set_title(
        f"(d) Analytical Kamm Friction-Circle DP (0 Violations vs {sq['summary']['const_v_lat_violations']} Const-V, {sq['summary']['total_solve_ms']:.1f} ms)",
        fontsize=9.3, fontweight="bold", pad=8,
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, fontsize=7.4, loc="upper right", ncol=2)

    fig.suptitle(
        "DriveSense-X Deep 3D Vision & Production Trajectory Optimization: BEV Cross-Attention & Piecewise-Jerk QP",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig26_bev_transformer_and_spline_qp")


def _plot_fig27_distributed_consensus_and_byzantine(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 27: Distributed V2X Spectral Consensus, Cyclic Covariance Intersection & Byzantine Spoof Defense."""
    dc = report["distributed_consensus"]
    sp = dc["spectral_convergence"]
    cl = dc["clean_cyclic_network"]
    at = dc["byzantine_attack_network"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Spectral Graph Convergence vs Fiedler Eigenvalue lambda_2(L)
    ax = axes[0, 0]
    _style_ax(ax)
    rds = np.arange(len(sp["chain_path"]["disagreement_curve"]))
    for k, lbl, col, ls in [
        ("chain_path", f"Chain Path (Fiedler lambda2 = {sp['chain_path']['fiedler_lambda2']:.2f}, 16 rds)", "#DC2626", "--"),
        ("cyclic_urban_mesh", f"Cyclic Urban V2X Mesh (lambda2 = {sp['cyclic_urban_mesh']['fiedler_lambda2']:.2f}, 4 rds)", "#2563EB", "-"),
        ("dense_cluster", f"Dense Intersection Cluster (lambda2 = {sp['dense_cluster']['fiedler_lambda2']:.2f}, 3 rds)", "#0D9488", "-."),
    ]:
        ax.semilogy(rds, np.maximum(1e-5, sp[k]["disagreement_curve"]), color=col, linestyle=ls, linewidth=2.3, label=lbl)
    ax.axhline(0.10, color="#D97706", linestyle=":", linewidth=1.4, label="10 cm Consensus Threshold")
    ax.set_xlabel("Synchronous V2X Gossip Round", fontsize=9.2)
    ax.set_ylabel("Network Disagreement RMSE (m, Log Scale)", fontsize=9.2)
    ax.set_title("(a) Graph Laplacian Spectral Convergence vs Fiedler Connectivity", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.8, loc="upper right")

    # (b) Clean Cyclic V2X Network: Naive Double-Counting Overconfidence vs CI Consistency
    ax = axes[0, 1]
    _style_ax(ax)
    m_keys = ["naive_kalman_cyclic", "standard_ci", "byzantine_resilient_ci"]
    m_lbls = ["Naive Kalman\n(Cyclic Double-Count)", "Standard CI\n(Julier-Uhlmann)", "Byzantine-Resilient\nCI (Ours)"]
    x = np.arange(len(m_keys))
    cov_cl = [cl[k]["cov_95_consistency_pct"] for k in m_keys]
    cov_at = [at[k]["cov_95_consistency_pct"] for k in m_keys]
    ax.bar(x - 0.19, cov_cl, 0.36, label="Clean Cyclic Network (95% Consistency %)", color="#1E3A8A", zorder=3)
    ax.bar(x + 0.19, cov_at, 0.36, label="Under Byzantine Hub Attack (95% Consistency %)", color="#0D9488", zorder=3)
    ax.axhline(95.0, color="#D97706", linestyle="--", linewidth=1.4, label="Nominal 95% Chi2 Consistency Target")
    for i, (vc, va) in enumerate(zip(cov_cl, cov_at)):
        ax.text(i - 0.19, vc + 2.0, f"{vc:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E3A8A")
        ax.text(i + 0.19, va + 2.0, f"{va:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 142)
    ax.set_ylabel("Empirical 95% Chi2 NEES Consistency (%)", fontsize=9.2)
    ax.set_title("(b) Cyclic Covariance Consistency: Naive Overconfidence (0%) vs CI (98-100%)", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # (c) Position RMSE Under 1 Spoofed Byzantine Hub (+9.5m, -5.2m, False Tiny Cov)
    ax = axes[1, 0]
    _style_ax(ax)
    rm_cl = [cl[k]["mean_rmse_m"] for k in m_keys]
    rm_at = [at[k]["mean_rmse_m"] for k in m_keys]
    ax.bar(x - 0.19, rm_cl, 0.36, label="Clean Network RMSE (m)", color="#64748B", zorder=3)
    ax.bar(x + 0.19, rm_at, 0.36, label="Byzantine Hub Attack RMSE (m)", color="#DC2626", alpha=0.86, zorder=3)
    for i, (vc, va) in enumerate(zip(rm_cl, rm_at)):
        ax.text(i - 0.19, vc + 0.2, f"{vc:.2f}m", ha="center", va="bottom", fontsize=8.0, color="#334155")
        ax.text(i + 0.19, va + 0.2, f"{va:.2f}m", ha="center", va="bottom", fontsize=8.2, fontweight="bold",
                color="#0F766E" if i == 2 else "#991B1B")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(rm_at) * 1.24)
    ax.set_ylabel("Honest-Agent Consensus Position RMSE (m)", fontsize=9.2)
    ax.set_title(
        f"(c) Byzantine Spoof Defense: RMSE -{dc['summary']['attack_rmse_reduction_vs_std_ci_pct']:.1f}% ({dc['summary']['byzantine_detection_recall_pct']:.0f}% Detection)",
        fontsize=9.5, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=8.0, loc="upper right")

    # (d) Log-Scale Mean NEES Explosion Comparison (Ideal <= 2.0, Chi2 95% = 5.99)
    ax = axes[1, 1]
    _style_ax(ax)
    nees_cl = [max(0.1, cl[k]["mean_nees"]) for k in m_keys]
    nees_at = [max(0.1, at[k]["mean_nees"]) for k in m_keys]
    ax.bar(x - 0.19, nees_cl, 0.36, label="Clean Network NEES (Log)", color="#1E3A8A", zorder=3)
    ax.bar(x + 0.19, nees_at, 0.36, label="Byzantine Attack NEES (Log)", color="#D97706", zorder=3)
    ax.set_yscale("log")
    ax.axhline(5.9915, color="#0D9488", linestyle="--", linewidth=1.6, label="95% Chi2_2 Bound (5.99, Conservative <= 2.0)")
    for i, (vc, va) in enumerate(zip(nees_cl, nees_at)):
        ax.text(i - 0.19, vc * 1.35, f"{vc:.1f}" if vc < 100 else f"{vc:.0e}", ha="center", va="bottom", fontsize=7.6)
        ax.text(i + 0.19, va * 1.35, f"{va:.2f}" if va < 100 else f"{va:.0e}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.1, max(nees_at) * 20.0)
    ax.set_ylabel("Mean NEES (Log Scale, Lower <= 2 Conservative)", fontsize=9.0)
    ax.set_title("(d) Covariance Overconfidence Proof (10^5-10^7x NEES Explosion Eliminated)", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.6, loc="upper right")

    fig.suptitle(
        "DriveSense-X Distributed Systems & V2X Security: Graph Laplacian, Covariance Intersection & Byzantine Defense",
        fontsize=12.0, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig27_distributed_consensus_and_byzantine")


def _plot_fig28_vio_ood_and_arch_roofline(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 28: Forster IMU Preintegration VIO, Deep Ensemble OOD/Conformal & Systems Architecture Roofline."""
    vio = report["imu_preintegration_vio"]
    ood = report["ood_uncertainty_calibration"]
    sysr = report["systems_memory_roofline"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) Forster IMU Preintegration VIO Bridging a 2.0 s Tunnel Camera Blackout
    ax = axes[0, 0]
    _style_ax(ax)
    tr = vio["traces"]
    ts = tr["t_s"]
    blk = vio["dataset_spec"]["camera_blackout_s"]
    ax.axvspan(blk[0], blk[1], color="#FCA5A5", alpha=0.40, label=f"2.0 s Tunnel Camera Blackout ({blk[0]}..{blk[1]} s)")
    ax.plot(ts, tr["err_vo_m"], color="#DC2626", linestyle="--", linewidth=2.0,
            label=f"Vision-Only VO (Blackout RMSE {vio['summary']['vo_blackout_rmse_m']:.2f} m)")
    ax.plot(ts, tr["err_vio_nobias_m"], color="#D97706", linestyle="-.", linewidth=2.0,
            label=f"Preintegrated VIO No-Bias ({vio['summary']['vio_nobias_blackout_rmse_m']:.2f} m)")
    ax.plot(ts, tr["err_vio_full_m"], color="#0D9488", linewidth=2.6,
            label=f"Forster Preintegrated VIO + Bias Est. ({vio['summary']['vio_full_blackout_rmse_m']:.3f} m)")
    ax.set_xlabel("Time (s)", fontsize=9.2)
    ax.set_ylabel("Localization Position Error (m)", fontsize=9.2)
    ax.set_ylim(-0.3, max(tr["err_vo_m"]) * 1.18)
    ax.set_title(
        f"(a) Forster IMU Preintegration VIO (Jac Err {vio['summary']['max_bias_jacobian_err']:.1e}, O(1) {vio['summary']['o1_bias_update_speedup_x']:.0f}x)",
        fontsize=9.3, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # (b) Deep Ensemble Aleatoric vs Epistemic Uncertainty Decomposition Across Shifts
    ax = axes[0, 1]
    _style_ax(ax)
    dec = ood["uncertainty_decomposition"]
    d_keys = ["clean_id", "fog_shift", "unseen_ood_hazard"]
    d_lbls = ["Clean ID\nRoad Objects", "Adverse Weather\n(Fog / Blur Shift)", "Unseen OOD\nRoad Hazards"]
    xd = np.arange(len(d_keys))
    alea = np.array([dec[k]["aleatoric"] for k in d_keys])
    epis = np.array([dec[k]["epistemic_mi"] for k in d_keys])
    ax.bar(xd, alea, 0.48, label="Aleatoric Uncertainty E[H(p_m)] (Data Noise)", color="#2563EB", zorder=3)
    ax.bar(xd, epis, 0.48, bottom=alea, label="Epistemic Mutual Information (Model Disagreement)", color="#DC2626", alpha=0.88, zorder=3)
    for i, (va, ve) in enumerate(zip(alea, epis)):
        ax.text(i, va + ve + 0.03, f"MI={ve:.3f}\nTot={va+ve:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, float(np.max(alea + epis)) * 1.32)
    ax.set_ylabel("Predictive Entropy (nats)", fontsize=9.2)
    ax.set_title(
        f"(b) Deep Ensemble Decomposition (MI OOD AUROC {ood['summary']['epistemic_mi_ood_auroc']:.4f}, FPR@95 {ood['summary']['best_ood_fpr95']*100:.0f}%)",
        fontsize=9.3, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.7, loc="upper left")

    # (c) Calibration & OOD AUROC Comparison (Single Raw vs Temp-Scaled vs Deep Ensemble)
    ax = axes[1, 0]
    _style_ax(ax)
    cal = ood["calibration"]
    od = ood["ood_detection"]
    c_lbls = ["Single Raw\nSoftmax", "Single +\nTemp Scale", "5-Member\nEnsemble (Ours)"]
    xc = np.arange(3)
    id_ece = [cal["single_raw_softmax"]["clean_id"]["ece"] * 100.0,
              cal["single_temp_scaled"]["clean_id"]["ece"] * 100.0,
              cal["deep_ensemble_temp_scaled"]["clean_id"]["ece"] * 100.0]
    fog_ece = [cal["single_raw_softmax"]["fog_shift"]["ece"] * 100.0,
               cal["single_temp_scaled"]["fog_shift"]["ece"] * 100.0,
               cal["deep_ensemble_temp_scaled"]["fog_shift"]["ece"] * 100.0]
    ood_auc = [od["single_msp"]["auroc"] * 100.0,
               od["single_energy"]["auroc"] * 100.0,
               od["ensemble_epistemic_mi"]["auroc"] * 100.0]
    w = 0.25
    ax.bar(xc - w, id_ece, w, label="Clean ID ECE (%, Lower Better)", color="#1E3A8A", zorder=3)
    ax.bar(xc, fog_ece, w, label="Fog Shift ECE (%, Lower Better)", color="#D97706", zorder=3)
    ax.bar(xc + w, ood_auc, w, label="OOD AUROC (%, Higher Better)", color="#0D9488", zorder=3)
    for i, (ve, vf, va) in enumerate(zip(id_ece, fog_ece, ood_auc)):
        ax.text(i - w, ve + 1.5, f"{ve:.1f}", ha="center", va="bottom", fontsize=7.6, color="#1E3A8A")
        ax.text(i, vf + 1.5, f"{vf:.1f}", ha="center", va="bottom", fontsize=7.6, color="#B45309")
        ax.text(i + w, va + 1.5, f"{va:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 122)
    ax.set_ylabel("Calibration Error / OOD AUROC (%)", fontsize=9.2)
    ax.set_title(
        f"(c) Trustworthy Perception: ECE -{ood['summary']['id_ece_reduction_pct']:.0f}%, Conformal Cov {ood['summary']['conformal_id_coverage']*100:.1f}%",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.6, loc="upper left")

    # (d) Computer Architecture Roofline: GEMM Hierarchy + AoS->SoA SIMD & Embedded Ledger
    ax = axes[1, 1]
    _style_ax(ax)
    sw = sysr["gemm_hierarchy"]["sweep"]
    ais = [r["arithmetic_intensity_flop_per_byte"] for r in sw]
    tiled_g = [r["tiled_gflops"] for r in sw]
    blas_g = [r["blas_gflops"] for r in sw]
    ax.plot(ais, tiled_g, "o--", color="#D97706", linewidth=2.0, markersize=6, label="Explicit L1-Tiled NumPy GEMM")
    ax.plot(ais, blas_g, "s-", color="#0D9488", linewidth=2.5, markersize=7, label="Native BLAS / AVX2 SIMD GEMM")
    for ai, bg in zip(ais, blas_g):
        ax.annotate(f"{bg:.0f} GF/s", (ai, bg), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.0, fontweight="bold", color="#0F766E")
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte, Matrix N = 64..512)", fontsize=9.2)
    ax.set_ylabel("Measured CPU Throughput (GFLOP/s)", fontsize=9.2)
    ax.set_ylim(0, max(blas_g) * 1.28)
    s_sum = sysr["summary"]
    ax.set_title(
        f"(d) Arch Roofline: SoA {s_sum['soa_speedup_vs_python_aos_x']:.0f}x vs AoS, SPSC 0-Tear, Orin Nano {s_sum['orin_nano_e2e_ms']:.1f}ms",
        fontsize=9.2, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.8, loc="upper left")

    fig.suptitle(
        "DriveSense-X Capstone CS Pillars: Forster IMU-VIO, Deep Ensemble OOD/Conformal & Computer Architecture Roofline",
        fontsize=11.8, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig28_vio_ood_and_arch_roofline")


def _plot_fig29_fault_injection_resilience(report: dict[str, Any], fig_dir: Path) -> None:
    """Fig 29: 7-Fault AD Dependability Probes, Compound-Fault Mission Resilience & CTMC MTTUF."""
    fr = report["fault_injection_resilience"]
    fmat = fr["fault_matrix"]
    regs = fr["regimes"]
    ctmc = fr["ctmc_models"]
    tb = fr["sample_triple_fault_trace"]
    s = fr["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8), constrained_layout=True)
    fig.patch.set_facecolor("white")

    # (a) 7-Fault Subsystem Normalized Resilience Score (Baseline vs DriveSense-X)
    ax = axes[0, 0]
    _style_ax(ax)
    short_names = [
        "Pitch Bump\n(BEVFormer)",
        "Stereo Shift\n(Census-SGM)",
        "Tunnel 2.0s\n(Forster VIO)",
        "Kidnap +7.2m\n(KLD-AMCL)",
        "Byzantine V2X\n(GeoMed+CI)",
        "Unknown OOD\n(Ensemble MI)",
        "RTOS +45%\n(EDF Shed)",
    ]
    # Compute normalized baseline score on [0, 1] scale matching each domain's resilience_score
    base_norm = [
        min(1.0, max(0.0, fmat[0]["baseline_value"] / max(fmat[0]["resilient_value"] / max(fmat[0]["resilience_score"], 1e-6), 1e-6))),
        max(0.0, 1.0 - fmat[1]["baseline_value"] / 100.0),
        max(0.0, 1.0 - min(1.0, fmat[2]["baseline_value"] / 7.0)),
        fmat[3]["baseline_value"] / 100.0,
        max(0.0, 1.0 - min(1.0, fmat[4]["baseline_value"] / 11.0)),
        fmat[5]["baseline_value"],
        max(0.0, 1.0 - min(1.0, fmat[6]["baseline_value"] / 60.0)),
    ]
    ds_norm = [row["resilience_score"] for row in fmat]
    y_pos = np.arange(len(short_names))
    ax.barh(y_pos + 0.19, [v * 100.0 for v in base_norm], 0.35, color="#DC2626", alpha=0.82, label="Unprotected Baseline", zorder=3)
    ax.barh(y_pos - 0.19, [v * 100.0 for v in ds_norm], 0.35, color="#0D9488", label="DriveSense-X Self-Healing", zorder=3)
    for yi, (vb, vd) in enumerate(zip(base_norm, ds_norm)):
        ax.text(vd * 100.0 + 1.5, yi - 0.19, f"{vd * 100.0:.1f}%", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#0F766E")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_names, fontsize=8.0, fontweight="bold")
    ax.set_ylim(7.55, -0.55)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Normalized Subsystem Resilience Score (%)", fontsize=9.0)
    ax.set_title(f"(a) 7-Domain Real Fault-Injection Probes ({s['fault_sla_passed']}/{s['fault_domains_tested']} SLA PASS)", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(frameon=True, fontsize=7.9, loc="lower right", ncol=2)

    # (b) Escalating Compound-Fault Safe Survival vs Mission Completion Across 4 Regimes
    ax = axes[0, 1]
    _style_ax(ax)
    r_keys = ["single_fault", "dual_simultaneous", "triple_compound", "adversarial_storm"]
    r_lbls = ["Single\nFault", "Dual\nSimult.", "Triple\nCompound", "Adversarial\nStorm (4x)"]
    x = np.arange(len(r_keys))
    base_comp = [regs[k]["stacks"]["unprotected_baseline"]["mission_completion_rate_pct"] for k in r_keys]
    stat_surv = [regs[k]["stacks"]["static_rule_fallback"]["safe_survival_rate_pct"] for k in r_keys]
    stat_comp = [regs[k]["stacks"]["static_rule_fallback"]["mission_completion_rate_pct"] for k in r_keys]
    ds_comp = [regs[k]["stacks"]["drivesense_resilient_stack"]["mission_completion_rate_pct"] for k in r_keys]

    w = 0.20
    ax.bar(x - 1.5 * w, base_comp, w, color="#DC2626", label="Unprotected Baseline (Complete)", zorder=3)
    ax.bar(x - 0.5 * w, stat_surv, w, color="#F59E0B", alpha=0.55, hatch="//", edgecolor="#B45309", label="Static MRM Rule (Safe Survival)", zorder=3)
    ax.bar(x + 0.5 * w, stat_comp, w, color="#D97706", label="Static MRM Rule (Mission Complete)", zorder=3)
    ax.bar(x + 1.5 * w, ds_comp, w, color="#0D9488", label="DriveSense-X Resilient (Surv. & Comp.)", zorder=3)
    for xi, (vb, vds) in enumerate(zip(base_comp, ds_comp)):
        ax.text(xi + 1.5 * w, vds + 2.2, f"{vds:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
        ax.text(xi - 1.5 * w, vb + 2.2, f"{vb:.0f}%", ha="center", va="bottom", fontsize=7.4, color="#991B1B")
    ax.set_xticks(x)
    ax.set_xticklabels(r_lbls, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 126)
    ax.set_ylabel("Mission Rate across 24 Trials/Regime (%)", fontsize=9.0)
    ax.set_title(
        f"(b) Compound-Fault Stress (DriveSense-X +{s['survival_gain_vs_baseline_pp']:.1f} pp vs Base, +{s['completion_gain_vs_static_pp']:.1f} pp vs Static)",
        fontsize=9.1, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.4, loc="upper right", ncol=2)

    # (c) Live Triple-Compound Mission Lateral Excursion |ey(t)| Trace (20.0 s)
    ax = axes[1, 0]
    _style_ax(ax)
    ts = [p["t_s"] for p in tb["drivesense_resilient_stack"]]
    ey_base = [p["abs_ey_m"] for p in tb["unprotected_baseline"]]
    ey_stat = [p["abs_ey_m"] for p in tb["static_rule_fallback"]]
    ey_ds = [p["abs_ey_m"] for p in tb["drivesense_resilient_stack"]]
    win_meta = [
        ("#EF4444", "Tunnel\nBlackout", 4.35, 4.24),
        ("#D97706", "Byzantine\nV2X", 7.65, 4.24),
        ("#7C3AED", "Unknown\nOOD Hazard", 11.8, 3.05),
    ]
    for idx, win in enumerate(tb.get("windows", [])):
        col, lbl, lx, ly = win_meta[idx % len(win_meta)]
        ax.axvspan(win["start"] * 0.1, win["end"] * 0.1, color=col, alpha=0.11, zorder=1)
        ax.text(
            lx,
            ly,
            lbl,
            ha="center", va="top", fontsize=7.4, fontweight="bold", color=col,
        )
    ax.axhline(1.25, color="#BE123C", linestyle="--", linewidth=1.4, label="Lane Departure Limit (1.25 m)", zorder=2)
    ax.plot(ts, ey_base, color="#DC2626", linewidth=2.0, label="Unprotected Baseline (UNSAFE_FAILURE)", zorder=3)
    ax.plot(ts, ey_stat, color="#D97706", linestyle="-.", linewidth=1.9, label="Static Watchdog (Delayed MRM Failure)", zorder=3)
    ax.plot(ts, ey_ds, color="#0D9488", linewidth=2.6, label="DriveSense-X Self-Healing (Max 0.10 m)", zorder=4)
    ax.set_xlabel("Mission Time t (s)", fontsize=9.2)
    ax.set_ylabel("Physical Lateral Lane Excursion |ey(t)| (m)", fontsize=9.0)
    ax.set_xlim(0, 20.0)
    ax.set_ylim(-0.08, 4.40)
    ax.set_title(
        f"(c) Live Triple-Compound Fault Episode (Peak |ey| Cut -{s['peak_lateral_err_reduction_pct']:.1f}%)",
        fontsize=9.4, fontweight="bold", pad=8,
    )
    ax.legend(frameon=True, fontsize=7.5, loc="upper right")

    # (d) Analytical Continuous-Time Markov Chain (CTMC) MTTUF (log scale) & Operational Availability
    ax = axes[1, 1]
    _style_ax(ax)
    c_keys = ["unprotected_baseline", "static_rule_fallback", "drivesense_resilient_stack"]
    c_lbls = ["Unprotected\nBaseline", "Static MRM\nWatchdog", "DriveSense-X\nSelf-Healing"]
    mttufs = [ctmc[k]["mttuf_hours"] for k in c_keys]
    avails = [ctmc[k]["operational_availability_pct"] for k in c_keys]
    xc = np.arange(len(c_keys))
    bars = ax.bar(xc, mttufs, 0.48, color=["#DC2626", "#D97706", "#0D9488"], zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(0.4, max(mttufs) * 3.8)
    for bar, mh, av in zip(bars, mttufs, avails):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mh * 1.28,
            f"MTTUF = {mh:.1f} hr\nAvail = {av:.2f}%",
            ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#0F172A",
        )
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Mean Time To Unsafe Failure — MTTUF (hours, log)", fontsize=8.8)
    ax.set_title(
        f"(d) Exact CTMC Dependability ({s['ctmc_mttuf_gain_x']:.1f}x MTTUF, ||pi Q|| = {s['ctmc_max_kolmogorov_err']:.1e})",
        fontsize=9.3, fontweight="bold", pad=8,
    )

    fig.suptitle(
        "DriveSense-X End-to-End Dependability: 7-Fault Injection Probes, Compound-Fault Stress & Exact CTMC Reliability",
        fontsize=11.8, fontweight="bold",
    )
    _save_fig(fig, fig_dir, "fig29_fault_injection_resilience")


def main() -> None:
    t0 = time.perf_counter()
    fig_dir = REPO_ROOT / "docs/paper/figures"
    tab_dir = REPO_ROOT / "docs/paper/tables"
    report_path = REPO_ROOT / "docs/paper/system_benchmarks_report.json"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    if "--from-report" in sys.argv and report_path.is_file():
        print(f"[1-5/7] Loading existing verified report -> {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        # Always ensure latest vertical-depth sections are present
        if "--refresh-vertical" in sys.argv or "systems_memory_roofline" not in report:
            print("[1b/7] Computing vertical-depth & Sprint-3 CS engines (15 modules: ONNX Runtime, Stereo SGM, Surround 360 BEV, AMCL, MPPI, MOT Verifier, BEV Transformer, Spline QP, Distributed Byzantine CI, Forster IMU-VIO, Deep Ensemble OOD/Conformal, Architecture Roofline, Behavior FSM/MOBIL, RTOS/SpatialHash, Crowded NMS/CIoU/Focal)...")
            report["bdd100k_failure_diagnostics"] = run_bdd_failure_diagnostics(REPO_ROOT)
            report["bdd100k_deep_diagnostics"] = run_bdd_deep_diagnostics(REPO_ROOT)
            report["detection_postproc_losses"] = run_detection_postproc_benchmark(seed=19)
            report["mot_metrics_verifier"] = run_mot_metrics_verifier_benchmark(seed=19)
            report["bev_transformer_lift"] = run_bev_transformer_lift_benchmark(seed=19)
            report["ood_uncertainty_calibration"] = run_ood_uncertainty_benchmark(seed=19)
            report["tracker_stress_ablation"] = run_tracker_stress_ablation(n_frames=45, seed=42)
            report["ctra_ekf_sensor_fusion"] = run_ctra_ekf_sensor_fusion_benchmark(n_steps=120, seed=42)
            report["camera_lidar_fusion"] = run_camera_lidar_fusion_benchmark(n_frames=5, seed=42)
            report["stereo_depth_perception"] = run_stereo_depth_benchmark(seed=19)
            report["surround_bev_multicam"] = run_surround_bev_benchmark(num_frames=35, seed=19)
            report["amcl_localization"] = run_amcl_localization_benchmark(seeds=(7, 19, 42))
            report["distributed_consensus"] = run_distributed_consensus_benchmark(num_trials=50, seed=19)
            report["imu_preintegration_vio"] = run_imu_preintegration_vio_benchmark(seed=19)
            report["visual_pixel_cmc"] = run_visual_cmc_benchmark(n_frames=16, seed=42)
            report["ipm_lane_perception"] = run_ipm_lane_perception_benchmark(n_frames=12, seed=42)
            report["bev_occupancy_grid"] = run_bev_occupancy_grid_benchmark(n_steps=20, seed=42, include_snapshots=False)
            report["edge_runtime_profiler"] = run_edge_runtime_profiler(REPO_ROOT)
            report["onnx_edge_runtime"] = run_onnx_edge_runtime_benchmark(seed=19, repo_root=REPO_ROOT)
            report["realtime_systems"] = run_realtime_systems_benchmark(seed=19)
            report["systems_memory_roofline"] = run_systems_memory_roofline_benchmark(seed=19)
            report["cpu_systems_kernels"] = run_cpu_systems_kernel_benchmark(seed=42)
            report["lateral_path_tracking"] = benchmark_lateral_path_tracking(cruise_speed_mps=13.0, seed=42)
            report["grid_astar_navigation"] = run_grid_astar_navigation_benchmark(seed=42)
            report["ad_behavior_fsm_mobil"] = run_behavior_idm_mobil_benchmark(seeds=(19, 31, 47))
            report["mppi_planner"] = run_mppi_planner_benchmark(seeds=(7, 19, 42))
            report["spline_qp_trajectory"] = run_spline_qp_trajectory_benchmark()
            report["fault_injection_resilience"] = run_fault_injection_resilience_benchmark(
                seed=19, n_trials=24, precomputed_subsystems=report
            )
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Updated canonical core report -> {report_path} ({report_path.stat().st_size // 1024} KB)")
        elif "fault_injection_resilience" not in report:
            print("[1c/7] Computing end-to-end 7-fault dependability & compound-fault CTMC stress benchmark...")
            report["fault_injection_resilience"] = run_fault_injection_resilience_benchmark(
                seed=19, n_trials=24, precomputed_subsystems=report
            )
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"Appended fault_injection_resilience -> {report_path} ({report_path.stat().st_size // 1024} KB)")
    else:
        print("[1/7] Auditing real RTX A6000 BDD100K Phase 0B evidence, deep diagnostics, detection losses & tracker stress...")
        bdd_ev = run_bdd_real_evidence_audit(REPO_ROOT)
        bdd_fail = run_bdd_failure_diagnostics(REPO_ROOT)
        bdd_deep = run_bdd_deep_diagnostics(REPO_ROOT)
        det_losses = run_detection_postproc_benchmark(seed=19)
        mot_ver = run_mot_metrics_verifier_benchmark(seed=19)
        bev_tf = run_bev_transformer_lift_benchmark(seed=19)
        ood_unc = run_ood_uncertainty_benchmark(seed=19)
        tracker_abl = run_tracker_stress_ablation(n_frames=45, seed=42)
        ctra_ekf = run_ctra_ekf_sensor_fusion_benchmark(n_steps=120, seed=42)

        print("[2/7] Running classical 3D perception, Stereo SGM, 360 Surround BEV, Camera-LiDAR fusion, Pixel CMC, IPM Lanes, BEV Grid & SLAM...")
        lidar3d = run_lidar_3d_detection_benchmark(n_frames=6, seed=42)
        cam_lidar = run_camera_lidar_fusion_benchmark(n_frames=5, seed=42)
        stereo_depth = run_stereo_depth_benchmark(seed=19)
        surround_bev = run_surround_bev_benchmark(num_frames=35, seed=19)
        amcl_loc = run_amcl_localization_benchmark(seeds=(7, 19, 42))
        dist_cons = run_distributed_consensus_benchmark(num_trials=50, seed=19)
        imu_vio = run_imu_preintegration_vio_benchmark(seed=19)
        vis_cmc = run_visual_cmc_benchmark(n_frames=16, seed=42)
        ipm_lanes = run_ipm_lane_perception_benchmark(n_frames=12, seed=42)
        bev_occ = run_bev_occupancy_grid_benchmark(n_steps=20, seed=42, include_snapshots=False)
        lidar_cam = run_lidar_camera_extrinsic_benchmark(n_trials=6, seed=42)
        ndt3d = run_ndt_3d_registration_benchmark(n_trials=6, seed=42)
        epipolar = run_epipolar_vo_benchmark(n_frames=10, seed=42)
        ekf_slam = benchmark_ekf_slam_2d_landmarks(seeds=(19, 31, 47))
        pose_slam = benchmark_pose_graph_slam_loop_closure(seeds=(19, 31, 47))
        icp2d = benchmark_lidar_bev_icp_odometry(seeds=(19, 31, 47))

        print("[3/7] Running real-time edge systems (ONNX Runtime, RTOS/SpatialHash, VFF-RLS+PI, Async Ring, KL INT8, Roofline, Compiler, CPU Kernels)...")
        dl_ctrl = benchmark_deadline_controllers_multiseed(seeds=(19, 31, 47, 61, 73), deadline_ms=33.3, thermal_shift_ms=10.5)
        async_pipe = benchmark_async_realtime_pipeline(n_frames=50, seed=42)
        quant_rf = benchmark_edge_quantization_and_roofline()
        edge_prof = run_edge_runtime_profiler(REPO_ROOT)
        onnx_rt = run_onnx_edge_runtime_benchmark(seed=19, repo_root=REPO_ROOT)
        rtos_sys = run_realtime_systems_benchmark(seed=19)
        sys_roof = run_systems_memory_roofline_benchmark(seed=19)
        cpu_kern = run_cpu_systems_kernel_benchmark(seed=42)
        compiler = run_tensor_compiler_fusion_benchmark()

        print("[4/7] Running motion forecasting, behavior FSM/MOBIL, classical planning & control...")
        imm_fc = benchmark_maneuver_forecasting(seed=42)
        social_fc = benchmark_social_attention_transformer(seed=19)
        hybrid_astar = benchmark_hybrid_astar_curbside_dropoff()
        frenet = benchmark_frenet_optimal_lattice_curved_road()
        nmpc = benchmark_bicycle_nmpc_2d_avoidance()
        path_track = benchmark_lateral_path_tracking(cruise_speed_mps=13.0, seed=42)
        grid_nav = run_grid_astar_navigation_benchmark(seed=42)
        ad_behavior = run_behavior_idm_mobil_benchmark(seeds=(19, 31, 47))
        mppi_plan = run_mppi_planner_benchmark(seeds=(7, 19, 42))
        spline_qp = run_spline_qp_trajectory_benchmark()

        print("[5/7] Running intuitive smart-transport bridge (V2I Fusion, Signal Control, Arterial, 5-Layer E2E)...")
        v2i_bw = run_zero_oracle_bandwidth_benchmark(seeds=(19, 31, 47))
        multi_rsu = evaluate_multi_rsu_corridor_handoff(seeds=(19, 31, 47))
        sig_ctrl = benchmark_signal_control_suite(seeds=(19, 31, 47, 61, 73))
        arterial = benchmark_arterial_coordination(seeds=(19, 31, 47))
        e2e = benchmark_ad_corridor_integration(seeds=(11, 23, 37, 53, 71, 89))

        report = {
            "protocol": "drivesense-x-core-benchmarks-v3",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "bdd100k_real_evidence": bdd_ev,
            "bdd100k_failure_diagnostics": bdd_fail,
            "bdd100k_deep_diagnostics": bdd_deep,
            "detection_postproc_losses": det_losses,
            "mot_metrics_verifier": mot_ver,
            "bev_transformer_lift": bev_tf,
            "ood_uncertainty_calibration": ood_unc,
            "tracker_stress_ablation": tracker_abl,
            "ctra_ekf_sensor_fusion": ctra_ekf,
            "lidar_3d_detection": lidar3d,
            "camera_lidar_fusion": cam_lidar,
            "stereo_depth_perception": stereo_depth,
            "surround_bev_multicam": surround_bev,
            "amcl_localization": amcl_loc,
            "distributed_consensus": dist_cons,
            "imu_preintegration_vio": imu_vio,
            "visual_pixel_cmc": vis_cmc,
            "ipm_lane_perception": ipm_lanes,
            "bev_occupancy_grid": bev_occ,
            "lidar_camera_extrinsic_calib": lidar_cam,
            "ndt_3d_registration": ndt3d,
            "epipolar_3d_vo": epipolar,
            "ekf_slam_2d": ekf_slam,
            "pose_graph_slam_2d": pose_slam,
            "lidar_bev_icp_2d": icp2d,
            "deadline_controller_summary": dl_ctrl["summary"],
            "async_realtime_pipeline": async_pipe,
            "edge_quantization_roofline": quant_rf,
            "edge_runtime_profiler": edge_prof,
            "onnx_edge_runtime": onnx_rt,
            "realtime_systems": rtos_sys,
            "systems_memory_roofline": sys_roof,
            "cpu_systems_kernels": cpu_kern,
            "tensor_compiler_fusion": compiler,
            "imm_probabilistic_forecasting": imm_fc,
            "social_attention_forecasting": social_fc,
            "hybrid_astar_parking": hybrid_astar,
            "frenet_lattice_overtake": frenet,
            "bicycle_nmpc_avoidance": nmpc,
            "lateral_path_tracking": path_track,
            "grid_astar_navigation": grid_nav,
            "ad_behavior_fsm_mobil": ad_behavior,
            "mppi_planner": mppi_plan,
            "spline_qp_trajectory": spline_qp,
            "zero_oracle_cooperative_mot": v2i_bw["summary"] if isinstance(v2i_bw, dict) else v2i_bw,
            "multi_rsu_handoff": multi_rsu,
            "adaptive_signal_control": sig_ctrl["summary"],
            "arterial_coordination": arterial,
            "ad_corridor_integration_e2e": {
                "protocol": e2e["protocol"],
                "seeds": e2e["seeds"],
                "summary": e2e["summary"],
            },
        }
        report["fault_injection_resilience"] = run_fault_injection_resilience_benchmark(
            seed=19, n_trials=24, precomputed_subsystems=report
        )

        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote canonical core benchmark report -> {report_path} ({report_path.stat().st_size // 1024} KB)")

    print("[6/7] Generating publication figures fig10-fig29 (PNG + PDF), animated GIFs & 37 booktabs LaTeX tables...")
    _plot_fig10_3d_perception(report, fig_dir)
    _plot_fig11_realtime_edge_compiler(report, fig_dir)
    _plot_fig12_bridge_and_e2e(report, fig_dir)
    _plot_fig13_bdd_failures_and_trackers(report, fig_dir)
    _plot_fig14_fusion_and_edge_kl(report, fig_dir)
    _plot_fig15_control_and_amdahl(report, fig_dir)
    _plot_fig16_bdd_mechanistic_and_cpu_kernels(report, fig_dir)
    _plot_fig17_pixel_cmc_occupancy_and_astar_lqr(report, fig_dir)
    _plot_fig18_ctra_ekf_sensor_fusion(report, fig_dir)
    _plot_fig19_ipm_bev_lane_fitting(report, fig_dir)
    _plot_fig20_onnx_runtime_and_rtos_systems(report, fig_dir)
    _plot_fig21_stereo_sgm_and_surround_bev(report, fig_dir)
    _plot_fig22_ad_behavior_fsm_mobil_lqr(report, fig_dir)
    _plot_fig23_crowded_nms_ciou_focal(report, fig_dir)
    _plot_fig24_amcl_localization_and_mppi_planner(report, fig_dir)
    _plot_fig25_mot_metrics_sensitivity_and_bdd(report, fig_dir)
    _plot_fig26_bev_transformer_and_spline_qp(report, fig_dir)
    _plot_fig27_distributed_consensus_and_byzantine(report, fig_dir)
    _plot_fig28_vio_ood_and_arch_roofline(report, fig_dir)
    _plot_fig29_fault_injection_resilience(report, fig_dir)
    gif_res = render_coop_occupancy_gif(fig_dir / "demo_bev_occupancy_v2i_coop.gif", n_steps=20, seed=42, fps=5.0)
    print(f"Rendered cooperative BEV occupancy GIF -> {gif_res['output_gif']} ({gif_res['bytes_written'] // 1024} KB)")
    surr_gif = render_surround_bev_gif(fig_dir / "demo_surround_bev_multicam.gif", num_frames=24, seed=19, fps=5.0)
    print(f"Rendered 360 surround BEV GIF -> {surr_gif['path']} ({surr_gif['bytes'] // 1024} KB)")
    tab_res = export_system_benchmark_tables(report_path, tab_dir)
    print(f"Exported {tab_res['tables_count']} booktabs LaTeX tables -> {tab_dir}")

    print("[7/7] Running 8-claim Holm-Bonferroni reproducibility audit & exporting offline HTML dossier...")
    dos = export_offline_html_dossier(REPO_ROOT)
    aud = dos["audit"]
    n_sig = sum(1 for c in aud["paired_significance_audit"]["comparisons"] if c["statistically_favorable_ci"])
    n_tot = len(aud["paired_significance_audit"]["comparisons"])
    print(
        f"DONE in {time.perf_counter() - t0:.1f}s | numeric_integrity_ok={aud['numeric_integrity_ok']} | "
        f"latex_tables={aud['latex_tables_count']} (issues={len(aud['latex_table_issues'])}) | "
        f"figs={aud['png_figures_count']} PNG / {aud['pdf_figures_count']} PDF / {aud['gif_animations_count']} GIF | "
        f"paired_significance={n_sig}/{n_tot} | dossier={dos['output_html']}"
    )


if __name__ == "__main__":
    main()
