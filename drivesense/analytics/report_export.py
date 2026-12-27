"""Automatic booktabs LaTeX and Markdown table generator from verified DriveSense-X core benchmarks.

Eliminates manual transcription errors between JSON experiment artifacts and thesis / paper
manuscripts by deterministically formatting 12 focused ``booktabs`` LaTeX tables directly
from ``docs/paper/system_benchmarks_report.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _wrap_table(caption: str, label: str, col_spec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\small\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        "\\toprule\n"
        f"{header} \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def export_system_benchmark_tables(
    report_json: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Generate 12 focused booktabs LaTeX tables + 1 Markdown summary from system_benchmarks_report.json."""
    src = Path(report_json).resolve()
    data = json.loads(src.read_text(encoding="utf-8"))
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Real RTX A6000 BDD100K Quality-Compute Frontier (Key Arms out of 28)
    bdd = data.get("bdd100k_real_evidence") or {}
    arms_28 = bdd.get("arms_28") or []
    if arms_28:
        by_name = {a["arm"]: a for a in arms_28}
        featured = [
            ("e02-no-appearance-iou", "No-Appearance IoU (Motion Baseline)"),
            ("e02-cap2-uncertainty", "Uncertainty Cap-2 Selective"),
            ("e02-selective-ambiguity-heuristic", "\\textbf{Ambiguity Selective Heuristic}"),
            ("e04-v2-window-selective-corrected", "V2 Temporal-Window (Sel., Calibrated)"),
            ("e05-uncertainty-motion-recovery", "\\textbf{Uncertainty Sel. + Motion Recovery}"),
            ("e02-historical-value", "V2 Historical Learned Value (Dominated)"),
            ("e02-full-heuristic", "Full Appearance Heuristic"),
        ]
        tex_rows = []
        for k, lbl in featured:
            if k not in by_name:
                continue
            a = by_name[k]
            p95 = f"{a['p95_ms']:.1f}" if a.get("p95_ms") is not None else "--"
            tex_rows.append(
                f"{lbl} & {a['HUMAN_HOTA']:.4f} & {a['VEHICLE_HOTA']:.4f} & "
                f"{a['DET_WEIGHTED_HOTA']:.4f} & {int(a['encoded_crops']):,} & {p95} \\\\"
            )
        if tex_rows:
            p = out_dir / "tab_bdd_real_pareto.tex"
            p.write_text(_wrap_table(
                "Real RTX A6000 BDD100K MOT evaluation across 20,030 dev frames (100 sequences): quality vs.\\ on-demand appearance crops and p95 latency.",
                "tab:bdd_real_pareto",
                "lccccc",
                "Arm & HUMAN HOTA $\\uparrow$ & VEH HOTA $\\uparrow$ & Det-W HOTA $\\uparrow$ & Crops $\\downarrow$ & A6000 p95 (ms) $\\downarrow$",
                tex_rows,
            ), encoding="utf-8")
            written.append(str(p))

    # 2. Real RTX A6000 G2 Prior-Shift Calibration Rescue (6/6 Paired Arms)
    g2_pairs = bdd.get("g2_prior_shift_pairs") or []
    if g2_pairs:
        tex_rows = []
        for r in g2_pairs:
            p95_r = f"{r['raw_p95_ms']:.1f}" if r.get("raw_p95_ms") is not None else "--"
            p95_c = f"{r['corrected_p95_ms']:.1f}" if r.get("corrected_p95_ms") is not None else "--"
            tex_rows.append(
                f"{_tex_escape(r['label'])} & {r['raw_human_hota']:.4f} & \\textbf{{{r['corrected_human_hota']:.4f}}} & "
                f"{r['delta_human_hota']:+.4f} & {r['delta_vehicle_hota']:+.4f} & {p95_r} $\\to$ {p95_c} \\\\"
            )
        p = out_dir / "tab_bdd_calibration_g2.tex"
        p.write_text(_wrap_table(
            "Zero-retraining analytical weighted-BCE prior-shift correction ($z_{\\mathrm{corr}} = z_w - \\log w$) across 6 paired RTX A6000 BDD100K arms (6/6 PASS).",
            "tab:bdd_calibration_g2",
            "lccccc",
            "Paired Model \\& Scheduler & Raw HOTA & Calibrated HOTA & $\\Delta$HUMAN $\\uparrow$ & $\\Delta$VEH $\\uparrow$ & p95 Latency (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 3. 3D LiDAR RANSAC + DBSCAN + L-Shape OBB Detection
    l3 = (data.get("lidar_3d_detection") or {}).get("methods") or {}
    if l3:
        tex_rows = []
        for k, lbl in (
            ("aabb", "Axis-Aligned 3D Box (AABB)"),
            ("pca_obb", "PCA Oriented 3D Box"),
            ("lshape_obb", "\\textbf{Search-Based L-Shape OBB (Ours)}"),
        ):
            if k not in l3:
                continue
            m = l3[k]
            tex_rows.append(
                f"{lbl} & {m['mean_iou_3d']:.3f} & {m['mean_iou_bev']:.3f} & "
                f"{m['mean_yaw_err_deg']:.2f}$^\\circ$ & {m['f1_3d_at_05']:.3f} & {m['ap_bev_at_05']:.3f} \\\\"
            )
        p = out_dir / "tab_3d_lidar_lshape.tex"
        p.write_text(_wrap_table(
            "3D spinning-LiDAR detection pipeline (sloped RANSAC ground removal + KD-Tree DBSCAN + L-Shape vs.\\ PCA vs.\\ AABB).",
            "tab:3d_lidar_lshape",
            "lccccc",
            "3D Box Fitter & 3D IoU $\\uparrow$ & BEV IoU $\\uparrow$ & Yaw Error $\\downarrow$ & F1@0.5 $\\uparrow$ & BEV AP@0.5 $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 4. 6-DoF LiDAR-Camera SE(3) Extrinsic Calibration
    lc = (data.get("lidar_camera_extrinsic_calib") or {}).get("methods") or {}
    if lc:
        tex_rows = []
        for k, lbl in (
            ("uncalibrated", "Uncalibrated Initial Pose"),
            ("l2_gauss_newton", "L2 Gauss-Newton on SE(3)"),
            ("gnc_se3_irls", "\\textbf{GNC-IRLS Robust SE(3) (Ours)}"),
        ):
            if k not in lc:
                continue
            m = lc[k]
            tex_rows.append(
                f"{lbl} & {m['mean_rot_err_deg']:.4f}$^\\circ$ & {m['mean_trans_err_m']*100:.2f} & "
                f"{m['mean_true_inlier_reproj_px']:.2f} & {m['frustum_2d_3d_match_acc']*100:.1f}\\% \\\\"
            )
        p = out_dir / "tab_lidar_cam_calib.tex"
        p.write_text(_wrap_table(
            "6-DoF LiDAR--camera extrinsic calibration on $\\mathrm{SE}(3)$ under gross 2D--3D correspondence outliers.",
            "tab:lidar_cam_calib",
            "lcccc",
            "Estimator & Rot. Error $\\downarrow$ & Trans. Error (cm) $\\downarrow$ & Inlier Reproj. (px) $\\downarrow$ & Frustum Acc. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 5. 3D Multi-Res NDT vs Point-to-Point ICP Registration
    ndt = (data.get("ndt_3d_registration") or {}).get("methods") or {}
    if ndt:
        tex_rows = []
        for k, lbl in (
            ("unaligned_init", "Unaligned Initial Odometry"),
            ("point_to_point_icp_3d", "3D Point-to-Point ICP"),
            ("multires_3d_ndt_se3", "\\textbf{Multi-Resolution 3D NDT (Ours)}"),
        ):
            if k not in ndt:
                continue
            m = ndt[k]
            tex_rows.append(
                f"{lbl} & {m['mean_trans_err_m']*100:.2f} & {m['mean_rot_err_deg']:.3f}$^\\circ$ & "
                f"{m['convergence_rate_lt_0p25m']*100:.0f}\\% & {m['mean_iterations']:.1f} \\\\"
            )
        p = out_dir / "tab_3d_ndt_icp.tex"
        p.write_text(_wrap_table(
            "3D point-cloud registration under dynamic urban clutter: multi-resolution Gaussian voxel NDT vs.\\ 3D point-to-point ICP.",
            "tab:3d_ndt_icp",
            "lcccc",
            "Registration Method & Trans. Error (cm) $\\downarrow$ & Rot. Error $\\downarrow$ & Conv. ($<0.25$m) $\\uparrow$ & Mean Iters",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 6. Monocular 3D Epipolar Visual Odometry
    vo = (data.get("epipolar_3d_vo") or {}).get("methods") or {}
    if vo:
        tex_rows = []
        for k, lbl in (
            ("unnormalized_8pt_ols", "Unnormalized 8-Pt OLS"),
            ("normalized_8pt_no_ransac", "Hartley 8-Pt (No RANSAC)"),
            ("ransac_epipolar_cheirality_vo", "\\textbf{Hartley 8-Pt + RANSAC + Cheirality}"),
        ):
            if k not in vo:
                continue
            m = vo[k]
            tex_rows.append(
                f"{lbl} & {m['mean_rot_err_deg']:.3f}$^\\circ$ & {m['mean_trans_angle_err_deg']:.2f}$^\\circ$ & "
                f"{m['median_inlier_sampson_px']:.3f} & {m['trajectory_ate_m']:.3f} \\\\"
            )
        p = out_dir / "tab_3d_epipolar_vo.tex"
        p.write_text(_wrap_table(
            "Monocular 3D visual odometry under 18\\% feature mismatch outliers using Hartley normalization, RANSAC, and cheirality disambiguation.",
            "tab:3d_epipolar_vo",
            "lcccc",
            "VO Pipeline & Rot. Error $\\downarrow$ & Trans. Dir. Err $\\downarrow$ & Sampson Err (px) $\\downarrow$ & Scale-Aligned ATE (m) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 7. Real-Time Deadline Control (VFF-RLS+PI) & Async Ring-Buffer Pipeline
    dl = data.get("deadline_controller_summary") or {}
    ap = (data.get("async_realtime_pipeline") or {}).get("summary") or []
    if dl:
        tex_rows = []
        for k, lbl in (
            ("uncontrolled_full", "Uncontrolled Full (Sync)"),
            ("bang_bang_legacy", "Bang-Bang Legacy"),
            ("static_cap_4", "Static Cap ($k=4$)"),
            ("ew_rls_pi_controller", "\\textbf{VFF-RLS + PI Controller (Ours)}"),
        ):
            if k not in dl:
                continue
            r = dl[k]
            tex_rows.append(
                f"{lbl} & {r['timely_rate_mean']*100:.1f}\\% & {r['p95_ms_mean']:.2f} & "
                f"{r['p99_ms_mean']:.2f} & {r['urgent_coverage_rate_mean']*100:.1f}\\% & {r['crop_oscillation_mean_mean']:.2f} \\\\"
            )
        for ar in ap:
            if ar.get("architecture") == "async_ring_adaptive_ours":
                tex_rows.append(
                    f"\\textbf{{OS-Threaded Async Ring + VFF-RLS}} & {ar['timely_rate']*100:.1f}\\% & "
                    f"{ar['e2e_aoi_p95_ms']:.2f} & {ar['e2e_aoi_max_ms']:.2f} & -- & -- \\\\"
                )
        p = out_dir / "tab_async_deadline_ctrl.tex"
        p.write_text(_wrap_table(
            "Closed-loop real-time deadline enforcement (33.3\\,ms / 30\\,Hz SLA) under $+10.5$\\,ms thermal shift and OS-threaded ring-buffer pipelining.",
            "tab:async_deadline_ctrl",
            "lccccc",
            "Runtime Strategy & Timely Rate $\\uparrow$ & p95 (ms) $\\downarrow$ & p99/Max (ms) $\\downarrow$ & Urgent Cov. $\\uparrow$ & Cap Jitter $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 8. Edge Quantization Roofline & Operator-Fusion Static Memory-Arena Compiler
    comp = (data.get("tensor_compiler_fusion") or {}).get("modes") or {}
    qsum = (data.get("edge_quantization_roofline") or {}).get("quantization_summary") or []
    if comp:
        tex_rows = []
        for k, lbl in (
            ("eager_unfused_no_reuse", "Eager Unfused (No Arena Reuse)"),
            ("fused_ops_no_arena_reuse", "Operator-Fused (No Reuse)"),
            ("fused_plus_liveness_arena", "\\textbf{Fused + Liveness Memory Arena (Ours)}"),
        ):
            if k not in comp:
                continue
            m = comp[k]
            tex_rows.append(
                f"{lbl} & {m['peak_activation_kb']:.0f} & {m['n_kernel_launches']} & "
                f"{m['total_dram_traffic_mb']:.2f} & {m['arithmetic_intensity_flops_per_byte']:.2f} & {m['edge_latency_ms']:.3f} \\\\"
            )
        p = out_dir / "tab_edge_quant_compiler.tex"
        p.write_text(_wrap_table(
            "Edge inference compiler passes (Conv+BN+ReLU fusion + static liveness arena packing; algebraic max error $<10^{-14}$).",
            "tab:edge_quant_compiler",
            "lccccc",
            "Compiler Pass & Peak SRAM (KB) $\\downarrow$ & Kernels $\\downarrow$ & DRAM (MB) $\\downarrow$ & AI (FLOPs/B) $\\uparrow$ & Latency (ms) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 9. Probabilistic IMM + Social Attention Trajectory Forecasting
    imm = data.get("imm_probabilistic_forecasting") or {}
    soc = (data.get("social_attention_forecasting") or {}).get("summary") or []
    if imm or soc:
        tex_rows = []
        for k, lbl in (
            ("cv_baseline", "Constant Velocity (CV)"),
            ("imm_raw", "3-Mode IMM Kalman (CV/CA/CT)"),
            ("imm_conformal", "\\textbf{3-Mode IMM + Calibrated Bounds}"),
        ):
            if k in imm:
                m = imm[k]
                tex_rows.append(
                    f"{lbl} & {m['ADE_m']:.2f} & {m['FDE_m']:.2f} & {m['gaussian_nll']:.2f} & {m['empirical_coverage']*100:.1f}\\% \\\\"
                )
        for srow in soc:
            if srow.get("model") in ("non_social_ego_mlp", "social_attention_transformer_ours", "social_attention_transformer"):
                lbl = "\\textbf{Social Attention Transformer (Ours)}" if "social_attention" in srow["model"] else "Non-Social Ego MLP"
                tex_rows.append(
                    f"{lbl} & {srow['ADE_m']:.2f} & {srow['FDE_m']:.2f} & {srow['Gaussian_NLL']:.2f} & -- \\\\"
                )
        if tex_rows:
            p = out_dir / "tab_imm_social_forecast.tex"
            p.write_text(_wrap_table(
                "Road-agent motion prediction comparing 3-mode IMM Kalman filtering and multi-agent Social Attention Transformer (2.0\\,s horizon).",
                "tab:imm_social_forecast",
                "lcccc",
                "Forecaster & ADE (m) $\\downarrow$ & FDE (m) $\\downarrow$ & Gaussian NLL $\\downarrow$ & 90\\% Cov.",
                tex_rows,
            ), encoding="utf-8")
            written.append(str(p))

    # 10. Classical Autonomous Driving Motion Planning Suite
    ha_list = (data.get("hybrid_astar_parking") or {}).get("summary") or []
    fr_list = (data.get("frenet_lattice_overtake") or {}).get("summary") or []
    nmpc = data.get("bicycle_nmpc_avoidance") or {}
    if ha_list or fr_list or nmpc:
        tex_rows = []
        ha_map = {r.get("planner"): r for r in ha_list} if isinstance(ha_list, list) else {}
        if "kinodynamic_hybrid_astar_ours" in ha_map:
            hc = ha_map["kinodynamic_hybrid_astar_ours"]
            ha_ok = "100\\%" if hc.get("success") else "0\\%"
            tex_rows.append(
                f"Hybrid A* (Curbside Parking) & {ha_ok} & {int(hc.get('obb_collisions', 0))} coll. & "
                f"{hc.get('path_length_m', 0.0):.1f}\\,m / $\\kappa\\le${hc.get('max_curvature_inv_m', 0.0):.2f} & {hc.get('solve_ms', 0.0):.1f} \\\\"
            )
        fr_map = {r.get("planner"): r for r in fr_list} if isinstance(fr_list, list) else {}
        if "werling_frenet_lattice_ours" in fr_map:
            fc = fr_map["werling_frenet_lattice_ours"]
            fr_ok = "100\\%" if fc.get("overtook_slow_truck") else "0\\%"
            tex_rows.append(
                f"Frenet Optimal Lattice (Curved Overtake) & {fr_ok} & {fc.get('min_obstacle_clearance_m', 0.0):.2f}\\,m & "
                f"$a_{{lat}}\\le${fc.get('max_lat_accel_mps2', 0.0):.2f}\\,m/s$^2$ & {fc.get('mean_solve_ms', 0.0):.2f} \\\\"
            )
        if nmpc:
            nmpc_ok = "100\\%" if nmpc.get("completed_overtake") else "0\\%"
            min_cl = min(float(nmpc.get("min_stalled_clearance_m", 0.0)), float(nmpc.get("min_vru_clearance_m", 0.0)))
            tex_rows.append(
                f"Kinematic Bicycle NMPC (2D Avoidance) & {nmpc_ok} & {min_cl:.2f}\\,m & "
                f"$a_{{lat}}\\le${nmpc.get('max_lateral_accel_mps2', 0.0):.2f}\\,m/s$^2$ & {nmpc.get('runtime_ms', nmpc.get('mean_solve_ms', 0.0)):.2f} \\\\"
            )
        ptc = (data.get("lateral_path_tracking") or {}).get("controllers") or {}
        if "discrete_lqr_ff" in ptc and "pure_pursuit" in ptc:
            lqr = ptc["discrete_lqr_ff"]
            pp = ptc["pure_pursuit"]
            lqr_ok = "100\\%" if lqr.get("completed_path") else "0\\%"
            tex_rows.append(
                f"\\textbf{{DARE LQR + FF Tracker (vs.\\ Pure Pursuit)}} & {lqr_ok} & "
                f"CTE {lqr['steady_state_rmse_cte_m']*100:.1f}\\,cm (vs.\\ {pp['steady_state_rmse_cte_m']*100:.1f}\\,cm) & "
                f"$\\rho={lqr['closed_loop_spectral_radius']:.3f}<1$ & {lqr['mean_solve_us']/1000.0:.3f} \\\\"
            )
        if tex_rows:
            p = out_dir / "tab_classical_planning.tex"
            p.write_text(_wrap_table(
                "Classical autonomous driving motion planning benchmarks across curbside parking, curved-road overtaking, and dynamic obstacle avoidance.",
                "tab:classical_planning",
                "lcccc",
                "Planner \\& Scenario & Success $\\uparrow$ & Safety / Clearance & Kinematic Bound & Runtime (ms)",
                tex_rows,
            ), encoding="utf-8")
            written.append(str(p))

    # 11. Zero-Oracle V2I Blind-Spot Fusion & Adaptive Signal Control
    sig = data.get("adaptive_signal_control") or []
    if sig:
        tex_rows = []
        for r in sig:
            bold = r["controller"] == "safety_aware_max_pressure" and r["perception_mode"] == "cooperative_v2i"
            lbl = f"\\textbf{{{_tex_escape(r['label'])}}}" if bold else _tex_escape(r["label"])
            tex_rows.append(
                f"{lbl} & {r['mean_delay_s_per_veh_mean']:.2f} $\\pm$ {r['mean_delay_s_per_veh_std']:.2f} & "
                f"{r['p95_queue_veh_mean']:.1f} & {r['throughput_vph_mean']:.0f} & {r['vru_violation_rate_mean']*100:.1f}\\% \\\\"
            )
        p = out_dir / "tab_v2i_signal_control.tex"
        p.write_text(_wrap_table(
            "Perception-driven adaptive traffic signal control: vehicle delay vs.\\ occluded pedestrian clearance safety (5-seed CRN).",
            "tab:v2i_signal_control",
            "lcccc",
            "Signal Controller & Mean Delay (s/veh) $\\downarrow$ & p95 Queue $\\downarrow$ & Thru (veh/h) $\\uparrow$ & VRU Viol. $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 12. End-to-End 5-Layer Autonomous Driving & Cooperative Corridor Ablation
    e2e = (data.get("ad_corridor_integration_e2e") or {}).get("summary") or []
    if e2e:
        labels_e2e = {
            "ego_only_fixed_signal": "Ego-Only + Static Compute + Fixed Signal",
            "v2i_fixed_signal": "V2I Binary Fusion + Static Compute + Fixed Signal",
            "drivesense_full_integrated": "\\textbf{DriveSense-X Full 5-Layer Stack (Ours)}",
        }
        tex_rows = []
        for r in e2e:
            lbl = labels_e2e.get(r["mode"], _tex_escape(r["mode"]))
            tex_rows.append(
                f"{lbl} & {r['blind_spot_recovery_rate_mean']*100:.1f}\\% & {r['peak_decel_mps2_mean']:.2f} & "
                f"{r['timely_rate_30hz_mean']*100:.1f}\\% & {r['p95_latency_ms_mean']:.1f} & {r['total_queue_delay_veh_s_mean']:.1f} \\\\"
            )
        p = out_dir / "tab_ad_corridor_e2e.tex"
        p.write_text(_wrap_table(
            "End-to-end 5-layer autonomous driving \\& cooperative corridor ablation (6 paired seeds, 30\\,Hz deadline, 5.8\\,kbps binary ETSI CPM).",
            "tab:ad_corridor_e2e",
            "lccccc",
            "System Stack & Blind-Spot Rec. $\\uparrow$ & Peak Brake (m/s$^2$) $\\downarrow$ & 30\\,Hz Timely $\\uparrow$ & p95 (ms) $\\downarrow$ & Queue Delay (veh$\\cdot$s) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 13. Real BDD100K 100-Sequence Occlusion Stratification & Failure Diagnostics
    bfd = data.get("bdd100k_failure_diagnostics") or {}
    occ_s = bfd.get("occlusion_stratification") or {}
    if occ_s:
        oc = occ_s["occluded"]
        un = occ_s["unoccluded"]
        ms = bfd.get("consecutive_miss_streaks") or {}
        tex_rows = [
            f"Unoccluded GT Boxes & {un['gt_count']:,} ({(1.0 - occ_s['occluded_gt_fraction'])*100:.1f}\\%) & {un['high_conf_recall']*100:.1f}\\% & +{un['low_conf_gain']*100:.1f}\\,pp & {un['all_conf_recall']*100:.1f}\\% \\\\",
            f"\\textbf{{Occluded GT Boxes}} & {oc['gt_count']:,} ({occ_s['occluded_gt_fraction']*100:.1f}\\%) & {oc['high_conf_recall']*100:.1f}\\% & \\textbf{{+{oc['low_conf_gain']*100:.1f}\\,pp}} & {oc['all_conf_recall']*100:.1f}\\% \\\\",
            f"Miss-Streak p95 (All vs.\\ High-Conf) & {ms.get('all_conf_ge5_count', 0):,} vs.\\ {ms.get('high_conf_ge5_count', 0):,} ($\\ge 5$f) & {ms.get('high_conf_p95_frames', 0):.0f}\\,f & -{ms.get('p95_streak_reduction_pct', 0):.1f}\\% & \\textbf{{{ms.get('all_conf_p95_frames', 0):.0f}\\,f}} \\\\",
        ]
        p = out_dir / "tab_bdd_failure_modes.tex"
        p.write_text(_wrap_table(
            "Real BDD100K occlusion root-cause audit across 220,558 GT boxes (100 RTX A6000 sequences): 69.4\\% of objects are occluded.",
            "tab:bdd_failure_modes",
            "lcccc",
            "Failure Slice & Support & High-Conf Rec./Gap & Low-Conf Gain & Final Cascade",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 14. Controlled 4-Regime Classical MOT Tracker Stress Ablation
    tsa = (data.get("tracker_stress_ablation") or {}).get("overall_summary") or []
    if tsa:
        t_lbl = {
            "single_thresh_sort": "Single-Threshold SORT (High-Conf Only)",
            "native_bytetrack": "ByteTrack (2-Stage Low-Conf Cascade)",
            "native_ocsort": "OC-SORT (Observation-Centric Inertia)",
            "native_botsort_full_reid": "BoT-SORT (CMC + Always-On ReID)",
            "drivesense_selective_ours": "\\textbf{DriveSense-X Selective (CMC + On-Demand ReID)}",
        }
        tex_rows = []
        for r in tsa:
            lbl = t_lbl.get(r["tracker"], _tex_escape(r["tracker"]))
            tex_rows.append(
                f"{lbl} & {r['mean_mota']:.4f} & {r['mean_idf1']:.4f} & {r['total_idsw']} & {r['total_fp']} & {r['total_encoded_crops']:,} \\\\"
            )
        p = out_dir / "tab_tracker_stress_ablation.tex"
        p.write_text(_wrap_table(
            "Controlled 4-regime MOT stress ablation (partial occlusion, ambiguous crossing, dashcam shake, glare clutter).",
            "tab:tracker_stress_ablation",
            "lccccc",
            "Tracker & Mean MOTA $\\uparrow$ & Mean IDF1 $\\uparrow$ & Total IDSW $\\downarrow$ & Glare FP $\\downarrow$ & ReID Crops $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 15. Classical 3D Camera-LiDAR Fusion & Extrinsic Drift Recovery
    clf = (data.get("camera_lidar_fusion") or {}).get("methods") or {}
    if clf:
        tex_rows = []
        for k, lbl in (
            ("camera_only_monocular", "Camera-Only Monocular BEV"),
            ("lidar_only_lshape_3d", "LiDAR-Only 3D L-Shape OBB"),
            ("camera_lidar_calibrated_fusion", "\\textbf{Calibrated Camera--LiDAR Fusion (Ours)}"),
        ):
            if k not in clf:
                continue
            m = clf[k]
            far_s = f"{m['far_35_55m_err_m']:.2f}" if m.get("far_35_55m_err_m") is not None else "--"
            tex_rows.append(
                f"{lbl} & {m['mean_recall']*100:.1f}\\% & {m['mean_semantic_acc']*100:.1f}\\% & "
                f"{m['mean_pos_err_m']:.2f} & {m['near_0_20m_err_m']:.2f} & {far_s} \\\\"
            )
        p = out_dir / "tab_camera_lidar_fusion.tex"
        p.write_text(_wrap_table(
            "3D Camera--LiDAR frustum Hungarian fusion vs.\\ single-modality baselines across near (0--20\\,m) and far (35--55\\,m) road ranges.",
            "tab:camera_lidar_fusion",
            "lccccc",
            "Modality & Recall $\\uparrow$ & Semantic Acc. $\\uparrow$ & Overall Err (m) $\\downarrow$ & Near Err (m) $\\downarrow$ & Far Err (m)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 16. TensorRT-Style KL-Divergence INT8 Calibration & Edge Micro-Batching
    erp = data.get("edge_runtime_profiler") or {}
    kl_schemes = (erp.get("int8_calibration") or {}).get("schemes") or []
    if kl_schemes:
        tex_rows = []
        for s in kl_schemes:
            bold = s["method"] == "int8_kl_entropy_trt"
            lbl = f"\\textbf{{{_tex_escape(s['label'])}}}" if bold else _tex_escape(s["label"])
            tex_rows.append(
                f"{lbl} & {s['clip_threshold']:.2f} & {s['bulk_activation_sqnr_db']:.2f} & "
                f"{s['embedding_cosine_fidelity']:.4f} & {s['score_mae']:.4f} & {s['reid_auroc']:.4f} \\\\"
            )
        p = out_dir / "tab_ptq_kl_calibration.tex"
        p.write_text(_wrap_table(
            "TensorRT-style KL-divergence INT8 activation calibration on heavy-tailed ViT/DINOv2 road-crop features.",
            "tab:ptq_kl_calibration",
            "lccccc",
            "Calibration Method & Clip $T$ & Bulk SQNR (dB) $\\uparrow$ & Cos. Fid. $\\uparrow$ & Score MAE $\\downarrow$ & ReID AUROC $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 17. Real RTX A6000 BDD100K Official Oracle Decomposition & 6-Pair Prior-Shift Rescue
    bdd_deep = data.get("bdd100k_deep_diagnostics") or {}
    mech_pairs = bdd_deep.get("prior_shift_mechanistic_pairs") or []
    oracle_groups = bdd_deep.get("oracle_error_decomposition") or {}
    if mech_pairs:
        tex_rows = []
        for r in mech_pairs:
            bold = r["label"] in ("D1 BCE Selective", "V2 Win Selective")
            lbl = f"\\textbf{{{_tex_escape(r['label'])}}}" if bold else _tex_escape(r["label"])
            tex_rows.append(
                f"{lbl} & {r['raw_accept_rate']*100:.1f}\\% $\\rightarrow$ {r['corrected_accept_rate']*100:.1f}\\% & "
                f"{r['rejected_pairs_reduction_pct']:.1f}\\% & "
                f"{r['new_tracks_reduction_pct']:.1f}\\% & "
                f"{r['delta_human_hota']:+.4f} & {r['delta_vehicle_hota']:+.4f} \\\\"
            )
        if oracle_groups.get("HUMAN"):
            og_h = oracle_groups["HUMAN"]
            og_v = oracle_groups.get("VEHICLE", {})
            tex_rows.append("\\midrule")
            tex_rows.append(
                f"\\textit{{Oracle Ceiling (HUMAN / VEH)}} & "
                f"Det.~Err: {og_h['detector_share_of_total_error_pct']:.1f}\\% / "
                f"{og_v.get('detector_share_of_total_error_pct', 0.0):.1f}\\% & "
                f"Assoc.: +{og_h['association_headroom_c1_minus_full']:.4f} & "
                f"FP Pen.: {og_h['fp_penalty_c2_minus_c1']:.4f} & "
                f"{og_h['real_full_heuristic_hota']:.4f} & {og_h['oracle_c1_keep_fp_hota']:.4f} \\\\"
            )
        p = out_dir / "tab_bdd_oracle_and_mechanistic.tex"
        p.write_text(_wrap_table(
            "Real RTX A6000 BDD100K (100 dev sequences, 20,030 frames) mechanistic prior-shift association rescue and official Keep-FP/Drop-FP Oracle error decomposition.",
            "tab:bdd_oracle_mechanistic",
            "lccccc",
            "Model / Diagnostic & Online Accept Rate & False Rej. $\\downarrow$ & New-Track $\\downarrow$ & $\\Delta\\mathrm{HOTA}_H$ & $\\Delta\\mathrm{HOTA}_V$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 18. Real-Pixel Pyramidal LK RANSAC CMC, Cooperative Occupancy Grid & EDT A* + LQR Navigation
    vcmc_full = data.get("visual_pixel_cmc") or {}
    vcmc = vcmc_full.get("methods") or {}
    occ_m = (data.get("bev_occupancy_grid") or {}).get("methods") or {}
    gan_m = (data.get("grid_astar_navigation") or {}).get("methods") or {}
    if vcmc or occ_m or gan_m:
        tex_rows = []
        for k, lbl in (
            ("zero_cmc_raw", "Pixel CMC: Zero CMC (Uncompensated)"),
            ("mean_optical_flow", "Pixel CMC: Naive Mean Optical Flow"),
            ("ransac_pyramidal_lk_ours", "\\textbf{Pixel CMC: Pyr.~LK + RANSAC (Ours)}"),
        ):
            if k in vcmc:
                m = vcmc[k]
                rt_s = f"{vcmc_full.get('mean_cmc_ms_per_frame', 0.0):.1f}\\,ms" if k != "zero_cmc_raw" else "0.0\\,ms"
                tex_rows.append(
                    f"{lbl} & Shift RMSE {m['shift_rmse_px']:.3f}\\,px & Max {m['shift_max_err_px']:.2f}\\,px & "
                    f"IDSW {m['id_switches']} & {rt_s} \\\\"
                )
        if occ_m:
            tex_rows.append("\\midrule")
            for k, lbl in (
                ("naive_static_accum", "BEV Grid: Static Accumulation (No Ray-Carving)"),
                ("ego_bayesian_raycast", "BEV Grid: Ego Bresenham Log-Odds"),
                ("cooperative_v2i_log_odds_ours", "\\textbf{BEV Grid: Coop $L_{\\text{ego}}+L_{\\text{rsu}}$ + EDT (Ours)}"),
            ):
                if k in occ_m:
                    m = occ_m[k]
                    sh_s = f"Shadow {m['mean_unknown_shadow_pct']:.1f}\\%" if "mean_unknown_shadow_pct" in m else "--"
                    iou_s = f"IoU {m['mean_occ_iou']:.3f}" if "mean_occ_iou" in m else "--"
                    tex_rows.append(
                        f"{lbl} & VRU Rec.~{m['occluded_vru_recall']*100:.1f}\\% & "
                        f"Ghost {m['mean_ghost_fp_cells']:.1f} & "
                        f"{sh_s} & {iou_s} \\\\"
                    )
        if gan_m:
            tex_rows.append("\\midrule")
            for k, lbl in (
                ("ego_only_astar_edt", "Nav: Ego-Only Occupancy + EDT A* + LQR"),
                ("coop_astar_lethal_only", "Nav: Coop Binary A* (No EDT) + LQR"),
                ("coop_astar_edt_spline_lqr", "\\textbf{Nav: Coop EDT A* + Spline + DARE LQR (Ours)}"),
            ):
                if k in gan_m:
                    m = gan_m[k]
                    col_s = "COLLISION" if m["vru_collision"] else "0 Coll."
                    tex_rows.append(
                        f"{lbl} & VRU Clr.~{m['min_vru_clearance_m']:+.2f}\\,m & {col_s} & "
                        f"CTE {m['lqr_cte_rmse_m']*100:.2f}\\,cm & {m['astar_runtime_ms']:.2f}\\,ms \\\\"
                    )
        p = out_dir / "tab_pixel_cmc_and_occupancy_nav.tex"
        p.write_text(_wrap_table(
            "End-to-end pure-CS classical vision, Bayesian log-odds occupancy mapping, and closed-loop EDT A* + Cubic Spline + DARE LQR navigation benchmarks.",
            "tab:pixel_cmc_occupancy_nav",
            "lcccc",
            "Subsystem \\& Method & Primary Metric & Secondary Metric & Safety / Precision & Runtime / IoU",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 19. Live CPU Systems Kernel Microbenchmarks
    cpuk = data.get("cpu_systems_kernels") or {}
    if cpuk.get("pairwise_iou_vectorization"):
        tex_rows = []
        iou_k = cpuk.get("pairwise_iou_vectorization") or []
        if iou_k:
            last = iou_k[-1]
            tex_rows.append(
                f"Pairwise Box IoU (Python Loop vs.~NumPy SIMD) & ${last['n_objects']}\\times{last['n_objects']}$ & "
                f"{last['python_loop_ms']:.2f}\\,ms & {last['simd_numpy_ms']:.2f}\\,ms & "
                f"\\textbf{{{last['speedup_x']:.1f}$\\times$}} (diff={last['max_numerical_diff']:.0e}) \\\\"
            )
        kd_k = cpuk.get("lidar_3d_spatial_indexing") or []
        if kd_k:
            last = kd_k[-1]
            tex_rows.append(
                f"3D LiDAR Radius Search ($O(N^2)$ vs.~$O(N\\log N)$ cKDTree) & {last['n_points']:,} pts & "
                f"{last['naive_o_n2_ms']:.2f}\\,ms & {last['ckdtree_o_nlogn_ms']:.2f}\\,ms & "
                f"\\textbf{{{last['speedup_x']:.1f}$\\times$}} (exact={last['exact_count_match']}) \\\\"
            )
        hung_k = cpuk.get("hungarian_assignment_scaling") or []
        if hung_k:
            last = hung_k[-1]
            hz = int(round(1e6 / max(1.0, last["solve_us"])))
            tex_rows.append(
                f"Optimal Hungarian Assignment (SciPy C $O(N^3)$) & ${last['n_tracks']}\\times{last['n_tracks']}$ & "
                f"-- & {last['solve_us']:.1f}\\,$\\mu$s & \\textbf{{{hz:,}\\,Hz}} \\\\"
            )
        v2x_k = cpuk.get("v2x_wire_codec_throughput") or {}
        if v2x_k:
            tex_rows.append(
                f"Binary ETSI CPM Codec + 256-Entry CRC-16 LUT & {v2x_k['n_objects_per_frame']} objs & "
                f"{v2x_k['json_bytes']}\\,B JSON & {v2x_k['cpm_compact_bytes']}\\,B Bin & "
                f"\\textbf{{{v2x_k['cpm_throughput_msgs_per_sec']:,.0f}\\,msg/s}} ({v2x_k['compression_ratio_compact_x']:.1f}$\\times$) \\\\"
            )
        p = out_dir / "tab_cpu_systems_kernels.tex"
        p.write_text(_wrap_table(
            "Live CPU wall-clock microbenchmarks of core DriveSense-X geometric, spatial-indexing, assignment, and binary V2X networking kernels.",
            "tab:cpu_systems_kernels",
            "lcccc",
            "Kernel \\& Algorithmic Optimization & Input Scale & Baseline & Optimized & Speedup / Throughput",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 20. Nonlinear 5-State CTRA EKF / UKF Asynchronous Multi-Sensor Fusion & Chi-Square Outlier Gating
    ctra_m = (data.get("ctra_ekf_sensor_fusion") or {}).get("methods") or {}
    if ctra_m:
        tex_rows = []
        for k, lbl in (
            ("linear_cv_kf_lidar_only", "Linear CV Kalman Filter (LiDAR Only)"),
            ("ctra_ekf_ungated", "5-State CTRA EKF (LiDAR+Radar+Cam, No Gating)"),
            ("ctra_ekf_chi2_gated_ours", "\\textbf{5-State CTRA EKF + $\\chi^2$ Gating (Ours)}"),
            ("ctra_ukf_chi2_gated_ours", "\\textbf{5-State CTRA UKF (11 Sigma) + $\\chi^2$ (Ours)}"),
        ):
            if k not in ctra_m:
                continue
            m = ctra_m[k]
            out_s = f"{m['outlier_recall_pct']:.0f}\\%" if "outlier_recall_pct" in m else "--"
            tex_rows.append(
                f"{lbl} & {m['pos_rmse_m']:.3f} & {m['vel_rmse_mps']:.3f} & "
                f"{m['yaw_rmse_deg']:.2f}$^\\circ$ & {m['lidar_nis_within_95_pct']:.1f}\\% & {out_s} \\\\"
            )
        p = out_dir / "tab_ctra_ekf_sensor_fusion.tex"
        p.write_text(_wrap_table(
            "Nonlinear 5-state CTRA Extended and Unscented Kalman Filters fusing asynchronous 20\\,Hz LiDAR, 10\\,Hz Polar Doppler Radar, and 5\\,Hz Camera heading under 8\\% multipath outlier injection.",
            "tab:ctra_ekf_fusion",
            "lccccc",
            "State Estimator & Pos.~RMSE (m) $\\downarrow$ & Vel.~RMSE (m/s) $\\downarrow$ & Yaw RMSE $\\downarrow$ & 95\\% NIS Cons. & Outlier Rec.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 21. Monocular Pinhole IPM Homography & RANSAC Quadratic Lane Fitting
    ipm_m = (data.get("ipm_lane_perception") or {}).get("methods") or {}
    if ipm_m:
        tex_rows = []
        for k, lbl in (
            ("naive_ols_quadratic", "IPM + Naive OLS Quadratic Fit (Glare-Corrupted)"),
            ("ransac_quadratic_ipm_ours", "\\textbf{IPM + 3-Pt RANSAC Quadratic Fit (Ours)}"),
        ):
            if k not in ipm_m:
                continue
            m = ipm_m[k]
            rt_s = f"{m['mean_runtime_ms_per_frame']:.1f}\\,ms" if "mean_runtime_ms_per_frame" in m else "--"
            tex_rows.append(
                f"{lbl} & {m['ego_lat_offset_rmse_m']*100:.2f}\\,cm & "
                f"{m['corridor_centerline_rmse_m']*100:.1f}\\,cm & "
                f"{m['curvature_mae_1pm']:.5f} & {rt_s} \\\\"
            )
        p = out_dir / "tab_ipm_lane_perception.tex"
        p.write_text(_wrap_table(
            "Monocular pinhole Inverse Perspective Mapping (IPM) and 3-point RANSAC quadratic lane-curve fitting under road glare streaks and occluding traffic (zero OpenCV).",
            "tab:ipm_lane_perception",
            "lcccc",
            "Lane Estimator & Ego Lat.~RMSE $\\downarrow$ & Corridor RMSE $\\downarrow$ & Curvature MAE ($\\mathrm{m}^{-1}$) & CPU Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # Write concise Markdown summary
    md_path = out_dir / "CORE_BENCHMARK_TABLES_SUMMARY.md"
    md_lines = [
        "# DriveSense-X Core Verified Benchmark Tables Summary",
        "",
        f"- Source report: `{src.name}`",
        f"- Auto-generated `booktabs` LaTeX tables: `{len(written)}`",
        "",
        "| # | Table File |",
        "|---:|---|",
    ]
    for idx, wp in enumerate(written, 1):
        md_lines.append(f"| {idx} | `{Path(wp).name}` |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "protocol": "drivesense-core-table-export-v2",
        "tables_written": written,
        "tables_count": len(written),
        "markdown_summary": str(md_path),
    }
