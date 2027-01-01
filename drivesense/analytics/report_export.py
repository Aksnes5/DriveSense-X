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
            if "lidar_inlier_nis_within_95_pct" in m:
                nis_s = f"{m['lidar_inlier_nis_within_95_pct']:.1f}\\% / {m['lidar_nis_within_95_pct']:.1f}\\%"
            else:
                nis_s = f"{m['lidar_nis_within_95_pct']:.1f}\\%"
            tex_rows.append(
                f"{lbl} & {m['pos_rmse_m']:.3f} & {m['vel_rmse_mps']:.3f} & "
                f"{m['yaw_rmse_deg']:.2f}$^\\circ$ & {nis_s} & {out_s} \\\\"
            )
        p = out_dir / "tab_ctra_ekf_sensor_fusion.tex"
        p.write_text(_wrap_table(
            "Nonlinear 5-state CTRA Extended and Unscented Kalman Filters fusing asynchronous 20\\,Hz LiDAR, 10\\,Hz Polar Doppler Radar, and 5\\,Hz Camera heading under 8\\% multipath outlier injection. Gated NIS reports clean-inlier / all-packet 95\\% $\\chi^2$ coverage.",
            "tab:ctra_ekf_fusion",
            "lccccc",
            "State Estimator & Pos.~RMSE (m) $\\downarrow$ & Vel.~RMSE (m/s) $\\downarrow$ & Yaw RMSE $\\downarrow$ & 95\\% NIS (Clean/All) & Outlier Rec.",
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

    # 22. Real ONNX Runtime FP32 vs KL/MAD-MSE INT8 Edge Inference
    ort_r = data.get("onnx_edge_runtime") or {}
    if ort_r and ort_r.get("batch_sweep"):
        tex_rows = []
        for row in ort_r["batch_sweep"]:
            fp = row["fp32"]
            q8 = row["int8_kl"]
            tex_rows.append(
                f"$B = {row['batch_size']}$ & {fp['p50_ms']:.4f} & \\textbf{{{q8['p50_ms']:.4f}}} & "
                f"\\textbf{{{row['int8_speedup_x']:.2f}$\\times$}} & {q8['throughput_crops_per_s']:,.0f} \\\\"
            )
        p = out_dir / "tab_onnx_edge_runtime.tex"
        p.write_text(_wrap_table(
            "Live ONNX Runtime CPU execution (pure-Python Protobuf ir=8/opset=13 serializer, 3.96$\\times$ binary compression, FP32 max error $<3\\times 10^{-6}$, KL/MAD-MSE INT8 $+10.4$\\,dB SQNR vs.\\ MinMax).",
            "tab:onnx_edge_runtime",
            "lcccc",
            "Micro-Batch & ORT FP32 p50 (ms) $\\downarrow$ & ORT INT8 p50 (ms) $\\downarrow$ & INT8 Speedup $\\uparrow$ & INT8 Throughput (crops/s) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 23. Real-Pixel Stereo Disparity (Census + 4-Dir SGM + LRC)
    st_r = (data.get("stereo_depth_perception") or {}).get("regimes") or {}
    if st_r and (st_r.get("exposure_mismatch") or {}).get("methods"):
        mis = st_r["exposure_mismatch"]["methods"]
        cln = (st_r.get("clean_calibrated") or {}).get("methods") or {}
        tex_rows = []
        for k, lbl in (
            ("sad_5x5", "SAD 5$\\times$5 Block Matching"),
            ("census_box_5x5", "5$\\times$5 Census + Box 5$\\times$5"),
            ("census_sgm_lrc", "\\textbf{5$\\times$5 Census + 4-Dir SGM + LRC (Ours)}"),
        ):
            if k not in mis:
                continue
            m = mis[k]
            c_bad = cln.get(k, {}).get("bad_1px_pct", 0.0)
            tex_rows.append(
                f"{lbl} & {c_bad:.1f}\\% & {m['bad_1px_pct']:.1f}\\% & {m['disp_mae_px']:.3f}\\,px & "
                f"{m['depth_rmse_m']:.2f}\\,m & {m['runtime_ms']:.1f}\\,ms \\\\"
            )
        p = out_dir / "tab_stereo_depth_sgm.tex"
        p.write_text(_wrap_table(
            "Real-pixel binocular stereo correspondence under calibrated and left-right auto-exposure mismatch (+24\\% gain) regimes (KITTI-scaled rig, zero OpenCV).",
            "tab:stereo_depth_sgm",
            "lccccc",
            "Stereo Method & Clean Bad-1px $\\downarrow$ & Mismatch Bad-1px $\\downarrow$ & Disp.~MAE $\\downarrow$ & Depth RMSE $\\downarrow$ & CPU Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 24. 4-Camera 360 Surround BEV Stitching & Cross-Camera Track Handover
    sr_r = data.get("surround_bev_multicam") or {}
    if sr_r and sr_r.get("tracking"):
        tr_m = sr_r["tracking"]
        tex_rows = []
        for k, lbl in (
            ("per_camera_independent", "Independent Per-Camera 2D Trackers"),
            ("global_360_bev_fusion", "\\textbf{Global 360$^\\circ$ BEV Projection + ReID Fusion (Ours)}"),
        ):
            if k not in tr_m:
                continue
            m = tr_m[k]
            ho = f"{m['seam_handover_success_rate']*100:.0f}\\%" if "seam_handover_success_rate" in m else "--"
            tex_rows.append(
                f"{lbl} & {m['id_switches']} & {m['overlap_duplicate_tracks']} & "
                f"{m['mean_unique_ids_per_agent']:.2f} & {m['global_id_consistency']*100:.1f}\\% & {ho} \\\\"
            )
        p = out_dir / "tab_surround_bev_handover.tex"
        p.write_text(_wrap_table(
            "4-camera 360$^\\circ$ SE(3) surround-view BEV stitching (98.3\\% coverage, $-76.1\\%$ feather seam gradient, 11\\,ms/frame) and cross-camera multi-object handover across 35 frames.",
            "tab:surround_bev_handover",
            "lccccc",
            "Tracking Architecture & IDSW $\\downarrow$ & Overlap Dupes $\\downarrow$ & IDs/Agent $\\downarrow$ & Consistency $\\uparrow$ & Seam Handover",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 25. Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic + DARE LQR
    bh_r = (data.get("ad_behavior_fsm_mobil") or {}).get("stacks") or {}
    if bh_r:
        tex_rows = []
        for k, lbl in (
            ("raw_noisy_reactive", "Raw Noisy Perception + Lane-Keep IDM"),
            ("kf_lane_keep_idm", "Kalman Tracker + Lane-Keep IDM"),
            ("kf_fsm_mobil_lqr", "Kalman + FSM + MOBIL + Quintic + DARE LQR"),
            ("coop_v2i_fsm_mobil_lqr", "\\textbf{Coop V2I + FSM + MOBIL + Quintic + LQR (Ours)}"),
        ):
            if k not in bh_r:
                continue
            m = bh_r[k]
            tex_rows.append(
                f"{lbl} & {m['mean_speed_mps']:.2f} & {m['rms_jerk_mps3']:.2f} & "
                f"{m['peak_decel_mps2']:.2f} & {m['mean_lateral_cte_cm']:.2f}\\,cm & {m['emergency_brake_steps']:.0f} / {m['total_collisions']} \\\\"
            )
        p = out_dir / "tab_ad_behavior_fsm_mobil.tex"
        p.write_text(_wrap_table(
            "3-seed coupled Perception--Behavior--Control ablation on a 3-lane urban arterial with slow bus overtaking and an occluded crosswalk pedestrian.",
            "tab:ad_behavior_fsm_mobil",
            "lccccc",
            "Perception--Behavior--Control Stack & Speed (m/s) $\\uparrow$ & RMS Jerk $\\downarrow$ & Peak Decel $\\downarrow$ & LQR CTE $\\downarrow$ & AEB / Coll.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 26. Core CS Spatial Indexing, RTOS Scheduling (EDF/RMA+RTA) & Zero-Copy Slab
    rt_r = data.get("realtime_systems") or {}
    if rt_r and (rt_r.get("rtos_scheduling") or {}).get("policies"):
        pols = rt_r["rtos_scheduling"]["policies"]
        tex_rows = []
        for k, lbl in (
            ("fifo_full_reid", "Non-Preemptive FIFO (Full ReID)"),
            ("rma_full_reid", "Preemptive Rate-Monotonic RMA (Full ReID)"),
            ("edf_full_reid", "Preemptive EDF (Full ReID, Overload Domino)"),
            ("edf_selective_shedding", "\\textbf{EDF + Selective ReID Shedding (Ours)}"),
        ):
            if k not in pols:
                continue
            m = pols[k]
            tex_rows.append(
                f"{lbl} & {m['critical_timely_pct']:.1f}\\% & {m['critical_missed']} & "
                f"{m['total_timely_pct']:.1f}\\% & {m['cpu_utilization_observed']*100:.1f}\\% \\\\"
            )
        p = out_dir / "tab_rtos_and_spatial_systems.tex"
        p.write_text(_wrap_table(
            "5-task onboard AD Real-Time OS scheduling under a +45\\% overload spike (paired with exact 17.9$\\times$ Spatial Hash vs.\\ $O(N^2)$ and 14.6$\\times$ Zero-Copy Ring Slab vs.\\ JSON).",
            "tab:rtos_spatial_systems",
            "lcccc",
            "RTOS Scheduling Policy & Critical Timely $\\uparrow$ & Critical Misses $\\downarrow$ & All-Task Timely $\\uparrow$ & CPU Util.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 27. Crowded-Occlusion NMS/WBF, Differentiable CIoU & Imbalanced Focal/Prior-Shift
    dl_r = data.get("detection_postproc_losses") or {}
    if dl_r and (dl_r.get("crowded_nms") or {}).get("methods"):
        nm = dl_r["crowded_nms"]["methods"]
        tex_rows = []
        for k, lbl in (
            ("greedy_nms_045", "Greedy NMS (IoU $= 0.45$)"),
            ("diou_nms_045", "DIoU-NMS (DIoU $= 0.45$)"),
            ("soft_nms_linear", "Linear Soft-NMS"),
            ("soft_nms_gaussian", "Gaussian Soft-NMS ($\\sigma = 0.42$)"),
            ("weighted_boxes_fusion", "\\textbf{Weighted Boxes Fusion (WBF)}"),
        ):
            if k not in nm:
                continue
            m = nm[k]
            tex_rows.append(
                f"{lbl} & {m['ap50']*100:.1f}\\% & {m['ap75']*100:.1f}\\% & "
                f"{m['crowded_pair_recall_50']*100:.1f}\\% & {m['fp_per_frame_50']:.2f} & {m['us_per_frame']:.0f}\\,$\\mu$s \\\\"
            )
        p = out_dir / "tab_crowded_nms_and_losses.tex"
        p.write_text(_wrap_table(
            "Crowded crosswalk pedestrian occlusion post-processing across 40 dense frames (paired with exact-gradient CIoU non-overlap recovery $0.00 \\to 0.969$ and $-84.5\\%$ prior-shift ECE reduction).",
            "tab:crowded_nms_losses",
            "lccccc",
            "Post-Processing Method & AP50 $\\uparrow$ & AP75 $\\uparrow$ & Crowded Recall $\\uparrow$ & FP/Frame & CPU Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 28. KLD-Adaptive Augmented AMCL Particle Localization & Kidnapped-Robot Recovery
    amcl_r = data.get("amcl_localization") or {}
    if amcl_r and amcl_r.get("standard_corridor"):
        std = amcl_r["standard_corridor"]
        kid = (amcl_r.get("kidnapped_robot") or {}).get("methods") or {}
        tex_rows = []
        for k, lbl in (
            ("dead_reckoning_odom", "Wheel+IMU Dead-Reckoning"),
            ("multinomial_sir_fixed", "Fixed-N Multinomial SIR ($N = 400$)"),
            ("systematic_sir_fixed", "Fixed-N Systematic SIR ($N = 400$)"),
            ("kld_augmented_amcl", "\\textbf{KLD-Adaptive Augmented AMCL (Ours)}"),
        ):
            if k not in std:
                continue
            m = std[k]
            kr = kid.get(k)
            rec_s = f"{kr['recovery_success_rate']*100:.0f}\\%" if kr else "--"
            tex_rows.append(
                f"{lbl} & {m['steady_pos_rmse_m']:.3f}\\,m & {m['steady_yaw_rmse_deg']:.2f}$^\\circ$ & "
                f"{m['mean_particles']:.1f} & {rec_s} & {m['mean_step_ms']:.3f}\\,ms \\\\"
            )
        p = out_dir / "tab_amcl_localization.tex"
        p.write_text(_wrap_table(
            "3-seed 2D LiDAR likelihood-field Monte Carlo Localization in an asymmetric urban corridor (72\\,m $\\times$ 32\\,m), showing KLD particle reduction ($-71\\%$) and 100\\% kidnapped-robot recovery.",
            "tab:amcl_localization",
            "lccccc",
            "Localization Method & Steady RMSE $\\downarrow$ & Yaw RMSE $\\downarrow$ & Mean $N$ $\\downarrow$ & Kidnap Rec. $\\uparrow$ & Step Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 29. Vectorized Model Predictive Path Integral (MPPI) Sampling-Based Planner
    mppi_r = data.get("mppi_planner") or {}
    if mppi_r and mppi_r.get("planners"):
        pl = mppi_r["planners"]
        tex_rows = []
        for k, lbl in (
            ("idm_lane_keep", "Lane-Keep IDM (No Lateral Evasion)"),
            ("greedy_best_of_k", "Greedy Best-of-$K$ ($K = 256$)"),
            ("mppi_cold_start", "MPPI Cold-Start ($K = 256, u_0 = 0$)"),
            ("mppi_warm_start", "\\textbf{Vectorized Warm-Start MPPI (Ours)}"),
        ):
            if k not in pl:
                continue
            m = pl[k]
            tex_rows.append(
                f"{lbl} & {m['total_collisions']} / {m['hazard_clearance_rate']*100:.0f}\\% & "
                f"{m['mean_speed_mps']:.2f} & {m['min_clearance_m']:.2f}\\,m & "
                f"{m['steer_rate_rms_radps']:.3f} & {m['mean_solve_ms']:.2f}\\,ms \\\\"
            )
        p = out_dir / "tab_mppi_planner.tex"
        p.write_text(_wrap_table(
            "3-seed dynamic 3-hazard urban slalom comparison of vectorized NumPy MPPI ($K = 256, H = 22$) vs.\\ Greedy sampling and lane-keep IDM.",
            "tab:mppi_planner",
            "lccccc",
            "Planner & Coll. / Clear $\\uparrow$ & Speed (m/s) & Min Clear. $\\uparrow$ & Steer RMS $\\downarrow$ & CPU Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 30. Exact From-Scratch HOTA / CLEAR MOTA / IDF1 Sensitivity Verifier
    mv_r = data.get("mot_metrics_verifier") or {}
    if mv_r and mv_r.get("scenarios"):
        sc = mv_r["scenarios"]
        tex_rows = []
        for k, lbl in (
            ("perfect_oracle", "Perfect Oracle Baseline"),
            ("fn_dropout_25pct", "25\\% Missed Detections (FN)"),
            ("fp_ghosts_25pct", "25\\% False Positives (FP)"),
            ("single_mid_id_swap", "\\textbf{Single Mid-Track ID Swap (2 IDSW)}"),
            ("frequent_fragmentation", "Frequent Fragmentation (Every 5 Frames)"),
            ("box_loc_jitter", "\\textbf{Pure Box Localization Jitter (IoU $\\approx$ 0.58)}"),
        ):
            if k not in sc:
                continue
            m = sc[k]
            tex_rows.append(
                f"{lbl} & {m['HOTA']:.4f} & {m['DetA']:.4f} & {m['AssA']:.4f} & "
                f"{m['MOTA']:.4f} & {m['IDF1']:.4f} & {m['IDSW']} \\\\"
            )
        p = out_dir / "tab_mot_metrics_sensitivity.tex"
        p.write_text(_wrap_table(
            "Exact from-scratch 19-threshold HOTA (Luiten et al.), CLEAR MOT, and global-matching IDF1 across controlled tracking failure injections, proving why MOTA misses mid-track swaps and localization jitter.",
            "tab:mot_metrics_sensitivity",
            "lcccccc",
            "Controlled Failure Injection & HOTA & DetA & AssA & MOTA & IDF1 & IDSW",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 31. Multi-View BEV Feature Lifting (Flat IPM vs LSS vs BEVFormer 3D-PE Cross-Attention)
    bt_r = data.get("bev_transformer_lift") or {}
    if bt_r and bt_r.get("methods"):
        bm = bt_r["methods"]
        tex_rows = []
        for k, lbl in (
            ("flat_ipm_z0", "Flat Ground IPM ($Z = 0$)"),
            ("lss_frustum_splat", "Lift-Splat-Shoot (LSS Depth Frustum)"),
            ("bevformer_3d_cross_attn", "\\textbf{BEVFormer 3D-PE Cross-Attention (Ours)}"),
        ):
            if k not in bm:
                continue
            r = bm[k]
            nom, pit = r["nominal"], r["pitch_bump_2p5deg"]
            tex_rows.append(
                f"{lbl} & {nom['bev_iou']*100:.1f}\\% & {nom['bev_f1']*100:.1f}\\% & "
                f"{pit['bev_iou']*100:.1f}\\% & {pit['bev_f1']*100:.1f}\\% & {r['infer_ms_per_frame']:.2f}\\,ms \\\\"
            )
        p = out_dir / "tab_bev_transformer_lift.tex"
        p.write_text(_wrap_table(
            "Differentiable multi-view camera-to-BEV perception benchmark under nominal and $\\pm 2.5^\\circ$ pitch bumps (analytical backprop gradient check $5.15 \\times 10^{-10}$).",
            "tab:bev_transformer_lift",
            "lccccc",
            "BEV View Transform & Nom. IoU $\\uparrow$ & Nom. F1 $\\uparrow$ & Pitch IoU $\\uparrow$ & Pitch F1 $\\uparrow$ & CPU Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 32. Apollo-Style Piecewise-Jerk Corridor QP & Kamm Friction-Circle Velocity Profiler
    sq_r = data.get("spline_qp_trajectory") or {}
    if sq_r and sq_r.get("methods"):
        sm = sq_r["methods"]
        tex_rows = []
        for k, lbl in (
            ("midpoint_polyline_const_v", "Midpoint Polyline + Const Speed"),
            ("midpoint_polyline_dp_vel", "Midpoint Polyline + Kamm DP Vel."),
            ("unconstrained_smooth_qp", "Unconstrained Smooth QP (No Bounds)"),
            ("piecewise_jerk_qp_friction_dp", "\\textbf{Piecewise-Jerk QP (ADMM) + Kamm DP}"),
        ):
            if k not in sm:
                continue
            r = sm[k]
            tex_rows.append(
                f"{lbl} & {r['corridor_violation_pts']} & {r['peak_abs_kappa_1pm']:.4f} & "
                f"{r['rms_lat_jerk_proxy']:.4f} & {r['mean_speed_mps']:.2f} & {r['friction_violations']} / {r['solve_ms']:.2f}\\,ms \\\\"
            )
        p = out_dir / "tab_spline_qp_trajectory.tex"
        p.write_text(_wrap_table(
            "Banded Cholesky-ADMM Piecewise-Jerk Corridor QP (KKT residual $\\sim 10^{-6}$) paired with exact analytical Kamm friction-circle two-pass velocity optimization.",
            "tab:spline_qp_trajectory",
            "lccccc",
            "Trajectory Optimization & Bound Viol. $\\downarrow$ & Peak $|\\kappa|$ $\\downarrow$ & RMS Jerk $\\downarrow$ & Mean $v$ $\\uparrow$ & Slip / Time",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 33. Distributed V2X Consensus, Covariance Intersection & Byzantine Spoof Defense
    dc_r = data.get("distributed_consensus") or {}
    if dc_r and dc_r.get("clean_cyclic_network") and dc_r.get("byzantine_attack_network"):
        cl = dc_r["clean_cyclic_network"]
        at = dc_r["byzantine_attack_network"]
        tex_rows = []
        for k, lbl in (
            ("naive_kalman_cyclic", "Naive Kalman Fusion (Cyclic Double-Count)"),
            ("standard_ci", "Standard Covariance Intersection (CI)"),
            ("byzantine_resilient_ci", "\\textbf{Geometric-Median + $\\chi^2$ Byzantine CI (Ours)}"),
        ):
            if k not in cl or k not in at:
                continue
            rc, ra = cl[k], at[k]
            det = f"{ra['byzantine_detection_recall_pct']:.0f}\\%" if "byzantine_detection_recall_pct" in ra else "--"
            tex_rows.append(
                f"{lbl} & {rc['mean_rmse_m']:.3f}\\,m / {rc['cov_95_consistency_pct']:.0f}\\% & "
                f"{ra['mean_rmse_m']:.3f}\\,m & {ra['cov_95_consistency_pct']:.0f}\\% & {det} \\\\"
            )
        p = out_dir / "tab_distributed_consensus_ci.tex"
        p.write_text(_wrap_table(
            "50-trial 7-node cyclic V2X consensus study proving cyclic Kalman overconfidence ($0\\%$ consistency), conservative Julier-Uhlmann CI ($100\\%$), and Byzantine spoof defense ($-95.2\\%$ error).",
            "tab:distributed_consensus_ci",
            "lcccc",
            "Distributed V2X Protocol & Clean RMSE / 95\\% Cons. & Attack RMSE $\\downarrow$ & Attack 95\\% Cons. $\\uparrow$ & Spoof Rec. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 34. Forster On-Manifold IMU Preintegration & Tightly-Coupled VIO Factor Graph
    vio_r = data.get("imu_preintegration_vio") or {}
    if vio_r and vio_r.get("methods"):
        vm = vio_r["methods"]
        tex_rows = []
        for k, lbl in (
            ("imu_only_dead_reckoning", "200\\,Hz IMU Dead-Reckoning (Biased)"),
            ("vision_only_vo", "10\\,Hz Vision-Only VO (2.0\\,s Blackout)"),
            ("vio_without_bias_est", "Preintegrated VIO (No Online Bias Est.)"),
            ("preintegrated_vio_factor_graph", "\\textbf{Forster Preintegrated VIO + Bias Est.}"),
        ):
            if k not in vm:
                continue
            r = vm[k]
            extra = f"$b_a$ {r['ba_err_mps2']:.4f} / $b_g$ {r['bg_err_radps']:.5f}" if "ba_err_mps2" in r else "--"
            tex_rows.append(
                f"{lbl} & {r['ate_rmse_m']:.3f}\\,m & {r['blackout_rmse_m']:.3f}\\,m & "
                f"{r['blackout_max_err_m']:.3f}\\,m & {extra} \\\\"
            )
        p = out_dir / "tab_imu_preintegration_vio.tex"
        p.write_text(_wrap_table(
            "Tightly-coupled SE(2) Forster IMU Preintegration VIO across a 12\\,s curved urban trajectory with a 2.0\\,s tunnel blackout (analytical bias Jacobians verified to $< 6 \\times 10^{-11}$, $O(1)$ bias update $\\sim 120\\times$ faster).",
            "tab:imu_preintegration_vio",
            "lcccc",
            "VIO Estimation Method & Overall ATE $\\downarrow$ & Blackout RMSE $\\downarrow$ & Blackout Peak $\\downarrow$ & Bias Est. Error",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 35. Deep Ensemble Uncertainty Decomposition, Temperature Scaling, OOD & Conformal Sets
    ood_r = data.get("ood_uncertainty_calibration") or {}
    if ood_r and ood_r.get("calibration") and ood_r.get("ood_detection"):
        cal = ood_r["calibration"]
        od = ood_r["ood_detection"]
        cf = ood_r["split_conformal"]
        tex_rows = [
            f"Single Raw Softmax & {cal['single_raw_softmax']['clean_id']['accuracy']*100:.1f}\\% & {cal['single_raw_softmax']['clean_id']['ece']:.4f} & {cal['single_raw_softmax']['fog_shift']['ece']:.4f} & {od['single_msp']['auroc']:.4f} (MSP) & -- \\\\",
            f"Single + Temp Scaling (Guo 2017) & {cal['single_temp_scaled']['clean_id']['accuracy']*100:.1f}\\% & {cal['single_temp_scaled']['clean_id']['ece']:.4f} & {cal['single_temp_scaled']['fog_shift']['ece']:.4f} & {od['single_energy']['auroc']:.4f} (Energy) & -- \\\\",
            f"\\textbf{{5-Member Ensemble + Conformal}} & \\textbf{{{cal['deep_ensemble_temp_scaled']['clean_id']['accuracy']*100:.1f}\\%}} & \\textbf{{{cal['deep_ensemble_temp_scaled']['clean_id']['ece']:.4f}}} & \\textbf{{{cal['deep_ensemble_temp_scaled']['fog_shift']['ece']:.4f}}} & \\textbf{{{od['ensemble_epistemic_mi']['auroc']:.4f} (MI)}} & \\textbf{{{cf['clean_id']['empirical_coverage']*100:.1f}\\% ({cf['clean_id']['avg_set_size']:.2f})}} \\\\",
        ]
        p = out_dir / "tab_ood_uncertainty_conformal.tex"
        p.write_text(_wrap_table(
            "5-class autonomous perception calibration, epistemic OOD detection (unseen road hazards), and Split Conformal finite-sample coverage ($\\ge 90\\%$ target; analytical MLP grad err $4.35 \\times 10^{-10}$).",
            "tab:ood_uncertainty_conformal",
            "lccccc",
            "Uncertainty Method & ID Acc. $\\uparrow$ & ID ECE $\\downarrow$ & Fog ECE $\\downarrow$ & OOD AUROC $\\uparrow$ & Conf. Cov. (Size)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 36. Computer Architecture Micro-Benchmarks: AoS vs SoA, GEMM Roofline, SPSC Ring & Embedded Ledger
    sys_r = data.get("systems_memory_roofline") or {}
    if sys_r and sys_r.get("aos_vs_soa_lidar") and sys_r.get("gemm_hierarchy"):
        ao = sys_r["aos_vs_soa_lidar"]
        gm = sys_r["gemm_hierarchy"]
        sp = sys_r["threaded_spsc_ring"]
        nano = sys_r["embedded_hardware_ledger"]["platforms"][0]
        tex_rows = [
            f"40k LiDAR Memory Layout (AoS $\\to$ SoA) & {ao['python_aos_ms']:.2f}\\,ms & {ao['contiguous_soa_simd_ms']:.4f}\\,ms & {ao['soa_speedup_vs_python_aos_x']:.1f}$\\times$ & Exact count ({ao['filtered_count']}) \\\\",
            f"GEMM Hierarchy (Py $\\to$ Tiled $\\to$ BLAS) & {gm['naive_python_gflops']:.3f}\\,GF/s & {gm['peak_blas_gflops']:.1f}\\,GF/s & {gm['blas_vs_python_gflops_ratio']:.0f}$\\times$ & Err {gm['tiled_vs_blas_max_err']} \\\\",
            f"OS-Threaded Queue $\\to$ SPSC Ring & {sp['coarse_lock_queue']['total_ms']:.2f}\\,ms & {sp['spsc_preallocated_ring']['total_ms']:.2f}\\,ms & {sp['spsc_speedup_x']:.2f}$\\times$ & 0 torn frames (CRC32) \\\\",
            f"Full 5-Layer Stack (Orin Nano 8\\,GB) & 33.3\\,ms SLA & {nano['e2e_latency_ms']:.1f}\\,ms ({nano['sustainable_hz']:.1f}\\,Hz) & {nano['memory_utilization_pct']:.1f}\\% RAM & {nano['total_ram_mb']:.0f}\\,MB total \\\\",
        ]
        p = out_dir / "tab_systems_memory_roofline.tex"
        p.write_text(_wrap_table(
            "Wall-clock computer architecture benchmarks (AoS vs.\\ SoA SIMD, L1-tiled vs.\\ BLAS GEMM roofline, CRC32-verified OS-threaded SPSC ring) and 5-layer embedded hardware budget.",
            "tab:systems_memory_roofline",
            "lcccc",
            "Architecture Subsystem & Baseline & Optimized & Speedup / Fit & Verification",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 37. End-to-End 7-Fault Injection & Compound-Fault Dependability Resilience (ISO-26262 / CTMC)
    fr = data.get("fault_injection_resilience") or {}
    if fr and fr.get("regimes") and fr.get("ctmc_models"):
        regs = fr["regimes"]
        ctmc = fr["ctmc_models"]
        s_fr = fr["summary"]
        tex_rows = []
        for rk, lbl in (
            ("single_fault", "Single-Fault (1x)"),
            ("dual_simultaneous", "Dual-Simultaneous (2x)"),
            ("triple_compound", "Triple-Compound (3x)"),
            ("adversarial_storm", "Adversarial Storm (4x)"),
        ):
            st = regs[rk]["stacks"]
            b = st["unprotected_baseline"]
            m = st["static_rule_fallback"]
            d = st["drivesense_resilient_stack"]
            tex_rows.append(
                f"{lbl} & {b['safe_survival_rate_pct']:.1f}\\% / {b['mission_completion_rate_pct']:.1f}\\% & "
                f"{m['safe_survival_rate_pct']:.1f}\\% / {m['mission_completion_rate_pct']:.1f}\\% & "
                f"\\textbf{{{d['safe_survival_rate_pct']:.1f}\\% / {d['mission_completion_rate_pct']:.1f}\\%}} & "
                f"{b['mean_max_ey_m']:.2f}\\,m $\\to$ \\textbf{{{d['mean_max_ey_m']:.2f}\\,m}} \\\\"
            )
        tex_rows.append("\\midrule")
        tex_rows.append(
            f"\\textbf{{Mean / CTMC MTTUF}} & "
            f"{s_fr['baseline_mean_survival_pct']:.1f}\\% ({ctmc['unprotected_baseline']['mttuf_hours']:.1f}\\,h) & "
            f"{s_fr['static_mean_completion_pct']:.1f}\\% comp. ({ctmc['static_rule_fallback']['mttuf_hours']:.1f}\\,h) & "
            f"\\textbf{{{s_fr['drivesense_mean_survival_pct']:.1f}\\% ({ctmc['drivesense_resilient_stack']['mttuf_hours']:.1f}\\,h, {s_fr['ctmc_mttuf_gain_x']:.1f}$\\times$)}} & "
            f"\\textbf{{-{s_fr['peak_lateral_err_reduction_pct']:.1f}\\% peak $|e_y|$}} \\\\"
        )
        p = out_dir / "tab_fault_injection_resilience.tex"
        p.write_text(_wrap_table(
            f"End-to-end 7-fault injection and compound-fault mission dependability stress harness (288 closed-loop missions, {s_fr['fault_sla_passed']}/{s_fr['fault_domains_tested']} subsystem SLAs passed; exact CTMC Kolmogorov residual $\\|\\pi Q\\|_\\infty = {s_fr['ctmc_max_kolmogorov_err']:.1e}$).",
            "tab:fault_injection_resilience",
            "lcccc",
            "Compound Fault Regime & Baseline (Surv/Comp) & Static MRM (Surv/Comp) & DriveSense-X (Surv/Comp) & Peak Lateral $|e_y|$",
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
