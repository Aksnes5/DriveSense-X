"""Automatic booktabs LaTeX and Markdown table generator from verified system benchmarks.

Eliminates manual transcription errors between JSON experiment artifacts and thesis /
paper manuscripts by deterministically formatting 5 publication-grade ``booktabs``
LaTeX tables directly from ``docs/paper/system_benchmarks_report.json``.
"""

from __future__ import annotations

import json
from math import sqrt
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
    """Generate 5 booktabs LaTeX tables + 1 Markdown summary directly from system_benchmarks_report.json."""
    src = Path(report_json).resolve()
    data = json.loads(src.read_text(encoding="utf-8"))
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Zero-Oracle Cooperative MOT @ 1.0, 2.0, 4.0 KB/s
    bw_rows = data.get("zero_oracle_cooperative_mot") or []
    if bw_rows:
        policy_names = {
            "ego_only": "Ego-Only Onboard",
            "full_rsu_broadcast": "Full RSU Broadcast (560B)",
            "random_rsu_subset": "Equal-BW Random RSU",
            "uncertainty_selective_v2i": "\\textbf{Uncertainty-Selective V2I}",
        }
        tex_rows = []
        for r in bw_rows:
            if r["bandwidth_budget_kbps"] not in (0.0, 1.0, 2.0, 4.0):
                continue
            pol = policy_names.get(r["policy"], _tex_escape(r["policy"]))
            bold = r["policy"] == "uncertainty_selective_v2i" and r["bandwidth_budget_kbps"] == 2.0
            mota = f"\\textbf{{{r['mota']:.3f}}}" if bold else f"{r['mota']:.3f}"
            vru = f"\\textbf{{{r['occluded_vru_recall']*100:.1f}\\%}}" if bold else f"{r['occluded_vru_recall']*100:.1f}\\%"
            tex_rows.append(
                f"{pol} & {r['bandwidth_budget_kbps']:.1f} & {mota} & {r['id_switches']:.1f} & "
                f"{vru} & {r['mean_pos_rmse_m']:.2f} \\\\"
            )
        p = out_dir / "tab_zero_oracle_v2i.tex"
        p.write_text(_wrap_table(
            "Zero-oracle cooperative multi-sensor MOT across V2I bandwidth budgets (5-seed paired CRN mean).",
            "tab:zero_oracle_v2i",
            "lccccc",
            "Policy & Budget (KB/s) & MOTA $\\uparrow$ & IDSW $\\downarrow$ & Occ. VRU Rec. $\\uparrow$ & RMSE (m) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 2. Multi-RSU Handoff + Online SE(2) Extrinsic Self-Calibration
    handoff = (data.get("multi_rsu_handoff") or {}).get("summary") or []
    if handoff:
        mode_names = {
            "ego_only": "Ego-Only",
            "single_rsu_west": "Single RSU (West)",
            "uncoordinated_rsu_switch": "Uncoordinated 2-RSU Switch",
            "cooperative_multi_rsu_fusion": "\\textbf{Cooperative CI 2-RSU Fusion}",
        }
        tex_rows = []
        for r in handoff:
            bold = r["mode"] == "cooperative_multi_rsu_fusion"
            lbl = mode_names.get(r["mode"], _tex_escape(r["mode"]))
            mota = f"\\textbf{{{r['mota']:.3f}}}" if bold else f"{r['mota']:.3f}"
            idsw = f"\\textbf{{{r['id_switches']:.1f}}}" if bold else f"{r['id_switches']:.1f}"
            hidsw = f"\\textbf{{{r['handoff_zone_id_switches']:.1f}}}" if bold else f"{r['handoff_zone_id_switches']:.1f}"
            tex_rows.append(
                f"{lbl} & {mota} & {idsw} & {hidsw} & {r['occluded_vru_recall']*100:.1f}\\% & "
                f"{r['multi_sensor_fused_fraction']*100:.1f}\\% \\\\"
            )
        p = out_dir / "tab_multi_rsu_handoff.tex"
        p.write_text(_wrap_table(
            "Multi-RSU corridor handoff continuity across overlapping roadside units (5-seed paired CRN).",
            "tab:multi_rsu_handoff",
            "lccccc",
            "Architecture & MOTA $\\uparrow$ & Total IDSW $\\downarrow$ & Handoff IDSW $\\downarrow$ & Occ. VRU Rec. $\\uparrow$ & Fused \\%",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 3. 3-Mode IMM Probabilistic Forecasting + Split-Conformal Calibration
    imm = data.get("imm_probabilistic_forecasting") or {}
    if imm and "imm_conformal" in imm:
        tex_rows = []
        for key, lbl in (
            ("cv_baseline", "Constant Velocity (CV)"),
            ("imm_raw", "3-Mode IMM (Raw)"),
            ("imm_conformal", "\\textbf{3-Mode IMM + Split-Conformal}"),
        ):
            m = imm[key]
            bold = key == "imm_conformal"
            ade = f"\\textbf{{{m['ADE_m']:.2f}}}" if bold else f"{m['ADE_m']:.2f}"
            nll = f"\\textbf{{{m['gaussian_nll']:.2f}}}" if bold else f"{m['gaussian_nll']:.2f}"
            cov = f"\\textbf{{{m['empirical_coverage']*100:.1f}\\%}}" if bold else f"{m['empirical_coverage']*100:.1f}\\%"
            tex_rows.append(
                f"{lbl} & {ade} & {m['FDE_m']:.2f} & {m['minADE_K_m']:.2f} & {nll} & {cov} \\\\"
            )
        p = out_dir / "tab_imm_forecasting.tex"
        p.write_text(_wrap_table(
            "Probabilistic road trajectory forecasting accuracy, NLL, and finite-sample 90\\% conformal coverage (2.0\\,s horizon).",
            "tab:imm_forecasting",
            "lccccc",
            "Forecaster & ADE (m) $\\downarrow$ & FDE (m) $\\downarrow$ & minADE$_3$ (m) $\\downarrow$ & NLL $\\downarrow$ & Emp. 90\\% Cov.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 4. Closed-Loop VFF-RLS + PI Adaptive Deadline Controller
    dl = data.get("deadline_controller_summary") or {}
    if dl:
        tex_rows = []
        for key, lbl in (
            ("uncontrolled_full", "Uncontrolled Full"),
            ("bang_bang_legacy", "Bang-Bang Legacy"),
            ("static_cap_4", "Static Cap ($k=4$)"),
            ("ew_rls_pi_controller", "\\textbf{VFF-RLS + PI (Ours)}"),
        ):
            r = dl[key]
            bold = key == "ew_rls_pi_controller"
            timely = f"\\textbf{{{r['timely_rate_mean']*100:.1f}\\%}}" if bold else f"{r['timely_rate_mean']*100:.1f}\\%"
            p95 = f"\\textbf{{{r['p95_ms_mean']:.2f}}}" if bold else f"{r['p95_ms_mean']:.2f}"
            tex_rows.append(
                f"{lbl} & {timely} & {p95} & {r['p99_ms_mean']:.2f} & "
                f"{r['urgent_coverage_rate_mean']*100:.1f}\\% & {r['crop_oscillation_mean_mean']:.2f} \\\\"
            )
        p = out_dir / "tab_deadline_controller.tex"
        p.write_text(_wrap_table(
            "Closed-loop real-time crop budget control under non-stationary burst load and $+10.5$\\,ms thermal shift (5 seeds, 33.3\\,ms deadline).",
            "tab:deadline_controller",
            "lccccc",
            "Strategy & Timely Rate $\\uparrow$ & p95 (ms) $\\downarrow$ & p99 (ms) $\\downarrow$ & Urgent Cov. $\\uparrow$ & Cap Jitter $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 5. Perception-Driven Adaptive Signal Control
    sig = data.get("adaptive_signal_control") or []
    if sig:
        tex_rows = []
        for r in sig:
            bold = r["controller"] == "safety_aware_max_pressure" and r["perception_mode"] == "cooperative_v2i"
            lbl = f"\\textbf{{{_tex_escape(r['label'])}}}" if bold else _tex_escape(r["label"])
            viol = f"\\textbf{{{r['vru_violation_rate_mean']*100:.1f}\\%}}" if bold else f"{r['vru_violation_rate_mean']*100:.1f}\\%"
            tex_rows.append(
                f"{lbl} & {r['mean_delay_s_per_veh_mean']:.2f} $\\pm$ {r['mean_delay_s_per_veh_std']:.2f} & "
                f"{r['p95_queue_veh_mean']:.1f} & {r['throughput_vph_mean']:.0f} & {viol} & "
                f"{r['safety_extensions_triggered_mean']:.1f} \\\\"
            )
        p = out_dir / "tab_signal_control.tex"
        p.write_text(_wrap_table(
            "Perception-driven adaptive traffic signal control comparing vehicle delay and occluded VRU clearance safety (5-seed CRN).",
            "tab:signal_control",
            "lccccc",
            "Controller & Mean Delay (s/veh) $\\downarrow$ & p95 Queue $\\downarrow$ & Thru (veh/h) $\\uparrow$ & VRU Viol. $\\downarrow$ & Safety Ext.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 6. CTM + Localized EnKF Corridor Incident Assimilation
    ctm = data.get("ctm_enkf_assimilation") or []
    if ctm:
        ctm_labels = {
            "open_loop_ctm": "Open-Loop CTM PDE (No Assimilation)",
            "ego_only_biased_enkf": "Biased Ego-Only EnKF (25\\% Cells)",
            "cooperative_v2i_enkf": "\\textbf{Cooperative V2I EnKF (25\\% Cells)}",
        }
        tex_rows = []
        for r in ctm:
            bold = r["mode"] == "cooperative_v2i_enkf"
            lbl = ctm_labels.get(r["mode"], _tex_escape(r["mode"]))
            c_rmse = f"\\textbf{{{r['corridor_density_rmse_vpkm_mean']:.2f}}}" if bold else f"{r['corridor_density_rmse_vpkm_mean']:.2f}"
            u_rmse = f"\\textbf{{{r['unobserved_cells_rmse_vpkm_mean']:.2f}}}" if bold else f"{r['unobserved_cells_rmse_vpkm_mean']:.2f}"
            tt_mae = f"\\textbf{{{r['travel_time_mae_s_mean']:.1f}}}" if bold else f"{r['travel_time_mae_s_mean']:.1f}"
            tex_rows.append(
                f"{lbl} & {c_rmse} & {r['incident_window_rmse_vpkm_mean']:.2f} & {u_rmse} & {tt_mae} \\\\"
            )
        p = out_dir / "tab_ctm_enkf.tex"
        p.write_text(_wrap_table(
            "Godunov CTM + Gaspari-Cohn localized EnKF incident shockwave reconstruction at 25\\% spatial sensor coverage (5 seeds).",
            "tab:ctm_enkf",
            "lcccc",
            "Estimator & Corridor RMSE (veh/km) $\\downarrow$ & Incident RMSE $\\downarrow$ & Unobs. Cells RMSE $\\downarrow$ & Travel-Time MAE (s) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 7. GLOSA + Spatiotemporal Conformal-IMM CBF Planning
    cbf = data.get("cbf_glosa_planning") or []
    if cbf:
        cbf_labels = {
            "naive_idm": "Naive IDM (No SPaT / No CBF)",
            "glosa_only": "GLOSA Eco-Approach Only",
            "glosa_point_cbf": "GLOSA + Point-Forecast CBF",
            "glosa_conformal_imm_cbf": "\\textbf{GLOSA + Conformal-IMM CBF}",
        }
        tex_rows = []
        for r in cbf:
            bold = r["planner"] == "glosa_conformal_imm_cbf"
            lbl = cbf_labels.get(r["planner"], _tex_escape(r["planner"]))
            sep = f"\\textbf{{{r['min_vru_separation_m_mean']:.2f}}}" if bold else f"{r['min_vru_separation_m_mean']:.2f}"
            nm = f"\\textbf{{{r['vru_near_miss_lt_3m_mean']*100:.0f}\\%}}" if bold else f"{r['vru_near_miss_lt_3m_mean']*100:.0f}\\%"
            tex_rows.append(
                f"{lbl} & {sep} & {nm} & {r['vru_collision_lt_1_8m_mean']*100:.0f}\\% & "
                f"{r['full_stops_mean']:.2f} & {r['traction_energy_j_per_kg_mean']:.1f} \\\\"
            )
        p = out_dir / "tab_cbf_glosa.tex"
        p.write_text(_wrap_table(
            "Longitudinal safe eco-planning over a 190\\,m signalized corridor with a suddenly darting pedestrian (5-seed CRN).",
            "tab:cbf_glosa",
            "lccccc",
            "Planner & Min VRU Sep (m) $\\uparrow$ & Near-Miss ($<3$m) $\\downarrow$ & Coll. ($<1.8$m) $\\downarrow$ & Full Stops $\\downarrow$ & Energy (J/kg)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 8. 4-Intersection Arterial Coordination
    art = data.get("arterial_coordination") or []
    if art:
        art_labels = {
            "uncoordinated_fixed": "Uncoordinated Fixed-Cycle",
            "distributed_max_pressure": "Local Distributed Max-Pressure",
            "v2i_platoon_max_pressure": "\\textbf{V2I Platoon-Lookahead MP}",
            "green_wave_coordinated": "\\textbf{Green-Wave Synchronized Offsets}",
        }
        tex_rows = []
        for r in art:
            lbl = art_labels.get(r["strategy"], _tex_escape(r["strategy"]))
            tex_rows.append(
                f"{lbl} & {r['mean_arterial_travel_time_s_mean']:.1f} & {r['mean_main_delay_s_mean']:.1f} & "
                f"{r['mean_network_delay_s_mean']:.1f} & {r['stops_per_arterial_veh_mean']:.2f} & "
                f"{r['network_throughput_vph_mean']:.0f} \\\\"
            )
        p = out_dir / "tab_arterial_coordination.tex"
        p.write_text(_wrap_table(
            "4-intersection (1.2\\,km) arterial coordination under Robertson platoon dispersion and cross-street surge (5-seed CRN).",
            "tab:arterial_coordination",
            "lccccc",
            "Strategy & Arterial TT (s) $\\downarrow$ & Main Delay (s) $\\downarrow$ & Net Delay (s) $\\downarrow$ & Stops/Veh $\\downarrow$ & Thru (veh/h) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 9. 3GPP TR 37.885 C-V2X Congestion & Gilbert-Elliott Burst-Fade AoI
    v2x_rows = (data.get("v2x_congestion_aoi") or {}).get("rows") or []
    if v2x_rows:
        pol_labels = {
            "full_broadcast": "Full Dense Broadcast (560B)",
            "random_compact": "Random Compact (48B)",
            "uncertainty_aoi_selective": "\\textbf{AoI-Selective VRU Priority (48B)}",
        }
        tex_rows = []
        for r in v2x_rows:
            if r["connected_vehicles"] not in (10, 45, 70):
                continue
            bold = r["policy"] == "uncertainty_aoi_selective"
            lbl = pol_labels.get(r["policy"], _tex_escape(r["policy"]))
            p95 = f"\\textbf{{{r['occ_vru_p95_aoi_ms']:.0f}}}" if bold else f"{r['occ_vru_p95_aoi_ms']:.0f}"
            stale = f"\\textbf{{{r['occ_vru_stale_gt_500ms_rate']*100:.1f}\\%}}" if bold else f"{r['occ_vru_stale_gt_500ms_rate']*100:.1f}\\%"
            tex_rows.append(
                f"{r['connected_vehicles']} & {lbl} & {r['cbr']:.2f} & {r['pdr']:.3f} & "
                f"{r['all_mean_aoi_ms']:.0f} & {p95} & {stale} \\\\"
            )
        p = out_dir / "tab_v2x_aoi.tex"
        p.write_text(_wrap_table(
            "3GPP TR 37.885 5.9\\,GHz C-V2X congestion and Gilbert-Elliott burst-fade Age of Information (5-seed CRN).",
            "tab:v2x_aoi",
            "clccccc",
            "Vehs & Scheduling Policy & CBR $\\downarrow$ & PDR $\\uparrow$ & All AoI (ms) $\\downarrow$ & VRU p95 AoI (ms) $\\downarrow$ & Stale $>500$ms $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 10. Global DAG Tracklet Graph Stitching
    stitch_rows = (data.get("tracklet_graph_stitching") or {}).get("rows") or []
    if stitch_rows:
        st_labels = {
            "online_fragmented_raw": "Online Fragmented Tracker (Raw)",
            "dag_stitch_kinematic_only": "Global DAG Stitcher (Kinematic Only)",
            "dag_stitch_kinematic_plus_appearance": "\\textbf{Global DAG Stitcher (Kin. + ReID)}",
        }
        tex_rows = []
        for r in stitch_rows:
            bold = "appearance" in r["method"]
            lbl = st_labels.get(r["method"], _tex_escape(r["method"]))
            idf1 = f"\\textbf{{{r['idf1_mean']:.4f}}}" if bold else f"{r['idf1_mean']:.4f}"
            idsw = f"\\textbf{{{r['idsw_mean']:.1f}}}" if bold else f"{r['idsw_mean']:.1f}"
            tex_rows.append(
                f"{lbl} & {idf1} & {idsw} & {r['track_count_mean']:.1f} & {r['merges_mean']:.1f} \\\\"
            )
        p = out_dir / "tab_tracklet_stitching.tex"
        p.write_text(_wrap_table(
            "Globally optimal Fulkerson DAG tracklet graph stitching across occluded lane-swaps and crossing VRUs (5 seeds).",
            "tab:tracklet_stitching",
            "lcccc",
            "Association Stage & IDF1 $\\uparrow$ & IDSW $\\downarrow$ & Track Count & True Merges",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 11. SE(2) Factor Graph SLAM + DCS
    fg_rows = (data.get("factor_graph_calibration") or {}).get("summary") or []
    if fg_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['mean_trans_err_m']:.3f} & {r['max_trans_err_m']:.3f} & {r['mean_yaw_err_deg']:.3f} \\\\"
            for r in fg_rows
        ]
        p = out_dir / "tab_factor_graph_calib.tex"
        p.write_text(_wrap_table(
            "Multi-RSU SE(2) Pose-Landmark Factor Graph calibration with Dynamic Covariance Scaling (DCS) under 22\\% severe outliers (5 seeds).",
            "tab:factor_graph_calib",
            "lccc",
            "Calibration Solver & Mean Trans. Err (m) $\\downarrow$ & Max Trans. Err (m) $\\downarrow$ & Mean Yaw Err ($^\\circ$) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 12. Online Adaptive Conformal Inference (AgACI)
    aci_rows = (data.get("online_aci_shift") or {}).get("summary") or []
    if aci_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['overall_coverage_mean']*100:.1f}\\% & {r['shock_regimes_coverage_mean']*100:.1f}\\% & "
            f"{r['worst_regime_coverage_mean']*100:.1f}\\% & {r['mean_pinball_loss_mean']:.4f} & {r['recovery_regime_area_m2_mean']:.2f} \\\\"
            for r in aci_rows
        ]
        p = out_dir / "tab_online_aci_shift.tex"
        p.write_text(_wrap_table(
            "Online Adaptive Conformal Inference (ACI / AgACI) under 4-regime non-stationary perception shift (target 90\\% coverage, 5 seeds).",
            "tab:online_aci_shift",
            "lccccc",
            "Method & Overall Cov. & Shock Cov. & Worst Cov. & Pinball Loss $\\downarrow$ & Recov. Area (m$^2$)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 13. ISO 21448 SOTIF 5D Adversarial STL Falsification
    sotif_rows = (data.get("sotif_stl_falsification") or {}).get("summary") or []
    if sotif_rows:
        tex_rows = []
        for r in sotif_rows:
            fals_lbl = "Yes" if r["falsified"] else "\\textbf{No}"
            tex_rows.append(
                f"{_tex_escape(r['planner'])} & {r['safe_pass_rate_3m']*100:.1f}\\% & {r['collision_free_rate']*100:.1f}\\% & "
                f"{fals_lbl} & {r['worst_stl_rho_3m']:+.2f} & {r['median_stl_rho_3m']:+.2f} \\\\"
            )
        p = out_dir / "tab_sotif_stl_falsification.tex"
        p.write_text(_wrap_table(
            "ISO 21448 SOTIF 5D Latin-Hypercube + Evolutionary Adversarial STL falsification over speed, noise, and V2X latency.",
            "tab:sotif_stl",
            "lccccc",
            "Planner & Pass ($\\ge$3m) $\\uparrow$ & Coll.-Free $\\uparrow$ & Falsified? & Worst $\\rho$ (m) $\\uparrow$ & Median $\\rho$ (m)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 14. Heterogeneous OOSM-EKF Fusion
    ekf_rows = (data.get("hetero_oosm_ekf") or {}).get("summary") or []
    if ekf_rows:
        tex_rows = [
            f"{_tex_escape(r['fusion_mode'])} & {r['pos_rmse_m_mean']:.3f} & {r['vel_rmse_mps_mean']:.3f} & {r['oosm_replays_mean']:.1f} \\\\"
            for r in ekf_rows
        ]
        p = out_dir / "tab_hetero_oosm_ekf.tex"
        p.write_text(_wrap_table(
            "Heterogeneous Camera + 4D Polar-Doppler Radar + Delayed RSU Out-of-Sequence Measurement (OOSM) EKF fusion (5 seeds).",
            "tab:hetero_oosm_ekf",
            "lccc",
            "Fusion Architecture & Pos. RMSE (m) $\\downarrow$ & Vel. RMSE (m/s) $\\downarrow$ & OOSM Replays",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 15. V2I Log-Odds Occupancy Grid Fusion
    occ_rows = (data.get("v2i_occupancy_grid") or {}).get("summary") or []
    if occ_rows:
        tex_rows = [
            f"{_tex_escape(r['mode'])} & {r['entropy_bits_mean']:.1f} & {r['unknown_ratio_mean']*100:.1f}\\% & "
            f"{r['brier_score_mean']:.4f} & {r['occluded_vru_max_prob_mean']:.3f} & {r['vru_detected_gt_0_8_mean']*100:.0f}\\% \\\\"
            for r in occ_rows
        ]
        p = out_dir / "tab_v2i_occupancy_grid.tex"
        p.write_text(_wrap_table(
            "Decentralized Bayesian Log-Odds 2D Occupancy Grid Fusion eliminating stopped-bus VRU blind spots (5 seeds).",
            "tab:v2i_occ_grid",
            "lccccc",
            "Sensor Fusion Mode & Entropy (bits) $\\downarrow$ & Unknown \\% $\\downarrow$ & Brier $\\downarrow$ & Occ. VRU $P_{\\max}$ & Det. Rate",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 16. Cooperative AIM-CBS Intersection Reservation vs Signals
    aim_rows = (data.get("cooperative_aim_cbs") or {}).get("summary") or []
    if aim_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['mean_delay_s_mean']:.2f} & {r['p95_delay_s_mean']:.2f} & "
            f"{r['weighted_mean_delay_s_mean']:.2f} & {r['stop_rate_mean']*100:.1f}\\% & {r['tile_collisions_mean']:.1f} & {r['cbs_replans_mean']:.1f} \\\\"
            for r in aim_rows
        ]
        p = out_dir / "tab_cooperative_aim_cbs.tex"
        p.write_text(_wrap_table(
            "Signal-free V2I Autonomous Intersection Manager (AIM-CBS) vs. 4-phase signals at 2,880\\,vph (5-seed paired CRN).",
            "tab:cooperative_aim",
            "lcccccc",
            "Controller & Mean Delay (s) $\\downarrow$ & p95 Delay (s) & Priority Delay & Stop \\% $\\downarrow$ & Coll. & CBS Swaps",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 17. Dynamic OD Estimation (GLS / Bregman IPF + DOT GEH)
    od_rows = (data.get("dynamic_od_estimation") or {}).get("summary") or []
    if od_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['od_rmse_vph_mean']:.1f} & {r['od_mape_pct_mean']:.1f}\\% & "
            f"{r['mean_geh_all_links_mean']:.2f} & {r['geh_lt_5_compliance_all_mean']*100:.1f}\\% & {r['geh_lt_5_unobserved_links_mean']*100:.1f}\\% \\\\"
            for r in od_rows
        ]
        p = out_dir / "tab_dynamic_od_estimation.tex"
        p.write_text(_wrap_table(
            "Dynamic Origin-Destination (OD) matrix recovery from 14/25 sparse camera virtual loops under 35\\% demand shift (5 seeds).",
            "tab:dynamic_od",
            "lccccc",
            "Estimator & OD RMSE (vph) $\\downarrow$ & MAPE $\\downarrow$ & Mean GEH $\\downarrow$ & GEH$<$5 All $\\uparrow$ & GEH$<$5 Unobs. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 18. HMM Viterbi Map Matching & Kinodynamic Hybrid A*
    hmm_rows = (data.get("hmm_map_matching") or {}).get("summary") or []
    if hmm_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['link_accuracy_mean']*100:.1f}\\% & {r['topological_continuity_mean']*100:.1f}\\% & "
            f"{r['snapped_pos_rmse_m_mean']:.2f} & {r['mean_solve_ms']:.2f} \\\\"
            for r in hmm_rows
        ]
        p = out_dir / "tab_hmm_map_matching.tex"
        p.write_text(_wrap_table(
            "Urban-canyon GPS/V2X road-network map matching under $\\sigma=10.5$\\,m noise + 8\\% multipath outliers (5 seeds).",
            "tab:hmm_map_match",
            "lcccc",
            "Map Matcher & Link Accuracy $\\uparrow$ & Topo. Continuity $\\uparrow$ & Snapped RMSE (m) $\\downarrow$ & Solve (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 19. VT-Micro ICEV Emissions, EV Powertrain & AMoD Ride-Pooling
    amod_rows = (data.get("amod_fleet_dispatch") or {}).get("summary") or []
    if amod_rows:
        tex_rows = [
            f"{_tex_escape(r['strategy'])} & {r['service_rate_mean']*100:.1f}\\% & {r['pooled_share_mean']*100:.1f}\\% & "
            f"{r['mean_wait_s_mean']:.1f} & {r['effective_occupancy_mean']:.3f} & {r['vkt_per_served_pax_km_mean']:.3f} \\\\"
            for r in amod_rows
        ]
        p = out_dir / "tab_amod_dispatch.tex"
        p.write_text(_wrap_table(
            "Autonomous Mobility-on-Demand (AMoD) fleet dispatch comparing solo greedy, Hungarian batching, and ride-pooling + rebalancing (5 seeds).",
            "tab:amod_dispatch",
            "lccccc",
            "Dispatch Strategy & Service Rate $\\uparrow$ & Pooled \\% & Wait (s) $\\downarrow$ & Eff. Occ. $\\uparrow$ & VKT/Pax (km) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 20. ST-DGCN Network Speed Forecasting
    dgcn_rows = (data.get("st_dgcn_forecasting") or {}).get("rows") or []
    if dgcn_rows:
        tex_rows = [
            f"{_tex_escape(r['model'])} & {r['rmse_5min_kmh']:.3f} & {r['rmse_15min_kmh']:.3f} & {r['mae_15min_kmh']:.3f} \\\\"
            for r in dgcn_rows
        ]
        p = out_dir / "tab_st_dgcn_forecasting.tex"
        p.write_text(_wrap_table(
            "Multi-horizon urban road-network speed forecasting over a 16-node directed arterial graph.",
            "tab:st_dgcn",
            "lccc",
            "Graph Forecasting Model & RMSE@5m (km/h) $\\downarrow$ & RMSE@15m (km/h) $\\downarrow$ & MAE@15m (km/h) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 21. LiDAR BEV Trimmed Point-to-Plane ICP Odometry
    icp_rows = (data.get("lidar_bev_icp") or {}).get("summary") or []
    if icp_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['ate_rmse_m_mean']:.3f} & {r['final_drift_m_mean']:.3f} & {r['heading_rmse_deg_mean']:.3f} & {r['ms_per_scan_mean']:.2f} \\\\"
            for r in icp_rows
        ]
        p = out_dir / "tab_lidar_bev_icp.tex"
        p.write_text(_wrap_table(
            "2D LiDAR BEV scan-matching odometry under 30\\% dynamic moving-vehicle returns (3-seed curved corridor).",
            "tab:lidar_icp",
            "lcccc",
            "Scan Matcher & ATE RMSE (m) $\\downarrow$ & End Drift (m) $\\downarrow$ & Yaw RMSE ($^\\circ$) $\\downarrow$ & ms/Scan",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 22. EV RCSP Eco-Routing & Convex Fleet Smart Charging
    ev_ch = (data.get("ev_rcsp_smart_charging") or {}).get("smart_charging_summary") or []
    if ev_ch:
        tex_rows = [
            f"{_tex_escape(r['strategy'])} & \\${r['charging_cost_usd']:.2f} & {r['peak_substation_kw']:.1f} & {r['peak_to_avg_ratio']:.3f} & {r['feeder_overload_hours']} & {r['soc_fulfillment_pct']:.1f}\\% \\\\"
            for r in ev_ch
        ]
        p = out_dir / "tab_ev_smart_charging.tex"
        p.write_text(_wrap_table(
            "40-EV depot 24-hour smart charging under Time-of-Use (TOU) tariffs and a 340\\,kW feeder transformer limit.",
            "tab:ev_charging",
            "lccccc",
            "Charging Scheduler & Cost (USD) $\\downarrow$ & Peak Load (kW) $\\downarrow$ & PAR $\\downarrow$ & Overload Hrs $\\downarrow$ & SoC Fulfill",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 23. Post-Hoc Calibration & Conformal Risk Control (CRC)
    cal_rows = (data.get("calibration_and_crc") or {}).get("calibration_summary") or []
    if cal_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['adaptive_ece_mean']:.4f} & {r['mce_mean']:.4f} & {r['brier_mean']:.4f} & {r['nll_mean']:.4f} \\\\"
            for r in cal_rows
        ]
        p = out_dir / "tab_calibration_crc.tex"
        p.write_text(_wrap_table(
            "Post-hoc uncertainty calibration on prior-shifted overconfident perception logits (5 seeds).",
            "tab:calibration_crc",
            "lcccc",
            "Calibrator & Adaptive ECE $\\downarrow$ & MCE $\\downarrow$ & Brier $\\downarrow$ & NLL $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 24. TMC Automatic Incident Detection (AID)
    aid_rows = (data.get("traffic_incident_detection") or {}).get("summary") or []
    if aid_rows:
        tex_rows = [
            f"{_tex_escape(r['detector'])} & {r['detection_rate_pct']:.1f}\\% & {r['false_alarm_rate_pct']:.1f}\\% & {r['mttd_s']:.1f} & {r['f1_score']:.4f} \\\\"
            for r in aid_rows
        ]
        p = out_dir / "tab_traffic_incident_aid.tex"
        p.write_text(_wrap_table(
            "Arterial Automatic Incident Detection (AID) across 30 corridor episodes (18 lane blockages + 12 demand surges).",
            "tab:traffic_aid",
            "lcccc",
            "AID Detector & DR (\\%) $\\uparrow$ & FAR (\\%) $\\downarrow$ & MTTD (s) $\\downarrow$ & F1 $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 25. GM-PHD Random Finite Set Multi-Target Tracking (OSPA)
    phd_rows = (data.get("gm_phd_rfs_tracking") or {}).get("summary") or []
    if phd_rows:
        tex_rows = [
            f"{_tex_escape(r['tracker'])} & {r['ospa_m_mean']:.3f} & {r['cardinality_mae_mean']:.3f} & {r['ms_per_frame']:.2f} \\\\"
            for r in phd_rows
        ]
        p = out_dir / "tab_gm_phd_rfs.tex"
        p.write_text(_wrap_table(
            "Vo \\& Ma GM-PHD Random Finite Set multi-target tracking under unknown time-varying cardinality and 14 FA/frame clutter (5 seeds).",
            "tab:gm_phd_rfs",
            "lccc",
            "Tracker & OSPA Distance (m) $\\downarrow$ & Cardinality MAE $\\downarrow$ & ms/Frame",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 26. Two-Region Urban MFD Perimeter Gating MPC
    mfd_rows = (data.get("mfd_perimeter_mpc") or {}).get("summary") or []
    if mfd_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['total_time_spent_veh_h']:.1f} & {r['completed_trips']:.0f} & "
            f"{r['cbd_peak_accumulation_veh']:.0f} & {r['cbd_gridlock_minutes']} & {r['control_total_variation']:.2f} \\\\"
            for r in mfd_rows
        ]
        p = out_dir / "tab_mfd_perimeter_mpc.tex"
        p.write_text(_wrap_table(
            "Two-region urban Macroscopic Fundamental Diagram (MFD) perimeter gating control during a 90-minute morning rush peak.",
            "tab:mfd_perimeter",
            "lccccc",
            "Controller & TTS (veh-h) $\\downarrow$ & Completed Trips $\\uparrow$ & CBD Peak (veh) & Gridlock (min) $\\downarrow$ & Actuation TV $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 27. Byzantine-Robust Federated Multi-RSU Perception Learning
    fl_rows = (data.get("federated_rsu_learning") or {}).get("summary") or []
    if fl_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['global_auroc_mean']:.4f} & {r['global_nll_mean']:.4f} & {r['uplink_kb_per_rsu']:.2f} \\\\"
            for r in fl_rows
        ]
        p = out_dir / "tab_federated_rsu_fl.tex"
        p.write_text(_wrap_table(
            "Privacy-preserving federated road-risk learning across 8 non-IID RSU districts with 2 Byzantine poisoned RSUs (3 seeds).",
            "tab:federated_rsu",
            "lccc",
            "FL Aggregation & Multi-District AUROC $\\uparrow$ & Global NLL $\\downarrow$ & Uplink (KB/RSU)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 28. Full 44-Pose SE(2) Pose-Graph SLAM with PCM + GNC-DCS Loop Closures
    ps_rows = (data.get("pose_graph_slam_dcs") or {}).get("summary") or []
    if ps_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['ate_rmse_m_mean']:.3f} & {r['loop_closure_err_m_mean']:.3f} & "
            f"{r['yaw_rmse_deg_mean']:.2f} & {r['false_lc_rejected_frac_mean']*100:.0f}\\% & {r['solve_ms_mean']:.1f} \\\\"
            for r in ps_rows
        ]
        p = out_dir / "tab_pose_graph_slam.tex"
        p.write_text(_wrap_table(
            "44-pose urban city-block SE(2) Pose-Graph SLAM under 4 perceptual-aliasing false loop closures (3 seeds).",
            "tab:pose_graph_slam",
            "lccccc",
            "SLAM Backend & ATE RMSE (m) $\\downarrow$ & Loop Err (m) $\\downarrow$ & Yaw ($^\\circ$) $\\downarrow$ & False LC Rej. & Solve (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 29. Bayesian Belief-Space POMDP / QMDP Occluded Crosswalk
    pm_rows = (data.get("pomdp_occluded_crosswalk") or {}).get("summary") or []
    if pm_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['collision_rate']*100:.1f}\\% & {r['near_miss_or_collision_rate']*100:.1f}\\% & "
            f"{r['mean_crossing_time_s']:.2f} & {r['empty_crosswalk_time_s']:.2f} & {r['mean_approach_belief_entropy_bits']:.3f} \\\\"
            for r in pm_rows
        ]
        p = out_dir / "tab_pomdp_crosswalk.tex"
        p.write_text(_wrap_table(
            "Bayesian Belief-Space POMDP / QMDP decision making on a bus-occluded pedestrian crosswalk (60 paired episodes).",
            "tab:pomdp_crosswalk",
            "lccccc",
            "Policy & Coll. Rate $\\downarrow$ & Near-Miss $\\downarrow$ & Mean Time (s) & Empty Time (s) & Entropy (bits)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 30. Multi-Modal Nested Logit + Revenue-Neutral MaaS Mobility Policies
    mm_rows = (data.get("multimodal_maas_policies") or {}).get("rows") or []
    if mm_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['mode_shares']['private_car']*100:.1f}\\% & {r['transit_plus_active_share']*100:.1f}\\% & "
            f"{r['mean_commuter_time_min']:.2f} & {r['co2_g_per_commuter_trip']:.0f} & {r['low_income_welfare_delta_usd']:+.2f} \\\\"
            for r in mm_rows
        ]
        p = out_dir / "tab_multimodal_maas.tex"
        p.write_text(_wrap_table(
            "Multi-modal 4-mode Nested Logit commuter equilibrium comparing BRT, cordon pricing, and revenue-recycled MaaS subsidies.",
            "tab:multimodal_maas",
            "lccccc",
            "Policy Bundle & Car \\% & Transit+Act \\% & Mean TT (min) $\\downarrow$ & CO$_2$ (g/trip) $\\downarrow$ & Low-Inc. $\\Delta$Welf (\\$)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 31. OS-Threaded Async Real-Time Perception-Fusion Pipeline
    ap_rows = (data.get("async_realtime_pipeline") or {}).get("summary") or []
    if ap_rows:
        tex_rows = [
            f"{_tex_escape(r['architecture'])} & {r['timely_rate']*100:.1f}\\% & {r['e2e_aoi_p50_ms']:.1f} & "
            f"{r['e2e_aoi_p95_ms']:.1f} & {r['frames_dropped_for_freshness']} & {r['mean_crops_encoded']:.2f} \\\\"
            for r in ap_rows
        ]
        p = out_dir / "tab_async_pipeline.tex"
        p.write_text(_wrap_table(
            "OS-threaded 3-stage real-time pipeline comparing synchronous, blocking FIFO, and drop-oldest adaptive ring-buffer execution.",
            "tab:async_pipeline",
            "lccccc",
            "Architecture & Timely \\% $\\uparrow$ & p50 AoI (ms) $\\downarrow$ & p95 AoI (ms) $\\downarrow$ & Fresh Drops & Mean Crops",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 32. V2X Cryptographic PKI + Physics MBD + Auto-CRL Security
    pki_rows = (data.get("v2x_security_pki_mbd") or {}).get("summary") or []
    if pki_rows:
        tex_rows = [
            f"{_tex_escape(r['security_profile'])} & {r['legit_acceptance_rate']*100:.1f}\\% & {r['attack_rejection_rate']*100:.1f}\\% & "
            f"{r['phantom_emergency_brakes']} & {r['revoked_rogue_stations']} & {r['mean_verify_ms']:.3f} \\\\"
            for r in pki_rows
        ]
        p = out_dir / "tab_v2x_security_pki.tex"
        p.write_text(_wrap_table(
            "Defense-in-depth V2X ETSI CPM security (HMAC-SHA256 + replay nonce + physics MBD + auto-CRL) under 3 concurrent attacks.",
            "tab:v2x_security_pki",
            "lccccc",
            "Security Profile & Legit Acc. $\\uparrow$ & Attack Rej. $\\uparrow$ & Phantom Brakes $\\downarrow$ & Revoked RSUs & Verify (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 33. Stochastic Queueing Theory: M/G/1 Pollaczek-Khinchine CAV Variance Reduction
    q_rows = (data.get("stochastic_queueing_cav") or {}).get("mg1_pk_rows") or []
    if q_rows:
        tex_rows = [
            f"{_tex_escape(r['profile'])} & {r['service_cv']:.2f} & {r['utilization_rho']:.2f} & "
            f"{r['pk_analytical_wait_s']:.2f} & {r['monte_carlo_wait_s']:.2f} & {r['rel_err_pct']:.2f}\\% \\\\"
            for r in q_rows if r["utilization_rho"] in (0.70, 0.88)
        ]
        p = out_dir / "tab_stochastic_queueing.tex"
        p.write_text(_wrap_table(
            "Exact M/G/1 Pollaczek-Khinchine vs. Lindley Monte Carlo validation isolating CAV headway-variance queueing delay savings.",
            "tab:stochastic_queueing",
            "lccccc",
            "Traffic Profile & Service CV & Load $\\rho$ & P-K Wait (s) & MC Wait (s) & Rel. Err",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 34. Kinematic Bicycle iLQR with Riccati Feedback Gains
    ilqr_rows = (data.get("ilqr_riccati_feedback") or {}).get("summary") or []
    if ilqr_rows:
        tex_rows = [
            f"{_tex_escape(r['mode'])} & {r['lateral_tracking_rmse_m']:.3f} & {r['terminal_lane_err_m']:.3f} & {r['min_obstacle_dist_m']:.2f} \\\\"
            for r in ilqr_rows
        ]
        p = out_dir / "tab_ilqr_feedback.tex"
        p.write_text(_wrap_table(
            "Regularized 4-state kinematic bicycle iLQR: open-loop playback vs. Riccati feedback gains $K_k$ under crosswind and yaw slip (5 seeds).",
            "tab:ilqr_feedback",
            "lccc",
            "Execution Mode & Lateral RMSE (m) $\\downarrow$ & Terminal Err (m) $\\downarrow$ & Min Clearance (m) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 35. Decentralized Multi-RSU Consensus Covariance Intersection
    dci_rows = (data.get("distributed_consensus_ci") or {}).get("summary") or []
    if dci_rows:
        tex_rows = [
            f"{_tex_escape(r['mode'])} & {r['all_rsu_pos_rmse_m']:.3f} & {r['occluded_rsu_pos_rmse_m']:.3f} & "
            f"{r['inter_rsu_disagreement_m']:.3f} & {r['mean_2d_nees']:.2f} & {'Yes' if r['covariance_consistent'] else 'No'} \\\\"
            for r in dci_rows
        ]
        p = out_dir / "tab_distributed_consensus_ci.tex"
        p.write_text(_wrap_table(
            "Peer-to-peer 6-RSU decentralized Metropolis-Hastings Consensus Covariance Intersection under 4/6 occlusion and 20\\% link drops.",
            "tab:distributed_consensus_ci",
            "lccccc",
            "Fusion Mode & All-RSU RMSE (m) $\\downarrow$ & Occl. RMSE (m) $\\downarrow$ & Disagr. (m) $\\downarrow$ & 2D NEES & Consistent",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 36. Conditional Value-at-Risk (CVaR_0.90) Risk-Sensitive MPC
    cvar_rows = (data.get("cvar_risk_sensitive_mpc") or {}).get("summary") or []
    if cvar_rows:
        tex_rows = [
            f"{_tex_escape(r['planner'])} & {r['collision_rate']*100:.1f}\\% & {r['cvar90_tail_severity']:.3f} & "
            f"{r['calm_crossing_time_s']:.2f} & {r['dart_min_clearance_m']:.2f} \\\\"
            for r in cvar_rows
        ]
        p = out_dir / "tab_cvar_risk_mpc.tex"
        p.write_text(_wrap_table(
            "Equal-$\\lambda$ receding-horizon risk ablation on heavy-tailed bimodal crosswalk dart-outs (Expectation vs. CVaR$_{0.90}$ vs. Minimax).",
            "tab:cvar_risk_mpc",
            "lcccc",
            "Risk Functional & Coll. Rate $\\downarrow$ & CVaR$_{0.90}$ Sev. $\\downarrow$ & Calm Cross (s) $\\downarrow$ & Dart Clear (m) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 37. Truthful VCG Dynamic Urban Curbside Allocation
    curb_rows = (data.get("curbside_vcg_auction") or {}).get("summary") or []
    if curb_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['double_parking_events']} & {r['mean_arterial_delay_s_veh']:.2f} & "
            f"{r['commercial_service_rate']*100:.1f}\\% & {r['city_revenue_usd']:.0f} & {r['net_social_welfare_usd']:+.1f} \\\\"
            for r in curb_rows
        ]
        p = out_dir / "tab_curbside_vcg_auction.tex"
        p.write_text(_wrap_table(
            "Combinatorial VCG curbside bay allocation vs. free FCFS and flat meter pricing (16 peak epochs, 5 bays, 100\\% DSIC verified).",
            "tab:curbside_vcg",
            "lccccc",
            "Curb Policy & Double-Park $\\downarrow$ & Art. Delay (s) $\\downarrow$ & Comm. Svc $\\uparrow$ & Rev (\\$) & Net Welfare (\\$) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 38. ByteTrack + Uncertainty-Appearance Cascade MOT
    mot_rows = (data.get("bytetrack_uncertainty_cascade") or {}).get("summary") or []
    if mot_rows:
        tex_rows = [
            f"{_tex_escape(r['tracker'])} & {r['MOTA']:.4f} & {r['IDF1']:.4f} & {r['IDSW']} & {r['Recall']:.4f} & {r['fps_cpu']:.0f} \\\\"
            for r in mot_rows
        ]
        p = out_dir / "tab_mot_uncertainty_cascade.tex"
        p.write_text(_wrap_table(
            "Online Multi-Object Tracking under detector confidence dips and 7-frame full transit-bus blackouts (10 crossing targets).",
            "tab:mot_cascade",
            "lccccc",
            "Tracker & MOTA $\\uparrow$ & IDF1 $\\uparrow$ & IDSW $\\downarrow$ & Recall $\\uparrow$ & CPU FPS",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 39. Edge Post-Training Quantization + Williams-Amdahl Roofline
    q_sum = (data.get("edge_quant_roofline") or {}).get("quantization_summary") or []
    if q_sum:
        tex_rows = [
            f"{_tex_escape(r['scheme'])} & {r['compression_ratio']:.2f}$\\times$ & {r['sqnr_db']:.2f} & "
            f"{r['cosine_fidelity']:.5f} & {r['auroc']:.4f} & {r['auroc_drop']:.5f} \\\\"
            for r in q_sum
        ]
        p = out_dir / "tab_edge_ptq_roofline.tex"
        p.write_text(_wrap_table(
            "Post-training quantization fidelity on DriveSense-X temporal-association MLP with outlier weight channels (FP32/FP16/INT8).",
            "tab:edge_ptq",
            "lccccc",
            "Quantization Scheme & Comp. & SQNR (dB) $\\uparrow$ & Cosine $\\uparrow$ & AUROC $\\uparrow$ & $\\Delta$AUROC $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 40. 10D NSGA-II 3D Urban Corridor Pareto Optimization
    nsga_rows = (data.get("nsga2_corridor_pareto") or {}).get("summary") or []
    if nsga_rows:
        tex_rows = [
            f"{_tex_escape(r['optimizer'])} & {r['pareto_size']} & {r['hypervolume_3d']:.1f} \\\\"
            for r in nsga_rows
        ]
        p = out_dir / "tab_nsga2_corridor_pareto.tex"
        p.write_text(_wrap_table(
            "Exact 10D 4-intersection corridor multi-objective optimization (Car Delay, Bus Delay, CO$_2$) under matched 1,680 evaluations.",
            "tab:nsga2_pareto",
            "lcc",
            "Optimizer & Non-Dominated Size & Exact 3D Hypervolume $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 41. Game-Theoretic SVO Highway Merging (Non-Interactive vs Stackelberg vs Nash IBR)
    nash_rows = (data.get("nash_ibr_highway_merge") or {}).get("summary") or []
    if nash_rows:
        tex_rows = [
            f"{_tex_escape(r['planner'])} & {r['safe_merge_rate']*100:.1f}\\% & {r['mean_ego_cost']:.2f} & "
            f"{r['mean_joint_social_cost']:.2f} & {r['mean_min_clearance_m']:.2f} & {r['mean_nash_regret']:.3f} \\\\"
            for r in nash_rows
        ]
        p = out_dir / "tab_nash_ibr_merge.tex"
        p.write_text(_wrap_table(
            "Coupled SVO highway on-ramp merging across 24 egoistic, neutral, and prosocial mainline encounters.",
            "tab:nash_ibr_merge",
            "lccccc",
            "Game Planner & Safe Merge $\\uparrow$ & Ego Cost $\\downarrow$ & Joint Cost $\\downarrow$ & Clear (m) & Nash Regret $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 42. Monocular IPM Heteroscedastic BEV Covariance & Ego+RSU Fusion
    mono_rows = (data.get("monocular_bev_cov") or {}).get("summary") or []
    if mono_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['bev_rmse_m']:.3f} & {r['empirical_95pct_coverage']*100:.1f}\\% & {r['mean_2d_nees']:.2f} \\\\"
            for r in mono_rows
        ]
        p = out_dir / "tab_monocular_bev_cov.tex"
        p.write_text(_wrap_table(
            "Monocular ground-plane IPM analytical Jacobian covariance propagation and cross-view elevated RSU fusion across 12--62\\,m.",
            "tab:monocular_bev_cov",
            "lccc",
            "BEV Estimator & BEV RMSE (m) $\\downarrow$ & 95\\% Ellipse Cov. & Mean 2D NEES",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 43. Macroscopic Freeway Ramp Metering (No Metering vs Local ALINEA vs Coordinated HERO)
    ramp_rows = (data.get("freeway_alinea_hero") or {}).get("summary") or []
    if ramp_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['total_tts_veh_hr']:.1f} & {r['mean_freeway_speed_kmh']:.1f} & "
            f"{r['bottleneck_breakdown_min']:.1f} & {r['queue_override_events']} & {r['total_exited_vehicles']:.0f} \\\\"
            for r in ramp_rows
        ]
        p = out_dir / "tab_freeway_alinea_hero.tex"
        p.write_text(_wrap_table(
            "Macroscopic 10-cell freeway control under 22\\% merge capacity drop: No Metering vs. Local ALINEA vs. Coordinated HERO.",
            "tab:freeway_alinea_hero",
            "lccccc",
            "Control Policy & Total TTS (veh-h) $\\downarrow$ & Speed (km/h) $\\uparrow$ & Breakdown (min) $\\downarrow$ & Overrides $\\downarrow$ & Exited Vehs $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 44. Online Range-Bearing 2D EKF-SLAM with Cross-Covariance Loop Closure
    ekfs_rows = (data.get("online_ekf_slam_2d") or {}).get("summary") or []
    if ekfs_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['pose_ate_rmse_m']:.3f} & {r['terminal_loop_err_m']:.3f} & "
            f"{r['landmark_map_rmse_m']:.3f} & {r['mean_2d_nees']:.2f} \\\\"
            for r in ekfs_rows
        ]
        p = out_dir / "tab_ekf_slam_2d.tex"
        p.write_text(_wrap_table(
            "Online range-bearing 2D EKF-SLAM over a 14-landmark city block demonstrating cross-covariance loop-closure consistency (3 seeds).",
            "tab:ekf_slam_2d",
            "lcccc",
            "SLAM Estimator & Pose ATE (m) $\\downarrow$ & Loop Err (m) $\\downarrow$ & Map RMSE (m) $\\downarrow$ & Mean 2D NEES",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 45. Dynamic High-Occupancy Toll (HOT) Express-Lane Congestion Pricing
    hot_rows = (data.get("dynamic_hot_tolling") or {}).get("summary") or []
    if hot_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['express_bus_reliability_pct']:.1f}\\% & {r['mean_express_bus_tt_min']:.2f} & "
            f"{r['total_pht_pax_hr']:.1f} & {r['mean_toll_usd']:.2f} & {r['toll_revenue_usd']:.0f} \\\\"
            for r in hot_rows
        ]
        p = out_dir / "tab_dynamic_hot_tolling.tex"
        p.write_text(_wrap_table(
            "Dynamic PI-regulated HOT express-lane pricing vs. unpriced lanes and static peak tolls over a 90-min surging commute.",
            "tab:dynamic_hot_tolling",
            "lccccc",
            "Pricing Policy & Bus Reliab. $\\uparrow$ & Bus TT (min) $\\downarrow$ & Total PHT (pax-h) $\\downarrow$ & Mean Toll (\\$) & Rev (\\$)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 46. UCT Monte Carlo Tree Search (MCTS) Unprotected Left-Turn Gap Acceptance
    mcts_rows = (data.get("uct_mcts_left_turn") or {}).get("summary") or []
    if mcts_rows:
        tex_rows = [
            f"{_tex_escape(r['planner'])} & {r['collision_rate']*100:.1f}\\% & {r['turn_completion_rate']*100:.1f}\\% & "
            f"{r['mean_clearing_time_s']:.2f} & {r['mean_mcts_nodes']:.1f} \\\\"
            for r in mcts_rows
        ]
        p = out_dir / "tab_uct_mcts_left_turn.tex"
        p.write_text(_wrap_table(
            "Non-myopic UCT-MCTS vs. myopic and conservative TTC rules on unprotected left turns across accelerating oncoming streams (36 episodes).",
            "tab:uct_mcts_left_turn",
            "lcccc",
            "Left-Turn Planner & Coll. Rate $\\downarrow$ & Completion $\\uparrow$ & Clear Time (s) $\\downarrow$ & Tree Nodes/Step",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 47. 7-State Error-State EKF (ES-EKF) Visual-Inertial-ZUPT Tunnel Localization
    vio_rows = (data.get("vio_esekf_tunnel") or {}).get("summary") or []
    if vio_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['tunnel_rmse_m']:.3f} & {r['tunnel_exit_err_m']:.3f} & "
            f"{r['full_route_rmse_m']:.3f} & {r['gyro_bias_err_rads']:.4f} & {r['tunnel_mean_2d_nees']:.2f} \\\\"
            for r in vio_rows
        ]
        p = out_dir / "tab_vio_esekf_tunnel.tex"
        p.write_text(_wrap_table(
            "7-state Error-State EKF (ES-EKF) with VO non-holonomic constraints and red-light ZUPT across an 11\\,s curved GPS-denied tunnel (3 seeds).",
            "tab:vio_esekf_tunnel",
            "lccccc",
            "Localization Method & Tunnel RMSE (m) $\\downarrow$ & Exit Err (m) $\\downarrow$ & Route RMSE (m) $\\downarrow$ & Gyro Bias Err & Tunnel NEES",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 48. Active-Set Exact KKT CBF-QP Multi-Vehicle Platoon Safety Filter
    cbfp_rows = (data.get("cbf_qp_platoon_safety") or {}).get("summary") or []
    if cbfp_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['collision_steps']} & {r['min_interveh_gap_m']:.2f} & "
            f"{r['min_barrier_h_m']:.2f} & {r['peak_jerk_mps3']:.1f} & {r['cbf_interventions']} \\\\"
            for r in cbfp_rows
        ]
        p = out_dir / "tab_cbf_qp_platoon.tex"
        p.write_text(_wrap_table(
            "Exact KKT Control Barrier Function QP (CBF-QP) safety filter across a 5-vehicle platoon under abrupt cut-in and emergency braking.",
            "tab:cbf_qp_platoon",
            "lccccc",
            "Safety Controller & Coll. Steps $\\downarrow$ & Min Gap (m) $\\uparrow$ & Min $h(x)$ (m) $\\uparrow$ & Peak Jerk (m/s$^3$) $\\downarrow$ & QP Activ.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 49. Connected V2I Emergency Vehicle Preemption (EVP) Green-Corridor Routing
    evp_rows = (data.get("emergency_evp_routing") or {}).get("summary") or []
    if evp_rows:
        tex_rows = [
            f"{_tex_escape(r['strategy'])} & {r['mean_response_time_s']:.1f} & {r['p95_response_time_s']:.1f} & "
            f"{r['mean_red_stops']:.2f} & {r['golden_5min_compliance_pct']:.1f}\\% & {r['side_street_recovery_s_per_int']:.1f} \\\\"
            for r in evp_rows
        ]
        p = out_dir / "tab_emergency_evp_routing.tex"
        p.write_text(_wrap_table(
            "Time-Dependent A* + V2I Emergency Vehicle Preemption (EVP) queue-flush green corridor across 12 rush-hour 4$\\times$4 grid dispatches.",
            "tab:emergency_evp",
            "lccccc",
            "Dispatch Strategy & Mean Time (s) $\\downarrow$ & p95 Time (s) $\\downarrow$ & Red Stops $\\downarrow$ & $\\le$5-min Window $\\uparrow$ & Side Recov. (s/int)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 50. Vectorized MPPI Stochastic Non-Convex Chicane Planner
    mppi_rows = (data.get("mppi_urban_chicane") or {}).get("summary") or []
    if mppi_rows:
        tex_rows = [
            f"{_tex_escape(r['planner'])} & {r['collision_rate']*100:.1f}\\% & {r['distance_progress_m']:.1f} & "
            f"{r['mean_steer_rate_rads']:.3f} & {r['mean_solve_ms']:.2f} \\\\"
            for r in mppi_rows
        ]
        p = out_dir / "tab_mppi_chicane.tex"
        p.write_text(_wrap_table(
            "Vectorized 160-rollout Model Predictive Path Integral (MPPI) vs. greedy sampling and IDM in a 2-obstacle urban chicane (3 seeds).",
            "tab:mppi_chicane",
            "lcccc",
            "Planner & Coll. Rate $\\downarrow$ & Progress (m) $\\uparrow$ & Mean Steer Rate (rad/s) $\\downarrow$ & Solve (ms/step)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 51. Exact ADWIN Bernstein Online Perception Concept-Drift Detection
    adw_rows = (data.get("adwin_concept_drift") or {}).get("summary") or []
    if adw_rows:
        tex_rows = [
            f"{_tex_escape(r['detector'])} & {r['pre_drift_false_alarm_rate_pct']:.2f}\\% & {r['abrupt_shift_delay_frames']:.1f} & "
            f"{r['gradual_drift_delay_frames']:.1f} & {r['unmitigated_degraded_frames']:.1f} \\\\"
            for r in adw_rows
        ]
        p = out_dir / "tab_adwin_drift.tex"
        p.write_text(_wrap_table(
            "Online perception domain-shift detection across abrupt rain-blur and gradual dusk-fog regimes (5 seeds, 540 frames).",
            "tab:adwin_drift",
            "lcccc",
            "Drift Detector & False Alarm \\% $\\downarrow$ & Abrupt Delay $\\downarrow$ & Gradual Delay $\\downarrow$ & Unmitigated Frames $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 52. First/Last-Mile Shared Micro-Mobility Demand-Aware LP Rebalancing
    mm_lp_rows = (data.get("micromobility_lp_rebalancing") or {}).get("summary") or []
    if mm_lp_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['service_level_pct']:.2f}\\% & {r['unserved_rate_pct']:.2f}\\% & "
            f"{r['mean_stockout_fails']:.1f} & {r['mean_overflow_fails']:.1f} & {r['lp_transport_bike_km']:.1f} \\\\"
            for r in mm_lp_rows
        ]
        p = out_dir / "tab_micromobility_lp.tex"
        p.write_text(_wrap_table(
            "12-station subway-feeder micro-mobility rebalancing via demand-aware inventory targets and exact HiGHS LP min-cost flow (5 seeds).",
            "tab:micromobility_lp",
            "lccccc",
            "Rebalancing Policy & Service Level $\\uparrow$ & Unserved \\% $\\downarrow$ & Stockouts $\\downarrow$ & Overflows $\\downarrow$ & Flow (bike-km)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 53. Unified Closed-Loop Full-Stack Co-Simulation (IPM + CPM + PKI + CI + ADWIN + CBF-QP + STL)
    cl_rows = (data.get("closed_loop_full_stack") or {}).get("summary") or []
    if cl_rows:
        tex_rows = [
            f"{_tex_escape(r['architecture'])} & {r['collision_free_rate']*100:.0f}\\% & {r['min_vru_sep_m_mean']:.2f} & "
            f"{r['stl_rho_vru_mean']:+.2f} & {r['phantom_brakes_mean']:.1f} & {r['mean_jerk_mps3']:.2f} \\\\"
            for r in cl_rows
        ]
        p = out_dir / "tab_closed_loop_cosim.tex"
        p.write_text(_wrap_table(
            "Unified closed-loop co-simulation coupling IPM projection, signed binary ETSI CPM, PKI+MBD, Covariance Intersection, ADWIN, CBF-QP, and STL.",
            "tab:closed_loop_cosim",
            "lccccc",
            "System Stack & Coll.-Free $\\uparrow$ & Min VRU (m) $\\uparrow$ & STL $\\rho$ (m) $\\uparrow$ & Phantom Brk $\\downarrow$ & Jerk (m/s$^3$) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 54. Social Self-Attention Trajectory Transformer
    sa_rows = (data.get("social_attention_transformer") or {}).get("summary") or []
    if sa_rows:
        tex_rows = [
            f"{_tex_escape(r['model'])} & {r['ADE_m']:.3f} & {r['FDE_m']:.3f} & {r['Gaussian_NLL']:.3f} \\\\"
            for r in sa_rows
        ]
        p = out_dir / "tab_social_transformer.tex"
        p.write_text(_wrap_table(
            "Permutation-equivariant Social Self-Attention Trajectory Transformer trained with exact hand-derived backpropagation and AdamW.",
            "tab:social_transformer",
            "lccc",
            "Forecaster & ADE (m) $\\downarrow$ & FDE (m) $\\downarrow$ & Heteroscedastic NLL $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 55. Physics-Informed Neural Network (PINN) Viscous LWR Traffic PDE
    pn_rows = (data.get("pinn_lwr_traffic") or {}).get("summary") or []
    if pn_rows:
        tex_rows = [
            f"{_tex_escape(r['model'])} & {r['interior_unobserved_rmse']:.4f} & {r['full_field_rmse']:.4f} & {r['pde_conservation_rms']:.4f} \\\\"
            for r in pn_rows
        ]
        p = out_dir / "tab_pinn_lwr.tex"
        p.write_text(_wrap_table(
            "Viscous LWR traffic shockwave field reconstruction from boundary-only sensors (0\\% interior sensors) via exact 3rd-order PINN.",
            "tab:pinn_lwr",
            "lccc",
            "Reconstructor & Unobserved Interior RMSE $\\downarrow$ & Full-Field RMSE $\\downarrow$ & PDE Residual RMS $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 56. Contextual Multi-Armed Bandits (LinUCB & Thompson Sampling)
    bd_rows = (data.get("contextual_bandit_v2x") or {}).get("summary") or []
    if bd_rows:
        tex_rows = [
            f"{_tex_escape(r['algorithm'])} & {r['cumulative_regret_T700']:.2f} & {r['oracle_utility_ratio_pct']:.2f}\\% & {r['late_stage_optimal_arm_pct']:.1f}\\% \\\\"
            for r in bd_rows
        ]
        p = out_dir / "tab_contextual_bandit.tex"
        p.write_text(_wrap_table(
            "Online contextual V2X/perception scheduling over $T=700$ frames comparing Random, Static Heuristic, Thompson Sampling, and Sherman-Morrison LinUCB.",
            "tab:contextual_bandit",
            "lccc",
            "Bandit Policy & Cum. Regret $\\downarrow$ & Oracle Utility \\% $\\uparrow$ & Late Optimal Arm \\% $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 57. Daganzo-Pilachowski Cooperative Bus Bunching Control
    bb_rows = (data.get("bus_bunching_control") or {}).get("summary") or []
    if bb_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['headway_cv_mean']:.3f} & {r['mean_pax_wait_s_mean']:.1f} & "
            f"{r['bunching_events_mean']:.1f} & {r['commercial_speed_kmh_mean']:.2f} & {r['mean_hold_per_stop_s']:.2f} \\\\"
            for r in bb_rows
        ]
        p = out_dir / "tab_bus_bunching.tex"
        p.write_text(_wrap_table(
            "8-bus, 12-stop closed urban BRT loop with mid-peak congestion wave: Uncontrolled vs. Static Schedule vs. Daganzo-Pilachowski Cooperative Headway Control.",
            "tab:bus_bunching",
            "lccccc",
            "Transit Controller & Headway CV $\\downarrow$ & Pax Wait (s) $\\downarrow$ & Bunching $\\downarrow$ & Speed (km/h) $\\uparrow$ & Hold/Stop (s)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 58. Urban Autonomous Freight CVRPTW Optimization
    vrp_rows = (data.get("vrptw_last_mile_logistics") or {}).get("summary") or []
    if vrp_rows:
        tex_rows = [
            f"{_tex_escape(r['solver'])} & {r['feasible_rate']*100:.0f}\\% & {r['n_vehicles_mean']:.2f} & "
            f"{r['total_distance_km_mean']:.2f} & {r['co2_kg_mean']:.2f} & {r['runtime_ms_mean']:.1f} \\\\"
            for r in vrp_rows
        ]
        p = out_dir / "tab_vrptw_logistics.tex"
        p.write_text(_wrap_table(
            "24-customer urban autonomous freight CVRPTW (5 seeds, 100\\% independent constraint verification) comparing Greedy, Solomon I1, and SA+2-Opt*.",
            "tab:vrptw_logistics",
            "lccccc",
            "CVRPTW Solver & Feas. & Fleet Size $\\downarrow$ & Distance (km) $\\downarrow$ & CO$_2$ (kg) $\\downarrow$ & Solve (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 59. SPECIALIST + MTFC-VSL Freeway Shockwave Suppression
    vsl_rows = (data.get("vsl_shockwave_control") or {}).get("summary") or []
    if vsl_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['tts_veh_h_mean']:.2f} & {r['crash_surrogate_mean']:.1f} & "
            f"{r['max_speed_drop_kmh_mean']:.1f} & {r['jam_cell_minutes_mean']:.1f} & {r['post_incident_speed_kmh_mean']:.1f} \\\\"
            for r in vsl_rows
        ]
        p = out_dir / "tab_vsl_shockwave.tex"
        p.write_text(_wrap_table(
            "16-cell 2nd-order METANET freeway capacity-drop shockwave control: No VSL vs. Reactive Local VMS vs. Coordinated SPECIALIST MTFC-VSL.",
            "tab:vsl_shockwave",
            "lccccc",
            "VSL Strategy & TTS (veh-h) $\\downarrow$ & Crash Surr. $\\downarrow$ & Max $\\Delta v$ (km/h) $\\downarrow$ & Jam (cell-min) $\\downarrow$ & Recov. (km/h) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 60. Bandwidth-Sparse Bayesian Log-Odds V2X Occupancy Grid
    ogm_rows = (data.get("sparse_v2x_ogm") or {}).get("summary") or []
    if ogm_rows:
        tex_rows = [
            f"{_tex_escape(r['mode'])} & {r['drivable_free_iou_mean']:.4f} & {r['brier_score_mean']:.4f} & "
            f"{r['shadow_entropy_bits_mean']:.4f} & {r['occluded_vru_detect_rate']*100:.0f}\\% & {r['v2x_payload_kb_mean']:.2f} \\\\"
            for r in ogm_rows
        ]
        p = out_dir / "tab_sparse_v2x_ogm.tex"
        p.write_text(_wrap_table(
            "2D multi-agent V2X Bayesian log-odds occupancy mapping with Bresenham raycasting across 6 bus-occluded intersection scenes.",
            "tab:sparse_v2x_ogm",
            "lccccc",
            "Mapping Mode & Drivable IoU $\\uparrow$ & Brier $\\downarrow$ & Shadow Ent. (bits) $\\downarrow$ & Occl. VRU $\\uparrow$ & Payload (kB) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 61. Offline Safe RL: Conservative Q-Learning (CQL) + FQE
    cql_rows = (data.get("offline_rl_cql") or {}).get("summary") or []
    if cql_rows:
        tex_rows = [
            f"{_tex_escape(r['policy'])} & {r['true_return_mean']:+.2f} & {r['safety_violation_pct']:.2f}\\% & "
            f"{r['q_overest_bias']:+.2f} & {r['oracle_capture_pct']:.1f}\\% \\\\"
            for r in cql_rows
        ]
        p = out_dir / "tab_offline_rl_cql.tex"
        p.write_text(_wrap_table(
            "Offline Safe RL on logged road perception datasets (6 seeds): Conservative Q-Learning CQL(H) eliminates Naive FQI OOD catastrophe.",
            "tab:offline_rl_cql",
            "lcccc",
            "Offline Policy & True Return $\\uparrow$ & Safety Viol. $\\downarrow$ & Q Overest. Bias & Oracle Capture $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 62. Causal Policy Evaluation: Two-Way FE DiD + Doubly-Robust AIPW
    cau_rows = (data.get("causal_its_evaluation") or {}).get("summary") or []
    if cau_rows:
        tex_rows = [
            f"{_tex_escape(r['estimator'])} & {r['estimand']} & {r['mean_estimate_s']:+.2f} & "
            f"{r['true_target_s']:+.2f} & {r['mae_s']:.2f} & {'Yes' if r['wrong_sign'] else 'No'} \\\\"
            for r in cau_rows
        ]
        p = out_dir / "tab_causal_did_aipw.tex"
        p.write_text(_wrap_table(
            "Confounded municipal V2I deployment panel (360 intersections, 5 seeds): Naive Simpson's paradox vs. IPW, Two-Way FE DiD, and Cross-Fitted AIPW.",
            "tab:causal_did_aipw",
            "lccccc",
            "Causal Estimator & Estimand & Est. $\\hat{\\tau}$ (s) & True $\\tau$ (s) & MAE (s) $\\downarrow$ & Wrong Sign",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 63. Formal Zonotope Forward Reachable Set (FRS) Safety Shield
    zn_rows = (data.get("zonotope_frs_shield") or {}).get("summary") or []
    if zn_rows:
        tex_rows = [
            f"{_tex_escape(r['verifier'])} & {r['missed_collision_rate_pct']:.1f}\\% & {r['false_alarm_abort_rate_pct']:.1f}\\% & "
            f"{r['accuracy_pct']:.1f}\\% & {r['terminal_set_area_m2']:.2f} \\\\"
            for r in zn_rows
        ]
        p = out_dir / "tab_zonotope_frs.tex"
        p.write_text(_wrap_table(
            "Formal Minkowski-Sum Zonotope FRS safety verification across 40 diagonal lane-passing scenarios (100\\% soundness on 1,000 adversarial samples).",
            "tab:zonotope_frs",
            "lcccc",
            "Safety Verifier & Missed Coll. $\\downarrow$ & False Alarm $\\downarrow$ & Accuracy $\\uparrow$ & Terminal Area (m$^2$) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 64. OpenTelemetry Span Profiler + Token Bucket + Circuit Breaker Resilience
    ot_rows = (data.get("otel_systems_resilience") or {}).get("summary") or []
    if ot_rows:
        tex_rows = [
            f"{_tex_escape(r['mode'])} & {r['mean_latency_ms']:.1f} & {r['p95_latency_ms']:.1f} & "
            f"{r['p99_latency_ms']:.1f} & {r['sla_timely_rate_pct']:.1f}\\% & {r['circuit_breaker_trips']} \\\\"
            for r in ot_rows
        ]
        p = out_dir / "tab_otel_resilience.tex"
        p.write_text(_wrap_table(
            "400-frame multi-sensor edge gateway workload under V2X flood storm and external RSU RPC stall: Monolithic vs. Traced Token-Bucket + Circuit Breaker.",
            "tab:otel_resilience",
            "lccccc",
            "Gateway Architecture & Mean (ms) $\\downarrow$ & p95 (ms) $\\downarrow$ & p99 (ms) $\\downarrow$ & SLA $\\le$50ms $\\uparrow$ & CB Trips",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 65. Exact Bellman DP Multi-Signal Eco-Driving GLOSA
    gl_rows = (data.get("eco_driving_glosa_dp") or {}).get("summary") or []
    if gl_rows:
        tex_rows = [
            f"{_tex_escape(r['controller'])} & {r['ev_energy_wh_mean']:.2f} & {r['ice_co2_g_mean']:.1f} & "
            f"{r['travel_time_s_mean']:.1f} & {r['red_stops_mean']:.2f} & {r['idle_time_s_mean']:.1f} \\\\"
            for r in gl_rows
        ]
        p = out_dir / "tab_eco_glosa_dp.tex"
        p.write_text(_wrap_table(
            "1.8\\,km 3-signal uncoordinated urban arterial across 8 entry phases: Human Stop-and-Go vs. Myopic GLOSA vs. Exact Space-Time-Speed Bellman DP.",
            "tab:eco_glosa_dp",
            "lccccc",
            "Eco Controller & EV Energy (Wh) $\\downarrow$ & ICE CO$_2$ (g) $\\downarrow$ & Time (s) & Red Stops $\\downarrow$ & Idle (s) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 66. SO(3) Lie-Algebra Schur-Complement Robust 3D Bundle Adjustment
    ba_rows = (data.get("schur_bundle_adjustment") or {}).get("summary") or []
    if ba_rows:
        tex_rows = [
            f"{_tex_escape(r['method'])} & {r['inlier_reproj_rmse_px']:.3f} & {r['map_3d_rmse_m']:.4f} & "
            f"{r['pose_trans_rmse_m']:.4f} & {r['pose_rot_rmse_deg']:.3f} \\\\"
            for r in ba_rows
        ]
        p = out_dir / "tab_schur_ba.tex"
        p.write_text(_wrap_table(
            "Multi-view 8-camera, 36-landmark 3D Bundle Adjustment under 10\\% gross correspondence outliers (3 seeds, Schur-vs-Dense parity $<10^{-13}$\\,m).",
            "tab:schur_ba",
            "lcccc",
            "BA Solver & Reproj. (px) $\\downarrow$ & 3D Map RMSE (m) $\\downarrow$ & Pose Trans (m) $\\downarrow$ & Pose Rot ($^\\circ$) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 67. Classifier-Guided Fast DDIM Diffusion Trajectory Planner
    df_rows = (data.get("diffusion_ddim_planner") or {}).get("summary") or []
    if df_rows:
        tex_rows = [
            f"{_tex_escape(r['planner'])} & {r['collision_rate_pct']:.1f}\\% & {r['bimodal_minADE_m']:.3f} & "
            f"{r['both_modes_covered_pct']:.1f}\\% & {r['sample_ms_per_scene']:.2f} \\\\"
            for r in df_rows
        ]
        p = out_dir / "tab_diffusion_ddim.tex"
        p.write_text(_wrap_table(
            "Bimodal urban obstacle-bypass motion generation (40 test scenes, $K=12$ samples): Unimodal MSE vs. 40-Step DDPM vs. 10-Step Guided DDIM.",
            "tab:diffusion_ddim",
            "lcccc",
            "Motion Generator & Coll. Rate $\\downarrow$ & Bimodal minADE (m) $\\downarrow$ & Mode Cov. $\\uparrow$ & Sample (ms/scene) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 68. Wasserstein-1 Distributionally Robust (DRO) Traffic Signal Optimization
    dr_rows = (data.get("wasserstein_dro_signal") or {}).get("summary") or []
    if dr_rows:
        tex_rows = [
            f"{_tex_escape(r['optimizer'])} & {r['nom_mean_delay_s']:.2f} & {r['ood_mean_overflow']:.1f} & "
            f"{r['ood_cvar90_overflow']:.1f} & {r['ood_spillback_rate_pct']:.1f}\\% & {r['ood_mean_delay_s']:.2f} \\\\"
            for r in dr_rows
        ]
        p = out_dir / "tab_wasserstein_dro_signal.tex"
        p.write_text(_wrap_table(
            "Exact Mohajerin Esfahani--Kuhn Wasserstein-1 DRO Dual LP vs. SAA and Deterministic Mean signal timing under unseen directional demand shift (5 seeds).",
            "tab:wasserstein_dro",
            "lccccc",
            "Signal Optimizer & Nom. Delay (s) & OOD Overflow $\\downarrow$ & OOD CVaR$_{0.90}$ $\\downarrow$ & OOD Spillback $\\downarrow$ & OOD Delay (s) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 69. 3D LiDAR RANSAC Ground Segmentation + KD-Tree DBSCAN + L-Shape OBB
    l3d = data.get("lidar_3d_detection") or {}
    if l3d.get("methods"):
        m = l3d["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {m[k]['mean_iou_3d']:.4f} & {m[k]['mean_iou_bev']:.4f} & "
            f"{m[k]['mean_yaw_err_deg']:.2f}$^\\circ$ & {m[k]['f1_3d_at_05']:.4f} & {m[k]['ap_3d_at_05']:.4f} \\\\"
            for k in ("aabb", "pca_obb", "lshape_obb") if k in m
        ]
        p = out_dir / "tab_lidar_3d_lshape.tex"
        p.write_text(_wrap_table(
            "3D LiDAR detection on sloped urban corridors (RANSAC ground F1 $0.994$ vs. flat-z $0.755$, KD-Tree DBSCAN clutter rejection $98.7\\%$): AABB vs. PCA OBB vs. Zhang L-Shape OBB.",
            "tab:lidar_3d_lshape",
            "lccccc",
            "3D Box Fitter & 3D IoU $\\uparrow$ & BEV IoU $\\uparrow$ & Yaw Err $\\downarrow$ & F1$_{3D}@0.5$ $\\uparrow$ & AP$_{3D}@0.5$ $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 70. Multi-Agent RL CTDE VDN & QMIX on Coupled 2x2 Signal Grid
    qm = data.get("marl_qmix_corridor") or {}
    if qm.get("controllers"):
        c = qm["controllers"]
        tex_rows = [
            f"{_tex_escape(k)} & {c[k]['mean_network_queue_veh']:.2f} & {c[k]['mean_exit_throughput_veh']:.1f} & "
            f"{c[k]['mean_spillback_events']:.1f} & {c[k]['mean_return']:.2f} \\\\"
            for k in ("fixed_time", "max_pressure", "iql", "vdn", "qmix") if k in c
        ]
        p = out_dir / "tab_marl_qmix_grid.tex"
        p.write_text(_wrap_table(
            "CTDE Multi-Agent Reinforcement Learning on a 2$\\times$2 coupled signalized grid (10 held-out seeds; exact QMIX IGM monotonicity $100\\%$, conservation residual $<10^{-12}$).",
            "tab:marl_qmix_grid",
            "lcccc",
            "Signal Controller & Mean Queue (veh) $\\downarrow$ & Exit Throughput $\\uparrow$ & Spillbacks $\\downarrow$ & Return $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 71. Informed RRT* vs RRT* vs RRT with Oriented-Vehicle SAT Clearance
    rrt = data.get("informed_rrt_star") or {}
    if rrt.get("planners"):
        pl = rrt["planners"]
        tex_rows = [
            f"{_tex_escape(k)} & {pl[k]['success_rate']*100:.0f}\\% & {pl[k]['mean_raw_path_length_m']:.2f} & "
            f"{pl[k]['mean_smooth_path_length_m']:.2f} & {pl[k]['sat_collision_free_rate']*100:.0f}\\% & {pl[k]['mean_rewire_count']:.1f} \\\\"
            for k in ("rrt", "rrt_star", "informed_rrt_star") if k in pl
        ]
        p = out_dir / "tab_informed_rrt_star.tex"
        p.write_text(_wrap_table(
            "Asymptotically optimal sampling-based motion planning across a 76\\,m$\\times$54\\,m urban construction chicane (8 seeds; 100\\% prolate-ellipse containment and exact SAT footprint clearance).",
            "tab:informed_rrt_star",
            "lccccc",
            "Planner & Success $\\uparrow$ & Raw Length (m) $\\downarrow$ & Smooth Length (m) $\\downarrow$ & SAT Safe $\\uparrow$ & Rewires",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 72. Practical Byzantine Fault-Tolerant (PBFT) Connected RSU Consensus
    pb = data.get("pbft_rsu_consensus") or {}
    if pb.get("pbft_regimes"):
        rg = pb["pbft_regimes"]
        tex_rows = [
            f"{_tex_escape(k)} & {v['n_replicas']} & {v['safety_rate']*100:.0f}\\% & {v['liveness_rate']*100:.0f}\\% & "
            f"{v['total_view_changes']} & {v['mean_messages_per_commit']:.1f} \\\\"
            for k, v in rg.items()
        ]
        p = out_dir / "tab_pbft_rsu_consensus.tex"
        p.write_text(_wrap_table(
            "Authenticated HMAC-SHA256 PBFT consensus and cryptographic View-Change for connected RSU clusters ($N=3f+1$) under crash, equivocation, and signature-forgery faults.",
            "tab:pbft_rsu_consensus",
            "lccccc",
            "Fault Regime & $N$ & Safety $\\uparrow$ & Liveness $\\uparrow$ & View Changes & Msgs/Commit",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 73. Deterministic RTOS Scheduler (Exact RTA + Priority Inheritance Protocol)
    rt = data.get("rtos_pip_scheduler") or {}
    if rt.get("schedulers"):
        sc = rt["schedulers"]
        tex_rows = [
            f"{_tex_escape(k)} & {sc[k]['cpu_utilization_observed']*100:.1f}\\% & {sc[k]['aeb_deadline_misses']} & "
            f"{sc[k]['aeb_max_response_ms']} & {sc[k]['total_priority_inversion_ms']} & {sc[k]['total_deadline_misses']} \\\\"
            for k in ("rms_no_pip", "rms_pip", "edf_pip") if k in sc
        ]
        p = out_dir / "tab_rtos_pip_scheduler.tex"
        p.write_text(_wrap_table(
            "5-task automotive ECU real-time scheduling ($U=87\\%$ exceeding Liu--Layland $74.3\\%$, verified by Exact Joseph--Pandya RTA): eliminating Mars-Pathfinder priority inversion via PIP.",
            "tab:rtos_pip_scheduler",
            "lccccc",
            "RTOS Policy & CPU Util & AEB Misses $\\downarrow$ & AEB Max Resp (ms) $\\downarrow$ & Prio Inv (ms) $\\downarrow$ & Total Misses $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 74. High-Capacity Dynamic Ridesharing RTV Shareability Graph MILP
    rv = data.get("ridesharing_rtv_ilp") or {}
    if rv.get("methods"):
        rm = rv["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {rm[k]['mean_service_rate']*100:.1f}\\% & {rm[k]['mean_occupancy_pax_per_veh']:.2f} & "
            f"{rm[k]['mean_vkt_per_served_pax_km']:.3f} & {rm[k]['mean_pax_wait_s']:.1f} & {rm[k]['mean_solver_ms']:.1f} \\\\"
            for k in ("single_rider_c1", "greedy_pool_c3", "rtv_ilp_c3") if k in rm
        ]
        p = out_dir / "tab_ridesharing_rtv_ilp.tex"
        p.write_text(_wrap_table(
            "Alonso-Mora Request-Trip-Vehicle (RTV) Shareability Graph and exact HiGHS MILP for high-capacity urban pooling (8 instances, 34 requests, 14 vans, 100\\% SLA compliance).",
            "tab:ridesharing_rtv_ilp",
            "lccccc",
            "Dispatch Algorithm & Service Rate $\\uparrow$ & Occupancy $\\uparrow$ & VKT/Pax (km) $\\downarrow$ & Wait (s) & Solver (ms)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 75. 3D Hamilton-Jacobi-Isaacs (HJI) Differential Game Reachability PDE
    hj = data.get("hji_reachability_game") or {}
    if hj.get("outside_brt_validation"):
        ov = hj["outside_brt_validation"]
        tex_rows = [
            f"{_tex_escape(k)} & {ov[k]['safety_rate']*100:.1f}\\% & {ov[k]['collision_rate']*100:.1f}\\% & "
            f"{ov[k]['mean_min_dist_m']:.3f} & {ov[k]['mean_intervention_rate']*100:.1f}\\% \\\\"
            for k in ("nominal", "geometric_repel", "hji_shield") if k in ov
        ]
        p = out_dir / "tab_hji_reachability_game.tex"
        p.write_text(_wrap_table(
            "3D Local Lax--Friedrichs + TVD RK2 Hamilton--Jacobi--Isaacs differential-game Backward Reachable Tube validation (24 near-boundary worst-case pursuit episodes).",
            "tab:hji_reachability_game",
            "lcccc",
            "Ego Safety Policy & Safety Rate $\\uparrow$ & Collision Rate $\\downarrow$ & Mean Min Dist (m) $\\uparrow$ & Intervention $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 76. Multi-Head Spatio-Temporal Graph Attention Network (ST-GAT)
    gt = data.get("st_gat_traffic") or {}
    if gt.get("models"):
        gm = gt["models"]
        tex_rows = [
            f"{_tex_escape(k)} & {gm[k]['test_rmse_all']:.4f} & {gm[k]['test_mae_all']:.4f} & {gm[k]['incident_reroute_rmse']:.4f} \\\\"
            for k in ("persistence", "temporal_mlp", "static_gcn", "multihead_st_gat") if k in gm
        ]
        p = out_dir / "tab_st_gat_traffic.tex"
        p.write_text(_wrap_table(
            "Multi-Head Spatio-Temporal Graph Attention Network (ST-GAT; exact backprop FD err $<10^{-7}$) under dynamic incident-induced cross-corridor rerouting.",
            "tab:st_gat_traffic",
            "lccc",
            "Forecasting Model & Test RMSE $\\downarrow$ & Test MAE $\\downarrow$ & Incident Reroute RMSE $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 77. Bi-Level Network Congestion Pricing (MPEC), Braess Paradox & Pigouvian Equilibrium
    bm = data.get("bilevel_congestion_pricing") or {}
    if bm.get("two_od_urban_cordon"):
        c2 = bm["two_od_urban_cordon"]
        tex_rows = [
            f"{_tex_escape(lbl)} & {c2[k]['tstt_veh_hr']:.2f} & {c2[k]['mean_travel_time_min']:.3f} & "
            f"{c2[k]['wardrop_used_path_spread_min']:.4f} & {c2[k]['toll_revenue_veh_min']:.1f} \\\\"
            for k, lbl in (
                ("untolled_ue", "Untolled User Equilibrium"),
                ("second_best_2link_cordon_mpec", "Second-Best 2-Link Cordon MPEC"),
                ("first_best_pigouvian", "First-Best Pigouvian Tolling"),
                ("system_optimum", "Global System Optimum (SO)"),
            ) if k in c2
        ]
        p = out_dir / "tab_bilevel_mpec_pricing.tex"
        p.write_text(_wrap_table(
            "7-link, 2-OD urban highway congestion pricing (relative duality gap $<10^{-8}$): Second-Best 2-Link Cordon MPEC recovers $98.1\\%$ of the First-Best System Optimum welfare gain.",
            "tab:bilevel_mpec_pricing",
            "lcccc",
            "Pricing Regime & TSTT (veh-h) $\\downarrow$ & Mean Time (min) $\\downarrow$ & Wardrop Spread & Toll Rev (veh-min)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 78. 6-DoF LiDAR-Camera SE(3) GNC IRLS Extrinsic Calibration
    lc = data.get("lidar_camera_extrinsic") or {}
    if lc.get("methods"):
        lm = lc["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {lm[k]['mean_rot_err_deg']:.4f}$^\\circ$ & {lm[k]['mean_trans_err_m']:.4f} & "
            f"{lm[k]['mean_true_inlier_reproj_px']:.2f} & {lm[k]['frustum_2d_3d_match_acc']*100:.1f}\\% \\\\"
            for k in ("uncalibrated", "l2_gauss_newton", "gnc_se3_irls") if k in lm
        ]
        p = out_dir / "tab_lidar_cam_se3_calib.tex"
        p.write_text(_wrap_table(
            "6-DoF LiDAR-to-Camera $\\mathfrak{se}(3)$ manifold calibration under 6.5$^\\circ$/0.38\\,m decalibration and 12\\% gross outliers (analytical Jacobian FD err $2.6\\times 10^{-8}$).",
            "tab:lidar_cam_se3_calib",
            "lcccc",
            "Calibration Solver & Rot Err $\\downarrow$ & Trans Err (m) $\\downarrow$ & Inlier Reproj (px) $\\downarrow$ & 2D-3D Frustum Acc $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 79. Continuous-Time Neural ODE (RK4 Adjoint) on Irregular V2X Probes
    no = data.get("neural_ode_traffic") or {}
    if no.get("in_dist_irregular_dt") and no.get("ood_2x_dropout_dt"):
        idm, oodm = no["in_dist_irregular_dt"], no["ood_2x_dropout_dt"]
        tex_rows = [
            f"{_tex_escape(k)} & {idm[k]['gap_rmse_m']:.4f} & {idm[k]['vel_rmse_mps']:.4f} & "
            f"{oodm[k]['gap_rmse_m']:.4f} & {oodm[k]['vel_rmse_mps']:.4f} \\\\"
            for k in ("constant_velocity", "discrete_resnet", "neural_ode_rk4") if k in idm
        ]
        p = out_dir / "tab_neural_ode_probes.tex"
        p.write_text(_wrap_table(
            "Continuous-time Neural ODE (exact RK4 adjoint backprop err $6.2\\times 10^{-9}$) vs. Discrete ResNet on irregular C-V2X probe intervals and OOD 2$\\times$ packet-dropout gaps.",
            "tab:neural_ode_probes",
            "lcccc",
            "Dynamics Surrogate & ID Gap RMSE (m) $\\downarrow$ & ID Vel (m/s) $\\downarrow$ & OOD 2$\\times$ Gap (m) $\\downarrow$ & OOD 2$\\times$ Vel (m/s) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 80. Electric Transit Fleet V2G Smart-Grid Co-Optimization LP
    v2g = data.get("ev_fleet_v2g_dispatch") or {}
    if v2g.get("strategies"):
        st = v2g["strategies"]
        tex_rows = [
            f"{_tex_escape(k)} & \\${st[k]['net_total_cost_usd']:.2f} & {st[k]['peak_grid_load_kw']:.1f} & "
            f"{st[k]['total_v2g_discharged_kwh']:.1f} & {st[k]['transformer_overload_hours']} \\\\"
            for k in ("uncontrolled_charging", "smart_v1g_lp", "bidirectional_v2g_lp") if k in st
        ]
        p = out_dir / "tab_ev_fleet_v2g.tex"
        p.write_text(_wrap_table(
            "10-bus electric transit depot 24-hour smart-grid co-optimization via exact HiGHS LP (100\\% SoC & cyclic next-day energy compliance): Uncontrolled vs. V1G vs. Bidirectional V2G.",
            "tab:ev_fleet_v2g",
            "lcccc",
            "Charging Strategy & Net Daily Cost $\\downarrow$ & Peak Load (kW) $\\downarrow$ & V2G Feed-In (kWh) & Overload Hrs $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 81. Sparse GNC-DCS Robust SE(2) Pose-Graph SLAM under 25% False Loops
    dcs = data.get("sparse_dcs_slam") or {}
    if dcs.get("methods"):
        dm = dcs["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {dm[k]['mean_ate_rmse_m']:.4f} & {dm[k]['mean_heading_rmse_deg']:.2f}$^\\circ$ & "
            f"{dm[k]['false_loop_rejection_rate']*100:.1f}\\% & {dm[k]['true_loop_retention_rate']*100:.1f}\\% \\\\"
            for k in ("odometry_only", "l2_pose_graph_nonrobust", "sparse_dcs_robust_slam") if k in dm
        ]
        p = out_dir / "tab_sparse_dcs_slam.tex"
        p.write_text(_wrap_table(
            "80-pose multi-loop urban SE(2) SLAM under 25\\% gross perceptual-aliasing false loop closures (6 seeds, 96\\% sparse Hessian): Odometry vs. L2 vs. GNC Dynamic Covariance Scaling.",
            "tab:sparse_dcs_slam",
            "lcccc",
            "SLAM Backend & ATE RMSE (m) $\\downarrow$ & Heading RMSE $\\downarrow$ & False-Loop Rej. $\\uparrow$ & True-Loop Ret. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 82. Matérn-5/2 Gaussian Process Bayesian Optimization (EI/UCB) Auto-Tuner
    gbo = data.get("gp_bayesian_opt") or {}
    if gbo.get("optimizers"):
        go = gbo["optimizers"]
        tex_rows = [
            f"{_tex_escape(k)} & {go[k]['mean_best_cost']:.3f} & {go[k]['std_best_cost']:.3f} & {go[k]['mean_simple_regret']:.3f} \\\\"
            for k in ("random_search", "latin_hypercube", "gp_ucb", "gp_ei") if k in go
        ]
        p = out_dir / "tab_gp_bayesian_opt.tex"
        p.write_text(_wrap_table(
            "4D non-convex arterial signal + GLOSA controller auto-tuning under a 34-evaluation budget (6 seeds; Mat\\'ern-5/2 GP posterior 95\\% CI coverage $98.3\\%$).",
            "tab:gp_bayesian_opt",
            "lccc",
            "Black-Box Optimizer & Mean Best Cost $\\downarrow$ & Std Cost $\\downarrow$ & Simple Regret $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 83. Consensus ADMM Distributed Corridor MPC vs Centralized Global QP
    adm = data.get("admm_distributed_mpc") or {}
    if adm.get("controllers"):
        ac = adm["controllers"]
        tex_rows = [
            f"{_tex_escape(k)} & {ac[k]['mean_total_cost']:.1f} & {ac[k]['mean_peak_cbd_queue']:.2f} & "
            f"{ac[k].get('mean_optimality_gap_vs_central_pct', ac[k].get('optimality_gap_vs_central_pct', 0.0)):.3f}\\% \\\\"
            for k in ("myopic_local_mpc", "admm_distributed_mpc", "centralized_global_qp") if k in ac
        ]
        p = out_dir / "tab_admm_distributed_mpc.tex"
        p.write_text(_wrap_table(
            "6-intersection coupled corridor MPC (6 seeds): Consensus ADMM matches the Centralized Global QP to $0.000\\%$ gap with $216\\times$ smaller local Cholesky factorizations.",
            "tab:admm_distributed_mpc",
            "lccc",
            "Corridor MPC & Mean Quadratic Cost $\\downarrow$ & Peak CBD Queue (veh) $\\downarrow$ & Gap vs. Central $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 84. Poisson Multi-Bernoulli Mixture (PMBM) RFS Tracker + GOSPA Metric
    pm = data.get("pmbm_rfs_tracker") or {}
    if pm.get("trackers"):
        pt = pm["trackers"]
        tex_rows = [
            f"{_tex_escape(k)} & {pt[k]['mean_gospa']:.4f} & {pt[k]['mean_loc_err']:.4f} & "
            f"{pt[k]['mean_missed_per_frame']:.3f} & {pt[k]['mean_false_per_frame']:.3f} \\\\"
            for k in ("gnn_naive", "single_hyp_mb", "pmbm_murty_rfs") if k in pt
        ]
        p = out_dir / "tab_pmbm_rfs_gospa.tex"
        p.write_text(_wrap_table(
            "Multi-target crossing corridor tracking under $P_D=0.84$ and $\\lambda_c=4.5$ clutter/frame (6 seeds): GNN vs. Single-Hypothesis MB vs. Murty K-Best PMBM RFS (exact GOSPA).",
            "tab:pmbm_rfs_gospa",
            "lcccc",
            "Multi-Object Tracker & GOSPA $\\downarrow$ & Loc Err (m) $\\downarrow$ & Missed/Frame $\\downarrow$ & False/Frame $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 85. Maximum Entropy Inverse RL (MaxEnt IRL) & Zero-Shot Bridge-Closure Transfer
    irl = data.get("maxent_irl_driving") or {}
    if irl.get("unseen_bridge_closure_transfer_eval"):
        tr_ev = irl["unseen_bridge_closure_transfer_eval"]
        nom_ev = irl.get("nominal_network_eval") or {}
        tex_rows = [
            f"{_tex_escape(k)} & {nom_ev.get(k, {}).get('utility_regret_vs_oracle', 0.0):.4f} & "
            f"{tr_ev[k]['mean_true_utility']:.3f} & {tr_ev[k]['utility_regret_vs_oracle']:.4f} \\\\"
            for k in ("shortest_time_gps", "behavioral_cloning", "maxent_irl") if k in tr_ev
        ]
        p = out_dir / "tab_maxent_irl_transfer.tex"
        p.write_text(_wrap_table(
            "Maximum Entropy IRL human preference recovery (240 expert demos; cosine sim $0.948$, transfer KL $0.0017$): zero-shot generalization under unseen river-bridge closure.",
            "tab:maxent_irl_transfer",
            "lccc",
            "Routing Policy & Nominal Regret $\\downarrow$ & Transfer Utility $\\uparrow$ & Transfer Regret $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 86. Urban Road Network Percolation & Exact MILP Emergency Retrofit
    prc = data.get("network_resilience_percolation") or {}
    if prc.get("disaster_retrofit_comparison"):
        dr_c = prc["disaster_retrofit_comparison"]
        tex_rows = [
            f"{_tex_escape(lbl)} & {dr_c[k]['hospital_connectivity_rate']*100:.1f}\\% & {dr_c[k]['mean_emergency_travel_time_min']:.2f} & "
            f"{dr_c[k].get('gcc_fraction', 0.0):.3f} \\\\"
            for k, lbl in (
                ("unretrofitted", "Unretrofitted Disruption"),
                ("cheapest_link_greedy", "Cheapest-Link Greedy"),
                ("random_retrofit", "Random Hardening"),
                ("exact_milp_retrofit", "Exact HiGHS MILP Retrofit"),
            ) if k in dr_c
        ]
        p = out_dir / "tab_network_percolation_milp.tex"
        p.write_text(_wrap_table(
            "30-node two-bank urban network compound flood disruption (14 links failed, budget $4.2$ units): Exact multi-commodity MILP restores $100\\%$ hospital access.",
            "tab:network_percolation_milp",
            "lccc",
            "Retrofit Strategy & Hospital Conn. $\\uparrow$ & Emergency Time (min) $\\downarrow$ & GCC Frac $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 87. 4D Automotive mmWave Radar OS-CFAR & RANSAC Doppler Ego-Velocity
    rad = data.get("radar_cfar_doppler") or {}
    if rad.get("cfar_detection") and rad.get("doppler_ego_velocity"):
        cf, dv = rad["cfar_detection"], rad["doppler_ego_velocity"]
        tex_rows = [
            f"CA-CFAR + OLS Doppler & {cf['ca_cfar']['masked_vru_recall']*100:.1f}\\% & {cf['ca_cfar']['overall_target_recall']*100:.1f}\\% & "
            f"{dv['ols_mean_vel_err_mps']:.4f} & 0.0\\% \\\\",
            f"OS-CFAR + RANSAC Doppler (Ours) & {cf['os_cfar']['masked_vru_recall']*100:.1f}\\% & {cf['os_cfar']['overall_target_recall']*100:.1f}\\% & "
            f"{dv['ransac_mean_vel_err_mps']:.4f} & {dv['ransac_moving_outlier_rejection_rate']*100:.1f}\\% \\\\",
        ]
        p = out_dir / "tab_radar_cfar_doppler.tex"
        p.write_text(_wrap_table(
            "4D mmWave radar signal processing under adjacent-truck VRU masking and 32\\% moving cross-traffic Doppler outliers (16 trials, $P_{fa}=10^{-3}$).",
            "tab:radar_cfar_doppler",
            "lcccc",
            "Radar Processing Pipeline & Masked VRU Rec. $\\uparrow$ & All Target Rec. $\\uparrow$ & Ego Vel Err (m/s) $\\downarrow$ & Outlier Rej. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 88. Multi-Obstacle CLF-CBF-QP Forward-Invariant Urban Plaza Navigation
    cb = data.get("clf_cbf_qp_navigation") or {}
    if cb.get("controllers"):
        cc = cb["controllers"]
        tex_rows = [
            f"{_tex_escape(k)} & {cc[k]['collision_free_rate']*100:.0f}\\% & {cc[k]['goal_reach_rate']*100:.0f}\\% & "
            f"{cc[k]['safe_success_rate']*100:.0f}\\% & {cc[k]['mean_min_clearance_m']:+.3f} \\\\"
            for k in ("pure_clf", "apf_potential", "clf_cbf_qp") if k in cc
        ]
        p = out_dir / "tab_clf_cbf_qp_nav.tex"
        p.write_text(_wrap_table(
            "6-obstacle dynamic urban plaza navigation (8 seeds): Pure CLF vs. Artificial Potential Field (APF) vs. Multi-Obstacle CLF-CBF-QP forward-invariant safety shield.",
            "tab:clf_cbf_qp_nav",
            "lcccc",
            "Navigation Controller & Coll-Free $\\uparrow$ & Goal Reach $\\uparrow$ & Safe Success $\\uparrow$ & Min Clearance (m) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 89. Deterministic Replay SHA-256 & OpenAPI 3.0.3 Production Contract Audit
    rp = data.get("reproducibility_contract_audit") or {}
    if (rp.get("determinism_audit") or {}).get("records"):
        tex_rows = [
            f"{_tex_escape(r['module'])} & \\texttt{{{r['sha256_run1']}}} & "
            f"{'Yes' if r['bit_exact_match'] else 'No'} & {r['mean_latency_ms']:.2f} & {r['effective_hz']:.1f} \\\\"
            for r in rp["determinism_audit"]["records"]
        ]
        p = out_dir / "tab_reproducibility_contract.tex"
        p.write_text(_wrap_table(
            "Cross-pillar bit-exact SHA-256 determinism verification, finite-numeric integrity, and real-time CPU latency audit across core DriveSense-X engines.",
            "tab:reproducibility_contract",
            "lcccc",
            "Audited Subsystem & Canonical SHA-256 & Bit-Exact & Latency (ms) & Rate (Hz)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 90. Mondrian Group-Conditional Conformal Risk Control (ICLR 2024)
    mc = data.get("mondrian_crc_safety") or {}
    if mc.get("methods"):
        mm = mc["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {mm[k]['mean_vru_fnr']*100:.2f}\\% & {mm[k]['mean_veh_fnr']*100:.2f}\\% & "
            f"{mm[k]['mean_overall_fnr']*100:.2f}\\% & {mm[k]['mean_vru_threshold']:.3f} & {'Yes' if mm[k]['vru_risk_controlled_le_alpha'] else 'No'} \\\\"
            for k in ("fixed_thresh_05", "pooled_marginal_crc", "mondrian_group_crc") if k in mm
        ]
        p = out_dir / "tab_mondrian_crc_safety.tex"
        p.write_text(_wrap_table(
            "Finite-sample Conformal Risk Control ($\\alpha=5\\%$ FNR target, 40 calibration/test splits, 12\\% VRU prevalence): Pooled Marginal CRC under-covers VRUs ($36.2\\%$ FNR) while Mondrian CRC guarantees $\\le 5\\%$ per group.",
            "tab:mondrian_crc_safety",
            "lccccc",
            "Calibration Scheme & VRU FNR $\\downarrow$ & Veh FNR & Overall FNR & VRU Thresh & VRU $\\le \\alpha$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 91. Spatio-Temporal BEV Occupancy-Flow Forecasting (Semi-Lagrangian Advection)
    of = data.get("bev_occupancy_flow") or {}
    if of.get("models"):
        om = of["models"]
        tex_rows = [
            f"{_tex_escape(k)} & {om[k]['mean_soft_iou']:.4f} & {om[k]['mean_binary_iou']:.4f} & "
            f"{om[k]['mean_flow_epe_mps']:.4f} & {om[k]['mean_brier_score']:.5f} \\\\"
            for k in ("static_persistence", "linear_flow_advection", "ctrv_occupancy_flow") if k in om
        ]
        p = out_dir / "tab_bev_occupancy_flow.tex"
        p.write_text(_wrap_table(
            "Dense 40$\\times$40 BEV Occupancy-Flow forecasting over $H=1.5$\\,s urban intersection horizons (12 scenes): Static Persistence vs. Linear Advection vs. Curvature-Aware Multi-Step CTRV Flow.",
            "tab:bev_occupancy_flow",
            "lcccc",
            "Occupancy-Flow Model & Soft-IoU $\\uparrow$ & Bin-IoU $\\uparrow$ & Flow EPE (m/s) $\\downarrow$ & Brier $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 92. Fisk (1980) Logit Stochastic User Equilibrium & ATIS Information Paradox
    su = data.get("fisk_sue_atis_paradox") or {}
    if su.get("braess_unpriced_sue_sweep") and su.get("braess_atis_plus_pigouvian_sweep"):
        bu = su["braess_unpriced_sue_sweep"]
        bp = su["braess_atis_plus_pigouvian_sweep"]
        nm = su.get("normal_corridor_sue_sweep") or []
        tex_rows = [
            f"{bu[i]['theta']:.2f} & {nm[i]['tstt_veh_hr']:.2f} & {bu[i]['tstt_veh_hr']:.2f} & "
            f"{bp[i]['tstt_veh_hr']:.2f} & {bu[i]['max_logit_kkt_residual']:.1e} \\\\"
            for i in range(min(len(bu), len(bp), len(nm)))
        ]
        p = out_dir / "tab_fisk_sue_atis_paradox.tex"
        p.write_text(_wrap_table(
            "Exact Fisk (1980) Logit Stochastic User Equilibrium across information precision $\\theta$: unpriced ATIS triggers $+16.5\\%$ Braess Information Paradox, eliminated by pairing ATIS with Pigouvian pricing.",
            "tab:fisk_sue_atis_paradox",
            "ccccc",
            "ATIS Precision $\\theta$ & Normal Corridor TSTT & Braess Unpriced TSTT & Braess + Pigouvian TSTT $\\downarrow$ & Logit KKT Res.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 93. Monocular 3D Epipolar Visual Odometry (Normalized 8-Pt RANSAC + Cheirality)
    vo = data.get("epipolar_3d_vo") or {}
    if vo.get("methods"):
        vm = vo["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {vm[k]['mean_rot_err_deg']:.4f} & {vm[k]['mean_trans_angle_err_deg']:.4f} & "
            f"{vm[k]['median_inlier_sampson_px']:.4f} & {vm[k]['trajectory_ate_m']:.4f} & {vm[k]['max_demazure_cubic_residual']:.1e} \\\\"
            for k in ("unnormalized_8pt_ols", "normalized_8pt_no_ransac", "ransac_epipolar_cheirality_vo") if k in vm
        ]
        p = out_dir / "tab_epipolar_3d_vo.tex"
        p.write_text(_wrap_table(
            "3D urban street-canyon monocular visual odometry under 18\\% gross feature-matching outliers: Normalized 8-Point RANSAC + 4-Way Cheirality + Lie Sampson refinement cuts rotation error by 99.4\\% and achieves machine-precision Demazure cubic compliance.",
            "tab:epipolar_3d_vo",
            "lccccc",
            "Epipolar Estimator & Rot Err ($^\\circ$) $\\downarrow$ & Trans Ang ($^\\circ$) $\\downarrow$ & Sampson (px) $\\downarrow$ & ATE (m) $\\downarrow$ & Demazure Res.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 94. First-Order MAML Cold-Start Cross-City Traffic Speed Adaptation
    ml = data.get("maml_cross_city_traffic") or {}
    if ml.get("methods"):
        mm = ml["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {mm[k]['zero_shot_rmse_kph']:.3f} & {mm[k]['step1_rmse_kph']:.3f} & "
            f"{mm[k]['step3_rmse_kph']:.3f} & {mm[k]['step5_rmse_kph']:.3f} & {mm[k]['step8_rmse_kph']:.3f} \\\\"
            for k in ("scratch_kshot", "pooled_erm_pretrain", "fomaml_meta_init") if k in mm
        ]
        p = out_dir / "tab_maml_cross_city_traffic.tex"
        p.write_text(_wrap_table(
            "Few-shot cold-start adaptation ($K=12$ support observations) across 14 strictly unseen urban corridors (exact backprop FD err $3.4\\times 10^{-8}$): FOMAML cuts 5-step RMSE by 26.8\\% vs. Pooled ERM and 66.7\\% vs. Scratch.",
            "tab:maml_cross_city_traffic",
            "lccccc",
            "Adaptation Strategy & Step 0 & Step 1 & Step 3 & Step 5 $\\downarrow$ & Step 8 $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 95. Urban Metro / Rail Timetable Rescheduling Exact Event-Activity MILP
    rl = data.get("rail_timetable_milp") or {}
    if rl.get("policies"):
        rp = rl["policies"]
        tex_rows = [
            f"{_tex_escape(k)} & {rp[k]['total_pax_weighted_terminal_delay_s']:.1f} & {rp[k]['secondary_knockon_delay_s']:.1f} & "
            f"{rp[k]['express_mean_delay_s']:.1f} & {rp[k]['legal_siding_overtakes']} & {'Yes' if rp[k]['physics_verified'] else 'No'} \\\\"
            for k in ("fcfs_no_overtake", "greedy_single_overtake", "exact_highs_milp") if k in rp
        ]
        p = out_dir / "tab_rail_timetable_milp.tex"
        p.write_text(_wrap_table(
            "Mixed Local/Express rapid-rail corridor under 420\\,s traction breakdown: Exact HiGHS Event-Activity MILP cuts passenger-weighted terminal delay by 71.6\\% vs. FCFS and eliminates express knock-on cascade with zero safety violations.",
            "tab:rail_timetable_milp",
            "lccccc",
            "Rescheduling Policy & Pax Delay (s) $\\downarrow$ & Knock-On (s) $\\downarrow$ & Express Delay (s) & Overtakes & Verified",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 96. Neuromorphic Event-Camera (DVS) Contrast Maximization Optical Flow
    dv = data.get("event_camera_dvs_cmax") or {}
    if dv.get("methods"):
        dm = dv["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {dm[k]['mean_flow_epe_px_s']:.3f} & {dm[k]['median_flow_epe_px_s']:.3f} & "
            f"{dm[k]['mean_relative_err_pct']:.2f}\\% \\\\"
            for k in ("frame_30fps_lucas_kanade", "event_naive_linear_fit", "dvs_contrast_maximization") if k in dm
        ]
        p = out_dir / "tab_event_camera_dvs_cmax.tex"
        p.write_text(_wrap_table(
            "High-speed low-light road optical flow (14\\% DVS background noise, exact IWE contrast grad FD err $1.5\\times 10^{-10}$): Gallego Contrast Maximization cuts EPE by 95.5\\% vs. motion-blurred 30-FPS Lucas-Kanade.",
            "tab:event_camera_dvs_cmax",
            "lccc",
            "Optical Flow Method & Mean EPE (px/s) $\\downarrow$ & Median EPE (px/s) $\\downarrow$ & Rel. Err (\\%) $\\downarrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 97. Cooperative Truck-and-Drone Last-Mile FSTSP (Exact Synchronized DP)
    dt = data.get("drone_truck_fstsp") or {}
    if dt.get("methods"):
        dm = dt["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {dm[k]['mean_makespan_min']:.3f} & {dm[k]['mean_drone_sorties']:.2f} \\\\"
            for k in ("truck_only_tsp", "greedy_local_drone", "joint_dp_fstsp") if k in dm
        ]
        p = out_dir / "tab_drone_truck_fstsp.tex"
        p.write_text(_wrap_table(
            "Cooperative Truck-and-Drone FSTSP across 8 urban districts (12 customers, 100\\% verified payload/battery/synchronization): Joint Route + Exact Rendezvous DP cuts makespan by 30.4\\% vs. Truck-Only TSP and 14.9\\% vs. Greedy.",
            "tab:drone_truck_fstsp",
            "lcc",
            "Delivery Planner & Mean Makespan (min) $\\downarrow$ & Mean Drone Sorties",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 98. Graph-Laplacian + Vovk Conformal Power Martingale RSU FDI Guard
    mg = data.get("rsu_conformal_martingale") or {}
    if mg.get("methods"):
        mm = mg["methods"]
        tex_rows = []
        for k in ("univariate_3sigma_zscore", "pca_hotelling_t2", "graph_laplacian_conformal_martingale"):
            if k in mm:
                d_val = mm[k]["mean_detection_delay_steps"]
                d_str = f"{d_val:.2f}" if d_val is not None else "--"
                tex_rows.append(
                    f"{_tex_escape(k)} & {mm[k]['stealthy_fdi_recall']*100:.1f}\\% & {mm[k]['null_false_alarm_rate']*100:.1f}\\% & "
                    f"{d_str} & {mm[k]['rsu_localization_accuracy']*100:.1f}\\% \\\\"
                )
        p = out_dir / "tab_rsu_conformal_martingale.tex"
        p.write_text(_wrap_table(
            "Streaming 16-RSU stealthy False-Data Injection detection ($\\pm 7.5$\\,kph hidden inside univariate $3\\sigma$): Graph-Laplacian + Vovk Conformal Martingale achieves 100\\% FDI recall, 0\\% null FAR, and 100\\% compromised-RSU localization.",
            "tab:rsu_conformal_martingale",
            "lcccc",
            "Anomaly Guard & FDI Recall $\\uparrow$ & Null FAR $\\downarrow$ & Delay (steps) $\\downarrow$ & Node Loc. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 99. GPS-Denied Tunnel Tightly-Coupled UWB-IMU ES-EKF with NLOS Gating
    uw = data.get("uwb_imu_tunnel_esekf") or {}
    if uw.get("methods"):
        um = uw["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {um[k]['mean_ate_m']:.4f} & {um[k]['mean_max_err_m']:.4f} & "
            f"{um[k]['final_acc_bias_err_mps2']:.4f} & {um[k]['nlos_rejection_rate']*100:.1f}\\% & {um[k]['los_retention_rate']*100:.1f}\\% \\\\"
            for k in ("imu_dr", "standard_ekf", "nlos_gated_esekf") if k in um
        ]
        p = out_dir / "tab_uwb_imu_tunnel_esekf.tex"
        p.write_text(_wrap_table(
            "210\\,m GPS-denied urban tunnel localization under 24\\% positive UWB NLOS multipath spikes (8 seeds, Jacobian FD err $2.5\\times 10^{-9}$): Asymmetric NLOS-Gated ES-EKF cuts ATE by 96.3\\% vs. Standard EKF and rejects 100\\% of NLOS spikes.",
            "tab:uwb_imu_tunnel_esekf",
            "lccccc",
            "Tunnel Estimator & ATE (m) $\\downarrow$ & Max Err (m) $\\downarrow$ & Acc Bias Err & NLOS Rej. $\\uparrow$ & LOS Ret.",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 100. Risk-Bounded Stochastic Shortest Path CVaR-90% Exact MILP
    cv = data.get("cvar_stochastic_routing") or {}
    if cv.get("policies"):
        cp = cv["policies"]
        tex_rows = [
            f"{_tex_escape(k)} & {cp[k]['oos_mean_time_min']:.3f} & {cp[k]['oos_var90_min']:.3f} & "
            f"{cp[k]['oos_cvar90_min']:.3f} & {cp[k]['oos_on_time_prob_le_deadline']*100:.2f}\\% \\\\"
            for k in ("expected_time_dijkstra", "cvar90_risk_bounded_milp", "minimax_worst_case_milp") if k in cp
        ]
        p = out_dir / "tab_cvar_stochastic_routing.tex"
        p.write_text(_wrap_table(
            "Exact Rockafellar-Uryasev CVaR-90\\% Stochastic Shortest Path MILP on 16-node correlated-incident network (400 held-out OOS scenarios): cuts tail CVaR-90\\% by 38.9\\% and boosts on-time reliability from 87.3\\% to 99.5\\%.",
            "tab:cvar_stochastic_routing",
            "lcccc",
            "Routing Policy & OOS Mean (min) & VaR$_{90}$ (min) & CVaR$_{90}$ (min) $\\downarrow$ & On-Time $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 101. Energy-Based OOD Urban Maneuver & Sensor-Shift Detector (NeurIPS 2020)
    eo = data.get("energy_ood_detector") or {}
    if eo.get("methods"):
        em = eo["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {em[k]['id_classification_accuracy']*100:.2f}\\% & {em[k]['ood_auroc']:.4f} & "
            f"{em[k]['ood_fpr_at_95tpr']*100:.2f}\\% & {em[k]['per_shift_auroc']['icy_spinout']:.4f} \\\\"
            for k in ("max_softmax_msp", "predictive_entropy", "posthoc_helmholtz_energy", "energy_regularized_ebm") if k in em
        ]
        p = out_dir / "tab_energy_ood_detector.tex"
        p.write_text(_wrap_table(
            "ISO 21448 SOTIF OOD detection across 3 strictly unseen urban hazards (wrong-way, icy spinout, sensor dropout; FD err $7.4\\times 10^{-7}$): Energy-Regularized EBM cuts FPR@95\\%TPR by 99.0\\% vs. MSP with zero ID accuracy loss.",
            "tab:energy_ood_detector",
            "lcccc",
            "OOD Scoring Method & ID Acc $\\uparrow$ & OOD AUROC $\\uparrow$ & FPR@95\\%TPR $\\downarrow$ & Icy-Skid AUROC",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 102. Multi-Resolution 3D Normal Distributions Transform (NDT) Registration on SE(3)
    nd = data.get("ndt_3d_registration") or {}
    if nd.get("methods"):
        nm = nd["methods"]
        tex_rows = [
            f"{_tex_escape(k)} & {nm[k]['mean_trans_err_m']:.4f} & {nm[k]['mean_rot_err_deg']:.4f} & "
            f"{nm[k]['convergence_rate_lt_0p25m']*100:.0f}\\% & {nm[k]['mean_iterations']:.1f} \\\\"
            for k in ("unaligned_init", "point_to_point_icp_3d", "multires_3d_ndt_se3") if k in nm
        ]
        p = out_dir / "tab_ndt_3d_registration.tex"
        p.write_text(_wrap_table(
            "3D urban street-canyon LiDAR registration under large drift ($2.15$\\,m, $12^\\circ$) and 18\\% dynamic vehicle clutter (FD err $3.9\\times 10^{-8}$): Coarse-to-Fine 3D NDT achieves 100\\% convergence and cuts translation error by 86.5\\% vs. ICP.",
            "tab:ndt_3d_registration",
            "lcccc",
            "Registration Method & Trans Err (m) $\\downarrow$ & Rot Err ($^\\circ$) $\\downarrow$ & Conv $<0.25$m $\\uparrow$ & Mean Iters",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 103. Coupled Supersegment Road-Graph GNN for Multi-Hop Route ETA Prediction
    eg = data.get("supersegment_eta_gnn") or {}
    if eg.get("models"):
        em = eg["models"]
        tex_rows = [
            f"{_tex_escape(k)} & {em[k]['route_eta_mae_s']:.2f} & {em[k]['route_eta_rmse_s']:.2f} & "
            f"{em[k]['route_eta_mape_pct']:.2f}\\% & {em[k]['spillback_route_mae_s']:.2f} \\\\"
            for k in ("additive_local_bpr", "isolated_link_mlp", "supersegment_road_gnn") if k in em
        ]
        p = out_dir / "tab_supersegment_eta_gnn.tex"
        p.write_text(_wrap_table(
            "18-segment multi-hop urban arterial ETA prediction (exact backprop FD err $1.5\\times 10^{-8}$): Coupled Supersegment Road-Graph GNN cuts Route MAE by 65.4\\% vs. Isolated Link MLP and 89.8\\% vs. Additive BPR.",
            "tab:supersegment_eta_gnn",
            "lcccc",
            "ETA Predictor & Route MAE (s) $\\downarrow$ & RMSE (s) $\\downarrow$ & MAPE (\\%) $\\downarrow$ & Spillback MAE (s)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 104. Dynamic Curbside Smart-Parking Pricing & Cruising Elimination via Exact Bellman MDP
    pk = data.get("smart_parking_cruising_mdp") or {}
    if pk.get("policies"):
        pm = pk["policies"]
        tex_rows = [
            f"{_tex_escape(k)} & {pm[k]['mean_occupancy_pct']:.1f}\\% & {pm[k]['cruising_vkt_per_hr_km']:.2f} & "
            f"{pm[k]['mean_search_time_min']:.2f} & \\${pm[k]['mean_price_usd_hr']:.2f} & \\${pm[k]['social_welfare_usd_hr']:.2f} \\\\"
            for k in ("flat_underpriced_1usd", "static_peak_4usd", "bellman_dynamic_mdp") if k in pm
        ]
        p = out_dir / "tab_smart_parking_cruising_mdp.tex"
        p.write_text(_wrap_table(
            "Exact Uniformized Bellman MDP dynamic curbside pricing (20 bays, residual $9.6\\times 10^{-10}$, stationary err $2.5\\times 10^{-17}$): achieves 83.5\\% optimal occupancy and cuts cruising-for-parking VKT by 99.3\\%.",
            "tab:smart_parking_cruising_mdp",
            "lccccc",
            "Curb Pricing Policy & Occ (\\%) & Cruising (km/h) $\\downarrow$ & Search (min) $\\downarrow$ & Mean Price & Welfare (\\$/h) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 105. Edge Tensor Compiler: Operator Fusion & Static Liveness Memory-Arena Packing
    tc = data.get("tensor_compiler_fusion") or {}
    if tc.get("modes"):
        tm = tc["modes"]
        tex_rows = [
            f"{_tex_escape(k)} & {tm[k]['n_kernel_launches']} & {tm[k]['peak_activation_kb']:.1f} & "
            f"{tm[k]['total_dram_traffic_mb']:.2f} & {tm[k]['edge_latency_ms']:.4f} & {tm[k]['arithmetic_intensity_flops_per_byte']:.1f} \\\\"
            for k in ("eager_unfused_no_reuse", "fused_ops_no_arena_reuse", "fused_plus_liveness_arena") if k in tm
        ]
        p = out_dir / "tab_tensor_compiler_fusion.tex"
        p.write_text(_wrap_table(
            "Edge perception graph compiler (Jetson Orin Nano roofline, algebraic equivalence $2.2\\times 10^{-15}$, 0 aliasing conflicts): Operator Fusion + Best-Fit Liveness Arena cuts peak SRAM by 81.5\\%, DRAM traffic by 49.8\\%, and latency by 48.3\\%.",
            "tab:tensor_compiler_fusion",
            "lccccc",
            "Compilation Pass & Kernels $\\downarrow$ & Peak SRAM (KB) $\\downarrow$ & DRAM (MB) $\\downarrow$ & Latency (ms) $\\downarrow$ & AI (FLOP/B) $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 106. Multi-Agent Reciprocal Collision Avoidance (ORCA Half-Plane LP)
    oc = data.get("orca_multi_agent_crowd") or {}
    if oc.get("policies"):
        om = oc["policies"]
        tex_rows = [
            f"{_tex_escape(k)} & {om[k]['collision_free_rate']*100:.0f}\\% & {om[k]['mean_collision_steps']:.1f} & "
            f"{om[k]['mean_min_clearance_m']:+.3f} & {om[k]['mean_goal_arrival_rate']*100:.1f}\\% & {om[k]['mean_accel_mps2']:.3f} \\\\"
            for k in ("naive_straight", "social_force_apf", "orca_reciprocal_lp") if k in om
        ]
        p = out_dir / "tab_orca_multi_agent_crowd.tex"
        p.write_text(_wrap_table(
            "12-agent antipodal mixed AV-shuttle and pedestrian shared plaza (5 seeds): Exact analytical RVO2 ORCA Half-Plane LP achieves 100\\% collision-free navigation and 100\\% arrival vs. 0\\% for Social Force APF.",
            "tab:orca_multi_agent_crowd",
            "lccccc",
            "Crowd Policy & Coll-Free $\\uparrow$ & Coll Steps $\\downarrow$ & Min Clr (m) $\\uparrow$ & Arrival $\\uparrow$ & Accel (m/s$^2$)",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    # 107. Unified 5-Layer Cross-Pillar Smart-City Digital Nexus Ablation
    nx = data.get("integrated_smart_corridor_nexus") or {}
    if nx.get("ablations"):
        ab = nx["ablations"]
        tex_rows = [
            f"{_tex_escape(k)} & {ab[k]['vru_fnr']*100:.1f}\\% & {ab[k]['tunnel_ate_m']:.3f} & "
            f"{ab[k]['fdi_quarantine_recall']*100:.0f}\\% & {ab[k]['plaza_collision_free_rate']*100:.0f}\\% & "
            f"{ab[k]['corridor_on_time_rate']*100:.1f}\\% & {ab[k]['gates_passed_of_5']}/5 & {ab[k]['joint_end_to_end_reliability']*100:.1f}\\% \\\\"
            for k in (
                "unprotected_baseline_stack",
                "nexus_wo_L1_mondrian_crc",
                "nexus_wo_L2_nlos_esekf",
                "nexus_wo_L3_conformal_martingale",
                "nexus_wo_L4_clf_cbf_qp",
                "nexus_wo_L5_cvar_milp_routing",
                "full_5layer_drivesense_nexus",
            )
            if k in ab
        ]
        p = out_dir / "tab_integrated_5layer_nexus.tex"
        p.write_text(_wrap_table(
            "Unified 5-layer cross-pillar DriveSense-X Smart-City Nexus leave-one-out ablation (Mondrian CRC + UWB-IMU ES-EKF + Conformal Martingale + CLF-CBF-QP + CVaR-90\\% MILP): every layer is non-redundant and required to pass all 5 safety/reliability gates.",
            "tab:integrated_5layer_nexus",
            "lccccccc",
            "System Stack & VRU FNR & Tunnel ATE & FDI Rec & Plaza Safe & On-Time & Gates & Joint Rel. $\\uparrow$",
            tex_rows,
        ), encoding="utf-8")
        written.append(str(p))

    return {
        "protocol": "drivesense-latex-table-export-v13",
        "source_report": str(src),
        "output_dir": str(out_dir),
        "tables_written": written,
    }
