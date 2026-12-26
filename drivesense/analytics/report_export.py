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

    return {
        "protocol": "drivesense-latex-table-export-v7",
        "source_report": str(src),
        "output_dir": str(out_dir),
        "tables_written": written,
    }
