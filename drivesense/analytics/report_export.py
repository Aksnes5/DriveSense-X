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

    return {
        "protocol": "drivesense-latex-table-export-v1",
        "source_report": str(src),
        "output_dir": str(out_dir),
        "tables_written": written,
    }
