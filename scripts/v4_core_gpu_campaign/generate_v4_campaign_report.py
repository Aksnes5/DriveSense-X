#!/usr/bin/env python3
"""Synthesize DriveSense-X V4 48-Hour RTX A6000 Campaign into Figures, LaTeX & Compact Handoff.

Generates:
  - fig_v4_1_detector_scaling_cnn_vs_rtdetr.{png,pdf}
  - fig_v4_2_real_bdd_ood_conformal.{png,pdf}
  - fig_v4_3_real_bdd_social_transformer.{png,pdf}
  - fig_v4_4_a6000_onnx_edge_and_mot_pareto.{png,pdf}
  - 4 auto-generated booktabs LaTeX tables (tab_v4_*.tex)
  - v4_compact_handoff/ (<30 MB) with SHA-256 manifest ready for single scp to Windows.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.v4_core_gpu_campaign.mot_comparison import markdown


def _style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#1E293B", labelsize=9)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _read_optional_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    try:
        return read_json(path)
    except Exception:
        return None


def _wrap_table(caption: str, label: str, colspec: str, header: str, rows: list[str]) -> str:
    body = "\n".join(rows)
    return (
        "\\begin{table}[t]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\small\n"
        f"\\begin{{tabular}}{{{colspec}}}\n"
        "\\toprule\n"
        f"{header} \\\\\n"
        "\\midrule\n"
        f"{body}\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def _extract_det_ap(det_json: dict[str, Any] | None) -> dict[str, float]:
    """Extract AP50 / mAP50:95 / Pedestrian AP50 / Car AP50 from real det_eval v2 JSON."""
    if not det_json:
        return {}
    ov = det_json.get("overall") or {}
    coco_ov = ((det_json.get("pycocotools_cross_check") or {}).get("pycocotools_official") or {})
    per = det_json.get("per_class") or {}

    def _cls_ap50(cls_name: str) -> float:
        entry = per.get(cls_name) or {}
        if isinstance(entry.get("all"), dict):
            return float(entry["all"].get("AP50") or 0.0)
        return float(entry.get("AP50") or 0.0)

    map50_95 = ov.get("mAP50_95")
    if map50_95 is None:
        map50_95 = coco_ov.get("mAP50_95")
    if map50_95 is None:
        map50_95 = ov.get("AP") or ov.get("mAP") or 0.0

    map50 = ov.get("AP50")
    if map50 is None:
        map50 = coco_ov.get("AP50") or 0.0

    return {
        "mAP50_95": float(map50_95),
        "mAP50": float(map50),
        "ped_AP50": _cls_ap50("pedestrian"),
        "car_AP50": _cls_ap50("car"),
    }


def generate_v4_campaign_assets(
    *,
    v4_dir: Path,
    v3_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Build figures, LaTeX tables, master summary JSON, and compact <30 MB handoff."""
    v4_dir = Path(v4_dir).resolve()
    paper_dir = Path(output_dir).resolve() if output_dir else (v4_dir / "paper_assets")
    fig_dir = paper_dir / "figures"
    tab_dir = paper_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Load V3 (YOLO11n@960, YOLO11m@1280) & V4 (YOLO11l@1280, RT-DETR-L@960, OOD, Social, Edge)
    det_ap_map: dict[str, dict[str, float]] = {}
    mot_map: dict[str, list[dict[str, Any]]] = {}
    recovery_reports = {}

    if v3_dir is not None and v3_dir.is_dir():
        for tag, rel in (
            ("YOLO11n@960", "det_eval/yolo11n_960_det_ap.json"),
            ("YOLO11m@1280", "det_eval/yolo11m_1280_det_ap.json"),
        ):
            d = _extract_det_ap(_read_optional_json(v3_dir / rel))
            if d:
                det_ap_map[tag] = d
        bs_v3 = _read_optional_json(v3_dir / "baselines/v3_baselines_summary.json")
        if bs_v3 and bs_v3.get("arms"):
            mot_map["YOLO11m@1280"] = list(bs_v3["arms"])

    for tag, rel in (
        ("YOLO11l@1280", "det_eval/yolo11l_1280_det_ap.json"),
        ("RT-DETR-L@960", "det_eval/rtdetr_l_960_det_ap.json"),
    ):
        d = _extract_det_ap(_read_optional_json(v4_dir / rel))
        if d:
            det_ap_map[tag] = d

    for tag, rel in (
        ("YOLO11l@1280", "mot_yolo11l_1280/v4_mot_summary.json"),
        ("RT-DETR-L@960", "mot_rtdetr_l_960/v4_mot_summary.json"),
    ):
        summary_path = v4_dir / rel
        m = read_json(summary_path) if summary_path.is_file() else None
        report = paper_dir / f"{summary_path.parent.name}_recovery.md"
        if m and "recovery" in m:
            report.write_text(markdown(f"{tag} · Recovery gate sweep", m["recovery"]), encoding="utf-8")
            recovery_reports[tag] = report.name
        else:
            report.unlink(missing_ok=True)
        if m and m.get("arms"):
            mot_map[tag] = list(m["arms"])

    ood_data = _read_optional_json(v4_dir / "ood_ensemble/ensemble_ood_summary.json")
    social_data = _read_optional_json(v4_dir / "social_traj/social_traj_summary.json")
    edge_data = _read_optional_json(v4_dir / "edge_profile/v4_edge_profile_summary.json")

    generated_figs: list[str] = []
    generated_tabs: list[str] = []

    # ---- Figure 1 & Table 1: Detector Scaling Law (YOLO11n -> m -> l vs RT-DETR-L) ----
    if det_ap_map:
        fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
        fig.patch.set_facecolor("white")
        tags = list(det_ap_map.keys())
        x = np.arange(len(tags))

        ax = axes[0]
        _style_ax(ax)
        w = 0.24
        m50 = [det_ap_map[t]["mAP50"] * 100.0 for t in tags]
        m5095 = [det_ap_map[t]["mAP50_95"] * 100.0 for t in tags]
        ped50 = [det_ap_map[t]["ped_AP50"] * 100.0 for t in tags]
        ax.bar(x - w, m50, w, color="#1E3A8A", label="Overall AP50 (%)", zorder=3)
        ax.bar(x, m5095, w, color="#0D9488", label="Overall AP50:95 (%)", zorder=3)
        ax.bar(x + w, ped50, w, color="#D97706", label="Pedestrian AP50 (%)", zorder=3)
        for xi, v in enumerate(m50):
            ax.text(xi - w, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        for xi, v in enumerate(ped50):
            ax.text(xi + w, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color="#B45309")
        ax.set_xticks(x)
        ax.set_xticklabels(tags, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, max(100.0, max(m50 + ped50 + [50.0]) * 1.22))
        ax.set_ylabel("Official pycocotools Detection AP (%)", fontsize=9.2)
        ax.set_title("(a) BDD100K Detector Scaling & CNN vs Transformer", fontsize=9.8, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper left")

        ax = axes[1]
        _style_ax(ax)
        mot_tags = [t for t in tags if t in mot_map]
        if mot_tags:
            xm = np.arange(len(mot_tags))
            def _arm_val(arms: list[dict[str, Any]], key: str, metric: str) -> float:
                row = next((a for a in arms if a.get("arm") == key), None)
                value = (row or {}).get(metric)
                return float(value) * 100.0 if value is not None else float("nan")
            bt = [_arm_val(mot_map[t], "native_bytetrack", "HUMAN_HOTA") for t in mot_tags]
            ds = [_arm_val(mot_map[t], "drivesense_uncertainty_selective", "HUMAN_HOTA") for t in mot_tags]
            fu = [_arm_val(mot_map[t], "drivesense_full_dinov2", "HUMAN_HOTA") for t in mot_tags]
            ax.bar(xm - 0.25, bt, 0.24, color="#64748B", label="ByteTrack (0 crops)", zorder=3)
            ax.bar(xm, ds, 0.24, color="#0D9488", label="DriveSense-X Uncert. Selective", zorder=3)
            ax.bar(xm + 0.25, fu, 0.24, color="#1E3A8A", label="DriveSense-X Full DINOv2", zorder=3)
            for offset, values in ((-0.25, bt), (0, ds), (0.25, fu)):
                for x0, value in zip(xm + offset, values):
                    if np.isnan(value):
                        ax.text(x0, 1, "N/A", ha="center", fontsize=7)
            ax.set_xticks(xm)
            ax.set_xticklabels(mot_tags, fontsize=8.8, fontweight="bold")
            ax.set_ylim(0, max(60.0, np.nanmax(bt + ds + fu + [30.0]) * 1.25))
            ax.set_ylabel("BDD100K Dev HUMAN HOTA (%)", fontsize=9.2)
            ax.set_title("(b) Cross-Architecture MOT Generalization (Identical Caches)", fontsize=9.8, fontweight="bold")
            ax.legend(frameon=True, fontsize=8.0, loc="upper left")
        else:
            ax.text(0.5, 0.5, "MOT cross-arch summary pending", ha="center", va="center", transform=ax.transAxes)

        fig.suptitle("DriveSense-X V4 Real RTX A6000: Detector Capacity Scaling & CNN vs RT-DETR MOT", fontsize=11.5, fontweight="bold")
        _save_fig(fig, fig_dir, "fig_v4_1_detector_scaling_cnn_vs_rtdetr")
        generated_figs.append("fig_v4_1_detector_scaling_cnn_vs_rtdetr")

        t_rows = [
            f"{t} & {det_ap_map[t]['mAP50']*100:.2f}\\% & {det_ap_map[t]['mAP50_95']*100:.2f}\\% & {det_ap_map[t]['ped_AP50']*100:.2f}\\% & {det_ap_map[t]['car_AP50']*100:.2f}\\% \\\\"
            for t in tags
        ]
        (tab_dir / "tab_v4_1_detector_scaling.tex").write_text(
            _wrap_table(
                "Real RTX A6000 BDD100K dev-only official pycocotools detection scaling across YOLO11n/m/l and RT-DETR-L.",
                "tab:v4_detector_scaling",
                "lcccc",
                "Detector & Overall AP50 & Overall AP50:95 & Pedestrian AP50 & Car AP50",
                t_rows,
            ),
            encoding="utf-8",
        )
        generated_tabs.append("tab_v4_1_detector_scaling.tex")

    # ---- Figure 2 & Table 2: Real BDD100K 5-Member Deep Ensemble OOD & Split Conformal ----
    if ood_data and ood_data.get("domains") and ood_data.get("ood_detection"):
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), constrained_layout=True)
        fig.patch.set_facecolor("white")
        doms = ood_data["domains"]
        od = ood_data["ood_detection"]
        cf = ood_data["split_conformal"]

        # (a) Calibration ECE across Clear Day vs Adverse Weather/Night
        ax = axes[0, 0]
        _style_ax(ax)
        d_keys = ["clear_daytime", "adverse_weather_night"]
        d_lbls = ["Clear Daytime\n(Nominal ID)", "Rain / Fog / Night\n(Real Weather Shift)"]
        x = np.arange(2)
        e_raw = [doms[k]["single_raw"]["ece"] for k in d_keys]
        e_ts = [doms[k]["single_temp_scaled"]["ece"] for k in d_keys]
        e_ens = [doms[k]["deep_ensemble_temp_scaled"]["ece"] for k in d_keys]
        ax.bar(x - 0.24, e_raw, 0.22, color="#DC2626", label="Single Raw Softmax", zorder=3)
        ax.bar(x, e_ts, 0.22, color="#D97706", label="Single + Temp Scaling", zorder=3)
        ax.bar(x + 0.24, e_ens, 0.22, color="#0D9488", label="5-Member Ensemble + TS (Ours)", zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(d_lbls, fontsize=8.8, fontweight="bold")
        ax.set_ylabel("Expected Calibration Error (ECE, Lower Better)", fontsize=9.0)
        ax.set_title("(a) Real BDD100K Weather-Shift Calibration ECE", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper left")

        # (b) Aleatoric vs Epistemic MI Decomposition
        ax = axes[0, 1]
        _style_ax(ax)
        u_lbls = ["Clear Day\n(ID)", "Adverse Weather\n/ Night", "Unseen Road\nClasses (OOD)"]
        alea = [
            doms["clear_daytime"]["deep_ensemble_temp_scaled"]["mean_aleatoric"],
            doms["adverse_weather_night"]["deep_ensemble_temp_scaled"]["mean_aleatoric"],
            od["ood_mean_aleatoric"],
        ]
        epi = [
            doms["clear_daytime"]["deep_ensemble_temp_scaled"]["mean_epistemic_mi"],
            doms["adverse_weather_night"]["deep_ensemble_temp_scaled"]["mean_epistemic_mi"],
            od["ood_mean_epistemic_mi"],
        ]
        xu = np.arange(3)
        ax.bar(xu, alea, 0.50, color="#38BDF8", label="Aleatoric Uncertainty E[H(p)]", zorder=3)
        ax.bar(xu, epi, 0.50, bottom=alea, color="#F97316", label="Epistemic Mutual Info I(y; theta | x)", zorder=3)
        ax.set_xticks(xu)
        ax.set_xticklabels(u_lbls, fontsize=8.6, fontweight="bold")
        ax.set_ylabel("Predictive Entropy (nats)", fontsize=9.0)
        ax.set_title("(b) Real BDD100K Uncertainty Decomposition", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper left")

        # (c) OOD AUROC on Unseen BDD100K Classes
        ax = axes[1, 0]
        _style_ax(ax)
        o_keys = ["single_msp", "single_energy", "ensemble_entropy", "ensemble_epistemic_mi"]
        o_lbls = ["Single\nMSP", "Single\nEnergy", "Ensemble\nEntropy", "Ensemble\nEpistemic MI"]
        aus = [od[k]["auroc"] for k in o_keys]
        xo = np.arange(len(o_keys))
        bars = ax.bar(xo, aus, 0.50, color=["#DC2626", "#D97706", "#2563EB", "#0D9488"], zorder=3)
        for bar, v in zip(bars, aus):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
        ax.set_xticks(xo)
        ax.set_xticklabels(o_lbls, fontsize=8.6, fontweight="bold")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("OOD Detection AUROC (Higher Better)", fontsize=9.0)
        ax.set_title("(c) Unseen BDD100K Class OOD Detection (Rider/Bike/Moto/Train)", fontsize=9.4, fontweight="bold")

        # (d) Split Conformal Coverage & Adaptive Set Size
        ax = axes[1, 1]
        _style_ax(ax)
        c_keys = ["overall_id", "clear_daytime", "adverse_weather_night"]
        c_lbls = ["Overall ID", "Clear Day", "Rain/Fog/Night"]
        covs = [cf[k]["empirical_coverage"] * 100.0 for k in c_keys]
        sizes = [cf[k]["avg_set_size"] for k in c_keys]
        xc = np.arange(3)
        ax.axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.5, label="90% Target Coverage", zorder=2)
        bars = ax.bar(xc, covs, 0.48, color="#0D9488", zorder=3, label="Empirical Coverage (%)")
        for bar, cv, sz in zip(bars, covs, sizes):
            ax.text(bar.get_x() + bar.get_width() / 2, cv + 1.2, f"{cv:.1f}%\n(|C|={sz:.2f})", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.set_xticks(xc)
        ax.set_xticklabels(c_lbls, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, 114)
        ax.set_ylabel("Split Conformal Empirical Coverage (%)", fontsize=9.0)
        ax.set_title("(d) Real BDD100K Split Conformal Sets (alpha = 0.10)", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="lower right")

        fig.suptitle("DriveSense-X V4 Real RTX A6000 BDD100K: 5-Member ResNet-SE Ensemble, Weather Shift, OOD & Conformal", fontsize=11.6, fontweight="bold")
        _save_fig(fig, fig_dir, "fig_v4_2_real_bdd_ood_conformal")
        generated_figs.append("fig_v4_2_real_bdd_ood_conformal")

        ov = doms["overall_id"]
        ad = doms["adverse_weather_night"]
        t_rows = [
            f"Single Raw Softmax & {ov['single_raw']['accuracy']*100:.1f}\\% & {ov['single_raw']['ece']:.4f} & {ad['single_raw']['ece']:.4f} & {od['single_msp']['auroc']:.4f} & -- \\\\",
            f"Single + Temp Scaling & {ov['single_temp_scaled']['accuracy']*100:.1f}\\% & {ov['single_temp_scaled']['ece']:.4f} & {ad['single_temp_scaled']['ece']:.4f} & {od['single_energy']['auroc']:.4f} & -- \\\\",
            f"\\textbf{{5-Member Ensemble + Conformal}} & \\textbf{{{ov['deep_ensemble_temp_scaled']['accuracy']*100:.1f}\\%}} & \\textbf{{{ov['deep_ensemble_temp_scaled']['ece']:.4f}}} & \\textbf{{{ad['deep_ensemble_temp_scaled']['ece']:.4f}}} & \\textbf{{{ood_data['summary']['best_ood_auroc']:.4f}}} & \\textbf{{{cf['overall_id']['empirical_coverage']*100:.1f}\\% ({cf['clear_daytime']['avg_set_size']:.2f}$\\to${cf['adverse_weather_night']['avg_set_size']:.2f})}} \\\\",
        ]
        (tab_dir / "tab_v4_2_real_bdd_ood_conformal.tex").write_text(
            _wrap_table(
                "Real RTX A6000 BDD100K 5-member ResNet-SE deep ensemble calibration, adverse weather shift, unseen class OOD AUROC, and Split Conformal coverage.",
                "tab:v4_real_bdd_ood",
                "lccccc",
                "Method & ID Acc. & Overall ECE & Weather ECE & OOD AUROC & Conformal Cov. (Size)",
                t_rows,
            ),
            encoding="utf-8",
        )
        generated_tabs.append("tab_v4_2_real_bdd_ood_conformal.tex")

    # ---- Figure 3 & Table 3: Real BDD100K GPU Social Attention Trajectory Forecaster ----
    if social_data and social_data.get("models"):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
        fig.patch.set_facecolor("white")
        ms = social_data["models"]
        m_keys = ["linear_cv", "lstm_encdec", "nonsocial_transformer", "social_attention_transformer"]
        m_lbls = ["Linear CV\nBaseline", "LSTM\nEnc-Dec", "Non-Social\nTransformer", "Social Attention\nTransformer (Ours)"]
        xm = np.arange(len(m_keys))

        ax = axes[0]
        _style_ax(ax)
        ades = [ms[k]["ade_px_mean"] for k in m_keys]
        fdes = [ms[k]["fde_px_mean"] for k in m_keys]
        ax.bar(xm - 0.18, ades, 0.34, color="#2563EB", label="ADE (px @ 1280x720)", zorder=3)
        ax.bar(xm + 0.18, fdes, 0.34, color="#0D9488", label="FDE (px @ 1280x720)", zorder=3)
        for xi, (a, f) in enumerate(zip(ades, fdes)):
            ax.text(xi - 0.18, a + 0.8, f"{a:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            ax.text(xi + 0.18, f + 0.8, f"{f:.1f}", ha="center", va="bottom", fontsize=8.0, color="#0F766E")
        ax.set_xticks(xm)
        ax.set_xticklabels(m_lbls, fontsize=8.4, fontweight="bold")
        ax.set_ylim(0, max(fdes) * 1.24)
        ax.set_ylabel("2.0 s Forecast Displacement Error (pixels, Lower Better)", fontsize=9.0)
        ax.set_title("(a) Real BDD100K MOT Dev 2.0 s Trajectory Forecasting (3 Seeds)", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper right")

        ax = axes[1]
        _style_ax(ax)
        vru_a = [ms[k]["vru_ade_px_mean"] or 0.0 for k in m_keys]
        veh_a = [ms[k]["veh_ade_px_mean"] or 0.0 for k in m_keys]
        ax.bar(xm - 0.18, vru_a, 0.34, color="#D97706", label="VRU (Pedestrian+Rider) ADE", zorder=3)
        ax.bar(xm + 0.18, veh_a, 0.34, color="#1E3A8A", label="Vehicle ADE", zorder=3)
        ax.set_xticks(xm)
        ax.set_xticklabels(m_lbls, fontsize=8.4, fontweight="bold")
        ax.set_ylim(0, max(vru_a + veh_a + [10.0]) * 1.24)
        ax.set_ylabel("Stratified ADE (pixels, Lower Better)", fontsize=9.0)
        ax.set_title("(b) VRU vs Vehicle Stratified Forecast Error", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper right")

        fig.suptitle("DriveSense-X V4 Real RTX A6000 BDD100K: Multi-Agent Social Attention Trajectory Forecasting", fontsize=11.5, fontweight="bold")
        _save_fig(fig, fig_dir, "fig_v4_3_real_bdd_social_transformer")
        generated_figs.append("fig_v4_3_real_bdd_social_transformer")

        t_rows = []
        for k, lbl in zip(m_keys, ("Linear CV Baseline", "LSTM Encoder-Decoder", "Non-Social Transformer", "\\textbf{Social Attention Transformer (Ours)}")):
            r = ms[k]
            t_rows.append(
                f"{lbl} & {r['ade_px_mean']:.2f} $\\pm$ {r['ade_px_std']:.2f} & "
                f"{r['fde_px_mean']:.2f} $\\pm$ {r['fde_px_std']:.2f} & "
                f"{r['gaussian_nll_mean']:.3f} & {r['coverage_90pct_mean']*100:.1f}\\% \\\\"
            )
        (tab_dir / "tab_v4_3_real_bdd_social_traj.tex").write_text(
            _wrap_table(
                "Real RTX A6000 BDD100K MOT multi-agent 2.0\\,s trajectory forecasting across 3 seeds on held-out development sequences.",
                "tab:v4_real_bdd_social",
                "lcccc",
                "Forecasting Model & ADE (px) & FDE (px) & Gaussian NLL & 90\\% Ellip. Cov.",
                t_rows,
            ),
            encoding="utf-8",
        )
        generated_tabs.append("tab_v4_3_real_bdd_social_traj.tex")

    # ---- Figure 4 & Table 4: Real RTX A6000 GPU / ONNX Edge Latency & Memory ----
    if edge_data and edge_data.get("detectors"):
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), constrained_layout=True)
        fig.patch.set_facecolor("white")
        dets = edge_data["detectors"]
        d_tags = list(dets.keys())
        xd = np.arange(len(d_tags))

        ax = axes[0]
        _style_ax(ax)
        p50s, p95s = [], []
        for t in d_tags:
            pr = dets[t]["precisions"]
            best_p = pr.get("fp16") or pr.get("amp") or pr.get("fp32") or {}
            p50s.append(float(best_p.get("p50_ms") or 0.0))
            p95s.append(float(best_p.get("p95_ms") or 0.0))
        ax.axhline(33.3, color="#DC2626", linestyle="--", linewidth=1.5, label="30 Hz Real-Time SLA (33.3 ms)", zorder=2)
        ax.bar(xd - 0.18, p50s, 0.34, color="#0D9488", label="P50 Latency (ms)", zorder=3)
        ax.bar(xd + 0.18, p95s, 0.34, color="#1E3A8A", label="P95 Latency (ms)", zorder=3)
        ax.set_xticks(xd)
        ax.set_xticklabels(d_tags, fontsize=8.8, fontweight="bold")
        ax.set_ylim(0, max(42.0, max(p95s + [20.0]) * 1.25))
        ax.set_ylabel("A6000 Inference Latency (ms)", fontsize=9.0)
        ax.set_title("(a) Trained Detector FP16/AMP Latency on RTX A6000", fontsize=9.6, fontweight="bold")
        ax.legend(frameon=True, fontsize=8.0, loc="upper left")

        ax = axes[1]
        _style_ax(ax)
        onx = edge_data.get("onnx_profiles") or {}
        if "ood_resnet_se" in onx and onx["ood_resnet_se"].get("batches"):
            bs_list = [b["batch_size"] for b in onx["ood_resnet_se"]["batches"]]
            ips = [b["items_per_sec"] for b in onx["ood_resnet_se"]["batches"]]
            ax.plot(bs_list, ips, marker="o", linewidth=2.4, color="#0D9488", label="ResNet-SE OOD Head ONNX")
            ax.set_xlabel("Crop Micro-Batch Size B", fontsize=9.0)
            ax.set_ylabel("Throughput (crops / sec)", fontsize=9.0)
            ax.set_title("(b) Real ONNX Runtime Crop Micro-Batching Scaling", fontsize=9.6, fontweight="bold")
            ax.legend(frameon=True, fontsize=8.0, loc="lower right")
        else:
            vrams = [float((dets[t]["precisions"].get("fp16") or dets[t]["precisions"].get("amp") or dets[t]["precisions"].get("fp32") or {}).get("peak_vram_mb") or 0.0) for t in d_tags]
            ax.bar(xd, vrams, 0.45, color="#2563EB", zorder=3)
            ax.set_xticks(xd)
            ax.set_xticklabels(d_tags, fontsize=8.8, fontweight="bold")
            ax.set_ylabel("Peak Allocated VRAM (MB)", fontsize=9.0)
            ax.set_title("(b) Detector Peak VRAM Footprint", fontsize=9.6, fontweight="bold")

        fig.suptitle(f"DriveSense-X V4 Real GPU & ONNX Edge Profile ({edge_data.get('hardware_name', 'GPU')})", fontsize=11.5, fontweight="bold")
        _save_fig(fig, fig_dir, "fig_v4_4_a6000_onnx_edge_and_mot_pareto")
        generated_figs.append("fig_v4_4_a6000_onnx_edge_and_mot_pareto")

        t_rows = []
        for t in d_tags:
            pr = dets[t]["precisions"]
            pkey = "fp16" if "fp16" in pr else ("amp" if "amp" in pr else "fp32")
            m = pr.get(pkey) or {}
            t_rows.append(
                f"{t} ({pkey.upper()}) & {dets[t]['size_mb']:.1f}\\,MB & {m.get('p50_ms', 0.0):.2f}\\,ms & {m.get('p95_ms', 0.0):.2f}\\,ms & {m.get('fps', 0.0):.1f}\\,FPS \\\\"
            )
        (tab_dir / "tab_v4_4_a6000_edge_profile.tex").write_text(
            _wrap_table(
                "Real RTX A6000 CUDA-synchronized latency and throughput for trained V3/V4 detectors.",
                "tab:v4_edge_profile",
                "lcccc",
                "Detector (Precision) & Checkpoint & P50 Latency & P95 Latency & Throughput",
                t_rows,
            ),
            encoding="utf-8",
        )
        generated_tabs.append("tab_v4_4_a6000_edge_profile.tex")

    master = {
        "protocol": "drivesense-v4-48h-a6000-campaign-master-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "detector_scaling_ap": det_ap_map,
        "recovery_reports": recovery_reports,
        "ood_ensemble_summary": (ood_data or {}).get("summary"),
        "social_trajectory_summary": (social_data or {}).get("summary"),
        "edge_hardware": (edge_data or {}).get("hardware_name"),
        "figures_generated": generated_figs,
        "tables_generated": generated_tabs,
    }
    write_json(paper_dir / "v4_campaign_master_summary.json", master)

    # Build compact <30 MB downloadable handoff bundle
    handoff = v4_dir / "v4_compact_handoff"
    if handoff.exists():
        shutil.rmtree(handoff)
    shutil.copytree(paper_dir, handoff / "paper_assets")

    copy_rels = (
        "env_and_assets.json",
        "campaign_heartbeat.json",
        "det_eval/yolo11l_1280_det_ap.json",
        "det_eval/rtdetr_l_960_det_ap.json",
        "mot_yolo11l_1280/v4_mot_summary.json",
        "mot_rtdetr_l_960/v4_mot_summary.json",
        "ood_ensemble/ensemble_ood_summary.json",
        "social_traj/social_traj_summary.json",
        "edge_profile/v4_edge_profile_summary.json",
    )
    for rel in copy_rels:
        src = v4_dir / rel
        if src.is_file():
            dst = handoff / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    # Copy all stage receipts
    rc_dir = v4_dir / "receipts"
    if rc_dir.is_dir():
        shutil.copytree(rc_dir, handoff / "receipts")

    # Compute SHA-256 manifest of compact handoff
    digests = []
    total_bytes = 0
    for f in sorted(handoff.rglob("*")):
        if f.is_file() and f.name != "HANDOFF_SHA256_MANIFEST.json":
            sz = f.stat().st_size
            total_bytes += sz
            digests.append({
                "file": str(f.relative_to(handoff)).replace("\\", "/"),
                "bytes": sz,
                "sha256": digest_file(f)["sha256"],
            })
    write_json(
        handoff / "HANDOFF_SHA256_MANIFEST.json",
        {
            "protocol": "drivesense-v4-compact-handoff-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "files_count": len(digests),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "files": digests,
        },
    )
    return {
        "paper_dir": str(paper_dir),
        "compact_handoff": str(handoff),
        "handoff_mb": round(total_bytes / (1024 * 1024), 2),
        "figures_generated": generated_figs,
        "tables_generated": generated_tabs,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v4-dir", type=Path, required=True)
    p.add_argument("--v3-dir", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args(argv)
    res = generate_v4_campaign_assets(v4_dir=args.v4_dir, v3_dir=args.v3_dir, output_dir=args.output_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
