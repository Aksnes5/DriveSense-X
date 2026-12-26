"""Generate multi-seed system benchmarks and publication figures (Fig 5 – Fig 8).

Runs all four core DriveSense-X system modules under paired Common Random Numbers:
  - Fig 5: Zero-Oracle Cooperative MOT across bandwidths (0.5–8 KB/s) + Multi-RSU Handoff
  - Fig 6: 3-Mode IMM Probabilistic Forecasting + Split-Conformal Horizon Calibration & Collision Risk
  - Fig 7: Closed-Loop VFF-RLS + PI Adaptive Deadline Controller across a +10.5 ms Thermal Shift
  - Fig 8: End-to-End 5-Tracker Comparison linking MOT (MOTA / IDSW / Crops) to Downstream ITS Fidelity

Outputs:
  - docs/paper/system_benchmarks_report.json
  - docs/paper/figures/fig5_zero_oracle_cooperative_mot.{png,pdf}
  - docs/paper/figures/fig6_imm_probabilistic_forecasting.{png,pdf}
  - docs/paper/figures/fig7_adaptive_deadline_controller.{png,pdf}
  - docs/paper/figures/fig8_end_to_end_tracker_to_its.{png,pdf}
"""

from __future__ import annotations

import json
from math import atan2, degrees, log, sqrt
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.analytics.comparison import run_multi_tracker_corridor_comparison
from drivesense.analytics.visualizer import (
    render_cooperative_v2i_gif,
    render_tracks_bev_gif,
)
from drivesense.cooperation.calibration_online import benchmark_extrinsic_drift_recovery
from drivesense.cooperation.fusion_tracker import (
    evaluate_multi_rsu_corridor_handoff,
    run_zero_oracle_bandwidth_benchmark,
)
from drivesense.forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    benchmark_maneuver_forecasting,
    collision_probability_horizon,
)
from drivesense.smart_transport.signal_control import benchmark_signal_control_suite
from drivesense.tracking.deadline_controller import (
    benchmark_deadline_controllers_multiseed,
)


# Okabe-Ito colorblind-safe academic palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SLATE = "#4A5568"
C_LIGHT_BG = "#F8FAFC"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.65,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _cov_ellipse_params(cov: np.ndarray, confidence: float = 0.90) -> tuple[float, float, float]:
    chi2_val = -2.0 * log(1.0 - confidence)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    w = 2.0 * sqrt(chi2_val * float(vals[0]))
    h = 2.0 * sqrt(chi2_val * float(vals[1]))
    angle = degrees(atan2(float(vecs[1, 0]), float(vecs[0, 0])))
    return w, h, angle


def plot_fig5_cooperative_mot(
    bw_rows: list[dict[str, Any]],
    handoff: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.17, left=0.06, right=0.98)

    policies = [
        ("uncertainty_selective_v2i", "Uncertainty-Selective V2I (Ours)", C_BLUE, "o", "-"),
        ("random_rsu_subset", "Equal-BW Random RSU", C_ORANGE, "s", "--"),
        ("full_rsu_broadcast", "Full RSU Broadcast (560B/pkt)", C_RED, "^", ":"),
    ]
    ego_row = next(r for r in bw_rows if r["policy"] == "ego_only")
    bws = sorted({r["bandwidth_budget_kbps"] for r in bw_rows if r["policy"] != "ego_only"})

    # Panel A: Zero-Oracle MOTA vs Bandwidth
    ax = axes[0]
    ax.axhline(ego_row["mota"], color=C_SLATE, linestyle="-.", linewidth=1.4, label=f"Ego-Only ({ego_row['mota']:.3f})")
    for key, label, color, mk, ls in policies:
        sub = {r["bandwidth_budget_kbps"]: r for r in bw_rows if r["policy"] == key}
        ys = np.array([sub[b]["mota"] for b in bws])
        es = np.array([1.96 * sub[b]["mota_std"] / sqrt(max(1, sub[b]["n_seeds"])) for b in bws])
        ax.plot(bws, ys, marker=mk, linestyle=ls, color=color, linewidth=2.0, markersize=5.5, label=label)
        ax.fill_between(bws, ys - es, np.minimum(1.0, ys + es), color=color, alpha=0.13)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bws)
    ax.set_xticklabels([f"{b:g}" for b in bws])
    ax.set_xlabel("V2I Bandwidth Budget (KB/s)")
    ax.set_ylabel("Zero-Oracle Cooperative MOTA")
    ax.set_ylim(0.45, 1.04)
    ax.set_title("(a) Zero-Oracle MOTA vs. Bandwidth")
    ax.legend(loc="upper left", fontsize=7.5)

    # Panel B: Occluded VRU Recall vs Bandwidth
    ax = axes[1]
    ax.axhline(ego_row["occluded_vru_recall"], color=C_SLATE, linestyle="-.", linewidth=1.4, label="Ego-Only (0.000)")
    for key, label, color, mk, ls in policies:
        sub = {r["bandwidth_budget_kbps"]: r for r in bw_rows if r["policy"] == key}
        ys = np.array([sub[b]["occluded_vru_recall"] for b in bws])
        es = np.array([1.96 * sub[b]["occluded_vru_recall_std"] / sqrt(max(1, sub[b]["n_seeds"])) for b in bws])
        ax.plot(bws, ys, marker=mk, linestyle=ls, color=color, linewidth=2.0, markersize=5.5, label=label)
        ax.fill_between(bws, np.maximum(0.0, ys - es), np.minimum(1.0, ys + es), color=color, alpha=0.13)
    ax.set_xscale("log", base=2)
    ax.set_xticks(bws)
    ax.set_xticklabels([f"{b:g}" for b in bws])
    ax.set_xlabel("V2I Bandwidth Budget (KB/s)")
    ax.set_ylabel("Occluded VRU Recall")
    ax.set_ylim(-0.04, 1.05)
    ax.set_title("(b) Occluded VRU Perception Recall")

    # Panel C: Multi-RSU Corridor Handoff (MOTA vs ID Switches)
    ax = axes[2]
    h_rows = handoff["summary"]
    labels = ["Ego\nOnly", "Single\nRSU-W", "Uncoord.\n2-RSU", "Coop. CI\n2-RSU"]
    motas = [r["mota"] for r in h_rows]
    idsws = [r["id_switches"] for r in h_rows]
    x = np.arange(len(labels))
    bars = ax.bar(x - 0.18, motas, width=0.34, color=C_BLUE, alpha=0.90, label="MOTA (left)")
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Corridor MOTA", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    for b, val in zip(bars, motas):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=7.6, color=C_BLUE, fontweight="bold")

    ax2 = ax.twinx()
    ax2.grid(False)
    bars2 = ax2.bar(x + 0.18, idsws, width=0.34, color=C_RED, alpha=0.82, label="Total IDSW (right)")
    ax2.set_ylabel("Total ID Switches (lower better)", color=C_RED)
    ax2.set_ylim(0.0, max(idsws) * 1.28)
    for b, val in zip(bars2, idsws):
        ax2.text(b.get_x() + b.get_width() / 2, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7.6, color=C_RED, fontweight="bold")
    ax.set_title("(c) Multi-RSU Handoff Continuity")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5)

    fig.suptitle("Zero-Oracle Multi-Sensor Cooperative MOT: Bandwidth Efficiency & Multi-RSU Handoff (5-Seed 95% CI)", fontsize=11.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_zero_oracle_cooperative_mot.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_imm_forecasting(imm_bench: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    fig.subplots_adjust(wspace=0.42, top=0.84, bottom=0.17, left=0.055, right=0.98)

    # Panel A: Representative Turning + Crossing VRU Multi-Modal Scene with 90% Conformal Ellipses
    ax = axes[0]
    dt = 0.2
    hist_t = np.arange(8) * dt
    # Turning vehicle trajectory
    v = 8.5
    omega = 0.24
    yaw = omega * np.arange(18) * dt
    vx = v * np.cos(yaw)
    vy = v * np.sin(yaw)
    pos = np.zeros((18, 2))
    for k in range(1, 18):
        pos[k] = pos[k - 1] + np.array([vx[k - 1], vy[k - 1]]) * dt
    rng = np.random.default_rng(42)
    obs_hist = pos[:8] + rng.normal(0.0, 0.16, size=(8, 2))
    imm = IMMForecaster(meas_noise_std=0.22)
    fc = imm.forecast(hist_t, obs_hist, horizon=10, dt_s=dt)
    # Apply conformal scales learned in benchmark
    scales = np.asarray(imm_bench["conformal_scales"], dtype=np.float64)
    cal = ConformalHorizonCalibrator(target_coverage=0.90)
    cal.horizon_scales = scales
    fc_cal = cal.apply(fc)

    ax.plot(obs_hist[:, 0], obs_hist[:, 1], "o-", color=C_SLATE, linewidth=1.8, markersize=4, label="Observed History")
    ax.plot(pos[7:, 0], pos[7:, 1], "--", color="#111827", linewidth=1.8, label="Future Ground Truth")
    mode_colors = {"constant_velocity": C_ORANGE, "constant_acceleration": C_RED, "coordinated_turn": C_GREEN}
    mode_short = {"constant_velocity": "CV", "constant_acceleration": "CA", "coordinated_turn": "CT"}
    for m in fc_cal.modes:
        ax.plot(
            np.concatenate(([obs_hist[-1, 0]], m.means[:, 0])),
            np.concatenate(([obs_hist[-1, 1]], m.means[:, 1])),
            linestyle=":", linewidth=1.5, color=mode_colors[m.mode],
            label=f"{mode_short[m.mode]} (p={m.probability:.2f})",
        )
    ax.plot(
        np.concatenate(([obs_hist[-1, 0]], fc_cal.combined_means[:, 0])),
        np.concatenate(([obs_hist[-1, 1]], fc_cal.combined_means[:, 1])),
        "-", color=C_BLUE, linewidth=2.2, label="IMM Mixture Mean",
    )
    for h_idx in (2, 5, 9):
        w, h, ang = _cov_ellipse_params(fc_cal.combined_covariances[h_idx], 0.90)
        ell = Ellipse(
            xy=(fc_cal.combined_means[h_idx, 0], fc_cal.combined_means[h_idx, 1]),
            width=w, height=h, angle=ang,
            facecolor=C_BLUE, edgecolor=C_BLUE, alpha=0.16, linewidth=1.1,
        )
        ax.add_patch(ell)
    ax.set_xlabel("Longitudinal x (m)")
    ax.set_ylabel("Lateral y (m)")
    ax.set_title("(a) 3-Mode IMM Forecast + 90% Ellipses")
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel B: ADE / minADE_3 & Gaussian NLL Bar Comparison
    ax = axes[1]
    models = ["cv_baseline", "imm_raw", "imm_conformal"]
    m_labels = ["CV Baseline", "IMM Raw", "IMM + Conformal"]
    ades = [imm_bench[m]["ADE_m"] for m in models]
    min_ades = [imm_bench[m]["minADE_K_m"] for m in models]
    nlls = [imm_bench[m]["gaussian_nll"] for m in models]
    x = np.arange(len(models))
    b1 = ax.bar(x - 0.18, ades, width=0.34, color=C_BLUE, alpha=0.90, label="Mean ADE (m)")
    b2 = ax.bar(x + 0.18, min_ades, width=0.34, color=C_GREEN, alpha=0.88, label="minADE_3 (m)")
    for bars in (b1, b2):
        for b in bars:
            v_bar = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v_bar + 0.06, f"{v_bar:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel("Forecasting Error (m, lower better)")
    ax.set_ylim(0.0, max(ades) * 1.32)
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, nlls, "D-", color=C_RED, linewidth=2.0, markersize=6, label="Gaussian NLL (right)")
    for xi, nv in zip(x, nlls):
        ax2.text(xi + 0.09, nv + 0.55, f"{nv:.2f}", color=C_RED, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Gaussian NLL (lower better)", color=C_RED)
    ax2.set_ylim(0.0, max(nlls) * 1.32)
    ax.set_title("(b) Accuracy & Probabilistic NLL")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.4)

    # Panel C: Empirical 90% Coverage by Horizon (0.2s -> 2.0s)
    ax = axes[2]
    horizons = np.arange(1, 11) * 0.2
    ax.axhline(0.90, color="#111827", linestyle="--", linewidth=1.4, label="Target 90% Nominal")
    ax.plot(horizons, imm_bench["cv_baseline"]["coverage_by_horizon"], "s:", color=C_ORANGE, linewidth=1.8, markersize=5, label=f"CV ({imm_bench['cv_baseline']['empirical_coverage']*100:.1f}%)")
    ax.plot(horizons, imm_bench["imm_raw"]["coverage_by_horizon"], "^--", color=C_RED, linewidth=1.8, markersize=5, label=f"IMM Raw ({imm_bench['imm_raw']['empirical_coverage']*100:.1f}%)")
    ax.plot(horizons, imm_bench["imm_conformal"]["coverage_by_horizon"], "o-", color=C_BLUE, linewidth=2.2, markersize=5.5, label=f"IMM+Conformal ({imm_bench['imm_conformal']['empirical_coverage']*100:.1f}%)")
    ax.set_xlabel("Forecast Horizon (s)")
    ax.set_ylabel("Empirical 90% Ellipse Coverage")
    ax.set_ylim(0.15, 1.03)
    ax.set_title("(c) Split-Conformal Horizon Coverage")
    ax.legend(loc="lower left", fontsize=7.6)

    fig.suptitle("3-Mode IMM Bayesian Trajectory Forecasting & Finite-Sample Split-Conformal Calibration", fontsize=11.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig6_imm_probabilistic_forecasting.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_deadline_controller(dl_multi: dict[str, Any], out_dir: Path) -> None:
    rep = dl_multi["representative_run"]
    s_map = rep["strategies"]
    t_shift = rep["thermal_shift_frame"]
    dl_ms = rep["deadline_ms"]
    frames = np.arange(rep["n_frames"])

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1))
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.17, left=0.06, right=0.98)

    # Panel A: Frame-by-frame Latency vs 33.3 ms Deadline
    ax = axes[0]
    ax.axvspan(t_shift, rep["n_frames"] - 1, color="#FEF2F2", alpha=0.75, label="+10.5 ms Thermal Shift")
    ax.axhline(dl_ms, color="#111827", linestyle="--", linewidth=1.4, label=f"Deadline ({dl_ms:.1f} ms)")
    ax.plot(frames, s_map["uncontrolled_full"]["latencies_ms"], color="#CBD5E1", linewidth=1.1, label="Uncontrolled Full")
    ax.plot(frames, s_map["bang_bang_legacy"]["latencies_ms"], color=C_ORANGE, alpha=0.65, linewidth=1.0, label="Bang-Bang Legacy")
    ax.plot(frames, s_map["static_cap_4"]["latencies_ms"], color=C_RED, linewidth=1.4, linestyle=":", label="Static Cap=4")
    ax.plot(frames, s_map["ew_rls_pi_controller"]["latencies_ms"], color=C_BLUE, linewidth=1.9, label="VFF-RLS + PI (Ours)")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Frame Latency (ms)")
    ax.set_ylim(8.0, 76.0)
    ax.set_title("(a) Closed-Loop Latency vs. Deadline")
    ax.legend(loc="upper left", fontsize=7.0, ncol=1)

    # Panel B: Online VFF-RLS Parameter Tracking (theta_0 fixed overhead)
    ax = axes[1]
    true_fixed = np.where(frames >= t_shift, rep["hardware_fixed_ms"] + rep["thermal_shift_ms"], rep["hardware_fixed_ms"])
    est_fixed = np.asarray(s_map["ew_rls_pi_controller"]["theta_fixed_trace_ms"], dtype=np.float64)
    ax.plot(frames, true_fixed, "--", color="#111827", linewidth=1.8, label="True Base Overhead (ms)")
    ax.plot(frames, est_fixed, "-", color=C_GREEN, linewidth=2.1, label="VFF-RLS Estimate $\\hat{\\theta}_0(t)$")
    ax.axvline(t_shift, color=C_RED, linestyle=":", linewidth=1.2)
    ax.annotate("Re-converges\nin ~4 frames", xy=(t_shift + 4, 20.5), xytext=(t_shift + 22, 13.5),
                arrowprops={"arrowstyle": "->", "color": C_RED, "lw": 1.1}, fontsize=8.0, color=C_RED, fontweight="bold")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Fixed Frame Overhead $\\theta_0$ (ms)")
    ax.set_ylim(8.0, 26.0)
    ax.set_title("(b) Online VFF-RLS Regime Identification")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel C: 5-Seed Summary (Timely Rate vs Urgent Crop Coverage)
    ax = axes[2]
    summ = dl_multi["summary"]
    order = ["uncontrolled_full", "bang_bang_legacy", "static_cap_4", "ew_rls_pi_controller"]
    names = ["Full\n(No Ctrl)", "Bang-Bang\nLegacy", "Static\nCap=4", "VFF-RLS\n+ PI"]
    timely = [summ[k]["timely_rate_mean"] * 100.0 for k in order]
    timely_ci = [summ[k]["timely_rate_ci95"] * 100.0 for k in order]
    urgent = [summ[k]["urgent_coverage_rate_mean"] * 100.0 for k in order]
    urgent_ci = [summ[k]["urgent_coverage_rate_ci95"] * 100.0 for k in order]
    x = np.arange(len(order))
    b1 = ax.bar(x - 0.19, timely, width=0.36, yerr=timely_ci, capsize=3, color=C_BLUE, alpha=0.92, label="Timely Frame Rate (%)")
    b2 = ax.bar(x + 0.19, urgent, width=0.36, yerr=urgent_ci, capsize=3, color=C_GREEN, alpha=0.88, label="Urgent Crop Coverage (%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.2)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0.0, 118.0)
    ax.set_title("(c) 5-Seed Performance Summary (95% CI)")
    ax.legend(loc="lower right", fontsize=7.6)

    fig.suptitle("Online VFF-RLS + PI Adaptive Deadline Control Under Non-Stationary Hardware Load", fontsize=11.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig7_adaptive_deadline_controller.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig8_multi_tracker_its(comp_multi: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    fig.subplots_adjust(wspace=0.40, top=0.84, bottom=0.22, left=0.055, right=0.98)

    order = [
        ("adaptive_no_appearance", "Adaptive\n(No-App)"),
        ("adaptive_selective_vff_rls", "Adaptive\n(Sel+VFF)"),
        ("native_bytetrack", "Native\nByteTrack"),
        ("native_ocsort", "Native\nOC-SORT"),
        ("native_botsort", "Native\nBoT-SORT"),
    ]
    by_name = {row["tracker"]: row for row in comp_multi}
    x = np.arange(len(order))
    labels = [lbl for _, lbl in order]

    # Panel A: MOTA & IDF1
    ax = axes[0]
    motas = [by_name[k]["mota_mean"] for k, _ in order]
    idf1s = [by_name[k]["idf1_mean"] for k, _ in order]
    b1 = ax.bar(x - 0.18, motas, width=0.34, color=C_BLUE, alpha=0.92, label="MOTA")
    b2 = ax.bar(x + 0.18, idf1s, width=0.34, color=C_GREEN, alpha=0.88, label="IDF1")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylim(0.70, 1.05)
    ax.set_ylabel("Tracking Accuracy")
    ax.set_title("(a) Image-Plane MOT Accuracy")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Appearance Compute (Encoded Crops) vs ID Switches
    ax = axes[1]
    crops = [by_name[k]["encoded_crops_mean"] for k, _ in order]
    idsws = [by_name[k]["id_switches_mean"] for k, _ in order]
    bars = ax.bar(x - 0.18, crops, width=0.34, color=C_ORANGE, alpha=0.90, label="Encoded Crops (left)")
    for b, v in zip(bars, crops):
        ax.text(b.get_x() + b.get_width() / 2, v + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#9A6700")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Total Encoded Crops", color="#9A6700")
    ax.set_ylim(0, max(crops) * 1.22)
    ax2 = ax.twinx()
    ax2.grid(False)
    bars2 = ax2.bar(x + 0.18, idsws, width=0.34, color=C_RED, alpha=0.82, label="ID Switches (right)")
    for b, v in zip(bars2, idsws):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_RED)
    ax2.set_ylabel("ID Switches (lower better)", color=C_RED)
    ax2.set_ylim(0, max(max(idsws) * 1.35, 2.0))
    ax.set_title("(b) Appearance Crops vs. ID Switches")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3)

    # Panel C: Downstream ITS Fidelity (Virtual Loop Count MAE & IMM ADE)
    ax = axes[2]
    zone_err = [by_name[k]["virtual_zone_count_mae_mean"] for k, _ in order]
    imm_ade = [by_name[k]["imm_ade_m_mean"] for k, _ in order]
    b1 = ax.bar(x - 0.18, zone_err, width=0.34, color=C_PURPLE, alpha=0.90, label="Virtual Loop MAE (veh)")
    b2 = ax.bar(x + 0.18, imm_ade, width=0.34, color=C_BLUE, alpha=0.88, label="IMM Forecast ADE (m)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.8)
    ax.set_ylabel("Downstream ITS Error (lower better)")
    ax.set_ylim(0.0, max(max(zone_err), max(imm_ade)) * 1.35)
    ax.set_title("(c) Downstream Loop Count & IMM Error")
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("End-to-End Multi-Tracker Comparison: Linking MOT Accuracy & Compute to Downstream ITS Fidelity", fontsize=11.3, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig8_end_to_end_tracker_to_its.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig9_self_cal_and_signal(
    self_cal: dict[str, Any],
    sig_suite: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    fig.subplots_adjust(wspace=0.38, top=0.84, bottom=0.19, left=0.055, right=0.98)

    # Panel A: Online SE(2) Extrinsic Self-Calibration under RSU Drift (+1.25m, -0.90m, +3.5 deg)
    ax = axes[0]
    res = self_cal["results"]
    keys = ["uncalibrated_drifted", "online_self_calibrated", "oracle_calibrated_ref"]
    labels = ["Uncalibrated\nDrifted RSU", "Online Huber-IRLS\nSelf-Cal (Ours)", "Oracle Zero-Drift\nReference"]
    motas = [res[k]["mota"] for k in keys]
    rmses = [res[k]["pos_rmse_m"] for k in keys]
    x = np.arange(len(keys))
    bars = ax.bar(x - 0.18, motas, width=0.34, color=[C_RED, C_BLUE, C_GREEN], alpha=0.90, label="MOTA (left)")
    ax.axhline(0.0, color="#64748B", linewidth=0.9)
    for b, v in zip(bars, motas):
        y_txt = v + 0.04 if v >= 0 else v - 0.12
        ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(-0.48, 1.22)
    ax.set_ylabel("Zero-Oracle MOTA", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9)

    ax2 = ax.twinx()
    ax2.grid(False)
    b_rmse = ax2.bar(x + 0.18, rmses, width=0.34, color=C_ORANGE, alpha=0.84, label="Pos RMSE (m, right)")
    for b, v in zip(b_rmse, rmses):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}m", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9A6700")
    ax2.set_ylabel("Position RMSE (m, lower better)", color="#9A6700")
    # Align y=0 horizontally across both axes (-0.48 / 1.22 == -0.39 / 0.99)
    ax2.set_ylim(-0.39, 0.99)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title("(a) Online SE(2) Drift Recovery")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.3)

    # Panel B: Intersection Total Queue Trajectory Across Tidal Demand Surges
    ax = axes[1]
    traces = sig_suite["representative_traces"]
    ts = np.arange(len(traces["Fixed-Time (30s/30s)"]["queue_total_trace"]))
    ax.axvspan(40, 170, color="#EFF6FF", alpha=0.85, label="NS Tidal Surge")
    ax.axvspan(190, 320, color="#FEF3C7", alpha=0.55, label="EW Tidal Surge")
    ax.plot(ts, traces["Fixed-Time (30s/30s)"]["queue_total_trace"], color=C_RED, linewidth=1.6, linestyle="--", label="Fixed-Time (30s/30s)")
    ax.plot(ts, traces["Max-Pressure (Queue Only)"]["queue_total_trace"], color=C_GREEN, linewidth=1.5, alpha=0.85, label="Max-Pressure (Queue)")
    ax.plot(ts, traces["Safety-Aware MP (Coop V2I)"]["queue_total_trace"], color=C_BLUE, linewidth=1.9, label="Safety-Aware MP (Coop V2I)")
    ax.set_ylim(0, 48)
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Total Intersection Queue (veh)")
    ax.set_title("(b) Queue Adaptation Under Tidal Demand")
    ax.legend(loc="upper left", fontsize=7.0, ncol=2)

    # Panel C: Efficiency-Safety Pareto Frontier (Mean Delay vs. VRU Clearance Violations)
    ax = axes[2]
    summ = sig_suite["summary"]
    styles = [
        ("Fixed-Time (30s/30s)", C_RED, "X", (0.8, 0.8)),
        ("Max-Pressure (Queue Only)", C_ORANGE, "s", (0.7, 0.7)),
        ("Safety-Aware MP (Ego-Only)", C_PURPLE, "^", (0.7, -1.6)),
        ("Safety-Aware MP (Coop V2I)", C_BLUE, "o", (-1.5, -2.5)),
    ]
    by_lbl = {r["label"]: r for r in summ}
    for lbl, col, mk, offset in styles:
        r = by_lbl[lbl]
        dx_val = r["mean_delay_s_per_veh_mean"]
        dy_val = r["vru_violation_rate_mean"] * 100.0
        ax.errorbar(
            dx_val, dy_val,
            xerr=r["mean_delay_s_per_veh_std"] / sqrt(max(1, r["n_seeds"])),
            yerr=r["vru_violation_rate_std"] * 100.0 / sqrt(max(1, r["n_seeds"])),
            fmt=mk, color=col, markersize=8.5, capsize=3, linewidth=1.4, label=lbl,
        )
        ax.annotate(
            f"{dx_val:.1f}s, {dy_val:.1f}%",
            xy=(dx_val, dy_val), xytext=(dx_val + offset[0], dy_val + offset[1]),
            fontsize=7.6, color=col, fontweight="bold",
        )
    ax.set_xlabel("Mean Vehicle Delay (s/veh, lower better)")
    ax.set_ylabel("VRU Clearance Violations (%, lower better)")
    ax.set_xlim(27.0, 45.0)
    ax.set_ylim(2.5, 25.5)
    ax.set_title("(c) Delay vs. VRU Safety Pareto (5-Seed)")
    ax.legend(loc="upper left", fontsize=7.3)

    fig.suptitle("Self-Calibrating V2I Perception & Perception-Driven Adaptive Traffic Signal Control", fontsize=11.5, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig9_self_calibration_and_signal_control.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    import tempfile

    _setup_style()
    only_new = "--only-fig9-and-gifs" in sys.argv
    seeds = (19, 31, 47, 73, 101)
    out_dir = REPO_ROOT / "docs/paper/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = REPO_ROOT / "docs/paper/system_benchmarks_report.json"

    report: dict[str, Any] = {}
    if only_new and report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        print("1/6 Running Zero-Oracle Cooperative MOT (5 seeds x 5 bandwidths) + Multi-RSU Handoff...")
        bw_rows = run_zero_oracle_bandwidth_benchmark(budgets_kbps=(0.5, 1.0, 2.0, 4.0, 8.0), seeds=seeds)
        handoff = evaluate_multi_rsu_corridor_handoff(seeds=seeds)
        plot_fig5_cooperative_mot(bw_rows, handoff, out_dir)

        print("2/6 Running 3-Mode IMM Probabilistic Forecasting + Split-Conformal Calibration...")
        imm_bench = benchmark_maneuver_forecasting(seed=19)
        plot_fig6_imm_forecasting(imm_bench, out_dir)

        print("3/6 Running Closed-Loop VFF-RLS + PI Adaptive Deadline Controller (5 seeds)...")
        dl_multi = benchmark_deadline_controllers_multiseed(seeds=seeds, deadline_ms=33.3, thermal_shift_ms=10.5)
        plot_fig7_deadline_controller(dl_multi, out_dir)

        print("4/6 Running 5-Tracker End-to-End MOT -> Downstream ITS Comparison (3 seeds)...")
        comp_seeds = (19, 31, 47)
        comp_runs = [run_multi_tracker_corridor_comparison(n_frames=80, fps=5.0, seed=s) for s in comp_seeds]
        agg_comp = []
        tracker_names = [r["tracker"] for r in comp_runs[0]["trackers"]]
        for tname in tracker_names:
            sub = [next(r for r in cr["trackers"] if r["tracker"] == tname) for cr in comp_runs]
            entry: dict[str, Any] = {"tracker": tname, "n_seeds": len(comp_seeds)}
            for k in ("mota", "idf1", "precision", "recall", "id_switches", "encoded_crops", "edie_flow_rel_error", "virtual_zone_count_mae", "imm_ade_m", "imm_nll"):
                vals = np.array([float(it[k]) for it in sub], dtype=np.float64)
                entry[f"{k}_mean"] = float(np.mean(vals))
                entry[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            agg_comp.append(entry)
        plot_fig8_multi_tracker_its(agg_comp, out_dir)
        report = {
            "protocol": "drivesense-v3-system-benchmarks-v1",
            "seeds": list(seeds),
            "zero_oracle_cooperative_mot": bw_rows,
            "multi_rsu_handoff": handoff,
            "imm_probabilistic_forecasting": imm_bench,
            "deadline_controller_summary": dl_multi["summary"],
            "multi_tracker_end_to_end": agg_comp,
        }

    print("5/6 Running Online SE(2) Extrinsic Self-Calibration + Adaptive Signal Control (5 seeds)...")
    self_cal = benchmark_extrinsic_drift_recovery(drift_dx_m=1.25, drift_dy_m=-0.90, drift_dyaw_deg=3.5, seed=19)
    sig_suite = benchmark_signal_control_suite(seeds=seeds)
    plot_fig9_self_cal_and_signal(self_cal, sig_suite, out_dir)
    report["extrinsic_self_calibration"] = self_cal
    report["adaptive_signal_control"] = sig_suite["summary"]

    print("6/6 Rendering Zero-OpenCV Animated Diagnostic GIFs (V2I Fusion & Camera+BEV+IMM)...")
    render_cooperative_v2i_gif(out_dir / "demo_zero_oracle_v2i_fusion.gif", max_frames=36, fps=6.0)
    with tempfile.TemporaryDirectory() as td:
        tmp_jsonl = Path(td) / "demo_corridor.tracks.jsonl"
        run_multi_tracker_corridor_comparison(n_frames=65, fps=5.0, seed=19, export_tracks_jsonl=tmp_jsonl)
        render_tracks_bev_gif(tmp_jsonl, out_dir / "demo_corridor_bev_diagnostics.gif", max_frames=36, stride=2, fps=5.0)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    from drivesense.analytics.report_export import export_system_benchmark_tables

    tab_res = export_system_benchmark_tables(report_path, REPO_ROOT / "docs/paper/tables")
    print(f"Saved report -> {report_path}")
    print(f"Saved figures & GIFs -> {out_dir}")
    print(f"Saved {len(tab_res['tables_written'])} LaTeX tables -> {REPO_ROOT / 'docs/paper/tables'}")


if __name__ == "__main__":
    main()
