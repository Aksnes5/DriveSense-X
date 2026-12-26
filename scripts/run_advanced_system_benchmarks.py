"""Generate Sprint-2 system benchmarks, publication figures (Fig 10 – Fig 12), and LaTeX tables.

Evaluates and plots:
  - Fig 10: Godunov CTM PDE + Gaspari-Cohn Localized EnKF Incident Shockwave Data Assimilation
  - Fig 11: Uncertainty-Aware GLOSA Eco-Driving + Spatiotemporal Conformal-IMM CBF Safety Filter
  - Fig 12: 4-Intersection Arterial Green-Wave / V2I Platoon Coordination & 4-Tier Edge Roofline

Appends verified 5-seed metrics to ``docs/paper/system_benchmarks_report.json`` and
regenerates all 8 ``booktabs`` LaTeX tables in ``docs/paper/tables/``.
"""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.analytics.report_export import export_system_benchmark_tables
from drivesense.cooperation import (
    benchmark_tracklet_stitching,
    benchmark_v2x_congestion_and_aoi,
)
from drivesense.dashboard.server import run_interactive_risk_field
from drivesense.deployment_profiler import benchmark_edge_hardware_matrix
from drivesense.planning import benchmark_cbf_glosa_planning
from drivesense.smart_transport import (
    benchmark_arterial_coordination,
    benchmark_ctm_enkf_incident_assimilation,
)

C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SLATE = "#4A5568"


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
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def plot_fig10_ctm_enkf(ctm_res: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.subplots_adjust(wspace=0.38, top=0.84, bottom=0.18, left=0.055, right=0.975)

    gt = np.asarray(ctm_res["representative_fields_vpkm"]["ground_truth_vpkm"], dtype=np.float64).T
    est = np.asarray(ctm_res["representative_fields_vpkm"]["cooperative_v2i_enkf_vpkm"], dtype=np.float64).T
    n_cells, n_steps = gt.shape
    dt_s = float(ctm_res["config"]["dt_s"])
    dx_km = float(ctm_res["config"]["cell_length_m"]) / 1000.0
    extent = [0.0, n_steps * dt_s / 60.0, 0.0, n_cells * dx_km]

    # Panel A: Ground Truth Space-Time Shockwave Field
    ax = axes[0]
    ax.grid(False)
    im = ax.imshow(gt, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=0.0, vmax=150.0)
    inc_x = (ctm_res["incident_cell"] + 0.5) * dx_km
    t0, t1 = ctm_res["incident_window"][0] * dt_s / 60.0, ctm_res["incident_window"][1] * dt_s / 60.0
    ax.plot([t0, t1], [inc_x, inc_x], color="#38BDF8", linewidth=2.2, linestyle="--", label="Unmodeled Incident")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Corridor Distance (km)")
    ax.set_title("(a) Ground-Truth CTM Shockwave (veh/km)")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: Cooperative V2I EnKF Reconstructed Field (25% Sensor Cells)
    ax = axes[1]
    ax.grid(False)
    im2 = ax.imshow(est, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=0.0, vmax=150.0)
    for sc in ctm_res["sensor_cells"]:
        ax.axhline((sc + 0.5) * dx_km, color="#38BDF8", linestyle=":", linewidth=0.9, alpha=0.85)
    ax.text(0.25, 2.22, "Cyan lines = 6/24 RSU sensor cells (25%)", color="#E0F2FE", fontsize=7.6, fontweight="bold",
            bbox={"facecolor": "#0F172A", "alpha": 0.72, "pad": 2.5, "edgecolor": "none"})
    cbar = fig.colorbar(im2, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Density (veh/km)", fontsize=8.2)
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Corridor Distance (km)")
    ax.set_title("(b) Localized EnKF Reconstruction (V2I)")

    # Panel C: 5-Seed RMSE & Travel-Time MAE Bar Comparison
    ax = axes[2]
    summ = ctm_res["summary"]
    labels = ["Open-Loop\nCTM PDE", "Ego-Only\nBiased EnKF", "Coop. V2I\nEnKF (Ours)"]
    rmses = [r["corridor_density_rmse_vpkm_mean"] for r in summ]
    unobs = [r["unobserved_cells_rmse_vpkm_mean"] for r in summ]
    tts = [r["travel_time_mae_s_mean"] for r in summ]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.18, rmses, width=0.34, color=C_BLUE, alpha=0.90, label="All-Cell RMSE (veh/km)")
    b2 = ax.bar(x + 0.18, unobs, width=0.34, color=C_GREEN, alpha=0.85, label="Unobserved 75% RMSE")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Density RMSE (veh/km, lower better)", color=C_BLUE)
    ax.set_ylim(0, max(rmses) * 1.32)
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(x, tts, "D-", color=C_RED, linewidth=2.0, markersize=6, label="Travel-Time MAE (s, right)")
    for xi, tv in zip(x, tts):
        ax2.text(xi + 0.08, tv + 7.0, f"{tv:.0f}s", color=C_RED, fontsize=8.0, fontweight="bold")
    ax2.set_ylabel("Corridor Travel-Time MAE (s)", color=C_RED)
    ax2.set_ylim(0, max(tts) * 1.28)
    ax.set_title("(c) 5-Seed Assimilation Accuracy")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.2)

    fig.suptitle("Macroscopic Godunov CTM + Gaspari-Cohn Localized EnKF Incident Shockwave Reconstruction (25% Sensing)", fontsize=11.3, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig10_ctm_enkf_data_assimilation.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig11_cbf_glosa(cbf_res: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    fig.subplots_adjust(wspace=0.35, top=0.84, bottom=0.18, left=0.055, right=0.98)

    tr = cbf_res["representative_traces"]
    styles = [
        ("naive_idm", "Naive IDM (No SPaT/CBF)", C_RED, "--"),
        ("glosa_only", "GLOSA Only", C_ORANGE, ":"),
        ("glosa_point_cbf", "GLOSA + Point CBF", C_GREEN, "-."),
        ("glosa_conformal_imm_cbf", "GLOSA + Conformal-IMM CBF", C_BLUE, "-"),
    ]

    # Panel A: Ego Velocity Profile v(t)
    ax = axes[0]
    g_start = cbf_res["spat"]["green_start_s"]
    ax.axvspan(0.0, g_start, color="#FEF2F2", alpha=0.65, label=f"Red Signal [0..{g_start:.1f}s]")
    for key, lbl, col, ls in styles:
        ax.plot(tr[key]["t_s"], tr[key]["v_mps"], linestyle=ls, color=col, linewidth=1.9 if key.endswith("imm_cbf") else 1.5, label=lbl)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ego Longitudinal Speed (m/s)")
    ax.set_ylim(-0.5, 15.5)
    ax.set_title("(a) Eco-Approach Speed Profile vs. Red Signal")
    ax.legend(loc="lower right", fontsize=7.1)

    # Panel B: Real-Time Ego-VRU Separation Distance
    ax = axes[1]
    ax.axhline(3.0, color=C_ORANGE, linestyle="--", linewidth=1.3, label="Near-Miss Threshold (3.0 m)")
    ax.axhline(1.8, color=C_RED, linestyle=":", linewidth=1.4, label="Collision Zone (1.8 m)")
    for key, lbl, col, ls in styles:
        ax.plot(tr[key]["t_s"], tr[key]["vru_sep_m"], linestyle=ls, color=col, linewidth=1.9 if key.endswith("imm_cbf") else 1.5, label=lbl)
    ax.set_xlim(3.5, 13.5)
    ax.set_ylim(0.0, 26.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Ego–VRU Separation Distance (m)")
    ax.set_title("(b) Crossing VRU Safety Separation")
    ax.legend(loc="upper right", fontsize=6.9)

    # Panel C: 5-Seed Summary (Min Separation vs Near-Miss Rate)
    ax = axes[2]
    summ = cbf_res["summary"]
    names = ["Naive\nIDM", "GLOSA\nOnly", "GLOSA+\nPoint CBF", "GLOSA+\nConf. CBF"]
    seps = [r["min_vru_separation_m_mean"] for r in summ]
    seps_err = [r["min_vru_separation_m_std"] / sqrt(max(1, r["n_seeds"])) for r in summ]
    nms = [r["vru_near_miss_lt_3m_mean"] * 100.0 for r in summ]
    x = np.arange(len(names))
    b1 = ax.bar(x - 0.18, seps, width=0.34, yerr=seps_err, capsize=3, color=C_BLUE, alpha=0.90, label="Min VRU Sep. (m, left)")
    for b, v in zip(b1, seps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}m", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylabel("Min VRU Clearance (m, higher safer)", color=C_BLUE)
    ax.set_ylim(0, max(seps) * 1.32)
    ax2 = ax.twinx()
    ax2.grid(False)
    b2 = ax2.bar(x + 0.18, nms, width=0.34, color=C_RED, alpha=0.80, label="Near-Miss <3m (%, right)")
    for b, v in zip(b2, nms):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_RED)
    ax2.set_ylabel("Near-Miss Rate (<3m, %)", color=C_RED)
    ax2.set_ylim(0, 122)
    ax.set_title("(c) 5-Seed Clearance & Near-Miss Rate")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.2)

    fig.suptitle("Uncertainty-Aware GLOSA Eco-Driving + Spatiotemporal Conformal-IMM Control Barrier Function (CBF)", fontsize=11.3, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig11_cbf_glosa_safe_eco_planning.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig12_arterial_and_edge(art_res: dict[str, Any], edge_res: dict[str, Any], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    fig.subplots_adjust(wspace=0.38, top=0.84, bottom=0.20, left=0.055, right=0.98)

    # Panel A: 4-Intersection Space-Time Green-Wave Band Diagram (180s)
    ax = axes[0]
    bands = np.asarray(art_res["representative_runs"]["green_wave_coordinated"]["green_bands_180s"], dtype=np.int8)
    link_m = float(art_res["config"]["link_length_m"])
    for i in range(4):
        y_km = i * link_m / 1000.0
        for t_s in range(180):
            col = C_GREEN if bands[i, t_s] == 1 else "#FCA5A5"
            ax.plot([t_s, t_s + 1], [y_km, y_km], color=col, linewidth=7.5, solid_capstyle="butt")
    # Overlay 2 ideal progression trajectories at 15 m/s (0.9 km in 60s)
    for t0 in (4, 64):
        ax.plot([t0, t0 + 60], [0.0, 0.9], "--", color="#0F172A", linewidth=1.6, label="15 m/s Green Band" if t0 == 4 else None)
    ax.set_yticks([0.0, 0.3, 0.6, 0.9])
    ax.set_yticklabels(["I0 (0.0 km)", "I1 (0.3 km)", "I2 (0.6 km)", "I3 (0.9 km)"], fontsize=8.0)
    ax.set_xlabel("Time (s)")
    ax.set_xlim(0, 180)
    ax.set_ylim(-0.12, 1.05)
    ax.set_title("(a) 4-Intersection Green-Wave Bands")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: 5-Seed Arterial Travel Time & Stops/Vehicle across 4 Strategies
    ax = axes[1]
    by_s = {r["strategy"]: r for r in art_res["summary"]}
    order = [
        ("uncoordinated_fixed", "Uncoord.\nFixed"),
        ("distributed_max_pressure", "Local\nMax-Press"),
        ("v2i_platoon_max_pressure", "V2I Platoon\nMax-Press"),
        ("green_wave_coordinated", "Green-Wave\nSync"),
    ]
    x = np.arange(len(order))
    tts = [by_s[k]["mean_arterial_travel_time_s_mean"] for k, _ in order]
    stops = [by_s[k]["stops_per_arterial_veh_mean"] for k, _ in order]
    b1 = ax.bar(x - 0.18, tts, width=0.34, color=C_BLUE, alpha=0.90, label="Arterial TT (s, left)")
    for b, v in zip(b1, tts):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}s", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_ylabel("Mean Arterial Travel Time (s)", color=C_BLUE)
    ax.set_ylim(0, max(tts) * 1.28)
    ax2 = ax.twinx()
    ax2.grid(False)
    b2 = ax2.bar(x + 0.18, stops, width=0.34, color=C_ORANGE, alpha=0.88, label="Stops / Veh (right)")
    for b, v in zip(b2, stops):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#9A6700")
    ax2.set_ylabel("Stops per Arterial Vehicle", color="#9A6700")
    ax2.set_ylim(0, max(stops) * 1.32)
    ax.set_title("(b) 4-Intersection Coordination (5-Seed)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.1)

    # Panel C: 4-Tier Edge Hardware Roofline Latency (YOLO11m@960 FP16, Log Scale vs 30 FPS)
    ax = axes[2]
    mat = edge_res["yolo11m_960_fp16_matrix"]
    hws = [("rtx_a6000", "RTX\nA6000"), ("rtx_4060_laptop", "RTX 4060\nLaptop"), ("jetson_agx_orin", "Jetson\nAGX Orin"), ("jetson_orin_nano", "Jetson\nOrin Nano")]
    x = np.arange(len(hws))
    scheds = [("no_appearance", "No-App (0 crops)", C_GREEN), ("selective_4_crops", "Selective (4 crops)", C_BLUE), ("full_12_crops", "Full ReID (12 crops)", C_RED)]
    w = 0.25
    for idx_s, (sk, slbl, col) in enumerate(scheds):
        vals = [next(r["total_p95_ms"] for r in mat if r["hardware"] == hk and r["scheduler"] == sk) for hk, _ in hws]
        ax.bar(x + (idx_s - 1) * w, vals, width=w, color=col, alpha=0.88, label=slbl)
    ax.axhline(33.3, color="#111827", linestyle="--", linewidth=1.4, label="30 FPS (33.3 ms)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in hws], fontsize=7.8)
    ax.set_ylabel("Estimated p95 Latency (ms, log)")
    ax.set_ylim(10, 650)
    ax.set_title("(c) Edge Hardware Roofline (YOLO11m@960 FP16)")
    ax.legend(loc="upper left", fontsize=7.0)

    fig.suptitle("Multi-Intersection Arterial Coordination (Robertson Dispersion) & Multi-Tier Edge Hardware Roofline", fontsize=11.3, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig12_arterial_coordination_and_edge_roofline.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig13_v2x_risk_and_stitching(
    v2x_res: dict[str, Any],
    rf_res: dict[str, Any],
    stitch_res: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))
    fig.subplots_adjust(wspace=0.36, top=0.84, bottom=0.19, left=0.055, right=0.98)

    # Panel A: 3GPP C-V2X Congestion & Gilbert-Elliott Burst-Fade Occluded-VRU p95 AoI
    ax = axes[0]
    dens = v2x_res["vehicle_densities"]
    rows = v2x_res["rows"]
    for pol, lbl, col, mk, ls in (
        ("full_broadcast", "Full Broadcast (560B, CBR→0.98)", C_RED, "s", "--"),
        ("random_compact", "Random Compact (48B)", C_ORANGE, "^", "-."),
        ("uncertainty_aoi_selective", "AoI-Selective VRU Priority (Ours)", C_BLUE, "o", "-"),
    ):
        ys = [next(r["occ_vru_p95_aoi_ms"] for r in rows if r["policy"] == pol and r["connected_vehicles"] == n) for n in dens]
        ax.plot(dens, ys, marker=mk, linestyle=ls, color=col, linewidth=2.0 if pol.startswith("uncert") else 1.6, markersize=5.5, label=lbl)
        ax.text(dens[-1] + 1.2, ys[-1], f"{ys[-1]:.0f}ms", color=col, fontsize=7.5, fontweight="bold", va="center")
    ax.axhline(500.0, color="#111827", linestyle=":", linewidth=1.3, label="500 ms Safety Freshness Bound")
    ax.set_yscale("log")
    ax.set_xlim(5, 85)
    ax.set_ylim(180, 22000)
    ax.set_xlabel("Connected Vehicles on Shared 5.9 GHz ITS Subchannel")
    ax.set_ylabel("Occluded-VRU p95 AoI (ms, log)")
    ax.set_title("(a) C-V2X Burst-Fade AoI vs. Congestion")
    ax.legend(loc="upper left", fontsize=6.9)

    # Panel B: 2D Continuous Probabilistic Risk Field Heatmap + 6 Lattice Maneuver Trajectories
    ax = axes[1]
    ax.grid(False)
    rf = rf_res["risk_field"]
    rmap = np.asarray(rf["max_risk_map"], dtype=np.float64)
    extent = [rf["x_bounds"][0], rf["x_bounds"][1], rf["y_bounds"][0], rf["y_bounds"][1]]
    im = ax.imshow(rmap, origin="lower", aspect="auto", extent=extent, cmap="inferno", vmin=0.0, vmax=1.0, interpolation="bilinear")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Peak Risk P(coll)", fontsize=8.0)

    sel = rf_res["lattice_plan"]["selected"]["maneuver"]
    for idx_c, cand in enumerate(rf_res["lattice_plan"]["candidates"]):
        pts = np.asarray([[0.0, 0.0]] + cand["trajectory_xy"], dtype=np.float64)
        is_sel = cand["maneuver"] == sel
        if is_sel:
            ax.plot(pts[:, 0], pts[:, 1], "-", color="#38BDF8", linewidth=2.6, label=f"Selected: {sel}")
        elif cand["maneuver"] == "keep_lane_cruise":
            ax.plot(pts[:, 0], pts[:, 1], "--", color="#FCA5A5", linewidth=1.7, label=f"Cruise (Risk={cand['max_risk']:.2f})")
        else:
            ax.plot(pts[:, 0], pts[:, 1], ":", color="#CBD5E1", linewidth=1.1, alpha=0.8)
    for ag in rf_res["agents"]:
        col_a = "#F43F5E" if ag["kind"] == "vru" else "#F59E0B"
        ax.scatter([ag["x_m"]], [ag["y_m"]], s=48, color=col_a, edgecolor="white", linewidth=0.8, zorder=5)
    ax.text(14.5, 4.3, "Crossing VRU", color="#FECDD3", fontsize=7.4, fontweight="bold", ha="center")
    ax.text(28.0, -1.2, "Lead Veh.", color="#FDE68A", fontsize=7.2, fontweight="bold", ha="center")
    ax.text(34.0, 4.7, "Oncoming", color="#FDE68A", fontsize=7.2, fontweight="bold", ha="center")
    ax.set_xlabel("Longitudinal Road Distance x (m)")
    ax.set_ylabel("Lateral Offset y (m)")
    ax.set_title("(b) IMM Risk Field & 6-Maneuver Lattice")
    ax.legend(loc="lower right", fontsize=6.9, facecolor="#0F172A", labelcolor="white", framealpha=0.82)

    # Panel C: Global DAG Tracklet Graph Stitching (IDF1 & IDSW)
    ax = axes[2]
    st_rows = stitch_res["rows"]
    labels = ["Online Raw\n(Fragmented)", "DAG Stitch\n(Kin. Only)", "DAG Stitch\n(Kin.+ReID)"]
    idf1s = [r["idf1_mean"] for r in st_rows]
    idsws = [r["idsw_mean"] for r in st_rows]
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.18, idf1s, width=0.34, color=C_BLUE, alpha=0.90, label="Global IDF1 (left)")
    for b, v in zip(b1, idf1s):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Global Identity F1 (IDF1, higher better)", color=C_BLUE)
    ax.set_ylim(0, 1.15)
    ax2 = ax.twinx()
    ax2.grid(False)
    b2 = ax2.bar(x + 0.18, idsws, width=0.34, color=C_RED, alpha=0.82, label="ID Switches (right)")
    for b, v in zip(b2, idsws):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_RED)
    ax2.set_ylabel("Identity Switches (IDSW, lower better)", color=C_RED)
    ax2.set_ylim(0, max(idsws) * 1.32)
    ax.set_title("(c) Global DAG Tracklet Stitching (5-Seed)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.1)

    fig.suptitle("3GPP C-V2X Burst-Fade AoI, Continuous IMM Risk-Field Lattice Planning & Global DAG Tracklet Stitching", fontsize=11.1, fontweight="bold")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig13_v2x_aoi_risk_field_and_stitching.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _setup_style()
    seeds = (19, 31, 47, 73, 101)
    out_dir = REPO_ROOT / "docs/paper/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = REPO_ROOT / "docs/paper/system_benchmarks_report.json"

    print("1/5 Running Godunov CTM + Gaspari-Cohn Localized EnKF Incident Assimilation (5 seeds)...")
    ctm_res = benchmark_ctm_enkf_incident_assimilation(seeds=seeds)
    plot_fig10_ctm_enkf(ctm_res, out_dir)

    print("2/5 Running GLOSA Eco-Driving + Spatiotemporal Conformal-IMM CBF Planning (5 seeds)...")
    cbf_res = benchmark_cbf_glosa_planning(seeds=seeds)
    plot_fig11_cbf_glosa(cbf_res, out_dir)

    print("3/5 Running 4-Intersection Arterial Coordination & Edge Hardware Roofline (5 seeds)...")
    art_res = benchmark_arterial_coordination(seeds=seeds)
    edge_res = benchmark_edge_hardware_matrix()
    plot_fig12_arterial_and_edge(art_res, edge_res, out_dir)

    print("4/5 Running 3GPP C-V2X Burst-Fade AoI, IMM Risk-Field Lattice & DAG Tracklet Stitching (5 seeds)...")
    v2x_res = benchmark_v2x_congestion_and_aoi(seeds=seeds)
    rf_res = run_interactive_risk_field(ego_v=11.0, vru_y=3.0, vru_vy=-1.45, lead_x=28.0, seed=seeds[0])
    stitch_res = benchmark_tracklet_stitching(seeds=seeds)
    plot_fig13_v2x_risk_and_stitching(v2x_res, rf_res, stitch_res, out_dir)

    print("5/5 Updating system_benchmarks_report.json & exporting all 10 booktabs LaTeX tables...")
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    report["ctm_enkf_assimilation"] = ctm_res["summary"]
    report["cbf_glosa_planning"] = cbf_res["summary"]
    report["arterial_coordination"] = art_res["summary"]
    report["edge_hardware_matrix"] = edge_res
    report["v2x_congestion_aoi"] = v2x_res
    report["tracklet_graph_stitching"] = stitch_res
    report["risk_field_lattice_snapshot"] = {
        "selected_maneuver": rf_res["lattice_plan"]["selected"],
        "peak_field_risk": rf_res["risk_field"]["peak_risk"],
        "rss_audit": rf_res["rss_audit"],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    tab_res = export_system_benchmark_tables(report_path, REPO_ROOT / "docs/paper/tables")
    print(f"Saved fig10..13 -> {out_dir}")
    print(f"Exported {len(tab_res['tables_written'])} LaTeX tables -> {REPO_ROOT / 'docs/paper/tables'}")


if __name__ == "__main__":
    main()
