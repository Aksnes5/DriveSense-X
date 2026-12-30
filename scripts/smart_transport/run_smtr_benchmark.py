#!/usr/bin/env python3
"""Run Intelligent Transportation Systems (ITS) quantitative benchmarks and generate 300 DPI figures.

Bridges DriveSense-X road perception to downstream traffic engineering & V2I mobility systems:
  - Exp S1 (Traffic Flow Theory): Edie's Fundamental Diagram (Greenshields + Triangular
    Newell-Daganzo), LWR shockwave speed, and Perception-to-Traffic-Flow error propagation.
  - Exp S2 (V2I Bandwidth Allocation): Multi-seed (n=5) Pareto sweep comparing Ego-Only,
    Full-RSU Broadcast, Equal-Bandwidth Random RSU, and Uncertainty-Driven Selective V2I.
  - Exp S3 (Wireless Channel Robustness): Multi-seed (n=5) V2X Latency Sensitivity (Latency-
    Compensated Covariance Intersection vs. Naive Fusion) + Bird's-Eye Occlusion geometry.
  - Exp S4 (Corridor Shockwave Dynamics): Time-Space Trajectory Diagram contrasting Ego-Only
    blind spots against V2I-recovered corridor states.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.common import write_json
from drivesense.smart_transport import (
    ChannelProfile,
    CorridorSceneConfig,
    TrajectorySample,
    edie_traffic_state,
    evaluate_v2i_policy,
    fit_greenshields_diagram,
    fit_triangular_diagram,
    lwr_shockwave_speed,
    project_tracks_jsonl_to_traffic_state,
    run_bandwidth_sweep,
    run_channel_degradation_sweep,
    simulate_signalized_corridor,
    summarize_perception_bias,
)


COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#6B7280",
    "dark": "#1F2937",
}


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png = fig_dir / f"{stem}.png"
    pdf = fig_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def run_exp_s1_fundamental_diagram_and_perception_bias(seed: int = 19) -> dict[str, Any]:
    """Simulate a ring-road / multi-regime IDM sweep to produce exact Edie (k, q, v_s) observations
    and measure how perception recall / IDSW errors bias macroscopic traffic states.
    """
    rng = np.random.default_rng(seed)
    # Multi-density equilibrium + transient observations across 14 density regimes (10 -> 130 veh/km)
    # Ground-truth triangular FD parameters typical of urban arterial lane: v_f = 54 km/h, k_j = 145 veh/km, w = 18 km/h
    true_vf = 54.0
    true_kj = 145.0
    true_w = 18.0
    true_kc = (true_w * true_kj) / (true_vf + true_w)  # ~36.25 veh/km

    ring_len_m = 400.0
    window_s = 30.0
    dt = 0.2
    steps = int(window_s / dt)

    fd_points = []
    # Keep one representative near-capacity regime (k ~ 40 veh/km) to test perception error propagation
    rep_gt_samples: list[TrajectorySample] = []

    for regime_idx, n_veh in enumerate((4, 7, 10, 13, 16, 19, 23, 28, 33, 38, 43, 48, 52)):
        density_target = n_veh / (ring_len_m / 1000.0)  # veh/km
        # Microscopic speed from triangular FD + realistic heterogeneous driver spread
        q_theo = min(true_vf * density_target, true_w * max(0.0, true_kj - density_target))
        v_mean_kmh = max(2.5, q_theo / max(density_target, 1e-6))
        veh_speeds_mps = np.clip(rng.normal(v_mean_kmh / 3.6, 0.08 * v_mean_kmh / 3.6, size=n_veh), 0.4, 18.0)
        init_pos = np.linspace(0.0, ring_len_m, n_veh, endpoint=False)

        samples: list[TrajectorySample] = []
        for s_idx in range(steps + 1):
            t = round(s_idx * dt, 4)
            for vid in range(n_veh):
                # Continuous unwrapped position inside a longer corridor [0, 1200m]; measure inside [100, 500m]
                x = float(init_pos[vid] + veh_speeds_mps[vid] * t)
                samples.append(TrajectorySample(track_id=vid + 1, class_id=2, timestamp=t, x_m=x, y_m=0.0))

        # Measure inside window [50m, 450m] if vehicles stay inside, or wrap-free [0, 400m] on t in [0, 20s]
        state = edie_traffic_state(samples, x_min_m=0.0, x_max_m=ring_len_m, t_min_s=0.0, t_max_s=20.0)
        fd_points.append({
            "n_vehicles": n_veh,
            "density_vpkm": state.density_vpkm,
            "flow_vph": state.flow_vph,
            "space_mean_speed_kmh": state.space_mean_speed_kmh,
            "time_mean_speed_kmh": state.time_mean_speed_kmh,
            "wardrop_gap_kmh": state.wardrop_gap_kmh,
        })
        if n_veh == 19:  # congested transition (~47.5 veh/km)
            rep_gt_samples = samples

    ks = [p["density_vpkm"] for p in fd_points]
    qs = [p["flow_vph"] for p in fd_points]
    gs_fit = fit_greenshields_diagram(ks, qs)
    tri_fit = fit_triangular_diagram(ks, qs)

    # LWR queue-buildup shockwave: approaching state (k1=25, q1=1350) hitting stopped red queue (k2=140, q2=0)
    shock_buildup_kmh = lwr_shockwave_speed(1350.0, 25.0, 0.0, 140.0)
    # Green-phase discharge wave: stopped queue (k1=140, q1=0) releasing at capacity (k2=k_c, q2=cap)
    shock_discharge_kmh = lwr_shockwave_speed(0.0, 140.0, tri_fit.capacity_vph, tri_fit.critical_density_vpkm)

    # Perception-to-Traffic-Flow Error Propagation on rep_gt_samples:
    # Realistic sustained track occlusion + detector recall + IDSW fragmentation + deadline drops
    gt_ref = edie_traffic_state(rep_gt_samples, x_min_m=0.0, x_max_m=ring_len_m, t_min_s=0.0, t_max_s=20.0, max_segment_dt_s=0.45)
    regimes = [
        ("Weak COCO\n(Rec=45%)", 0.45, 0.35, 0.06, 0.00),
        ("BDD Ego\n(Rec=82%)", 0.82, 0.14, 0.03, 0.00),
        ("BDD+25ms\nDrops", 0.82, 0.14, 0.03, 0.30),
        ("DS-X MOT\n(Timely)", 0.86, 0.10, 0.008, 0.02),
        ("DS-X V2I\n(Coop RSU)", 0.97, 0.02, 0.004, 0.02),
    ]
    bias_rows = []
    for label, recall, sustained_miss, idsw_prob, frame_drop in regimes:
        local_rng = np.random.default_rng(seed + int(recall * 1000) + int(frame_drop * 100))
        by_t: dict[float, list[TrajectorySample]] = {}
        all_tids = sorted({s.track_id for s in rep_gt_samples})
        # Sustained occlusion / far-range blind targets (cannot be linearly interpolated!)
        n_blind = int(round(len(all_tids) * sustained_miss))
        blind_tids = set(all_tids[:n_blind])
        for s in rep_gt_samples:
            by_t.setdefault(s.timestamp, []).append(s)
        id_map: dict[int, int] = {}
        next_tid = 1000
        corrupted: list[TrajectorySample] = []
        for t in sorted(by_t):
            if frame_drop > 0 and local_rng.random() < frame_drop:
                continue
            for s in by_t[t]:
                if s.track_id in blind_tids:
                    continue
                if local_rng.random() > recall:
                    continue
                if s.track_id not in id_map or local_rng.random() < idsw_prob:
                    id_map[s.track_id] = next_tid
                    next_tid += 1
                corrupted.append(TrajectorySample(
                    track_id=id_map[s.track_id],
                    class_id=s.class_id,
                    timestamp=s.timestamp,
                    x_m=s.x_m + float(local_rng.normal(0.0, 0.25)),
                    y_m=s.y_m,
                ))
        obs_state = edie_traffic_state(corrupted, x_min_m=0.0, x_max_m=ring_len_m, t_min_s=0.0, t_max_s=20.0, max_segment_dt_s=0.45)
        b = summarize_perception_bias(gt_ref, obs_state)
        bias_rows.append({
            "regime": label.replace("\n", " "),
            "short_label": label,
            "recall": recall,
            "sustained_miss": sustained_miss,
            "idsw_prob": idsw_prob,
            "frame_drop": frame_drop,
            "observed_flow_vph": obs_state.flow_vph,
            "observed_density_vpkm": obs_state.density_vpkm,
            "observed_speed_kmh": obs_state.space_mean_speed_kmh,
            **b,
        })

    return {
        "true_fd": {"v_f_kmh": true_vf, "k_j_vpkm": true_kj, "w_kmh": true_w, "k_c_vpkm": true_kc},
        "edie_points": fd_points,
        "greenshields_fit": asdict(gs_fit),
        "triangular_fit": asdict(tri_fit),
        "lwr_shockwave_buildup_kmh": shock_buildup_kmh,
        "lwr_shockwave_discharge_kmh": shock_discharge_kmh,
        "gt_reference_state": asdict(gt_ref),
        "perception_bias_rows": bias_rows,
    }


def _plot_fig1(exp1: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Left: Fundamental Diagram
    ax = axes[0]
    pts = exp1["edie_points"]
    ks = np.array([p["density_vpkm"] for p in pts])
    qs = np.array([p["flow_vph"] for p in pts])
    gs = exp1["greenshields_fit"]
    tri = exp1["triangular_fit"]
    k_grid = np.linspace(0.0, max(gs["jam_density_vpkm"], tri["jam_density_vpkm"]) * 1.02, 200)
    q_gs = np.maximum(0.0, gs["free_flow_speed_kmh"] * k_grid * (1.0 - k_grid / gs["jam_density_vpkm"]))
    q_tri = np.maximum(0.0, np.minimum(
        tri["free_flow_speed_kmh"] * k_grid,
        tri["backward_wave_speed_kmh"] * (tri["jam_density_vpkm"] - k_grid),
    ))
    ax.scatter(ks, qs, color=COLORS["dark"], s=45, zorder=4, label="Edie's (1963) Corridor States")
    ax.plot(k_grid, q_tri, color=COLORS["blue"], linewidth=2.2,
            label=f"Triangular FD ($C$={tri['capacity_vph']:.0f} vph, $R^2$={tri['r_squared']:.3f})")
    ax.plot(k_grid, q_gs, color=COLORS["orange"], linestyle="--", linewidth=1.8,
            label=f"Greenshields ($R^2$={gs['r_squared']:.3f})")
    # Annotate LWR shockwave arrow from approaching free-flow (k=25, q=1350) to jam (k=140, q=0)
    ax.annotate(
        f"LWR Queue Shockwave\n$u_s = {exp1['lwr_shockwave_buildup_kmh']:.1f}$ km/h",
        xy=(110, 320), xytext=(56, 380),
        arrowprops=dict(arrowstyle="->", color=COLORS["red"], lw=1.8),
        fontsize=8.5, color=COLORS["red"], fontweight="bold",
    )
    ax.set_xlabel("Traffic Density $k$ (veh/km)")
    ax.set_ylabel("Traffic Flow $q$ (veh/h)")
    ax.set_title("(a) Fundamental Diagram & LWR Shockwave")
    ax.set_ylim(0, max(qs) * 1.28)
    ax.legend(loc="upper right", fontsize=8.0)

    # Right: Perception-to-Traffic-Flow Error Propagation (Density Bias + ID Fragmentation)
    ax2 = axes[1]
    rows = exp1["perception_bias_rows"]
    labels = [r["short_label"] for r in rows]
    dens_err = [abs(r["density_rel_error"]) * 100.0 for r in rows]
    id_infl = [r["unique_track_inflation_ratio"] for r in rows]
    x = np.arange(len(labels))
    w = 0.42
    bars = ax2.bar(x, dens_err, width=w, color=COLORS["red"], alpha=0.86, label="|Edie Density $k$ Error| (%)")
    for bar, h in zip(bars, dens_err):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, color=COLORS["red"], fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("|Edie Corridor Density Error| (%)", color=COLORS["red"])
    ax2.set_ylim(0, max(dens_err) + 16.0)
    ax2.set_title("(b) Perception Error Propagation to Traffic State")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, id_infl, color=COLORS["blue"], marker="o", linewidth=2.2, markersize=6.5, label="Track ID Inflation Ratio (×)")
    ax2_r.axhline(1.0, color=COLORS["blue"], linestyle=":", linewidth=1.1, alpha=0.6)
    for xi, yi in zip(x, id_infl):
        ax2_r.text(xi, yi + 0.14, f"{yi:.1f}×", ha="center", va="bottom", fontsize=8.0, color=COLORS["blue"], fontweight="bold")
    ax2_r.set_ylabel("Unique Track Count Inflation (× True Vehicles)", color=COLORS["blue"])
    ax2_r.set_ylim(0.5, max(id_infl) + 0.9)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.9)

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig_smtr1_fundamental_diagram_and_bias")


def _aggregate_multi_seed(rows_by_seed: list[list[dict[str, Any]]], key_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    """Aggregate repeated-seed runs into mean and 95% confidence half-width."""
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for seed_rows in rows_by_seed:
        for row in seed_rows:
            k = tuple(row[f] for f in key_fields)
            grouped.setdefault(k, []).append(row)
    out = []
    numeric_keys = (
        "actual_bandwidth_kbps", "overall_recall", "occluded_recall", "occluded_vru_recall",
        "mean_pos_rmse_m", "critical_vru_detected_rate", "mean_warning_lead_gain_s",
        "edie_flow_rel_error", "edie_density_rel_error", "edie_speed_rel_error",
    )
    for k, items in grouped.items():
        base = {f: v for f, v in zip(key_fields, k)}
        base["n_seeds"] = len(items)
        critical = float(student_t.ppf(.975, len(items)-1)) if len(items) > 1 else None
        for nk in numeric_keys:
            vals = np.array([float(it[nk]) for it in items], dtype=np.float64)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = float(critical * std / np.sqrt(len(vals))) if critical is not None else None
            base[nk] = mean
            base[f"{nk}_ci95"] = ci95
        out.append(base)
    return out


def _interval_label(n):
    return f"{n}-Seed Mean ± 95% CI" if n > 1 else "Single Seed"


def _plot_fig2(bw_rows: list[dict[str, Any]], fig_dir: Path) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    ego = next(r for r in bw_rows if r["policy"] == "ego_only")
    policy_specs = [
        ("full_rsu_broadcast", "Full RSU Broadcast (State+ReID)", COLORS["orange"], "^"),
        ("random_rsu_subset", "Equal-BW Random RSU Control", COLORS["red"], "D"),
        ("uncertainty_selective_v2i", "DriveSense-X Selective V2I (Ours)", COLORS["blue"], "o"),
    ]

    # Left: Occluded VRU Recall vs Bandwidth (with 95% CI bands across seeds)
    ax = axes[0]
    ax.axhline(ego["occluded_vru_recall"] * 100.0, color=COLORS["grey"], linestyle=":", linewidth=1.8,
               label=f"Ego-Only ({ego['occluded_vru_recall']*100:.1f}%, 0 KB/s)")
    for pol, label, color, marker in policy_specs:
        sub = sorted((r for r in bw_rows if r["policy"] == pol), key=lambda r: r["bandwidth_budget_kbps"])
        xs = np.array([r["bandwidth_budget_kbps"] for r in sub])
        ys = np.array([r["occluded_vru_recall"] * 100.0 for r in sub])
        ci = np.array([(r.get("occluded_vru_recall_ci95") or 0.) * 100.0 for r in sub])
        ax.plot(xs, ys, marker=marker, linewidth=2.2, markersize=6.5, color=color, label=label)
        if np.any(ci > 0):
            ax.fill_between(xs, np.clip(ys - ci, 0, 100), np.clip(ys + ci, 0, 100), color=color, alpha=0.14)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("V2X Channel Bandwidth Budget (KB/s)")
    ax.set_ylabel("Ego-Occluded VRU Recall (%)")
    ax.set_ylim(-4, 108)
    ax.set_title(f"(a) Blind-Spot VRU Detection Under V2X Cap ({_interval_label(ego['n_seeds'])})")
    ax.legend(loc="lower right", fontsize=8.0)

    # Right: Macroscopic Edie Density Error vs Bandwidth
    ax2 = axes[1]
    ax2.axhline(abs(ego["edie_density_rel_error"]) * 100.0, color=COLORS["grey"], linestyle=":", linewidth=1.8,
                label=f"Ego-Only Density Bias ({abs(ego['edie_density_rel_error'])*100:.1f}%)")
    for pol, label, color, marker in policy_specs:
        sub = sorted((r for r in bw_rows if r["policy"] == pol), key=lambda r: r["bandwidth_budget_kbps"])
        xs = np.array([r["bandwidth_budget_kbps"] for r in sub])
        ys = np.array([abs(r["edie_density_rel_error"]) * 100.0 for r in sub])
        ci = np.array([(r.get("edie_density_rel_error_ci95") or 0.) * 100.0 for r in sub])
        ax2.plot(xs, ys, marker=marker, linewidth=2.2, markersize=6.5, color=color, label=label)
        if np.any(ci > 0):
            ax2.fill_between(xs, np.maximum(0.0, ys - ci), ys + ci, color=color, alpha=0.14)
    ax2.set_xscale("log")
    ax2.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("V2X Channel Bandwidth Budget (KB/s)")
    ax2.set_ylabel("|Edie Corridor Density Error| (%)")
    ax2.set_ylim(0, max(abs(ego["edie_density_rel_error"]) * 100.0 + 10.0, 35.0))
    ax2.set_title("(b) Corridor Traffic-State Accuracy vs. V2X Bandwidth")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig_smtr2_v2i_bandwidth_pareto")


def _plot_fig3(lat_rows: list[dict[str, Any]], sim: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left: Channel latency RMSE (compensated CI vs uncompensated naive, 5-seed mean +/- 95% CI)
    ax = axes[0]
    naive = sorted((r for r in lat_rows if not r["compensate_latency"]), key=lambda r: r["latency_ms"])
    comp = sorted((r for r in lat_rows if r["compensate_latency"]), key=lambda r: r["latency_ms"])
    for series, color, marker, label in (
        (naive, COLORS["red"], "s", "Naive Uncompensated V2I Fusion"),
        (comp, COLORS["green"], "o", "Latency-Compensated Covariance Intersection"),
    ):
        xs = np.array([r["latency_ms"] for r in series])
        ys = np.array([r["mean_pos_rmse_m"] for r in series])
        ci = np.array([(r.get("mean_pos_rmse_m_ci95") or 0.) for r in series])
        ax.plot(xs, ys, marker=marker, linewidth=2.2, color=color, label=label)
        if np.any(ci > 0):
            ax.fill_between(xs, np.maximum(0.0, ys - ci), ys + ci, color=color, alpha=0.14)
    ax.set_xlabel("One-Way C-V2X Communication Latency (ms)")
    ax.set_ylabel("Fused Object Position RMSE (m)")
    ax.set_title(f"(a) Wireless Latency Sensitivity ({_interval_label(comp[0]['n_seeds'])})")
    ax.legend(loc="upper left", fontsize=8.3)

    # Right: Bird's-Eye Urban Corridor Occlusion Geometry at a peak VRU conflict snapshot
    ax2 = axes[1]
    # Pick a high-density crosswalk snapshot (t >= 12s) where occluded VRUs cross behind the stopped bus
    snap = next(
        (f for f in sim["timeline"]
         if f["timestamp"] >= 12.5 and sum(1 for ag in f["agents"] if ag.class_id in (0, 1) and not f["ego_visible"][ag.agent_id]) >= 1),
        sim["timeline"][len(sim["timeline"]) // 2],
    )
    ego = snap["ego"]
    rsu = sim["config"]["rsu_pos_m"]
    stop_x = sim["config"]["stop_line_x_m"]

    # Draw 3-lane road surface
    ax2.axhspan(-5.25, 5.25, color="#E5E7EB", alpha=0.55, zorder=0)
    for ly in (-1.75, 1.75):
        ax2.axhline(ly, color="white", linestyle="--", linewidth=1.3, zorder=1)
    ax2.axvline(stop_x, color=COLORS["red"], linestyle="-", linewidth=2.0, label="Signal Stop Line (x=120m)")

    # Draw Ego vehicle
    ax2.add_patch(patches.Rectangle(
        (ego.x - 0.5 * ego.length_m, ego.y - 0.5 * ego.width_m), ego.length_m, ego.width_m,
        facecolor=COLORS["blue"], edgecolor="black", zorder=4, label="Ego Vehicle",
    ))
    # Draw RSU pole
    ax2.scatter([rsu[0]], [rsu[1]], marker="^", s=140, color=COLORS["green"], edgecolor="black", zorder=6, label="Elevated RSU")

    # Draw agents + occlusion cone cast by closest heavy bus/truck
    drawn_labels = set()
    for ag in snap["agents"]:
        vis_ego = snap["ego_visible"][ag.agent_id]
        if ag.class_id in (0, 1):
            c = COLORS["red"] if not vis_ego else COLORS["purple"]
            lbl = "Ego-Occluded VRU" if (not vis_ego and "occ_vru" not in drawn_labels) else None
            if lbl:
                drawn_labels.add("occ_vru")
            ax2.scatter([ag.x], [ag.y], s=85, color=c, marker="*", edgecolor="black", zorder=6, label=lbl)
            if not vis_ego and snap["rsu_visible"][ag.agent_id]:
                ax2.plot([rsu[0], ag.x], [rsu[1], ag.y], color=COLORS["green"], linestyle="--", linewidth=1.3, alpha=0.85, zorder=3)
        else:
            fc = COLORS["orange"] if ag.class_id in (3, 4) else "#9CA3AF"
            lbl = "Heavy Occluder (Bus/Truck)" if (ag.class_id in (3, 4) and "heavy" not in drawn_labels) else None
            if lbl:
                drawn_labels.add("heavy")
            ax2.add_patch(patches.Rectangle(
                (ag.x - 0.5 * ag.length_m, ag.y - 0.5 * ag.width_m), ag.length_m, ag.width_m,
                facecolor=fc, edgecolor="black", alpha=0.9, zorder=4, label=lbl,
            ))
            # Draw ego occlusion shadow wedge behind heavy vehicles ahead of ego
            if ag.class_id in (3, 4) and ag.x > ego.x:
                hl, hw = 0.5 * ag.length_m, 0.5 * ag.width_m
                corners = [(ag.x - hl, ag.y - hw), (ag.x - hl, ag.y + hw), (ag.x + hl, ag.y - hw), (ag.x + hl, ag.y + hw)]
                angles = [np.arctan2(py - ego.y, px - ego.x) for px, py in corners]
                a_lo, a_hi = min(angles), max(angles)
                r_far = 65.0
                wedge_pts = [
                    (ag.x, ag.y),
                    (ego.x + r_far * np.cos(a_lo), ego.y + r_far * np.sin(a_lo)),
                    (ego.x + r_far * np.cos(a_hi), ego.y + r_far * np.sin(a_hi)),
                ]
                ax2.add_patch(patches.Polygon(wedge_pts, closed=True, facecolor=COLORS["red"], alpha=0.14, zorder=2))

    ax2.set_xlim(max(0.0, ego.x - 10.0), 138.0)
    ax2.set_ylim(-8.5, 7.8)
    ax2.set_xlabel("Corridor Longitudinal Coordinate $x$ (m)")
    ax2.set_ylabel("Lateral Position $y$ (m)")
    ax2.set_title(f"(b) Bird's-Eye Occlusion & RSU Visibility (t={snap['timestamp']:.1f}s)")
    ax2.legend(loc="lower left", fontsize=7.2, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig_smtr3_channel_latency_and_safety")


def _plot_fig4(sim: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    """Time-Space Trajectory Diagram showing signalized red-phase queue buildup, shockwave & Ego blind spots."""
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    cfg = sim["config"]
    timeline = sim["timeline"]

    # Highlight red signal bar along x = stop_line_x_m
    ax.plot([0.0, cfg["red_duration_s"]], [cfg["stop_line_x_m"], cfg["stop_line_x_m"]],
            color=COLORS["red"], linewidth=5.0, solid_capstyle="butt", label="Red Signal Phase (Queue Buildup)", zorder=5)
    ax.plot([cfg["red_duration_s"], cfg["duration_s"]], [cfg["stop_line_x_m"], cfg["stop_line_x_m"]],
            color=COLORS["green"], linewidth=5.0, solid_capstyle="butt", label="Green Phase (Discharge Wave)", zorder=5)

    # Plot Ego trajectory
    ts_ego = [f["timestamp"] for f in timeline]
    xs_ego = [f["ego"].x for f in timeline]
    ax.plot(ts_ego, xs_ego, color=COLORS["blue"], linewidth=2.6, label="Ego Vehicle Trajectory", zorder=4)

    # A hidden target is not necessarily received. Highlight only
    # successful, current-frame recoveries under the reported tight link.
    study = evaluate_v2i_policy(sim, "uncertainty_selective_v2i",
                                ChannelProfile(bandwidth_kbps=2.), record_recoveries=True)
    recovered = set(study["recoveries"])
    by_agent = {}
    for step, frame in enumerate(timeline):
        for ag in frame["agents"]:
            by_agent.setdefault(ag.agent_id, []).append(
                (frame["timestamp"], ag.x, ag.class_id, (step, ag.agent_id) in recovered)
            )

    labels = set()
    for pts in by_agent.values():
        vru = pts[0][2] in (0, 1)
        ts = np.array([p[0] for p in pts])
        xs = np.array([p[1] for p in pts])
        mask = np.array([p[3] for p in pts])
        if not vru:
            ax.plot(ts, xs, color="#9CA3AF", linewidth=1.2, alpha=0.75, zorder=2,
                    label="Simulated vehicle paths" if "paths" not in labels else None)
            labels.add("paths")
        if mask.any():
            label = "VRU recovered by V2I" if vru else "Vehicle recovered by V2I"
            ax.scatter(ts[mask], xs[mask], color=COLORS["red" if vru else "orange"],
                       marker="x" if vru else "o", s=34 if vru else 14, zorder=6,
                       label=label if label not in labels else None)
            labels.add(label)

    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel("Corridor Longitudinal Position $x$ (m)")
    ax.set_title("Time–Space Traffic Diagram: Queue Wave & Selective V2I Recovery (2 KB/s, 50 ms, 5% loss)")
    ax.set_xlim(0, cfg["duration_s"])
    ax.set_ylim(0, 165)
    ax.legend(loc="lower right", fontsize=8.2, ncol=2)
    fig.tight_layout()
    return _save_fig(fig, fig_dir, "fig_smtr4_spacetime_shockwave")


def run_all(output_dir: Path, *, tracks_jsonl: Path | None = None, seeds: tuple[int, ...] = (19, 31, 47, 73, 101)) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one seed and avoid repeated seeds")
    if tracks_jsonl is not None and not tracks_jsonl.is_file():
        raise FileNotFoundError(tracks_jsonl)
    _setup_style()
    output_dir = Path(output_dir).resolve()
    fig_dir = output_dir / "figures"

    exp1 = run_exp_s1_fundamental_diagram_and_perception_bias(seed=seeds[0])
    sims = [simulate_signalized_corridor(CorridorSceneConfig(seed=s)) for s in seeds]
    sim = sims[0]

    bw_by_seed = [
        run_bandwidth_sweep(s_obj, budgets_kbps=(0.5, 1.0, 2.0, 4.0, 8.0, 16.0), latency_ms=50.0, packet_drop_rate=0.05)
        for s_obj in sims
    ]
    bw_rows = _aggregate_multi_seed(bw_by_seed, ("policy", "bandwidth_budget_kbps"))

    lat_by_seed = [
        run_channel_degradation_sweep(s_obj, latencies_ms=(0.0, 50.0, 100.0, 200.0, 400.0), bandwidth_kbps=4.0)
        for s_obj in sims
    ]
    lat_rows = _aggregate_multi_seed(lat_by_seed, ("latency_ms", "compensate_latency"))

    tight_2kbps = {
        pol: next(
            r for r in bw_rows
            if r["policy"] == pol and (pol == "ego_only" or abs(r["bandwidth_budget_kbps"] - 2.0) < 1e-6)
        )
        for pol in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i")
    }

    figs = {
        "fig_smtr1_fundamental_diagram_and_bias": _plot_fig1(exp1, fig_dir),
        "fig_smtr2_v2i_bandwidth_pareto": _plot_fig2(bw_rows, fig_dir),
        "fig_smtr3_channel_latency_and_safety": _plot_fig3(lat_rows, sim, fig_dir),
        "fig_smtr4_spacetime_shockwave": _plot_fig4(sim, fig_dir),
    }

    real_tracks_traffic = None
    if tracks_jsonl is not None and tracks_jsonl.is_file():
        real_tracks_traffic = project_tracks_jsonl_to_traffic_state(tracks_jsonl)

    payload = {
        "protocol": "drivesense-its-cooperative-benchmark-v3",
        "bandwidth_unit": "decimal KB/s",
        "interval": "95% Student t half-width across seeds, null for one seed",
        "recovery_figure_seed": seeds[0],
        "seeds": list(seeds),
        "exp_s1_traffic_flow": exp1,
        "exp_s2_v2i_bandwidth_sweep": bw_rows,
        "exp_s2_tight_2kbps_detail": tight_2kbps,
        "exp_s3_channel_latency_sweep": lat_rows,
        "real_tracks_traffic_state": real_tracks_traffic,
        "figures": figs,
    }
    write_json(output_dir / "smtr_benchmark_results.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs/smart_transport")
    p.add_argument("--tracks-jsonl", type=Path, default=None, help="Optional real DriveSense-X tracks.jsonl for Edie projection")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = run_all(args.output_dir, tracks_jsonl=args.tracks_jsonl)
    print(json.dumps({
        "output_dir": str(args.output_dir.resolve()),
        "triangular_fd_capacity_vph": round(result["exp_s1_traffic_flow"]["triangular_fit"]["capacity_vph"], 1),
        "lwr_shockwave_buildup_kmh": round(result["exp_s1_traffic_flow"]["lwr_shockwave_buildup_kmh"], 2),
        "tight_2kbps_occluded_vru_recall": {
            k: round(v["occluded_vru_recall"], 4) for k, v in result["exp_s2_tight_2kbps_detail"].items()
        },
        "figures": {k: v["png"] for k, v in result["figures"].items()},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
