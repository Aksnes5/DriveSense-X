"""Zero-OpenCV animated diagnostic GIF renderers for tracks JSONL and V2I cooperative fusion.

Built exclusively on matplotlib + Pillow so visual diagnostics run cleanly on both headless
Linux servers and lightweight Windows laptops without requiring OpenCV (cv2):
  1. ``render_tracks_bev_gif``: Dual-panel Camera-Plane + Metric BEV animation from any
     DriveSense-X ``.tracks.jsonl`` file, displaying bounding boxes, virtual sensor zones,
     smoothed trajectories, live IMM 90% uncertainty ellipses, and anomaly alerts.
  2. ``render_cooperative_v2i_gif``: Animated Zero-Oracle Cooperative V2I Fusion corridor
     showing Ego FOV, transit bus occlusion cone, RSU-0 rays, fused global IDs, and 90%
     Covariance Intersection uncertainty ellipses.
"""

from __future__ import annotations

from collections import defaultdict
import io
from math import atan2, degrees, log, sqrt
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon, Rectangle
import numpy as np
from PIL import Image

from ..cooperation import evaluate_zero_oracle_v2i
from ..track_io import read_track_records
from ..forecasting_prob import IMMForecaster
from ..smart_transport import (
    BirdEyeProjector,
    ChannelProfile,
    CorridorSceneConfig,
    simulate_signalized_corridor,
)
from .road_intelligence import (
    DEFAULT_ROAD_ZONES,
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
)


CLASS_STYLE = {
    0: ("Ped", "#10B981"),
    1: ("Rider", "#14B8A6"),
    2: ("Car", "#38BDF8"),
    3: ("Truck", "#A78BFA"),
    4: ("Bus", "#F59E0B"),
    5: ("Train", "#EC4899"),
    6: ("Moto", "#FB7185"),
    7: ("Bike", "#2DD4BF"),
}


def _ellipse_params(cov: np.ndarray, confidence: float = 0.90) -> tuple[float, float, float]:
    chi2_val = -2.0 * log(1.0 - confidence)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    w = 2.0 * sqrt(chi2_val * float(vals[0]))
    h = 2.0 * sqrt(chi2_val * float(vals[1]))
    ang = degrees(atan2(float(vecs[1, 0]), float(vecs[0, 0])))
    return w, h, ang


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return img.copy()


def render_tracks_bev_gif(
    tracks_jsonl: Path,
    output_gif: Path,
    *,
    max_frames: int = 50,
    stride: int = 1,
    fps: float = 5.0,
    projector: Any | None = None,
) -> dict[str, Any]:
    """Render a dual-panel Camera-Plane + Metric BEV + IMM Ellipse diagnostic GIF from tracks JSONL."""
    src = Path(tracks_jsonl).resolve()
    out = Path(output_gif).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    proj = projector or BirdEyeProjector()

    rows = []
    stream = read_track_records(src)
    try:
        header = next(stream, None)
        if not header or header.get("type") != "tracks":
            raise ValueError(f"Expected DriveSense-X tracks JSONL at {src}")
        for row in stream:
            rows.append(row)
    finally:
        stream.close()

    if not rows:
        raise ValueError(f"Tracks JSONL has no frames: {src}")

    smoother = GroundTrackSmoother()
    anomalies = TrafficAnomalyMonitor()
    imm = IMMForecaster(meas_noise_std=0.35)
    hist_pts: dict[int, list[tuple[float, float, float]]] = defaultdict(list)

    frames_pil: list[Image.Image] = []
    rendered = 0

    for idx, row in enumerate(rows):
        frame = row.get("frame") or {}
        seq = str(frame.get("sequence") or "seq")
        t = float(frame.get("time_seconds") or idx * 0.2)
        tracks = row.get("tracks") or []

        objs = []
        for tr in tracks:
            if "x_m" in tr and "y_m" in tr:
                pt = (float(tr["x_m"]), float(tr["y_m"]))
            else:
                pt = proj.project_bbox_footpoint(tr["bbox"])
            if pt is None:
                continue
            tid = int(tr["track_id"])
            sx, sy, svx, svy = smoother.update(tid, t, pt[0], pt[1], metric="x_m" in tr and "y_m" in tr)
            objs.append({
                "track_id": tid, "class_id": int(tr["class_id"]),
                "x_m": sx, "y_m": sy, "vx": svx, "vy": svy, "bbox": tr.get("bbox"),
                "confidence": float(tr.get("confidence", 0.9)),
            })
            hist_pts[tid].append((t, sx, sy))
            if len(hist_pts[tid]) > 14:
                hist_pts[tid] = hist_pts[tid][-14:]

        anomalies.update(seq, t, objs)

        if idx % max(1, stride) != 0 or rendered >= max_frames:
            continue
        rendered += 1

        fig, (ax_cam, ax_bev) = plt.subplots(1, 2, figsize=(11.2, 4.3), facecolor="#0B111B")
        fig.subplots_adjust(left=0.04, right=0.98, top=0.86, bottom=0.12, wspace=0.18)

        # Left Panel: Camera Image Plane
        ax_cam.set_facecolor("#0F172A")
        ax_cam.set_xlim(0, 1280)
        ax_cam.set_ylim(720, 0)
        ax_cam.axhline(360, color="#334155", linestyle="--", linewidth=0.9)
        ax_cam.text(14, 348, "Horizon", color="#64748B", fontsize=7.5)
        for tr in tracks:
            if tr["bbox"] is None:
                continue
            x1, y1, x2, y2 = tr["bbox"]
            cid = int(tr["class_id"])
            lbl, col = CLASS_STYLE.get(cid, ("Obj", "#CBD5E1"))
            rect = Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=col, facecolor="none")
            ax_cam.add_patch(rect)
            ax_cam.text(x1 + 2, max(14, y1 - 4), f"{lbl}#{tr['track_id']}", color=col, fontsize=7.5, fontweight="bold")
        ax_cam.set_title(f"Camera Image Plane (Frame {idx} · t={t:.1f}s)", color="#E2E8F0", fontsize=10, fontweight="bold")
        ax_cam.set_xlabel("u (px)", color="#94A3B8", fontsize=8.5)
        ax_cam.set_ylabel("v (px)", color="#94A3B8", fontsize=8.5)
        ax_cam.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_cam.spines.values():
            sp.set_color("#25344D")

        # Right Panel: Metric BEV + Virtual Zones + Live IMM 90% Ellipses
        ax_bev.set_facecolor("#0F172A")
        ax_bev.set_xlim(0, 62)
        ax_bev.set_ylim(-11, 11)
        for z in DEFAULT_ROAD_ZONES[:2]:
            z_rect = Rectangle(
                (z.x_min_m, z.y_min_m), z.x_max_m - z.x_min_m, z.y_max_m - z.y_min_m,
                linewidth=1.0, linestyle="--", edgecolor="#334155", facecolor="#1E293B", alpha=0.35,
            )
            ax_bev.add_patch(z_rect)
            ax_bev.text(z.x_min_m + 0.8, z.y_max_m - 1.2, z.name, color="#64748B", fontsize=7.2)

        for obj in objs:
            tid = obj["track_id"]
            _, col = CLASS_STYLE.get(obj["class_id"], ("Obj", "#CBD5E1"))
            pts = hist_pts[tid]
            if len(pts) >= 2:
                arr = np.array([[p[1], p[2]] for p in pts])
                ax_bev.plot(arr[:, 0], arr[:, 1], "-", color=col, alpha=0.55, linewidth=1.3)
            ax_bev.plot(obj["x_m"], obj["y_m"], "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=0.6)
            ax_bev.text(obj["x_m"] + 0.7, obj["y_m"] + 0.45, f"#{tid}", color=col, fontsize=7.5, fontweight="bold")
            # Live 3-mode IMM forecast + 90% ellipse once >= 5 points observed
            if len(pts) >= 5:
                ts_arr = np.array([p[0] for p in pts[-8:]], dtype=np.float64)
                xy_arr = np.array([[p[1], p[2]] for p in pts[-8:]], dtype=np.float64)
                if np.all(np.diff(ts_arr) > 1e-4):
                    fc = imm.forecast(ts_arr, xy_arr, horizon=6, dt_s=0.2)
                    ax_bev.plot(
                        np.concatenate(([obj["x_m"]], fc.combined_means[:, 0])),
                        np.concatenate(([obj["y_m"]], fc.combined_means[:, 1])),
                        ":", color=col, linewidth=1.2, alpha=0.85,
                    )
                    w_e, h_e, ang_e = _ellipse_params(fc.combined_covariances[-1], 0.90)
                    ax_bev.add_patch(Ellipse(
                        (fc.combined_means[-1, 0], fc.combined_means[-1, 1]),
                        width=min(w_e, 14.0), height=min(h_e, 10.0), angle=ang_e,
                        facecolor=col, edgecolor=col, alpha=0.14, linewidth=0.9,
                    ))

        anom_cnt = anomalies.summary()["total_anomalies"]
        ax_bev.set_title(f"Metric BEV · Range-Aware KF + IMM 90% Ellipses (Alerts: {anom_cnt})", color="#E2E8F0", fontsize=10, fontweight="bold")
        ax_bev.set_xlabel("Longitudinal x (m)", color="#94A3B8", fontsize=8.5)
        ax_bev.set_ylabel("Lateral y (m)", color="#94A3B8", fontsize=8.5)
        ax_bev.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax_bev.spines.values():
            sp.set_color("#25344D")

        fig.suptitle("DriveSense-X End-to-End Camera -> Metric BEV -> IMM Forecast Diagnostic Stream", color="#F8FAFC", fontsize=11, fontweight="bold")
        frames_pil.append(_fig_to_pil(fig))
        plt.close(fig)

    duration_ms = int(round(1000.0 / max(1.0, fps)))
    frames_pil[0].save(
        out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return {
        "output_gif": str(out),
        "frames_rendered": len(frames_pil),
        "fps": fps,
        "anomalies_total": anomalies.summary()["total_anomalies"],
    }


def render_cooperative_v2i_gif(
    output_gif: Path,
    *,
    policy: str = "uncertainty_selective_v2i",
    bandwidth_kbps: float = 2.0,
    latency_ms: float = 50.0,
    seed: int = 19,
    max_frames: int = 45,
    fps: float = 6.0,
) -> dict[str, Any]:
    """Render an animated Zero-Oracle Cooperative V2I Fusion BEV GIF with 90% CI ellipses."""
    out = Path(output_gif).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=seed))
    ch = ChannelProfile(bandwidth_kbps=bandwidth_kbps, latency_ms=latency_ms, packet_drop_rate=0.05, compensate_latency=True)
    res = evaluate_zero_oracle_v2i(sim, policy, ch, seed=seed, return_timeline=True)
    m = res["metrics"]
    cfg = sim["config"]
    rsu_pos = cfg["rsu_pos_m"]

    frames_pil: list[Image.Image] = []
    step_stride = max(1, len(res["timeline"]) // max_frames)
    for idx in range(0, len(res["timeline"]), step_stride):
        if len(frames_pil) >= max_frames:
            break
        f = res["timeline"][idx]
        sim_f = sim["timeline"][idx]
        ego = f["ego"]

        fig, ax = plt.subplots(figsize=(10.5, 3.6), facecolor="#0B111B")
        fig.subplots_adjust(left=0.05, right=0.98, top=0.82, bottom=0.16)
        ax.set_facecolor("#111827")
        ax.set_xlim(0, cfg["corridor_length_m"])
        ax.set_ylim(-11, 13)

        # Lanes & intersection stop bar
        for ly in (-3.5, 0.0, 3.5):
            ax.axhline(ly, color="#334155", linestyle="--", linewidth=0.9)
        stop_x = float(cfg["stop_line_x_m"])
        ax.axvline(stop_x, color="#CBD5E1", linewidth=2.0, alpha=0.8)
        sig_col = "#EF4444" if sim_f["signal"] == "RED" else "#10B981"
        ax.plot(stop_x, 11.4, "o", color=sig_col, markersize=9)
        ax.text(stop_x + 2.2, 10.9, f"SIGNAL: {sim_f['signal']}", color="#E2E8F0", fontsize=8, fontweight="bold")

        # RSU pole
        ax.plot(rsu_pos[0], rsu_pos[1], "^", color="#38BDF8", markersize=10, markeredgecolor="white")
        ax.text(rsu_pos[0] - 5.0, rsu_pos[1] + 1.1, "RSU-0", color="#38BDF8", fontsize=8, fontweight="bold")

        # Bus occlusion cone
        for ag in f["agents"]:
            if ag["kind"] == "bus" and ag["x"] > ego["x"] + 2.0:
                dx = ag["x"] - ego["x"]
                bh = ag["width_m"] * 0.55
                s_top = (ag["y"] + bh - ego["y"]) / dx
                s_bot = (ag["y"] - bh - ego["y"]) / dx
                far_x = min(float(cfg["corridor_length_m"]), ego["x"] + 60.0)
                poly = Polygon(
                    [(ag["x"], ag["y"] + bh), (far_x, ego["y"] + s_top * (far_x - ego["x"])),
                     (far_x, ego["y"] + s_bot * (far_x - ego["x"])), (ag["x"], ag["y"] - bh)],
                    closed=True, facecolor="#EF4444", edgecolor="none", alpha=0.14,
                )
                ax.add_patch(poly)

        # Ground-truth vehicles & VRUs + RSU rays
        for ag in f["agents"]:
            if not ag["ego_visible"] and ag["perceived"]:
                ax.plot([rsu_pos[0], ag["x"]], [rsu_pos[1], ag["y"]], ":", color="#38BDF8", alpha=0.55, linewidth=1.1)
            if ag["class_id"] in (0, 1):
                c_vru = "#10B981" if ag["perceived"] else "#EF4444"
                ax.plot(ag["x"], ag["y"], "o", color=c_vru, markersize=6, markeredgecolor="white", markeredgewidth=0.7)
            else:
                c_veh = "#F59E0B" if ag["kind"] == "bus" else "#64748B"
                ax.add_patch(Rectangle(
                    (ag["x"] - ag["length_m"] / 2, ag["y"] - ag["width_m"] / 2),
                    ag["length_m"], ag["width_m"], facecolor=c_veh, edgecolor="#CBD5E1", linewidth=0.6, alpha=0.85,
                ))

        # Fused global tracks + 90% CI ellipses
        for tr in f["fused_tracks"]:
            fused = len(tr["sources"]) >= 2
            only_rsu = len(tr["sources"]) == 1 and tr["sources"][0] != "ego"
            col = "#38BDF8" if fused else ("#A78BFA" if only_rsu else "#22C55E")
            w_e, h_e, ang_e = _ellipse_params(np.asarray(tr["cov"], dtype=np.float64), 0.90)
            ax.add_patch(Ellipse(
                (tr["x"], tr["y"]), width=max(1.2, w_e), height=max(1.0, h_e), angle=ang_e,
                facecolor=col, edgecolor=col, alpha=0.18, linewidth=1.1,
            ))
            ax.text(tr["x"] + 1.0, tr["y"] + 0.9, f"G#{tr['global_id']}", color=col, fontsize=7.0, fontweight="bold")

        # Ego vehicle
        ax.add_patch(Rectangle((ego["x"] - 2.3, ego["y"] - 0.95), 4.6, 1.9, facecolor="#38BDF8", edgecolor="white", linewidth=1.2))
        ax.text(ego["x"] - 2.0, ego["y"] + 1.4, "EGO", color="white", fontsize=7.5, fontweight="bold")

        ax.set_xlabel("Corridor Position x (m)", color="#94A3B8", fontsize=8.5)
        ax.set_ylabel("Lateral y (m)", color="#94A3B8", fontsize=8.5)
        ax.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color("#25344D")
        ax.set_title(
            f"Zero-Oracle Cooperative V2I Fusion ({policy} @ {bandwidth_kbps:.1f} KB/s) | "
            f"t={f['timestamp']:.1f}s | MOTA={m['mota']:.3f} | Occ-VRU Rec={m['occluded_vru_recall']*100:.1f}% | IDSW={m['id_switches']}",
            color="#F8FAFC", fontsize=9.6, fontweight="bold",
        )
        frames_pil.append(_fig_to_pil(fig))
        plt.close(fig)

    duration_ms = int(round(1000.0 / max(1.0, fps)))
    frames_pil[0].save(
        out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return {
        "output_gif": str(out),
        "frames_rendered": len(frames_pil),
        "metrics": m,
    }
