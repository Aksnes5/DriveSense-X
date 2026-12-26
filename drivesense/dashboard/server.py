"""Pure-stdlib HTTP server powering the DriveSense-X interactive engineering & research workbench."""

from __future__ import annotations

from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import atan2, degrees, exp, log, sqrt
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

from ..analytics import (
    process_tracks_jsonl_full_analytics,
    run_multi_tracker_corridor_comparison,
)
from ..cooperation import (
    benchmark_extrinsic_drift_recovery,
    evaluate_zero_oracle_v2i,
)
from ..forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    collision_probability_horizon,
)
from ..smart_transport import (
    ChannelProfile,
    CorridorSceneConfig,
    analyze_tracks_jsonl_its,
    benchmark_signal_control_suite,
    evaluate_v2i_policy,
    simulate_signalized_corridor,
)
from ..tracking.deadline_controller import benchmark_deadline_controllers


CALIBRATION_PAIRS = (
    ("D1 BCE Full", "e03-d1-bce-full-raw", "e03-d1-bce-full-corrected"),
    ("D1 BCE Selective", "e03-d1-bce-selective-raw", "e03-d1-bce-selective-corrected"),
    ("D1 Rank Full", "e03-d1-rank-full-raw", "e03-d1-rank-full-corrected"),
    ("D1 Rank Selective", "e03-d1-rank-selective-raw", "e03-d1-rank-selective-corrected"),
    ("V2 Win Full", "e04-v2-window-full-raw", "e04-v2-window-full-corrected"),
    ("V2 Win Selective", "e04-v2-window-selective-raw", "e04-v2-window-selective-corrected"),
)


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cov_to_ellipse(cov: np.ndarray, confidence: float = 0.90) -> dict[str, float]:
    chi2_val = -2.0 * log(1.0 - confidence)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    return {
        "rx": round(sqrt(chi2_val * float(vals[0])), 3),
        "ry": round(sqrt(chi2_val * float(vals[1])), 3),
        "angle_deg": round(degrees(atan2(float(vecs[1, 0]), float(vecs[0, 0]))), 2),
    }


def load_overview_payload(repo_root: Path, v3_handoff_dir: Path | None = None) -> dict[str, Any]:
    """Assemble real verified BDD100K, V3 (if available), ITS, and system benchmark metrics."""
    repo_root = Path(repo_root).resolve()
    p0b_dir = repo_root / "research_handoff/v2_1_phase0b_20261204"
    arms_raw = _read_json_safe(p0b_dir / "exports/ARMS_28.json") or []
    det_ap = _read_json_safe(p0b_dir / "audits/e07_bdd_det_ap.json") or {}
    e08 = _read_json_safe(p0b_dir / "audits/e08_scientific_adjudication.json") or {}
    its_res = _read_json_safe(repo_root / "docs/smart_transport/smtr_benchmark_results.json") or {}
    sys_bench = _read_json_safe(repo_root / "docs/paper/system_benchmarks_report.json") or {}

    v3_arms = []
    v3_det = None
    v3_paced = None
    if v3_handoff_dir is not None:
        v3_root = Path(v3_handoff_dir).resolve()
        v3_bs = _read_json_safe(v3_root / "baselines/v3_baselines_summary.json")
        if isinstance(v3_bs, dict):
            v3_arms = v3_bs.get("arms") or []
        v3_det = _read_json_safe(v3_root / "det_eval/yolo11m_1280_det_ap.json")
        v3_paced = _read_json_safe(v3_root / "paced/v3_paced_summary.json")

    by_id = {a["arm"]: a for a in arms_raw if isinstance(a, dict) and "arm" in a}
    cal_pairs = []
    for label, raw_id, cal_id in CALIBRATION_PAIRS:
        if raw_id in by_id and cal_id in by_id:
            cal_pairs.append({
                "label": label,
                "raw_hota": by_id[raw_id].get("HUMAN_HOTA"),
                "cal_hota": by_id[cal_id].get("HUMAN_HOTA"),
                "raw_assa": by_id[raw_id].get("HUMAN_AssA"),
                "cal_assa": by_id[cal_id].get("HUMAN_AssA"),
                "raw_crops": by_id[raw_id].get("encoded_crops"),
                "cal_crops": by_id[cal_id].get("encoded_crops"),
            })

    figures = []
    for rel_dir, group in (
        ("docs/paper/figures", "Core Perception, Forecasting & Control"),
        ("docs/smart_transport/figures", "Traffic Flow & Cooperative V2I"),
    ):
        folder = repo_root / rel_dir
        if folder.is_dir():
            for asset in sorted(list(folder.glob("*.png")) + list(folder.glob("*.gif"))):
                figures.append({
                    "group": "Live Animated Diagnostics" if asset.suffix.lower() == ".gif" else group,
                    "name": asset.stem,
                    "url": f"/figures/{rel_dir}/{asset.name}",
                })

    return {
        "phase0b_arms": arms_raw,
        "calibration_pairs": cal_pairs,
        "phase0b_det_overall": det_ap.get("overall") or {},
        "phase0b_gates": {k: v.get("verdict") for k, v in (e08.get("gates") or {}).items()},
        "v3_arms": v3_arms,
        "v3_det_overall": (v3_det or {}).get("overall"),
        "v3_paced": v3_paced,
        "system_benchmarks": sys_bench,
        "its_summary": {
            "triangular_fd": (its_res.get("exp_s1_traffic_flow") or {}).get("triangular_fit"),
            "greenshields_fd": (its_res.get("exp_s1_traffic_flow") or {}).get("greenshields_fit"),
            "lwr_shockwave_buildup_kmh": (its_res.get("exp_s1_traffic_flow") or {}).get("lwr_shockwave_buildup_kmh"),
            "perception_bias_rows": (its_res.get("exp_s1_traffic_flow") or {}).get("perception_bias_rows") or [],
            "tight_2kbps": its_res.get("exp_s2_tight_2kbps_detail") or {},
            "latency_sweep": its_res.get("exp_s3_channel_latency_sweep") or [],
        },
        "figures": figures,
    }


def run_interactive_corridor(
    *,
    policy: str = "uncertainty_selective_v2i",
    bandwidth_kbps: float = 2.0,
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
    compensate_latency: bool = True,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute live IDM corridor + oracle-ID V2I reference evaluation and return frames + KPIs."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unsupported policy: {policy!r}")
    bw = max(0.0, min(64.0, float(bandwidth_kbps)))
    lat = max(0.0, min(500.0, float(latency_ms)))
    drop = max(0.0, min(0.8, float(packet_drop_rate)))

    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=int(seed)))
    ch = ChannelProfile(
        bandwidth_kbps=bw,
        latency_ms=lat,
        packet_drop_rate=drop,
        compensate_latency=bool(compensate_latency),
    )
    eval_res = evaluate_v2i_policy(sim, policy, ch, seed=int(seed))
    ego_ref = evaluate_v2i_policy(sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=lat, packet_drop_rate=drop), seed=int(seed))["summary"]
    rand_ref = evaluate_v2i_policy(sim, "random_rsu_subset", ch, seed=int(seed))["summary"]

    frames = []
    for f in sim["timeline"]:
        ego = f["ego"]
        frames.append({
            "t": f["timestamp"],
            "signal": f["signal"],
            "ego": {"x": round(ego.x, 2), "y": round(ego.y, 2), "v": round(ego.vx, 2),
                    "length": ego.length_m, "width": ego.width_m},
            "agents": [
                {
                    "id": ag.agent_id,
                    "class_id": ag.class_id,
                    "kind": ag.kind,
                    "x": round(ag.x, 2),
                    "y": round(ag.y, 2),
                    "length": ag.length_m,
                    "width": ag.width_m,
                    "ego_vis": bool(f["ego_visible"][ag.agent_id]),
                    "rsu_vis": bool(f["rsu_visible"][ag.agent_id]),
                }
                for ag in f["agents"]
            ],
        })

    return {
        "config": sim["config"],
        "summary": eval_res["summary"],
        "ego_reference": ego_ref,
        "random_reference": rand_ref,
        "gt_edie": eval_res["gt_edie"],
        "obs_edie": eval_res["obs_edie"],
        "frames": frames,
    }


def run_interactive_cooperative(
    *,
    policy: str = "uncertainty_selective_v2i",
    bandwidth_kbps: float = 2.0,
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
    compensate_latency: bool = True,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute REAL zero-oracle CooperativeFusionTracker + paired references + live fused track ellipses."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unsupported policy: {policy!r}")
    bw = max(0.0, min(64.0, float(bandwidth_kbps)))
    lat = max(0.0, min(500.0, float(latency_ms)))
    drop = max(0.0, min(0.8, float(packet_drop_rate)))

    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=int(seed)))
    ch = ChannelProfile(
        bandwidth_kbps=bw,
        latency_ms=lat,
        packet_drop_rate=drop,
        compensate_latency=bool(compensate_latency),
    )
    res = evaluate_zero_oracle_v2i(sim, policy, ch, seed=int(seed), return_timeline=True)
    ego_ref = evaluate_zero_oracle_v2i(
        sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=lat, packet_drop_rate=drop), seed=int(seed),
    )["metrics"]
    rand_ref = evaluate_zero_oracle_v2i(sim, "random_rsu_subset", ch, seed=int(seed))["metrics"]

    # Attach 90% fusion covariance ellipse parameters + signal state to every timeline frame
    frames = []
    for sim_f, f in zip(sim["timeline"], res["timeline"]):
        ego_sim = sim_f["ego"]
        enriched_tracks = []
        for tr in f["fused_tracks"]:
            cov = np.asarray(tr["cov"], dtype=np.float64)
            ell = _cov_to_ellipse(cov, confidence=0.90)
            enriched_tracks.append({**tr, "ellipse_90": ell})
        frames.append({
            "t": f["timestamp"],
            "signal": sim_f["signal"],
            "rsu_rx_count": f["rsu_rx_count"],
            "bytes_used": f["bytes_used"],
            "ego": {
                "x": f["ego"]["x"], "y": f["ego"]["y"], "v": f["ego"]["vx"],
                "length": ego_sim.length_m, "width": ego_sim.width_m,
            },
            "agents": f["agents"],
            "fused_tracks": enriched_tracks,
        })

    return {
        "protocol": "drivesense-zero-oracle-cooperative-live-v1",
        "config": sim["config"],
        "metrics": res["metrics"],
        "ego_reference": ego_ref,
        "random_reference": rand_ref,
        "safety": res["safety"],
        "edie_bias": res["edie_bias"],
        "frames": frames,
    }


def run_interactive_controller(
    *,
    deadline_ms: float = 33.3,
    thermal_shift_ms: float = 10.5,
    hardware_per_crop_ms: float = 3.2,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute closed-loop VFF-RLS + PI adaptive deadline controller benchmark with live parameters."""
    dl = max(15.0, min(80.0, float(deadline_ms)))
    shift = max(0.0, min(25.0, float(thermal_shift_ms)))
    per_crop = max(0.8, min(10.0, float(hardware_per_crop_ms)))
    return benchmark_deadline_controllers(
        deadline_ms=dl,
        n_frames=240,
        seed=int(seed),
        hardware_fixed_ms=10.5,
        hardware_per_crop_ms=per_crop,
        thermal_shift_ms=shift,
    )


def run_interactive_forecast(
    *,
    scenario: str = "vru_crossing_conflict",
    conformal_scale: float = 1.25,
    seed: int = 19,
) -> dict[str, Any]:
    """Run live 3-mode IMM probabilistic trajectory forecast + conformal ellipses + collision risk."""
    if scenario not in ("cruising", "hard_braking", "left_turn", "vru_crossing_conflict"):
        raise ValueError(f"Unknown forecast scenario: {scenario!r}")
    rng = np.random.default_rng(int(seed))
    dt = 0.2
    hist_len, horizon = 8, 10
    total = hist_len + horizon
    ts = np.arange(total, dtype=np.float64) * dt
    pos = np.zeros((total, 2), dtype=np.float64)

    if scenario == "cruising":
        v0 = 9.5
        pos[:, 0] = v0 * ts
        pos[:, 1] = 0.0
    elif scenario == "hard_braking":
        v, dec = 10.5, -4.2
        for k in range(1, total):
            v_next = max(0.0, v + dec * dt)
            pos[k, 0] = pos[k - 1, 0] + 0.5 * (v + v_next) * dt
            v = v_next
    elif scenario == "left_turn":
        v, omega = 8.2, 0.25
        yaw = omega * ts
        for k in range(1, total):
            pos[k, 0] = pos[k - 1, 0] + v * np.cos(yaw[k - 1]) * dt
            pos[k, 1] = pos[k - 1, 1] + v * np.sin(yaw[k - 1]) * dt
    else:  # vru_crossing_conflict
        v0 = 7.5
        pos[:, 0] = v0 * ts
        pos[:, 1] = 0.0

    obs_hist = pos[:hist_len] + rng.normal(0.0, 0.16, size=(hist_len, 2))
    imm = IMMForecaster(meas_noise_std=0.22)
    fc_raw = imm.forecast(ts[:hist_len], obs_hist, horizon=horizon, dt_s=dt)
    # Horizon-progressive split-conformal scaling
    cal = ConformalHorizonCalibrator(target_coverage=0.90)
    base_scale = max(0.7, min(2.5, float(conformal_scale)))
    cal.horizon_scales = np.linspace(max(0.85, base_scale * 0.88), base_scale * 1.15, horizon)
    fc = cal.apply(fc_raw)

    # Secondary crossing VRU for collision-risk computation
    vru_pos = np.zeros((total, 2), dtype=np.float64)
    vru_pos[:, 0] = pos[hist_len - 1, 0] + 9.2
    vru_pos[:, 1] = -3.8 + 1.55 * ts
    vru_obs = vru_pos[:hist_len] + rng.normal(0.0, 0.10, size=(hist_len, 2))
    fc_vru = cal.apply(imm.forecast(ts[:hist_len], vru_obs, horizon=horizon, dt_s=dt))
    coll = collision_probability_horizon(fc, fc_vru, collision_radius_m=2.4)

    return {
        "protocol": "drivesense-imm-forecast-live-v1",
        "scenario": scenario,
        "dt_s": dt,
        "history_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in obs_hist],
        "future_gt_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in pos[hist_len:]],
        "combined_means": [[round(float(x), 3), round(float(y), 3)] for x, y in fc.combined_means],
        "ellipses_90": [_cov_to_ellipse(fc.combined_covariances[h], 0.90) for h in range(horizon)],
        "modes": [
            {
                "mode": m.mode,
                "probability": round(float(m.probability), 4),
                "means": [[round(float(x), 3), round(float(y), 3)] for x, y in m.means],
            }
            for m in fc.modes
        ],
        "vru_history_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in vru_obs],
        "vru_future_gt_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in vru_pos[hist_len:]],
        "vru_means": [[round(float(x), 3), round(float(y), 3)] for x, y in fc_vru.combined_means],
        "vru_ellipses_90": [_cov_to_ellipse(fc_vru.combined_covariances[h], 0.90) for h in range(horizon)],
        "collision_risk": coll,
    }


def run_interactive_calibration_demo(pos_weight: float = 0.061, match_threshold: float = 0.35) -> dict[str, Any]:
    """Compute exact weighted-BCE raw vs prior-shift-corrected probability curves."""
    w = max(0.005, min(1.0, float(pos_weight)))
    thr = max(0.05, min(0.95, float(match_threshold)))
    shift = log(w)
    points = []
    for k in range(-60, 61, 4):
        true_logit = k / 10.0
        p_true = 1.0 / (1.0 + exp(-true_logit))
        raw_logit = true_logit + shift
        p_raw = 1.0 / (1.0 + exp(-raw_logit))
        p_cal = 1.0 / (1.0 + exp(-(raw_logit - shift)))
        points.append({
            "true_logit": round(true_logit, 2),
            "p_true": round(p_true, 4),
            "p_raw": round(p_raw, 4),
            "p_cal": round(p_cal, 4),
        })
    return {
        "pos_weight": w,
        "logit_shift": round(shift, 4),
        "match_threshold": thr,
        "points": points,
    }


class _DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, repo_root: Path, v3_handoff_dir: Path | None, **kwargs):
        self.repo_root = Path(repo_root).resolve()
        self.v3_handoff_dir = Path(v3_handoff_dir).resolve() if v3_handoff_dir else None
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "ui.html"
                self._send_bytes(ui_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/overview":
                self._send_json(load_overview_payload(self.repo_root, self.v3_handoff_dir))
                return

            if path == "/api/corridor":
                policy = qs.get("policy", ["uncertainty_selective_v2i"])[0]
                bw = float(qs.get("bw", ["2.0"])[0])
                lat = float(qs.get("lat", ["50.0"])[0])
                drop = float(qs.get("drop", ["0.05"])[0])
                comp = qs.get("comp", ["1"])[0].lower() not in ("0", "false", "no")
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_corridor(
                    policy=policy, bandwidth_kbps=bw, latency_ms=lat,
                    packet_drop_rate=drop, compensate_latency=comp, seed=seed,
                ))
                return

            if path == "/api/cooperative":
                policy = qs.get("policy", ["uncertainty_selective_v2i"])[0]
                bw = float(qs.get("bw", ["2.0"])[0])
                lat = float(qs.get("lat", ["50.0"])[0])
                drop = float(qs.get("drop", ["0.05"])[0])
                comp = qs.get("comp", ["1"])[0].lower() not in ("0", "false", "no")
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_cooperative(
                    policy=policy, bandwidth_kbps=bw, latency_ms=lat,
                    packet_drop_rate=drop, compensate_latency=comp, seed=seed,
                ))
                return

            if path == "/api/controller":
                dl = float(qs.get("deadline_ms", ["33.3"])[0])
                shift = float(qs.get("thermal_shift_ms", ["10.5"])[0])
                per_crop = float(qs.get("per_crop_ms", ["3.2"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_controller(
                    deadline_ms=dl, thermal_shift_ms=shift, hardware_per_crop_ms=per_crop, seed=seed,
                ))
                return

            if path == "/api/forecast":
                scenario = qs.get("scenario", ["vru_crossing_conflict"])[0]
                scale = float(qs.get("scale", ["1.25"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_forecast(scenario=scenario, conformal_scale=scale, seed=seed))
                return

            if path == "/api/compare_trackers":
                seed = int(qs.get("seed", ["19"])[0])
                n_frames = max(30, min(120, int(qs.get("frames", ["70"])[0])))
                self._send_json(run_multi_tracker_corridor_comparison(n_frames=n_frames, fps=5.0, seed=seed))
                return

            if path == "/api/signal_control":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_signal_control_suite(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/self_calibration":
                dx = max(-4.0, min(4.0, float(qs.get("dx", ["1.25"])[0])))
                dy = max(-4.0, min(4.0, float(qs.get("dy", ["-0.90"])[0])))
                dyaw = max(-10.0, min(10.0, float(qs.get("dyaw", ["3.5"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_extrinsic_drift_recovery(
                    drift_dx_m=dx, drift_dy_m=dy, drift_dyaw_deg=dyaw, seed=seed,
                ))
                return

            if path == "/api/calibration":
                w = float(qs.get("pos_weight", ["0.061"])[0])
                thr = float(qs.get("threshold", ["0.35"])[0])
                self._send_json(run_interactive_calibration_demo(pos_weight=w, match_threshold=thr))
                return

            if path == "/api/tracks/analyze":
                raw_target = qs.get("path", [""])[0].strip()
                if not raw_target:
                    self._send_json({"error": "Provide ?path=/path/to/file.tracks.jsonl"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_target).expanduser().resolve()
                if not target.is_file():
                    self._send_json({"error": f"File not found: {target}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(analyze_tracks_jsonl_its(target))
                return

            if path == "/api/tracks/full_analytics":
                demo = qs.get("demo", ["0"])[0].lower() in ("1", "true", "yes")
                if demo:
                    seed = int(qs.get("seed", ["19"])[0])
                    with tempfile.TemporaryDirectory() as td:
                        tmp_jsonl = Path(td) / "demo_corridor.tracks.jsonl"
                        run_multi_tracker_corridor_comparison(n_frames=80, fps=5.0, seed=seed, export_tracks_jsonl=tmp_jsonl)
                        self._send_json(process_tracks_jsonl_full_analytics(tmp_jsonl))
                    return
                raw_target = qs.get("path", [""])[0].strip()
                if not raw_target:
                    self._send_json({"error": "Provide ?path=/path/to/file.tracks.jsonl or ?demo=1"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_target).expanduser().resolve()
                if not target.is_file():
                    self._send_json({"error": f"File not found: {target}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(process_tracks_jsonl_full_analytics(target))
                return

            if path.startswith("/figures/"):
                rel = path[len("/figures/"):]
                candidate = (self.repo_root / rel).resolve()
                allowed_roots = (
                    (self.repo_root / "docs/paper/figures").resolve(),
                    (self.repo_root / "docs/smart_transport/figures").resolve(),
                )
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() in (".png", ".gif")
                    and any(candidate.is_relative_to(r) for r in allowed_roots)
                ):
                    mime = "image/gif" if candidate.suffix.lower() == ".gif" else "image/png"
                    self._send_bytes(candidate.read_bytes(), mime)
                    return
                self._send_json({"error": "Figure not found"}, HTTPStatus.NOT_FOUND)
                return

            self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)


def create_dashboard_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    v3_handoff_dir: Path | None = None,
) -> ThreadingHTTPServer:
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    handler = partial(_DashboardHandler, repo_root=root, v3_handoff_dir=v3_handoff_dir)
    return ThreadingHTTPServer((host, int(port)), handler)


def serve_dashboard(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    v3_handoff_dir: Path | None = None,
    open_browser: bool = False,
) -> None:
    """Start the local DriveSense-X interactive workbench HTTP server."""
    server = create_dashboard_server(host=host, port=port, repo_root=repo_root, v3_handoff_dir=v3_handoff_dir)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"DriveSense-X Workbench serving at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
