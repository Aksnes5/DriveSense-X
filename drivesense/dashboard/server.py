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
    StreamingRoadEngine,
    format_sse_event,
    process_tracks_jsonl_full_analytics,
    run_multi_tracker_corridor_comparison,
)
from ..cooperation import (
    benchmark_extrinsic_drift_recovery,
    benchmark_tracklet_stitching,
    benchmark_v2x_congestion_and_aoi,
    evaluate_zero_oracle_v2i,
)
from ..deployment_profiler import (
    HARDWARE_PROFILES,
    benchmark_edge_hardware_matrix,
    optimize_edge_deployment,
)
from ..forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    collision_probability_horizon,
)
from ..planning import (
    LatticeTrajectorySelector,
    audit_rss_safety_envelope,
    benchmark_cbf_glosa_planning,
    compute_probabilistic_risk_field,
)
from ..smart_transport import (
    ChannelProfile,
    CorridorSceneConfig,
    analyze_tracks_jsonl_its,
    benchmark_arterial_coordination,
    benchmark_ctm_enkf_incident_assimilation,
    benchmark_signal_control_suite,
    evaluate_v2i_policy,
    simulate_signalized_corridor,
)
from ..storage import TelemetryStore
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


def run_interactive_risk_field(
    *,
    ego_v: float = 11.0,
    vru_y: float = 3.0,
    vru_vy: float = -1.45,
    lead_x: float = 28.0,
    seed: int = 19,
) -> dict[str, Any]:
    """Build a live multi-agent IMM 3D risk field, run Lattice planner & Mobileye RSS audit."""
    ev = max(2.0, min(22.0, float(ego_v)))
    vy0 = max(-6.0, min(6.0, float(vru_y)))
    vvy = max(-2.5, min(2.5, float(vru_vy)))
    lx = max(12.0, min(42.0, float(lead_x)))

    dt = 0.2
    hist_n = 6
    horizon = 8
    ts = np.arange(hist_n, dtype=np.float64) * dt
    imm = IMMForecaster(meas_noise_std=0.18)

    # Agent 1: Crossing pedestrian stepping into ego path around x = 14.5 m
    vru_hist = np.column_stack((
        np.full(hist_n, 14.5) - 0.1 * (hist_n - 1 - np.arange(hist_n)) * dt,
        vy0 - vvy * (hist_n - 1 - np.arange(hist_n)) * dt,
    ))
    fc_vru = imm.forecast(ts, vru_hist, horizon=horizon, dt_s=dt)

    # Agent 2: Slower lead vehicle ahead in ego lane (y = 0.2 m)
    lead_vx = 5.5
    lead_hist = np.column_stack((
        lx - lead_vx * (hist_n - 1 - np.arange(hist_n)) * dt,
        np.full(hist_n, 0.2),
    ))
    fc_lead = imm.forecast(ts, lead_hist, horizon=horizon, dt_s=dt)

    # Agent 3: Oncoming adjacent-lane vehicle (y = +3.5 m)
    onc_hist = np.column_stack((
        34.0 + 7.0 * (hist_n - 1 - np.arange(hist_n)) * dt,
        np.full(hist_n, 3.5),
    ))
    fc_onc = imm.forecast(ts, onc_hist, horizon=horizon, dt_s=dt)

    forecasts = [fc_vru, fc_lead, fc_onc]
    classes = [0, 2, 2]

    rf = compute_probabilistic_risk_field(
        forecasts, classes, x_bounds=(0.0, 42.0), y_bounds=(-6.0, 6.0), nx=42, ny=18
    )
    rf_json = {k: v for k, v in rf.items() if k != "risk_tensor"}

    selector = LatticeTrajectorySelector()
    plan = selector.select_maneuver(
        ego_x=0.0, ego_y=0.0, ego_v=ev,
        forecasts=forecasts, agent_classes=classes, horizon=horizon, dt_s=dt,
    )

    rss = audit_rss_safety_envelope(
        0.0, 0.0, ev, 0.0,
        [
            {"track_id": 1, "class_id": 0, "x_m": 14.5, "y_m": vy0, "vx_mps": 0.1, "vy_mps": vvy, "half_length_m": 0.45, "half_width_m": 0.45},
            {"track_id": 2, "class_id": 2, "x_m": lx, "y_m": 0.2, "vx_mps": lead_vx, "vy_mps": 0.0, "half_length_m": 2.2, "half_width_m": 0.9},
            {"track_id": 3, "class_id": 2, "x_m": 34.0, "y_m": 3.5, "vx_mps": -7.0, "vy_mps": 0.0, "half_length_m": 2.2, "half_width_m": 0.9},
        ],
    )
    return {
        "protocol": "drivesense-risk-field-lattice-live-v1",
        "ego": {"x_m": 0.0, "y_m": 0.0, "v_mps": ev},
        "agents": [
            {"id": 1, "kind": "vru", "x_m": 14.5, "y_m": round(vy0, 2), "vx_mps": 0.1, "vy_mps": round(vvy, 2)},
            {"id": 2, "kind": "vehicle", "x_m": round(lx, 2), "y_m": 0.2, "vx_mps": lead_vx, "vy_mps": 0.0},
            {"id": 3, "kind": "vehicle", "x_m": 34.0, "y_m": 3.5, "vx_mps": -7.0, "vy_mps": 0.0},
        ],
        "risk_field": rf_json,
        "lattice_plan": plan,
        "rss_audit": rss,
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

            if path == "/api/ctm_enkf":
                inc_cell = max(6, min(20, int(qs.get("incident_cell", ["16"])[0])))
                cap_fac = max(0.10, min(0.75, float(qs.get("cap_factor", ["0.28"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ctm_enkf_incident_assimilation(
                    incident_cell=inc_cell, incident_capacity_factor=cap_fac, seeds=(seed, seed + 12),
                ))
                return

            if path == "/api/cbf_glosa":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_cbf_glosa_planning(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/arterial":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_arterial_coordination(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/v2x_aoi":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_v2x_congestion_and_aoi(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/stitch_demo":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_tracklet_stitching(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/risk_field":
                ev = float(qs.get("ego_v", ["11.0"])[0])
                vy = float(qs.get("vru_y", ["3.0"])[0])
                vvy = float(qs.get("vru_vy", ["-1.45"])[0])
                lx = float(qs.get("lead_x", ["28.0"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_risk_field(
                    ego_v=ev, vru_y=vy, vru_vy=vvy, lead_x=lx, seed=seed,
                ))
                return

            if path == "/api/stream/corridor":
                import time

                n_frames = max(5, min(60, int(qs.get("n", ["24"])[0])))
                delay_ms = max(0, min(250, int(qs.get("delay_ms", ["35"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                sim = simulate_signalized_corridor(CorridorSceneConfig(seed=seed))
                eng = StreamingRoadEngine(window_s=8.0)

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                for idx, f in enumerate(sim["timeline"][:n_frames]):
                    ego = f["ego"]
                    rec = {
                        "sequence": f"sse_corridor_s{seed}",
                        "frame_index": idx,
                        "timestamp": f["timestamp"],
                        "ego_state": {"x_m": ego.x, "y_m": ego.y, "vx_mps": ego.vx, "vy_mps": 0.0},
                        "tracks": [
                            {
                                "track_id": ag.agent_id,
                                "class_id": ag.class_id,
                                "x_m": ag.x,
                                "y_m": ag.y,
                            }
                            for ag in f["agents"]
                        ],
                    }
                    ev = eng.ingest_frame(rec)
                    ev["signal"] = f["signal"]
                    chunk = format_sse_event(ev, event_name="telemetry", event_id=ev["event_seq"]).encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if delay_ms > 0:
                        time.sleep(delay_ms / 1000.0)
                done_chunk = format_sse_event(
                    {"status": "complete", "frames_streamed": min(n_frames, len(sim["timeline"]))},
                    event_name="done",
                ).encode("utf-8")
                self.wfile.write(done_chunk)
                self.wfile.flush()
                return

            if path == "/api/edge_optimize":
                hw = qs.get("hardware", ["jetson_agx_orin"])[0]
                if hw not in HARDWARE_PROFILES:
                    raise ValueError(f"Unknown hardware: {hw!r}")
                fps = max(5.0, min(120.0, float(qs.get("fps", ["30"])[0])))
                objs = max(1, min(60, int(qs.get("objects", ["12"])[0])))
                opt = optimize_edge_deployment(hw, target_fps=fps, avg_scene_objects=objs)
                opt["matrix"] = benchmark_edge_hardware_matrix()["yolo11m_960_fp16_matrix"]
                self._send_json(opt)
                return

            if path == "/api/telemetry/heatmap":
                seed = int(qs.get("seed", ["19"])[0])
                class_group = qs.get("class_group", ["all"])[0]
                severity = qs.get("severity", [""])[0].strip() or None
                with tempfile.TemporaryDirectory() as td:
                    tmp_dir = Path(td)
                    jsonl = tmp_dir / "corridor.tracks.jsonl"
                    run_multi_tracker_corridor_comparison(n_frames=75, fps=5.0, seed=seed, export_tracks_jsonl=jsonl)
                    with TelemetryStore(tmp_dir / "telemetry.db") as store:
                        ing = store.ingest_tracks_jsonl(jsonl, run_label=f"corridor_seed_{seed}")
                        rid = int(ing["run_id"])
                        hm = store.query_spatial_heatmap(rid, nx=24, ny=10, class_group=class_group)
                        anoms = store.query_anomalies(rid, severity=severity, limit=40)
                        runs = store.compare_runs([rid])
                        self._send_json({
                            "protocol": "drivesense-sqlite-telemetry-live-v1",
                            "ingest": ing,
                            "run": runs[0] if runs else None,
                            "heatmap": hm,
                            "anomalies": anoms,
                        })
                return

            if path == "/api/calibration":
                w = float(qs.get("pos_weight", ["0.061"])[0])
                thr = float(qs.get("threshold", ["0.35"])[0])
                self._send_json(run_interactive_calibration_demo(pos_weight=w, match_threshold=thr))
                return

            # --- Tab 8: SLAM, Nonlinear Fusion, Online ACI & Formal Verification APIs ---
            if path == "/api/factor_graph":
                from ..cooperation import benchmark_multi_rsu_factor_graph_calibration

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_multi_rsu_factor_graph_calibration(seeds=(seed, seed + 12)))
                return

            if path == "/api/v2x_codec":
                from ..cooperation import benchmark_v2x_wire_codecs

                self._send_json(benchmark_v2x_wire_codecs())
                return

            if path == "/api/jpda":
                from ..tracking import benchmark_jpda_vs_gnn_clutter

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_jpda_vs_gnn_clutter(seeds=(seed, seed + 12)))
                return

            if path == "/api/aci_shift":
                from ..uncertainty import benchmark_nonstationary_conformal_shift

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_nonstationary_conformal_shift(seeds=(seed, seed + 12)))
                return

            if path == "/api/stl_verify":
                from ..planning import verify_planner_traces_stl

                seed = int(qs.get("seed", ["19"])[0])
                cbf = benchmark_cbf_glosa_planning(seeds=(seed,))
                self._send_json(verify_planner_traces_stl(cbf["representative_traces"]))
                return

            if path == "/api/bicycle_nmpc":
                from ..planning import benchmark_bicycle_nmpc_2d_avoidance

                self._send_json(benchmark_bicycle_nmpc_2d_avoidance())
                return

            if path == "/api/intersection_game":
                from ..planning import benchmark_unsignalized_intersection_game

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_unsignalized_intersection_game(seeds=(seed, seed + 12)))
                return

            if path == "/api/sensor_fusion":
                from ..cooperation import benchmark_heterogeneous_oosm_fusion

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_heterogeneous_oosm_fusion(seeds=(seed, seed + 12)))
                return

            if path == "/api/ood_fault":
                from ..uncertainty import benchmark_sensor_fault_quarantine

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_sensor_fault_quarantine(seeds=(seed, seed + 12)))
                return

            if path == "/api/ukf_pf":
                from ..cooperation import benchmark_ukf_and_pf_nonlinear_multimodal

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ukf_and_pf_nonlinear_multimodal(seeds=(seed, seed + 12)))
                return

            if path == "/api/triangulation":
                from ..cooperation import benchmark_multiview_3d_on_sloped_corridor

                seed = int(qs.get("seed", ["19"])[0])
                grade = max(0.0, min(12.0, float(qs.get("grade", ["6.0"])[0])))
                self._send_json(benchmark_multiview_3d_on_sloped_corridor(seeds=(seed, seed + 12), road_grade_pct=grade))
                return

            if path == "/api/occupancy_grid":
                from ..cooperation import benchmark_v2i_occupancy_grid_fusion

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_v2i_occupancy_grid_fusion(seeds=(seed,)))
                return

            if path == "/api/sotif_falsify":
                from ..planning import run_sotif_stl_falsification

                seed = int(qs.get("seed", ["19"])[0])
                n_lhs = max(4, min(32, int(qs.get("samples", ["16"])[0])))
                n_evo = max(1, min(12, int(qs.get("evo", ["4"])[0])))
                grid_n = max(2, min(6, int(qs.get("grid", ["4"])[0])))
                self._send_json(run_sotif_stl_falsification(n_lhs_samples=n_lhs, n_evo_refine=n_evo, odd_grid_size=grid_n, seed=seed))
                return

            if path == "/api/hybrid_astar":
                from ..planning import benchmark_hybrid_astar_curbside_dropoff

                self._send_json(benchmark_hybrid_astar_curbside_dropoff())
                return

            if path == "/api/digital_twin":
                from ..analytics import run_unified_digital_twin_pipeline

                seed = int(qs.get("seed", ["19"])[0])
                steps = max(40, min(140, int(qs.get("steps", ["95"])[0])))
                self._send_json(run_unified_digital_twin_pipeline(seed=seed, n_steps=steps))
                return

            # --- Tab 9: City-Scale Smart Mobility & Networked ITS Lab APIs ---
            if path == "/api/arz_pde":
                from ..smart_transport import benchmark_arz_vs_ctm_hysteresis

                self._send_json(benchmark_arz_vs_ctm_hysteresis())
                return

            if path == "/api/cacc_stability":
                from ..smart_transport import benchmark_cacc_string_stability

                self._send_json(benchmark_cacc_string_stability())
                return

            if path == "/api/mobil_bottleneck":
                from ..smart_transport import benchmark_multilane_mobil_bottleneck

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_multilane_mobil_bottleneck(seeds=(seed,), duration_s=120.0))
                return

            if path == "/api/wardrop":
                from ..smart_transport import benchmark_wardrop_network_assignment

                self._send_json(benchmark_wardrop_network_assignment())
                return

            if path == "/api/rsu_placement":
                from ..smart_transport import optimize_rsu_placement_submodular

                budget = max(1, min(10, int(qs.get("budget", ["5"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(optimize_rsu_placement_submodular(budget_k=budget, seed=seed))
                return

            if path == "/api/tsp_signal":
                from ..smart_transport import benchmark_transit_signal_priority

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_transit_signal_priority(seeds=(seed, seed + 12)))
                return

            if path == "/api/st_dgcn":
                from ..smart_transport import benchmark_st_dgcn_network_forecasting

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_st_dgcn_network_forecasting(seeds=(seed,)))
                return

            if path == "/api/rl_signal":
                from ..smart_transport import benchmark_shielded_rl_signal_control

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_shielded_rl_signal_control(train_episodes=90, eval_seeds=(seed, seed + 12)))
                return

            if path == "/api/emissions_ev":
                from ..smart_transport import benchmark_eco_planning_emissions_and_ev

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_eco_planning_emissions_and_ev(seed=seed))
                return

            if path == "/api/amod_dispatch":
                from ..smart_transport import benchmark_amod_fleet_dispatch

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_amod_fleet_dispatch(seeds=(seed, seed + 12)))
                return

            if path == "/api/hmm_mapmatch":
                from ..cooperation import benchmark_hmm_map_matching

                seed = int(qs.get("seed", ["19"])[0])
                sigma = max(2.0, min(25.0, float(qs.get("sigma", ["10.5"])[0])))
                self._send_json(benchmark_hmm_map_matching(seeds=(seed, seed + 12), gps_sigma_m=sigma))
                return

            if path == "/api/aim_reservation":
                from ..planning import AIMConfig, benchmark_cooperative_aim_cbs

                seed = int(qs.get("seed", ["19"])[0])
                dem = max(0.08, min(0.32, float(qs.get("demand_vps", ["0.20"])[0])))
                self._send_json(benchmark_cooperative_aim_cbs(seeds=(seed, seed + 12), cfg=AIMConfig(arrival_rate_vps_per_approach=dem)))
                return

            if path == "/api/od_estimation":
                from ..smart_transport import benchmark_dynamic_od_estimation

                seed = int(qs.get("seed", ["19"])[0])
                cov = max(0.25, min(0.95, float(qs.get("coverage", ["0.58"])[0])))
                self._send_json(benchmark_dynamic_od_estimation(seeds=(seed, seed + 12), sensor_coverage_frac=cov))
                return

            if path == "/api/lidar_icp":
                from ..cooperation import benchmark_lidar_bev_icp_odometry

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_lidar_bev_icp_odometry(seeds=(seed, seed + 12)))
                return

            if path == "/api/ev_charging":
                from ..smart_transport import benchmark_ev_charging_and_routing

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ev_charging_and_routing(seeds=(seed, seed + 12)))
                return

            if path == "/api/frenet_lattice":
                from ..planning import benchmark_frenet_optimal_lattice_curved_road

                self._send_json(benchmark_frenet_optimal_lattice_curved_road())
                return

            if path == "/api/calibration_crc":
                from ..uncertainty import benchmark_calibration_and_crc

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_calibration_and_crc(seeds=(seed, seed + 12)))
                return

            if path == "/api/incident_aid":
                from ..smart_transport import benchmark_traffic_incident_detection

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_traffic_incident_detection(seed=seed))
                return

            if path == "/api/gm_phd":
                from ..tracking import benchmark_gm_phd_rfs_tracking

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_gm_phd_rfs_tracking(seeds=(seed, seed + 12)))
                return

            if path == "/api/mfd_perimeter":
                from ..smart_transport import benchmark_mfd_perimeter_control

                self._send_json(benchmark_mfd_perimeter_control())
                return

            if path == "/api/federated_rsu":
                from ..cooperation import benchmark_federated_rsu_learning

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_federated_rsu_learning(seeds=(seed, seed + 12)))
                return

            if path == "/api/pose_slam":
                from ..cooperation import benchmark_pose_graph_slam_loop_closure

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_pose_graph_slam_loop_closure(seeds=(seed, seed + 12)))
                return

            if path == "/api/pomdp_crosswalk":
                from ..planning import benchmark_pomdp_occluded_crosswalk

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_pomdp_occluded_crosswalk(n_episodes=40, seed=seed))
                return

            if path == "/api/multimodal_maas":
                from ..smart_transport import benchmark_multimodal_maas_policies

                self._send_json(benchmark_multimodal_maas_policies())
                return

            # --- Tab 10: Real-Time Systems, Security, Distributed Fusion, Risk-Sensitive Control & Freeway ITS ---
            if path == "/api/async_pipeline":
                from ..runtime_async_pipeline import benchmark_async_realtime_pipeline

                seed = int(qs.get("seed", ["19"])[0])
                n_frames = max(20, min(60, int(qs.get("frames", ["36"])[0])))
                self._send_json(benchmark_async_realtime_pipeline(seed=seed, n_frames=n_frames))
                return

            if path == "/api/v2x_security":
                from ..cooperation import benchmark_v2x_security_and_mbd

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_v2x_security_and_mbd(n_steps=70, seed=seed))
                return

            if path == "/api/queueing_cav":
                from ..smart_transport import benchmark_stochastic_queueing_and_cav_variance

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_stochastic_queueing_and_cav_variance(seed=seed))
                return

            if path == "/api/ilqr_feedback":
                from ..planning import benchmark_ilqr_closed_loop_disturbance

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ilqr_closed_loop_disturbance(seeds=(seed, seed + 12)))
                return

            if path == "/api/consensus_ci":
                from ..cooperation import benchmark_distributed_consensus_ci

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_distributed_consensus_ci(seeds=(seed, seed + 12)))
                return

            if path == "/api/cvar_mpc":
                from ..planning import benchmark_cvar_risk_sensitive_mpc

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_cvar_risk_sensitive_mpc(n_episodes=42, seed=seed))
                return

            if path == "/api/curbside_vcg":
                from ..smart_transport import benchmark_curbside_vcg_allocation

                seed = int(qs.get("seed", ["19"])[0])
                bays = max(2, min(8, int(qs.get("bays", ["5"])[0])))
                self._send_json(benchmark_curbside_vcg_allocation(n_epochs=16, n_bays=bays, seed=seed))
                return

            if path == "/api/mot_cascade":
                from ..tracking import benchmark_bytetrack_uncertainty_cascade

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_bytetrack_uncertainty_cascade(n_frames=70, n_targets=10, seed=seed))
                return

            if path == "/api/edge_quant_roofline":
                from ..analytics import benchmark_edge_quantization_and_roofline

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_edge_quantization_and_roofline(seed=seed))
                return

            if path == "/api/nsga2_pareto":
                from ..smart_transport import benchmark_nsga2_corridor_pareto

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_nsga2_corridor_pareto(seed=seed))
                return

            if path == "/api/nash_merge":
                from ..planning import benchmark_nash_ibr_highway_merge

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_nash_ibr_highway_merge(seed=seed))
                return

            if path == "/api/mono_bev_cov":
                from ..cooperation import benchmark_monocular_bev_depth_uncertainty

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_monocular_bev_depth_uncertainty(n_trials_per_range=60, seed=seed))
                return

            if path == "/api/ramp_metering":
                from ..smart_transport import benchmark_alinea_hero_ramp_metering

                self._send_json(benchmark_alinea_hero_ramp_metering())
                return

            if path == "/api/ekf_slam":
                from ..cooperation import benchmark_ekf_slam_2d_landmarks

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ekf_slam_2d_landmarks(seeds=(seed, seed + 12)))
                return

            if path == "/api/hot_tolling":
                from ..smart_transport import benchmark_dynamic_hot_toll_pricing

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_dynamic_hot_toll_pricing(seed=seed))
                return

            if path == "/api/mcts_left_turn":
                from ..planning import benchmark_mcts_unprotected_left_turn

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_mcts_unprotected_left_turn(n_episodes=30, seed=seed))
                return

            if path == "/api/vio_esekf":
                from ..cooperation import benchmark_vio_esekf_tunnel_localization

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_vio_esekf_tunnel_localization(seeds=(seed, seed + 12)))
                return

            if path == "/api/cbf_qp_platoon":
                from ..planning import benchmark_cbf_qp_platoon_safety

                self._send_json(benchmark_cbf_qp_platoon_safety())
                return

            if path == "/api/emergency_evp":
                from ..smart_transport import benchmark_emergency_evp_corridor

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_emergency_evp_corridor(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/mppi_chicane":
                from ..planning import benchmark_mppi_urban_chicane

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_mppi_urban_chicane(seeds=(seed, seed + 12)))
                return

            if path == "/api/adwin_drift":
                from ..uncertainty import benchmark_online_drift_adwin

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_online_drift_adwin(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/micromobility_lp":
                from ..smart_transport import benchmark_micromobility_lp_rebalancing

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_micromobility_lp_rebalancing(seeds=(seed, seed + 12, seed + 28)))
                return

            # --- Tab 11: Unified Closed-Loop Co-Sim, SciML, Transit OR, Offline RL, Causal & Formal Verification ---
            if path == "/api/closed_loop_cosim":
                from ..simulation import benchmark_closed_loop_full_stack

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_closed_loop_full_stack(seeds=(seed, seed + 12)))
                return

            if path == "/api/social_transformer":
                from ..learning import benchmark_social_attention_transformer

                seed = int(qs.get("seed", ["17"])[0])
                self._send_json(benchmark_social_attention_transformer(seed=seed))
                return

            if path == "/api/pinn_lwr":
                from ..learning import benchmark_pinn_lwr_reconstruction

                seed = int(qs.get("seed", ["23"])[0])
                self._send_json(benchmark_pinn_lwr_reconstruction(seed=seed))
                return

            if path == "/api/linucb_bandit":
                from ..learning import benchmark_contextual_bandit_scheduling

                seed = int(qs.get("seed", ["13"])[0])
                self._send_json(benchmark_contextual_bandit_scheduling(seeds=(seed, seed + 16, seed + 34)))
                return

            if path == "/api/bus_bunching":
                from ..smart_transport import benchmark_bus_bunching_control

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_bus_bunching_control(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/vrptw_logistics":
                from ..smart_transport import benchmark_vrptw_logistics

                seed = int(qs.get("seed", ["17"])[0])
                self._send_json(benchmark_vrptw_logistics(seeds=(seed, seed + 12, seed + 26)))
                return

            if path == "/api/vsl_shockwave":
                from ..smart_transport import benchmark_vsl_shockwave_control

                self._send_json(benchmark_vsl_shockwave_control())
                return

            if path == "/api/sparse_ogm":
                from ..cooperation import benchmark_cooperative_occupancy_grid

                seed = int(qs.get("seed", ["11"])[0])
                self._send_json(benchmark_cooperative_occupancy_grid(seeds=(seed, seed + 12, seed + 26)))
                return

            if path == "/api/offline_cql":
                from ..learning import benchmark_offline_rl_cql

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(benchmark_offline_rl_cql(seeds=(seed, seed + 65, seed + 169)))
                return

            if path == "/api/causal_aipw":
                from ..analytics import benchmark_causal_its_evaluation

                seed = int(qs.get("seed", ["23"])[0])
                self._send_json(benchmark_causal_its_evaluation(seeds=(seed, seed + 18, seed + 36)))
                return

            if path == "/api/zonotope_frs":
                from ..planning import benchmark_zonotope_reachability_shield

                seed = int(qs.get("seed", ["29"])[0])
                self._send_json(benchmark_zonotope_reachability_shield(n_scenes=30, seed=seed))
                return

            if path == "/api/otel_resilience":
                from ..analytics import benchmark_systems_resilience_and_tracing

                self._send_json(benchmark_systems_resilience_and_tracing())
                return

            if path == "/api/eco_glosa_dp":
                from ..smart_transport import benchmark_eco_driving_glosa_dp

                self._send_json(benchmark_eco_driving_glosa_dp())
                return

            if path == "/api/schur_ba":
                from ..cooperation import benchmark_schur_bundle_adjustment

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_schur_bundle_adjustment(seeds=(seed, seed + 12)))
                return

            if path == "/api/diffusion_ddim":
                from ..learning import benchmark_diffusion_trajectory_planner

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_diffusion_trajectory_planner(seed=seed))
                return

            if path == "/api/wasserstein_dro":
                from ..smart_transport import benchmark_wasserstein_dro_signal

                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_wasserstein_dro_signal(seeds=(seed, seed + 12, seed + 28)))
                return

            # --- Pillars AA, AB, AD, AE: 3D LiDAR, MARL QMIX, Informed RRT*, PBFT, RTOS-PIP, RTV-ILP, HJI PDE, ST-GAT, MPEC, LiDAR-Cam SE3, Neural ODE, EV V2G ---
            if path == "/api/lidar_3d_detect":
                from ..cooperation import run_lidar_3d_detection_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                frames = max(2, min(12, int(qs.get("frames", ["5"])[0])))
                self._send_json(run_lidar_3d_detection_benchmark(n_frames=frames, seed=seed))
                return

            if path == "/api/marl_qmix":
                from ..smart_transport import run_marl_qmix_corridor_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                eps = max(30, min(120, int(qs.get("episodes", ["65"])[0])))
                self._send_json(run_marl_qmix_corridor_benchmark(n_train_episodes=eps, n_eval_seeds=6, seed=seed))
                return

            if path == "/api/informed_rrt_star":
                from ..planning import run_kinodynamic_rrt_star_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(12, int(qs.get("n_seeds", ["5"])[0])))
                iters = max(250, min(900, int(qs.get("iters", ["550"])[0])))
                self._send_json(run_kinodynamic_rrt_star_benchmark(n_seeds=n_seeds, max_iters=iters, seed=seed))
                return

            if path == "/api/pbft_consensus":
                from ..cooperation import run_bft_rsu_consensus_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_cmd = max(4, min(24, int(qs.get("commands", ["12"])[0])))
                self._send_json(run_bft_rsu_consensus_benchmark(n_commands=n_cmd, seed=seed))
                return

            if path == "/api/rtos_pip":
                from ..runtime_rtos_scheduler import run_rtos_pip_scheduler_benchmark

                horizon = max(200, min(1200, int(qs.get("horizon_ms", ["600"])[0])))
                self._send_json(run_rtos_pip_scheduler_benchmark(horizon_ms=horizon))
                return

            if path == "/api/ridesharing_rtv":
                from ..smart_transport import run_ridesharing_rtv_ilp_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_inst = max(2, min(12, int(qs.get("instances", ["6"])[0])))
                self._send_json(run_ridesharing_rtv_ilp_benchmark(n_instances=n_inst, seed=seed))
                return

            if path == "/api/hji_game":
                from ..planning import run_hji_reachability_game_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_hji_reachability_game_benchmark(seed=seed))
                return

            if path == "/api/st_gat":
                from ..learning import run_st_gat_traffic_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                epochs = max(40, min(150, int(qs.get("epochs", ["105"])[0])))
                self._send_json(run_st_gat_traffic_benchmark(n_samples=420, epochs=epochs, seed=seed))
                return

            if path == "/api/bilevel_mpec":
                from ..smart_transport import run_bilevel_congestion_pricing_benchmark

                self._send_json(run_bilevel_congestion_pricing_benchmark())
                return

            if path == "/api/lidar_cam_calib":
                from ..cooperation import run_lidar_camera_extrinsic_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                trials = max(2, min(16, int(qs.get("trials", ["6"])[0])))
                self._send_json(run_lidar_camera_extrinsic_benchmark(n_trials=trials, seed=seed))
                return

            if path == "/api/neural_ode":
                from ..learning import run_neural_ode_traffic_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_neural_ode_traffic_benchmark(seed=seed))
                return

            if path == "/api/ev_fleet_v2g":
                from ..smart_transport import run_ev_fleet_v2g_benchmark

                self._send_json(run_ev_fleet_v2g_benchmark())
                return

            # --- Pillars AF, AG, AH: Sparse DCS SLAM, Matérn-5/2 GP-BO, ADMM MPC, PMBM RFS, MaxEnt IRL, Percolation MILP, 4D Radar CFAR, CLF-CBF-QP, Repro Audit ---
            if path == "/api/dcs_slam":
                from ..cooperation import run_robust_dcs_slam_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(8, int(qs.get("n_seeds", ["4"])[0])))
                self._send_json(run_robust_dcs_slam_benchmark(n_seeds=n_seeds, false_loop_ratio=0.25, seed=seed))
                return

            if path == "/api/gp_bayesian_opt":
                from ..learning import run_bayesian_opt_autotuner_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(8, int(qs.get("n_seeds", ["5"])[0])))
                self._send_json(run_bayesian_opt_autotuner_benchmark(n_seeds=n_seeds, budget=34, seed=seed))
                return

            if path == "/api/admm_mpc":
                from ..smart_transport import run_admm_distributed_mpc_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(8, int(qs.get("n_seeds", ["4"])[0])))
                self._send_json(run_admm_distributed_mpc_benchmark(n_seeds=n_seeds, seed=seed))
                return

            if path == "/api/pmbm_rfs":
                from ..tracking import run_pmbm_rfs_tracker_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(8, int(qs.get("n_seeds", ["4"])[0])))
                self._send_json(run_pmbm_rfs_tracker_benchmark(n_seeds=n_seeds, n_steps=38, seed=seed))
                return

            if path == "/api/maxent_irl":
                from ..learning import run_maxent_irl_driving_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                demos = max(80, min(400, int(qs.get("demos", ["220"])[0])))
                self._send_json(run_maxent_irl_driving_benchmark(n_demos=demos, seed=seed))
                return

            if path == "/api/network_percolation":
                from ..smart_transport import run_network_resilience_percolation_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_network_resilience_percolation_benchmark(seed=seed))
                return

            if path == "/api/radar_cfar":
                from ..cooperation import run_radar_cfar_doppler_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                trials = max(4, min(24, int(qs.get("trials", ["12"])[0])))
                self._send_json(run_radar_cfar_doppler_benchmark(n_trials=trials, seed=seed))
                return

            if path == "/api/clf_cbf_qp":
                from ..planning import run_clf_cbf_qp_navigation_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(12, int(qs.get("n_seeds", ["6"])[0])))
                self._send_json(run_clf_cbf_qp_navigation_benchmark(n_seeds=n_seeds, seed=seed))
                return

            if path == "/api/repro_audit":
                from ..analytics import run_reproducibility_and_contract_audit

                self._send_json(run_reproducibility_and_contract_audit())
                return

            if path == "/api/mondrian_crc":
                from ..learning import run_mondrian_crc_safety_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                splits = max(8, min(60, int(qs.get("splits", ["30"])[0])))
                self._send_json(run_mondrian_crc_safety_benchmark(n_splits=splits, alpha_target=0.05, seed=seed))
                return

            if path == "/api/bev_occ_flow":
                from ..cooperation import run_bev_occupancy_flow_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                scenes = max(4, min(20, int(qs.get("scenes", ["10"])[0])))
                self._send_json(run_bev_occupancy_flow_benchmark(n_scenes=scenes, horizon_s=1.5, seed=seed))
                return

            if path == "/api/sue_atis":
                from ..smart_transport import run_sue_atis_paradox_benchmark

                self._send_json(run_sue_atis_paradox_benchmark())
                return

            if path == "/api/epipolar_vo":
                from ..cooperation import run_epipolar_vo_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                frames = max(6, min(18, int(qs.get("frames", ["12"])[0])))
                self._send_json(run_epipolar_vo_benchmark(n_frames=frames, seed=seed))
                return

            if path == "/api/maml_traffic":
                from ..learning import run_maml_traffic_adaptation_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                iters = max(80, min(400, int(qs.get("iters", ["240"])[0])))
                self._send_json(run_maml_traffic_adaptation_benchmark(k_shot=12, meta_iters=iters, seed=seed))
                return

            if path == "/api/rail_reschedule":
                from ..smart_transport import run_rail_timetable_rescheduling_benchmark

                breakdown_s = max(120.0, min(900.0, float(qs.get("breakdown_s", ["420"])[0])))
                self._send_json(run_rail_timetable_rescheduling_benchmark(primary_breakdown_s=breakdown_s))
                return

            if path == "/api/dvs_cmax":
                from ..cooperation import run_event_camera_cmax_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                trials = max(2, min(12, int(qs.get("trials", ["5"])[0])))
                self._send_json(run_event_camera_cmax_benchmark(n_trials=trials, seed=seed))
                return

            if path == "/api/drone_truck_fstsp":
                from ..smart_transport import run_drone_truck_fstsp_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                instances = max(2, min(12, int(qs.get("instances", ["6"])[0])))
                self._send_json(run_drone_truck_fstsp_benchmark(n_instances=instances, n_customers=12, seed=seed))
                return

            if path == "/api/rsu_martingale":
                from ..analytics import run_conformal_telemetry_anomaly_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                streams = max(6, min(30, int(qs.get("streams", ["16"])[0])))
                self._send_json(run_conformal_telemetry_anomaly_benchmark(n_streams_per_class=streams, seed=seed))
                return

            if path == "/api/uwb_imu_tunnel":
                from ..cooperation import run_uwb_imu_tunnel_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(12, int(qs.get("n_seeds", ["6"])[0])))
                self._send_json(run_uwb_imu_tunnel_benchmark(n_seeds=n_seeds, seed=seed))
                return

            if path == "/api/cvar_route":
                from ..planning import run_cvar_stochastic_routing_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                scenarios = max(80, min(300, int(qs.get("scenarios", ["180"])[0])))
                self._send_json(run_cvar_stochastic_routing_benchmark(n_train_scenarios=scenarios, seed=seed))
                return

            if path == "/api/energy_ood":
                from ..learning import run_energy_ood_detection_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_energy_ood_detection_benchmark(seed=seed))
                return

            if path == "/api/ndt_3d":
                from ..cooperation import run_ndt_3d_registration_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                trials = max(2, min(12, int(qs.get("trials", ["5"])[0])))
                self._send_json(run_ndt_3d_registration_benchmark(n_trials=trials, seed=seed))
                return

            if path == "/api/eta_gnn":
                from ..learning import run_graph_neural_eta_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_graph_neural_eta_benchmark(seed=seed))
                return

            if path == "/api/parking_mdp":
                from ..smart_transport import run_smart_parking_cruising_mdp_benchmark

                bays = max(10, min(28, int(qs.get("bays", ["20"])[0])))
                self._send_json(run_smart_parking_cruising_mdp_benchmark(n_bays=bays))
                return

            if path == "/api/tensor_compiler":
                from ..analytics import run_tensor_compiler_fusion_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_tensor_compiler_fusion_benchmark(seed=seed))
                return

            if path == "/api/orca_crowd":
                from ..planning import run_orca_multi_agent_crowd_benchmark

                seed = int(qs.get("seed", ["42"])[0])
                n_seeds = max(2, min(8, int(qs.get("n_seeds", ["3"])[0])))
                self._send_json(run_orca_multi_agent_crowd_benchmark(n_seeds=n_seeds, n_agents=12, seed=seed))
                return

            if path == "/api/smart_nexus":
                from ..simulation import run_integrated_smart_corridor_nexus

                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_integrated_smart_corridor_nexus(seed=seed))
                return

            if path == "/api/health":
                import platform, sys

                self._send_json({
                    "status": "ok",
                    "service": "drivesense-x-workbench",
                    "python": sys.version.split()[0],
                    "platform": platform.system(),
                    "repo_root": str(self.repo_root),
                    "openapi_url": "/api/openapi.json",
                })
                return

            if path == "/api/openapi.json":
                import re

                src = Path(__file__).read_text(encoding="utf-8")
                discovered = sorted(set(re.findall(r'path == "(/api/[^"]+)"', src)))
                paths_obj = {
                    ep: {
                        "get": {
                            "summary": f"DriveSense-X live endpoint {ep}",
                            "responses": {"200": {"description": "JSON or SSE response payload"}},
                        }
                    }
                    for ep in discovered
                }
                self._send_json({
                    "openapi": "3.0.3",
                    "info": {
                        "title": "DriveSense-X Research & ITS Engineering API",
                        "version": "3.6.0",
                        "description": "Zero-dependency local HTTP + SSE API powering DriveSense-X 3D LiDAR/camera perception, fusion, SLAM, MARL, SciML, offline RL, causal inference, formal HJI/Zonotope reachability, PBFT/RTOS real-time systems, closed-loop co-simulation, and smart transportation benchmarks.",
                    },
                    "endpoint_count": len(discovered),
                    "paths": paths_obj,
                })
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
