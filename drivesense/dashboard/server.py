"""Pure-stdlib HTTP server powering the DriveSense-X interactive research & defense console."""

from __future__ import annotations

from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import exp, log
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..smart_transport import (
    ChannelProfile,
    CorridorSceneConfig,
    analyze_tracks_jsonl_its,
    evaluate_v2i_policy,
    simulate_signalized_corridor,
)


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


def load_overview_payload(repo_root: Path, v3_handoff_dir: Path | None = None) -> dict[str, Any]:
    """Assemble real verified BDD100K, V3 (if available), and ITS benchmark metrics for the dashboard."""
    repo_root = Path(repo_root).resolve()
    p0b_dir = repo_root / "research_handoff/v2_1_phase0b_20261204"
    arms_raw = _read_json_safe(p0b_dir / "exports/ARMS_28.json") or []
    det_ap = _read_json_safe(p0b_dir / "audits/e07_bdd_det_ap.json") or {}
    e08 = _read_json_safe(p0b_dir / "audits/e08_scientific_adjudication.json") or {}
    its_res = _read_json_safe(repo_root / "docs/smart_transport/smtr_benchmark_results.json") or {}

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

    # Enumerate available figures so the gallery loads dynamically
    figures = []
    for rel_dir, group in (("docs/paper/figures", "MOT & Calibration"), ("docs/smart_transport/figures", "Traffic Flow & V2I")):
        folder = repo_root / rel_dir
        if folder.is_dir():
            for png in sorted(folder.glob("*.png")):
                figures.append({
                    "group": group,
                    "name": png.stem,
                    "url": f"/figures/{rel_dir}/{png.name}",
                })

    return {
        "phase0b_arms": arms_raw,
        "calibration_pairs": cal_pairs,
        "phase0b_det_overall": det_ap.get("overall") or {},
        "phase0b_gates": {k: v.get("verdict") for k, v in (e08.get("gates") or {}).items()},
        "v3_arms": v3_arms,
        "v3_det_overall": (v3_det or {}).get("overall"),
        "v3_paced": v3_paced,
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
    """Execute live IDM corridor + V2I policy evaluation and return animation frames + KPIs."""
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
    # Also compute ego_only & equal-BW random references for instant comparison in UI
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

            if path.startswith("/figures/"):
                rel = path[len("/figures/"):]
                candidate = (self.repo_root / rel).resolve()
                allowed_roots = (
                    (self.repo_root / "docs/paper/figures").resolve(),
                    (self.repo_root / "docs/smart_transport/figures").resolve(),
                )
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() == ".png"
                    and any(candidate.is_relative_to(r) for r in allowed_roots)
                ):
                    self._send_bytes(candidate.read_bytes(), "image/png")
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
