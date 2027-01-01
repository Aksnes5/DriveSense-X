"""End-to-end HTTP integration tests for the DriveSense-X interactive local dashboard."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

from drivesense.dashboard import (
    create_dashboard_server,
    load_overview_payload,
    run_interactive_calibration_demo,
    run_interactive_corridor,
)
from drivesense.datasets.common import json_line


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_backend_functions_return_consistent_data():
    overview = load_overview_payload(REPO_ROOT)
    assert len(overview["phase0b_arms"]) == 28
    assert len(overview["calibration_pairs"]) == 6
    assert len(overview["figures"]) >= 4

    cal = run_interactive_calibration_demo(pos_weight=0.061, match_threshold=0.35)
    assert cal["logit_shift"] < -2.5
    assert len(cal["points"]) > 10

    corr = run_interactive_corridor(policy="uncertainty_selective_v2i", bandwidth_kbps=2.0, latency_ms=50.0)
    assert len(corr["frames"]) > 50
    assert corr["summary"]["occluded_vru_recall"] > corr["ego_reference"]["occluded_vru_recall"]


def test_dashboard_http_server_routes_and_security(tmp_path: Path):
    # Create a tiny valid tracks.jsonl for /api/tracks/analyze
    sample_tracks = tmp_path / "mini.tracks.jsonl"
    with sample_tracks.open("w", encoding="utf-8") as fh:
        fh.write(json_line({"type": "tracks", "version": 1, "manifest": {}}) + "\n")
        for idx in range(6):
            v_bot = 570.0 - idx * 12.0
            fh.write(json_line({
                "frame": {"sequence": "s1", "index": idx, "name": f"{idx:06d}.jpg", "time_seconds": idx * 0.2},
                "tracks": [{"track_id": 1, "class_id": 2, "bbox": [600.0, v_bot - 50.0, 670.0, v_bot], "confidence": 0.9}],
                "appearance_work": {"encoded_crops": 1, "eligible_crops": 2},
                "track_ms": 5.5,
            }) + "\n")

    server = create_dashboard_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200 and "DriveSense-X" in html

        with urlopen(f"{base}/api/overview") as resp:
            ov = json.loads(resp.read().decode("utf-8"))
            assert len(ov["phase0b_arms"]) == 28

        with urlopen(f"{base}/api/corridor?policy=uncertainty_selective_v2i&bw=2.0&lat=100&drop=0.05&comp=1") as resp:
            cor = json.loads(resp.read().decode("utf-8"))
            assert cor["summary"]["policy"] == "uncertainty_selective_v2i"
            assert len(cor["frames"]) > 50

        with urlopen(f"{base}/api/calibration?pos_weight=0.068&threshold=0.35") as resp:
            cal = json.loads(resp.read().decode("utf-8"))
            assert abs(cal["pos_weight"] - 0.068) < 1e-6

        with urlopen(f"{base}/api/tracks/analyze?path={sample_tracks}") as resp:
            ana = json.loads(resp.read().decode("utf-8"))
            assert ana["frames"] == 6
            assert ana["road_users"]["unique_vehicle_tracks"] == 1
            assert ana["compute_profile"]["encoded_crops"] == 6

        # New V3 deep-feature live endpoints
        with urlopen(f"{base}/api/cooperative?policy=uncertainty_selective_v2i&bw=2.0&lat=50&drop=0.05&comp=1") as resp:
            coop = json.loads(resp.read().decode("utf-8"))
            assert coop["protocol"] == "drivesense-zero-oracle-cooperative-live-v1"
            assert coop["metrics"]["mota"] > coop["ego_reference"]["mota"]
            assert len(coop["frames"]) > 50 and "fused_tracks" in coop["frames"][10]

        with urlopen(f"{base}/api/controller?deadline_ms=33.3&thermal_shift_ms=10.5&per_crop_ms=3.2") as resp:
            ctrl = json.loads(resp.read().decode("utf-8"))
            assert ctrl["strategies"]["ew_rls_pi_controller"]["timely_rate"] > 0.95

        with urlopen(f"{base}/api/forecast?scenario=vru_crossing_conflict&scale=1.25") as resp:
            fc = json.loads(resp.read().decode("utf-8"))
            assert len(fc["modes"]) == 3
            assert len(fc["ellipses_90"]) == 10
            assert fc["collision_risk"]["max_collision_probability"] >= 0.0

        with urlopen(f"{base}/api/compare_trackers?seed=19&frames=40") as resp:
            cmp_data = json.loads(resp.read().decode("utf-8"))
            assert len(cmp_data["trackers"]) == 5

        with urlopen(f"{base}/api/tracks/full_analytics?demo=1&seed=19") as resp:
            full = json.loads(resp.read().decode("utf-8"))
            assert full["protocol"] == "drivesense-road-intelligence-v1"
            assert "near_approach" in full["virtual_sensors"]
            assert full["imm_forecasting_backtest"]["samples"] > 0

        with urlopen(f"{base}/api/signal_control?seed=19") as resp:
            sig = json.loads(resp.read().decode("utf-8"))
            assert sig["protocol"] == "drivesense-perception-driven-signal-control-v1"
            assert len(sig["summary"]) == 4

        with urlopen(f"{base}/api/self_calibration?dx=1.25&dy=-0.90&dyaw=3.5&seed=19") as resp:
            sc = json.loads(resp.read().decode("utf-8"))
            assert sc["results"]["online_self_calibrated"]["mota"] > sc["results"]["uncalibrated_drifted"]["mota"]

        # Valid PNG & GIF figure routes
        with urlopen(f"{base}/figures/docs/smart_transport/figures/fig_smtr1_fundamental_diagram_and_bias.png") as resp:
            png_bytes = resp.read()
            assert resp.status == 200 and png_bytes.startswith(b"\x89PNG")

        with urlopen(f"{base}/figures/docs/paper/figures/demo_zero_oracle_v2i_fusion.gif") as resp:
            gif_bytes = resp.read()
            assert resp.status == 200 and gif_bytes[:6] in (b"GIF87a", b"GIF89a")

        # Path traversal attempt MUST be rejected (404)
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base}/figures/../../README.md")
        assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_dashboard_core_6tab_ui_openapi_and_live_apis():
    """Verify the 6-Tab Core Workbench HTML DOM-ID parity, JS syntax, SSE stream, OpenAPI 3.0.3, and all core REST routes."""
    server = create_dashboard_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Verify 6-Tab HTML structure, DOM-ID parity & JavaScript syntax directly against served HTML
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            for tab_title in (
                "1. BDD100K",
                "2. 车路协同盲区融合",
                "3. 实时防掉帧",
                "4. 3D 感知",
                "5. 轨迹预测与经典避障规划",
                "6. 智能红绿灯",
            ):
                assert tab_title in html, f"Missing expected core tab: {tab_title}"
            import re, shutil, subprocess, tempfile
            ids = set(re.findall(r'id="([^"]+)"', html))
            refs = set(re.findall(r'\$\("([^"]+)"\)', html))
            missing = sorted(refs - ids)
            assert not missing, f"Missing DOM IDs referenced by JS: {missing}"
            script_match = re.search(r"<script>(.*)</script>", html, re.S)
            assert script_match is not None
            if shutil.which("node"):
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                    tf.write(script_match.group(1))
                    js_path = Path(tf.name)
                try:
                    rc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
                    assert rc.returncode == 0, f"JS syntax error: {rc.stderr}"
                finally:
                    js_path.unlink(missing_ok=True)

        # 2. Verify live RFC-8895 SSE endpoint
        with urlopen(f"{base}/api/stream/corridor?n=6&delay_ms=0&seed=19") as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8")
            assert "event: telemetry" in body and "event: done" in body

        # 3. Verify all focused 5-pillar Core REST JSON routes
        routes = [
            "/api/health",
            "/api/openapi.json",
            "/api/bdd_real_evidence",
            "/api/bdd_failures",
            "/api/bdd_deep_diagnostics",
            "/api/mot_metrics_verifier?seed=19",
            "/api/det_postproc_losses?seed=19",
            "/api/ood_uncertainty?seed=19",
            "/api/tracker_ablation?frames=24&seed=42",
            "/api/async_pipeline?seed=19&frames=32",
            "/api/edge_optimize?hardware=jetson_agx_orin&fps=30&objects=12",
            "/api/edge_quant_roofline",
            "/api/edge_runtime_profiler",
            "/api/onnx_edge_runtime?seed=19",
            "/api/realtime_systems?seed=19",
            "/api/systems_roofline?seed=19",
            "/api/cpu_kernel_bench?seed=42",
            "/api/tensor_compiler?seed=42",
            "/api/lidar_3d_detect?frames=3&seed=42",
            "/api/camera_lidar_fusion?frames=2&seed=42",
            "/api/camera_lidar_fusion?frames=2&seed=42&drift_deg=4.5&recalibrate=1",
            "/api/stereo_depth?seed=19",
            "/api/surround_bev?frames=15&seed=19",
            "/api/bev_transformer?seed=19",
            "/api/amcl_localization?seed=7",
            "/api/imu_vio?seed=19",
            "/api/distributed_consensus?trials=20&seed=19",
            "/api/visual_cmc?frames=12&seed=42",
            "/api/bev_occupancy_grid?steps=14&seed=42",
            "/api/ctra_ekf?steps=80&seed=42",
            "/api/ipm_lanes?frames=8&seed=42",
            "/api/grid_astar_nav?seed=42",
            "/api/behavior_fsm_mobil?seed=19",
            "/api/mppi_planner?seed=7&samples=128",
            "/api/spline_qp",
            "/api/lidar_cam_calib?trials=3&seed=42",
            "/api/ndt_3d?trials=3&seed=42",
            "/api/epipolar_vo?frames=6&seed=42",
            "/api/ekf_slam_2d?seed=19",
            "/api/pose_graph_slam?seed=19",
            "/api/lidar_icp?seed=19",
            "/api/social_attention?seed=19",
            "/api/risk_field?seed=19",
            "/api/hybrid_astar",
            "/api/frenet_lattice",
            "/api/bicycle_nmpc",
            "/api/path_tracking?speed=13.0&seed=42",
            "/api/cbf_glosa?seed=19",
            "/api/arterial?seed=19",
            "/api/v2x_aoi?seed=19",
            "/api/stitch_demo?seed=19",
            "/api/telemetry/heatmap?seed=19",
            "/api/ad_corridor_e2e?mode=drivesense_full_integrated&seed=11",
            "/api/fault_resilience?seed=19&trials=16",
            "/api/cooperative_passage_signal?seed=107&delay_ms=500&loss=0.10",
        ]
        for route in routes:
            with urlopen(f"{base}{route}", timeout=60) as resp:
                assert resp.status == 200, f"Failed route {route}"
                payload = json.loads(resp.read().decode("utf-8"))
                assert isinstance(payload, dict) and "error" not in payload, f"Error payload on {route}: {payload}"
                if route == "/api/openapi.json":
                    assert payload["openapi"] == "3.0.3"
                    assert len(payload["paths"]) == 66
        # Verify static figure serving on newly generated fig29 PNG
        with urlopen(f"{base}/figures/docs/paper/figures/fig29_fault_injection_resilience.png", timeout=15) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type", "").startswith("image/png")
            assert len(resp.read()) > 10_000
    finally:
        server.shutdown()
        server.server_close()
