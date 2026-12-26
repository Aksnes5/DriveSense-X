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


def test_dashboard_tabs_6_to_9_live_apis_and_sse():
    """Verify all extended REST APIs (Tabs 6-9) and live SSE endpoint return valid payloads."""
    server = create_dashboard_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Verify HTML DOM-ID parity & JavaScript syntax directly against served HTML
        with urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert "8. SLAM, Fusion, ACI" in html
            assert "9. City Mobility" in html
            assert "10. Systems, Risk" in html
            assert "11. Co-Sim Replay" in html
            assert "12. 3D LiDAR, MARL, HJI" in html
            assert "13. Epipolar VO, DVS" in html
            import re, shutil, subprocess, tempfile
            ids = set(re.findall(r'id="([^"]+)"', html))
            refs = set(re.findall(r"el\('([^']+)'\)", html))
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

        # 3. Verify all new Tab 6-9 REST JSON routes
        routes = [
            "/api/ctm_enkf?seed=19",
            "/api/cbf_glosa?seed=19",
            "/api/arterial?seed=19",
            "/api/v2x_aoi?seed=19",
            "/api/stitch_demo?seed=19",
            "/api/risk_field?seed=19",
            "/api/edge_optimize?hardware=jetson_agx_orin&fps=30&objects=12",
            "/api/telemetry/heatmap?seed=19",
            "/api/factor_graph?seed=19",
            "/api/v2x_codec",
            "/api/jpda?seed=19",
            "/api/aci_shift?seed=19",
            "/api/stl_verify?seed=19",
            "/api/bicycle_nmpc",
            "/api/intersection_game?seed=19",
            "/api/sensor_fusion?seed=19",
            "/api/ood_fault?seed=19",
            "/api/ukf_pf?seed=19",
            "/api/triangulation?seed=19&grade=6.0",
            "/api/occupancy_grid?seed=19",
            "/api/sotif_falsify?seed=19&samples=4&evo=1&grid=2",
            "/api/hybrid_astar",
            "/api/digital_twin?seed=19&steps=60",
            "/api/arz_pde",
            "/api/cacc_stability",
            "/api/mobil_bottleneck?seed=19",
            "/api/wardrop",
            "/api/rsu_placement?budget=4&seed=19",
            "/api/tsp_signal?seed=19",
            "/api/st_dgcn?seed=19",
            "/api/rl_signal?seed=19",
            "/api/emissions_ev?seed=19",
            "/api/amod_dispatch?seed=19",
            "/api/hmm_mapmatch?seed=19",
            "/api/aim_reservation?seed=19",
            "/api/od_estimation?seed=19",
            "/api/lidar_icp?seed=19",
            "/api/ev_charging?seed=19",
            "/api/frenet_lattice",
            "/api/calibration_crc?seed=19",
            "/api/incident_aid?seed=19",
            "/api/gm_phd?seed=19",
            "/api/mfd_perimeter",
            "/api/federated_rsu?seed=19",
            "/api/pose_slam?seed=19",
            "/api/pomdp_crosswalk?seed=19",
            "/api/multimodal_maas",
            "/api/async_pipeline?seed=19&frames=32",
            "/api/v2x_security?seed=19",
            "/api/queueing_cav?seed=19",
            "/api/ilqr_feedback?seed=19",
            "/api/consensus_ci?seed=19",
            "/api/cvar_mpc?seed=19",
            "/api/curbside_vcg?seed=19&bays=5",
            "/api/mot_cascade?seed=19",
            "/api/edge_quant_roofline?seed=19",
            "/api/nsga2_pareto?seed=19",
            "/api/nash_merge?seed=19",
            "/api/mono_bev_cov?seed=19",
            "/api/ramp_metering",
            "/api/ekf_slam?seed=19",
            "/api/hot_tolling?seed=19",
            "/api/mcts_left_turn?seed=19",
            "/api/vio_esekf?seed=19",
            "/api/cbf_qp_platoon",
            "/api/emergency_evp?seed=19",
            "/api/mppi_chicane?seed=19",
            "/api/adwin_drift?seed=19",
            "/api/micromobility_lp?seed=19",
            "/api/closed_loop_cosim?seed=19",
            "/api/social_transformer?seed=17",
            "/api/pinn_lwr?seed=23",
            "/api/linucb_bandit?seed=13",
            "/api/bus_bunching?seed=19",
            "/api/vrptw_logistics?seed=17",
            "/api/vsl_shockwave",
            "/api/sparse_ogm?seed=11",
            "/api/offline_cql?seed=42",
            "/api/causal_aipw?seed=23",
            "/api/zonotope_frs?seed=29",
            "/api/otel_resilience",
            "/api/eco_glosa_dp",
            "/api/schur_ba?seed=19",
            "/api/diffusion_ddim?seed=19",
            "/api/wasserstein_dro?seed=19",
            "/api/lidar_3d_detect?frames=4&seed=42",
            "/api/marl_qmix?episodes=55&seed=42",
            "/api/informed_rrt_star?n_seeds=4&iters=500&seed=42",
            "/api/pbft_consensus?commands=8&seed=42",
            "/api/rtos_pip?horizon_ms=600",
            "/api/ridesharing_rtv?instances=4&seed=42",
            "/api/hji_game?seed=42",
            "/api/st_gat?epochs=85&seed=42",
            "/api/bilevel_mpec",
            "/api/lidar_cam_calib?trials=4&seed=42",
            "/api/neural_ode?seed=42",
            "/api/ev_fleet_v2g",
            "/api/dcs_slam?n_seeds=3&seed=42",
            "/api/gp_bayesian_opt?n_seeds=3&seed=42",
            "/api/admm_mpc?n_seeds=3&seed=42",
            "/api/pmbm_rfs?n_seeds=3&seed=42",
            "/api/maxent_irl?demos=180&seed=42",
            "/api/network_percolation?seed=42",
            "/api/radar_cfar?trials=8&seed=42",
            "/api/clf_cbf_qp?n_seeds=4&seed=42",
            "/api/repro_audit",
            "/api/mondrian_crc?splits=25&seed=42",
            "/api/bev_occ_flow?scenes=8&seed=42",
            "/api/sue_atis",
            "/api/epipolar_vo?frames=8&seed=42",
            "/api/maml_traffic?iters=160&seed=42",
            "/api/rail_reschedule?breakdown_s=420",
            "/api/dvs_cmax?trials=3&seed=42",
            "/api/drone_truck_fstsp?instances=4&seed=42",
            "/api/rsu_martingale?streams=10&seed=42",
            "/api/uwb_imu_tunnel?n_seeds=4&seed=42",
            "/api/cvar_route?scenarios=140&seed=42",
            "/api/energy_ood?seed=42",
            "/api/ndt_3d?trials=4&seed=42",
            "/api/eta_gnn?seed=42",
            "/api/parking_mdp?bays=20",
            "/api/tensor_compiler?seed=42",
            "/api/orca_crowd?n_seeds=2&seed=42",
            "/api/smart_nexus?seed=42",
            "/api/health",
            "/api/openapi.json",
        ]
        for route in routes:
            with urlopen(f"{base}{route}", timeout=60) as resp:
                assert resp.status == 200, f"Failed route {route}"
                payload = json.loads(resp.read().decode("utf-8"))
                assert isinstance(payload, dict) and "error" not in payload, f"Error payload on {route}: {payload}"
                if route == "/api/openapi.json":
                    assert payload["openapi"] == "3.0.3"
                    assert payload["endpoint_count"] >= 136
    finally:
        server.shutdown()
        server.server_close()
