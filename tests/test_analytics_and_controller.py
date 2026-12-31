"""Tests for road-intelligence analytics, 5-tracker comparison, VFF-RLS+PI control, runtime wiring & CLI."""

from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path

import numpy as np
import pytest

from drivesense.__main__ import parser as cli_parser, run as cli_run
from drivesense.analytics import (
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
    VirtualZone,
    process_tracks_jsonl_full_analytics,
    render_cooperative_v2i_gif,
    render_tracks_bev_gif,
    run_multi_tracker_corridor_comparison,
)
from drivesense.core import ExperimentConfig, load_config, runtime_manifest
from drivesense.datasets.common import write_json
from drivesense.runtime import infer
from drivesense.smart_transport import benchmark_signal_control_suite, simulate_signal_control
from drivesense.tracking.deadline_controller import (
    AdaptiveDeadlineController,
    DeadlineControllerConfig,
    benchmark_deadline_controllers,
    benchmark_deadline_controllers_multiseed,
)
from drivesense.tracking.types import Detection


def test_virtual_traffic_sensor_array_counts_screenlines_and_sequence_isolation():
    zones = (VirtualZone("approach", x_min_m=10.0, x_max_m=30.0, y_min_m=-5.0, y_max_m=5.0, screenline_x_m=20.0),)
    arr = VirtualTrafficSensorArray(zones, queue_speed_mps=1.5)

    # Sequence A: vehicle #1 crosses forward from x=15 -> 25; stopped vehicle #2 waits in queue at x=12
    for step in range(5):
        t = step * 0.5
        arr.update(t, [
            {"track_id": 1, "class_id": 2, "x_m": 15.0 + 3.0 * step, "y_m": 0.0, "speed_mps": 6.0},
            {"track_id": 2, "class_id": 2, "x_m": 12.0, "y_m": 1.0, "speed_mps": 0.2},
            {"track_id": 9, "class_id": 0, "x_m": 18.0, "y_m": -2.0, "speed_mps": 1.2},
        ], sequence="seq_a")

    # Sequence B reuses track_id=1 -> must count as distinct vehicle and not cause teleport crossing
    arr.reset_sequence()
    arr.update(0.0, [{"track_id": 1, "class_id": 2, "x_m": 14.0, "y_m": 0.0, "speed_mps": 5.0}], sequence="seq_b")
    arr.update(0.5, [{"track_id": 1, "class_id": 2, "x_m": 17.0, "y_m": 0.0, "speed_mps": 5.0}], sequence="seq_b")

    st = arr.summary()["approach"]
    assert st["unique_vehicles"] == 3
    assert st["unique_vrus"] == 1
    assert st["screenline_crossings_fwd"] == 1
    assert st["screenline_crossings_rev"] == 0
    assert st["max_queue_vehicles"] == 1
    assert st["occupancy_ratio"] == pytest.approx(1.0)


def test_traffic_anomaly_monitor_detects_all_five_classes_with_episode_merging():
    mon = TrafficAnomalyMonitor(hard_brake_mps2=-3.5, stopped_duration_s=1.2, vru_ttc_threshold_s=3.0)

    # 1. Establish 10 baseline frames of 3 fast vehicles (8 m/s) to warm up speed & churn windows
    for f in range(10):
        t = f * 0.2
        objs = [
            {"track_id": 1, "class_id": 2, "x_m": 10.0 + 8.0 * t, "y_m": 0.0},
            {"track_id": 2, "class_id": 2, "x_m": 15.0 + 8.0 * t, "y_m": 3.5},
            {"track_id": 3, "class_id": 2, "x_m": 20.0 + 8.0 * t, "y_m": -3.5},
        ]
        mon.update("seq1", t, objs)

    # 2. Trigger hard braking on vehicle #1 + congestion wave across all 3 + stopped vehicle #4 + VRU near-miss
    x1 = 10.0 + 8.0 * 1.8
    v1 = 8.0
    for f in range(10, 22):
        t = f * 0.2
        v1 = max(0.0, v1 - 5.5 * 0.2)
        x1 += v1 * 0.2
        objs = [
            {"track_id": 1, "class_id": 2, "x_m": x1, "y_m": 0.0},
            {"track_id": 2, "class_id": 2, "x_m": 30.0 + 1.5 * (t - 2.0), "y_m": 3.5},
            {"track_id": 3, "class_id": 2, "x_m": 35.0 + 1.2 * (t - 2.0), "y_m": -3.5},
            {"track_id": 4, "class_id": 2, "x_m": 42.0, "y_m": 0.0},  # stationary for > 1.2s
            {"track_id": 50, "class_id": 0, "x_m": x1 + 3.0, "y_m": 0.2},  # VRU right in front
        ]
        # 3. On frame 15 inject 6 brand-new track IDs -> ID churn spike!
        if f == 15:
            for k in range(6):
                objs.append({"track_id": 500 + k, "class_id": 2, "x_m": 60.0 + k, "y_m": 2.0})
        mon.update("seq1", t, objs)

    counts = mon.summary()["counts_by_kind"]
    for expected in (
        "SUDDEN_HARD_BRAKING",
        "STOPPED_VEHICLE_IN_LANE",
        "VRU_NEAR_MISS_CONFLICT",
        "TRACK_ID_CHURN_SPIKE",
        "CONGESTION_WAVE_ONSET",
    ):
        assert counts.get(expected, 0) >= 1, f"Missing anomaly kind {expected}: {counts}"


def test_ground_track_smoother_suppresses_monocular_depth_jitter():
    rng = np.random.default_rng(13)
    sm = GroundTrackSmoother()
    raw_errs, smooth_errs = [], []
    for k in range(30):
        t = k * 0.2
        x_true, y_true = 28.0 + 4.0 * t, 1.5
        x_noisy = x_true + float(rng.normal(0.0, 2.2))
        y_noisy = y_true + float(rng.normal(0.0, 0.4))
        sx, sy, _, _ = sm.update(1, t, x_noisy, y_noisy)
        if k >= 5:
            raw_errs.append(abs(x_noisy - x_true))
            smooth_errs.append(abs(sx - x_true))
    assert float(np.mean(smooth_errs)) < float(np.mean(raw_errs)) * 0.72


def test_vff_rls_pi_deadline_controller_converges_and_beats_baselines():
    res = benchmark_deadline_controllers_multiseed(seeds=(19, 31, 47), deadline_ms=33.3, thermal_shift_ms=10.5)
    summ = res["summary"]
    ctrl = summ["ew_rls_pi_controller"]
    full = summ["uncontrolled_full"]
    bb = summ["bang_bang_legacy"]
    static = summ["static_cap_4"]

    assert ctrl["timely_rate_mean"] > 0.96
    assert ctrl["timely_rate_mean"] > static["timely_rate_mean"] + 0.25
    assert ctrl["timely_rate_mean"] > bb["timely_rate_mean"] + 0.30
    assert ctrl["p95_ms_mean"] <= 33.3
    assert ctrl["urgent_coverage_rate_mean"] >= static["urgent_coverage_rate_mean"]
    assert ctrl["crop_oscillation_mean_mean"] < bb["crop_oscillation_mean_mean"] * 0.15

    # Check VFF-RLS online parameter identification accuracy after +10.5ms step shift (true=21.0ms, 3.2ms)
    st = res["representative_run"]["strategies"]["ew_rls_pi_controller"]["controller_state"]
    assert abs(st["estimated_fixed_ms"] - 21.0) < 1.2
    assert abs(st["estimated_per_crop_ms"] - 3.2) < 0.45


def test_deadline_controller_config_validation_and_manifest_seal_preservation(tmp_path: Path):
    # Empty deadline_controller must NOT pollute runtime_manifest (preserves legacy sealed hashes)
    plain = ExperimentConfig()
    assert "deadline_controller" not in runtime_manifest(plain, include_models=False)["config"]

    # Valid deadline_controller loads cleanly and validates through DeadlineControllerConfig
    cfg_path = tmp_path / "ctrl_cfg.json"
    write_json(cfg_path, {
        "run_profile": "demo",
        "deadline_controller": {"target_deadline_ms": 33.3, "target_miss_rate": 0.03, "max_crops": 12},
    })
    loaded = load_config(cfg_path)
    assert loaded.deadline_controller["target_deadline_ms"] == 33.3
    assert "deadline_controller" in runtime_manifest(loaded, include_models=False)["config"]

    # Invalid deadline_controller is rejected cleanly
    bad_path = tmp_path / "bad_cfg.json"
    write_json(bad_path, {"run_profile": "demo", "deadline_controller": {"target_deadline_ms": -5.0}})
    with pytest.raises(Exception):
        load_config(bad_path)


def test_runtime_infer_executes_deadline_controller_end_to_end(tmp_path: Path):
    from PIL import Image

    seq_dir = tmp_path / "seq"
    seq_dir.mkdir()
    for i in range(6):
        Image.fromarray(np.full((64, 96, 3), 80 + i * 10, dtype=np.uint8)).save(seq_dir / f"{i:04d}.png")

    class _DummyDet:
        def predict(self, images, resolution=None):
            return [[Detection(bbox=(10.0, 12.0, 40.0, 50.0), confidence=0.85, class_id=2)] for _ in images]

    cfg_path = tmp_path / "exp.json"
    write_json(cfg_path, {
        "run_profile": "demo",
        "deadline_controller": {"target_deadline_ms": 40.0, "max_crops": 8},
    })
    cfg = load_config(cfg_path)
    out_tracks = tmp_path / "out.tracks.jsonl"
    args = Namespace(
        source=str(seq_dir), source_kind="sequence", output=out_tracks,
        cache=None, cache_pin=None, debug=False, video=None,
    )
    res = infer(args, cfg, detector_factory=lambda *a, **kw: _DummyDet())
    assert "deadline_controller" in res
    assert res["deadline_controller"]["frames_observed"] == 6
    lines = out_tracks.read_text(encoding="utf-8").strip().splitlines()
    first_frame = json.loads(lines[1])
    assert "deadline_control" in first_frame
    assert first_frame["deadline_control"]["frame"] == 1


def test_multi_tracker_comparison_and_cli_subcommands(tmp_path: Path):
    # 1. Run 5-tracker comparison + export real tracks JSONL
    tracks_path = tmp_path / "corridor.tracks.jsonl"
    comp = run_multi_tracker_corridor_comparison(n_frames=45, fps=5.0, seed=19, export_tracks_jsonl=tracks_path)
    assert len(comp["trackers"]) == 5
    names = {r["tracker"] for r in comp["trackers"]}
    assert names == {
        "adaptive_no_appearance", "adaptive_selective_vff_rls",
        "native_bytetrack", "native_ocsort", "native_botsort",
    }
    # Selective adaptive encodes far fewer crops than full-crop BoT-SORT
    by_name = {r["tracker"]: r for r in comp["trackers"]}
    assert by_name["adaptive_selective_vff_rls"]["encoded_crops"] < by_name["native_botsort"]["encoded_crops"]

    # 2. Test CLI calibrate-homography (RANSAC)
    h_true = np.array([[0.05, -0.002, -10.0], [0.001, 0.08, -15.0], [0.0001, 0.0015, 1.0]])
    rng = np.random.default_rng(7)
    uv = rng.uniform([200, 320], [1080, 700], size=(10, 2))
    proj = (h_true @ np.column_stack((uv, np.ones(10))).T).T
    xy = proj[:, :2] / proj[:, 2:3]
    xy[0] += [20.0, -15.0]  # 1 gross outlier
    corr_json = tmp_path / "corr.json"
    write_json(corr_json, {"image_points_uv": uv.tolist(), "ground_points_xy": xy.tolist()})
    calib_out = tmp_path / "calib.json"
    args_h = cli_parser().parse_args([
        "calibrate-homography", "--correspondences", str(corr_json),
        "--output", str(calib_out), "--ransac", "--inlier-threshold", "0.25",
    ])
    res_h = cli_run(args_h)
    assert res_h["inlier_count"] == 9
    assert calib_out.is_file()

    # 3. Test CLI analyze-traffic on the exported corridor tracks.jsonl
    traffic_out = tmp_path / "traffic_report.json"
    args_t = cli_parser().parse_args([
        "analyze-traffic", "--predictions", str(tracks_path), "--output", str(traffic_out),
    ])
    res_t = cli_run(args_t)
    assert res_t["protocol"] == "drivesense-road-intelligence-v1"
    assert traffic_out.is_file()
    assert "near_approach" in res_t["virtual_sensors"]
    assert res_t["imm_forecasting_backtest"]["samples"] > 0

    # 4. Verify benchmark-system, dashboard, and render-bev-gif CLI parsers & execution
    parsed_b = cli_parser().parse_args(["benchmark-system", "--output", str(tmp_path / "bench"), "--seeds", "19"])
    assert parsed_b.command == "benchmark-system"
    parsed_d = cli_parser().parse_args(["dashboard", "--port", "9012"])
    assert parsed_d.command == "dashboard" and parsed_d.port == 9012

    gif_out = tmp_path / "bev.gif"
    args_g = cli_parser().parse_args([
        "render-bev-gif", "--predictions", str(tracks_path),
        "--output", str(gif_out), "--max-frames", "4", "--stride", "4",
    ])
    res_g = cli_run(args_g)
    assert res_g["frames_rendered"] == 4
    assert gif_out.is_file() and gif_out.read_bytes()[:6] in (b"GIF87a", b"GIF89a")


def test_perception_driven_adaptive_signal_control_and_v2i_gif(tmp_path: Path):
    sig = benchmark_signal_control_suite(seeds=(19, 31, 47))
    by_lbl = {row["label"]: row for row in sig["summary"]}
    fixed = by_lbl["Fixed-Time (30s/30s)"]
    mp = by_lbl["Max-Pressure (Queue Only)"]
    safe_v2i = by_lbl["Safety-Aware MP (Coop V2I)"]

    # Max-Pressure cuts vehicle delay substantially vs Fixed-Time under tidal demand surges
    assert mp["mean_delay_s_per_veh_mean"] < fixed["mean_delay_s_per_veh_mean"] - 4.0
    # Safety-Aware MP with Coop V2I cuts VRU clearance violations while still beating Fixed-Time delay
    assert safe_v2i["vru_violation_rate_mean"] < fixed["vru_violation_rate_mean"]
    assert safe_v2i["mean_delay_s_per_veh_mean"] < fixed["mean_delay_s_per_veh_mean"]
    assert safe_v2i["safety_extensions_triggered_mean"] > 0.0

    # Zero-OpenCV Cooperative V2I GIF renderer produces valid animated GIF
    v2i_gif = tmp_path / "v2i_test.gif"
    res = render_cooperative_v2i_gif(v2i_gif, max_frames=4, fps=5.0)
    assert res["frames_rendered"] == 4
    assert v2i_gif.is_file() and v2i_gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")


def test_latex_table_exporter_cli_from_verified_report(tmp_path: Path):
    report_path = Path(__file__).resolve().parents[1] / "docs/paper/system_benchmarks_report.json"
    assert report_path.is_file()
    out_dir = tmp_path / "tables"
    args = cli_parser().parse_args(["export-tables", "--report", str(report_path), "--output-dir", str(out_dir)])
    res = cli_run(args)
    assert len(res["tables_written"]) == 37
    for p_str in res["tables_written"]:
        txt = Path(p_str).read_text(encoding="utf-8")
        assert "\\begin{table}" in txt and "\\toprule" in txt and "\\bottomrule" in txt and "\\end{table}" in txt




@pytest.mark.parametrize("constant", [1, 4, 10, 32])
def test_rls_plateau_then_switch_keeps_positive_covariance(constant):
    ctrl = AdaptiveDeadlineController()
    caps = []
    for n in [constant] * 300 + [0, 3, 10, 2, 1] * 20:
        caps.append(ctrl.recommend_crop_cap())
        ctrl.observe(executed_crops=n, total_frame_ms=10.0 + n * 3.0)
        np.testing.assert_allclose(ctrl.p_mat, ctrl.p_mat.T)
        assert np.linalg.eigvalsh(ctrl.p_mat).min() > 0.0
        assert np.all(np.diag(ctrl.p_mat) <= [60.00001, 12.00001])
    assert ctrl.summary()["mean_cap_oscillation"] == pytest.approx(np.abs(np.diff(caps)).mean())
    np.testing.assert_allclose(ctrl.theta, [10.0, 3.0], atol=0.05)
    ctrl.reset()
    assert ctrl.summary()["mean_cap_oscillation"] == 0.0


@pytest.mark.parametrize("cfg", [
    {"ema_alpha": 0}, {"ema_alpha": 1.01}, {"kp_ms": -1.0}, {"ki_ms": float("inf")},
    {"base_margin_ms": float("nan")}, {"init_fixed_ms": float("nan")},
    {"init_per_crop_ms": float("inf")}, {"min_crops": True}, {"max_crops": 4.5},
])
def test_controller_rejects_invalid_settings(cfg):
    with pytest.raises(ValueError):
        DeadlineControllerConfig(**cfg)


def test_bad_controller_samples_leave_state_unchanged():
    ctrl = AdaptiveDeadlineController()
    ctrl.recommend_crop_cap()
    before = ctrl.summary()
    for bad in [-1.0, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            ctrl.recommend_crop_cap(remaining_budget_ms=bad)
        with pytest.raises(ValueError):
            ctrl.observe(executed_crops=4, total_frame_ms=25.0, detect_ms=bad)
    for n in [-1, 1.5, True]:
        with pytest.raises(ValueError):
            ctrl.observe(executed_crops=n, total_frame_ms=25.0)
    assert ctrl.summary() == before


def test_controller_benchmark_invalid_runs_and_single_seed_uncertainty():
    for kwargs in [{"seeds": ()}, {"seeds": (1, 1)}, {"n_frames": 0},
                   {"hardware_fixed_ms": float("nan")}, {"hardware_per_crop_ms": -1.0}]:
        with pytest.raises(ValueError):
            benchmark_deadline_controllers_multiseed(**kwargs)
    result = benchmark_deadline_controllers_multiseed(seeds=(1,))
    assert result["summary"]["ew_rls_pi_controller"]["miss_rate_ci95"] is None


@pytest.mark.parametrize("args", [{"n_frames": 0}, {"n_frames": 2.5}, {"fps": 0},
                                  {"fps": float("nan")}, {"fps": float("inf")}])
def test_corridor_requires_finite_sampling(args):
    from drivesense.analytics.comparison import generate_corridor_camera_benchmark
    with pytest.raises(ValueError):
        generate_corridor_camera_benchmark(**args)


def test_corridor_uses_one_clock_and_exports_controller_measurements(monkeypatch, tmp_path):
    import drivesense.analytics.comparison as comparison

    end_times, observed = [], []
    edie, observe = comparison.edie_traffic_state, AdaptiveDeadlineController.observe

    def record_window(*args, **kwargs):
        end_times.append(kwargs["t_max_s"])
        return edie(*args, **kwargs)

    def record_latency(self, **kwargs):
        observed.append(kwargs["total_frame_ms"])
        return observe(self, **kwargs)

    monkeypatch.setattr(comparison, "edie_traffic_state", record_window)
    monkeypatch.setattr(AdaptiveDeadlineController, "observe", record_latency)
    path = tmp_path / "tracks.jsonl"
    result = run_multi_tracker_corridor_comparison(n_frames=50, fps=12.0, export_tracks_jsonl=path)
    rows = [json.loads(line) for line in path.read_text().splitlines()[1:]]
    assert end_times == pytest.approx([50 / 12] * 6)
    assert [r["frame"]["time_seconds"] for r in rows] == pytest.approx(np.arange(50) / 12)
    assert [r["compute_ms"] for r in rows] == observed
    assert all(r["timing_source"] == "simulated" for r in rows)
    for row in rows:
        work = row["appearance_work"]
        assert work["eligible_crops"] == work["high_detections"]
        assert 0 <= work["encoded_crops"] <= min(work["eligible_crops"], row["feature_budget"])
    assert any(r["appearance_work"]["low_detections"] > 0 for r in rows)
    controller = next(r["deadline_controller"] for r in result["trackers"] if r["deadline_controller"])
    assert controller["missed_frames"] == sum(r["compute_ms"] > 33.3 for r in rows)
    profile = process_tracks_jsonl_full_analytics(path)["traffic_and_compute"]["compute_profile"]
    assert profile["mean_compute_ms"] == pytest.approx(np.mean(observed))
    assert profile["p95_compute_ms"] == pytest.approx(np.percentile(observed, 95))
    assert profile["mean_track_ms"] is None


def test_forecast_clock_cannot_follow_future_gaps():
    from drivesense.analytics.road_intelligence import _forecast_step

    ts = np.arange(10) / 12
    assert _forecast_step(ts, 5, 0.5) == pytest.approx(1 / 12)
    assert _forecast_step(np.round(ts, 3), 5, 0.5) == pytest.approx(0.083)
    ts[5:] += 1 / 12
    assert _forecast_step(ts, 5, 0.5) is None
    ts[5:] = ts[4] + np.arange(1, 6) / 6
    assert _forecast_step(ts, 5, 0.5) is None


def test_simulated_crops_are_independent_of_batch_order_and_mask():
    from drivesense.tracking.synthetic_appearance import SyntheticEncoder, appearance_bank

    boxes = [(0, 0, 10, 10), (1, 0, 11, 10), (2, 0, 12, 10)]
    dets = [Detection(bbox=b, confidence=.8, class_id=2) for b in boxes]
    enc = SyntheticEncoder(16)
    enc.bank = appearance_bank(dets, [1, None, 2], {1: np.eye(16)[0], 2: np.eye(16)[1]},
                               seed=12, frame_index=7, dim=16, noise_std=0.0)
    full = enc(None, boxes)
    np.testing.assert_array_equal(enc(None, np.float32(boxes[::-2])), full[::-2])
    np.testing.assert_array_equal(enc(None, [boxes[1]])[0], full[1])
    np.testing.assert_array_equal(full[[0, 2]], np.eye(16)[:2])
    assert max(abs(full[1, :2])) < .9
    assert enc.crops == 6


def test_recovery_reweights_only_competing_appearances():
    from drivesense.tracking.association import feature_vector, fusion_cost
    from drivesense.tracking.memory import AppearanceEvidence

    evidence = AppearanceEvidence(.9, .9, .85, "memory")
    args = dict(iou=.45, distance_squared=2., gate_threshold=13.28, uncertainty=.2,
                confidence=.85, age=4., feature_quality=.9, evidence=evidence, ambiguity=.1)
    visible = feature_vector(**args, lost_duration=0.)
    lost = feature_vector(**args, lost_duration=.6)
    # One candidate for a stale and an active track should not favor the stale one.
    baseline = fusion_cost(visible, evidence, "heuristic")
    assert fusion_cost(lost, evidence, "heuristic") == baseline
    assert fusion_cost(lost, evidence, "heuristic", recovery_choice=True) < baseline
    for mode in ("fixed", "iou"):
        assert fusion_cost(lost, evidence, mode, recovery_choice=True) == fusion_cost(visible, evidence, mode)


@pytest.mark.parametrize("fps", [5, 10, 20, 24, 25, 30, 50, 60, 120])
def test_anomaly_episodes_survive_high_frame_rates(fps):
    monitor = TrafficAnomalyMonitor()
    for i in range(6 * fps):
        t = i / fps
        monitor.update("test", t, [
            dict(track_id=1, class_id=2, x_m=10., y_m=0.),
            dict(track_id=2, class_id=2, x_m=10. + 10. * min(t, 2.), y_m=3.),
        ])
    braking = [e for e in monitor.events if e.kind == "SUDDEN_HARD_BRAKING"]
    assert len(braking) == 1 and braking[0].involved_track_ids == (2,)
    assert any(e.kind == "STOPPED_VEHICLE_IN_LANE" and e.involved_track_ids == (1,)
               for e in monitor.events)


def test_sensor_interpolates_crossings_and_dwell_at_boundaries():
    sensor = VirtualTrafficSensorArray((VirtualZone("line", 0., 20., -2., 2., 10.),))
    sensor.update(0., [dict(track_id=1, class_id=2, x_m=8., y_m=-12.)])
    sensor.update(1., [dict(track_id=1, class_id=2, x_m=20., y_m=0.)])
    row = sensor.summary()["line"]
    assert row["screenline_crossings_fwd"] == 0
    assert row["mean_vehicle_dwell_s"] == pytest.approx(1 / 6)
    sensor.update(2., [dict(track_id=1, class_id=2, x_m=0., y_m=3.)])
    row = sensor.summary()["line"]
    assert row["screenline_crossings_rev"] == 1
    assert row["mean_vehicle_dwell_s"] == pytest.approx(5 / 6)


def test_proximity_trigger_reports_metres_when_ttc_outside_threshold():
    from drivesense.analytics.road_intelligence import TrafficAnomalyMonitor
    monitor = TrafficAnomalyMonitor()
    # At t=1 separation is 3.5m and relative speed is 0.3 m/s.
    # Contact in 5s is outside the 2.5s gate. Only proximity triggered.
    for t in [0., 1.]:
        monitor.update("a", t, [
            dict(track_id=1, class_id=2, x_m=3. * t, y_m=0.),
            dict(track_id=2, class_id=0, x_m=3.8 + 2.7 * t, y_m=0.),
        ])
    assert [(e.unit, e.peak_value) for e in monitor.events] == [("m", 3.5)]


def test_exact_screenline_corner_counts_in_both_directions():
    sensor = VirtualTrafficSensorArray((VirtualZone("r", -3., 4., -2., 5., 0.),))
    for t, (x, y) in enumerate([(-15., -25.), (43., 91.), (-15., -25.)]):
        sensor.update(t, [dict(track_id=1, class_id=2, x_m=x, y_m=y)])
    row = sensor.summary()["r"]
    assert row["screenline_crossings_fwd"] == row["screenline_crossings_rev"] == 1


def test_event_cleanup_cannot_reopen_another_sequence():
    m = TrafficAnomalyMonitor()
    pair = [dict(track_id=1, class_id=2, x_m=2., y_m=0.),
            dict(track_id=2, class_id=0, x_m=2., y_m=1.)]
    m.update("a", 0., pair)
    m.update("b", .1, [])
    m.expire_before(-1.)
    m.update("b", .2, pair)
    assert [(e.event_id, e.sequence) for e in m.events] == [(1, "a"), (2, "b")]


def test_churn_window_is_independent_of_motion_cleanup():
    def frame(ids):
        return [dict(track_id=i, class_id=2, x_m=10., y_m=0.) for i in ids]

    batch, live = TrafficAnomalyMonitor(), TrafficAnomalyMonitor()
    for monitor in (batch, live):
        for i in range(10):
            monitor.update("a", i * .1, frame([1]))
    live.expire_before(2.)
    for monitor in (batch, live):
        monitor.update("a", 4., frame(range(1, 10)))
        assert monitor.events[-1].peak_value == 8.
        for i in range(25):
            monitor.update("a", 5. + i, [])
        monitor.update("a", 30., frame(range(1, 10)))
        assert monitor.events[-1].peak_value == 9.
    assert live.events == batch.events
