"""Tests for SQLite WAL TelemetryStore, Edge Hardware Roofline, 3GPP C-V2X AoI, Streaming SSE & DAG Tracklet Stitcher."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from drivesense.__main__ import parser, run
from drivesense.analytics import (
    StreamingRoadEngine,
    format_sse_event,
    run_multi_tracker_corridor_comparison,
    stream_tracks_jsonl_events,
)
from drivesense.cooperation import (
    AgeOfInformationMonitor,
    CV2XLinkConfig,
    GilbertElliottBurstChannel,
    TrackletGraphStitcher,
    TrackletStitchConfig,
    benchmark_tracklet_stitching,
    benchmark_v2x_congestion_and_aoi,
    cv2x_link_metrics,
    cv2x_path_loss_db,
    stitch_tracks_jsonl,
    stitch_tracks_records,
)
from drivesense.core import load_config
from drivesense.deployment_profiler import (
    HARDWARE_PROFILES,
    benchmark_edge_hardware_matrix,
    estimate_frame_profile,
    optimize_edge_deployment,
)
from drivesense.storage import TelemetryStore


def test_sqlite_telemetry_store_ingest_dedup_queries_and_csv(tmp_path: Path):
    jsonl = tmp_path / "corridor.tracks.jsonl"
    run_multi_tracker_corridor_comparison(n_frames=45, fps=5.0, seed=19, export_tracks_jsonl=jsonl)
    db_path = tmp_path / "telemetry.db"

    with TelemetryStore(db_path) as store:
        first = store.ingest_tracks_jsonl(jsonl, run_label="run_a")
        assert first["already_ingested"] is False
        assert first["frames_count"] == 45
        assert first["track_points_inserted"] > 100
        rid = int(first["run_id"])

        # Re-ingesting identical file SHA-256 deduplicates cleanly
        second = store.ingest_tracks_jsonl(jsonl, run_label="run_a_dup")
        assert second["already_ingested"] is True
        assert second["run_id"] == rid

        hm_all = store.query_spatial_heatmap(rid, nx=16, ny=8, class_group="all")
        hm_vru = store.query_spatial_heatmap(rid, nx=16, ny=8, class_group="vru")
        assert hm_all["total_points"] >= hm_vru["total_points"]
        assert len(hm_all["occupancy_grid"]) == 8
        assert len(hm_all["occupancy_grid"][0]) == 16

        # Parameterized anomaly filter (injection string must safely return empty)
        anoms = store.query_anomalies(rid)
        assert isinstance(anoms, list)
        inj = store.query_anomalies(rid, kind="' OR 1=1 --")
        assert inj == []

        runs = store.compare_runs()
        assert len(runs) == 1 and runs[0]["run_id"] == rid

        csv_out = tmp_path / "export.csv"
        exp = store.export_run_csv(rid, csv_out)
        assert csv_out.is_file() and exp["rows_exported"] == first["track_points_inserted"]


def test_edge_deployment_profiler_roofline_and_synthesized_config(tmp_path: Path):
    for hw in HARDWARE_PROFILES:
        opt = optimize_edge_deployment(hw, target_fps=25.0, avg_scene_objects=10)
        rec = opt["recommended_config"]
        assert rec["hardware"] == hw
        assert rec["total_p95_ms"] > 0.0
        assert rec["vram_mb"] > 0.0
        dl_cfg = rec["recommended_deadline_controller"]
        assert dl_cfg["target_deadline_ms"] == pytest.approx(40.0, abs=0.2)
        assert dl_cfg["init_per_crop_ms"] > 0.0

    # Faster hardware must yield strictly lower latency than lower-power edge node
    lat_a6000 = estimate_frame_profile("rtx_a6000", detector="yolo11m", resolution=960, precision="fp16", crops_per_frame=4)
    lat_nano = estimate_frame_profile("jetson_orin_nano", detector="yolo11m", resolution=960, precision="fp16", crops_per_frame=4)
    assert lat_a6000["total_p95_ms"] < lat_nano["total_p95_ms"]

    mat = benchmark_edge_hardware_matrix()
    assert len(mat["yolo11m_960_fp16_matrix"]) == 12

    # Synthesized deadline_controller config must load cleanly through drivesense.core.load_config
    opt_orin = optimize_edge_deployment("jetson_agx_orin", target_fps=30.0, avg_scene_objects=12)
    cfg_path = tmp_path / "edge_cfg.json"
    cfg_path.write_text(json.dumps({"deadline_controller": opt_orin["recommended_config"]["recommended_deadline_controller"]}), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.deadline_controller["target_deadline_ms"] == pytest.approx(33.33, abs=0.1)


def test_3gpp_cv2x_channel_and_aoi_scheduler_dominance():
    pl_near = cv2x_path_loss_db(20.0, nlos=False)
    pl_far = cv2x_path_loss_db(120.0, nlos=False)
    pl_nlos = cv2x_path_loss_db(120.0, nlos=True)
    assert pl_near < pl_far < pl_nlos

    m_light = cv2x_link_metrics(50.0, num_connected_vehicles=10, per_vehicle_kbps=3.0)
    m_heavy = cv2x_link_metrics(50.0, num_connected_vehicles=70, per_vehicle_kbps=9.0)
    assert m_heavy["cbr"] > m_light["cbr"]
    assert m_heavy["expected_pdr"] < m_light["expected_pdr"]
    assert m_heavy["expected_latency_ms"] > m_light["expected_latency_ms"]

    ch = GilbertElliottBurstChannel(CV2XLinkConfig(), seed=19)
    for _ in range(80):
        ch.step_and_deliver(distance_m=50.0, num_connected_vehicles=20, per_vehicle_kbps=3.0)
    assert ch.steps == 80

    mon = AgeOfInformationMonitor(stale_init_ms=1000.0)
    mon.record_receipt(1, 200.0)
    assert mon.current_aoi_ms(1, 450.0) == 250.0
    assert mon.current_aoi_ms(99, 450.0) == 1000.0

    res = benchmark_v2x_congestion_and_aoi(vehicle_densities=(10, 45, 70), seeds=(19, 31))
    rows = res["rows"]
    for n_veh in (10, 45, 70):
        full = next(r for r in rows if r["connected_vehicles"] == n_veh and r["policy"] == "full_broadcast")
        rand = next(r for r in rows if r["connected_vehicles"] == n_veh and r["policy"] == "random_compact")
        ours = next(r for r in rows if r["connected_vehicles"] == n_veh and r["policy"] == "uncertainty_aoi_selective")
        assert ours["occ_vru_p95_aoi_ms"] < rand["occ_vru_p95_aoi_ms"] < full["occ_vru_p95_aoi_ms"]
        assert ours["occ_vru_stale_gt_500ms_rate"] < rand["occ_vru_stale_gt_500ms_rate"]


def test_streaming_road_engine_and_sse_formatting(tmp_path: Path):
    eng = StreamingRoadEngine(window_s=6.0)
    last_ev = None
    for k in range(12):
        rec = {
            "sequence": "live_stream",
            "frame_index": k,
            "timestamp": k * 0.2,
            "ego_state": {"x_m": 0.0, "y_m": 0.0, "vx_mps": 12.0, "vy_mps": 0.0},
            "tracks": [
                {"track_id": 1, "class_id": 2, "x_m": 15.0 + 1.0 * k, "y_m": 0.1},
                {"track_id": 2, "class_id": 0, "x_m": 12.0, "y_m": 2.5 - 0.2 * k},
            ],
        }
        last_ev = eng.ingest_frame(rec)
    assert last_ev is not None
    assert last_ev["event_seq"] == 12
    assert last_ev["rolling_edie"]["flow_vph"] > 0.0
    assert last_ev["rss_safety"]["rss_compliant"] is False

    sse = format_sse_event({"ok": True}, event_name="telemetry", event_id=7)
    assert "id: 7\nevent: telemetry\ndata: {\"ok\":true}\n\n" == sse

    # Verify JSONL file streaming helper
    jsonl = tmp_path / "mini.tracks.jsonl"
    run_multi_tracker_corridor_comparison(n_frames=20, fps=5.0, seed=19, export_tracks_jsonl=jsonl)
    events = list(stream_tracks_jsonl_events(jsonl, max_frames=10))
    assert len(events) == 10
    assert events[-1]["event_seq"] == 10


def test_tracklet_graph_stitcher_merges_occluded_fragments_and_cli(tmp_path: Path):
    # Construct two fragmented halves of the same vehicle across a 1.0s occlusion gap + unrelated clutter
    records = []
    for f in range(30):
        t = f * 0.2
        tracks = []
        if f <= 9:
            tracks.append({"track_id": 10, "class_id": 2, "x_m": 5.0 + 6.0 * t, "y_m": 0.0})
        elif f >= 15:
            tracks.append({"track_id": 42, "class_id": 2, "x_m": 5.0 + 6.0 * t, "y_m": 0.05})
        if 10 <= f <= 14:
            tracks.append({"track_id": 99, "class_id": 0, "x_m": 60.0, "y_m": 8.0})
        records.append({"sequence": "seq_a", "frame_index": f, "timestamp": t, "tracks": tracks})

    stitched, report = stitch_tracks_records(records, cfg=TrackletStitchConfig(max_gap_s=3.0))
    assert report["total_tracklets_before"] == 3
    assert report["total_tracks_after"] == 2
    assert report["total_merges"] == 1
    post_ids = {tr["track_id"] for rec in stitched for tr in rec["tracks"] if tr["class_id"] == 2}
    assert post_ids == {10}

    # Multi-seed occluded lane-swap benchmark proves appearance + kinematic synergy
    bench = benchmark_tracklet_stitching(seeds=(19, 31))
    by_m = {r["method"]: r for r in bench["rows"]}
    assert by_m["dag_stitch_kinematic_only"]["idf1_mean"] > by_m["online_fragmented_raw"]["idf1_mean"] + 0.15
    assert by_m["dag_stitch_kinematic_plus_appearance"]["idf1_mean"] > by_m["dag_stitch_kinematic_only"]["idf1_mean"]
    assert by_m["dag_stitch_kinematic_plus_appearance"]["idsw_mean"] < by_m["online_fragmented_raw"]["idsw_mean"] * 0.4

    # Verify real CLI entrypoints: stitch-tracklets (on real tracks.jsonl) -> store-ingest -> store-query -> optimize-edge
    real_in = tmp_path / "real_corridor.tracks.jsonl"
    real_out = tmp_path / "real_corridor_stitched.tracks.jsonl"
    run_multi_tracker_corridor_comparison(n_frames=35, fps=5.0, seed=19, export_tracks_jsonl=real_in)

    cli = parser()
    res_st = run(cli.parse_args(["stitch-tracklets", "--predictions", str(real_in), "--output", str(real_out)]))
    assert real_out.is_file() and res_st["n_sequences"] >= 1

    db_file = tmp_path / "cli.db"
    res_in = run(cli.parse_args(["store-ingest", "--db", str(db_file), "--predictions", str(real_out), "--label", "cli_test"]))
    assert res_in["run_id"] == 1
    res_q = run(cli.parse_args(["store-query", "--db", str(db_file), "--run-id", "1", "--heatmap"]))
    assert "heatmap" in res_q

    res_e = run(cli.parse_args(["optimize-edge", "--hardware", "jetson_agx_orin", "--target-fps", "30"]))
    assert res_e["recommended_config"]["hardware"] == "jetson_agx_orin"


def test_metric_tracks_match_direct_analytics_and_store(tmp_path):
    from drivesense.analytics import process_tracks_jsonl_full_analytics

    path = tmp_path / "metric.jsonl"
    rows = [{"type": "tracks", "version": 1}]
    for i in range(16):
        rows.append({
            "frame": {"index": i, "time_seconds": i / 5, "sequence": "one"},
            "tracks": [{"track_id": 1, "class_id": 2, "x_m": 10 + i, "y_m": 1.0}],
            "compute_ms": 10 + i,
        })
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    direct = process_tracks_jsonl_full_analytics(path)
    imm = direct["imm_forecasting_backtest"]
    assert imm["samples"] == 3
    with TelemetryStore(tmp_path / "runs.db") as store:
        store.ingest_tracks_jsonl(path)
        row, = store.list_runs()
        assert row["imm_ade_m"] == imm["ADE_m"]
        assert row["imm_cov90"] == imm["empirical_coverage"]
        assert row["mean_compute_ms"] == 17.5


def test_two_independent_connections_ingest_the_same_file_atomically(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    source = tmp_path / "one.jsonl"
    source.write_text('{"type":"tracks"}\n{"frame":{"index":0,"time_seconds":0},"tracks":[]}\n')
    db = tmp_path / "shared.db"
    at_insert = Barrier(2, timeout=5)

    def synchronize(sql):
        if sql.strip().startswith("INSERT INTO runs"):
            at_insert.wait()

    with TelemetryStore(db) as left, TelemetryStore(db) as right:
        # Both clients finish their preliminary reads before either inserts.
        for store in (left, right):
            store._conn.set_trace_callback(synchronize)
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda s: s.ingest_tracks_jsonl(source), (left, right)))
        assert not at_insert.broken
        assert sorted(r["already_ingested"] for r in results) == [False, True]
        assert results[0]["run_id"] == results[1]["run_id"]
        assert len(left.list_runs()) == 1
        assert right._conn.execute("SELECT count(*) FROM frames").fetchone()[0] == 1
