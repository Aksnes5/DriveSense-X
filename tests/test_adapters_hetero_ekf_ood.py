"""Tests for KITTI/MOT/SUMO FCD Adapters, Heterogeneous OOSM-EKF & Byzantine CUSUM Sensor Quarantine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drivesense.analytics import run_multi_tracker_corridor_comparison
from drivesense.cooperation import (
    HeteroMeasurement,
    HeterogeneousOOSMEKF,
    benchmark_heterogeneous_oosm_fusion,
    radar_measurement_model,
)
from drivesense.datasets.adapters import (
    dsx_jsonl_to_kitti_tracking,
    dsx_jsonl_to_motchallenge,
    dsx_jsonl_to_sumo_fcd_xml,
    kitti_tracking_to_dsx_jsonl,
    motchallenge_to_dsx_jsonl,
    sumo_fcd_xml_to_dsx_jsonl,
)
from drivesense.storage import TelemetryStore
from drivesense.uncertainty import (
    CUSUMConfig,
    CrossSensorFaultIsolator,
    PageCUSUMDetector,
    benchmark_sensor_fault_quarantine,
)


def test_kitti_motchallenge_and_sumo_fcd_roundtrip_adapters(tmp_path: Path):
    base_jsonl = tmp_path / "base.tracks.jsonl"
    run_multi_tracker_corridor_comparison(n_frames=24, fps=5.0, seed=19, export_tracks_jsonl=base_jsonl)

    # 1. DriveSense -> KITTI -> DriveSense
    kitti_txt = tmp_path / "pred_kitti.txt"
    r_dk = dsx_jsonl_to_kitti_tracking(base_jsonl, kitti_txt)
    assert kitti_txt.is_file() and r_dk["rows_written"] > 50
    kitti_back = tmp_path / "from_kitti.tracks.jsonl"
    r_kd = kitti_tracking_to_dsx_jsonl(kitti_txt, kitti_back, sequence_name="kitti_0001")
    assert 22 <= r_kd["frames_written"] <= 24
    assert r_kd["track_observations_written"] == r_dk["rows_written"]

    # 2. DriveSense -> MOTChallenge -> DriveSense
    mot_txt = tmp_path / "pred_mot.txt"
    r_dm = dsx_jsonl_to_motchallenge(base_jsonl, mot_txt)
    assert mot_txt.is_file() and r_dm["rows_written"] == r_dk["rows_written"]
    mot_back = tmp_path / "from_mot.tracks.jsonl"
    r_md = motchallenge_to_dsx_jsonl(mot_txt, mot_back, sequence_name="MOT17-01")
    assert r_md["frames_written"] == r_kd["frames_written"] and r_md["track_observations_written"] == r_dm["rows_written"]

    # 3. DriveSense -> SUMO FCD XML -> DriveSense -> SQLite TelemetryStore ingestion!
    fcd_xml = tmp_path / "corridor.fcd.xml"
    r_ds = dsx_jsonl_to_sumo_fcd_xml(base_jsonl, fcd_xml)
    assert fcd_xml.is_file() and r_ds["timesteps_written"] == 24 and r_ds["entities_written"] > 50
    sumo_back = tmp_path / "from_sumo.tracks.jsonl"
    r_sd = sumo_fcd_xml_to_dsx_jsonl(fcd_xml, sumo_back, sequence_name="sumo_sim")
    assert r_sd["frames_written"] == 24 and r_sd["unique_actors"] >= 3

    # Verify SUMO-converted JSONL ingests cleanly into persistent SQLite TelemetryStore
    with TelemetryStore(tmp_path / "sumo.db") as store:
        ing = store.ingest_tracks_jsonl(sumo_back, run_label="sumo_roundtrip")
        assert ing["frames_count"] == 24 and ing["track_points_inserted"] > 50


def test_radar_polar_doppler_jacobian_matches_finite_differences():
    x = np.array([32.4, -4.7, 11.2, 1.35], dtype=np.float64)
    h0, jac = radar_measurement_model(x)
    assert h0.shape == (3,) and jac.shape == (3, 4)

    eps = 1e-6
    fd = np.zeros((3, 4), dtype=np.float64)
    for j in range(4):
        xp = x.copy()
        xm = x.copy()
        xp[j] += eps
        xm[j] -= eps
        hp, _ = radar_measurement_model(xp)
        hm, _ = radar_measurement_model(xm)
        fd[:, j] = (hp - hm) / (2.0 * eps)
    assert np.allclose(jac, fd, atol=1e-6, rtol=1e-5)


def test_heterogeneous_oosm_ekf_beats_camera_radar_and_naive_delayed():
    res = benchmark_heterogeneous_oosm_fusion(seeds=(19, 31, 47), rain_degradation=True)
    by_m = {r["fusion_mode"]: r for r in res["summary"]}
    cam = by_m["camera_only"]
    rad = by_m["radar_only_ekf"]
    naive = by_m["naive_delayed_fusion"]
    oosm = by_m["hetero_oosm_ekf_ours"]

    assert oosm["pos_rmse_m_mean"] < cam["pos_rmse_m_mean"] * 0.15
    assert oosm["pos_rmse_m_mean"] < rad["pos_rmse_m_mean"] * 0.45
    assert oosm["pos_rmse_m_mean"] < naive["pos_rmse_m_mean"] * 0.55
    assert oosm["vel_rmse_mps_mean"] < cam["vel_rmse_mps_mean"] * 0.25
    assert oosm["oosm_replays_mean"] >= 50.0


def test_page_cusum_and_byzantine_cross_sensor_fault_quarantine():
    det = PageCUSUMDetector(CUSUMConfig(nominal_mean=2.0, drift_slack_k=2.5, alarm_threshold_h=10.0))
    for _ in range(15):
        st = det.update(2.1)
        assert st["alarm"] is False
    # Inject abrupt spike
    alarmed = False
    for _ in range(5):
        if det.update(18.0)["alarm"]:
            alarmed = True
            break
    assert alarmed is True

    # Full 3-sensor fault injection benchmark
    res = benchmark_sensor_fault_quarantine(seeds=(19, 31, 47))
    assert res["pre_fault_false_alarm_rate"] == 0.0
    assert res["fault_isolation_success_rate"] == 1.0
    assert res["mean_detection_delay_frames"] <= 1.0
    assert res["quarantined_fusion_rmse_m"] < res["unmonitored_fusion_rmse_m"] * 0.40
