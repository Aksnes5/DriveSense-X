"""Adversarial numerical stability and boundary-condition tests across all V3 subsystems."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drivesense.analytics import (
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
    process_tracks_jsonl_full_analytics,
)
from drivesense.cooperation import (
    CooperativeConfig,
    CooperativeFusionTracker,
    SE2Pose,
    SensorTrackObservation,
    estimate_se2_irls,
    fit_homography_dlt,
    project_image_to_ground_cov,
)
from drivesense.forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    collision_probability_horizon,
)
from drivesense.smart_transport import IntersectionConfig, simulate_signal_control
from drivesense.tracking.deadline_controller import (
    AdaptiveDeadlineController,
    DeadlineControllerConfig,
)


def test_cooperation_edge_cases_and_monotonic_guards():
    # Reject < 4 points in DLT
    with pytest.raises(ValueError):
        fit_homography_dlt(np.zeros((3, 2)), np.zeros((3, 2)))

    # Reject horizon pixel where w == 0
    h_hor = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, -360.0]])
    with pytest.raises(ValueError):
        project_image_to_ground_cov(h_hor, 640.0, 360.0, np.eye(2))

    # Empty sensor frames, track expiry, and non-monotonic timestamp rejection
    tracker = CooperativeFusionTracker(CooperativeConfig(confirm_hits=1, max_lost_seconds=1.0))
    obs = SensorTrackObservation(
        sensor_id="ego", local_track_id=1, class_id=2, timestamp=0.0,
        pos_xy=(20.0, 0.0), vel_xy=(5.0, 0.0), pos_cov_2x2=np.eye(2) * 0.25,
    )
    out0 = tracker.update({"ego": [obs]}, 0.0)
    assert len(out0) == 1
    assert tracker.update({"ego": [], "rsu_0": []}, 0.5) == []
    # Track expires after > 1.0s without updates
    assert tracker.update({"ego": []}, 1.6) == []
    assert len(tracker._tracks) == 0
    # Non-monotonic timestamp MUST raise ValueError
    with pytest.raises(ValueError):
        tracker.update({"ego": []}, 1.4)

    # 38% coherent severe outliers in estimate_se2_irls (9 outliers / 24 pairs)
    rng = np.random.default_rng(77)
    true_pose = SE2Pose(x=-1.3, y=0.95, yaw=-0.06)
    src = rng.uniform([15.0, -6.0], [95.0, 6.0], size=(24, 2))
    dst = (true_pose.rotation @ src.T).T + np.array([true_pose.x, true_pose.y]) + rng.normal(0.0, 0.06, size=(24, 2))
    dst[:9] += np.array([-18.0, 14.0])
    fit = estimate_se2_irls(src, dst, huber_delta_m=0.5, seed=7)
    assert abs(fit.pose.x - true_pose.x) < 0.20
    assert abs(fit.pose.y - true_pose.y) < 0.20
    assert abs(fit.pose.yaw - true_pose.yaw) < 0.015


def test_imm_forecasting_stationary_short_history_and_long_horizon_spd():
    imm = IMMForecaster(meas_noise_std=0.25)

    # 1. Completely stationary vehicle (zero speed -> no NaN in curvature estimator!)
    ts_stat = np.arange(8, dtype=np.float64) * 0.2
    pos_stat = np.tile(np.array([15.0, -2.0]), (8, 1))
    fc_stat = imm.forecast(ts_stat, pos_stat, horizon=12, dt_s=0.2)
    assert np.isfinite(fc_stat.combined_means).all()
    assert np.isfinite(fc_stat.combined_covariances).all()
    assert float(np.linalg.norm(fc_stat.combined_means[-1] - pos_stat[-1])) < 0.25

    # 2. Minimum 2-point history + long 25-step (5.0s) horizon keeps every covariance SPD
    fc_short = imm.forecast([0.0, 0.2], [[0.0, 0.0], [1.6, 0.1]], horizon=25, dt_s=0.2)
    for h in range(25):
        c = fc_short.combined_covariances[h]
        assert np.isfinite(c).all()
        assert np.all(np.linalg.eigvalsh(c) > 0.0)

    # 3. Calling conformal apply() before fit() raises clear ValueError
    cal = ConformalHorizonCalibrator()
    with pytest.raises(ValueError):
        cal.apply(fc_stat)

    # 4. Self-collision with identical forecast yields positive finite probability in (0, 1]
    self_risk = collision_probability_horizon(fc_stat, fc_stat, collision_radius_m=2.0)
    assert 0.2 < self_risk["max_collision_probability"] <= 1.0


def test_deadline_controller_cooling_recovery_and_zero_crop_windup_guard():
    ctrl = AdaptiveDeadlineController(DeadlineControllerConfig(
        target_deadline_ms=33.3, target_miss_rate=0.04, max_crops=16, min_crops=0,
        init_fixed_ms=11.0, init_per_crop_ms=3.0,
    ))
    rng = np.random.default_rng(19)

    # Phase 1 (0..49): hot GPU (21 ms base -> cap ~3)
    for _ in range(50):
        cap = ctrl.recommend_crop_cap()
        crops = min(cap, 6)
        ctrl.observe(executed_crops=crops, total_frame_ms=max(2.0, 21.0 + 3.0 * crops + float(rng.normal(0, 0.4))))
    cap_hot = ctrl.recommend_crop_cap()
    assert cap_hot <= 4

    # Phase 2 (50..99): GPU cools back down to 10.5 ms base -> VFF-RLS MUST reclaim crop headroom!
    for _ in range(50):
        cap = ctrl.recommend_crop_cap()
        crops = min(cap, 8)
        ctrl.observe(executed_crops=crops, total_frame_ms=max(2.0, 10.5 + 3.0 * crops + float(rng.normal(0, 0.4))))
    cap_cool = ctrl.recommend_crop_cap()
    assert cap_cool >= cap_hot + 2

    # Phase 3 (100..139): 40 consecutive empty-road zero-crop frames -> P covariance MUST remain finite & bounded!
    for _ in range(40):
        ctrl.observe(executed_crops=0, total_frame_ms=10.5 + float(rng.normal(0, 0.3)))
    assert np.isfinite(ctrl.p_mat).all()
    assert float(np.max(np.diag(ctrl.p_mat))) <= 60.0 + 1e-6

    # Tight remaining_budget_ms override clamps cleanly to 0; negative latency raises ValueError
    assert ctrl.recommend_crop_cap(remaining_budget_ms=5.0) == 0
    with pytest.raises(ValueError):
        ctrl.observe(executed_crops=2, total_frame_ms=-1.0)


def test_road_intelligence_and_signal_control_empty_and_invalid_boundaries(tmp_path: Path):
    # Corrupt JSONL header rejected cleanly
    bad = tmp_path / "bad.tracks.jsonl"
    bad.write_text('{"type": "not_tracks"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        process_tracks_jsonl_full_analytics(bad)

    # Empty frames handled without division-by-zero
    sensors = VirtualTrafficSensorArray()
    anomalies = TrafficAnomalyMonitor()
    smoother = GroundTrackSmoother()
    for k in range(5):
        sensors.update(k * 0.2, [], sequence="empty_seq")
        anomalies.update("empty_seq", k * 0.2, [])
    assert anomalies.summary()["total_anomalies"] == 0
    assert all(v["occupancy_ratio"] == 0.0 for v in sensors.summary().values())
    assert smoother.update(1, 0.0, 20.0, 0.0)[:2] == (20.0, 0.0)

    # Zero-VRU signalized intersection produces clean finite metrics (no NaN)
    cfg = IntersectionConfig(duration_s=120.0, vru_arrival_rate_ps=0.0, seed=19)
    res = simulate_signal_control("safety_aware_max_pressure", perception_mode="cooperative_v2i", cfg=cfg)
    assert res["metrics"]["total_vru_crossings"] == 0
    assert res["metrics"]["vru_violation_rate"] == 0.0
    assert np.isfinite(res["metrics"]["mean_delay_s_per_veh"])
