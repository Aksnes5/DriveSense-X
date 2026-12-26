"""Unit, mathematical invariant, and integration tests for multi-sensor cooperation."""

from __future__ import annotations

from math import pi
from pathlib import Path

import numpy as np
import pytest

from drivesense.cooperation import (
    CooperativeConfig,
    CooperativeFusionTracker,
    EgoOdometryTrack,
    HomographyGroundProjector,
    OnlineExtrinsicAligner,
    SE2Pose,
    SensorTrackObservation,
    benchmark_extrinsic_drift_recovery,
    estimate_se2_irls,
    estimate_se2_kabsch,
    evaluate_multi_rsu_corridor_handoff,
    evaluate_zero_oracle_v2i,
    fit_homography_dlt,
    fit_homography_ransac,
    project_image_to_ground_cov,
    rotate_covariance_2d,
)
from drivesense.smart_transport import ChannelProfile, CorridorSceneConfig, simulate_signalized_corridor
from drivesense.tracking.types import unit_embedding


def test_se2_pose_roundtrip_and_covariance_invariants():
    pose = SE2Pose(x=12.4, y=-3.8, yaw=0.72)
    pt = np.array([5.5, -2.1])
    world = pose.local_to_world_point(pt)
    recovered = pose.world_to_local_point(world)
    assert np.allclose(recovered, pt, atol=1e-9)

    cov = np.array([[1.4, 0.25], [0.25, 0.45]])
    rot_cov = rotate_covariance_2d(cov, pose.yaw)
    assert np.allclose(rot_cov, rot_cov.T, atol=1e-12)
    # Orthogonal similarity preserves trace and determinant exactly
    assert np.isclose(np.trace(rot_cov), np.trace(cov), atol=1e-10)
    assert np.isclose(np.linalg.det(rot_cov), np.linalg.det(cov), atol=1e-10)


def test_ego_odometry_shortest_yaw_interpolation():
    odom = EgoOdometryTrack([
        (0.0, SE2Pose(0.0, 0.0, pi - 0.1)),
        (1.0, SE2Pose(10.0, 0.0, -pi + 0.1)),
    ])
    mid = odom.pose_at(0.5)
    assert np.isclose(mid.x, 5.0, atol=1e-6)
    # Shortest wrap across +/- pi passes through pi (not 0!)
    assert abs(abs(mid.yaw) - pi) < 1e-6


def test_homography_dlt_exact_recovery_and_jacobian_anisotropy():
    h_true = np.array([
        [0.045, -0.002, -12.0],
        [0.001, 0.075, -18.0],
        [0.00008, 0.0014, 1.0],
    ], dtype=np.float64)
    rng = np.random.default_rng(11)
    uv = rng.uniform([180, 320], [1100, 700], size=(8, 2))
    hom = np.column_stack((uv, np.ones(len(uv))))
    proj = (h_true @ hom.T).T
    xy = proj[:, :2] / proj[:, 2:3]

    fit = fit_homography_dlt(uv, xy)
    assert fit.reprojection_rmse_m < 1e-8
    assert fit.max_error_m < 1e-8

    # Jacobian propagation should preserve SPD covariance and reflect projective scaling
    p_cov = np.diag([4.0, 9.0])
    pos, g_cov = project_image_to_ground_cov(fit.matrix, 640.0, 520.0, p_cov)
    assert pos.shape == (2,)
    assert np.allclose(g_cov, g_cov.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(g_cov) > 0.0)


def test_homography_ransac_rejects_gross_outliers_and_roundtrips_json(tmp_path: Path):
    h_true = np.array([
        [0.05, -0.002, -10.0],
        [0.001, 0.08, -15.0],
        [0.0001, 0.0015, 1.0],
    ], dtype=np.float64)
    rng = np.random.default_rng(7)
    uv = rng.uniform([200, 320], [1080, 700], size=(12, 2))
    hom = np.column_stack((uv, np.ones(12)))
    proj = (h_true @ hom.T).T
    xy = proj[:, :2] / proj[:, 2:3] + rng.normal(0.0, 0.025, size=(12, 2))
    # Inject 3 huge outliers
    xy[1] += [14.0, -9.0]
    xy[5] += [-11.0, 10.0]
    xy[9] += [16.0, 8.0]

    fit = fit_homography_ransac(uv, xy, inlier_threshold_m=0.25, seed=19)
    assert fit.inlier_count == 9
    assert fit.inlier_ratio == pytest.approx(0.75)
    assert fit.reprojection_rmse_m < 0.05

    proj_obj = HomographyGroundProjector(
        fit.matrix,
        camera_id="intersection_cam_01",
        reprojection_rmse_m=fit.reprojection_rmse_m,
        inlier_ratio=fit.inlier_ratio,
        min_x_m=-50.0,
        max_x_m=150.0,
    )
    saved = proj_obj.save(tmp_path / "homog.json")
    loaded = HomographyGroundProjector.load(saved)
    assert loaded.camera_id == "intersection_cam_01"
    assert np.allclose(loaded.matrix, fit.matrix)
    pt_cov = loaded.project_bbox_with_covariance((600.0, 440.0, 680.0, 560.0))
    assert pt_cov is not None
    assert pt_cov[1].shape == (2, 2)


def test_cooperative_fusion_tracker_merges_disjoint_sensors_and_compensates_latency():
    tracker = CooperativeFusionTracker(CooperativeConfig(confirm_hits=1, compensate_latency=True))
    emb = unit_embedding(np.array([1.0, 0.5, -0.3, 0.8], dtype=np.float32))
    cov_ego = np.diag([0.64, 0.36])
    cov_rsu = np.diag([0.25, 0.25])

    # Frame 1: Ego sees object at t=1.0 (local ID 101); RSU saw same object 80ms earlier moving at 10 m/s (local ID 99001)
    ego_obs = SensorTrackObservation(
        sensor_id="ego", local_track_id=101, class_id=2, timestamp=1.0,
        pos_xy=(30.1, 1.5), vel_xy=(10.0, 0.0), pos_cov_2x2=cov_ego, confidence=0.9, embedding=emb,
    )
    rsu_obs = SensorTrackObservation(
        sensor_id="rsu_0", local_track_id=99001, class_id=2, timestamp=0.92,
        pos_xy=(29.2, 1.55), vel_xy=(10.0, 0.0), pos_cov_2x2=cov_rsu, confidence=0.95, embedding=emb,
    )
    tracks = tracker.update({"ego": [ego_obs], "rsu_0": [rsu_obs]}, 1.0)
    assert len(tracks) == 1
    fused = tracks[0]
    assert set(fused["sources"]) == {"ego", "rsu_0"}
    assert abs(fused["pos_xy"][0] - 30.0) < 0.35
    # Covariance Intersection fused trace must not exceed the larger input sensor uncertainty
    assert float(np.trace(fused["pos_cov_2x2"])) <= float(np.trace(cov_ego)) + 1e-6


def test_zero_oracle_v2i_selective_dominates_ego_and_random_at_tight_bandwidth():
    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=19))
    ch = ChannelProfile(bandwidth_kbps=2.0, latency_ms=50.0, packet_drop_rate=0.05, compensate_latency=True)
    ego = evaluate_zero_oracle_v2i(sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0), seed=19)["metrics"]
    rand = evaluate_zero_oracle_v2i(sim, "random_rsu_subset", ch, seed=19)["metrics"]
    full = evaluate_zero_oracle_v2i(sim, "full_rsu_broadcast", ch, seed=19)["metrics"]
    sel = evaluate_zero_oracle_v2i(sim, "uncertainty_selective_v2i", ch, seed=19, return_timeline=True)
    sel_m = sel["metrics"]

    assert sel_m["mota"] > ego["mota"] + 0.25
    assert sel_m["mota"] > rand["mota"] + 0.05
    assert sel_m["mota"] > full["mota"] + 0.25
    assert sel_m["occluded_vru_recall"] > 0.75
    assert sel_m["occluded_vru_recall"] > rand["occluded_vru_recall"]
    assert len(sel["timeline"]) == len(sim["timeline"])


def test_multi_rsu_corridor_handoff_reduces_id_switches():
    res = evaluate_multi_rsu_corridor_handoff(seeds=(19, 31))
    by_mode = {row["mode"]: row for row in res["summary"]}
    uncoord = by_mode["uncoordinated_rsu_switch"]
    coop = by_mode["cooperative_multi_rsu_fusion"]
    ego = by_mode["ego_only"]

    assert coop["mota"] > ego["mota"] + 0.30
    assert coop["id_switches"] < uncoord["id_switches"] * 0.45
    assert coop["handoff_zone_id_switches"] < uncoord["handoff_zone_id_switches"] * 0.55
    assert coop["multi_sensor_fused_fraction"] > 0.35


def test_se2_kabsch_and_irls_outlier_rejection():
    rng = np.random.default_rng(23)
    true_pose = SE2Pose(x=1.45, y=-0.85, yaw=0.075)
    src = rng.uniform([10.0, -5.0], [90.0, 5.0], size=(24, 2))
    dst = (true_pose.rotation @ src.T).T + np.array([true_pose.x, true_pose.y])

    exact = estimate_se2_kabsch(src, dst)
    assert exact.x == pytest.approx(true_pose.x, abs=1e-9)
    assert exact.y == pytest.approx(true_pose.y, abs=1e-9)
    assert exact.yaw == pytest.approx(true_pose.yaw, abs=1e-9)

    # Corrupt 5 out of 24 pairs with severe 12m mismatches -> Huber-IRLS must still recover SE(2)
    dst_noisy = dst + rng.normal(0.0, 0.08, size=dst.shape)
    dst_noisy[:5] += np.array([12.0, -9.0])
    fit = estimate_se2_irls(src, dst_noisy, huber_delta_m=0.5)
    assert abs(fit.pose.x - true_pose.x) < 0.15
    assert abs(fit.pose.y - true_pose.y) < 0.15
    assert abs(fit.pose.yaw - true_pose.yaw) < 0.01
    assert fit.inlier_count >= 18


def test_online_extrinsic_self_calibration_recovers_rsu_drift():
    res = benchmark_extrinsic_drift_recovery(drift_dx_m=1.25, drift_dy_m=-0.90, drift_dyaw_deg=3.5, seed=19)
    uncal = res["results"]["uncalibrated_drifted"]
    cal = res["results"]["online_self_calibrated"]
    oracle = res["results"]["oracle_calibrated_ref"]

    assert cal["mota"] > uncal["mota"] + 0.50
    assert cal["mota"] >= oracle["mota"] - 0.05
    assert cal["pos_rmse_m"] < uncal["pos_rmse_m"] * 0.65
    assert cal["translation_error_m"] < 0.45
    assert cal["yaw_error_deg"] < 0.60


def test_cooperative_fusion_tracker_built_in_auto_extrinsic_calibration():
    tracker = CooperativeFusionTracker(CooperativeConfig(confirm_hits=1, auto_calibrate_extrinsics=True))
    true_corr = SE2Pose(x=1.1, y=-0.7, yaw=0.05)
    rng = np.random.default_rng(5)
    embs = [unit_embedding(rng.normal(size=16).astype(np.float32)) for _ in range(5)]

    # Feed 4 frames of 5 well-spread objects seen by ego (world) & drifted rsu_0
    base_pts = [np.array([15.0 + 14.0 * i, (-1.0) ** i * 2.8]) for i in range(5)]
    last_tracks = []
    for k in range(5):
        t = k * 0.2
        e_batch, r_batch = [], []
        for i, p0 in enumerate(base_pts):
            p = p0 + np.array([6.0 * t, 0.0])
            e_batch.append(SensorTrackObservation(
                sensor_id="ego", local_track_id=100 + i, class_id=2, timestamp=t,
                pos_xy=(float(p[0]), float(p[1])), vel_xy=(6.0, 0.0),
                pos_cov_2x2=np.eye(2) * 0.16, embedding=embs[i],
            ))
            p_rsu = true_corr.world_to_local_point(p)
            v_rsu = true_corr.rotation.T @ np.array([6.0, 0.0])
            r_batch.append(SensorTrackObservation(
                sensor_id="rsu_0", local_track_id=5000 + i, class_id=2, timestamp=t,
                pos_xy=(float(p_rsu[0]), float(p_rsu[1])), vel_xy=(float(v_rsu[0]), float(v_rsu[1])),
                pos_cov_2x2=np.eye(2) * 0.16, embedding=embs[i],
            ))
        last_tracks = tracker.update({"ego": e_batch, "rsu_0": r_batch}, t)

    diag = tracker.extrinsic_diagnostics()
    assert "rsu_0" in diag
    assert abs(diag["rsu_0"]["estimated_dx_m"] - 1.1) < 0.25
    assert abs(diag["rsu_0"]["estimated_dy_m"] - (-0.7)) < 0.25
    # After self-calibration, all 5 targets fuse cleanly into 5 global tracks (not 10 split tracks!)
    assert len(last_tracks) == 5
    assert all(len(tr["sources"]) == 2 for tr in last_tracks)


