"""Unit and mathematical invariant tests for the Smart Transportation (ITS) extension."""

from __future__ import annotations

from math import isclose, isinf
from pathlib import Path

import numpy as np
import pytest

from drivesense.datasets.common import json_line
from drivesense.smart_transport import (
    BirdEyeProjector,
    ChannelProfile,
    CorridorSceneConfig,
    TrajectorySample,
    braking_stopping_distance,
    compute_drac,
    compute_ttc,
    covariance_intersection_2d,
    edie_traffic_state,
    evaluate_v2i_policy,
    fit_greenshields_diagram,
    fit_triangular_diagram,
    lwr_shockwave_speed,
    project_tracks_jsonl_to_traffic_state,
    run_bandwidth_sweep,
    run_channel_degradation_sweep,
    simulate_signalized_corridor,
)
from scripts.smart_transport.run_smtr_benchmark import run_all as run_smtr_all


def test_edie_fundamental_identity_and_wardrop_inequality():
    # Two vehicles moving at different constant speeds (10 m/s and 20 m/s) across [0, 100m] for 10s
    samples = []
    for step in range(51):
        t = step * 0.2
        samples.append(TrajectorySample(track_id=1, class_id=2, timestamp=t, x_m=10.0 * t, y_m=0.0))
        samples.append(TrajectorySample(track_id=2, class_id=2, timestamp=t, x_m=20.0 * t, y_m=3.5))

    state = edie_traffic_state(samples, x_min_m=0.0, x_max_m=100.0, t_min_s=0.0, t_max_s=10.0)
    # Vehicle 1 traverses 100m in 10s; Vehicle 2 traverses 100m in 5s -> sum d = 200m, sum t = 15s
    assert isclose(state.total_distance_m, 200.0, rel_tol=1e-3)
    assert isclose(state.total_time_s, 15.0, rel_tol=1e-3)
    # Fundamental identity q = k * v_s
    assert isclose(state.flow_vph, state.density_vpkm * state.space_mean_speed_kmh, rel_tol=1e-6)
    # Space-mean speed = 200 / 15 m/s = 48.0 km/h
    assert isclose(state.space_mean_speed_kmh, 48.0, rel_tol=1e-3)
    # Wardrop's inequality: time-mean speed >= space-mean speed
    assert state.time_mean_speed_kmh >= state.space_mean_speed_kmh - 1e-6


def test_greenshields_triangular_fd_and_lwr_shockwave():
    # Exact triangular fundamental diagram: v_f=60, w=20, k_j=160 -> k_c=40, C=2400
    ks = np.array([10, 20, 30, 40, 60, 80, 100, 120, 140], dtype=float)
    qs = np.minimum(60.0 * ks, 20.0 * (160.0 - ks))
    tri = fit_triangular_diagram(ks, qs)
    assert tri.r_squared > 0.99
    assert isclose(tri.free_flow_speed_kmh, 60.0, rel_tol=0.05)
    assert isclose(tri.jam_density_vpkm, 160.0, rel_tol=0.05)
    assert isclose(tri.backward_wave_speed_kmh or 0.0, 20.0, rel_tol=0.08)

    # Exact Greenshields parabola
    qs_gs = 60.0 * ks * (1.0 - ks / 160.0)
    gs = fit_greenshields_diagram(ks, qs_gs)
    assert gs.r_squared > 0.999
    assert isclose(gs.free_flow_speed_kmh, 60.0, rel_tol=1e-3)
    assert isclose(gs.jam_density_vpkm, 160.0, rel_tol=1e-3)

    # LWR shockwave hitting red queue must propagate backward (< 0)
    u_shock = lwr_shockwave_speed(1200.0, 20.0, 0.0, 140.0)
    assert isclose(u_shock, -10.0, rel_tol=1e-6)


def test_safety_surrogates_ttc_drac_and_braking_distance():
    # Head-on / approaching vehicle 22m ahead closing at 10 m/s with R=2m -> TTC = (22-2)/10 = 2.0s
    ttc, d_min = compute_ttc((0.0, 0.0), (10.0, 0.0), (22.0, 0.0), (0.0, 0.0), collision_radius_m=2.0)
    assert isclose(ttc, 2.0, rel_tol=1e-4)
    assert d_min <= 2.0

    # Moving apart -> infinite TTC
    ttc_far, _ = compute_ttc((0.0, 0.0), (5.0, 0.0), (22.0, 0.0), (15.0, 0.0))
    assert isinf(ttc_far)

    # DRAC = (12 - 0)^2 / (2 * 24) = 3.0 m/s^2
    assert isclose(compute_drac(12.0, 0.0, 24.0), 3.0, rel_tol=1e-6)
    # Braking stopping distance at 12 m/s (t_react=0.6s, a=6.0 m/s^2) = 7.2 + 12.0 = 19.2m
    assert isclose(braking_stopping_distance(12.0, reaction_time_s=0.6, max_decel_mps2=6.0), 19.2, rel_tol=1e-6)


def test_birdeye_projector_and_tracks_jsonl_to_edie_state(tmp_path: Path):
    proj = BirdEyeProjector(image_width=1280, image_height=720)
    near = proj.project_bbox_footpoint((600, 420, 680, 560))
    far = proj.project_bbox_footpoint((620, 370, 660, 430))
    assert near is not None and far is not None
    assert far[0] > near[0]  # higher y_bottom (closer to horizon) maps to larger longitudinal distance

    # Write synthetic DriveSense-X tracks.jsonl moving away smoothly
    tr_path = tmp_path / "sample.tracks.jsonl"
    with tr_path.open("w", encoding="utf-8") as fh:
        fh.write(json_line({"type": "tracks", "version": 1, "manifest": {}}) + "\n")
        for idx in range(10):
            v_bot = 580.0 - idx * 14.0
            fh.write(json_line({
                "frame": {"sequence": "seq_a", "index": idx, "name": f"{idx:06d}.jpg", "time_seconds": idx * 0.2},
                "tracks": [{"track_id": 1, "class_id": 2, "bbox": [600.0, v_bot - 60.0, 680.0, v_bot], "confidence": 0.9}],
            }) + "\n")

    res = project_tracks_jsonl_to_traffic_state(tr_path, x_min_m=5.0, x_max_m=60.0)
    assert res["sequences_evaluated"] == 1
    assert res["mean_flow_vph"] > 0.0 and res["mean_density_vpkm"] > 0.0


def test_covariance_intersection_is_consistent_and_selective_v2i_beats_random_and_naive():
    # Covariance Intersection determinant must not exceed the larger input determinant
    cov_a = np.array([[1.0, 0.0], [0.0, 4.0]])
    cov_b = np.array([[4.0, 0.0], [0.0, 1.0]])
    mean_ci, cov_ci, w = covariance_intersection_2d(np.array([0.0, 0.0]), cov_a, np.array([1.0, 1.0]), cov_b)
    assert 0.0 <= w <= 1.0
    assert np.linalg.det(cov_ci) <= min(np.linalg.det(cov_a), np.linalg.det(cov_b)) + 1e-6
    assert np.isfinite(mean_ci).all()

    # Full corridor simulation
    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=19))
    tight_ch = ChannelProfile(bandwidth_kbps=2.0, latency_ms=50.0, packet_drop_rate=0.05, compensate_latency=True)
    ego = evaluate_v2i_policy(sim, "ego_only", tight_ch)["summary"]
    rand = evaluate_v2i_policy(sim, "random_rsu_subset", tight_ch)["summary"]
    sel = evaluate_v2i_policy(sim, "uncertainty_selective_v2i", tight_ch)["summary"]

    # Ego suffers real occlusion; Selective V2I substantially beats both Ego-Only and Equal-Bandwidth Random on occluded VRUs
    assert ego["occluded_vru_recall"] < 0.2
    assert sel["occluded_vru_recall"] > rand["occluded_vru_recall"] + 0.20
    assert abs(sel["edie_density_rel_error"]) < abs(ego["edie_density_rel_error"])

    # Latency compensation dramatically reduces RMSE under 200ms wireless delay
    lat_rows = run_channel_degradation_sweep(sim, latencies_ms=(0.0, 200.0), bandwidth_kbps=4.0)
    naive_200 = next(r for r in lat_rows if r["latency_ms"] == 200.0 and not r["compensate_latency"])
    comp_200 = next(r for r in lat_rows if r["latency_ms"] == 200.0 and r["compensate_latency"])
    assert comp_200["mean_pos_rmse_m"] < naive_200["mean_pos_rmse_m"] * 0.65


def test_smtr_benchmark_runner_generates_json_and_all_figures(tmp_path: Path):
    res = run_smtr_all(tmp_path, seeds=(19, 31))
    assert (tmp_path / "smtr_benchmark_results.json").is_file()
    assert res["seeds"] == [19, 31]
    for fig_key in (
        "fig_smtr1_fundamental_diagram_and_bias",
        "fig_smtr2_v2i_bandwidth_pareto",
        "fig_smtr3_channel_latency_and_safety",
        "fig_smtr4_spacetime_shockwave",
    ):
        assert Path(res["figures"][fig_key]["png"]).is_file()
        assert Path(res["figures"][fig_key]["pdf"]).is_file()


def test_benchmark_fails_early_on_missing_tracks_and_invalid_seeds(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_smtr_all(tmp_path, tracks_jsonl=tmp_path / "missing.jsonl")
    for seeds in [(), (19, 19)]:
        with pytest.raises(ValueError):
            run_smtr_all(tmp_path, seeds=seeds)
