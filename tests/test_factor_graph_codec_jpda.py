"""Tests for SE(2) Factor Graph SLAM Calibration, ETSI CPM / SAE J2735 Wire Codecs & JPDA Clutter Tracking."""

from __future__ import annotations

from math import radians
from pathlib import Path

import numpy as np
import pytest

from drivesense.analytics import run_multi_tracker_corridor_comparison
from drivesense.cooperation import (
    BSMMessage,
    CPMMessage,
    CPMPerceivedObject,
    ObservationFactor,
    PriorPoseFactor,
    RelativePoseFactor,
    SE2FactorGraphOptimizer,
    SE2Pose,
    SPaTMessage,
    SPaTPhaseGroup,
    benchmark_multi_rsu_factor_graph_calibration,
    benchmark_v2x_wire_codecs,
    crc16_ccitt,
    decode_bsm,
    decode_cpm,
    decode_spat,
    encode_bsm,
    encode_cpm,
    encode_spat,
    encode_tracks_jsonl_to_cpm_stream,
    se2_between,
    se2_compose,
    se2_inverse,
)
from drivesense.tracking import JPDAConfig, MultiTargetRoadTracker, benchmark_jpda_vs_gnn_clutter


def test_se2_group_axioms_and_factor_graph_exact_recovery():
    a = SE2Pose(12.5, -4.3, radians(27.0))
    b = SE2Pose(-3.1, 8.2, radians(-14.0))
    inv_a = se2_inverse(a)
    ident = se2_compose(a, inv_a)
    assert abs(ident.x) < 1e-12 and abs(ident.y) < 1e-12 and abs(ident.yaw) < 1e-12
    rel = se2_between(a, b)
    rec_b = se2_compose(a, rel)
    assert abs(rec_b.x - b.x) < 1e-12 and abs(rec_b.y - b.y) < 1e-12 and abs(rec_b.yaw - b.yaw) < 1e-12

    # Clean 2-sensor factor graph recovers exact true pose from drifted init + computes marginal std
    true_p0 = SE2Pose(0.0, 0.0, 0.0)
    true_p1 = SE2Pose(30.0, 5.0, radians(6.0))
    lms = {i: (10.0 + 4.0 * i, (-1.0) ** i * 3.5) for i in range(6)}
    obs = []
    for lid, pt in lms.items():
        obs.append(ObservationFactor(0, lid, pt, sigma_m=0.1))
        z1 = se2_inverse(true_p1).local_to_world_point(pt)
        obs.append(ObservationFactor(1, lid, (float(z1[0]), float(z1[1])), sigma_m=0.1))
    opt = SE2FactorGraphOptimizer(huber_delta=3.0, robust_kernel="dcs", max_iterations=40)
    res = opt.optimize(
        {0: true_p0, 1: SE2Pose(31.2, 4.1, radians(1.5))},
        {lid: (pt[0] + 0.4, pt[1] - 0.3) for lid, pt in lms.items()},
        obs,
        fixed_pose_ids=(0,),
    )
    est1 = res["poses"][1]
    assert abs(est1.x - true_p1.x) < 1e-3
    assert abs(est1.y - true_p1.y) < 1e-3
    assert abs(est1.yaw - true_p1.yaw) < 1e-3
    assert res["final_cost"] < 1e-6
    assert 1 in res["pose_marginal_std"] and res["pose_marginal_std"][1]["sigma_x_m"] > 0.0


def test_multi_rsu_factor_graph_dominates_pairwise_chains_under_outliers():
    res = benchmark_multi_rsu_factor_graph_calibration(seeds=(19, 31, 47), outlier_fraction=0.22)
    by_m = {r["method"]: r for r in res["summary"]}
    assert by_m["pairwise_kabsch_chain"]["mean_trans_err_m"] > 1.5  # L2 breaks down under 22% outliers
    assert by_m["pairwise_huber_irls_chain"]["mean_trans_err_m"] < by_m["uncalibrated_initial"]["mean_trans_err_m"]
    assert by_m["joint_se2_factor_graph"]["mean_trans_err_m"] < by_m["pairwise_huber_irls_chain"]["mean_trans_err_m"] * 0.65
    assert by_m["joint_se2_factor_graph"]["mean_yaw_err_deg"] < by_m["pairwise_huber_irls_chain"]["mean_yaw_err_deg"] * 0.65


def test_v2x_binary_codecs_roundtrip_crc_and_tracks_jsonl_stream(tmp_path: Path):
    # Standard CRC-16/CCITT-FALSE check vector ("123456789" -> 0x29B1)
    assert crc16_ccitt(b"123456789") == 0x29B1

    # 1. BSM round-trip + bit-flip detection
    bsm = BSMMessage(station_id=42, timestamp_ms=123456, x_m=84.37, y_m=-3.52, vx_mps=13.45, vy_mps=-0.21, yaw_rad=0.123, accel_mps2=-3.85, hard_braking=True)
    raw_bsm = encode_bsm(bsm)
    assert len(raw_bsm) == 33
    dec_bsm = decode_bsm(raw_bsm)
    assert dec_bsm.station_id == 42 and dec_bsm.hard_braking is True
    assert abs(dec_bsm.x_m - bsm.x_m) <= 0.011 and abs(dec_bsm.accel_mps2 - bsm.accel_mps2) <= 0.011

    corrupted = bytearray(raw_bsm)
    corrupted[10] ^= 0x04
    with pytest.raises(ValueError, match="CRC-16"):
        decode_bsm(bytes(corrupted))

    # 2. SPaT round-trip
    spat = SPaTMessage(station_id=101, timestamp_ms=5000, groups=(
        SPaTPhaseGroup(1, "GREEN", 4.5, 11.2),
        SPaTPhaseGroup(2, "RED", 12.0, 20.0),
    ))
    dec_spat = decode_spat(encode_spat(spat))
    assert len(dec_spat.groups) == 2 and dec_spat.groups[0].state == "GREEN" and dec_spat.groups[1].state == "RED"

    # 3. CPM round-trip with INT8 quantized 16-D ReID
    vec = np.linspace(-1.0, 1.0, 16)
    vec = vec / np.linalg.norm(vec)
    cpm = CPMMessage(
        station_id=7, timestamp_ms=9800, sensor_x_m=50.0, sensor_y_m=8.0, sensor_yaw_rad=0.05,
        objects=(CPMPerceivedObject(12, 0, 0.91, 42.15, -1.83, 0.2, 1.4, 0.32, 0.28, -0.04, tuple(vec.tolist())),),
        include_reid_int8=True, reid_dim=16,
    )
    dec_cpm = decode_cpm(encode_cpm(cpm))
    assert len(dec_cpm.objects) == 1
    assert float(np.dot(vec, np.asarray(dec_cpm.objects[0].embedding))) > 0.999

    # 4. Real tracks.jsonl -> binary ETSI CPM stream
    jsonl = tmp_path / "demo.tracks.jsonl"
    bin_out = tmp_path / "demo.cpm.bin"
    run_multi_tracker_corridor_comparison(n_frames=25, fps=5.0, seed=19, export_tracks_jsonl=jsonl)
    stats = encode_tracks_jsonl_to_cpm_stream(jsonl, bin_out, include_reid_int8=False)
    assert bin_out.is_file() and stats["frames_encoded"] == 25 and stats["crc_verified_frames"] == 25
    assert stats["compression_ratio"] > 5.0
    assert stats["max_position_quantization_err_m"] <= 0.01

    bench = benchmark_v2x_wire_codecs()
    by_enc = {r["encoding"]: r for r in bench["rows"]}
    assert by_enc["etsi_cpm_binary_state_only"]["compression_vs_dense"] > 40.0
    assert by_enc["etsi_cpm_binary_int8_reid16"]["mean_reid_cosine_fidelity"] > 0.999


def test_jpda_beats_nn_and_gnn_in_heavy_clutter():
    # Single-step sanity check: JPDA marginal probabilities & PSD covariance
    tr = MultiTargetRoadTracker(mode="jpda", cfg=JPDAConfig())
    tr.initialize_tracks([(1, 0.0, 0.0, 5.0, 0.0), (2, 0.0, 2.0, 5.0, 0.0)])
    out = tr.step(np.array([[1.0, 0.05], [1.05, 1.95], [1.5, 1.0]]))
    assert set(out.keys()) == {1, 2}
    for t_obj in tr.tracks:
        eigvals = np.linalg.eigvalsh(t_obj.P)
        assert float(np.min(eigvals)) > 0.0

    # Multi-seed clutter benchmark proves JPDA dramatically cuts divergence & RMSE vs NN and GNN
    res = benchmark_jpda_vs_gnn_clutter(seeds=(19, 31, 47))
    by_m = {r["tracker_mode"]: r for r in res["summary"]}
    assert by_m["jpda"]["pos_rmse_m_mean"] < by_m["gnn"]["pos_rmse_m_mean"] * 0.55
    assert by_m["jpda"]["pos_rmse_m_mean"] < by_m["nn"]["pos_rmse_m_mean"] * 0.55
    assert by_m["jpda"]["track_purity_mean"] > by_m["gnn"]["track_purity_mean"] + 0.10
    assert by_m["jpda_star"]["pos_rmse_m_mean"] < by_m["gnn"]["pos_rmse_m_mean"] * 0.60
