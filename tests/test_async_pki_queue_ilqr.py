"""Regression tests for Pillar M: Async OS-Threaded Pipeline, V2X PKI+MBD Security, Stochastic Queueing, & iLQR."""

from __future__ import annotations

import hashlib

import numpy as np

from drivesense.cooperation import (
    CPMMessage,
    CPMPerceivedObject,
    SignedCPMPacket,
    V2XSecurityManager,
    benchmark_v2x_security_and_mbd,
)
from drivesense.planning import (
    ILQRConfig,
    KinematicBicycleILQR,
    benchmark_ilqr_closed_loop_disturbance,
    bicycle_step_and_jacobians,
)
from drivesense.runtime_async_pipeline import (
    BoundedLatestRingBuffer,
    benchmark_async_realtime_pipeline,
)
from drivesense.smart_transport import (
    benchmark_stochastic_queueing_and_cav_variance,
    hcm_akcelik_control_delay_s,
    mg1_pollaczek_khinchine_wait_s,
    webster_optimal_cycle_s,
)


def test_bounded_ring_buffer_and_async_realtime_pipeline() -> None:
    """Drop-oldest ring buffer keeps latest frame fresh and async adaptive pipeline beats sync & FIFO."""
    buf: BoundedLatestRingBuffer[int] = BoundedLatestRingBuffer(capacity=1, mode="drop_oldest")
    assert buf.put(1) and buf.put(2) and buf.put(3)
    assert buf.dropped_count == 2
    assert buf.get(timeout_s=0.1) == 3
    buf.close()
    assert buf.put(4) is False
    assert buf.get(timeout_s=0.05) is None

    res = benchmark_async_realtime_pipeline(seed=19, n_frames=40)
    by_arch = {r["architecture"]: r for r in res["summary"]}
    sync_r = by_arch["synchronous_single_thread"]
    fifo_r = by_arch["async_fifo_blocking"]
    ring_r = by_arch["async_ring_adaptive_ours"]

    # Adaptive ring-buffer async must dramatically beat sync & FIFO on both p95 AoI and timely rate
    assert ring_r["e2e_aoi_p95_ms"] < sync_r["e2e_aoi_p95_ms"] * 0.55
    assert ring_r["e2e_aoi_p95_ms"] < fifo_r["e2e_aoi_p95_ms"] * 0.65
    assert ring_r["timely_rate"] > sync_r["timely_rate"] + 0.25
    assert ring_r["frames_completed"] >= 25


def test_v2x_security_hmac_replay_physics_mbd_and_crl() -> None:
    """Crypto catches tamper/replay, physics MBD catches authenticated ghost VRUs & auto-revokes rogue RSU."""
    keys = {101: hashlib.sha256(b"k101").digest(), 202: hashlib.sha256(b"k202").digest()}
    mgr = V2XSecurityManager(keys, mbd_strike_limit=2)
    cpm = CPMMessage(
        station_id=101,
        timestamp_ms=10_000,
        sensor_x_m=40.0,
        sensor_y_m=-8.0,
        sensor_yaw_rad=0.0,
        objects=(CPMPerceivedObject(1, 2, 0.92, 25.0, 0.1, 8.0, 0.0),),
    )
    pkt = mgr.sign_cpm(cpm, nonce=1)
    ok = mgr.verify_and_decode(pkt, now_ms=10_050, ego_xy=(5.0, 0.0), ego_seen_objects_xy=[(25.0, 0.1)])
    assert ok["accepted"] is True

    # Replay duplicate nonce rejected
    dup = mgr.verify_and_decode(pkt, now_ms=10_100, ego_xy=(5.0, 0.0), ego_seen_objects_xy=[(25.0, 0.1)])
    assert dup["accepted"] is False and dup["reason"] == "REPLAY_DUPLICATE_NONCE"

    # Tampered payload rejected
    tampered = SignedCPMPacket(
        pkt.station_id, 2, pkt.tx_timestamp_ms, bytes([pkt.cpm_payload[0] ^ 0xFF]) + pkt.cpm_payload[1:], pkt.mac_tag
    )
    bad = mgr.verify_and_decode(tampered, now_ms=10_100, ego_xy=(5.0, 0.0), ego_seen_objects_xy=[(25.0, 0.1)])
    assert bad["accepted"] is False and bad["reason"] == "CRYPTO_HMAC_TAMPER"

    # Full 3-attack benchmark
    bench = benchmark_v2x_security_and_mbd(n_steps=70, seed=19)
    by_p = {r["security_profile"]: r for r in bench["summary"]}
    assert by_p["unsecured_v2x"]["phantom_emergency_brakes"] > 15
    assert by_p["crypto_hmac_replay_only"]["phantom_emergency_brakes"] >= 8
    ours = by_p["crypto_plus_physics_mbd_crl_ours"]
    assert ours["legit_acceptance_rate"] == 1.0
    assert ours["attack_rejection_rate"] == 1.0
    assert ours["phantom_emergency_brakes"] == 0
    assert ours["revoked_rogue_stations"] == 1


def test_stochastic_queueing_pk_hcm_and_webster() -> None:
    """M/G/1 Pollaczek-Khinchine matches Lindley Monte Carlo (R^2 > 0.98) and CAV variance cut saves >25% delay."""
    c_opt = webster_optimal_cycle_s(0.72, 12.0)
    assert 70.0 <= c_opt <= 95.0

    # HCM overflow delay must rise sharply past degree of saturation X=1.0
    d_under = hcm_akcelik_control_delay_s(500.0, 1900.0, 82.0, 37.0)
    d_over = hcm_akcelik_control_delay_s(1050.0, 1900.0, 82.0, 37.0)
    assert d_under["degree_of_saturation_x"] < 0.70
    assert d_over["degree_of_saturation_x"] > 1.15
    assert d_over["overflow_delay_d2_s"] > 50.0

    # Exact P-K formula: M/D/1 (cv=0) has exactly half the wait of M/M/1 (cv=1)
    w_mm1 = mg1_pollaczek_khinchine_wait_s(0.4, 2.0, 1.0)["mean_wait_s"]
    w_md1 = mg1_pollaczek_khinchine_wait_s(0.4, 2.0, 0.0)["mean_wait_s"]
    assert abs(w_md1 - 0.5 * w_mm1) < 1e-2

    bench = benchmark_stochastic_queueing_and_cav_variance(seed=19)
    assert bench["pk_monte_carlo_r2"] >= 0.98
    assert bench["cav_variance_delay_reduction_at_rho088_pct"] >= 25.0


def test_ilqr_analytical_jacobians_and_riccati_disturbance_rejection() -> None:
    """Analytical bicycle Jacobians match finite diffs to <1e-7 and Riccati feedback cuts disturbance RMSE >85%."""
    cfg = ILQRConfig()
    x = np.array([10.5, -0.7, 11.4, 0.18], dtype=np.float64)
    u = np.array([-0.9, 0.11], dtype=np.float64)
    _, A, B = bicycle_step_and_jacobians(x, u, dt=cfg.dt_s, wheelbase=cfg.wheelbase_m)
    eps = 1e-6
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = eps
        xp, _, _ = bicycle_step_and_jacobians(x + dx, u, dt=cfg.dt_s, wheelbase=cfg.wheelbase_m)
        xm, _, _ = bicycle_step_and_jacobians(x - dx, u, dt=cfg.dt_s, wheelbase=cfg.wheelbase_m)
        assert float(np.max(np.abs(A[:, j] - (xp - xm) / (2.0 * eps)))) < 1e-7
    for j in range(2):
        du = np.zeros(2)
        du[j] = eps
        xp, _, _ = bicycle_step_and_jacobians(x, u + du, dt=cfg.dt_s, wheelbase=cfg.wheelbase_m)
        xm, _, _ = bicycle_step_and_jacobians(x, u - du, dt=cfg.dt_s, wheelbase=cfg.wheelbase_m)
        assert float(np.max(np.abs(B[:, j] - (xp - xm) / (2.0 * eps)))) < 1e-7

    bench = benchmark_ilqr_closed_loop_disturbance()
    assert bench["tracking_error_reduction_pct"] >= 85.0
    by_m = {r["mode"]: r for r in bench["summary"]}
    assert by_m["ilqr_riccati_feedback_ours"]["lateral_tracking_rmse_m"] < 0.5
    assert by_m["ilqr_riccati_feedback_ours"]["min_obstacle_dist_m"] > 2.0
    assert by_m["open_loop_playback"]["lateral_tracking_rmse_m"] > 3.0
