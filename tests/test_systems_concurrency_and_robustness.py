"""Systems concurrency, fault-injection, and mathematical invariant stress tests.

Exercises production CS systems guarantees across DriveSense-X Core:
  1. SQLite WAL multi-threaded concurrent writers + readers (0 lock failures, exact durability).
  2. Multi-threaded ThreadingHTTPServer concurrent REST load across heavy/light endpoints.
  3. Exhaustive single-bit flip corruption fuzzing over binary ETSI TS 103 324 CPM CRC-16 frames.
  4. SO(3)/SE(3) Lie group orthogonality, analytical Jacobian parity, and pinhole round-trip exactness.
  5. Edie q = k * v_s conservation and DARE LQR closed-loop spectral stability across speeds.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import threading
from urllib.request import urlopen

import numpy as np
import pytest

from drivesense.cooperation import (
    CPMMessage,
    CPMPerceivedObject,
    PinholeIntrinsics,
    R_CAM_FROM_LIDAR_NOMINAL,
    T_CAM_FROM_LIDAR_NOMINAL,
    decode_cpm,
    encode_cpm,
    monocular_footpoint_to_lidar_xy,
    verify_se3_projection_jacobian,
)
from drivesense.cooperation.lidar_camera_extrinsic_calib import so3_exp
from drivesense.dashboard import create_dashboard_server
from drivesense.planning import DiscreteLQRLateralController, VehicleControlParams
from drivesense.smart_transport import (
    CorridorSceneConfig,
    TrajectorySample,
    edie_traffic_state,
    simulate_signalized_corridor,
)
from drivesense.storage import TelemetryStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sqlite_wal_concurrent_writers_and_readers(tmp_path: Path):
    """6 concurrent writer threads + 6 concurrent reader threads on a shared SQLite WAL TelemetryStore."""
    db_path = tmp_path / "stress_wal.db"
    with TelemetryStore(db_path) as store:
        # Seed 1 initial run so readers have immediate data
        seed_id = store.record_closed_loop_run(
            run_label="seed_run",
            sequence="seq_0",
            frame_rows=[(0, 0.0, 2, 1, 12.5), (1, 0.2, 2, 2, 13.1)],
            point_rows=[
                (0.0, 1, 2, 15.0, 1.8, 10.0, 0.92),
                (0.2, 1, 2, 17.0, 1.8, 10.0, 0.91),
                (0.0, 2, 0, 28.0, 3.2, 1.4, 0.88),
            ],
        )
        assert seed_id >= 1

        errors: list[Exception] = []
        written_ids: list[int] = []
        ids_lock = threading.Lock()

        def _writer(tid: int) -> None:
            try:
                for k in range(5):
                    rid = store.record_closed_loop_run(
                        run_label=f"w{tid}_r{k}",
                        sequence=f"seq_{tid}_{k}",
                        frame_rows=[(f, f * 0.2, 2, 2, 14.0 + k) for f in range(6)],
                        point_rows=[
                            (f * 0.2, 100 + tid, 2, 10.0 + f * 2.0, 1.5, 10.0, 0.90)
                            for f in range(6)
                        ],
                    )
                    with ids_lock:
                        written_ids.append(rid)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def _reader(tid: int) -> None:
            try:
                for _ in range(10):
                    runs = store.list_runs()
                    assert len(runs) >= 1
                    hm = store.query_spatial_heatmap(seed_id, nx=12, ny=6)
                    assert hm["total_points"] == 3
                    cmp_rows = store.compare_runs([seed_id])
                    assert len(cmp_rows) == 1
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(_writer, i) for i in range(6)] + [pool.submit(_reader, i) for i in range(6)]
            for fut in futs:
                fut.result()

        assert not errors, f"Concurrency errors: {errors}"
        assert len(written_ids) == 30
        assert len(set(written_ids)) == 30
        assert len(store.list_runs()) == 31  # 1 seed + 30 concurrent writes


def test_dashboard_threading_server_concurrent_load():
    """Fire 12 simultaneous HTTP requests across mixed endpoints against ThreadingHTTPServer."""
    server = create_dashboard_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        urls = [
            f"{base}/api/health",
            f"{base}/api/openapi.json",
            f"{base}/api/bdd_real_evidence",
            f"{base}/api/bdd_failures",
            f"{base}/api/calibration?pos_weight=0.068&threshold=0.35",
            f"{base}/api/path_tracking?speed=13.0&seed=42",
            f"{base}/api/edge_runtime_profiler",
            f"{base}/api/tensor_compiler?seed=42",
            f"{base}/api/camera_lidar_fusion?frames=2&seed=42",
            f"{base}/api/lidar_3d_detect?frames=2&seed=42",
            f"{base}/api/forecast?scenario=left_turn&scale=1.2",
            f"{base}/api/ad_corridor_e2e?mode=drivesense_full_integrated&seed=11",
        ]

        def _fetch(url: str) -> tuple[int, dict]:
            with urlopen(url, timeout=45) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(_fetch, urls))

        for url, (status, payload) in zip(urls, results):
            assert status == 200, f"Non-200 on {url}"
            assert isinstance(payload, dict) and "error" not in payload
    finally:
        server.shutdown()
        server.server_close()


def test_v2x_cpm_crc16_exhaustive_single_bit_corruption():
    """Flip EVERY SINGLE BIT of an encoded ETSI CPM frame and verify 100.0% CRC-16 rejection."""
    objs = (
        CPMPerceivedObject(
            object_id=7,
            class_id=0,
            confidence=0.92,
            x_m=92.4,
            y_m=3.15,
            vx_mps=0.25,
            vy_mps=1.42,
            cov_xx=0.18,
            cov_yy=0.22,
            cov_xy=-0.03,
            embedding=tuple([0.25] * 16),
        ),
        CPMPerceivedObject(
            object_id=12,
            class_id=2,
            confidence=0.87,
            x_m=64.2,
            y_m=1.75,
            vx_mps=11.4,
            vy_mps=0.02,
            cov_xx=0.31,
            cov_yy=0.19,
            cov_xy=0.01,
            embedding=tuple([-0.25] * 16),
        ),
    )
    for include_reid in (False, True):
        msg = CPMMessage(
            station_id=1001,
            timestamp_ms=42500,
            sensor_x_m=88.0,
            sensor_y_m=10.5,
            sensor_yaw_rad=-0.42,
            objects=objs,
            include_reid_int8=include_reid,
        )
        wire = encode_cpm(msg)
        decoded = decode_cpm(wire)
        assert decoded.station_id == 1001
        assert len(decoded.objects) == 2

        # Exhaustively flip EVERY bit in the frame — zero silent corruptions allowed!
        total_bits = len(wire) * 8
        for bit_idx in range(total_bits):
            corrupted = bytearray(wire)
            corrupted[bit_idx // 8] ^= 1 << (bit_idx % 8)
            with pytest.raises(ValueError):
                decode_cpm(bytes(corrupted))


def test_se3_lie_group_and_pinhole_projection_roundtrip_invariants():
    """Verify SO(3) group laws, SE(3) analytical Jacobian accuracy, and pinhole ground round-trip."""
    rng = np.random.default_rng(123)
    for _ in range(50):
        omega = rng.normal(0.0, 0.8, size=3)
        R = so3_exp(omega)
        assert float(np.max(np.abs(R.T @ R - np.eye(3)))) < 1e-12
        assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12

    jac_check = verify_se3_projection_jacobian(seed=19)
    assert jac_check["jacobian_check_passed"] is True
    assert jac_check["max_relative_jacobian_err"] < 1e-6

    # Exact pinhole projection -> ground-plane footpoint back-projection round-trip (< 1e-5 m error!)
    intr = PinholeIntrinsics()
    R = R_CAM_FROM_LIDAR_NOMINAL
    t = T_CAM_FROM_LIDAR_NOMINAL
    sensor_h = 1.75
    for _ in range(30):
        x_gt = float(rng.uniform(8.0, 45.0))
        y_gt = float(rng.uniform(-10.0, 10.0))
        p_lidar = np.array([x_gt, y_gt, -sensor_h], dtype=np.float64)
        p_cam = R @ p_lidar + t
        u = intr.fx * (p_cam[0] / p_cam[2]) + intr.cx
        v = intr.fy * (p_cam[1] / p_cam[2]) + intr.cy
        xy_rec = monocular_footpoint_to_lidar_xy(
            (u - 20.0, v - 40.0, u + 20.0, v),
            R,
            t,
            intr,
            sensor_height_m=sensor_h,
        )
        assert xy_rec is not None
        assert math.hypot(xy_rec[0] - x_gt, xy_rec[1] - y_gt) < 1e-5


def test_edie_fundamental_identity_and_dare_lqr_stability_invariants():
    """Verify exact Edie q = k * v_s identity across seeds and DARE LQR pole stability across 25 speeds."""
    for sd in (7, 19, 31, 47):
        sim = simulate_signalized_corridor(CorridorSceneConfig(seed=sd))
        samples: list[TrajectorySample] = []
        for frame in sim["timeline"]:
            t = float(frame["timestamp"])
            for ag in frame["agents"]:
                samples.append(
                    TrajectorySample(
                        track_id=ag.agent_id,
                        class_id=ag.class_id,
                        timestamp=t,
                        x_m=float(ag.x),
                        y_m=float(ag.y),
                    )
                )
        ed = edie_traffic_state(samples, x_min_m=0.0, x_max_m=150.0, t_min_s=0.0, t_max_s=18.0)
        residual = abs(ed.flow_vph - ed.density_vpkm * ed.space_mean_speed_kmh)
        assert residual < 1e-6

    lqr = DiscreteLQRLateralController(VehicleControlParams())
    for spd in np.linspace(2.5, 30.0, 25):
        K, rho = lqr.solve_dare_gain(float(spd))
        assert np.all(np.isfinite(K))
        assert 0.0 < rho < 0.995
