"""Real Wall-Clock CS Systems Microbenchmark: Vectorization, Spatial Indexing, Hungarian & Wire Codec.

Measures actual live CPU execution time (not analytical approximations) on four hot
autonomous-driving perception & communication kernels from the DriveSense-X codebase:
  1. **2D Pairwise IoU Matrix (`N x N`)**: Pure-Python scalar nested loop vs. SIMD-vectorized
     NumPy ``pairwise_iou`` across ``N = 10..150`` detections.
  2. **3D LiDAR Radius Neighbor Search (`N` points)**: Naive ``O(N^2)`` dense distance matrix
     vs. ``scipy.spatial.cKDTree`` ``O(N log N)`` spatial indexing (``dbscan_3d_kdtree``).
  3. **Hungarian Linear Assignment (`N x N`)**: Real ``scipy.optimize.linear_sum_assignment``
     scaling across ``N = 10..150`` active tracks.
  4. **Binary ETSI TS 103 324 CPM Wire Codec**: Real wall-clock ``encode_cpm`` + CRC-16 +
     ``decode_cpm`` latency and wire compression vs. JSON text encoding.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..cooperation.v2x_codec import CPMMessage, CPMPerceivedObject, decode_cpm, encode_cpm
from ..tracking.association import pairwise_iou


def _python_loop_pairwise_iou(a: list[tuple[float, float, float, float]], b: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Reference pure-Python nested O(N*M) scalar IoU loop (baseline for vectorization speedup)."""
    na, nb = len(a), len(b)
    out = np.zeros((na, nb), dtype=np.float64)
    for i in range(na):
        ax1, ay1, ax2, ay2 = a[i]
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for j in range(nb):
            bx1, by1, bx2, by2 = b[j]
            ix1 = ax1 if ax1 > bx1 else bx1
            iy1 = ay1 if ay1 > by1 else by1
            ix2 = ax2 if ax2 < bx2 else bx2
            iy2 = ay2 if ay2 < by2 else by2
            iw = ix2 - ix1
            ih = iy2 - iy1
            if iw > 0.0 and ih > 0.0:
                inter = iw * ih
                area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                denom = area_a + area_b - inter
                out[i, j] = inter / denom if denom > 0.0 else 0.0
    return out


def _bench_median_ms(fn, repeats: int = 5) -> float:
    """Warm up once and return median wall-clock latency in milliseconds."""
    fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms))


def run_cpu_systems_kernel_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run live CPU wall-clock microbenchmarks across IoU, 3D KD-Tree, Hungarian, and V2X CPM codec."""
    t_all = time.perf_counter()
    rng = np.random.default_rng(seed)

    # 1. Pairwise Box IoU: Pure-Python Loop vs Vectorized NumPy pairwise_iou
    iou_rows: list[dict[str, Any]] = []
    for n in (10, 25, 50, 100, 150):
        xs = rng.uniform(50.0, 1100.0, size=(n,))
        ys = rng.uniform(100.0, 620.0, size=(n,))
        ws = rng.uniform(35.0, 140.0, size=(n,))
        hs = rng.uniform(35.0, 120.0, size=(n,))
        boxes_a = [(float(x), float(y), float(x + w), float(y + h)) for x, y, w, h in zip(xs, ys, ws, hs)]
        boxes_b = [(float(x + 4.0), float(y + 3.0), float(x + w + 4.0), float(y + h + 3.0)) for x, y, w, h in zip(xs, ys, ws, hs)]
        arr_a = np.asarray(boxes_a, dtype=np.float64)
        arr_b = np.asarray(boxes_b, dtype=np.float64)

        ref = _python_loop_pairwise_iou(boxes_a, boxes_b)
        vec = pairwise_iou(arr_a, arr_b)
        max_diff = float(np.max(np.abs(ref - vec)))

        t_py = _bench_median_ms(lambda: _python_loop_pairwise_iou(boxes_a, boxes_b), repeats=4)
        t_np = _bench_median_ms(lambda: pairwise_iou(arr_a, arr_b), repeats=9)
        iou_rows.append(
            {
                "n_objects": n,
                "python_loop_ms": round(t_py, 4),
                "simd_numpy_ms": round(t_np, 4),
                "speedup_x": round(t_py / max(1e-6, t_np), 2),
                "max_numerical_diff": float(f"{max_diff:.2e}"),
            }
        )

    # 2. 3D LiDAR Radius Neighbor Query: Naive O(N^2) Distance Matrix vs cKDTree O(N log N)
    kdtree_rows: list[dict[str, Any]] = []
    eps_m = 0.85
    for n_pts in (200, 500, 1000, 2000, 3500):
        # Realistic clustered road points (vehicles + pedestrians scattered across 60m x 24m)
        n_clusters = max(6, n_pts // 80)
        centers = np.column_stack(
            [rng.uniform(5.0, 55.0, size=n_clusters), rng.uniform(-12.0, 12.0, size=n_clusters), rng.uniform(-1.0, 0.5, size=n_clusters)]
        )
        assign = rng.integers(0, n_clusters, size=n_pts)
        pts = centers[assign] + rng.normal(0.0, 0.65, size=(n_pts, 3))

        def _naive_radius() -> int:
            d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
            return int(np.sum(d2 <= eps_m * eps_m))

        def _kdtree_radius() -> int:
            tree = cKDTree(pts)
            nbrs = tree.query_ball_point(pts, r=eps_m)
            return sum(len(x) for x in nbrs)

        cnt_naive = _naive_radius()
        cnt_kd = _kdtree_radius()
        t_naive = _bench_median_ms(_naive_radius, repeats=3 if n_pts >= 2000 else 5)
        t_kd = _bench_median_ms(_kdtree_radius, repeats=5)
        naive_mem_mb = (n_pts * n_pts * 8) / (1024.0 * 1024.0)
        kdtree_rows.append(
            {
                "n_points": n_pts,
                "naive_o_n2_ms": round(t_naive, 3),
                "ckdtree_o_nlogn_ms": round(t_kd, 3),
                "speedup_x": round(t_naive / max(1e-6, t_kd), 2),
                "naive_matrix_mb": round(naive_mem_mb, 2),
                "exact_count_match": bool(cnt_naive == cnt_kd),
            }
        )

    # 3. Hungarian Linear Assignment Scaling (N x N)
    hungarian_rows: list[dict[str, Any]] = []
    for n in (10, 25, 50, 100, 150):
        cost = rng.uniform(0.0, 1.0, size=(n, n))
        t_h = _bench_median_ms(lambda: linear_sum_assignment(cost), repeats=9)
        hungarian_rows.append(
            {
                "n_tracks": n,
                "solve_ms": round(t_h, 4),
                "solve_us": round(t_h * 1000.0, 1),
            }
        )

    # 4. Binary ETSI CPM Wire Codec + CRC-16 vs JSON Text Throughput
    objs = tuple(
        CPMPerceivedObject(
            object_id=k + 1,
            class_id=0 if k % 3 == 0 else 2,
            confidence=0.91,
            x_m=15.0 + k * 4.2,
            y_m=-2.0 + (k % 3) * 2.5,
            vx_mps=8.5,
            vy_mps=0.1,
            cov_xx=0.22,
            cov_yy=0.18,
            cov_xy=0.01,
            embedding=tuple([0.25] * 16),
        )
        for k in range(10)
    )
    msg_compact = CPMMessage(
        station_id=1001, timestamp_ms=12340, sensor_x_m=88.0, sensor_y_m=10.5, sensor_yaw_rad=-0.35,
        objects=objs, include_reid_int8=False,
    )
    msg_reid = CPMMessage(
        station_id=1001, timestamp_ms=12340, sensor_x_m=88.0, sensor_y_m=10.5, sensor_yaw_rad=-0.35,
        objects=objs, include_reid_int8=True,
    )
    wire_compact = encode_cpm(msg_compact)
    wire_reid = encode_cpm(msg_reid)
    json_payload = json.dumps(
        {
            "station_id": 1001,
            "timestamp_ms": 12340,
            "objects": [
                {
                    "id": o.object_id, "cls": o.class_id, "conf": o.confidence,
                    "x": o.x_m, "y": o.y_m, "vx": o.vx_mps, "vy": o.vy_mps,
                    "cov": [o.cov_xx, o.cov_yy, o.cov_xy], "emb": list(o.embedding or ()),
                }
                for o in objs
            ],
        }
    ).encode("utf-8")

    n_iter_codec = 120
    t0 = time.perf_counter()
    for _ in range(n_iter_codec):
        b = encode_cpm(msg_compact)
        decode_cpm(b)
    cpm_rt_us = ((time.perf_counter() - t0) * 1e6) / n_iter_codec

    t0 = time.perf_counter()
    for _ in range(n_iter_codec):
        raw = json.dumps({"objs": [o.x_m for o in objs]}).encode("utf-8")
        json.loads(raw.decode("utf-8"))
    json_rt_us = ((time.perf_counter() - t0) * 1e6) / n_iter_codec

    codec_summary = {
        "n_objects_per_frame": len(objs),
        "json_bytes": len(json_payload),
        "cpm_compact_bytes": len(wire_compact),
        "cpm_with_int8_reid_bytes": len(wire_reid),
        "compression_ratio_compact_x": round(len(json_payload) / max(1, len(wire_compact)), 2),
        "compression_ratio_reid_x": round(len(json_payload) / max(1, len(wire_reid)), 2),
        "cpm_roundtrip_us": round(cpm_rt_us, 1),
        "cpm_throughput_msgs_per_sec": round(1e6 / max(1.0, cpm_rt_us), 0),
        "json_minimal_roundtrip_us": round(json_rt_us, 1),
    }

    return {
        "protocol": "drivesense-cpu-systems-kernel-bench-v1",
        "pairwise_iou_vectorization": iou_rows,
        "lidar_3d_spatial_indexing": kdtree_rows,
        "hungarian_assignment_scaling": hungarian_rows,
        "v2x_wire_codec_throughput": codec_summary,
        "headline_speedups": {
            "iou_simd_speedup_at_150_x": iou_rows[-1]["speedup_x"],
            "kdtree_speedup_at_3500_x": kdtree_rows[-1]["speedup_x"],
            "hungarian_50_tracks_us": next(r["solve_us"] for r in hungarian_rows if r["n_tracks"] == 50),
            "cpm_compression_x": codec_summary["compression_ratio_compact_x"],
        },
        "total_bench_runtime_ms": round((time.perf_counter() - t_all) * 1000.0, 1),
    }


__all__ = ["run_cpu_systems_kernel_benchmark"]
