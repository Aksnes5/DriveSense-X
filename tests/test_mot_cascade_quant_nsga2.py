"""Regression tests for Pillar O: ByteTrack Uncertainty Cascade MOT, Edge PTQ+Roofline, & NSGA-II 3D Pareto."""

from __future__ import annotations

import numpy as np

from drivesense.analytics import (
    benchmark_edge_quantization_and_roofline,
    compute_sqnr_db,
    quantize_dequantize_int8_per_channel_sym,
    quantize_dequantize_int8_per_tensor_asym,
)
from drivesense.smart_transport import (
    benchmark_nsga2_corridor_pareto,
    compute_hypervolume_3d,
    crowding_distance,
    fast_non_dominated_sort,
)
from drivesense.tracking import (
    bbox_iou_xywh,
    benchmark_bytetrack_uncertainty_cascade,
)


def test_bytetrack_uncertainty_cascade_beats_sort_and_bytetrack_under_blackout() -> None:
    """Two-stage ByteTrack recovers dips; Uncertainty+Appearance Cascade eliminates blackout IDSW."""
    a = np.array([10.0, 10.0, 4.0, 2.0])
    assert abs(bbox_iou_xywh(a, a) - 1.0) < 1e-9
    assert bbox_iou_xywh(a, np.array([50.0, 50.0, 4.0, 2.0])) == 0.0

    res = benchmark_bytetrack_uncertainty_cascade(n_frames=80, n_targets=10, seed=19)
    by_t = {r["tracker"]: r for r in res["summary"]}
    sort_r = by_t["sort_iou_high_only"]
    bt_r = by_t["bytetrack_two_stage"]
    ours = by_t["drivesense_uncertainty_cascade_ours"]

    # ByteTrack improves MOTA & IDF1 over SORT; Ours improves IDF1 over ByteTrack & eliminates IDSW!
    assert bt_r["MOTA"] > sort_r["MOTA"] + 0.05
    assert ours["IDF1"] > bt_r["IDF1"] + 0.10
    assert ours["IDF1"] >= 0.90
    assert ours["IDSW"] < bt_r["IDSW"]
    assert ours["IDSW"] <= 1


def test_edge_ptq_per_channel_int8_and_williams_roofline() -> None:
    """Per-channel symmetric INT8 beats per-tensor asymmetric on outlier channels & achieves 30Hz on Orin Nano."""
    rng = np.random.default_rng(5)
    W = rng.normal(0.0, 0.2, size=(16, 32))
    W[0, :] *= 12.0  # outlier channel
    w_pt, _, _ = quantize_dequantize_int8_per_tensor_asym(W)
    w_pc, _ = quantize_dequantize_int8_per_channel_sym(W, axis=0)
    assert compute_sqnr_db(W, w_pc) > compute_sqnr_db(W, w_pt) + 10.0

    res = benchmark_edge_quantization_and_roofline(seed=19)
    by_q = {r["scheme"]: r for r in res["quantization_summary"]}
    assert by_q["int8_per_channel_sym_ours"]["sqnr_db"] > by_q["int8_per_tensor_asym"]["sqnr_db"] + 2.0
    assert by_q["int8_per_channel_sym_ours"]["cosine_fidelity"] >= 0.999
    assert by_q["int8_per_channel_sym_ours"]["auroc_drop"] <= 0.01
    assert by_q["int8_per_channel_sym_ours"]["compression_ratio"] >= 3.5

    nano_fp32 = [r for r in res["roofline_summary"] if r["hardware"] == "jetson_orin_nano_8gb" and r["precision"] == "fp32"][0]
    nano_int8 = [r for r in res["roofline_summary"] if r["hardware"] == "jetson_orin_nano_8gb" and r["precision"] == "int8"][0]
    assert nano_fp32["meets_30hz_realtime"] is False
    assert nano_int8["meets_30hz_realtime"] is True
    assert res["orin_nano_int8_speedup_x"] >= 4.0


def test_nsga2_fast_sort_exact_3d_hypervolume_and_corridor_pareto() -> None:
    """Exact non-dominated sort & 3D hypervolume match analytical boxes; NSGA-II beats random & weighted-sum."""
    # Exact analytical 3D hypervolume of two points (1, 3, 2) and (3, 1, 2) wrt ref (5, 5, 5):
    # z-span = 5 - 2 = 3; 2D area = (5-1)*(5-3) + (5-3)*(3-1) = 8 + 4 = 12 -> HV = 36.0
    pts = np.array([[1.0, 3.0, 2.0], [3.0, 1.0, 2.0]], dtype=np.float64)
    hv = compute_hypervolume_3d(pts, np.array([5.0, 5.0, 5.0]))
    assert abs(hv - 36.0) < 1e-9

    # Non-dominated sort sanity check
    objs = np.array([[1.0, 5.0], [2.0, 2.0], [5.0, 1.0], [3.0, 3.0], [4.0, 4.0]])
    fronts = fast_non_dominated_sort(objs)
    assert sorted(fronts[0]) == [0, 1, 2]
    assert fronts[1] == [3]
    assert fronts[2] == [4]
    cd = crowding_distance(objs, fronts[0])
    assert np.isinf(cd[0]) and np.isinf(cd[2]) and cd[1] > 0.0

    res = benchmark_nsga2_corridor_pareto(seed=19)
    assert res["hv_gain_over_random_pct"] >= 10.0
    assert res["hv_gain_over_weighted_sum_pct"] >= 15.0
    assert res["knee_policy"]["co2_g_per_km"] < res["car_first_extreme"]["co2_g_per_km"] - 40.0
