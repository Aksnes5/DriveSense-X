"""Edge AI Post-Training Quantization (FP32/FP16/INT8) & Williams Roofline Hardware Performance Model.

Provides systems-level edge deployment verification directly supporting resource-constrained
roadside RSU & onboard autonomous vehicle compute budgets:
  1. **Exact Post-Training Quantization (PTQ) Kernels**:
     - IEEE-754 ``FP16`` cast fidelity;
     - **Per-Tensor Asymmetric INT8** (uniform affine ``uint8`` scale & zero-point);
     - **Per-Channel Symmetric INT8** (TensorRT / ONNX QDQ per-output-channel ``int8`` scales) —
       specifically preventing quantization collapse under heterogeneous channel dynamic ranges!
  2. **End-to-End Neural Fidelity Audit**: Evaluates SQNR (dB), output cosine similarity,
     logit MAE, and binary classification AUROC retention across a multi-layer temporal-association
     & uncertainty MLP with realistic multi-scale perception inputs.
  3. **Williams-Waterman-Patterson (CACM 2009) Roofline Hardware Model**: Computes exact FLOPs,
     memory traffic bytes, Arithmetic Intensity (FLOPs/Byte), ridge-point classification
     (``Memory-Bound`` vs ``Compute-Bound``), and attainable end-to-end frame latency across:
       - ``jetson_orin_nano_8gb`` (Edge RSU / Micro-AV)
       - ``jetson_agx_orin_64gb`` (Onboard AV Computer)
       - ``rtx_a6000_48gb`` (Server Evaluation / Digital-Twin Node)
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class HardwareProfile:
    """Published peak compute (TOPS/TFLOPS), DRAM bandwidth (GB/s), and Amdahl host/NMS floor."""

    name: str
    bw_gbps: float
    fp32_tflops: float
    fp16_tflops: float
    int8_tops: float
    tdp_watts: float
    host_overhead_ms: float


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "jetson_orin_nano_8gb": HardwareProfile("Jetson Orin Nano (15W)", 68.0, 2.5, 10.0, 20.0, 15.0, 3.8),
    "jetson_agx_orin_64gb": HardwareProfile("Jetson AGX Orin (60W)", 204.8, 10.6, 68.0, 136.0, 60.0, 1.8),
    "rtx_a6000_48gb": HardwareProfile("NVIDIA RTX A6000 (300W)", 768.0, 38.7, 154.8, 309.7, 300.0, 1.1),
}


def quantize_dequantize_fp16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 binary16 round-trip quantization."""
    return np.asarray(x, dtype=np.float16).astype(np.float64)


def quantize_dequantize_int8_per_tensor_asym(x: np.ndarray) -> tuple[np.ndarray, float, int]:
    """Exact affine asymmetric uint8 quantization ``q = clip(round(x/s) + z, 0, 255)``."""
    arr = np.asarray(x, dtype=np.float64)
    xmin = float(np.min(arr))
    xmax = float(np.max(arr))
    scale = max((xmax - xmin) / 255.0, 1e-12)
    zp = int(np.clip(round(-xmin / scale), 0, 255))
    q = np.clip(np.round(arr / scale) + zp, 0, 255).astype(np.int32)
    deq = scale * (q.astype(np.float64) - zp)
    return deq, scale, zp


def quantize_dequantize_int8_per_channel_sym(W: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Exact TensorRT-style symmetric per-output-channel int8 quantization ``q in [-127, 127]``."""
    arr = np.asarray(W, dtype=np.float64)
    reduce_axes = tuple(i for i in range(arr.ndim) if i != axis)
    max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
    scales = np.maximum(max_abs / 127.0, 1e-12)
    q = np.clip(np.round(arr / scales), -127, 127).astype(np.int32)
    deq = q.astype(np.float64) * scales
    return deq, scales.ravel()


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio in dB."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    a = np.asarray(approx, dtype=np.float64).ravel()
    sig_pow = float(np.sum(r * r))
    noise_pow = float(np.sum((r - a) ** 2))
    if noise_pow <= 1e-18:
        return 120.0
    return float(10.0 * np.log10(max(sig_pow, 1e-18) / noise_pow))


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    # Exact Mann-Whitney U statistic
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def roofline_stage_latency_ms(
    flops: float,
    weight_params: int,
    activation_elems: int,
    hw: HardwareProfile,
    precision: str,
    *,
    efficiency_factor: float = 0.65,
) -> dict[str, Any]:
    """Williams Roofline attainable performance & stage latency (ms) at FP32 / FP16 / INT8."""
    if precision == "fp32":
        bpe, peak_tops = 4, hw.fp32_tflops
    elif precision == "fp16":
        bpe, peak_tops = 2, hw.fp16_tflops
    elif precision == "int8":
        bpe, peak_tops = 1, hw.int8_tops
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    # Effective DRAM traffic (weights read + intermediate activation read/write)
    bytes_moved = float(weight_params * bpe + activation_elems * bpe)
    ai = flops / max(bytes_moved, 1.0)  # FLOPs / Byte
    peak_gflops = peak_tops * 1000.0 * efficiency_factor
    eff_bw_gbps = hw.bw_gbps * 0.80
    ridge_ai = peak_gflops / max(eff_bw_gbps, 1e-6)
    attainable_gflops = min(peak_gflops, eff_bw_gbps * ai)
    regime = "memory_bound" if ai < ridge_ai else "compute_bound"
    latency_ms = (flops / max(attainable_gflops * 1e9, 1.0)) * 1000.0
    return {
        "precision": precision,
        "arithmetic_intensity_flops_per_byte": round(ai, 2),
        "ridge_point": round(ridge_ai, 2),
        "regime": regime,
        "attainable_gflops": round(attainable_gflops, 1),
        "latency_ms": round(latency_ms, 3),
        "weight_mb": round((weight_params * bpe) / (1024.0 * 1024.0), 3),
    }


def benchmark_edge_quantization_and_roofline(*, seed: int = 19) -> dict[str, Any]:
    """Audit FP32/FP16/INT8 PTQ fidelity on a DriveSense-X temporal MLP + Roofline latency across 3 GPUs."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))

    # Build realistic 3-layer DriveSense-X Temporal-Association + Uncertainty MLP: 48 -> 128 -> 64 -> 1
    # Heterogeneous channel scales mimic real fused geometric + DINOv2 + Kalman uncertainty features!
    n_samples = 400
    X = rng.normal(0.0, 1.0, size=(n_samples, 48))
    X[:, :6] *= 4.5  # spatial / Mahalanobis scale channels
    X[:, 6:12] *= 0.25  # small normalized velocity channels

    W1 = rng.normal(0.0, 0.28, size=(128, 48))
    # Inject realistic outlier weight channels (common in Transformer/MLP projections -> tests per-channel vs per-tensor!)
    W1[:6, :] *= 7.5
    b1 = rng.normal(0.0, 0.05, size=128)
    W2 = rng.normal(0.0, 0.22, size=(64, 128))
    W2[:4, :] *= 6.0
    b2 = rng.normal(0.0, 0.04, size=64)
    W3 = rng.normal(0.0, 0.25, size=(1, 64))
    b3 = np.array([0.05], dtype=np.float64)

    def _forward(x_in: np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray, act_mode: str) -> np.ndarray:
        h1 = np.maximum(0.0, x_in @ w1.T + b1)
        if act_mode == "fp16":
            h1 = quantize_dequantize_fp16(h1)
        elif act_mode == "int8_asym":
            h1, _, _ = quantize_dequantize_int8_per_tensor_asym(h1)
        h2 = np.maximum(0.0, h1 @ w2.T + b2)
        if act_mode == "fp16":
            h2 = quantize_dequantize_fp16(h2)
        elif act_mode == "int8_asym":
            h2, _, _ = quantize_dequantize_int8_per_tensor_asym(h2)
        return (h2 @ w3.T + b3).ravel()

    logits_fp32 = _forward(X, W1, W2, W3, "fp32")
    # Synthetic ground-truth binary association labels correlated with true FP32 logits
    probs_true = 1.0 / (1.0 + np.exp(-np.clip(logits_fp32 / max(float(np.std(logits_fp32)), 1e-6) * 2.2, -20.0, 20.0)))
    y_true = (rng.random(n_samples) < probs_true).astype(np.int32)
    auroc_ref = _auroc_binary(y_true, logits_fp32)
    fp32_bytes = (W1.size + W2.size + W3.size) * 4

    quant_rows = []
    # 1. FP32 Baseline
    quant_rows.append({
        "scheme": "fp32_reference",
        "weight_bytes": fp32_bytes,
        "compression_ratio": 1.0,
        "sqnr_db": 120.0,
        "cosine_fidelity": 1.0,
        "logit_mae": 0.0,
        "auroc": round(auroc_ref, 4),
        "auroc_drop": 0.0,
    })

    # 2. IEEE-754 FP16
    l_fp16 = _forward(
        quantize_dequantize_fp16(X),
        quantize_dequantize_fp16(W1),
        quantize_dequantize_fp16(W2),
        quantize_dequantize_fp16(W3),
        "fp16",
    )
    cos16 = float(np.dot(logits_fp32, l_fp16) / (np.linalg.norm(logits_fp32) * np.linalg.norm(l_fp16) + 1e-12))
    au16 = _auroc_binary(y_true, l_fp16)
    quant_rows.append({
        "scheme": "fp16_half",
        "weight_bytes": fp32_bytes // 2,
        "compression_ratio": 2.0,
        "sqnr_db": round(compute_sqnr_db(logits_fp32, l_fp16), 2),
        "cosine_fidelity": round(cos16, 6),
        "logit_mae": round(float(np.mean(np.abs(logits_fp32 - l_fp16))), 5),
        "auroc": round(au16, 4),
        "auroc_drop": round(max(0.0, auroc_ref - au16), 5),
    })

    # 3. Naive Per-Tensor Asymmetric INT8 (vulnerable to outlier channel dynamic range!)
    w1_pt, _, _ = quantize_dequantize_int8_per_tensor_asym(W1)
    w2_pt, _, _ = quantize_dequantize_int8_per_tensor_asym(W2)
    w3_pt, _, _ = quantize_dequantize_int8_per_tensor_asym(W3)
    x_pt, _, _ = quantize_dequantize_int8_per_tensor_asym(X)
    l_pt = _forward(x_pt, w1_pt, w2_pt, w3_pt, "int8_asym")
    cos_pt = float(np.dot(logits_fp32, l_pt) / (np.linalg.norm(logits_fp32) * np.linalg.norm(l_pt) + 1e-12))
    au_pt = _auroc_binary(y_true, l_pt)
    quant_rows.append({
        "scheme": "int8_per_tensor_asym",
        "weight_bytes": (W1.size + W2.size + W3.size) + 24,
        "compression_ratio": round(fp32_bytes / ((W1.size + W2.size + W3.size) + 24), 2),
        "sqnr_db": round(compute_sqnr_db(logits_fp32, l_pt), 2),
        "cosine_fidelity": round(cos_pt, 6),
        "logit_mae": round(float(np.mean(np.abs(logits_fp32 - l_pt))), 5),
        "auroc": round(au_pt, 4),
        "auroc_drop": round(max(0.0, auroc_ref - au_pt), 5),
    })

    # 4. TensorRT-Style Per-Channel Symmetric INT8 Weights + Asymmetric INT8 Activations
    w1_pc, _ = quantize_dequantize_int8_per_channel_sym(W1, axis=0)
    w2_pc, _ = quantize_dequantize_int8_per_channel_sym(W2, axis=0)
    w3_pc, _ = quantize_dequantize_int8_per_channel_sym(W3, axis=0)
    l_pc = _forward(x_pt, w1_pc, w2_pc, w3_pc, "int8_asym")
    cos_pc = float(np.dot(logits_fp32, l_pc) / (np.linalg.norm(logits_fp32) * np.linalg.norm(l_pc) + 1e-12))
    au_pc = _auroc_binary(y_true, l_pc)
    scale_overhead = (W1.shape[0] + W2.shape[0] + W3.shape[0]) * 4
    pc_bytes = (W1.size + W2.size + W3.size) + scale_overhead
    quant_rows.append({
        "scheme": "int8_per_channel_sym_ours",
        "weight_bytes": pc_bytes,
        "compression_ratio": round(fp32_bytes / pc_bytes, 2),
        "sqnr_db": round(compute_sqnr_db(logits_fp32, l_pc), 2),
        "cosine_fidelity": round(cos_pc, 6),
        "logit_mae": round(float(np.mean(np.abs(logits_fp32 - l_pc))), 5),
        "auroc": round(au_pc, 4),
        "auroc_drop": round(max(0.0, auroc_ref - au_pc), 5),
    })

    # Part B: Williams Roofline Model across DriveSense-X 4 Pipeline Stages x 3 Real Hardware Targets
    # Stage specs: (stage_name, flops, weight_params, activation_elems)
    pipeline_stages = [
        ("detector_yolo11m_640", 68.0e9, 20_100_000, 38_000_000),
        ("selective_dinov2_4crops", 11.2e9, 22_000_000, 14_000_000),
        ("temporal_uncertainty_mlp", 0.08e9, 64_000, 1_200_000),
        ("st_dgcn_corridor_gnn", 0.14e9, 110_000, 1_800_000),
    ]

    roofline_summary = []
    for hw_key, hw in HARDWARE_PROFILES.items():
        for prec in ("fp32", "fp16", "int8"):
            stage_details = []
            tot_lat = 0.0
            tot_mb = 0.0
            for sname, fl, wp, ae in pipeline_stages:
                st = roofline_stage_latency_ms(fl, wp, ae, hw, prec)
                st["stage"] = sname
                stage_details.append(st)
                tot_lat += st["latency_ms"]
                tot_mb += st["weight_mb"]
            e2e_lat = tot_lat + hw.host_overhead_ms
            roofline_summary.append({
                "hardware": hw_key,
                "hardware_label": hw.name,
                "precision": prec,
                "gpu_compute_ms": round(tot_lat, 2),
                "host_nms_tracker_ms": hw.host_overhead_ms,
                "e2e_frame_latency_ms": round(e2e_lat, 2),
                "attainable_fps": round(1000.0 / max(e2e_lat, 1e-6), 1),
                "meets_30hz_realtime": bool(e2e_lat <= 33.33),
                "total_weight_mb": round(tot_mb, 2),
                "energy_mj_per_frame": round(hw.tdp_watts * e2e_lat, 1),
                "stages": stage_details,
            })

    # Speedup on Jetson Orin Nano FP32 -> INT8
    nano_fp32 = [r for r in roofline_summary if r["hardware"] == "jetson_orin_nano_8gb" and r["precision"] == "fp32"][0]
    nano_int8 = [r for r in roofline_summary if r["hardware"] == "jetson_orin_nano_8gb" and r["precision"] == "int8"][0]
    return {
        "protocol": "drivesense-edge-ptq-roofline-v1",
        "per_channel_sqnr_gain_db": round(quant_rows[3]["sqnr_db"] - quant_rows[2]["sqnr_db"], 2),
        "orin_nano_int8_speedup_x": round(nano_fp32["e2e_frame_latency_ms"] / max(nano_int8["e2e_frame_latency_ms"], 1e-6), 2),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "quantization_summary": quant_rows,
        "roofline_summary": roofline_summary,
    }
