"""Hardware roofline latency profiler and edge-deployment budget optimizer.

Anchors analytical compute / memory-bandwidth roofline modeling directly to DriveSense-X's
measured RTX A6000 empirical timings (YOLO11n@640 + DINOv2 ViT-B/14 batch scaling:
1/2/4/8 crops = 9.1 / 12.9 / 20.1 / 35.3 ms p95 FP32) to project realistic latency,
VRAM, energy-per-frame (mJ), and feasible ``AdaptiveDeadlineController`` priors across:
  - NVIDIA RTX A6000 (empirically measured reference anchor)
  - NVIDIA RTX 4060 Laptop GPU (mobile workstation)
  - NVIDIA Jetson AGX Orin 40W (autonomous vehicle / RSU edge box)
  - NVIDIA Jetson Orin Nano 15W (ultra-low-power roadside pole node)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor, isfinite
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    """Published peak compute, memory bandwidth, VRAM, and TDP specifications."""

    key: str
    name: str
    vram_gb: float
    mem_bw_gbps: float
    fp32_tflops: float
    fp16_tflops: float
    int8_tops: float
    tdp_watts: float
    kernel_launch_overhead_ms: float
    empirically_measured_anchor: bool = False


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "rtx_a6000": HardwareProfile(
        key="rtx_a6000",
        name="NVIDIA RTX A6000 (48 GB · Measured Anchor)",
        vram_gb=48.0,
        mem_bw_gbps=768.0,
        fp32_tflops=38.7,
        fp16_tflops=154.8,
        int8_tops=309.7,
        tdp_watts=300.0,
        kernel_launch_overhead_ms=3.2,
        empirically_measured_anchor=True,
    ),
    "rtx_4060_laptop": HardwareProfile(
        key="rtx_4060_laptop",
        name="NVIDIA RTX 4060 Laptop (8 GB · Mobile)",
        vram_gb=8.0,
        mem_bw_gbps=256.0,
        fp32_tflops=15.1,
        fp16_tflops=60.4,
        int8_tops=120.8,
        tdp_watts=115.0,
        kernel_launch_overhead_ms=3.8,
    ),
    "jetson_agx_orin": HardwareProfile(
        key="jetson_agx_orin",
        name="NVIDIA Jetson AGX Orin (64 GB · 40W Edge)",
        vram_gb=64.0,
        mem_bw_gbps=204.8,
        fp32_tflops=10.6,
        fp16_tflops=85.0,
        int8_tops=170.0,
        tdp_watts=40.0,
        kernel_launch_overhead_ms=4.5,
    ),
    "jetson_orin_nano": HardwareProfile(
        key="jetson_orin_nano",
        name="NVIDIA Jetson Orin Nano (8 GB · 15W Pole Node)",
        vram_gb=8.0,
        mem_bw_gbps=68.0,
        fp32_tflops=2.5,
        fp16_tflops=20.0,
        int8_tops=40.0,
        tdp_watts=15.0,
        kernel_launch_overhead_ms=5.8,
    ),
}

# Model workload specifications calibrated against measured A6000 FP32 latencies
DETECTOR_SPECS: dict[str, dict[str, float]] = {
    "yolo11n": {"gflops_640": 6.5, "weights_mb_fp32": 11.0, "a6000_fp32_640_ms": 6.8, "rel_ap50_gain": 0.0},
    "yolo11s": {"gflops_640": 21.5, "weights_mb_fp32": 38.0, "a6000_fp32_640_ms": 8.6, "rel_ap50_gain": 8.5},
    "yolo11m": {"gflops_640": 68.0, "weights_mb_fp32": 80.0, "a6000_fp32_640_ms": 12.2, "rel_ap50_gain": 16.0},
}

# Measured A6000 DINOv2 ViT-B/14 FP32 crop curve: 1/2/4/8 crops = 9.1 / 12.9 / 20.1 / 35.3 ms -> ~5.4ms + 3.72ms/crop
DINOV2_ANCHOR_FIXED_MS = 5.4
DINOV2_ANCHOR_PER_CROP_MS = 3.72
DINOV2_WEIGHTS_MB_FP32 = 346.0


def _effective_speedup(hw: HardwareProfile, precision: str, *, compute_intensity: float) -> float:
    """Compute roofline-bounded throughput ratio relative to RTX A6000 FP32."""
    anchor = HARDWARE_PROFILES["rtx_a6000"]
    if precision == "fp32":
        peak_ops = hw.fp32_tflops
        bytes_factor = 1.0
    elif precision == "fp16":
        peak_ops = hw.fp16_tflops
        bytes_factor = 0.52
    elif precision == "int8":
        peak_ops = hw.int8_tops
        bytes_factor = 0.30
    else:
        raise ValueError(f"Unsupported precision: {precision!r}. Choose fp32, fp16, or int8")

    # Roofline: attained perf = min(peak_compute, arithmetic_intensity * mem_bw)
    # Relative to A6000 FP32 baseline
    anchor_attained = min(anchor.fp32_tflops, compute_intensity * anchor.mem_bw_gbps / 1000.0)
    hw_attained = min(peak_ops, (compute_intensity / bytes_factor) * hw.mem_bw_gbps / 1000.0)
    # Apply realistic utilization efficiency (0.62–0.85 for TensorRT/PyTorch runtime overhead)
    eff = 0.85 if precision == "fp32" else (0.72 if precision == "fp16" else 0.62)
    return max(0.05, (hw_attained / max(anchor_attained, 1e-6)) * eff)


def estimate_frame_profile(
    hardware_key: str,
    *,
    detector: str = "yolo11m",
    resolution: int = 960,
    precision: str = "fp16",
    crops_per_frame: int = 4,
) -> dict[str, Any]:
    """Estimate p95 frame latency breakdown, VRAM, energy-per-frame, and bottleneck regime."""
    if hardware_key not in HARDWARE_PROFILES:
        raise ValueError(f"Unknown hardware profile: {hardware_key!r}. Choose from {sorted(HARDWARE_PROFILES)}")
    if detector not in DETECTOR_SPECS:
        raise ValueError(f"Unknown detector: {detector!r}. Choose from {sorted(DETECTOR_SPECS)}")
    if resolution not in (640, 960, 1280):
        raise ValueError("Resolution must be 640, 960, or 1280")
    crops = max(0, int(crops_per_frame))

    hw = HARDWARE_PROFILES[hardware_key]
    det = DETECTOR_SPECS[detector]
    res_scale = (resolution / 640.0) ** 2

    # Detector roofline (moderate arithmetic intensity ~ 45 FLOPs/byte)
    det_speedup = _effective_speedup(hw, precision, compute_intensity=45.0)
    det_compute_ms = (det["a6000_fp32_640_ms"] - 2.0) * res_scale / det_speedup
    detect_ms = hw.kernel_launch_overhead_ms + det_compute_ms

    # Tracking + Kalman + Hungarian CPU/lightweight overhead (scales mildly with host tier)
    track_ms = 1.6 if hw.tdp_watts >= 100 else (2.4 if hw.tdp_watts >= 35 else 3.8)

    # DINOv2 ViT-B/14 ReID encoder roofline (high arithmetic intensity ~ 85 FLOPs/byte in ViT MatMuls)
    reid_speedup = _effective_speedup(hw, precision, compute_intensity=85.0)
    if crops == 0:
        enc_fixed_ms = 0.0
        enc_per_crop_ms = 0.0
        encode_ms = 0.0
    else:
        enc_fixed_ms = (DINOV2_ANCHOR_FIXED_MS * 0.55) / max(0.35, min(2.2, reid_speedup)) + 0.6 * hw.kernel_launch_overhead_ms
        enc_per_crop_ms = DINOV2_ANCHOR_PER_CROP_MS / reid_speedup
        encode_ms = enc_fixed_ms + enc_per_crop_ms * crops

    total_p95_ms = detect_ms + track_ms + encode_ms
    max_fps = 1000.0 / max(total_p95_ms, 0.1)

    # VRAM estimation (weights + activation workspace)
    prec_bytes = 1.0 if precision == "fp32" else (0.55 if precision == "fp16" else 0.35)
    vram_mb = (det["weights_mb_fp32"] * prec_bytes + 180.0 * res_scale * prec_bytes) + (
        (DINOV2_WEIGHTS_MB_FP32 * prec_bytes + 140.0 + 18.0 * crops) if crops > 0 else 0.0
    )
    fits_vram = vram_mb <= hw.vram_gb * 1024.0 * 0.85

    # Active frame energy proxy (mJ/frame = average_power_W * frame_time_ms)
    avg_power_w = hw.tdp_watts * (0.72 if crops > 0 else 0.58)
    energy_mj = avg_power_w * total_p95_ms

    # Ridge point check: memory-bound vs compute-bound
    ridge_intensity = (hw.fp16_tflops if precision == "fp16" else hw.fp32_tflops) * 1000.0 / hw.mem_bw_gbps
    regime = "memory_bandwidth_bound" if 60.0 < ridge_intensity else "compute_bound"

    return {
        "model_type": "roofline_calibrated_from_a6000",
        "hardware": hw.key,
        "hardware_name": hw.name,
        "detector": detector,
        "resolution": resolution,
        "precision": precision,
        "crops_per_frame": crops,
        "detect_ms": round(detect_ms, 2),
        "track_ms": round(track_ms, 2),
        "encode_ms": round(encode_ms, 2),
        "per_crop_ms": round(enc_per_crop_ms if crops > 0 else DINOV2_ANCHOR_PER_CROP_MS / reid_speedup, 2),
        "fixed_overhead_ms": round(detect_ms + track_ms + (enc_fixed_ms if crops > 0 else 0.0), 2),
        "total_p95_ms": round(total_p95_ms, 2),
        "max_sustainable_fps": round(max_fps, 1),
        "vram_mb": round(vram_mb, 1),
        "fits_vram": fits_vram,
        "energy_mj_per_frame": round(energy_mj, 1),
        "bottleneck_regime": regime,
    }


def optimize_edge_deployment(
    hardware_key: str,
    *,
    target_fps: float = 30.0,
    avg_scene_objects: int = 12,
    selective_fraction: float = 0.35,
) -> dict[str, Any]:
    """Find feasible real-time configurations and synthesize calibrated DeadlineControllerConfig."""
    if not isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be finite and positive")
    deadline_ms = 1000.0 / float(target_fps)
    sel_crops = max(1, int(round(avg_scene_objects * selective_fraction)))

    candidates: list[dict[str, Any]] = []
    for det in ("yolo11n", "yolo11s", "yolo11m"):
        for res in (640, 960, 1280):
            for prec in ("fp32", "fp16", "int8"):
                for sched_name, crops in (
                    ("no_appearance", 0),
                    ("selective_uncertainty", sel_crops),
                    ("full_reid", avg_scene_objects),
                ):
                    prof = estimate_frame_profile(
                        hardware_key, detector=det, resolution=res, precision=prec, crops_per_frame=crops,
                    )
                    # Composite accuracy-utility score favoring stronger detector, higher resolution, and selective ReID
                    det_gain = DETECTOR_SPECS[det]["rel_ap50_gain"]
                    res_gain = 0.0 if res == 640 else (7.5 if res == 960 else 12.5)
                    reid_gain = 0.0 if crops == 0 else (3.8 if sched_name == "selective_uncertainty" else 4.0)
                    prec_pen = 0.0 if prec == "fp32" else (-0.2 if prec == "fp16" else -1.1)
                    quality_score = round(20.0 + det_gain + res_gain + reid_gain + prec_pen, 2)

                    feasible = prof["fits_vram"] and prof["total_p95_ms"] <= deadline_ms
                    # Compute exact recommended AdaptiveDeadlineController priors for this hardware/config
                    avail = deadline_ms - prof["fixed_overhead_ms"] - 2.0
                    max_safe_crops = max(0, int(floor(avail / max(prof["per_crop_ms"], 0.25))))
                    candidates.append({
                        **prof,
                        "scheduler": sched_name,
                        "quality_index": quality_score,
                        "deadline_ms": round(deadline_ms, 2),
                        "feasible": feasible,
                        "headroom_ms": round(deadline_ms - prof["total_p95_ms"], 2),
                        "recommended_deadline_controller": {
                            "target_deadline_ms": round(deadline_ms, 2),
                            "target_miss_rate": 0.03,
                            "max_crops": max_safe_crops,
                            "init_fixed_ms": prof["fixed_overhead_ms"],
                            "init_per_crop_ms": prof["per_crop_ms"],
                        },
                    })

    feasible_list = sorted(
        [c for c in candidates if c["feasible"]],
        key=lambda r: (-r["quality_index"], r["total_p95_ms"]),
    )
    best = feasible_list[0] if feasible_list else min(candidates, key=lambda r: r["total_p95_ms"])

    return {
        "protocol": "drivesense-edge-roofline-optimizer-v1",
        "hardware": asdict(HARDWARE_PROFILES[hardware_key]),
        "target_fps": target_fps,
        "deadline_ms": round(deadline_ms, 2),
        "total_candidates_evaluated": len(candidates),
        "feasible_count": len(feasible_list),
        "recommended_config": best,
        "top_feasible": feasible_list[:8],
    }


def benchmark_edge_hardware_matrix() -> dict[str, Any]:
    """Compare selective vs full ReID latency & energy across all 4 hardware tiers (30 FPS target)."""
    rows = []
    for hw_key in ("rtx_a6000", "rtx_4060_laptop", "jetson_agx_orin", "jetson_orin_nano"):
        for sched, crops in (("no_appearance", 0), ("selective_4_crops", 4), ("full_12_crops", 12)):
            p = estimate_frame_profile(hw_key, detector="yolo11m", resolution=960, precision="fp16", crops_per_frame=crops)
            rows.append({"scheduler": sched, **p})
    opt_by_hw = {
        hw_key: optimize_edge_deployment(hw_key, target_fps=30.0)["recommended_config"]
        for hw_key in HARDWARE_PROFILES
    }
    return {
        "protocol": "drivesense-edge-hardware-matrix-v1",
        "yolo11m_960_fp16_matrix": rows,
        "optimal_30fps_per_device": opt_by_hw,
    }
