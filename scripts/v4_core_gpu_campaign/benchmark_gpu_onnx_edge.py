#!/usr/bin/env python3
"""Real RTX A6000 GPU & ONNX Runtime Latency, VRAM & Precision Deployment Profiler.

Profiles actual trained checkpoints produced by DriveSense-X V3 & V4:
  - YOLO11m@1280, YOLO11l@1280, RT-DETR-L@960 (FP32 vs FP16 CUDA + optional ONNX/TensorRT)
  - BDD-ResNetSE 5-Member OOD Ensemble (B = 1, 4, 8, 16 crop micro-batching on A6000)
  - BDD Social Attention Transformer (B = 1, 8, 32 road agents on A6000)

Strictly catches optional backend omissions (e.g., TensorRT or onnxruntime-gpu absent)
so the 48-hour campaign never aborts on optional export engines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.common import write_json


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [v4-edge-bench] {msg}", flush=True)


def _summarize_latencies(lat_ms: list[float], batch_size: int = 1) -> dict[str, float]:
    arr = np.asarray(lat_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    mean = float(np.mean(arr))
    return {
        "batch_size": int(batch_size),
        "mean_ms": round(mean, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "p99_ms": round(p99, 3),
        "fps": round(1000.0 / max(p50, 1e-6), 2),
        "items_per_sec": round((1000.0 * batch_size) / max(p50, 1e-6), 1),
    }


def _profile_ultralytics_detector(
    *,
    tag: str,
    weights: Path,
    kind: str,
    resolution: int,
    device: str,
    warmup: int = 8,
    iters: int = 40,
) -> dict[str, Any]:
    import gc
    import torch
    from ultralytics import RTDETR, YOLO

    dev = torch.device(device)
    dummy_img = np.random.default_rng(19).integers(0, 255, size=(720, 1280, 3), dtype=np.uint8)
    size_mb = round(weights.stat().st_size / (1024 * 1024), 2)

    out: dict[str, Any] = {
        "tag": tag,
        "kind": kind,
        "weights": str(weights),
        "size_mb": size_mb,
        "resolution": int(resolution),
        "precisions": {},
    }
    precisions = ("fp32", "fp16") if (kind == "yolo" and dev.type == "cuda") else (("fp32", "amp") if dev.type == "cuda" else ("fp32",))
    for prec in precisions:
        model = None
        try:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
            # Instantiate fresh Ultralytics predictor per precision to prevent cached dtype bleed
            model = YOLO(str(weights), task="detect") if kind == "yolo" else RTDETR(str(weights))
            use_half = prec == "fp16"
            use_amp = prec == "amp"
            for _ in range(warmup):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    model.predict(source=[dummy_img], imgsz=resolution, device=dev, half=use_half, verbose=False)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            lats: list[float] = []
            for _ in range(iters):
                t0 = time.perf_counter()
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    model.predict(source=[dummy_img], imgsz=resolution, device=dev, half=use_half, verbose=False)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                lats.append((time.perf_counter() - t0) * 1000.0)
            peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
            out["precisions"][prec] = {
                **_summarize_latencies(lats, batch_size=1),
                "peak_vram_mb": peak_vram_mb,
            }
            _log(f"Detector {tag} [{prec}]: p50={out['precisions'][prec]['p50_ms']} ms, p95={out['precisions'][prec]['p95_ms']} ms, VRAM={peak_vram_mb} MB")
        except Exception as exc:
            out["precisions"][prec] = {"error": str(exc)}
            _log(f"Detector {tag} [{prec}] skipped: {exc}")
        finally:
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    return out


def _profile_onnx_file(
    *,
    tag: str,
    onnx_path: Path,
    input_feed_fn,
    batch_sizes: tuple[int, ...],
    warmup: int = 8,
    iters: int = 40,
) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        return {"tag": tag, "onnx_path": str(onnx_path), "skipped": f"onnxruntime unavailable: {exc}"}

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active = sess.get_providers()
    batches: list[dict[str, Any]] = []
    for bs in batch_sizes:
        feed = input_feed_fn(bs)
        for _ in range(warmup):
            sess.run(None, feed)
        lats = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run(None, feed)
            lats.append((time.perf_counter() - t0) * 1000.0)
        batches.append(_summarize_latencies(lats, batch_size=bs))
    return {
        "tag": tag,
        "onnx_path": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "active_providers": active,
        "batches": batches,
    }


def run_gpu_onnx_edge_benchmark(
    *,
    output_dir: Path,
    device: str = "cuda:0",
    yolo11m_weights: Path | None = None,
    yolo11l_weights: Path | None = None,
    rtdetr_weights: Path | None = None,
    ood_onnx: Path | None = None,
    social_onnx: Path | None = None,
) -> dict[str, Any]:
    """Benchmark all available V3/V4 trained detectors and neural heads on real hardware."""
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    dev_name = torch.cuda.get_device_name(device) if device.startswith("cuda") and torch.cuda.is_available() else "CPU"
    detectors: dict[str, Any] = {}

    for tag, w_path, kind, res in (
        ("yolo11m_1280", yolo11m_weights, "yolo", 1280),
        ("yolo11l_1280", yolo11l_weights, "yolo", 1280),
        ("rtdetr_l_960", rtdetr_weights, "rtdetr", 960),
    ):
        if w_path is not None and w_path.is_file():
            detectors[tag] = _profile_ultralytics_detector(
                tag=tag, weights=w_path, kind=kind, resolution=res, device=device,
            )

    # Profile PyTorch FP16 + ONNX Runtime for newly trained OOD ResNet-SE & Social Attention Transformer
    onnx_profiles: dict[str, Any] = {}
    if ood_onnx is not None and ood_onnx.is_file():
        onnx_profiles["ood_resnet_se"] = _profile_onnx_file(
            tag="ood_resnet_se",
            onnx_path=ood_onnx,
            input_feed_fn=lambda bs: {"crop_rgb": np.random.randn(bs, 3, 96, 96).astype(np.float32)},
            batch_sizes=(1, 4, 8, 16),
        )
    if social_onnx is not None and social_onnx.is_file():
        onnx_profiles["social_attention_transformer"] = _profile_onnx_file(
            tag="social_attention_transformer",
            onnx_path=social_onnx,
            input_feed_fn=lambda bs: {
                "hist": np.random.randn(bs, 8, 7).astype(np.float32),
                "neighbors": np.random.randn(bs, 8, 7).astype(np.float32),
                "neighbor_mask": np.ones((bs, 8), dtype=np.bool_),
            },
            batch_sizes=(1, 8, 32),
        )

    result = {
        "protocol": "drivesense-v4-a6000-gpu-onnx-edge-profile-v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "hardware_name": dev_name,
        "detectors": detectors,
        "onnx_profiles": onnx_profiles,
    }
    write_json(output_dir / "v4_edge_profile_summary.json", result)
    _log(f"Saved A6000 GPU/ONNX profile -> {output_dir / 'v4_edge_profile_summary.json'}")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--yolo11m-weights", type=Path, default=None)
    p.add_argument("--yolo11l-weights", type=Path, default=None)
    p.add_argument("--rtdetr-weights", type=Path, default=None)
    p.add_argument("--ood-onnx", type=Path, default=None)
    p.add_argument("--social-onnx", type=Path, default=None)
    args = p.parse_args(argv)
    run_gpu_onnx_edge_benchmark(
        output_dir=args.output_dir,
        device=args.device,
        yolo11m_weights=args.yolo11m_weights,
        yolo11l_weights=args.yolo11l_weights,
        rtdetr_weights=args.rtdetr_weights,
        ood_onnx=args.ood_onnx,
        social_onnx=args.social_onnx,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
