"""Detector identity and replay contracts for versioned caches."""

import re
from dataclasses import asdict
from pathlib import Path

from .core import ExperimentConfig, local_file
from .datasets.common import digest_file, read_json


CACHE_VERSION = 2
MODEL_FIELDS = {"detector": "weights", "strong_detector": "strong_weights"}
BACKENDS = {".pt": "pytorch", ".pth": "pytorch", ".onnx": "onnxruntime", ".engine": "tensorrt"}


def detector_identity(path) -> dict:
    file = local_file(path, "detector artifact")
    backend = BACKENDS.get(file.suffix.lower())
    if backend is None:
        raise ValueError("Detector artifacts must use .pt, .pth, .onnx or .engine")
    return {"backend": backend, "sha256": digest_file(file)["sha256"]}


def source_contract(source, kind) -> dict:
    if kind == "camera":
        raise ValueError("A live camera cannot be used as a reproducible detection-cache source")
    return {"kind": kind, "name": Path(source).expanduser().resolve().name}


def detector_contract(cfg: ExperimentConfig, args) -> dict:
    if cfg.routing:
        raise ValueError("Cross-architecture routing is evaluated live; use separate fixed-detector caches")
    options = asdict(cfg.detector)
    for field in MODEL_FIELDS.values():
        options.pop(field)
    if options["rf_variant"] is None:
        options.pop("rf_variant")  # preserve every V1.1 cache contract for its supported detectors
    return {
        "detector": options, "precision": cfg.precision, "source": source_contract(args.source, args.source_kind),
        "fps_override": cfg.fps, "frame_stride": cfg.frame_stride, "seed": cfg.seed,
        "perturbation": cfg.perturbation, "batch_size": cfg.batch_size,
        "latency_budget_ms": cfg.latency_budget_ms, "gpu_memory_budget_mb": cfg.gpu_memory_budget_mb,
        "preprocessing": ("rgb-uint8-rfdetr-v1" if cfg.detector.kind == "rfdetr"
                          else "rgb-uint8-to-bgr-ultralytics-rect-false-v1"),
    }


def configured_identities(cfg: ExperimentConfig) -> dict:
    return {
        slot: detector_identity(value)
        for slot, field in MODEL_FIELDS.items()
        if (value := getattr(cfg.detector, field)) is not None
    }


def read_cache_pin(path: Path, cache_path: Path) -> dict:
    pin = read_json(path)
    if (
        not isinstance(pin, dict) or pin.get("version") != CACHE_VERSION
        or pin.get("sha256") != digest_file(cache_path)["sha256"]
    ):
        raise ValueError("Detection cache SHA-256 does not match its trusted pin")
    return pin


def validate_header(header, pin=None):
    if not isinstance(header, dict) or header.get("version") != CACHE_VERSION or header.get("type") != "detection_cache":
        raise ValueError("Unsupported detection cache format; regenerate a v2 cache")
    contract, models = header.get("contract"), header.get("detector_models")
    if not isinstance(contract, dict) or not isinstance(models, dict) or "detector" not in models:
        raise ValueError("Detection cache is missing its contract or model identities")
    for slot, value in models.items():
        if (
            slot not in MODEL_FIELDS or not isinstance(value, dict) or value.get("backend") not in BACKENDS.values()
            or not re.fullmatch(r"[0-9a-f]{64}", str(value.get("sha256", "")))
        ):
            raise ValueError(f"Invalid detection model identity: {slot}")
    if pin is not None and (pin.get("contract"), pin.get("detector_models")) != (contract, models):
        raise ValueError("Detection cache contract or model identity does not match its trusted pin")
    return contract, models
