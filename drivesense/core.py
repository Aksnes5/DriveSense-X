"""Configuration, frame contracts and measurement helpers."""

import hashlib
import json
import math
import os
import platform
import re
import sys
from dataclasses import asdict, dataclass, field, fields
from importlib import metadata
from pathlib import Path
from typing import Protocol

import numpy as np

from .datasets.common import digest_file, read_json


PACED_HARDWARE_PROTOCOL = "drivesense-paced-hardware-v1"


class ConfigurationError(ValueError):
    """An experiment request violated its configurable interface."""


class Encoder(Protocol):
    def __call__(self, frame_rgb: np.ndarray, detections: list) -> np.ndarray:
        """Return normalized embeddings with shape (len(detections), D)."""


@dataclass(frozen=True)
class Frame:
    """Contiguous RGB uint8 image (H,W,3), zero-based source position and seconds."""

    sequence: str
    index: int
    name: str
    timestamp: float
    image: np.ndarray

    def __post_init__(self):
        if not self.sequence or self.index < 0 or not math.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Invalid frame sequence, index or timestamp")
        if (
            self.image.ndim != 3 or self.image.shape[-1] != 3 or self.image.dtype != np.uint8
            or not self.image.flags.c_contiguous or min(self.image.shape[:2]) < 2
        ):
            raise ValueError("Frames must contain contiguous RGB uint8 images with shape (H,W,3)")


@dataclass(frozen=True)
class DetectorConfig:
    kind: str = "yolo"
    weights: str | None = None
    strong_weights: str | None = None
    class_space: str = "coco"
    resolution: int = 640
    confidence: float = 0.1
    iou: float = 0.7
    max_detections: int = 300
    adaptive_resolution: int | None = None
    small_object_fraction: float = 0.25
    small_object_area: float = 0.003
    strong_at_detections: int = 60
    rf_variant: str | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    run_profile: str = "demo"
    tracker: dict = field(default_factory=dict)
    tracker_kind: str = "adaptive"
    encoder_checkpoint: str | None = None
    association_checkpoint: str | None = None
    baseline_weights: str | None = None
    baseline_config: dict = field(default_factory=dict)
    device: str = "cpu"
    precision: str = "fp32"
    seed: int = 19
    frame_stride: int = 1
    fps: float | None = None
    queue_size: int = 0
    batch_size: int = 1
    latency_budget_ms: float | None = None
    gpu_memory_budget_mb: float | None = None
    camera_motion: str = "none"
    perturbation: dict = field(default_factory=dict)
    forecast: dict = field(default_factory=dict)
    routing: dict = field(default_factory=dict)
    refresh_encoder_checkpoint: str | None = None
    refresh_interval: int = 0
    refresh_uncertainty: float = .25
    refresh_budget: int = 8
    replay_fps: float | None = None
    replay_deadline_ms: float | None = None
    event_audit: bool = False
    association_memory_probe: bool = False
    association_calibration: dict = field(default_factory=dict)
    deadline_controller: dict = field(default_factory=dict)
    v2: dict = field(default_factory=dict)


def validate_replay(cfg):
    if (cfg.replay_fps is None) != (cfg.replay_deadline_ms is None):
        raise ConfigurationError("Paced replay requires both replay_fps and replay_deadline_ms")
    if cfg.replay_fps is not None:
        if not all(type(value) in (int, float) and math.isfinite(value) and value > 0
                   for value in (cfg.replay_fps, cfg.replay_deadline_ms)):
            raise ConfigurationError("Paced replay requires finite positive cadence and deadline")
        if cfg.batch_size != 1:
            raise ConfigurationError("Paced replay runs one scheduled frame per detector call")


def config_values(cls, data: dict) -> dict:
    if not isinstance(data, dict):
        raise ConfigurationError(f"{cls.__name__} must be an object")
    unknown = data.keys() - {item.name for item in fields(cls)}
    if unknown:
        raise ConfigurationError(f"Unknown {cls.__name__} fields: {', '.join(sorted(unknown))}")
    return data.copy()


def local_file(path: str | Path | None, label: str) -> Path:
    if not path:
        raise ConfigurationError(f"Configure {label} with a local file")
    result = Path(path).expanduser().resolve()
    if not result.is_file():
        raise ConfigurationError(f"Missing local {label}: {result}")
    return result


def load_config(path: Path) -> ExperimentConfig:
    data = config_values(ExperimentConfig, read_json(path))
    detector_values = config_values(DetectorConfig, data.pop("detector", {}))
    # Relative model paths belong to the experiment file, independently of the process cwd.
    for key in ("weights", "strong_weights"):
        if detector_values.get(key):
            detector_values[key] = str((path.parent / detector_values[key]).resolve())
    for key in ("encoder_checkpoint", "association_checkpoint", "baseline_weights", "refresh_encoder_checkpoint"):
        if data.get(key):
            data[key] = str((path.parent / data[key]).resolve())
    routing = data.get("routing", {})
    if not isinstance(routing, dict):
        raise ConfigurationError("routing must be an object")
    if routing:
        if routing.get("checkpoint"):
            routing["checkpoint"] = str((path.parent / routing["checkpoint"]).resolve())
        heavy = routing.get("heavy")
        if not isinstance(heavy, dict):
            raise ConfigurationError("routing.heavy must be a detector configuration")
        if heavy.get("weights"):
            heavy["weights"] = str((path.parent / heavy["weights"]).resolve())
    forecast = data.get("forecast", {})
    if isinstance(forecast, dict) and forecast.get("checkpoint"):
        forecast["checkpoint"] = str((path.parent / forecast["checkpoint"]).resolve())
    calibration = data.get("association_calibration", {})
    if not isinstance(calibration, dict):
        raise ConfigurationError("association_calibration must be an object")
    if calibration:
        from .learning.calibration import CALIBRATION_MODES

        unknown_cal = set(calibration) - {"mode", "sidecar"}
        if unknown_cal:
            raise ConfigurationError(f"Unknown association_calibration fields: {', '.join(sorted(unknown_cal))}")
        mode = calibration.get("mode", "legacy_raw")
        if mode not in CALIBRATION_MODES:
            raise ConfigurationError(f"Unknown association_calibration mode: {mode!r}")
        if calibration.get("sidecar"):
            calibration = {**calibration, "sidecar": str((path.parent / calibration["sidecar"]).resolve())}
        data["association_calibration"] = calibration
    if "v2" in data:
        from .v2.config import parse_options

        options = parse_options(data["v2"], path.parent)
        data["v2"] = asdict(options) if options is not None else {}
    dl_ctrl = data.get("deadline_controller", {})
    if not isinstance(dl_ctrl, dict):
        raise ConfigurationError("deadline_controller must be an object")
    if dl_ctrl:
        from .tracking.deadline_controller import DeadlineControllerConfig

        try:
            validated = DeadlineControllerConfig(**config_values(DeadlineControllerConfig, dl_ctrl))
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"Invalid deadline_controller: {exc}") from exc
        data["deadline_controller"] = asdict(validated)
    cfg = ExperimentConfig(detector=DetectorConfig(**detector_values), **data)
    settings = cfg.detector
    if cfg.run_profile not in ("demo", "geometry-smoke", "detector-control", "no-appearance", "baseline",
                               "trained-appearance", "learned-association", "full-system"):
        raise ConfigurationError("Unknown run_profile")
    validate_detector_config(settings)
    validate_replay(cfg)
    if type(cfg.event_audit) is not bool or type(cfg.association_memory_probe) is not bool:
        raise ConfigurationError("event_audit and association_memory_probe must be booleans")
    if cfg.routing:
        from .routing import load_routing

        load_routing(cfg)
    if cfg.precision not in ("fp32", "fp16", "amp") or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", cfg.device):
        raise ConfigurationError("Choose fp32/fp16/amp and device cpu/cuda[:index]")
    if cfg.device == "cpu" and cfg.precision != "fp32":
        raise ConfigurationError("FP16 and AMP require CUDA")
    if cfg.camera_motion not in ("none", "phase"):
        raise ConfigurationError("Choose camera_motion none or phase")
    controls = (cfg.seed, cfg.frame_stride, cfg.queue_size, cfg.batch_size)
    if any(type(value) is not int for value in controls) or not (
        0 <= cfg.seed < 2**32 and cfg.frame_stride >= 1 and cfg.queue_size >= 0 and cfg.batch_size >= 1
    ):
        raise ConfigurationError("Invalid seed, frame_stride, queue_size or batch_size")
    for value in (cfg.fps, cfg.latency_budget_ms, cfg.gpu_memory_budget_mb):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ConfigurationError("FPS and runtime budgets must be finite positive numbers")
    for value in (cfg.tracker, cfg.baseline_config, cfg.perturbation, cfg.forecast):
        if not isinstance(value, dict):
            raise ConfigurationError("Tracker, baseline, perturbation and forecast settings must be objects")
    if cfg.v2:
        from .v2.config import check_profile, parse_options

        check_profile(cfg, parse_options(cfg.v2))
    return cfg


def validate_detector_config(settings: DetectorConfig):
    if settings.kind not in ("yolo", "rtdetr", "rfdetr") or settings.class_space not in ("bdd", "coco"):
        raise ConfigurationError("Choose detector.kind yolo/rtdetr/rfdetr and class_space bdd/coco")
    if settings.kind == "rfdetr":
        from .rf_detr import VARIANTS

        if settings.rf_variant not in VARIANTS or settings.adaptive_resolution or settings.strong_weights:
            raise ConfigurationError("RF-DETR requires an explicit rf_variant and a fixed size per detector slot")
    elif settings.rf_variant is not None:
        raise ConfigurationError("rf_variant is only valid for RF-DETR")
    for value in (settings.resolution, settings.adaptive_resolution):
        if value is not None and (
            type(value) is not int or value < 32 or value % 32
        ):
            raise ConfigurationError("Invalid resolution for the detector backend")
    for value in (settings.confidence, settings.iou, settings.small_object_fraction, settings.small_object_area):
        if not 0 <= value <= 1:
            raise ConfigurationError("Detector thresholds must be within [0, 1]")
    if settings.max_detections < 1 or settings.strong_at_detections < 1:
        raise ConfigurationError("Detector limits must be positive")


def array_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(memoryview(image)).hexdigest()


def engine_versions() -> dict:
    names = ("numpy", "scipy", "torch", "torchvision", "opencv-python", "ultralytics", "rfdetr", "transformers",
             "onnxruntime", "onnxruntime-gpu", "trackeval", "boxmot", "Pillow")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def runtime_manifest(cfg: ExperimentConfig, *, include_models: bool = True, include_tracking_models: bool = True) -> dict:
    files = {
        key: {"path": str(value), "sha256": digest_file(local_file(value, key))["sha256"]}
        for key, value in (
            ("detector", cfg.detector.weights), ("strong_detector", cfg.detector.strong_weights),
            ("encoder", cfg.encoder_checkpoint), ("association", cfg.association_checkpoint),
            ("refresh_encoder", cfg.refresh_encoder_checkpoint),
            ("baseline_encoder", cfg.baseline_weights), ("forecast", cfg.forecast.get("checkpoint")),
        )
        if value and (include_models if key in ("detector", "strong_detector") else include_tracking_models)
    }
    if include_tracking_models and cfg.encoder_checkpoint and Path(cfg.encoder_checkpoint).suffix.lower() == ".onnx":
        sidecar = local_file(Path(cfg.encoder_checkpoint).with_suffix(".onnx.json"), "ONNX encoder contract")
        files["encoder_contract"] = {"path": str(sidecar), "sha256": digest_file(sidecar)["sha256"]}
    if include_tracking_models and cfg.refresh_encoder_checkpoint and Path(cfg.refresh_encoder_checkpoint).suffix.lower() == ".onnx":
        sidecar = local_file(Path(cfg.refresh_encoder_checkpoint).with_suffix(".onnx.json"), "ONNX refresh encoder contract")
        files["refresh_encoder_contract"] = {"path": str(sidecar), "sha256": digest_file(sidecar)["sha256"]}
    if include_models and cfg.routing:
        for key, value in (("routed_detector", cfg.routing["heavy"].get("weights")), ("router", cfg.routing.get("checkpoint"))):
            if value:
                artifact = local_file(value, key)
                files[key] = {"path": str(artifact), "sha256": digest_file(artifact)["sha256"]}
    config_record = asdict(cfg)
    if not cfg.association_calibration:
        config_record.pop("association_calibration", None)
    elif include_tracking_models and cfg.association_calibration.get("sidecar"):
        sidecar = local_file(cfg.association_calibration["sidecar"], "association calibration sidecar")
        files["association_calibration_sidecar"] = {"path": str(sidecar), "sha256": digest_file(sidecar)["sha256"]}
    if not cfg.deadline_controller:
        config_record.pop("deadline_controller", None)
    if not cfg.v2:
        config_record.pop("v2", None)
    elif include_tracking_models:
        from .v2.config import ARTIFACT_FIELDS

        for key in ARTIFACT_FIELDS:
            if value := cfg.v2.get(key):
                artifact = local_file(value, f"V2 {key}")
                files[f"v2_{key}"] = {"path": str(artifact), "sha256": digest_file(artifact)["sha256"]}
    return {
        "config": config_record, "models": files, "python": sys.version.split()[0],
        "platform": platform.platform(), "dependencies": engine_versions(),
    }


class CudaMeasurements:
    """CUDA synchronization brackets timed GPU work. Report PyTorch allocation scope."""

    def __init__(self, device: str):
        self.device = device
        self.torch = None
        if device.startswith("cuda"):
            try:
                import torch
            except ImportError as exc:
                raise ConfigurationError("Install the configured CUDA PyTorch environment") from exc
            if not torch.cuda.is_available():
                raise ConfigurationError("CUDA is unavailable on the selected host")
            self.torch = torch

    def paced_hardware(self) -> dict:
        """Capture comparable runtime hardware characteristics before paced execution."""
        host = {
            "architecture": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "logical_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        }
        result = {"protocol": PACED_HARDWARE_PROTOCOL, "host": host, "accelerator": None}
        if self.torch is not None:
            properties = self.torch.cuda.get_device_properties(self.device)
            result["accelerator"] = {
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": [properties.major, properties.minor],
                "multiprocessors": properties.multi_processor_count,
                "cuda_runtime": self.torch.version.cuda,
            }
        return result

    def start(self):
        if self.torch is not None:
            self.sync()
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def sync(self):
        if self.torch is not None:
            self.torch.cuda.synchronize(self.device)

    def free_bytes(self) -> int | None:
        if self.torch is None:
            return None
        return self.torch.cuda.mem_get_info(self.device)[0]

    def peak_mb(self) -> float | None:
        if self.torch is None:
            return None
        return self.torch.cuda.max_memory_allocated(self.device) / 2**20

    def peak_reserved_mb(self) -> float | None:
        if self.torch is None:
            return None
        return self.torch.cuda.max_memory_reserved(self.device) / 2**20


def summarize_latencies(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    return {
        "count": len(values), "mean_ms": float(np.mean(values)),
        **{f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)},
    }


def read_lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, entry in enumerate(stream, 1):
            try:
                yield json.loads(entry)
            except ValueError as exc:
                raise ValueError(f"Invalid JSON at {path}:{number}") from exc
