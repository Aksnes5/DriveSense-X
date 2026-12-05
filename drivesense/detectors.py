"""Ultralytics detection, BDD class mapping, local training and deployment."""

import os
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import numpy as np

from .core import DetectorConfig, Frame, local_file
from .datasets.bdd100k import DET_CLASSES
from .datasets.common import digest_file, read_json, write_json
from .tracking import Detection


COCO_TO_BDD = {
    "person": "pedestrian", "bicycle": "bicycle", "car": "car", "motorcycle": "motorcycle",
    "bus": "bus", "train": "train", "truck": "truck", "traffic light": "traffic light",
}


class Detector(Protocol):
    def predict(self, frames: list[Frame], resolution: int) -> list[list[Detection]]:
        """Return per-frame detections in half-open pixel xyxy."""


def create_detector(config, weights, device, precision) -> Detector:
    if config.kind == "rfdetr":
        from .rf_detr import RFDETRDetector

        return RFDETRDetector(config, weights, device, precision)
    return UltralyticsDetector(config, weights, device, precision)


def yolo_class(kind: str):
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    try:
        from ultralytics import RTDETR, YOLO
        from ultralytics import settings

        if settings.get("sync"):
            settings.update({"sync": False})
    except ImportError as exc:
        raise ValueError("Install the Ultralytics server dependency group") from exc
    return YOLO if kind == "yolo" else RTDETR


def selected_device(device):
    import torch

    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or an explicitly allocated CUDA device")
    if target.type == "cuda" and (not torch.cuda.is_available() or target.index is not None
                                  and target.index >= torch.cuda.device_count()):
        raise ValueError("Requested CUDA device is unavailable in the current allocation")
    # Passing torch.device preserves CUDA_VISIBLE_DEVICES in the pinned Ultralytics selector.
    return target


def class_mapping(names, class_space: str) -> dict[int, int]:
    entries = names.items() if isinstance(names, dict) else enumerate(names)
    result = {}
    if class_space == "bdd":
        ordered = dict(entries)
        if tuple(ordered.get(index) for index in range(len(ordered))) != DET_CLASSES:
            raise ValueError("BDD detection weights must use the documented 10-class ordering")
        return {index: index for index in range(len(DET_CLASSES))}
    for index, name in entries:
        canonical = COCO_TO_BDD.get(str(name).lower())
        if canonical is not None:
            result[int(index)] = DET_CLASSES.index(canonical)
    if not result:
        raise ValueError("Detector exposes no supported COCO classes")
    return result


def decode_detections(values, names, class_space: str, width: int, height: int) -> list[Detection]:
    mapping = class_mapping(names, class_space)
    decoded = []
    for x1, y1, x2, y2, confidence, class_id in values:
        if not np.isfinite([x1, y1, x2, y2, confidence, class_id]).all():
            continue
        if class_id % 1 or int(class_id) not in mapping or not 0 <= confidence <= 1:
            continue
        box = (max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2))
        if box[2] > box[0] and box[3] > box[1]:
            decoded.append(Detection(tuple(map(float, box)), float(confidence), mapping[int(class_id)]))
    return decoded


class UltralyticsDetector:
    def __init__(self, config: DetectorConfig, weights: str | Path, device: str, precision: str):
        self.config = config
        self.weights = local_file(weights, "detector weights")
        if self.weights.suffix.lower() not in (".pt", ".onnx", ".engine"):
            raise ValueError("Use a local .pt, .onnx or .engine detector")
        if self.weights.suffix == ".engine" and not device.startswith("cuda"):
            raise ValueError("TensorRT inference requires CUDA")
        if config.kind == "rtdetr" and self.weights.suffix != ".pt":
            raise ValueError("RT-DETR currently requires a local PyTorch detector")
        factory = yolo_class(config.kind)
        self.model = factory(str(self.weights), task="detect") if config.kind == "yolo" else factory(str(self.weights))
        self.device = device
        self.half = precision == "fp16"
        self.amp = precision == "amp"
        if self.amp and (not device.startswith("cuda") or self.weights.suffix.lower() != ".pt"):
            raise ValueError("Autocast requires a CUDA PyTorch detector")

    def predict(self, frames: list[Frame], resolution: int) -> list[list[Detection]]:
        if not frames:
            return []
        # NumPy sources in Ultralytics are BGR. Boxes are returned in source coordinates.
        precision = nullcontext()
        if self.amp:
            import torch

            precision = torch.autocast("cuda", dtype=torch.float16)
        with precision:
            results = self.model.predict(
                source=[np.ascontiguousarray(frame.image[:, :, ::-1]) for frame in frames],
                imgsz=resolution, device=selected_device(self.device), half=self.half, conf=self.config.confidence,
                iou=self.config.iou, max_det=self.config.max_detections, verbose=False, rect=False,
            )
        backend = self.model.predictor.model
        assert_detector_backend(backend, self.weights.suffix.lower(), self.device, self.half)
        detections = []
        for frame, result in zip(frames, results, strict=True):
            boxes = result.boxes
            values = np.column_stack((
                boxes.xyxy.detach().cpu().numpy(),
                boxes.conf.detach().cpu().numpy(),
                boxes.cls.detach().cpu().numpy(),
            ))
            detections.append(decode_detections(
                values, result.names, self.config.class_space, frame.image.shape[1], frame.image.shape[0],
            ))
        return detections

    def predict_with_input_sample(self, frames: list[Frame], resolution: int):
        """Observe the first YOLO forward after predictor warmup without changing its inputs."""
        if self.config.kind != "yolo" or self.weights.suffix.lower() != ".pt":
            raise ValueError("Detector input capture requires PyTorch YOLO")
        observed, handles = [], []

        def capture(_backend, inputs):
            image = inputs[0]
            observed.append({"tensor_bchw": list(image.shape), "dtype": str(image.dtype), "device": str(image.device)})

        def after_warmup(predictor):
            handles.append(predictor.model.register_forward_pre_hook(capture))

        callbacks = self.model.callbacks["on_predict_start"]
        callbacks.append(after_warmup)
        try:
            detections = self.predict(frames, resolution)
        finally:
            callbacks.remove(after_warmup)
            for handle in handles:
                handle.remove()
        if len(observed) != 1 or len(observed[0]["tensor_bchw"]) != 4:
            raise ValueError("Expected one observed YOLO forward for the first detector batch")
        predictor = self.model.predictor
        height, width = observed[0]["tensor_bchw"][-2:]
        geometries = []
        for frame in frames:
            src_h, src_w = frame.image.shape[:2]
            gain = min(height / src_h, width / src_w)
            resized_h, resized_w = round(src_h * gain), round(src_w * gain)
            pad_h, pad_w = (height - resized_h) / 2, (width - resized_w) / 2
            geometries.append({
                "original_hw": [src_h, src_w], "resized_hw": [resized_h, resized_w], "scale": gain,
                "computed_padding_ltrb": [round(pad_w - .1), round(pad_h - .1), round(pad_w + .1), round(pad_h + .1)],
            })
        return detections, {
            **observed[0], "requested_resolution": resolution, "checked_imgsz": list(predictor.imgsz),
            "stride": int(predictor.model.stride), "rect": bool(predictor.args.rect),
            "confidence": float(predictor.args.conf), "nms_iou": float(predictor.args.iou),
            "max_detections": int(predictor.args.max_det),
            "source_to_bdd_class_indices": class_mapping(predictor.model.names, self.config.class_space),
            "resize": "ultralytics_centered_letterbox_linear", "frames": geometries,
            "box_coordinates": "ultralytics_scale_boxes_to_original_then_drivesense_clip",
        }


def assert_detector_backend(backend, suffix, device, half):
    flag = {".pt": "pt", ".onnx": "onnx", ".engine": "engine"}[suffix]
    if not getattr(backend, flag, False) or bool(backend.fp16) != half:
        raise ValueError("Detector did not activate the requested backend and precision")
    if str(backend.device).split(":")[0] != device.split(":")[0]:
        raise ValueError("Detector did not activate the requested device type")
    if suffix == ".onnx" and device.startswith("cuda") and (
        "CUDAExecutionProvider" not in backend.session.get_providers()
    ):
        raise ValueError("ONNX detector did not activate the CUDA execution provider")


def verify_training_yaml(path: Path, policy_path=None) -> str | None:
    import yaml

    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict) or cfg.get("download"):
        raise ValueError("Use the local data.yaml generated by convert-yolo")
    names = cfg.get("names")
    if not isinstance(names, (list, dict)):
        raise ValueError("Missing BDD detection class names in data.yaml")
    class_mapping(names, "bdd")
    data_root = (path.parent / cfg.get("path", ".")).resolve()
    directories = []
    for split in ("train", "val"):
        name = cfg.get(split)
        if not isinstance(name, str) or not (data_root / name).is_dir():
            raise ValueError(f"Missing local YOLO {split} directory")
        directories.append((data_root / name).resolve())
    if directories[0] == directories[1] or directories[0] in directories[1].parents or directories[1] in directories[0].parents:
        raise ValueError("YOLO train and validation directories must be disjoint")
    if policy_path is None:
        return None
    from .datasets.partitions import load_policy

    policy = load_policy(policy_path)
    digest = digest_file(policy_path)["sha256"]
    if read_json(data_root / "manifest.json").get("split_policy_sha256") != digest:
        raise ValueError("YOLO export must use the same sequence policy as training")
    excluded = {name.casefold() for name in policy["final"]}
    if any(image.stem.casefold() in excluded for directory in directories for image in directory.iterdir()):
        raise ValueError("YOLO training or validation directory contains final sequence images")
    return digest


def train_detector(args) -> dict:
    weights = local_file(args.resume or args.weights, "detector training checkpoint")
    if weights.suffix != ".pt":
        raise ValueError("Detector training requires a local .pt file")
    data = local_file(args.data, "YOLO data.yaml")
    split_digest = verify_training_yaml(data, getattr(args, "split_policy", None))
    initial_digest = digest_file(weights)["sha256"]
    data_digest = digest_file(data)["sha256"]
    if args.amp and args.device.startswith("cuda"):
        local_file(Path.cwd() / "yolo11n.pt", "Ultralytics AMP probe yolo11n.pt")
    if args.memory_mb is not None:
        import torch

        if not args.device.startswith("cuda") or args.memory_mb <= 0:
            raise ValueError("Detector memory limits require CUDA and a positive --memory-mb")
        capacity = torch.cuda.get_device_properties(args.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_mb * 2**20 / capacity), args.device)
    kind = getattr(args, "kind", "yolo")
    factory = yolo_class(kind)
    model = factory(str(weights), task="detect") if kind == "yolo" else factory(str(weights))
    if args.resume:
        if model.ckpt.get("optimizer") is None or int(model.ckpt.get("epoch", -1)) < 0:
            raise ValueError("YOLO resume requires an unstripped checkpoint with optimizer and epoch state")
        previous = model.ckpt.get("train_args", {})
        if Path(previous.get("data", "")).resolve() != data:
            raise ValueError("The resume checkpoint must use the supplied data.yaml")
        if args.device.startswith("cuda") and (args.amp or previous.get("amp")):
            local_file(Path.cwd() / "yolo11n.pt", "Ultralytics AMP probe yolo11n.pt")
        options = {"resume": str(weights), "device": args.device, "batch": args.batch, "imgsz": args.resolution}
    else:
        options = {
            "data": str(data), "epochs": args.epochs, "device": args.device, "imgsz": args.resolution,
            "batch": args.batch, "nbs": args.nominal_batch,
            "workers": args.workers, "freeze": args.freeze, "amp": args.amp, "seed": args.seed,
            "project": str(args.output.resolve().parent), "name": args.output.name,
            "save_period": 1, "save": True, "deterministic": True,
        }
        if args.output.exists():
            raise ValueError(f"Use a new training output directory: {args.output}")
    model.train(**(options | {"device": selected_device(args.device)}))
    run_dir = Path(model.trainer.save_dir)
    result = {
        "output": str(run_dir), "initial_checkpoint_sha256": initial_digest,
        "data_yaml_sha256": data_digest, "options": options,
        "split_policy_sha256": split_digest,
        "backend": kind,
    }
    write_json(run_dir / "drivesense-training.json", result)
    return result


def export_detector(args) -> dict:
    weights = local_file(args.weights, "detector weights")
    if weights.suffix != ".pt":
        raise ValueError("Detector export requires local PyTorch weights")
    if args.format == "engine" and not args.device.startswith("cuda"):
        raise ValueError("TensorRT export requires a CUDA device")
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if output.suffix != f".{args.format}":
        raise ValueError(f"Expected output name ending in .{args.format}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-export-") as directory:
        local_weights = Path(directory) / weights.name
        shutil.copyfile(weights, local_weights)
        model = yolo_class("yolo")(str(local_weights), task="detect")
        exported = Path(model.export(
            format=args.format, imgsz=args.resolution, batch=args.batch,
            device=selected_device(args.device), half=args.precision == "fp16", dynamic=args.dynamic, simplify=False,
        ))
        os.replace(exported, output)
    result = {
        "output": str(output), "format": args.format, "resolution": args.resolution, "batch": args.batch,
        "precision": args.precision, "dynamic": args.dynamic,
        "weights_sha256": digest_file(weights)["sha256"], "artifact_sha256": digest_file(output)["sha256"],
    }
    write_json(output.with_suffix(output.suffix + ".json"), result)
    return result
