"""Native RF-DETR detection and local BDD training through the pinned official API."""

import argparse
from contextlib import nullcontext
from importlib.metadata import version
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory

import numpy as np

from .core import local_file
from .datasets.bdd100k import DET_CLASSES
from .datasets.common import digest_file, read_json, write_json
from .datasets.partitions import load_policy
from .detectors import class_mapping, decode_detections, selected_device

RELEASE = "1.12.1"
VARIANTS = {"nano": 384, "small": 512, "medium": 576, "large": 704}


def official_model(variant, weights, device):
    if variant not in VARIANTS:
        raise ValueError("Choose an audited RF-DETR variant")
    weights = local_file(weights, "RF-DETR weights")
    if weights.suffix.lower() != ".pth":
        raise ValueError("RF-DETR requires a local native .pth checkpoint")
    if version("rfdetr") != RELEASE:
        raise ValueError(f"Install RF-DETR {RELEASE} from upstream.lock.json")
    import rfdetr

    expected = getattr(rfdetr, f"RFDETR{variant.title()}")
    model = rfdetr.RFDETR.from_checkpoint(weights, device=str(selected_device(device)), trust_checkpoint=False)
    if type(model) is not expected or model.model_config.num_channels != 3:
        raise ValueError("RF-DETR checkpoint does not match the selected RGB model variant")
    return model


def names_for(model, class_space):
    names = model.class_names
    if class_space == "coco" and isinstance(names, list):
        # The official COCO slots are sparse category IDs, unlike Ultralytics' compact vocabulary.
        from rfdetr.utilities.class_names import COCO_CLASSES, is_coco_pretrained

        if not is_coco_pretrained(names, model.model_config.num_classes):
            raise ValueError("RF-DETR COCO mode requires an official sparse COCO vocabulary")
        names = COCO_CLASSES
    if not isinstance(names, (list, dict)) or not names:
        raise ValueError("RF-DETR checkpoint has no class vocabulary")
    class_mapping(names, class_space)
    return names


class RFDETRDetector:
    def __init__(self, config, weights, device, precision, *, model_factory=official_model):
        if precision not in ("fp32", "amp") or precision == "amp" and not device.startswith("cuda"):
            raise ValueError("RF-DETR inference supports FP32 or CUDA autocast, not forced FP16")
        self.config, self.device, self.precision = config, device, precision
        self.model = model_factory(config.rf_variant, weights, device)
        self.names = names_for(self.model, config.class_space)

    def predict(self, frames, resolution):
        if not frames:
            return []
        if resolution < 32 or resolution % 32:
            raise ValueError("Audited RF-DETR backbones require a multiple of 32 pixels")
        context = nullcontext()
        if self.precision == "amp":
            import torch

            context = torch.autocast("cuda", dtype=torch.float16)
        with context:
            outputs = self.model.predict(
                [frame.image for frame in frames], threshold=self.config.confidence,
                shape=(resolution, resolution), include_source_image=False,
            )
        if not isinstance(outputs, (tuple, list)):
            outputs = [outputs]
        batch = []
        for frame, output in zip(frames, outputs, strict=True):
            if not len(output.xyxy):
                batch.append([])
                continue
            values = np.column_stack((output.xyxy, output.confidence, output.class_id))
            detections = decode_detections(values, self.names, self.config.class_space,
                                           frame.image.shape[1], frame.image.shape[0])
            batch.append(sorted(detections, key=lambda item: -item.confidence)[:self.config.max_detections])
        return batch


def coco_boxes(path, image_id, width, height, start):
    annotations = []
    for line in path.read_text(encoding="utf-8").splitlines():
        category, cx, cy, bw, bh = map(float, line.split())
        if not np.isfinite([category, cx, cy, bw, bh]).all() or category % 1 or not 0 <= category < len(DET_CLASSES):
            raise ValueError(f"Invalid converted BDD annotation: {path}")
        x1, y1 = max(0., (cx - bw / 2) * width), max(0., (cy - bh / 2) * height)
        x2, y2 = min(width, (cx + bw / 2) * width), min(height, (cy + bh / 2) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate converted BDD annotation: {path}")
        annotations.append({"id": start + len(annotations), "image_id": image_id, "category_id": int(category) + 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    return annotations


def prepare(args):
    source, output = args.dataset.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source):
        raise ValueError("Use a new RF-DETR dataset directory outside the YOLO preparation directory")
    policy = load_policy(args.split_policy)
    policy_sha = digest_file(args.split_policy)["sha256"]
    if read_json(source / "manifest.json").get("split_policy_sha256") != policy_sha:
        raise ValueError("RF-DETR preparation requires a BDD YOLO dataset built with the same split policy")
    denied = {item.casefold() for item in policy["final"]}
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(DET_CLASSES)]
    output.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    receipts = {}
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-rfdetr-") as directory:
        stage = Path(directory) / "coco"
        for split, target in (("train", "train"), ("val", "valid")):
            staging = stage / target
            staging.mkdir(parents=True)
            images, annotations = [], []
            files = sorted(path for path in (source / "images" / split).iterdir() if path.is_file())
            for image_id, path in enumerate(files, 1):
                if path.stem.casefold() in denied:
                    raise ValueError("Final sequence overlaps RF-DETR training or validation")
                with Image.open(path) as image:
                    width, height = image.size
                annotations.extend(coco_boxes(source / "labels" / split / f"{path.stem}.txt", image_id,
                                              width, height, len(annotations) + 1))
                images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
                if getattr(args, "image_mode", "hardlink") == "symlink":
                    (staging / path.name).symlink_to(path.resolve())
                else:
                    os.link(path.resolve(), staging / path.name)
            if not images:
                raise ValueError(f"Missing RF-DETR {split} data")
            ann = staging / "_annotations.coco.json"
            write_json(ann, {"images": images, "annotations": annotations, "categories": categories})
            receipts[target] = digest_file(ann)["sha256"]
        manifest = {"split_policy_sha256": policy_sha, "coco_annotations": receipts, "class_names": list(DET_CLASSES)}
        write_json(stage / "drivesense-rfdetr.json", manifest)
        stage.rename(output)
    return manifest


def train(args):
    root, output = args.dataset.resolve(), args.output.resolve()
    policy = load_policy(args.split_policy)
    manifest = read_json(root / "drivesense-rfdetr.json")
    receipts = {part: digest_file(root / part / "_annotations.coco.json")["sha256"] for part in ("train", "valid")}
    if (manifest.get("split_policy_sha256") != digest_file(args.split_policy)["sha256"]
            or manifest.get("coco_annotations") != receipts or manifest.get("class_names") != list(DET_CLASSES)):
        raise ValueError("RF-DETR annotation digest or split policy changed")
    denied = {item.casefold() for item in policy["final"]}
    for part in receipts:
        if any(Path(row["file_name"]).stem.casefold() in denied for row in read_json(root / part / "_annotations.coco.json")["images"]):
            raise ValueError("Final sequence overlaps RF-DETR training or validation")
    if min(args.batch, args.epochs, args.accumulate) < 1 or args.workers < 0:
        raise ValueError("Set positive batch, epoch, and accumulation counts")
    if args.amp and not args.device.startswith("cuda"):
        raise ValueError("RF-DETR AMP training requires an allocated CUDA device")
    receipt = output / "drivesense-training.json"
    identity = {"dataset": manifest, "variant": args.variant, "seed": args.seed, "batch": args.batch,
                "accumulate": args.accumulate, "amp": args.amp, "initial_weights_sha256": digest_file(args.weights)["sha256"]}
    resume = local_file(args.resume, "RF-DETR training state") if args.resume else None
    if resume:
        if not resume.is_relative_to(output) or read_json(receipt) != identity:
            raise ValueError("RF-DETR resume requires this run's dataset, model, and training contract")
        import torch

        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        if not checkpoint.get("optimizer_states") or not checkpoint.get("lr_schedulers") or "loops" not in checkpoint:
            raise ValueError("Resume requires a full RF-DETR Lightning training checkpoint")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(receipt, identity)
    model = official_model(args.variant, args.weights, args.device)
    # A single allocated GPU is exposed as CUDA device 0 to the Lightning trainer.
    model.train(dataset_file="roboflow", dataset_dir=str(root), output_dir=str(output),
                class_names=list(DET_CLASSES), epochs=args.epochs, batch_size=args.batch,
                grad_accum_steps=args.accumulate, num_workers=args.workers, seed=args.seed,
                run_test=False, amp_dtype="fp16" if args.amp else None, devices=1,
                accelerator="gpu" if args.device.startswith("cuda") else "cpu",
                resume=str(resume) if resume else None)
    return {"output": str(output), "checkpoints": sorted(
        path.name for path in output.iterdir() if path.suffix in (".pth", ".ckpt")
    )}


def export(args):
    output = args.output.resolve()
    suffix = ".onnx" if args.format == "onnx" else ".trt"
    if output.exists() or output.with_suffix(suffix + ".json").exists() or output.suffix != suffix or args.batch < 1:
        raise ValueError(f"Use a new {suffix} output and a positive batch size")
    if args.format == "tensorrt" and not args.device.startswith("cuda"):
        raise ValueError("TensorRT export requires the allocated CUDA device")
    model = official_model(args.variant, args.weights, args.device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-rfdetr-") as directory:
        model.export(output_dir=directory, format=args.format, batch_size=args.batch, dynamic_batch=args.dynamic)
        artifacts = list(Path(directory).rglob("*" + suffix))
        if len(artifacts) != 1:
            raise ValueError(f"Pinned RF-DETR did not produce exactly one {suffix} artifact")
        if args.format == "onnx":
            import onnx

            graph = onnx.load(str(artifacts[0]))
            packed = Path(directory) / "drivesense-packed.onnx"
            onnx.save_model(graph, str(packed), save_as_external_data=False)
            onnx.checker.check_model(str(packed))
            packed.replace(output)
        else:
            artifacts[0].replace(output)
    manifest = {"format": args.format, "variant": args.variant, "batch": args.batch,
                "dynamic_batch": args.dynamic, "release": RELEASE,
                "weights_sha256": digest_file(args.weights)["sha256"], "artifact_sha256": digest_file(output)["sha256"]}
    write_json(output.with_suffix(suffix + ".json"), manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("train", train), ("export", export)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--output", required=True, type=Path)
        if name in ("prepare", "train"):
            cmd.add_argument("--dataset", required=True, type=Path)
            cmd.add_argument("--split-policy", required=True, type=Path)
        if name == "prepare":
            cmd.add_argument("--image-mode", choices=("hardlink", "symlink"), default="hardlink")
        if name in ("train", "export"):
            cmd.add_argument("--variant", choices=VARIANTS, required=True)
            cmd.add_argument("--weights", type=Path, required=True)
            cmd.add_argument("--device", choices=("cpu", "cuda", "cuda:0"), default="cpu")
            cmd.add_argument("--batch", type=int, default=1)
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=20)
            cmd.add_argument("--accumulate", type=int, default=1)
            cmd.add_argument("--workers", type=int, default=4)
            cmd.add_argument("--seed", type=int, default=19)
            cmd.add_argument("--amp", action="store_true")
            cmd.add_argument("--resume", type=Path)
        if name == "export":
            cmd.add_argument("--format", choices=("onnx", "tensorrt"), default="onnx")
            cmd.add_argument("--dynamic", action="store_true")
    args = parser.parse_args()
    print(json.dumps(args.handler(args), indent=2))


if __name__ == "__main__":
    main()
