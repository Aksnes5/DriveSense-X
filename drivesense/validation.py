"""Opt-in server smoke gates for real model, gradient and deployment paths."""

import argparse
import json
import sys
from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .core import Frame, engine_versions, local_file
from .datasets.common import digest_file, write_json
from .learning.appearance import BACKBONES, MODES, AppearanceSpec, build_appearance, load_appearance_encoder, torch_module
from .learning.training import metric_losses


CASES = (*BACKBONES, "yolo", "rtdetr", "rfdetr", "metric-loss", "association", "temporal-cross-attention",
         "temporal-transformer", "gru", "lstm", "transformer",
         "resume", "onnx-appearance", "onnx-detector", "tensorrt-detector")


def gradients(torch, model, loss):
    if loss.ndim != 0 or not torch.isfinite(loss).item():
        raise ValueError("Expected a finite scalar loss")
    loss.backward()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    grads = [parameter.grad for parameter in params if parameter.grad is not None]
    if not grads or not all(torch.isfinite(grad).all().item() for grad in grads):
        raise ValueError("Expected finite gradients in the trainable model")
    if not any(torch.count_nonzero(grad).item() for grad in grads):
        raise ValueError("All trainable gradients are zero")
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise ValueError("A frozen parameter received a gradient")
    return {"loss": float(loss.detach()), "parameters_with_gradients": len(grads)}


def validate_appearance(torch, args):
    device = torch.device(args.device)
    if args.artifact:
        loaded = load_appearance_encoder(args.artifact, args.device)
        model = loaded.model
        if model.spec.backbone != args.case:
            raise ValueError("Checkpoint backbone does not match the selected smoke gate")
    else:
        if args.mode == "frozen" and not args.backbone_path:
            raise ValueError("A frozen reference requires a local pretrained backbone or checkpoint")
        default_size = (256, 128) if args.case == "osnet" else (224, 224)
        spec = AppearanceSpec(args.case, args.mode, 32, args.height or default_size[0], args.width or default_size[1])
        model = build_appearance(spec, args.backbone_path).to(device)
    dtype = torch.float16 if args.precision == "fp16" else torch.float32
    model.to(dtype=dtype)
    crops = torch.rand(4, 3, model.spec.height, model.spec.width, device=device, dtype=dtype)
    labels = torch.tensor([0, 0, 1, 1], device=device)
    model.train(model.spec.mode != "frozen")
    forward = torch.inference_mode() if model.spec.mode == "frozen" else nullcontext()
    with forward:
        output = model(crops)
    if (
        output.shape != (4, model.dimension) or output.dtype != torch.float32 or output.device != crops.device
        or not torch.isfinite(output).all().item()
        or not torch.allclose(output.norm(dim=1), torch.ones(4, device=device), atol=1e-4)
    ):
        raise ValueError("Appearance output violates the normalized (N,D) float32 contract")
    result = {"shape": list(output.shape), "mode": model.spec.mode,
              "input_shape": list(crops.shape), "input_dtype": str(crops.dtype)}
    if model.spec.mode == "frozen":
        if output.requires_grad or any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("Frozen reference is trainable")
        return result | {"backward": "frozen-reference-forward-only"}
    contrastive, triplet = metric_losses(output, labels)
    return result | gradients(torch, model, contrastive + triplet)


def validate_losses(torch, device):
    results = {}
    for index, name in enumerate(("contrastive", "triplet")):
        features = torch.tensor([[1., 0.], [0., 1.], [.9, .1], [.1, .9]], device=device, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1], device=device)
        loss = metric_losses(torch.nn.functional.normalize(features, dim=1), labels)[index]
        loss.backward()
        if not torch.isfinite(loss).item() or not torch.isfinite(features.grad).all().item() or not features.grad.abs().sum().item():
            raise ValueError(f"{name} loss did not produce finite nonzero input gradients")
        results[name] = float(loss.detach())
    return results


def validate_association(torch, args):
    from .learning.appearance import load_checkpoint
    from .learning.association import build_scorer, load_association_scorer
    from .tracking import ASSOCIATION_FEATURE_NAMES

    dimension = len(ASSOCIATION_FEATURE_NAMES)
    state = load_checkpoint(args.artifact, "association") if args.artifact else None
    model = build_scorer(torch, dimension, state["hidden"] if state else 32).to(args.device)
    vectors = torch.rand(4, dimension, device=args.device)
    targets = torch.tensor([1., 0., 1., 0.], device=args.device)
    if state:
        model.load_state_dict(state["model"])
        scorer = load_association_scorer(args.artifact, args.device)
        scores = scorer(vectors.cpu().numpy())
        if scores.shape != (4,) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError("Loaded matcher does not produce one probability per candidate")
    logits = model(vectors)
    if logits.shape != (4,):
        raise ValueError("Matcher logits must have shape (N,)")
    return gradients(torch, model, torch.nn.functional.binary_cross_entropy_with_logits(logits, targets))


def validate_forecast(torch, args):
    from .forecasting import ForecastSpec, build_forecaster, build_model

    if args.artifact:
        state = torch.load(local_file(args.artifact, "forecast checkpoint"), map_location="cpu", weights_only=True)
        spec = ForecastSpec(**state["spec"])
        if spec.method != args.case:
            raise ValueError("Forecast checkpoint does not match the gate")
        forecast = build_forecaster({"checkpoint": str(args.artifact)}, args.device)
        history = [(i * spec.interval, (i, 0, i + 3, 4)) for i in range(spec.history)]
        if np.asarray(forecast(history)).shape != (spec.horizon, 2):
            raise ValueError("Forecast inference checkpoint violates the horizon contract")
    else:
        spec = ForecastSpec(args.case)
        state = None
    model = build_model(torch, spec).to(args.device)
    if state:
        model.load_state_dict(state["model"])
    inputs = torch.randn(3, spec.history, 2, device=args.device)
    output = model(inputs)
    if output.shape != (3, spec.horizon, 2) or output.device != inputs.device:
        raise ValueError("Forecast output must have shape (N,horizon,2) on the selected device")
    target = torch.randn_like(output)
    return {"shape": list(output.shape), **gradients(torch, model, torch.nn.functional.smooth_l1_loss(output, target))}


def validate_resume(torch, args):
    from .learning.association import build_scorer
    from .learning.training import run_epochs
    from .tracking import ASSOCIATION_FEATURE_NAMES

    dimension = len(ASSOCIATION_FEATURE_NAMES)
    state = {"kind": "association", "schema_version": 1}
    with TemporaryDirectory(prefix="drivesense-resume-") as directory:
        config = Namespace(output=Path(directory), device=args.device, epochs=1, lr=.001,
                           accumulate=2, amp=False, memory_fraction=None, resume=None, seed=17, deterministic=False)

        def batches(_epoch, device):
            return [torch.ones(3, dimension, device=device), torch.zeros(3, dimension, device=device)]

        def objective(network, batch, _device):
            return network(batch).square().mean()

        last = run_epochs(torch, build_scorer(torch, dimension, 8), config, state, batches, objective)
        first = torch.load(last, weights_only=True, map_location="cpu")
        config.resume, config.epochs = last, 2
        run_epochs(torch, build_scorer(torch, dimension, 8), config, state, batches, objective)
        second = torch.load(last, weights_only=True, map_location="cpu")
        if first["epoch"] != 1 or second["epoch"] != 2 or not second["optimizer"]["state"] or all(
            torch.equal(value, second["model"][key]) for key, value in first["model"].items()
        ):
            raise ValueError("Resume did not restore state and advance training")
    return {"restored_epoch": 1, "completed_epoch": 2}


def detector_inputs(args):
    if args.image is not None:
        from PIL import Image

        with Image.open(local_file(args.image, "smoke image")) as image:
            rgb = np.asarray(image.convert("RGB"))
    else:
        rgb = np.random.default_rng(19).integers(0, 256, (320, 320, 3), dtype=np.uint8)
    return Frame("smoke", 0, "image", 0., rgb)


def validate_detector(torch, args):
    from .core import DetectorConfig
    from .detectors import UltralyticsDetector, yolo_class
    from .tracking.association import assign, pairwise_iou

    artifact = local_file(args.artifact, "detector test artifact")
    kind = "rtdetr" if args.case == "rtdetr" else "yolo"
    expected = {"onnx-detector": ".onnx", "tensorrt-detector": ".engine"}.get(args.case, ".pt")
    if artifact.suffix.lower() != expected:
        raise ValueError(f"{args.case} requires an artifact ending in {expected}")
    frame = detector_inputs(args)
    spec = DetectorConfig(kind=kind, weights=str(artifact), class_space=args.class_space, resolution=args.resolution)
    detector = UltralyticsDetector(spec, artifact, args.device, args.precision)
    detections, = detector.predict([frame], args.resolution)
    result = {"detections": len(detections), "artifact_sha256": digest_file(artifact)["sha256"]}
    if expected != ".pt":
        if not args.image:
            raise ValueError("Backend parity requires a local image with reference detections")
        reference = local_file(args.reference, "PyTorch reference detector")
        if reference.suffix.lower() != ".pt":
            raise ValueError("Detector reference must be a .pt file")
        original, = UltralyticsDetector(spec, reference, args.device, "fp32").predict([frame], args.resolution)
        overlap = pairwise_iou([item.bbox for item in original], [item.bbox for item in detections])
        labels = np.asarray([item.class_id for item in original])[:, None] == [item.class_id for item in detections]
        scores = abs(np.asarray([item.confidence for item in original])[:, None] -
                     [item.confidence for item in detections])
        costs = np.where(labels & (scores <= .1), 1 - overlap, np.inf)
        if not original or len(original) != len(detections) or len(assign(costs, .15)) != len(original):
            raise ValueError("Exported detector failed class, confidence or IoU parity")
        return result | {"backward": "inference-export-forward-only", "reference_sha256": digest_file(reference)["sha256"]}
    if args.case == "rtdetr":
        return result | {"backward": "inference-adapter-forward-only"}
    net = yolo_class("yolo")(str(artifact), task="detect").model.to(args.device).float().train()
    targets = {
        "img": torch.rand(2, 3, args.resolution, args.resolution, device=args.device),
        "batch_idx": torch.tensor([0., 1.], device=args.device),
        "cls": torch.zeros(2, 1, device=args.device),
        "bboxes": torch.tensor([[.5, .5, .25, .25], [.4, .4, .2, .2]], device=args.device),
    }
    training_amp = args.precision == "amp"
    with torch.autocast("cuda", enabled=training_amp, dtype=torch.float16):
        loss, _ = net(targets)
    return result | {"backward_precision": "amp" if training_amp else "fp32"} | gradients(torch, net, loss.sum())


def validate_onnx_appearance(args):
    from .deployment import ONNXAppearance
    from .datasets.common import read_json

    artifact = local_file(args.artifact, "ONNX encoder")
    reference = local_file(args.reference, "PyTorch appearance checkpoint")
    spec = read_json(artifact.with_suffix(".onnx.json"))
    if digest_file(reference)["sha256"] != spec["checkpoint_sha256"]:
        raise ValueError("ONNX encoder was exported from a different checkpoint")
    frame = detector_inputs(args).image
    h, w = frame.shape[:2]
    boxes = [(0, 0, w * .6, h * .6), (w * .4, h * .4, w, h)]
    expected = load_appearance_encoder(reference, args.device, "fp32")(frame, boxes)
    actual = ONNXAppearance(artifact, device=args.device, precision=args.precision)(frame, boxes)
    tolerance = .02 if args.precision == "fp16" else .001
    if expected.shape != actual.shape or not np.allclose(expected, actual, atol=tolerance, rtol=tolerance):
        raise ValueError("Exported appearance embeddings failed PyTorch parity")
    return {"shape": list(actual.shape), "max_abs_error": float(np.max(abs(expected - actual))),
            "backward": "inference-export-forward-only"}


def validate_rf(torch, args):
    from rfdetr.config import TrainConfig
    from rfdetr.models.lwdetr import build_criterion_from_config
    from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

    from .core import DetectorConfig
    from .rf_detr import RFDETRDetector

    path = local_file(args.artifact, "official RF-DETR checkpoint")
    spec = DetectorConfig(kind="rfdetr", rf_variant=args.variant, class_space=args.class_space,
                          resolution=args.resolution, confidence=.2)
    detector = RFDETRDetector(spec, path, args.device, args.precision)
    frame = detector_inputs(args)
    first, = detector.predict([frame], args.resolution)
    batch = detector.predict([frame, frame], args.resolution)
    if len(batch) != 2 or max(abs(len(first) - len(row)) for row in batch):
        raise ValueError("RF-DETR batch output does not agree with single-image inference")
    native = detector.model
    net = native.model.model.to(args.device).float().train()
    criterion, _ = build_criterion_from_config(native.model_config, TrainConfig(dataset_dir=None))
    criterion.to(args.device).train()
    label = min(detector.names) if isinstance(detector.names, dict) else 0
    x = torch.rand(2, 3, args.resolution, args.resolution, device=args.device)
    targets = [{"boxes": x.new_tensor([[.5, .5, .25, .25]]),
                "labels": torch.tensor([label], dtype=torch.long, device=args.device)} for _ in x]
    with torch.autocast("cuda", enabled=args.precision == "amp", dtype=torch.float16):
        outputs = net(nested_tensor_from_tensor_list(x), targets)
        losses = criterion(outputs, targets)
        loss = sum(value.float() * criterion.weight_dict[key] for key, value in losses.items()
                   if key in criterion.weight_dict)
    return {"detections": len(first), "batch": [len(row) for row in batch],
            "artifact_sha256": digest_file(path)["sha256"], **gradients(torch, net, loss)}


def validate_temporal(torch, args):
    from .learning.appearance import load_checkpoint
    from .learning.contract import validate_checkpoint_contract
    from .learning.temporal import build_temporal
    from .tracking import ASSOCIATION_FEATURE_NAMES
    from .tracking.temporal import TOKEN_METADATA

    state = load_checkpoint(args.artifact, "association") if args.artifact else {}
    if state:
        validate_checkpoint_contract(state)
    if state and state.get("architecture") != args.case:
        raise ValueError("Temporal checkpoint architecture differs from the requested gate")
    width = len(ASSOCIATION_FEATURE_NAMES)
    dim, slots = state.get("embedding_dimension", 16), state.get("slots", 4)
    net = build_temporal(torch, width, dim, state.get("hidden", 32), state.get("heads", 4),
                         contextual=args.case == "temporal-transformer").to(args.device)
    if state:
        net.load_state_dict(state["model"])
    x, q, history = (torch.rand(shape, device=args.device) for shape in ((3, width), (3, dim), (3, slots, dim + TOKEN_METADATA)))
    mask = torch.ones((3, slots), device=args.device, dtype=torch.bool)
    mask[0] = False
    mask[1, 1:] = False
    net.eval()
    with torch.no_grad():
        expected = net(x, q, history, mask)
        different = net(x, q, history.masked_fill(~mask.unsqueeze(-1), 900), mask)
        if not torch.allclose(expected, different, atol=1e-5, rtol=1e-5):
            raise ValueError("Masked track history changed association logits")
    logits = net.train()(x, q, history, mask)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, x.new_tensor([0., 1., 1.]))
    return {"embedding_dimension": dim, "slots": slots, **gradients(torch, net, loss)}


def run(args):
    if args.list:
        return {"available": CASES}
    if not args.execute or not args.case or not args.output:
        raise ValueError("Select one --case and an --output, then explicitly pass --execute on the validation host")
    if args.output.exists():
        raise ValueError("Choose a new validation report")
    if args.resolution < 32 or args.resolution % 32:
        raise ValueError("Resolution must be a positive multiple of 32")
    torch = torch_module()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested CUDA device is unavailable")
    if args.precision != "fp32" and device.type != "cuda":
        raise ValueError("Reduced precision validation requires CUDA")
    if args.precision == "amp" and args.case not in ("yolo", "rtdetr", "rfdetr"):
        raise ValueError("AMP validation is supported by the PyTorch detector gate")
    if args.precision == "fp16" and args.case not in (*BACKBONES, "yolo", "rtdetr", "onnx-appearance",
                                                      "onnx-detector", "tensorrt-detector"):
        raise ValueError("This gate executes its training model in FP32")
    torch.manual_seed(19)
    started = perf_counter()
    if args.case in BACKBONES:
        result = validate_appearance(torch, args)
    elif args.case in ("gru", "lstm", "transformer"):
        result = validate_forecast(torch, args)
    elif args.case == "association":
        result = validate_association(torch, args)
    elif args.case in ("temporal-cross-attention", "temporal-transformer"):
        result = validate_temporal(torch, args)
    elif args.case == "rfdetr":
        result = validate_rf(torch, args)
    elif args.case == "metric-loss":
        result = validate_losses(torch, device)
    elif args.case == "resume":
        result = validate_resume(torch, args)
    elif args.case == "onnx-appearance":
        result = validate_onnx_appearance(args)
    else:
        result = validate_detector(torch, args)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    report = {
        "status": "passed", "case": args.case, "device": str(device), "precision": args.precision,
        "elapsed_seconds": perf_counter() - started, "dependencies": engine_versions(), **result,
    }
    write_json(args.output, report)
    return report


def main():
    entry = argparse.ArgumentParser(description=__doc__)
    entry.add_argument("--list", action="store_true")
    entry.add_argument("--case", choices=CASES)
    entry.add_argument("--execute", action="store_true")
    entry.add_argument("--output", type=Path)
    entry.add_argument("--artifact", type=Path)
    entry.add_argument("--reference", type=Path)
    entry.add_argument("--backbone-path", type=Path)
    entry.add_argument("--mode", choices=MODES, default="full")
    entry.add_argument("--image", type=Path)
    entry.add_argument("--device", default="cuda:0")
    entry.add_argument("--precision", choices=("fp32", "fp16", "amp"), default="fp32")
    entry.add_argument("--class-space", choices=("coco", "bdd"), default="coco")
    entry.add_argument("--resolution", type=int, default=320)
    entry.add_argument("--variant", choices=("nano", "small", "medium", "large"), default="small")
    entry.add_argument("--height", type=int)
    entry.add_argument("--width", type=int)
    try:
        with redirect_stdout(sys.stderr):
            result = run(entry.parse_args())
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, RuntimeError, TypeError, ImportError) as exc:
        print(f"server validation: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
