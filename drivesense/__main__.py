"""DriveSense-X V1 research CLI."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .core import CudaMeasurements, engine_versions, load_config, runtime_manifest
from .datasets.bdd100k import DET_CLASSES
from .datasets.common import digest_file, read_json, write_json


def source_arguments(command):
    command.add_argument("--config", required=True, type=Path)
    command.add_argument("--source", required=True)
    command.add_argument("--source-kind", choices=("video", "camera", "sequence", "mot"), required=True)
    command.add_argument("--output", required=True, type=Path)


def forecast_arguments(command, methods):
    command.add_argument("--index", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="cpu")
    command.add_argument("--method", choices=methods, default=methods[0])
    command.add_argument("--history", type=int, default=5)
    command.add_argument("--horizon", type=int, default=5)
    command.add_argument("--interval", type=float, default=0.2)
    command.add_argument("--hidden", type=int, default=64)
    command.add_argument("--sample-stride", type=int, default=1)


def parser():
    cli = argparse.ArgumentParser(description="DriveSense-X V1 video perception research tools")
    sub = cli.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Inspect local environment and optional experiment inputs")
    doctor.add_argument("--config", type=Path)
    doctor.add_argument("--require-cuda", action="store_true")
    doctor.add_argument("--storage", type=Path, default=Path.cwd())

    cache = sub.add_parser("cache-detections", help="Write frame-verified detection results")
    source_arguments(cache)
    cache.add_argument("--capture-detector-input", action="store_true")
    infer = sub.add_parser("infer", help="Track a video or image sequence")
    source_arguments(infer)
    infer.add_argument("--cache", type=Path)
    infer.add_argument("--cache-pin", type=Path)
    infer.add_argument("--debug", action="store_true")
    infer.add_argument("--video", type=Path, help="Optional annotated MP4 for a single input sequence")

    train = sub.add_parser("train-detector", help="Train or resume a local YOLO or RT-DETR detector")
    train.add_argument("--weights", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--split-policy", type=Path, help="Verify the YOLO export excluded final sequence IDs")
    train.add_argument("--kind", choices=("yolo", "rtdetr"), default="yolo")
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--resolution", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--nominal-batch", type=int, default=64)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--freeze", type=int, default=0)
    train.add_argument("--amp", action="store_true")
    train.add_argument("--memory-mb", type=int)
    train.add_argument("--seed", type=int, default=19)

    export = sub.add_parser("export-detector", help="Export a local YOLO model as ONNX or a TensorRT engine")
    export.add_argument("--weights", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--format", choices=("onnx", "engine"), required=True)
    export.add_argument("--device", default="cpu")
    export.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    export.add_argument("--resolution", type=int, default=640)
    export.add_argument("--batch", type=int, default=1)
    export.add_argument("--dynamic", action="store_true")

    appearance = sub.add_parser("export-appearance", help="Export a local appearance checkpoint as ONNX")
    appearance.add_argument("--weights", required=True, type=Path)
    appearance.add_argument("--output", required=True, type=Path)
    appearance.add_argument("--device", default="cpu")
    appearance.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")

    for name in ("evaluate-mot", "evaluate-detection", "evaluate-events"):
        evaluator = sub.add_parser(name, help=f"Compute established metrics for {name.split('-')[1]}")
        evaluator.add_argument("--ground-truth", type=Path, required=True)
        prediction_help = ("DriveSense-X JSONL or a QDTrack prediction directory" if name == "evaluate-mot"
                           else "DriveSense-X JSONL")
        evaluator.add_argument("--predictions", type=Path, required=True, help=prediction_help)
        evaluator.add_argument("--output", type=Path, required=True)
        if name == "evaluate-detection":
            evaluator.add_argument("--group-by", nargs="*", choices=("weather", "scene", "timeofday"), default=[])
            evaluator.add_argument("--cache-pin", type=Path, required=True)
            evaluator.add_argument("--split-policy", type=Path, help="Exclude final MOT videos from DET development AP")
            evaluator.add_argument("--classes", nargs="+", choices=DET_CLASSES, help="Matched DET category population")

    forecast_train = sub.add_parser("train-forecast", help="Train a GRU or Transformer from train tracks")
    forecast_arguments(forecast_train, ("gru", "lstm", "transformer"))
    forecast_train.add_argument("--epochs", type=int, default=10)
    forecast_train.add_argument("--batch", type=int, default=128)
    forecast_train.add_argument("--accumulate", type=int, default=1)
    forecast_train.add_argument("--seed", type=int, default=19)
    forecast_train.add_argument("--lr", type=float, default=0.001)
    forecast_train.add_argument("--amp", action="store_true")
    forecast_train.add_argument("--resume", type=Path)

    forecast_eval = sub.add_parser("evaluate-forecast", help="Evaluate image-plane ADE/FDE on validation tracks")
    forecast_arguments(forecast_eval, ("constant-velocity", "kalman"))
    forecast_eval.add_argument("--checkpoint", type=Path)

    for name in ("experiment-plan", "run-experiments"):
        experiment = sub.add_parser(name, help="Resolve a matrix and optionally evaluate each tracking case")
        experiment.add_argument("--matrix", required=True, type=Path)
        experiment.add_argument("--config", required=True, type=Path)
        experiment.add_argument("--case", action="append")
        experiment.add_argument("--output", required=True, type=Path)
        experiment.add_argument("--cache", type=Path)
        experiment.add_argument("--cache-pin", type=Path)
        experiment.add_argument("--split-policy", type=Path)
        if name == "run-experiments":
            experiment.add_argument("--capture-detector-input", action="store_true")
            experiment.add_argument("--capture-mot-detections", action="store_true")
            experiment.add_argument("--source", required=True)
            experiment.add_argument("--source-kind", choices=("video", "sequence", "mot"), required=True)
            experiment.add_argument("--ground-truth", type=Path)
            experiment.add_argument("--evaluation-role", choices=("train", "development", "final"))
            experiment.add_argument("--final-seal", type=Path)
        else:
            experiment.add_argument("--seal-final", action="store_true", help="Freeze case configs and model/cache digests")
            experiment.add_argument("--source", help="BDD image directory for the core final seal")
            experiment.add_argument("--ground-truth", type=Path, help="BDD raw annotations for the core final seal")

    split = sub.add_parser("make-sequence-policy", help="Seal disjoint BDD100K MOT train, development and final sequences")
    split.add_argument("--root", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=19)
    split.add_argument("--development-fraction", type=float, default=0.5)

    report = sub.add_parser("report", help="Collect measured values and file digests across experiments")
    report.add_argument("--input", nargs="+", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    return cli


def doctor(args):
    usage = shutil.disk_usage(args.storage)
    result = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "storage_free_gib": round(usage.free / 2**30, 2), "dependencies": engine_versions(),
        "curl": shutil.which("curl"), "nvidia_smi": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        query = subprocess.run([smi], capture_output=True, text=True, timeout=15, check=False)
        result["nvidia_smi"] = query.stdout.strip()
    if args.config:
        result["experiment"] = runtime_manifest(load_config(args.config.resolve()))
    if args.require_cuda:
        cuda = CudaMeasurements("cuda:0")
        result["torch_cuda_free_mib"] = cuda.free_bytes() / 2**20
    return result


def run(args):
    if args.command == "make-sequence-policy":
        from .datasets.partitions import create_policy

        return create_policy(args.root, args.output, seed=args.seed, development_fraction=args.development_fraction)
    if args.command == "doctor":
        return doctor(args)
    if args.command == "report":
        result = {
            "files": [
                {"path": str(path.resolve()), "sha256": digest_file(path)["sha256"], "result": read_json(path)}
                for path in args.input
            ]
        }
        write_json(args.output, result)
        return result
    if args.command in ("infer", "cache-detections"):
        from .runtime import cache_detections, infer

        cfg = load_config(args.config.resolve())
        return (infer if args.command == "infer" else cache_detections)(args, cfg)
    if args.command == "export-appearance":
        from .deployment import export_appearance

        return export_appearance(args)
    if args.command in ("train-detector", "export-detector"):
        from .detectors import export_detector, train_detector

        return (train_detector if args.command == "train-detector" else export_detector)(args)
    if args.command in ("evaluate-mot", "evaluate-detection"):
        from .evaluation import evaluate_detection, evaluate_mot

        return (evaluate_mot if args.command == "evaluate-mot" else evaluate_detection)(args)
    if args.command == "evaluate-events":
        from .events import evaluate_events

        return evaluate_events(args)
    if args.command in ("experiment-plan", "run-experiments"):
        from .experiments import execute

        return execute(args)
    from .forecasting import evaluate_forecast, train_forecaster

    return (train_forecaster if args.command == "train-forecast" else evaluate_forecast)(args)


def main():
    args = parser().parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"drivesense: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return int(args.command == "run-experiments" and bool(result["failed"]))


if __name__ == "__main__":
    sys.exit(main())
