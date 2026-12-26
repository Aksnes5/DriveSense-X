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
    cli = argparse.ArgumentParser(description="DriveSense-X road perception, forecasting, control & ITS research toolkit")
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

    traffic = sub.add_parser("analyze-traffic", help="Run Edie flow, virtual sensors, anomaly monitor & IMM backtest on tracks JSONL")
    traffic.add_argument("--predictions", required=True, type=Path)
    traffic.add_argument("--output", required=True, type=Path)
    traffic.add_argument("--homography", type=Path, help="Optional calibrated homography JSON contract")
    traffic.add_argument("--forecast-history", type=int, default=5)
    traffic.add_argument("--forecast-horizon", type=int, default=5)

    homog = sub.add_parser("calibrate-homography", help="Calibrate 3x3 image-to-ground homography via Hartley-DLT or RANSAC")
    homog.add_argument("--correspondences", required=True, type=Path, help="JSON with image_points_uv and ground_points_xy")
    homog.add_argument("--output", required=True, type=Path)
    homog.add_argument("--camera-id", default="roadside_cam")
    homog.add_argument("--ransac", action="store_true", help="Enable RANSAC outlier rejection before DLT refinement")
    homog.add_argument("--inlier-threshold", type=float, default=0.35)
    homog.add_argument("--seed", type=int, default=19)

    bench = sub.add_parser("benchmark-system", help="Run cooperative MOT, IMM forecasting, deadline controller & multi-tracker benchmarks")
    bench.add_argument("--output", required=True, type=Path, help="Output directory for JSON benchmark reports")
    bench.add_argument("--seeds", nargs="+", type=int, default=[19, 31, 47])

    dash = sub.add_parser("dashboard", help="Launch local zero-dependency interactive engineering workbench")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--port", type=int, default=8765)
    dash.add_argument("--open", action="store_true", help="Open workbench in default browser")

    gif = sub.add_parser("render-bev-gif", help="Render animated Camera+BEV+IMM diagnostic GIF from tracks JSONL (zero OpenCV)")
    gif.add_argument("--predictions", required=True, type=Path)
    gif.add_argument("--output", required=True, type=Path)
    gif.add_argument("--max-frames", type=int, default=50)
    gif.add_argument("--stride", type=int, default=1)
    gif.add_argument("--fps", type=float, default=5.0)

    tables = sub.add_parser("export-tables", help="Generate publication-ready booktabs LaTeX tables from system benchmark JSON")
    tables.add_argument("--report", required=True, type=Path)
    tables.add_argument("--output-dir", required=True, type=Path)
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
    if args.command == "analyze-traffic":
        from .analytics import process_tracks_jsonl_full_analytics

        result = process_tracks_jsonl_full_analytics(
            args.predictions,
            homography_path=args.homography,
            forecast_history=args.forecast_history,
            forecast_horizon=args.forecast_horizon,
        )
        write_json(args.output, result)
        return result
    if args.command == "calibrate-homography":
        import numpy as np
        from .cooperation import HomographyGroundProjector, fit_homography_dlt, fit_homography_ransac

        payload = read_json(args.correspondences)
        uv = np.asarray(payload["image_points_uv"], dtype=np.float64)
        xy = np.asarray(payload["ground_points_xy"], dtype=np.float64)
        fit = (
            fit_homography_ransac(uv, xy, inlier_threshold_m=args.inlier_threshold, seed=args.seed)
            if args.ransac else fit_homography_dlt(uv, xy)
        )
        proj = HomographyGroundProjector(
            fit.matrix,
            camera_id=args.camera_id,
            reprojection_rmse_m=fit.reprojection_rmse_m,
            inlier_ratio=fit.inlier_ratio,
        )
        saved = proj.save(args.output)
        return {
            "output": str(saved),
            "camera_id": args.camera_id,
            "method": "ransac_hartley_dlt" if args.ransac else "hartley_dlt",
            "num_correspondences": fit.num_correspondences,
            "inlier_count": fit.inlier_count,
            "inlier_ratio": fit.inlier_ratio,
            "reprojection_rmse_m": fit.reprojection_rmse_m,
            "max_error_m": fit.max_error_m,
        }
    if args.command == "benchmark-system":
        from .analytics import run_multi_tracker_corridor_comparison
        from .cooperation import (
            benchmark_extrinsic_drift_recovery,
            evaluate_multi_rsu_corridor_handoff,
            run_zero_oracle_bandwidth_benchmark,
        )
        from .forecasting_prob import benchmark_maneuver_forecasting
        from .smart_transport import benchmark_signal_control_suite
        from .tracking.deadline_controller import benchmark_deadline_controllers_multiseed

        seeds = tuple(int(s) for s in args.seeds)
        out_dir = args.output.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "protocol": "drivesense-full-system-benchmarks-v1",
            "seeds": list(seeds),
            "zero_oracle_cooperative_mot": run_zero_oracle_bandwidth_benchmark(seeds=seeds),
            "multi_rsu_handoff": evaluate_multi_rsu_corridor_handoff(seeds=seeds),
            "extrinsic_self_calibration": benchmark_extrinsic_drift_recovery(seed=seeds[0]),
            "imm_probabilistic_forecasting": benchmark_maneuver_forecasting(seed=seeds[0]),
            "deadline_controller": benchmark_deadline_controllers_multiseed(seeds=seeds)["summary"],
            "adaptive_signal_control": benchmark_signal_control_suite(seeds=seeds)["summary"],
            "multi_tracker_corridor": run_multi_tracker_corridor_comparison(
                seed=seeds[0], export_tracks_jsonl=out_dir / "demo_corridor.tracks.jsonl",
            ),
        }
        write_json(out_dir / "system_benchmarks.json", report)
        return {"output": str(out_dir / "system_benchmarks.json"), "seeds": list(seeds)}
    if args.command == "render-bev-gif":
        from .analytics import render_tracks_bev_gif

        return render_tracks_bev_gif(
            args.predictions,
            args.output,
            max_frames=args.max_frames,
            stride=args.stride,
            fps=args.fps,
        )
    if args.command == "export-tables":
        from .analytics import export_system_benchmark_tables

        return export_system_benchmark_tables(args.report, args.output_dir)
    if args.command == "dashboard":
        from .dashboard.server import serve_dashboard

        serve_dashboard(host=args.host, port=args.port, open_browser=args.open)
        return {"status": "stopped", "host": args.host, "port": args.port}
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
