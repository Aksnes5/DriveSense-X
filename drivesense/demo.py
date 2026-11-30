"""Run a baseline and adaptive tracker on the same local clip."""

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .core import load_config, read_lines
from .datasets.common import read_json, write_json
from .runtime import infer
from .sources import opencv


def compare_tracks(baseline: Path, adaptive: Path) -> dict:
    left, right = read_lines(baseline), read_lines(adaptive)
    try:
        left_header, right_header = next(left, None), next(right, None)
        for header in (left_header, right_header):
            if not header or header.get("type") != "tracks" or header.get("version") != 1:
                raise ValueError("Expected a DriveSense-X track result for both runs")
        sequence = None
        count = 0
        for left_row, right_row in zip_longest(left, right):
            if left_row is None or right_row is None or left_row["frame"] != right_row["frame"]:
                raise ValueError(f"Comparison runs selected different frames after {count} matched frames")
            frame = left_row["frame"]
            if sequence is None:
                sequence = frame["sequence"]
            if sequence != frame["sequence"]:
                raise ValueError("Comparison requires one video or image sequence")
            count += 1
        if not count:
            raise ValueError("Comparison input produced no tracked frames")
    finally:
        left.close()
        right.close()
    left_manifest, right_manifest = left_header["manifest"], right_header["manifest"]

    def detector_setup(manifest):
        config = manifest["config"]
        detector = {
            key: value for key, value in config["detector"].items()
            if key not in ("weights", "strong_weights")
        }
        models = {
            key: item["sha256"] for key, item in manifest["models"].items()
            if key in ("detector", "strong_detector")
        }
        return detector, models, config["device"], config["precision"]

    cache_sha = left_manifest.get("detection_cache_sha256")
    if cache_sha and cache_sha == right_manifest.get("detection_cache_sha256"):
        evidence = "shared_detection_cache"
    elif detector_setup(left_manifest) == detector_setup(right_manifest):
        evidence = "matching_detector_configuration"
    else:
        evidence = "different_detector_configuration"
    return {"sequence": sequence, "frames": count, "detection_comparability": evidence}


def render_comparison(baseline: Path, adaptive: Path, output: Path, expected_frames: int) -> None:
    cv2 = opencv()
    left = cv2.VideoCapture(str(baseline))
    right = cv2.VideoCapture(str(adaptive))
    writer = None
    try:
        if not left.isOpened() or not right.isOpened():
            raise ValueError("Cannot open both annotated comparison videos")
        fps = left.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or not math.isclose(
            fps, right.get(cv2.CAP_PROP_FPS), rel_tol=1e-5,
        ):
            raise ValueError("Annotated comparison videos have incompatible frame rates")
        dimensions = None
        count = 0
        while True:
            has_left, left_image = left.read()
            has_right, right_image = right.read()
            if not has_left and not has_right:
                break
            if not has_left or not has_right or left_image.shape != right_image.shape:
                raise ValueError("Annotated comparison videos differ in length or frame dimensions")
            height, width = left_image.shape[:2]
            if writer is None:
                dimensions = (height, width)
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * width, height + 32))
                if not writer.isOpened():
                    raise ValueError(f"Cannot create comparison video at {output}")
            if dimensions != (height, width):
                raise ValueError("Comparison video frame dimensions changed")
            canvas = np.full((height + 32, width * 2, 3), 24, dtype=np.uint8)
            canvas[32:, :width] = left_image
            canvas[32:, width:] = right_image
            for x, title in ((8, "Baseline"), (width + 8, "DriveSense-X adaptive")):
                cv2.putText(canvas, title, (x, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 245, 245), 1, cv2.LINE_AA)
            writer.write(canvas)
            count += 1
        if count != expected_frames:
            raise ValueError(f"Video decoded {count} frames, expected {expected_frames}")
    finally:
        left.release()
        right.release()
        if writer is not None:
            writer.release()
    if not output.is_file() or output.stat().st_size == 0:
        raise ValueError(f"Comparison video contains no bytes at {output}")


def compare(args, *, run_infer=infer) -> dict:
    if args.source_kind not in ("video", "sequence"):
        raise ValueError("Comparison requires a local video or one image sequence")
    left = load_config(args.baseline_config.resolve())
    right = load_config(args.adaptive_config.resolve())
    if right.tracker_kind != "adaptive":
        raise ValueError("The adaptive comparison configuration must use tracker_kind=adaptive")
    if left.frame_stride != right.frame_stride:
        raise ValueError("Comparison configurations must use the same source frame stride")
    if left.perturbation != right.perturbation or (left.perturbation and left.seed != right.seed):
        raise ValueError("Comparison configurations must use the same source perturbation and perturbation seed")
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Choose a new comparison output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = str(Path(args.source).expanduser().resolve())
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-demo-") as temporary:
        work = Path(temporary)
        staging = work / "comparison"
        staging.mkdir()
        runs = {}
        for label, config in (("baseline", left), ("adaptive", right)):
            runner = SimpleNamespace(
                source=source, source_kind=args.source_kind, output=staging / f"{label}.jsonl",
                cache=args.cache, cache_pin=getattr(args, "cache_pin", None),
                debug=args.debug, video=work / f"{label}.mp4" if args.render else None,
            )
            run_infer(runner, config)
            metrics_path = runner.output.with_suffix(".runtime.json")
            metrics = read_json(metrics_path)
            metrics["output"] = str(output / runner.output.name)
            write_json(metrics_path, metrics)
            runs[label] = {"tracker": config.tracker_kind, "tracks": runner.output.name, "runtime": metrics_path.name}
        manifest = compare_tracks(staging / "baseline.jsonl", staging / "adaptive.jsonl")
        if args.render:
            render_comparison(work / "baseline.mp4", work / "adaptive.mp4", staging / "comparison.mp4", manifest["frames"])
        manifest.update({
            "runtime_execution": "sequential", "source": source, "source_kind": args.source_kind, "runs": runs,
            "video": "comparison.mp4" if args.render else None,
        })
        write_json(staging / "comparison.json", manifest)
        if output.exists():
            raise ValueError(f"Output appeared during comparison: {output}")
        staging.rename(output)
    return {**manifest, "output": str(output)}


def main() -> int:
    cli = argparse.ArgumentParser(description="Compare DriveSense-X on a local clip")
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("compare", help="Run and compare baseline and adaptive tracking")
    command.add_argument("--baseline-config", required=True, type=Path)
    command.add_argument("--adaptive-config", required=True, type=Path)
    command.add_argument("--source", required=True)
    command.add_argument("--source-kind", required=True, choices=("video", "sequence"))
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--cache", type=Path, help="Replay the same verified detection cache in both runs")
    command.add_argument("--cache-pin", type=Path)
    command.add_argument("--render", action="store_true", help="Save an annotated side-by-side MP4")
    command.add_argument("--debug", action="store_true", help="Include structured association details")
    args = cli.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = compare(args)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"drivesense demo: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
