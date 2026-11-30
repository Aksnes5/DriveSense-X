"""Prepare inputs and invoke the original QDTrack in a separate Python runtime."""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from drivesense.datasets.bdd100k import TRACK_CLASSES, Sample, scan
from drivesense.datasets.common import file_name, read_json, write_json

from .upstream import sha256_file

DEFAULT_CONFIG = Path("configs/bdd100k/qdtrack-frcnn_r50_fpn_12e_bdd100k.py")


def prepare_qdtrack(root: Path, output: Path, *, subset: bool = False) -> dict:
    """Convert the official validation split to the COCO-Video loader schema."""
    if output.resolve().is_relative_to(root.resolve()) or output.suffix != ".json":
        raise ValueError("Write COCO-Video JSON outside the raw dataset.")
    videos: dict[str, dict] = {}
    timestamps: dict[str, int] = defaultdict(int)
    identities: dict[tuple[str, str], int] = {}
    images: list[dict] = []
    annotations: list[dict] = []
    categories = {name: index for index, name in enumerate(TRACK_CLASSES, 1)}

    def visit(sample: Sample):
        video = videos.setdefault(sample.sequence, {"id": len(videos) + 1, "name": sample.sequence})
        image_id = len(images) + 1
        images.append({
            "id": image_id,
            "video_id": video["id"],
            "file_name": (Path(sample.sequence) / sample.image.name).as_posix(),
            "frame_id": timestamps[sample.sequence],
            "source_index": sample.index,
            "width": sample.width,
            "height": sample.height,
        })
        timestamps[sample.sequence] += 1
        for box in sample.boxes:
            identity = identities.setdefault((sample.sequence, box.identity), len(identities) + 1)
            x1, y1, x2, y2 = box.xyxy
            w, h = x2 - x1, y2 - y1
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "video_id": video["id"],
                "category_id": categories[box.category],
                "instance_id": identity,
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0,
            })

    manifest = scan(root, ("mot",), ("val",), subset=subset, visitor=visit)
    write_json(output, {
        "videos": list(videos.values()),
        "images": images,
        "annotations": annotations,
        "categories": [{"id": index, "name": name} for name, index in categories.items()],
    })
    write_json(output.with_suffix(".manifest.json"), manifest)
    return {"path": str(output), "images": len(images), "videos": len(videos)}


def command(
    *,
    python: Path,
    source: Path,
    images: Path,
    annotations: Path,
    checkpoint: Path,
    output: Path,
    config: Path,
    workers: int,
) -> list[str]:
    return [
        str(python), str(Path(__file__).with_name("_qdtrack_worker.py")), str(source / "tools/test.py"),
        str(config), str(checkpoint), "--out", str(output / "results.pkl"), "--cfg-options",
        f"data.test.ann_file={annotations}", f"data.test.img_prefix={images}",
        f"data.workers_per_gpu={workers}", "model.detector.backbone.init_cfg=None",
    ]


def _sequence_predictions(predictions: Path, annotations: Path, destination: Path) -> int:
    # Only read the results just written locally by the isolated worker.
    with predictions.open("rb") as source:
        track_results = pickle.load(source)["track_results"]
    sequences: dict[str, list[dict]] = defaultdict(list)
    for frame, class_boxes in zip(read_json(annotations)["images"], track_results, strict=True):
        sequence, image = frame["file_name"].split("/")
        file_name(sequence, "QDTrack sequence")
        file_name(image, "QDTrack frame")
        labels = []
        for category, rows in zip(TRACK_CLASSES, class_boxes, strict=True):
            for track_id, x1, y1, x2, y2, confidence in rows:
                if not all(math.isfinite(value) for value in (track_id, x1, y1, x2, y2, confidence)):
                    raise ValueError(f"Nonfinite QDTrack prediction in {frame['file_name']}")
                if track_id < 0 or int(track_id) != track_id:
                    raise ValueError(f"Invalid QDTrack track ID in {frame['file_name']}")
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(frame["width"], x2), min(frame["height"], y2)
                if x2 > x1 and y2 > y1:
                    labels.append({
                        "id": int(track_id), "category": category, "score": float(confidence),
                        "box2d": {"x1": float(x1), "y1": float(y1),
                                  "x2": float(max(x1, x2 - 1)), "y2": float(max(y1, y2 - 1))},
                    })
        sequences[sequence].append({"name": image, "index": frame["source_index"], "labels": labels})
    destination.mkdir()
    for sequence, frames in sequences.items():
        write_json(destination / f"{sequence}.json", sorted(frames, key=lambda row: row["index"]))
    return len(sequences)


def run_qdtrack(
    *,
    python: Path,
    source: Path,
    images: Path,
    annotations: Path,
    checkpoint: Path,
    output: Path,
    config: Path | None = None,
    workers: int = 2,
    dry_run: bool = False,
) -> dict:
    python, source, images, annotations, checkpoint, output = (
        path.absolute() for path in (python, source, images, annotations, checkpoint, output)
    )
    config = config.resolve() if config else source / DEFAULT_CONFIG
    if workers < 0:
        raise ValueError("QDTrack workers must be nonnegative.")
    if python == Path(sys.executable).absolute():
        raise ValueError("Select the Python executable from the isolated QDTrack environment.")
    plan = command(
        python=python, source=source, images=images, annotations=annotations,
        checkpoint=checkpoint, output=output, config=config, workers=workers,
    )
    result: dict = {"commands": [plan], "predictions": str(output / "predictions")}
    if dry_run:
        return result
    for path in (python, config, checkpoint, annotations, source / "tools/test.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not images.is_dir():
        raise FileNotFoundError(images)
    output.mkdir(parents=True, exist_ok=False)
    result.update({
        "checkpoint_sha256": sha256_file(checkpoint),
        "annotations_sha256": sha256_file(annotations),
        "config_sha256": sha256_file(config),
    })
    receipt = source / ".source.json"
    if receipt.is_file():
        result["source"] = json.loads(receipt.read_text(encoding="utf-8"))
    write_json(output / "run.json", result)
    subprocess.run(plan, cwd=source, env=os.environ | {"PYTHONPATH": str(source)}, check=True)
    result["sequences"] = _sequence_predictions(
        output / "results.pkl", annotations, output / "predictions"
    )
    write_json(output / "run.json", result)
    return result
