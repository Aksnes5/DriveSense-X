"""Inspect BDD100K 2020 annotations and produce training datasets."""

import hashlib
import math
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from .acquisition import DET_LABEL_NAMES, IMAGE_SUFFIXES
from .common import DatasetError, atomic_file, digest_file, file_name, json_line, read_json, write_json


TRACK_CLASSES = ("pedestrian", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
DET_CLASSES = TRACK_CLASSES + ("traffic light", "traffic sign")
ALIASES = {"person": "pedestrian", "bike": "bicycle", "motor": "motorcycle", "van": "car", "caravan": "car"}
SPLITS = ("train", "val", "test")
MINIMUMS = {"det": {"train": 69_863, "val": 10_000}, "mot": {"train": 1_400, "val": 200}}
FRAME_RATE = 5


@dataclass(frozen=True)
class ObjectBox:
    category: str
    xyxy: tuple[float, float, float, float]
    identity: str | None
    occluded: bool
    truncated: bool


@dataclass(frozen=True)
class Sample:
    split: str
    sequence: str
    image: Path
    width: int
    height: int
    index: int | None
    attributes: dict[str, str]
    boxes: list[ObjectBox]


def find_root(path: Path) -> Path:
    candidates = [root for root in (path, path / "bdd100k") if (root / "images").is_dir()]
    if len(candidates) != 1:
        raise DatasetError(f"Expected a single BDD100K root containing images/ under {path}")
    return candidates[0]


def indexed(directory: Path, *, directories=False, suffixes=IMAGE_SUFFIXES, stems=False) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    result = {}
    names = set()
    for entry in sorted(directory.iterdir()):
        if entry.name.startswith("."):
            continue
        if directories:
            if not entry.is_dir():
                continue
        elif not entry.is_file() or entry.suffix.lower() not in suffixes:
            continue
        key = entry.stem if stems else entry.name
        if key.casefold() in names:
            raise DatasetError(f"Duplicate name in {directory}: {key}")
        result[key] = entry
        names.add(key.casefold())
    return result


def inventory(root: Path) -> dict:
    data = {}
    owners = {}
    for split in SPLITS:
        det = indexed(root / "images" / "100k" / split, stems=True)
        mot = indexed(root / "images" / "track" / split, directories=True)
        data[split] = {"det": det, "mot": mot}
        for sequence in det.keys() | mot.keys():
            previous = owners.setdefault(sequence.casefold(), split)
            if previous != split:
                raise DatasetError(f"Sequence leakage: {sequence} occurs in {previous} and {split}")
    return data


def det_annotation(root: Path, split: str) -> Path:
    candidates = [
        root / layout / name
        for layout in ("labels/det_20", "labels-20/det")
        for name, canonical in DET_LABEL_NAMES.items()
        if canonical == f"det_{split}.json"
    ]
    found = [path for path in candidates if path.is_file()]
    if len(found) != 1:
        raise DatasetError(f"Expected one {split} detection annotation file, e.g. {candidates[0]}")
    return found[0]


def track_annotations(root: Path, split: str) -> dict[str, Path]:
    candidates = [
        root / "labels" / "box_track_20" / split,
        root / "labels-20" / "box-track" / split,
    ]
    found = [path for path in candidates if path.is_dir()]
    if len(found) != 1:
        raise DatasetError(f"Expected one {split} tracking annotation directory, e.g. {candidates[0]}")
    return indexed(found[0], suffixes={".json"}, stems=True)


def frames(path: Path) -> list[dict]:
    value = read_json(path)
    if isinstance(value, dict):
        value = value.get("frames")
    if not isinstance(value, list) or not value or any(not isinstance(frame, dict) for frame in value):
        raise DatasetError(f"Expected nonempty Scalabel frames in {path}")
    return value


def attributes(row: dict) -> dict:
    value = row.get("attributes")
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise DatasetError("Scalabel attributes must be an object")
    return {name.casefold(): value for name, value in value.items()}


def flag(row: dict, name: str) -> bool:
    return row.get(name) in (True, "true", "True", "1")


def pixel_box(box, width: int, height: int) -> tuple[float, float, float, float] | None:
    keys = ("x1", "y1", "x2", "y2")
    if not isinstance(box, dict):
        return None
    values = tuple(box.get(key) for key in keys)
    try:
        valid = all(type(value) in (int, float) and math.isfinite(value) for value in values)
    except OverflowError:
        return None
    if not valid:
        return None
    x1, y1, x2, y2 = values
    if x1 > x2 or y1 > y2:
        return None
    # Scalabel uses inclusive maximum pixel coordinates.
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(width), x2 + 1), min(float(height), y2 + 1)
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def image_size(path: Path, *, read_size: bool, decode: bool) -> tuple[int, int]:
    if not read_size and not decode:
        return (1280, 720)
    try:
        from PIL import Image
    except ImportError as exc:
        raise DatasetError("Install Pillow to read or decode image dimensions") from exc
    try:
        with Image.open(path) as image:
            if decode:
                image.load()
            return image.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise DatasetError(f"Cannot read image {path}: {exc}") from exc


def boxes_for(frame: dict, *, classes: tuple, size: tuple, skipped: Counter, tracking: bool) -> list[ObjectBox]:
    labels = frame.get("labels")
    if labels is None:
        return []
    if not isinstance(labels, list) or any(not isinstance(label, dict) for label in labels):
        raise DatasetError(f"Invalid labels in frame {frame.get('name')}")
    boxes = []
    identities = set()
    for label in labels:
        category = label.get("category")
        if not isinstance(category, str):
            raise DatasetError(f"Invalid category in frame {frame.get('name')}")
        category = ALIASES.get(category, category)
        attrs = attributes(label)
        if flag(attrs, "crowd") or flag(attrs, "iscrowd") or flag(attrs, "ignore"):
            skipped["crowd_or_ignore"] += 1
            continue
        if category not in classes:
            skipped["outside_task_categories"] += 1
            continue
        box = pixel_box(label.get("box2d"), *size)
        if box is None:
            skipped["invalid_box"] += 1
            continue
        identity = None
        if tracking:
            raw_id = label.get("id")
            if type(raw_id) not in (str, int) or str(raw_id).strip() == "":
                raise DatasetError(f"Missing track ID in {frame.get('name')}")
            identity = str(raw_id)
            if identity in identities:
                raise DatasetError(f"Duplicate track ID {identity} in {frame.get('name')}")
            identities.add(identity)
        boxes.append(ObjectBox(category, box, identity, flag(attrs, "occluded"), flag(attrs, "truncated")))
    return boxes


def frame_index(frame: dict) -> int:
    value = frame.get("frameIndex", frame.get("index"))
    if type(value) is not int or value < 0:
        raise DatasetError(f"Invalid frame index in {frame.get('name')}")
    return value


def detection_frames(split: str, images: dict[str, Path], annotation: Path):
    annotated = set()
    for frame in frames(annotation):
        name = file_name(frame.get("name"), "detection image name")
        sequence = Path(name).stem
        path = images.get(sequence)
        if path is None or path.name != name:
            raise DatasetError(f"Missing {split} detection image {name}")
        if sequence in annotated:
            raise DatasetError(f"Duplicate {split} detection annotation {name}")
        if frame.get("videoName") not in (None, sequence):
            raise DatasetError(f"Video name differs from detection image ID: {name}")
        annotated.add(sequence)
        yield frame, path, sequence, None


def tracking_frames(split: str, sequences: dict[str, Path], annotations: dict[str, Path], *, subset: bool):
    if not sequences or not set(sequences) <= annotations.keys():
        missing = sorted(sequences.keys() - annotations.keys())[:5]
        raise DatasetError(f"Missing {split} tracking sequences or their annotations: {missing}")
    if not subset and (missing := sorted(annotations.keys() - sequences.keys())[:5]):
        raise DatasetError(f"Missing {split} images for annotated sequences: {missing}")
    for sequence, directory in sequences.items():
        images = indexed(directory)
        expected = set()
        values = frames(annotations[sequence])
        indices = set()
        ordered_frames = []
        for frame in values:
            name = file_name(frame.get("name"), "tracking image name")
            idx = frame_index(frame)
            if frame.get("videoName") not in (None, sequence):
                raise DatasetError(f"Video name differs from tracking sequence: {name}")
            if name in expected or idx in indices:
                raise DatasetError(f"Duplicate tracking name or frame index in {sequence}: {name}")
            if name not in images:
                raise DatasetError(f"Missing {split} tracking image {sequence}/{name}")
            expected.add(name)
            indices.add(idx)
            ordered_frames.append((frame, images[name], sequence, idx))
        if unexpected := sorted(images.keys() - expected)[:5]:
            raise DatasetError(f"Images without matching annotations in {sequence}: {unexpected}")
        yield from sorted(ordered_frames, key=lambda row: row[3])


def scan(
    root: Path, tasks: tuple[str, ...], splits: tuple[str, ...], *, subset: bool,
    decode: bool = False, visitor: Callable[[Sample], None] | None = None,
) -> dict:
    present = inventory(root)
    manifest = {
        "schema_version": 1,
        "dataset": "BDD100K",
        "release": "2020",
        "root": str(root),
        "subset_allowed": subset,
        "image_validation": "decode" if decode else "headers" if visitor else "existence_and_size",
        "split_counts": {split: {task: len(items) for task, items in entry.items()} for split, entry in present.items()},
        "classes": {"det": DET_CLASSES, "mot": TRACK_CLASSES},
        "mot_fps": FRAME_RATE,
        "tasks": {},
        "archives": [read_json(path) for path in sorted((root / ".drivesense" / "archives").glob("*.json"))],
    }
    for task in tasks:
        manifest["tasks"][task] = {}
        for split in splits:
            manifest["tasks"][task][split] = scan_split(
                root, task, split, present[split][task], subset=subset, decode=decode, visitor=visitor,
            )
    return manifest


def scan_split(root, task, split, images, *, subset, decode, visitor) -> dict:
    tracking = task == "mot"
    minimum = MINIMUMS[task][split]
    if not subset and len(images) < minimum:
        raise DatasetError(
            f"Incomplete {task} {split}: {len(images)} < {minimum}. "
            "Use --allow-subset for a deliberate subset."
        )
    if tracking:
        annotations = track_annotations(root, split)
        paths = [annotations[key] for key in images if key in annotations]
        rows = tracking_frames(split, images, annotations, subset=subset)
    else:
        annotation = det_annotation(root, split)
        paths = [annotation]
        rows = detection_frames(split, images, annotation)

    classes = TRACK_CLASSES if tracking else DET_CLASSES
    skipped = Counter()
    category_counts = Counter()
    image_index = hashlib.sha256()
    frame_count = 0
    for frame, path, sequence, index in rows:
        size_bytes = path.stat().st_size
        if size_bytes == 0:
            raise DatasetError(f"Empty image: {path}")
        size = image_size(path, read_size=visitor is not None, decode=decode)
        boxes = boxes_for(frame, classes=classes, size=size, skipped=skipped, tracking=tracking)
        category_counts.update(box.category for box in boxes)
        relative = path.relative_to(root)
        image_index.update(f"{relative.as_posix()}\0{size_bytes}\n".encode("utf-8"))
        frame_count += 1
        if visitor:
            attrs = attributes(frame)
            conditions = {}
            for key in ("timeofday", "weather", "scene"):
                value = attrs.get(key)
                conditions[key] = value.strip().lower() if isinstance(value, str) and value.strip() else "undefined"
            visitor(Sample(split, sequence, relative, *size, index, conditions, boxes))

    units = len(images) if tracking else frame_count
    if not frame_count or not category_counts:
        raise DatasetError(f"No usable {task} annotations in {split}")
    if not subset and units < minimum:
        raise DatasetError(f"Incomplete {task} {split}: {units} < {minimum}. Use --allow-subset for a deliberate subset.")
    result = {
        "annotated_frames": frame_count,
        "sequences": units,
        "boxes_per_category": dict(category_counts),
        "skipped_boxes": dict(skipped),
        "annotations": {path.relative_to(root).as_posix(): digest_file(path)["sha256"] for path in paths},
        "image_paths_sizes_sha256": image_index.hexdigest(),
    }
    if not tracking:
        result["images_without_annotation"] = len(images) - frame_count
    return result


def yolo_line(box: ObjectBox, width: int, height: int) -> str:
    x1, y1, x2, y2 = box.xyxy
    xywh = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
    return f"{DET_CLASSES.index(box.category)} " + " ".join(f"{coordinate:.9g}" for coordinate in xywh)


def convert_yolo(root: Path, output: Path, *, subset: bool, mode: str, policy_path=None) -> dict:
    if output.exists() or output.is_relative_to(root):
        raise DatasetError("Use a new YOLO output directory outside the raw dataset")
    forbidden = set()
    if policy_path is not None:
        from .partitions import load_policy, verified_membership

        policy = load_policy(policy_path)
        verified_membership(root / "images" / "track" / "val", policy, "val")
        forbidden = {name.casefold() for name in policy["final"]}
    excluded = 0
    written = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-") as directory:
        stage = Path(directory) / "dataset"
        stage.mkdir()
        for split in SPLITS[:2]:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
        with (stage / "metadata.jsonl").open("w", encoding="utf-8", newline="\n") as metadata:
            def visit(sample: Sample):
                nonlocal excluded
                if sample.sequence.casefold() in forbidden:
                    if sample.split == "train":
                        raise DatasetError("A final MOT sequence occurs in DET training images")
                    excluded += 1
                    return
                source = root / sample.image
                target = stage / "images" / sample.split / source.name
                if mode == "hardlink":
                    os.link(source, target)
                elif mode == "symlink":
                    target.symlink_to(source)
                else:
                    shutil.copyfile(source, target)
                labels = stage / "labels" / sample.split / f"{source.stem}.txt"
                text = "".join(yolo_line(box, sample.width, sample.height) + "\n" for box in sample.boxes)
                labels.write_text(text, encoding="utf-8", newline="\n")
                metadata.write(json_line({
                    "split": sample.split, "image": target.relative_to(stage).as_posix(),
                    **sample.attributes, "width": sample.width, "height": sample.height,
                }) + "\n")
                written[sample.split] += 1

            manifest = scan(root, ("det",), ("train", "val"), subset=subset, visitor=visit)
        if not written["val"]:
            raise DatasetError("No development images remain after sequence filtering")
        (stage / "data.yaml").write_text(
            f"path: {json_line(output.as_posix())}\ntrain: images/train\nval: images/val\n"
            f"names: {json_line(list(DET_CLASSES))}\n",
            encoding="utf-8", newline="\n",
        )
        manifest["image_mode"] = mode
        manifest["split_policy_sha256"] = digest_file(policy_path)["sha256"] if policy_path else None
        manifest["final_sequences_excluded_from_det_validation"] = excluded
        manifest["images_written"] = dict(written)
        write_json(stage / "manifest.json", manifest)
        if output.exists():
            raise DatasetError(f"YOLO output already exists: {output}")
        stage.rename(output)
    return manifest


def export_reid(root: Path, output: Path, *, subset: bool) -> dict:
    if output.is_relative_to(root) or output.suffix != ".jsonl":
        raise DatasetError("ReID output must be a .jsonl file outside the raw dataset")
    with atomic_file(output) as handle:
        def visit(sample: Sample):
            for box in sample.boxes:
                handle.write(json_line({
                    "split": sample.split,
                    "image": sample.image.as_posix(),
                    "frame_index": sample.index,
                    "time_seconds": sample.index / FRAME_RATE,
                    "identity": [sample.sequence, box.identity],
                    "category": box.category,
                    "bbox_xyxy": box.xyxy,
                    "occluded": box.occluded,
                    "truncated": box.truncated,
                    "width": sample.width,
                    "height": sample.height,
                    **sample.attributes,
                }) + "\n")

        manifest = scan(root, ("mot",), ("train",), subset=subset, visitor=visit)
    manifest["reid_index_sha256"] = digest_file(output)["sha256"]
    write_json(output.with_suffix(".manifest.json"), manifest)
    return manifest
