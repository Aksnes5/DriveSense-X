"""Offline KITTI Tracking 2D verification and class-specific MOT export."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .common import DatasetError, digest_file, json_line, read_json, write_json


PARTITION_COUNTS = {"training": 21, "testing": 29}
CLASS_NAMES = {"car", "van", "truck", "pedestrian", "person_sitting", "cyclist", "tram", "misc", "dontcare"}
EVALUATION_CLASSES = ("car", "pedestrian")
FRAME_RATE = 10


@dataclass(frozen=True)
class KittiLabel:
    frame_index: int
    track_id: int
    category: str
    truncation: int
    occlusion: int
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class KittiSequence:
    sequence_id: str
    partition: str
    images: tuple[Path, ...]
    width: int
    height: int
    labels: tuple[KittiLabel, ...]
    label_path: Path | None
    image_index_sha256: str


def read_labels(path: Path, frame_count: int) -> tuple[KittiLabel, ...]:
    labels = []
    observations = set()
    with path.open(encoding="utf-8-sig") as lines:
        for number, raw_line in enumerate(lines, 1):
            row = raw_line.split()
            if not row:
                continue
            where = f"{path}:{number}"
            if len(row) != 17:
                raise DatasetError(f"Expected 17 ground-truth columns at {where}")
            category = row[2].casefold()
            if category == "person":
                category = "person_sitting"
            if category not in CLASS_NAMES:
                raise DatasetError(f"Unknown KITTI category at {where}: {row[2]}")
            try:
                frame, track_id = map(int, row[:2])
                attributes = tuple(map(float, row[3:]))
            except ValueError as exc:
                raise DatasetError(f"Invalid KITTI number at {where}") from exc
            if not all(math.isfinite(value) for value in attributes):
                raise DatasetError(f"Nonfinite KITTI value at {where}")
            truncation, occlusion = attributes[:2]
            allowed_truncation = {-1, 0, 1, 2} if category == "dontcare" else {0, 1, 2}
            allowed_occlusion = {-1, 0, 1, 2, 3} if category == "dontcare" else {0, 1, 2, 3}
            if not 0 <= frame < frame_count or truncation not in allowed_truncation or occlusion not in allowed_occlusion:
                raise DatasetError(f"Invalid KITTI frame or visibility code at {where}")
            bbox = attributes[3:7]
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                raise DatasetError(f"Invalid KITTI 2D box at {where}")
            if category != "dontcare":
                if track_id < 0 or (frame, track_id) in observations:
                    raise DatasetError(f"Negative or duplicate KITTI track ID at {where}")
                observations.add((frame, track_id))
            labels.append(KittiLabel(frame, track_id, category, int(truncation), int(occlusion), bbox))
    return tuple(sorted(labels, key=lambda row: (row.frame_index, row.track_id)))


def read_sequence(folder: Path, partition: str, label: Path | None, *, decode_images: bool) -> KittiSequence:
    images = tuple(sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".png"))
    if not images:
        raise DatasetError(f"No KITTI PNG frames in {folder}")
    size = None
    image_index = hashlib.sha256()
    for index, path in enumerate(images):
        if path.name != f"{index:06d}.png":
            raise DatasetError(f"Expected frame {index:06d}.png in {folder}, found {path.name}")
        try:
            with Image.open(path) as image:
                if image.format != "PNG":
                    raise DatasetError(f"Image is not a PNG: {path}")
                if size is None:
                    size = image.size
                if image.size != size:
                    raise DatasetError(f"Frame dimensions differ within a KITTI sequence: {path}")
                if decode_images:
                    image.load()
        except (OSError, Image.DecompressionBombError) as exc:
            raise DatasetError(f"Cannot read KITTI frame {path}: {exc}") from exc
        image_index.update(f"{path.name}\0{path.stat().st_size}\n".encode())
    labels = read_labels(label, len(images)) if label is not None else ()
    return KittiSequence(folder.name, partition, images, *size, labels, label, image_index.hexdigest())


def read_partition(root: Path, partition: str, *, subset: bool = False, decode_images: bool = False) -> dict[str, KittiSequence]:
    if partition not in PARTITION_COUNTS:
        raise DatasetError(f"Unknown KITTI partition: {partition}")
    images = root / partition / "image_02"
    if not images.is_dir():
        raise DatasetError(f"Missing left camera images: {images}")
    names = sorted(entry.name for entry in images.iterdir() if entry.is_dir() and not entry.name.startswith("."))
    expected = {f"{index:04d}" for index in range(PARTITION_COUNTS[partition])}
    if not names or set(names) - expected or (not subset and set(names) != expected):
        raise DatasetError(f"Incomplete or invalid KITTI {partition} sequence IDs in {images}")
    label_dir = root / partition / "label_02"
    if partition == "testing":
        if label_dir.is_dir() and any(label_dir.glob("*.txt")):
            raise DatasetError(f"Unexpected test ground truth in {label_dir}")
    elif not label_dir.is_dir():
        raise DatasetError(f"Missing KITTI training labels: {label_dir}")
    return {
        name: read_sequence(
            images / name, partition, label_dir / f"{name}.txt" if partition == "training" else None,
            decode_images=decode_images,
        )
        for name in names
    }


def read_splits(path: Path, sequences: dict[str, KittiSequence], *, subset: bool) -> dict[str, list[str]]:
    value = read_json(path)
    if not isinstance(value, dict) or set(value) != {"train", "val"}:
        raise DatasetError("Expected a KITTI split JSON object containing train and val")
    seen = set()
    result = {}
    for split, names in value.items():
        if not isinstance(names, list) or not names or not all(isinstance(name, str) for name in names):
            raise DatasetError(f"Expected a nonempty list of sequence IDs in {split}")
        if len(set(names)) != len(names) or seen.intersection(names):
            raise DatasetError(f"Duplicate sequence or train/val leakage in {split}")
        if unknown := set(names) - sequences.keys():
            raise DatasetError(f"Unknown KITTI training sequences: {sorted(unknown)}")
        seen.update(names)
        result[split] = sorted(names)
    if not subset and seen != sequences.keys():
        raise DatasetError("Training and validation split map must cover the installed KITTI training partition")
    return result


def sequence_metadata(sequence: KittiSequence) -> dict:
    return {
        "frames": len(sequence.images), "width": sequence.width, "height": sequence.height,
        "image_index_sha256": sequence.image_index_sha256,
        "annotation_sha256": digest_file(sequence.label_path)["sha256"] if sequence.label_path else None,
        "labels_per_class": dict(Counter(label.category for label in sequence.labels)),
    }


def write_sequence(target: Path, sequence: KittiSequence, category: str, mode: str) -> None:
    image_dir = target / "img1"
    image_dir.mkdir(parents=True)
    for index, source in enumerate(sequence.images, start=1):
        destination = image_dir / f"{index:06d}.png"
        if mode == "hardlink":
            os.link(source, destination)
        elif mode == "symlink":
            destination.symlink_to(source)
        else:
            shutil.copyfile(source, destination)
    (target / "seqinfo.ini").write_text(
        f"[Sequence]\nname={target.name}\nimDir=img1\nframeRate={FRAME_RATE}\n"
        f"seqLength={len(sequence.images)}\nimWidth={sequence.width}\nimHeight={sequence.height}\nimExt=.png\n",
        encoding="utf-8", newline="\n",
    )
    if sequence.label_path is None:
        return
    ground_truth = target / "gt"
    ground_truth.mkdir()
    with (
        (ground_truth / "gt.txt").open("w", encoding="utf-8", newline="\n") as mot,
        (ground_truth / "kitti_2d_metadata.jsonl").open("w", encoding="utf-8", newline="\n") as source_rows,
    ):
        for label in sequence.labels:
            x1, y1, x2, y2 = label.bbox_xyxy
            kept = label.category == category and label.truncation == 0 and label.occlusion < 3
            source_rows.write(json_line({
                "frame_index": label.frame_index, "track_id": label.track_id, "category": label.category,
                "bbox_xyxy": label.bbox_xyxy, "truncation": label.truncation, "occlusion": label.occlusion,
                "exported_to_gt": kept,
            }) + "\n")
            if kept:
                mot.write(
                    f"{label.frame_index + 1},{label.track_id + 1},"
                    f"{x1 + 1:.9g},{y1 + 1:.9g},{x2 - x1:.9g},{y2 - y1:.9g},1,1,-1\n"
                )


def export_mot(
    root: Path, output: Path, split: str, category: str,
    mode: str, split_file: Path | None, *, subset: bool,
) -> dict:
    root, output = root.resolve(), output.resolve()
    if mode not in ("hardlink", "copy", "symlink"):
        raise DatasetError(f"Unknown KITTI export image mode: {mode}")
    if output.exists() or output.is_relative_to(root):
        raise DatasetError("Choose a new MOT export directory outside the raw KITTI dataset")
    if split not in ("train", "val", "test") or category not in EVALUATION_CLASSES:
        raise DatasetError("Invalid KITTI split or class")
    partition = "testing" if split == "test" else "training"
    if (split == "test") == (split_file is not None):
        raise DatasetError("Provide --splits for train/val. Test uses the separate official testing partition.")
    sequences = read_partition(root, partition, subset=subset)
    split_map = read_splits(split_file, sequences, subset=subset) if split_file else {"test": list(sequences)}
    selected = split_map[split]
    manifest = {
        "schema_version": 1, "dataset": "KITTI Tracking 2D", "raw_root": str(root),
        "partition": partition, "split": split, "splits": split_map, "export_category": category,
        "split_file_sha256": digest_file(split_file)["sha256"] if split_file else None,
        "image_mode": mode, "subset_allowed": subset, "fps": FRAME_RATE,
        "sequences": {name: sequence_metadata(sequences[name]) for name in selected},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drivesense-kitti-") as temporary:
        staging = Path(temporary) / "export"
        staging.mkdir()
        names = [f"KITTI-{partition}-{name}" for name in selected]
        for name, sequence_name in zip(selected, names, strict=True):
            write_sequence(staging / sequence_name, sequences[name], category, mode)
        (staging / "seqmap.txt").write_text("name\n" + "\n".join(names) + "\n", encoding="utf-8", newline="\n")
        write_json(staging / "manifest.json", manifest)
        staging.rename(output)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Offline KITTI Tracking 2D tools")
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Validate local KITTI images and training annotations")
    export = commands.add_parser("export-mot", help="Export one KITTI class and split for MOT-format interchange")
    for command in (verify, export):
        command.add_argument("--root", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--allow-subset", action="store_true")
    verify.add_argument("--partition", choices=("training", "testing", "all"), default="training")
    verify.add_argument("--decode-images", action="store_true")
    export.add_argument("--split", required=True, choices=("train", "val", "test"))
    export.add_argument("--splits", type=Path, help="Disjoint train/val sequence map for the official training partition")
    export.add_argument("--class", dest="category", choices=EVALUATION_CLASSES, required=True)
    export.add_argument("--image-mode", choices=("hardlink", "copy", "symlink"), default="hardlink")
    args = parser.parse_args(argv)

    try:
        root, output = args.root.resolve(), args.output.resolve()
        if args.command == "verify":
            if output.suffix != ".json" or output.is_relative_to(root):
                raise DatasetError("Write the manifest to a .json file outside the raw KITTI dataset")
            partitions = PARTITION_COUNTS if args.partition == "all" else (args.partition,)
            manifest = {
                "schema_version": 1, "dataset": "KITTI Tracking 2D", "raw_root": str(root),
                "subset_allowed": args.allow_subset, "image_payload_decoded": args.decode_images,
                "partitions": {
                    partition: {
                        name: sequence_metadata(sequence) for name, sequence in read_partition(
                            root, partition, subset=args.allow_subset, decode_images=args.decode_images,
                        ).items()
                    }
                    for partition in partitions
                },
            }
            write_json(output, manifest)
        else:
            export_mot(root, output, args.split, args.category, args.image_mode, args.splits, subset=args.allow_subset)
        print(json.dumps({"output": str(output)}))
    except (OSError, ValueError) as exc:
        print(f"kitti: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
