"""Appearance samples, sequence-isolated validation and cross-frame batching."""

import bisect
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from ..datasets.bdd100k import find_root, scan
from ..datasets.common import atomic_file, digest_file, json_line, write_json


RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True, slots=True)
class CropSample:
    image: str
    sequence: str
    identity: str
    frame_index: int
    time_seconds: float
    bbox: tuple[float, float, float, float]
    category: str
    occluded: bool = False
    weather: str = "undefined"
    timeofday: str = "undefined"

    @property
    def key(self) -> tuple[str, str]:
        return (self.sequence, self.identity)


def parse_sample(row, split: str) -> CropSample:
    if row["split"] != split:
        raise ValueError(f"Expected only {split} rows, got {row['split']}")
    if not isinstance(row["identity"], list) or len(row["identity"]) != 2:
        raise ValueError("Identity must be a pair [sequence, track_id]")
    sequence, identity = row["identity"]
    if not isinstance(sequence, str) or not isinstance(identity, str) or not sequence or not identity:
        raise ValueError("Expected nonempty string sequence and track IDs")
    image = row["image"]
    relative = Path(image)
    if relative.is_absolute() or relative.drive or "\\" in image or ".." in relative.parts:
        raise ValueError(f"Invalid relative image path {image!r}")
    if relative.parts[:4] != ("images", "track", split, sequence) or len(relative.parts) != 5:
        raise ValueError(f"Image {image!r} disagrees with identity or {split} split")
    box = tuple(float(value) for value in row["bbox_xyxy"])
    if len(box) != 4 or not all(math.isfinite(value) for value in box) or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Invalid crop {box}")
    index = row["frame_index"]
    seconds = float(row["time_seconds"])
    if type(index) is not int or index < 0 or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Frame index and time must be nonnegative")
    return CropSample(
        sys.intern(image), sys.intern(sequence), sys.intern(identity), index, seconds, box,
        sys.intern(row["category"]), bool(row.get("occluded", False)),
        sys.intern(row.get("weather", "undefined")), sys.intern(row.get("timeofday", "undefined")),
    )


def read_samples(index: Path, split: str) -> list[CropSample]:
    samples = []
    with index.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            try:
                samples.append(parse_sample(json.loads(line), split))
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                raise ValueError(f"{index}:{number}: {exc}") from exc
    if not samples:
        raise ValueError(f"Empty crop index: {index}")
    return samples


def index_validation(root: Path, output: Path, *, subset: bool, policy_path=None, role=None) -> None:
    root = find_root(root.resolve())
    output = output.resolve()
    if output.is_relative_to(root) or output.suffix != ".jsonl":
        raise ValueError("Choose a .jsonl validation index outside the dataset")
    if bool(policy_path) != bool(role):
        raise ValueError("Supply both --split-policy and --evaluation-role")
    selected = None
    if policy_path:
        from ..datasets.partitions import load_policy, verified_membership

        policy = load_policy(policy_path)
        verified_membership(root / "images" / "track" / "val", policy, "val")
        selected = policy[role]
    with atomic_file(output) as handle:
        def visit(sample):
            if selected is not None and sample.sequence not in selected:
                return
            for box in sample.boxes:
                handle.write(json_line({
                    "split": "val", "image": sample.image.as_posix(), "frame_index": sample.index,
                    "time_seconds": sample.index / 5, "identity": [sample.sequence, box.identity],
                    "category": box.category, "bbox_xyxy": box.xyxy, "occluded": box.occluded,
                    **sample.attributes,
                }) + "\n")

        provenance = scan(root, ("mot",), ("val",), subset=subset, visitor=visit)
    provenance["reid_index_sha256"] = digest_file(output)["sha256"]
    if selected is not None:
        provenance["evaluation_scope"] = {
            "role": role, "sequences": sorted(selected), "policy_sha256": digest_file(policy_path)["sha256"],
        }
    write_json(output.with_suffix(".manifest.json"), provenance)


def crop_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    if len(box) != 4 or not all(math.isfinite(value) for value in box):
        raise ValueError(f"Expected finite xyxy crop: {box}")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Empty crop: {box}")
    result = (max(0, math.floor(x1)), max(0, math.floor(y1)), min(width, math.ceil(x2)), min(height, math.ceil(y2)))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Crop outside frame: {box}")
    return result


def augment_crop(image: Image.Image) -> Image.Image:
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
    if random.random() < 0.4:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.55, 1.35))
    if random.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 1.4)))
    if random.random() < 0.35:
        width, height = image.size
        inset = random.uniform(0.01, 0.10)
        dx, dy = int(width * inset), int(height * inset)
        image = image.crop((dx, dy, width - dx, height - dy))
    return image


def preprocess(crop: Image.Image, height: int, width: int, *, augment: bool = False,
               normalization=None) -> np.ndarray:
    if augment:
        crop = augment_crop(crop)
    crop = crop.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(crop, dtype=np.float32) / 255.0
    mean, std = normalization if normalization is not None else (RGB_MEAN, RGB_STD)
    pixels = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    if augment and random.random() < 0.3:
        mask_h = max(1, int(height * random.uniform(0.10, 0.35)))
        mask_w = max(1, int(width * random.uniform(0.10, 0.35)))
        top, left = random.randint(0, height - mask_h), random.randint(0, width - mask_w)
        pixels[top:top + mask_h, left:left + mask_w] = 0.0
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


class CropDataset:
    """Map a BDD crop index to normalized CHW arrays and identity indices."""

    def __init__(self, root: Path, samples: list[CropSample], height: int, width: int, *, augment: bool,
                 normalization=None):
        self.root = root.resolve()
        self.samples = samples
        self.height = height
        self.width = width
        self.augment = augment
        self.normalization = normalization
        self.identities = {key: idx for idx, key in enumerate(sorted({sample.key for sample in samples}))}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        path = (self.root / sample.image).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Image escapes dataset root: {sample.image}")
        with Image.open(path) as image:
            region = image.crop(crop_box(sample.bbox, *image.size)).convert("RGB")
        pixels = preprocess(region, self.height, self.width, augment=self.augment, normalization=self.normalization)
        return pixels, self.identities[sample.key]


class CrossFrameBatches:
    """Select distinct identities and two temporally separated crops per identity."""

    def __init__(self, samples: list[CropSample], identities_per_batch: int, min_gap: int, max_gap: int, seed: int):
        if identities_per_batch < 2 or min_gap < 1 or max_gap < min_gap:
            raise ValueError("Require >=2 identities and 1 <= min_gap <= max_gap")
        identities = defaultdict(list)
        for index, sample in enumerate(samples):
            identities[sample.key].append((sample.frame_index, index))
        self.pairs = {}
        self.sequence_keys = defaultdict(list)
        for key, observations in identities.items():
            observations.sort()
            frames = [frame for frame, _ in observations]
            eligible = []
            for frame, anchor in observations:
                start = bisect.bisect_left(frames, frame + min_gap)
                end = bisect.bisect_right(frames, frame + max_gap)
                if start < end:
                    eligible.append((anchor, start, end))
            if eligible:
                self.pairs[key] = (observations, eligible)
                self.sequence_keys[key[0]].append(key)
        if len(self.pairs) < 2:
            raise ValueError("Need at least two identities with cross-frame observations at the selected gap")
        self.batch_size = identities_per_batch
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        batches, remainder = divmod(len(self.pairs), self.batch_size)
        return batches + (remainder >= 2)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        sequences = list(self.sequence_keys)
        rng.shuffle(sequences)
        shuffled = []
        for sequence in sequences:
            keys = list(self.sequence_keys[sequence])
            rng.shuffle(keys)
            shuffled.extend(keys)
        for start in range(0, len(shuffled), self.batch_size):
            selected = shuffled[start:start + self.batch_size]
            if len(selected) < 2:
                continue
            batch = []
            for key in selected:
                observations, eligible = self.pairs[key]
                anchor, lower, upper = rng.choice(eligible)
                _, positive = observations[rng.randrange(lower, upper)]
                batch.extend((anchor, positive))
            yield batch
