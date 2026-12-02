"""Assign detector proposals to sequence-scoped MOT identities."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core import array_sha256
from ..datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes, boxes_for, flag, frames, pixel_box, track_annotations
from ..datasets.common import json_line
from ..runtime import frame_signature, ready_frames
from ..tracking.association import assign, pairwise_iou


def identify_proposals(detections, truth, ignored, minimum_iou, margin):
    """Return one trusted identity at most per object. Neither crowd nor duplicate boxes provide targets."""
    boxes = np.asarray([item.bbox for item in detections], dtype=np.float64).reshape(-1, 4)
    overlaps = pairwise_iou(boxes, [item.bbox for item in truth])
    classes = [TRACK_CLASSES.index(item.category) for item in truth]
    compatible = np.asarray([item.class_id for item in detections])[:, None] == np.asarray(classes)[None, :]
    ignore = np.asarray(ignored, dtype=np.float64).reshape(-1, 4)
    intersections = np.prod(np.maximum(
        0.0, np.minimum(boxes[:, None, 2:], ignore[None, :, 2:]) - np.maximum(boxes[:, None, :2], ignore[None, :, :2]),
    ), axis=2)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    in_ignore = (intersections >= areas[:, None] * 0.5).any(axis=1)
    costs = np.where(compatible & (overlaps >= minimum_iou) & ~in_ignore[:, None], 1 - overlaps, np.inf)
    matches = dict(assign(costs, 1 - minimum_iou))
    identities, statuses = [], []
    labelled = set()
    for index, values in enumerate(overlaps):
        match = matches.get(index)
        near_same = values[compatible[index]].max(initial=0.0)
        near_other = values[~compatible[index]].max(initial=0.0)
        if in_ignore[index]:
            identity, status = None, "ignored"
        elif match is not None:
            rivals = np.delete(values, match)
            ambiguous = rivals.max(initial=0.0) >= max(minimum_iou * 0.5, values[match] - margin)
            if ambiguous or truth[match].occluded and values[match] < minimum_iou + margin:
                identity, status = None, "uncertain"
            else:
                identity, status = truth[match].key, "matched"
                labelled.add(match)
        elif near_other >= minimum_iou and near_same < minimum_iou * 0.5:
            identity, status = None, "wrong_class"
        elif max(near_same, near_other) >= minimum_iou * 0.5:
            identity, status = None, "uncertain"
        else:
            identity, status = None, "false_positive"
        identities.append(identity)
        statuses.append(status)
    counts = Counter(statuses)
    counts["unassigned_ground_truth"] = len(truth) - len(matches)
    counts["without_trusted_identity"] = len(truth) - len(labelled)
    counts["occluded_ground_truth"] = sum(item.occluded for item in truth)
    return identities, statuses, counts


def update_identity_anchors(anchors, quarantined, assignments, identities, statuses, statistics):
    """A predicted identity switch can spoil a track history, so never relabel that history."""
    for track, index in assignments.items():
        identity = identities[index]
        if track in quarantined:
            continue
        if statuses[index] != "matched" or (track in anchors and anchors[track] != identity):
            if track in anchors:
                statistics["contaminated_tracks"] += 1
            anchors.pop(track, None)
            quarantined.add(track)
        else:
            anchors[track] = identity


def ignored_regions(row, width, height):
    boxes = []
    for label in row.get("labels") or []:
        category = ALIASES.get(label.get("category"), label.get("category"))
        tags = attributes(label)
        if category not in TRACK_CLASSES or any(flag(tags, key) for key in ("ignore", "iscrowd", "crowd")):
            if (box := pixel_box(label.get("box2d"), width, height)) is not None:
                boxes.append(box)
    return boxes


def verify_frame_samples(raw, samples, width, height, *, location):
    """Bind indexed identities and boxes to the original native annotation frame."""
    raw_boxes = boxes_for(raw, classes=TRACK_CLASSES, size=(width, height), skipped=Counter(), tracking=True)
    expected = {(box.identity, box.category, box.xyxy, box.occluded) for box in raw_boxes}
    indexed = {(sample.identity, sample.category, sample.bbox, sample.occluded) for sample in samples}
    if expected != indexed or len(indexed) != len(samples):
        raise ValueError(f"Crop index disagrees with raw identities in {location}")


def proposal_frame_sha256(signature, rgb_sha256, detections):
    """Bind the verified native image and ordered MOT-filtered cached proposals."""
    rows = [(item.bbox, float(item.confidence), item.class_id) for item in detections]
    payload = ["drivesense-road-wait-native-cache-frame-v1", signature, rgb_sha256, rows]
    return sha256(json_line(payload).encode("utf-8")).hexdigest()


def detector_frames(args, root: Path, samples, sequences, cache, cfg, *, include_source_receipts=False):
    """Replay every cache row against raw frames, preserving empty detections and misses."""
    observations = SimpleNamespace(source=str(root / "images" / "track" / args.split), source_kind="mot")
    truth = {}
    for sample in samples:
        truth.setdefault((sample.sequence, Path(sample.image).name), []).append(sample)
    annotations = track_annotations(root, args.split)
    current, labels = None, {}
    stream = ready_frames(observations, cfg)
    try:
        for arrival in stream:
            frame = arrival.frame
            detections, _ = cache.take(frame)
            if frame.sequence not in sequences:
                continue
            if current != frame.sequence:
                if labels:
                    raise ValueError(f"Raw annotation frames missing from detector cache: {current}")
                current = frame.sequence
                original = frames(annotations[current])
                labels = {entry["name"]: entry for entry in original}
                if len(labels) != len(original):
                    raise ValueError(f"Duplicate frame names in MOT annotations: {current}")
            raw = labels.pop(frame.name, None)
            if raw is None:
                raise ValueError(f"Detector frame missing from raw annotations: {current}/{frame.name}")
            keep = [item for item in detections if item.class_id < len(TRACK_CLASSES)]
            gt = truth.pop((current, frame.name), [])
            width, height = frame.image.shape[1], frame.image.shape[0]
            verify_frame_samples(raw, gt, width, height, location=f"{current}/{frame.name}")
            ignored = ignored_regions(raw, width, height)
            ids, states, counts = identify_proposals(keep, gt, ignored, args.minimum_iou, args.identity_margin)
            counts["outside_mot_classes"] += len(detections) - len(keep)
            replay = current, frame.index, frame.timestamp, frame.image, keep, ids, states, counts
            if include_source_receipts:
                source = {"name": frame.name, "cache_frame_sha256": proposal_frame_sha256(
                    frame_signature(frame), array_sha256(frame.image), keep,
                )}
                yield (*replay, source)
            else:
                yield replay
        if labels or truth:
            raise ValueError("Detector cache did not cover the raw annotations or selected crop index")
        cache.finish()
    finally:
        stream.close()
