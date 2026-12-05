"""Deterministic image-plane MOT stress scenes with program-generated labels."""

from collections import Counter
from copy import copy
from dataclasses import dataclass
from math import hypot
import random

from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig


SCENES = (
    "constant", "crossing", "pedestrian_entry", "short_gap", "long_gap", "class_conflict", "mixed_classes",
    "acceleration", "turn", "jitter", "scale", "low_confidence", "consecutive_misses", "false_positive",
    "competition", "uneven_clock", "duplicate_clock", "dense",
)
DEVELOPMENT_SEEDS = (11, 19)
VALIDATION_SEEDS = (104, 209)


@dataclass(frozen=True)
class Sample:
    time: float
    truth: dict[int, tuple[float, float, float, float]]
    detections: tuple[Detection, ...]
    detection_ids: tuple[int | None, ...]


def _box(x, y, scale=1.0):
    return (x, y, x + 20.0 * scale, y + 28.0 * scale)


def generate(case, seed):
    """Eight deterministic frames per scenario; truth IDs never enter the tracker."""
    if case not in SCENES:
        raise ValueError(f"Unknown stress scene {case}")
    rng = random.Random(seed)
    pattern = [0., .10, .24, .39, .68, .95, 1.18, 1.56]
    for i in range(8):
        time = pattern[i] if case == "uneven_clock" else i * .2
        if case == "duplicate_clock" and i == 3:
            time = .4
        x, y = 20.0 + 3 * i, 40.0
        if case == "acceleration":
            x += i * i
        if case == "turn" and i > 3:
            x, y = 29., y + 8 * (i - 3)
        if case == "long_gap" and i >= 4:
            time += 1.8
        if case in ("short_gap", "competition") and i >= 4:
            x += 8
        scale = 1 + .10*i if case == "scale" else 1.
        truth = {1: _box(x, y, scale)}
        classes = {1: 0}
        if case in ("crossing", "mixed_classes", "class_conflict"):
            truth[2] = _box(60 - 5*i, 42)
            classes[2] = 2 if case in ("mixed_classes", "class_conflict") else 0
        if case == "pedestrian_entry" and i >= 3:
            truth[2] = _box(83, 17 + 7*i)
            classes[2] = 0
        if case == "dense":
            for identity in range(2, 15):
                truth[identity] = _box(20 + 12*identity + 2*i, 19 + (identity % 4) * 10)
                classes[identity] = identity % 3
        visible = dict(truth)
        if ((case in ("short_gap", "long_gap", "competition") and i in (2, 3))
                or (case == "consecutive_misses" and 2 <= i <= 5)):
            visible.pop(1)
        detections = []
        for identity, bbox in visible.items():
            if case == "jitter":
                dx, dy = rng.uniform(-3, 3), rng.uniform(-3, 3)
                a, b, c, d = bbox
                bbox = (a + dx, b + dy, c + dx, d + dy)
            category = classes[identity]
            if case == "class_conflict" and identity == 1 and i in (3, 4):
                category = 2
            confidence = .23 if case == "low_confidence" and 2 <= i <= 5 else .95
            detections.append((Detection(bbox, confidence, category), identity))
        if (case == "false_positive" and 2 <= i <= 4) or (case == "competition" and i == 4):
            false_box = _box(x + 2, y + 1) if case == "competition" else _box(130, 60)
            detections.append((Detection(false_box, .95, 0), None))
        rng.shuffle(detections)
        yield Sample(time, truth, tuple(d for d, _ in detections), tuple(t for _, t in detections))


def score_scene(case, seed, config):
    tracker = AdaptiveTracker(config)
    last_truth_track, last_track_truth, previous_missing = {}, {}, set()
    metrics = Counter()
    estimate_errors = []
    previous_clock = 0.
    for sample in generate(case, seed):
        prior_truth = dict(last_track_truth)
        prior = {}
        for track_id, state in tracker._tracks.items():
            if sample.time - state.observed_at > config.max_lost_seconds:
                continue
            projected = copy(state.motion)
            projected.predict(sample.time - previous_clock)
            prior[track_id] = projected.bbox
        tracker.update(list(sample.detections), sample.time)
        previous_clock = sample.time
        seen = set()
        for index, outcome in tracker.last_detection_outcomes.items():
            identity = sample.detection_ids[index]
            track_id = outcome.get("track_id")
            if outcome["state"] != "confirmed":
                continue
            if identity is None:
                metrics["false_starts"] += outcome["assignment"] == "new"
                metrics["false_observations"] += 1
                continue
            seen.add(identity)
            old_track, old_gt = last_truth_track.get(identity), last_track_truth.get(track_id)
            metrics["id_switch"] += old_track is not None and old_track != track_id
            metrics["id_continuity"] += old_track is not None and old_track == track_id
            metrics["misassociation"] += old_gt is not None and old_gt != identity
            if track_id in prior:
                p, gt = prior[track_id], sample.truth[identity]
                estimate_errors.append(hypot((p[0]+p[2]-gt[0]-gt[2])/2, (p[1]+p[3]-gt[1]-gt[3])/2))
            last_truth_track[identity] = track_id
            last_track_truth[track_id] = identity
        for edge in tracker.last_geometry_recovery:
            metrics["recoveries"] += edge["committed"]
            metrics["rejections"] += not edge["committed"]
            if edge["committed"]:
                # Capture the prior truth anchor before looking at the current synthetic observation.
                index = edge["detection_index"]
                metrics["wrong_recovery"] += (
                    sample.detection_ids[index] is None or prior_truth.get(edge["track_id"]) != sample.detection_ids[index])
        missing = set(sample.truth) - seen
        metrics["interruption_starts"] += len((missing - previous_missing) & last_truth_track.keys())
        metrics["truth_object_frames"] += len(sample.truth)
        metrics["missed_object_frames"] += len(missing)
        previous_missing = missing
    fields = ("id_switch", "id_continuity", "misassociation", "false_starts", "false_observations",
              "recoveries", "rejections", "wrong_recovery", "interruption_starts",
              "truth_object_frames", "missed_object_frames")
    return {**{key: metrics[key] for key in fields}, "prediction_error_frames": len(estimate_errors),
            "mean_prediction_center_error_px": sum(estimate_errors) / len(estimate_errors) if estimate_errors else None}
