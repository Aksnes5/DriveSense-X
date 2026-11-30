"""First-visible and reappearance metrics from recorded detector-to-track provenance."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from .datasets.common import digest_file, file_name, write_json
from .evaluation import recorded_results
from .tracking.association import assign, pairwise_iou

EVENT_PROTOCOL = "bdd-mot-visible-events-v1"
HORIZONS = (0, 1, 2)
MIN_IOU = .5


def observations(original, width, height):
    visible, occluded = [], set()
    seen = set()
    for item in original.get("labels") or ():
        category = ALIASES.get(item["category"], item["category"])
        if category not in TRACK_CLASSES:
            continue
        attrs = attributes(item)
        if any(flag(attrs, key) for key in ("crowd", "ignore", "iscrowd")):
            continue
        box = pixel_box(item.get("box2d"), width, height)
        if box is None:
            continue
        if item.get("id") is None:
            raise ValueError("A BDD event observation is missing a ground-truth identity")
        identity = str(item["id"])
        if identity in seen:
            raise ValueError("Duplicate identity in one BDD frame")
        seen.add(identity)
        if flag(attrs, "occluded"):
            occluded.add(identity)
        else:
            visible.append((identity, TRACK_CLASSES.index(category), box))
    return visible, occluded


def outcomes(row, visible):
    status = row.get("replay", {}).get("status")
    if status in ("dropped", "late"):
        return [(status + "_frame", None) for _ in visible]
    detections = row["detections"]
    track_rows = {item["track_id"]: item for item in row["tracks"]}
    result = [("detector_miss", None) for _ in visible]
    overlaps = pairwise_iou([item[2] for item in visible], [item["bbox"] for item in detections])
    for left, (_, category, _) in enumerate(visible):
        for right, item in enumerate(detections):
            if item["class_id"] != category:
                overlaps[left, right] = -1
    for left, right in assign(1 - overlaps, 1 - MIN_IOU):
        item = detections[right]
        state = item["state"]
        if state == "tentative":
            result[left] = ("confirmation_pending", None)
        elif state == "unassigned":
            result[left] = ("association_failure", None)
        elif state == "below_tracker_threshold":
            result[left] = ("below_tracker_threshold", None)
        elif state == "confirmed":
            track_id = item["track_id"]
            track = track_rows.get(track_id)
            if track is None or track["class_id"] != item["class_id"]:
                raise ValueError("A confirmed association has no matching track output")
            coverage = pairwise_iou([visible[left][2]], [track["bbox"]])[0, 0]
            result[left] = ("confirmed", track_id) if coverage >= MIN_IOU else ("track_localization_failure", None)
        else:
            raise ValueError(f"Unknown detection outcome {state!r}")
    return result


@dataclass
class VisibleEpisode:
    kind: str
    category: int
    start: int
    end: int
    anchor_id: int | None
    saw_occlusion: bool = False
    first_detection: int | None = None
    first_track: int | None = None
    first_same_id: int | None = None
    last_track_id: int | None = None

    def record(self, index, state, track_id, counts):
        self.end = index
        counts["visible_observations"] += 1
        counts[state] += 1
        if self.first_detection is None and state not in ("detector_miss", "late_frame", "dropped_frame"):
            self.first_detection = index - self.start
        if track_id is not None:
            if self.first_track is None:
                self.first_track = index - self.start
            if self.last_track_id is not None and self.last_track_id != track_id:
                counts["identity_change"] += 1
            self.last_track_id = track_id
            if self.first_same_id is None and track_id == self.anchor_id:
                self.first_same_id = index - self.start
            elif self.anchor_id is not None and track_id != self.anchor_id:
                counts["reappearance_wrong_id_observations"] += 1

    def finish(self, counts, last_index):
        counts["episodes"] += 1
        if self.kind == "left_censored":
            return
        followups = {"detection": self.first_detection, "track": self.first_track}
        if self.anchor_id is not None:
            followups["same_id"] = self.first_same_id
            counts["episodes_with_prior_id"] += 1
        observed = self.end - self.start
        for label, delay in followups.items():
            if delay is None:
                counts[f"{label}_no_hit"] += 1
            else:
                counts[f"{label}_delay_{delay}"] += 1
            for horizon in HORIZONS:
                if delay is not None and delay <= horizon:
                    disposition = "hit"
                elif observed >= horizon:
                    disposition = "miss"
                else:
                    disposition = "sequence_boundary" if self.end == last_index else "visibility_ended"
                counts[f"{label}_within_{horizon}_{disposition}"] += 1


def sequence_metrics(path, predictions):
    originals = sorted(frames(path), key=frame_index)
    indices = [frame_index(item) for item in originals]
    if len(indices) != len(set(indices)):
        raise ValueError(f"Duplicate BDD frame indices in {path.name}")
    counts = defaultdict(Counter)
    episodes, categories = {}, {}
    for position, (original, row) in enumerate(zip(originals, predictions, strict=True)):
        signature = row["frame"]
        if signature["name"] != original["name"] or signature["index"] != position:
            raise ValueError(f"BDD event coverage or frame order mismatch in {path.name}")
        visible, occluded = observations(original, signature["width"], signature["height"])
        for identity in occluded & episodes.keys():
            episodes[identity].saw_occlusion = True
        states = outcomes(row, visible)
        for (identity, category, _), (state, track_id) in zip(visible, states, strict=True):
            if categories.setdefault(identity, category) != category:
                raise ValueError("Ground-truth class changed within a track")
            current = episodes.get(identity)
            population = TRACK_CLASSES[category]
            if current is None or position > current.end + 1:
                anchor = None
                if current is None:
                    kind = "left_censored" if position == 0 else "newly_visible"
                else:
                    current.finish(counts[(population, current.kind)], len(originals) - 1)
                    anchor = current.last_track_id
                    kind = "occlusion_marked_reappearance" if current.saw_occlusion else "visibility_gap_reappearance"
                current = VisibleEpisode(kind, category, position, position, anchor)
                episodes[identity] = current
            current.record(position, state, track_id, counts[(population, current.kind)])
    for episode in episodes.values():
        episode.finish(counts[(TRACK_CLASSES[episode.category], episode.kind)], len(originals) - 1)
    return counts


def nested_counts(counts):
    result = {}
    for (category, kind), values in sorted(counts.items()):
        result.setdefault(category, {})[kind] = dict(sorted(values.items()))
    return result


def evaluate_events(args):
    header, rows = recorded_results(args.predictions, "tracks")
    manifest = header["manifest"]
    scope = manifest.get("evaluation_scope") or {}
    if (manifest.get("detection_attribution") != 1 or manifest.get("source", {}).get("kind") != "mot"
            or manifest["config"]["frame_stride"] != 1 or scope.get("role") not in ("development", "final")
            or not scope.get("sequences") or scope.get("role") == "final" and not scope.get("final_seal_sha256")):
        raise ValueError("Event evaluation needs attributed native BDD MOT predictions with a formal evaluation scope")
    pending = set(scope["sequences"])
    sealed_labels = scope.get("core_evidence", {}).get("labels_sha256")
    combined = defaultdict(Counter)
    sequences, label_digests = {}, {}
    for sequence, predictions in groupby(rows, key=lambda item: item["frame"]["sequence"]):
        file_name(sequence, "BDD sequence")
        if sequence not in pending:
            raise ValueError(f"Unexpected or repeated event sequence {sequence}")
        pending.remove(sequence)
        path = Path(args.ground_truth) / f"{sequence}.json"
        label_digests[sequence] = digest_file(path)["sha256"]
        if sealed_labels is not None and sealed_labels.get(sequence) != label_digests[sequence]:
            raise ValueError(f"Annotation changed after sealing {sequence}")
        counts = sequence_metrics(path, predictions)
        for key, value in counts.items():
            combined[key].update(value)
        sequences[sequence] = nested_counts(counts)
    if pending:
        raise ValueError("Missing predictions for sealed event sequences")
    report = {
        "protocol": EVENT_PROTOCOL, "minimum_iou": MIN_IOU, "horizons_frames": HORIZONS,
        "unit": "native_annotation_frame", "evaluation_scope": scope,
        "predictions_sha256": digest_file(args.predictions)["sha256"], "annotation_sha256": label_digests,
        "by_class": nested_counts(combined), "by_sequence": sequences,
    }
    write_json(args.output, report)
    return report
