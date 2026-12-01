"""Versioned online road evidence and independent annotation-led diagnostics."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES, attributes
from ..datasets.common import digest_file, json_line, write_json
from ..events import EVENT_PROTOCOL, observations, outcomes


ROAD_EVENT_PROTOCOL = "drivesense-road-observability-v1"
ROAD_AUDIT_PROTOCOL = "drivesense-road-audit-v2"


def synthetic_evidence(source):
    marker = source.get("synthetic_provenance")
    if marker is None:
        return {}
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError("Synthetic road evidence needs an explicit provenance label")
    return {"synthetic_provenance": marker, "evidence_level": "synthetic_contract_only"}


@dataclass(frozen=True)
class TrackFrameEvidence:
    track_id: int
    class_id: int
    last_observed: float
    history_count: int = 0
    predicted_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class RoadAuditObservation:
    identity: str
    category: str
    kind: str | None
    outcome: str
    track_id: int | None
    prior_track_id: int | None
    supported: bool
    strata: tuple[str, ...]
    assignment: str | None = None


def trace_key(sequence, frame_index):
    return f"{sequence}:{frame_index}"


def intersection(left, right):
    return max(0., min(left[2], right[2]) - max(left[0], right[0])) * max(
        0., min(left[3], right[3]) - max(left[1], right[1]),
    )


def area(box):
    return max(0., box[2] - box[0]) * max(0., box[3] - box[1])


def overlap(left, right):
    return intersection(left, right) / max(area(left), 1e-9)


def frame_accounting(rows, *, planned=None):
    """All scheduled input is counted, including unprocessed rows at early stop."""
    statuses = Counter(row.get("replay", {}).get("status", "completed_unpaced") for row in rows)
    allowed = {"timely", "late", "dropped", "completed_unpaced"}
    if not statuses.keys() <= allowed or (
        statuses["completed_unpaced"] and any(statuses[key] for key in ("timely", "late", "dropped"))
    ):
        raise ValueError("a road evidence ledger cannot mix paced and unpaced frame statuses")
    reported = sum(statuses.values())
    if planned is None:
        planned = reported
    if planned < reported:
        raise ValueError("planned frames cannot be fewer than recorded frames")
    completed = statuses["timely"] + statuses["late"] + statuses["completed_unpaced"]
    return {"planned": planned, "processed": completed, "completed": completed, "timely": statuses["timely"],
            "timed_out": statuses["late"], "dropped": statuses["dropped"], "unfinished": planned - reported,
            "completed_unpaced": statuses["completed_unpaced"]}


class RoadObservability:
    """Consumer of immutable frame facts; can be switched on without changing assignments."""

    def __init__(self, *, max_age=.6, occlusion_ioa=.30):
        if not isfinite(max_age) or max_age < 0 or not 0 < occlusion_ioa <= 1:
            raise ValueError("invalid road event evidence lifetime or overlap threshold")
        self.max_age = max_age
        self.occlusion_ioa = occlusion_ioa
        self.sequence = None
        self.previous_frame = None
        self.previous_time = None
        self.confirmed = {}
        self.present = set()
        self.occlusion_possible = set()

    def observe(self, row, *, sequence, frame_index, timestamp, image_shape, states=()):
        if (not sequence or frame_index < 0 or not isfinite(timestamp) or len(image_shape) < 2
                or min(image_shape[:2]) < 1):
            raise ValueError("invalid road observation frame identity")
        if sequence != self.sequence:
            self.sequence = sequence
            self.previous_frame, self.previous_time = None, None
            self.confirmed.clear()
            self.present.clear()
            self.occlusion_possible.clear()
        if self.previous_frame is not None and (frame_index <= self.previous_frame or timestamp < self.previous_time):
            raise ValueError("road evidence expects monotonic frame order and acquisition time")
        self.previous_frame, self.previous_time = frame_index, timestamp
        replay = row.get("replay", {})
        status = replay.get("status", "completed_unpaced")
        if status not in ("timely", "late", "dropped", "completed_unpaced"):
            raise ValueError("unknown road evidence frame status")
        reference = trace_key(sequence, frame_index)
        decision = replay.get("finished_ms")
        result = {"protocol": ROAD_EVENT_PROTOCOL, "trace_id": reference, "scope": "runtime",
                  "source_time_s": timestamp, "decision_elapsed_ms": decision, "frame_status": status,
                  "delivered_by_deadline": status == "timely" if replay else None,
                  "detections_audited": "detections" in row and status != "dropped",
                  "track_evidence": [], "events": []}
        if status == "dropped":
            result["events"].append({"kind": "frame_dropped", "reason": replay.get("reason", "unavailable")})
            # No detection absence can be inferred, and interruption is not identity loss.
            return result
        if status == "late":
            result["events"].append({"kind": "frame_timeout", "reason": "finished_after_deadline"})
        limits = row.get("appearance_work", {}).get("limit_reasons", ())
        if limits:
            result["events"].append({"kind": "appearance_budget_limited", "reasons": list(limits)})
        detections = tuple(row.get("detections", ()))
        outputs = {track["track_id"]: track for track in row.get("tracks", ())}
        matched = {}
        for index, detection in enumerate(detections):
            state = detection.get("state")
            if state == "confirmed" and detection.get("track_id") in outputs:
                track_id = detection["track_id"]
                if track_id in matched:
                    raise ValueError("a tracker output has more than one confirmed current detection")
                matched[track_id] = index, detection
            elif state in ("unassigned", "tentative", "below_tracker_threshold"):
                result["events"].append({"kind": "detected_unconfirmed", "reason": state,
                                         "detection_index": index, "class_id": detection["class_id"]})
        state_by_id = {track.track_id: track for track in states}
        observed = set(matched)
        for track_id in sorted(set(outputs) | set(state_by_id)):
            track = outputs.get(track_id, {})
            state = state_by_id.get(track_id)
            if state is not None and (not isfinite(state.last_observed) or state.last_observed > timestamp):
                raise ValueError("track state for road evidence comes from a future observation")
            index, detection = matched.get(track_id, (None, None))
            class_id = state.class_id if state is not None else track["class_id"]
            evidence = {"track_id": track_id, "class_id": class_id, "sources": [], "bbox": None,
                        "current_detection_index": index}
            if detection is not None:
                evidence.update(status="observed", reason="detector_association_confirmed", bbox=list(detection["bbox"]))
                evidence["sources"].append({"kind": "current_detection", "time_s": timestamp,
                                            "valid_through_s": timestamp})
                if track_id not in self.confirmed:
                    result["events"].append({"kind": "track_first_confirmed", "track_id": track_id})
                elif track_id not in self.present:
                    result["events"].append({"kind": "track_reobserved", "track_id": track_id,
                                             "prior_occlusion_proxy": track_id in self.occlusion_possible})
                self.confirmed[track_id] = timestamp
                self.occlusion_possible.discard(track_id)
            else:
                last = state.last_observed if state is not None else self.confirmed.get(track_id)
                # Without a detection record, a track timestamp equal to now is unaudited.
                if last is None or last >= timestamp:
                    evidence.update(status="unknown", reason="no_audited_current_or_past_detection")
                elif timestamp > last + self.max_age:
                    evidence.update(status="expired", reason="history_ttl_elapsed")
                    evidence["sources"].append({"kind": "history", "time_s": last, "valid_through_s": last + self.max_age})
                else:
                    predicted = state.predicted_bbox if state is not None else None
                    evidence.update(status="predicted" if predicted is not None else "historical",
                                    reason="no_confirmed_current_detection")
                    evidence["sources"].append({"kind": "history", "time_s": last, "valid_through_s": last + self.max_age})
                    if predicted is not None:
                        evidence["bbox"] = list(predicted)
                        evidence["sources"].append({"kind": "pixel_prediction", "time_s": timestamp,
                                                    "valid_through_s": last + self.max_age})
                        candidates = [i for i, box in enumerate(detections) if (
                            box.get("bbox") is not None and overlap(predicted, box["bbox"]) >= self.occlusion_ioa
                        )]
                        if candidates:
                            self.occlusion_possible.add(track_id)
                            result["events"].append({"kind": "occlusion_proxy", "track_id": track_id,
                                                     "detection_indices": candidates, "coordinate_space": "image_plane"})
                if track_id in self.present:
                    result["events"].append({"kind": "track_observation_gap", "track_id": track_id,
                                             "reason": evidence["reason"]})
            result["track_evidence"].append(evidence)
        for track_id in sorted(self.present - observed - set(state_by_id) - set(outputs)):
            result["events"].append({"kind": "track_observation_gap", "track_id": track_id,
                                     "reason": "no_emitted_track_state"})
        self.present = observed
        return result


@dataclass
class _SequenceAudit:
    previous: int = -1
    unknown_through: int = -1
    last_visible: dict = field(default_factory=dict)
    occluded: set = field(default_factory=set)
    categories: dict = field(default_factory=dict)
    anchors: dict = field(default_factory=dict)
    counts: dict = field(default_factory=lambda: defaultdict(Counter))

    def mark_unknown(self, index):
        self.unknown_through = index
        self.occluded.clear()
        self.anchors.clear()

    def visibility_kind(self, identity, index):
        previous = self.last_visible.get(identity)
        if previous is None:
            if index == 0:
                return "left_censored"
            return "first_visibility_censored" if self.unknown_through >= 0 else "first_visible_annotated"
        if index == previous + 1:
            return None
        if previous < self.unknown_through:
            return "visibility_gap_censored"
        if identity in self.occluded:
            return "reappeared_after_annotated_occlusion"
        return "reappeared_after_unmarked_visibility_gap"


VULNERABLE = frozenset(("pedestrian", "rider", "bicycle", "motorcycle"))
LARGE_VEHICLES = frozenset(("bus", "truck"))
REAPPEARANCE = frozenset(("reappeared_after_annotated_occlusion", "reappeared_after_unmarked_visibility_gap"))
AMBIGUOUS_ID = frozenset(("coverage_ambiguous", "attribution_ambiguous", "identity_ambiguous"))


def _annotation_value(metadata, key):
    value = metadata.get(key)
    return value.strip().casefold() if isinstance(value, str) and value.strip() else "unknown"


def _annotation_strata(original, visible, dense_count):
    metadata = attributes(original)
    scene = _annotation_value(metadata, "scene")
    timeofday = _annotation_value(metadata, "timeofday")
    weather = _annotation_value(metadata, "weather")
    strata = ["all", "timeofday:" + timeofday, "scene:" + scene, "weather:" + weather]
    if timeofday in ("night", "nighttime"):
        strata.append("nighttime")
    if scene in ("intersection", "city intersection", "urban intersection"):
        strata.append("intersection")
    if len(visible) >= dense_count:
        strata.append("dense")
    categories = {TRACK_CLASSES[item[1]] for item in visible}
    if categories & VULNERABLE and categories & (LARGE_VEHICLES | {"car"}):
        strata.append("mixed_traffic")
    return strata


def _observation_counts(outcome, supported, identity_outcome, prior_anchor):
    counts = Counter(eligible_gt=1)
    counts["supported_gt" if supported else "unsupported_gt"] = 1
    counts[outcome] = 1
    if outcome in ("confirmed", "identity_ambiguous"):
        # An identity tie among qualifying track outputs still verifies localization.
        counts["localized_delivery"] = 1
    if identity_outcome:
        counts[identity_outcome] = 1
    if prior_anchor:
        counts["gt_with_prior_track_anchor"] = 1
    return counts


class BDDObservabilityAudit:
    """Keep annotation populations independent of allocation, delivery and tracker outcomes."""

    def __init__(self, supported_classes, *, small_area_ratio=.0025, related_ioa=.25, dense_count=8,
                 include_events=True, frame_sink=None, raw_frame_sink=None):
        if not 0 < small_area_ratio <= 1 or not 0 < related_ioa <= 1 or dense_count < 2:
            raise ValueError("invalid annotation-led road strata")
        self.supported = set(supported_classes)
        if not self.supported <= set(TRACK_CLASSES):
            raise ValueError("supported classes must be explicit BDD100K MOT category names")
        self.small_area_ratio, self.related_ioa, self.dense_count = small_area_ratio, related_ioa, dense_count
        self.sequences = {}
        self.timing = []
        self.events = []
        self.include_events = include_events
        self.frame_sink = frame_sink
        self.raw_frame_sink = raw_frame_sink
        self.diagnostics = defaultdict(Counter)
        self.population = sha256()

    def _object_strata(self, observation, visible, base, kind, width, height):
        identity, category_id, box = observation
        category = TRACK_CLASSES[category_id]
        strata = [*base, "class:" + category]
        if category in VULNERABLE:
            strata.append("vulnerable")
        if kind is not None:
            strata.append(kind)
        if area(box) / (width * height) <= self.small_area_ratio:
            strata.append("small")
        neighbors = [(TRACK_CLASSES[other_class], overlap(box, other_box))
                     for other_id, other_class, other_box in visible if other_id != identity]
        if any(other == category and related >= self.related_ioa for other, related in neighbors):
            strata.append("same_class_overlap")
        if any(other in LARGE_VEHICLES and related >= self.related_ioa for other, related in neighbors):
            strata.append("large_vehicle_overlap_proxy")
        return strata

    def consume(self, original, row):
        frame = row["frame"]
        seq, index = frame["sequence"], frame["index"]
        trace = trace_key(seq, index)
        width, height = frame["width"], frame["height"]
        if index < 0 or not seq or min(width, height) < 1 or original is not None and type(original) is not dict:
            raise ValueError("invalid annotation or frame identity for road observability")
        state = self.sequences.setdefault(seq, _SequenceAudit())
        if index <= state.previous:
            raise ValueError("road diagnostics received unordered or duplicate frames in a sequence")
        if index > state.previous + 1:
            state.mark_unknown(index - 1)
        state.previous = index
        replay = row.get("replay", {})
        self.timing.append({"replay": replay})
        if "v2_road_events" in row and row["v2_road_events"]["trace_id"] != trace:
            raise ValueError("runtime and offline road event trace IDs differ")
        identity = [seq, index, frame["name"], width, height]
        if original is None or not isinstance(original.get("labels"), list):
            state.mark_unknown(index)
            self.population.update((json_line([identity, "unknown_annotations"]) + "\n").encode("utf-8"))
            if self.frame_sink is not None:
                self.frame_sink(frame, replay, False, ())
            if self.raw_frame_sink is not None:
                self.raw_frame_sink((), row, ())
            return
        visible, occluded = observations(original, width, height)
        if replay.get("status") not in ("dropped", "late") and "detections" not in row:
            raise ValueError("GT observability audit requires detector-to-track state or an explicit deadline miss")
        attribution, _ = outcomes(row, visible)
        state.occluded.update(state.last_visible.keys() & occluded)
        base = _annotation_strata(original, visible, self.dense_count)
        pressure = replay.get("status") in ("late", "dropped") or row.get("appearance_work", {}).get("limit_reasons")
        population = []
        receipt = []
        assignments = {}
        if (self.frame_sink is not None or self.raw_frame_sink is not None) and replay.get("status") not in ("late", "dropped"):
            for detection in row["detections"]:
                track_id, assignment = detection.get("track_id"), detection.get("assignment")
                if track_id is not None:
                    assignments[track_id] = (assignment if track_id not in assignments
                                             and detection.get("state") == "confirmed"
                                             and assignment in ("matched", "new") else None)
        for observation, (outcome, track_id) in zip(visible, attribution, strict=True):
            gt_id, category_id, box = observation
            if state.categories.setdefault(gt_id, category_id) != category_id:
                raise ValueError("Ground-truth class changed within a road track")
            category = TRACK_CLASSES[category_id]
            kind = state.visibility_kind(gt_id, index)
            strata = self._object_strata(observation, visible, base, kind, width, height)
            population.append([gt_id, category, box, strata])
            supported = category in self.supported
            anchor = state.anchors.get(gt_id)
            prior_anchor = kind in REAPPEARANCE and anchor is not None
            identity_outcome = None
            if outcome == "confirmed":
                if anchor is not None and track_id != anchor:
                    identity_outcome = "identity_discontinuous"
                elif prior_anchor:
                    identity_outcome = "identity_restored"
                state.anchors[gt_id] = track_id
            elif outcome in AMBIGUOUS_ID:
                state.anchors.pop(gt_id, None)
            counts = _observation_counts(outcome, supported, identity_outcome, prior_anchor)
            for section in strata:
                state.counts[section].update(counts)
            if pressure:
                self.diagnostics["resource_pressure_diagnostic"].update(counts)
            if self.include_events and (kind or identity_outcome or outcome != "confirmed"):
                self.events.append({"trace_id": trace, "scope": "offline_gt", "observation": kind, "outcome": outcome,
                                    "gt_id": gt_id, "category": category, "category_supported": supported,
                                    "track_id": track_id, "identity_outcome": identity_outcome, "strata": strata})
            if self.frame_sink is not None or self.raw_frame_sink is not None:
                receipt.append(RoadAuditObservation(gt_id, category, kind, outcome, track_id,
                                                    anchor if prior_anchor else None, supported, tuple(strata),
                                                    assignments.get(track_id)))
            state.last_visible[gt_id] = index
            state.occluded.discard(gt_id)
        evidence = [identity, base, sorted(occluded), sorted(population)]
        self.population.update((json_line(evidence) + "\n").encode("utf-8"))
        if self.frame_sink is not None:
            self.frame_sink(frame, replay, True, tuple(receipt))
        if self.raw_frame_sink is not None:
            self.raw_frame_sink(tuple(visible), row, tuple(receipt))

    def report(self, *, planned=None):
        combined = defaultdict(Counter)
        by_sequence = {}
        for sequence, entry in sorted(self.sequences.items()):
            by_sequence[sequence] = {name: dict(counts) for name, counts in sorted(entry.counts.items())}
            for name, counts in entry.counts.items():
                combined[name].update(counts)
        return {"protocol": ROAD_AUDIT_PROTOCOL, "base_attribution_protocol": EVENT_PROTOCOL,
                "runtime_event_protocol": ROAD_EVENT_PROTOCOL, "annotation_population_sha256": self.population.hexdigest(),
                "strata": {key: dict(counts) for key, counts in sorted(combined.items())},
                "by_sequence": by_sequence,
                "diagnostics": {key: dict(counts) for key, counts in sorted(self.diagnostics.items())},
                "accounting": frame_accounting(self.timing, planned=planned),
                "stratum_contract": {"small_area_ratio": self.small_area_ratio, "related_ioa": self.related_ioa,
                                      "dense_count": self.dense_count, "supported_classes": sorted(self.supported)},
                "events": self.events}


def evaluate_road_files(tracks, ground_truth, output=None, *, supported_classes, include_events=True,
                        frame_sink=None, raw_frame_sink=None):
    """Read replay rows without modifying legacy metrics or requiring a model."""
    audit = BDDObservabilityAudit(supported_classes, include_events=include_events, frame_sink=frame_sink,
                                 raw_frame_sink=raw_frame_sink)
    tracks, ground_truth = Path(tracks), Path(ground_truth).resolve()
    from ..datasets.bdd100k import frame_index, frames

    with tracks.open(encoding="utf-8") as handle:
        first_line = next(handle, None)
        header = json.loads(first_line) if first_line is not None else {}
        if header.get("type") != "tracks":
            raise ValueError("road audit expects a track result stream")
        scope = header.get("manifest", {}).get("evaluation_scope") or {}
        approved = set(scope.get("sequences", ()))
        seal = scope.get("core_evidence", {})
        sealed_labels = seal.get("labels_sha256", {})
        sealed_frame_counts = seal.get("frames_per_sequence", {})
        is_final = scope.get("role") == "final"
        if is_final and (not scope.get("final_seal_sha256") or not approved or set(sealed_labels) != approved
                         or set(sealed_frame_counts) != approved
                         or any(type(count) is not int or count < 1 for count in sealed_frame_counts.values())):
            raise ValueError("final road diagnostics require sealed BDD annotation digests and frame counts")
        current, annotations = None, {}
        label_digests, annotation_frame_counts = {}, {}
        received = Counter()
        missing = unlabeled = 0
        for line in handle:
            row = json.loads(line)
            frame = row["frame"]
            sequence = frame["sequence"]
            if approved and sequence not in approved:
                raise ValueError("road analysis includes a sequence outside the scoped split")
            if is_final and frame["index"] != received[sequence]:
                raise ValueError(f"final road analysis must include every native frame for {sequence}")
            received[sequence] += 1
            if current != sequence:
                file = (ground_truth / (sequence + ".json")).resolve()
                if not file.is_relative_to(ground_truth):
                    raise ValueError("invalid ground-truth sequence name")
                parsed = frames(file) if file.is_file() else []
                ordered = sorted(parsed, key=frame_index)
                annotations = dict(enumerate(ordered))
                annotation_frame_counts[sequence] = len(annotations)
                if len({frame_index(item) for item in parsed}) != len(parsed):
                    raise ValueError("duplicate ground-truth frames")
                if parsed:
                    label_digests[sequence] = digest_file(file)["sha256"]
                if sealed_labels and (
                    sequence not in label_digests or sealed_labels.get(sequence) != label_digests[sequence]
                ):
                    raise ValueError("road annotation changed after final sealing")
                if is_final and len(annotations) != sealed_frame_counts[sequence]:
                    raise ValueError("sealed image and annotation counts disagree")
                current = sequence
            annotation = annotations.get(frame["index"])
            if annotation is None:
                missing += 1
            else:
                if annotation["name"] != frame["name"]:
                    raise ValueError("frame name disagrees with the BDD ground truth")
                if not isinstance(annotation.get("labels"), list):
                    unlabeled += 1
            audit.consume(annotation, row)
    if not received:
        raise ValueError("road audit requires at least one recorded frame")
    if is_final and (missing or dict(received) != sealed_frame_counts):
        raise ValueError("final road analysis does not cover every sealed sequence and frame")
    report = audit.report()
    report["gt_missing_frames"] = missing
    report["gt_unlabeled_frames"] = unlabeled
    report["labels_sha256"] = label_digests
    report["annotation_frames_by_sequence"] = annotation_frame_counts
    report["evaluation_scope"] = scope or None
    report["final_seal_sha256"] = scope.get("final_seal_sha256")
    report["tracks_sha256"] = digest_file(tracks)["sha256"]
    if output is not None:
        write_json(Path(output), report)
    return report


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--supported-class", action="append", required=True)
    args = parser.parse_args()
    report = evaluate_road_files(args.tracks, args.ground_truth, args.output, supported_classes=args.supported_class)
    print(json.dumps({"output": str(args.output), "accounting": report["accounting"]}))


if __name__ == "__main__":
    main()
