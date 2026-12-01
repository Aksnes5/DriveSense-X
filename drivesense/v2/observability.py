"""Versioned online road evidence and independent annotation-led diagnostics."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path

from ..datasets.bdd100k import ALIASES, TRACK_CLASSES, attributes
from ..datasets.common import digest_file, write_json
from ..events import EVENT_PROTOCOL, observations, outcomes


ROAD_EVENT_PROTOCOL = "drivesense-road-observability-v1"


@dataclass(frozen=True)
class TrackFrameEvidence:
    track_id: int
    class_id: int
    last_observed: float
    history_count: int = 0
    predicted_bbox: tuple[float, float, float, float] | None = None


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


class BDDObservabilityAudit:
    """Extend the annotation-led strata while reusing the immutable P0 attribution rule."""

    def __init__(self, supported_classes, *, small_area_ratio=.0025, related_ioa=.25, dense_count=8):
        if not 0 < small_area_ratio <= 1 or not 0 < related_ioa <= 1 or dense_count < 2:
            raise ValueError("invalid annotation-led road strata")
        self.supported = set(supported_classes)
        if not self.supported <= set(TRACK_CLASSES):
            raise ValueError("supported classes must be explicit BDD100K MOT category names")
        self.small_area_ratio, self.related_ioa, self.dense_count = small_area_ratio, related_ioa, dense_count
        self.stats = defaultdict(Counter)
        self.sequences = {}
        self.timing = []
        self.events = []

    def consume(self, original, row):
        frame = row["frame"]
        seq, index = frame["sequence"], frame["index"]
        trace = trace_key(seq, index)
        width, height = frame["width"], frame["height"]
        if index < 0 or not seq or min(width, height) < 1 or type(original) is not dict:
            raise ValueError("invalid annotation or frame identity for road observability")
        state = self.sequences.setdefault(seq, {"previous": -1, "first": index, "seen": set(), "occluded": set(), "anchors": {}})
        if index <= state["previous"]:
            raise ValueError("road diagnostics received unordered or duplicate frames in a sequence")
        state["previous"] = index
        visible, occluded = observations(original, width, height)
        replay = row.get("replay", {})
        if replay.get("status") not in ("dropped", "late") and "detections" not in row:
            raise ValueError("GT observability audit requires detector-to-track state or an explicit deadline miss")
        attribution, _ = outcomes(row, visible)
        self.timing.append({"replay": replay})
        if "v2_road_events" in row and row["v2_road_events"]["trace_id"] != trace:
            raise ValueError("runtime and offline road event trace IDs differ")
        state["occluded"].update(state["seen"] & occluded)
        raw_attrs = attributes(original)
        scene = str(raw_attrs.get("scene", "")).strip().lower()
        timeofday = str(raw_attrs.get("timeofday", "")).strip().lower()
        base = ["all"]
        base.append("nighttime" if timeofday == "night" else "timeofday:" + (timeofday or "unknown"))
        base.append("scene:" + (scene or "unknown"))
        if scene in ("intersection", "city intersection", "urban intersection"):
            base.append("intersection")
        if len(visible) >= self.dense_count:
            base.append("dense")
        cats = {TRACK_CLASSES[item[1]] for item in visible}
        vulnerable = {"pedestrian", "rider", "bicycle", "motorcycle"}
        if cats & vulnerable and cats & {"car", "bus", "truck"}:
            base.append("mixed_traffic")
        if replay.get("status") in ("late", "dropped") or row.get("appearance_work", {}).get("limit_reasons"):
            base.append("resource_pressure_diagnostic")
        for (identity, category_id, box), (outcome, track_id) in zip(visible, attribution):
            category = TRACK_CLASSES[category_id]
            slices = list(base)
            if category in vulnerable:
                slices += ["vulnerable", "class:" + category]
            elif category:
                slices.append("class:" + category)
            first = identity not in state["seen"]
            first_kind = "left_censored" if state["first"] == index else "first_visible_annotated"
            reappeared = identity in state["occluded"]
            if first:
                slices.append(first_kind)
            if reappeared:
                slices.append("reappeared_after_annotated_occlusion")
            if area(box) / (width * height) <= self.small_area_ratio:
                slices.append("small")
            neighbors = [(TRACK_CLASSES[other_class], overlap(box, other_box))
                         for other_id, other_class, other_box in visible if other_id != identity]
            if any(other == category and related >= self.related_ioa for other, related in neighbors):
                slices.append("same_class_overlap")
            if any(other in {"bus", "truck"} and related >= self.related_ioa for other, related in neighbors):
                slices.append("large_vehicle_overlap_proxy")
            supported = category in self.supported
            anchor = state["anchors"].get(identity)
            kind = first_kind if first else "reappeared_after_annotated_occlusion" if reappeared else None
            identity_outcome = None
            if outcome == "confirmed":
                if anchor is not None and track_id != anchor:
                    identity_outcome = "identity_discontinuous"
                elif reappeared and anchor is not None:
                    identity_outcome = "identity_restored"
                state["anchors"][identity] = track_id
            for section in slices:
                counts = self.stats[section]
                counts["eligible_gt"] += 1
                counts["supported_gt" if supported else "unsupported_gt"] += 1
                counts[outcome] += 1
                if identity_outcome:
                    counts[identity_outcome] += 1
            if kind or identity_outcome or outcome != "confirmed":
                self.events.append({"trace_id": trace, "scope": "offline_gt", "observation": kind, "outcome": outcome,
                                    "gt_id": identity, "category": category, "category_supported": supported,
                                    "track_id": track_id, "identity_outcome": identity_outcome, "strata": slices})
            state["seen"].add(identity)
            state["occluded"].discard(identity)

    def report(self, *, planned=None):
        return {"protocol": ROAD_EVENT_PROTOCOL, "base_attribution_protocol": EVENT_PROTOCOL,
                "strata": {key: dict(counts) for key, counts in sorted(self.stats.items())},
                "accounting": frame_accounting(self.timing, planned=planned),
                "stratum_contract": {"small_area_ratio": self.small_area_ratio, "related_ioa": self.related_ioa,
                                      "dense_count": self.dense_count, "supported_classes": sorted(self.supported)},
                "events": self.events}


def evaluate_road_files(tracks, ground_truth, output, *, supported_classes):
    """Read replay rows without modifying legacy metrics or requiring a model."""
    audit = BDDObservabilityAudit(supported_classes)
    tracks, ground_truth = Path(tracks), Path(ground_truth).resolve()
    from ..datasets.bdd100k import frame_index, frames

    with tracks.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if header.get("type") != "tracks":
            raise ValueError("road audit expects a track result stream")
        scope = header.get("manifest", {}).get("evaluation_scope") or {}
        approved = set(scope.get("sequences", ()))
        seal = scope.get("core_evidence", {})
        sealed_labels = seal.get("labels_sha256", {})
        if scope.get("role") == "final" and (not scope.get("final_seal_sha256") or not approved or not sealed_labels):
            raise ValueError("final road diagnostics require the sealed BDD annotation manifest")
        current, annotations, label_digests = None, {}, {}
        missing = 0
        for line in handle:
            row = json.loads(line)
            frame = row["frame"]
            sequence = frame["sequence"]
            if approved and sequence not in approved:
                raise ValueError("road analysis includes a sequence outside the scoped split")
            if current != sequence:
                file = (ground_truth / (sequence + ".json")).resolve()
                if not file.is_relative_to(ground_truth):
                    raise ValueError("invalid ground-truth sequence name")
                parsed = frames(file) if file.is_file() else []
                ordered = sorted(parsed, key=frame_index)
                annotations = {position: item for position, item in enumerate(ordered)}
                if len({frame_index(item) for item in parsed}) != len(parsed):
                    raise ValueError("duplicate ground-truth frames")
                if parsed:
                    label_digests[sequence] = digest_file(file)["sha256"]
                if (sealed_labels or scope.get("role") == "final") and (
                    sequence not in label_digests or sealed_labels.get(sequence) != label_digests[sequence]
                ):
                    raise ValueError("road annotation changed after final sealing")
                current = sequence
            annotation = annotations.get(frame["index"])
            if annotation is None:
                # Unknown is visible in accounting and is never used as an empty GT row.
                audit.timing.append({"replay": row.get("replay", {})})
                missing += 1
            else:
                if annotation["name"] != frame["name"]:
                    raise ValueError("frame name disagrees with the BDD ground truth")
                audit.consume(annotation, row)
    report = audit.report()
    if scope.get("role") == "final" and (missing or set(label_digests) != approved):
        raise ValueError("final road analysis does not cover every sealed sequence")
    report["gt_missing_frames"] = missing
    report["labels_sha256"] = label_digests
    report["final_seal_sha256"] = scope.get("final_seal_sha256")
    report["tracks_sha256"] = digest_file(tracks)["sha256"]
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
