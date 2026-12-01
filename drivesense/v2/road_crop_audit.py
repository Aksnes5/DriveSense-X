"""Align runtime crop work with held-out road recovery episodes for diagnosis."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from ..datasets.common import json_line, write_json
from ..events import MIN_IOU, coverage_assignment
from ..learning.contract import sha256_string
from ..tracking import TrackerConfig
from ..tracking.association import pairwise_iou
from . import EVIDENCE_PROTOCOL, PROTOCOL
from .observability import evaluate_road_files, synthetic_evidence
from .road_episodes import COHORTS, START_CENSORING, _contract as episode_contract
from .value import ROAD_PRIORITIES


ROAD_CROP_AUDIT_PROTOCOL = "drivesense-v2-road-crop-audit-v1"


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _count(value):
    return type(value) is int and value >= 0


def _artifact_sha(manifest, name):
    return ((manifest.get("models") or {}).get(name) or {}).get("sha256")


def _id_set(action, key):
    values = action.get(key)
    if (not isinstance(values, list) or not all(_count(value) for value in values)
            or len(values) != len(set(values))):
        raise ValueError(f"Invalid V2 crop index set {key}")
    return set(values)


@dataclass(frozen=True)
class _CropEvidence:
    encoded_count: int | None
    eligible: frozenset | None
    encoded: frozenset | None
    supplied: frozenset | None
    steps: dict


def _frame_crop(row, detections, threshold, status):
    trace, work = row.get("v2_evidence"), row.get("appearance_work")
    if trace is not None and (not isinstance(trace, dict) or trace.get("protocol") != EVIDENCE_PROTOCOL
                              or trace.get("source_time") != row["frame"].get("time_seconds")):
        raise ValueError("Invalid or stale V2 frame evidence")
    action = trace.get("action") if trace is not None else None
    if work is not None and not isinstance(work, dict):
        raise ValueError("Invalid measured appearance-work record")
    encoded_count = work.get("encoded_crops") if work is not None else None
    if encoded_count is not None and (not _count(encoded_count) or
                                      detections is not None and encoded_count > len(detections)):
        raise ValueError("Invalid measured crop count")
    if status == "dropped":
        if action is not None or encoded_count not in (None, 0) or row.get("tracks") or detections:
            raise ValueError("Dropped road frame claims executed detector or crop work")
        return _CropEvidence(0, None, None, None, {})
    if action is None:
        return _CropEvidence(encoded_count, None, None, None, {})
    if not isinstance(action, dict) or action.get("timestamp") != row["frame"].get("time_seconds"):
        raise ValueError("Invalid or stale V2 crop action")
    requested, encoded, supplied = (_id_set(action, key) for key in
                                    ("requested_crops", "encoded_crops", "externally_supplied"))
    if (requested != encoded or encoded & supplied
            or encoded_count is not None and encoded_count != len(encoded)):
        raise ValueError("Trace crop decisions contradict measured encoded work")
    steps = {}
    raw_steps = action.get("crop_steps", [])
    if not isinstance(raw_steps, list):
        raise ValueError("V2 crop steps must be an indexed list")
    for step in raw_steps:
        if not isinstance(step, dict):
            raise ValueError("Invalid V2 crop step")
        index, reason, priority = (step.get(key) for key in ("index", "status", "road_priority"))
        if (not _count(index) or index in steps or not isinstance(reason, str) or not reason
                or priority is not None and priority not in ROAD_PRIORITIES
                or reason in ("protected", "road_reserved") and index not in encoded
                or reason == "road_reserved" and priority is None):
            raise ValueError("Invalid or unexecuted protected crop step")
        steps[index] = (reason, priority)
    if detections is None or encoded_count is None:
        # A planner trace alone does not reconcile execution or identify detector rows.
        return _CropEvidence(encoded_count, None, None, None, {})
    if any(index >= len(detections) for index in requested | encoded | supplied | steps.keys()):
        raise ValueError("Crop evidence references an unknown detector row")
    eligible = {index for index, item in enumerate(detections) if item["confidence"] >= threshold and index not in supplied}
    if (not _count(work.get("eligible_crops")) or work["eligible_crops"] != len(eligible)
            or not encoded <= eligible or not steps.keys() <= eligible):
        raise ValueError("Recorded crop eligibility conflicts with tracker threshold and supplied features")
    return _CropEvidence(encoded_count, frozenset(eligible), frozenset(encoded), frozenset(supplied), steps)


def _detections(row):
    entries = row.get("detections")
    if entries is None:
        return None
    if not isinstance(entries, list):
        raise ValueError("Detector evidence must preserve runtime row order")
    for value in entries:
        if (not isinstance(value, dict) or not _count(value.get("class_id"))
                or not _number(value.get("confidence")) or not 0 <= value["confidence"] <= 1
                or not isinstance(value.get("bbox"), list) or len(value["bbox"]) != 4
                or not all(_number(component) for component in value["bbox"])
                or value["bbox"][0] >= value["bbox"][2] or value["bbox"][1] >= value["bbox"][3]):
            raise ValueError("Invalid runtime detector row for crop attribution")
    return entries


def _unique_links(visible, detections):
    if not visible or not detections:
        return {}, set()
    iou = pairwise_iou([item[2] for item in visible], [item["bbox"] for item in detections])
    gt_classes = np.asarray([item[1] for item in visible])
    detection_classes = np.asarray([item["class_id"] for item in detections])
    qualified = (iou >= MIN_IOU) & (gt_classes[:, None] == detection_classes[None, :])
    pairs, coverage_ambiguous, alternatives = coverage_assignment(iou, qualified)
    ambiguous = coverage_ambiguous | set(alternatives)
    return ({visible[left][0]: right for left, right in pairs if left not in ambiguous},
            {visible[index][0] for index in ambiguous})


@dataclass(frozen=True)
class _Episode:
    kind: str
    start: int
    strata: tuple
    prior_track_id: int | None


@dataclass
class _Slice:
    exposure: Counter = field(default_factory=Counter)
    allocation: Counter = field(default_factory=Counter)
    delivery: Counter = field(default_factory=Counter)
    association: Counter = field(default_factory=Counter)
    identity: Counter = field(default_factory=Counter)
    planner: Counter = field(default_factory=Counter)
    supported_by_allocation: dict = field(default_factory=lambda: defaultdict(Counter))

    def add(self, *, supported, status, allocation, attribution, reason, priority, same_id):
        counts = self.exposure
        counts["visible_object_frames"] += 1
        counts["supported_visible_object_frames" if supported else "unsupported_visible_object_frames"] += 1
        self.delivery[status] += 1
        self.allocation[allocation] += 1
        self.association[attribution] += 1
        if same_id is not None:
            self.identity["same_id" if same_id else "different_id"] += 1
        if reason is not None:
            self.planner[reason] += 1
        if priority is not None:
            self.planner[f"priority:{priority}"] += 1
        encoded = allocation == "encoded"
        eligible = encoded or allocation == "eligible_not_encoded"
        counts["encoded"] += encoded
        counts["encoded_on_late_frames"] += encoded and status == "late"
        counts["encoded_on_timely_frames"] += encoded and status == "timely"
        counts["road_reserved_encoded"] += encoded and reason == "road_reserved"
        counts["otherwise_protected_encoded"] += encoded and reason == "protected"
        if supported:
            counts["supported_crop_eligible"] += eligible
            counts["supported_encoded"] += encoded
            counts["supported_crop_evidence_unknown"] += allocation in ("detector_evidence_missing", "crop_evidence_missing")
            observed = self.supported_by_allocation[allocation]
            observed["visible_object_frames"] += 1
            observed[f"delivery:{status}"] += 1
            observed[f"attribution:{attribution}"] += 1
            if same_id is not None:
                observed["prior_unique_id:same" if same_id else "prior_unique_id:different"] += 1

    def report(self):
        def fraction(numerator, denominator):
            count, total = self.exposure[numerator], self.exposure[denominator]
            return {"count": count, "denominator": total, "fraction": count / total if total else None}

        return {
            "counts": dict(self.exposure),
            "rates": {
                "encoded_per_supported_visible": fraction("supported_encoded", "supported_visible_object_frames"),
                "encoded_per_reconciled_supported_crop_eligible": fraction("supported_encoded", "supported_crop_eligible"),
            },
            "allocation": dict(self.allocation), "delivery": dict(self.delivery),
            "association_outcomes": dict(self.association), "verified_id_continuity": dict(self.identity),
            "planner_steps": dict(self.planner),
            "supported_by_allocation": {key: dict(value) for key, value in self.supported_by_allocation.items()},
        }


class _RoadCropAudit:
    def __init__(self, sequences, period, deadline, threshold, horizon, include_objects, detector, cached,
                 include_reference_objects):
        self.sequences = set(sequences)
        self.period, self.deadline, self.threshold = period, deadline, threshold
        self.horizon, self.include_objects = horizon, include_objects
        self.detector, self.cached = detector, cached
        self.current = None
        self.previous_finish = None
        self.active = {}
        self.received, self.totals, self.excluded, self.starts = (Counter() for _ in range(4))
        self.cohorts = defaultdict(_Slice)
        self.reference = defaultdict(_Slice)
        self.objects = []
        self.reference_objects = [] if include_reference_objects else None
        self.ordinal = 0

    def _timeliness(self, row):
        replay = row.get("replay", {})
        if not isinstance(replay, dict):
            raise ValueError("Invalid road replay clock")
        if self.period is None:
            if replay:
                raise ValueError("Unpaced crop audit contains paced frame clocks")
            return "unpaced_completed"
        status, offered, finish = (replay.get(key) for key in ("status", "scheduled_ms", "finished_ms"))
        if (not _number(offered) or not isclose(offered, self.ordinal * self.period, rel_tol=0., abs_tol=1e-5)
                or status not in ("timely", "late", "dropped")):
            raise ValueError("Crop audit requires the recorded offered cadence")
        if status == "dropped":
            if finish is not None:
                raise ValueError("Dropped road frame claims a result timestamp")
        else:
            if (not _number(finish) or finish < offered
                    or self.previous_finish is not None and finish < self.previous_finish
                    or not isclose(finish - offered, self.deadline, rel_tol=0., abs_tol=1e-7)
                    and (finish - offered <= self.deadline) != (status == "timely")):
                raise ValueError("Recorded road crop timing contradicts the frame deadline")
            self.previous_finish = finish
        return status

    def add_frame(self, visible, row, audited_samples):
        frame = row["frame"]
        sequence, index, time = frame["sequence"], frame["index"], frame.get("time_seconds")
        if (sequence not in self.sequences or type(index) is not int or index != self.received[sequence]
                or not _number(time) or not isclose(time, index / 5, rel_tol=0., abs_tol=1e-7)):
            raise ValueError("Crop audit requires the complete native BDD frame order")
        if sequence != self.current:
            if self.received[sequence]:
                raise ValueError("Crop audit sequences may not interleave")
            self.active.clear()
            self.current = sequence
        status = self._timeliness(row)
        self.received[sequence] += 1
        self.ordinal += 1
        choice = row.get("detector")
        compatible = (None, self.detector) if self.cached else (self.detector,)
        if (status == "dropped" and choice is not None or status != "dropped" and (
                not isinstance(choice, dict) or choice.get("name") != "base"
                or choice.get("model_sha256") not in compatible)):
            raise ValueError("Frame detector differs from the registered fixed detector")
        detections = _detections(row)
        evidence = _frame_crop(row, detections, self.threshold, status)
        self.totals["offered_frames"] += 1
        self.totals[f"frames:{status}"] += 1
        self.totals["completed_frames"] += status != "dropped"
        self.totals["completed_frames_with_encoded_count"] += status != "dropped" and evidence.encoded_count is not None
        self.totals["completed_frames_with_reconciled_crop_evidence"] += evidence.encoded is not None
        self.totals["reported_encoded_crops"] += evidence.encoded_count or 0
        self.totals["reported_encoded_on_late_frames"] += (evidence.encoded_count or 0) if status == "late" else 0
        if evidence.encoded is not None:
            self.totals["reconciled_encoded_crops"] += len(evidence.encoded)
            self.totals["reconciled_road_reserved_crops"] += sum(reason == "road_reserved"
                                                               for reason, _ in evidence.steps.values())
        visible_ids = {item.identity for item in audited_samples}
        self.active = {key: episode for key, episode in self.active.items()
                       if key in visible_ids and index - episode.start <= self.horizon}
        # GT membership and assignment geometry use original annotations, never tracker confidence or track IDs.
        unique, ambiguous = _unique_links(visible, detections) if status != "dropped" else ({}, set())
        unique_indices = set(unique.values())
        if evidence.encoded is not None:
            self.totals["encoded_linked_to_unique_visible_gt"] += len(evidence.encoded & unique_indices)
        for sample in audited_samples:
            if sample.kind in START_CENSORING:
                self.excluded[sample.kind] += 1
            elif sample.kind in COHORTS:
                self.starts[sample.kind] += 1
                self.active[sample.identity] = _Episode(sample.kind, index, sample.strata, sample.prior_track_id)
            episode = self.active.get(sample.identity)
            if episode is not None or sample.kind is None:
                self._record_object(episode, sample, evidence, unique, ambiguous, detections, sequence, index, status)

    def _record_object(self, episode, sample, evidence, unique, ambiguous, detections, sequence, index, status):
        detection = unique.get(sample.identity)
        if status == "dropped":
            allocation = "dropped_before_crop_work"
        elif detections is None:
            allocation = "detector_evidence_missing"
        elif sample.identity in ambiguous:
            allocation = "detector_attribution_ambiguous"
        elif detection is None:
            allocation = "no_matching_detector_box"
        elif evidence.encoded is None:
            allocation = "crop_evidence_missing"
        elif detection in evidence.encoded:
            allocation = "encoded"
        elif detection in evidence.supplied:
            allocation = "externally_supplied_feature"
        elif detection in evidence.eligible:
            allocation = "eligible_not_encoded"
        else:
            allocation = "below_crop_threshold"
        reason, priority = evidence.steps.get(detection, (None, None))
        status_fields = {
            "sequence": sequence, "gt_id": sample.identity, "category": sample.category, "supported": sample.supported,
            "frame": index, "delivery": status, "allocation": allocation, "detection_index": detection,
            "association_outcome": sample.outcome, "planner_step": reason, "road_priority": priority,
        } if self.include_objects or self.reference_objects is not None else None
        if episode is None:
            self.totals["encoded_linked_to_continuous_reference"] += allocation == "encoded"
            for stratum in sample.strata:
                self.reference[stratum].add(
                    supported=sample.supported, status=status, allocation=allocation, attribution=sample.outcome,
                    reason=reason, priority=priority, same_id=None,
                )
            if self.reference_objects is not None:
                self.reference_objects.append(status_fields)
            return
        self.totals["encoded_linked_to_episode_window"] += allocation == "encoded"
        offset = index - episode.start
        phase = "onset" if not offset else "followup_1_to_2" if offset <= 2 else "followup_after_2"
        same = None if episode.prior_track_id is None or sample.track_id is None else sample.track_id == episode.prior_track_id
        for stratum in episode.strata:
            self.cohorts[episode.kind, phase, stratum].add(
                supported=sample.supported, status=status, allocation=allocation, attribution=sample.outcome,
                reason=reason, priority=priority, same_id=same,
            )
        if self.include_objects:
            self.objects.append({
                **status_fields, "kind": episode.kind, "episode_start": episode.start, "phase": phase,
                "same_as_prior_id": same,
            })


def audit_road_crops(tracks, ground_truth, output=None, *, role="development", horizon_frames=5, include_objects=False,
                     include_reference_objects=False):
    """Report observed crop and association exposure on the same annotated GT episodes."""
    if role not in ("development", "final") or type(horizon_frames) is not int or not 0 <= horizon_frames <= 30:
        raise ValueError("Crop audit requires the development/final role and a horizon from 0 to 30 native frames")
    tracks = Path(tracks)
    with tracks.open(encoding="utf-8") as handle:
        header = json.loads(next(handle, "{}"))
    if header.get("type") != "tracks" or header.get("version") != 1 or not isinstance(header.get("manifest"), dict):
        raise ValueError("Road crop audit expects the recorded tracks stream")
    manifest = header["manifest"]
    mode, sequences, supported, period, deadline = episode_contract(manifest)
    if manifest["evaluation_scope"]["role"] != role:
        raise ValueError("Recorded evaluation role does not match the requested held-out role")
    cfg, v2 = manifest["config"], manifest.get("v2") or {}
    options = cfg.get("v2") or {}
    detector_cfg = cfg.get("detector") or {}
    encoder = _artifact_sha(manifest, "encoder")
    if (options.get("trace") is not True or v2.get("v2_protocol") != PROTOCOL
            or v2.get("evidence_protocol") != EVIDENCE_PROTOCOL or not sha256_string(encoder)):
        raise ValueError("Road crop audit requires V2 action tracing and a recorded encoder identity")
    if (cfg.get("routing") or detector_cfg.get("strong_weights") or detector_cfg.get("adaptive_resolution")
            or cfg.get("refresh_interval")):
        raise ValueError("Road crop audit requires a fixed detector and encoder policy")
    if mode == "cache_replay":
        cache = manifest.get("detection_cache") or {}
        models = cache.get("detector_models") or {}
        detector = models.get("detector", {}).get("sha256")
        if set(models) != {"detector"} or not sha256_string(manifest.get("detection_cache_sha256")):
            raise ValueError("Cache replay crop evidence needs a fixed detector and its cache digest")
    else:
        detector = _artifact_sha(manifest, "detector")
        if manifest.get("detection_cache") is not None:
            raise ValueError("A live road crop audit cannot include a detection cache")
    if not sha256_string(detector):
        raise ValueError("Road crop audit requires a fixed detector identity")
    tracker = TrackerConfig(**(cfg.get("tracker") or {}))
    ledger = _RoadCropAudit(sequences, period, deadline, tracker.high_confidence, horizon_frames, include_objects,
                            detector, mode == "cache_replay", include_reference_objects)
    road = evaluate_road_files(tracks, ground_truth, supported_classes=supported, include_events=False,
                               raw_frame_sink=ledger.add_frame)
    if (road["gt_missing_frames"] or dict(ledger.received) != road["annotation_frames_by_sequence"]
            or set(ledger.received) != ledger.sequences):
        raise ValueError("Road crop audit requires complete annotated sequence workloads")
    cohorts = {}
    for (kind, phase, stratum), item in sorted(ledger.cohorts.items()):
        cohorts.setdefault(kind, {}).setdefault(phase, {})[stratum] = item.report()
    ledger.totals["reconciled_crops_not_linked_to_unique_visible_gt"] = (
        ledger.totals["reconciled_encoded_crops"] - ledger.totals["encoded_linked_to_unique_visible_gt"]
    )
    ledger.totals["completed_frames_without_reconciled_crop_evidence"] = (
        ledger.totals["completed_frames"] - ledger.totals["completed_frames_with_reconciled_crop_evidence"]
    )
    ledger.totals["reported_encoded_crops_without_index_evidence"] = (
        ledger.totals["reported_encoded_crops"] - ledger.totals["reconciled_encoded_crops"]
    )
    report = {
        "protocol": ROAD_CROP_AUDIT_PROTOCOL, "measurement_mode": mode, "evaluation_scope": road["evaluation_scope"],
        "base_attribution_protocol": road["base_attribution_protocol"], "road_audit_protocol": road["protocol"],
        "evidence_level": "held_out_observational_crop_and_service_diagnostic",
        "scope": {
            "high_confidence_crop_threshold": tracker.high_confidence, "supported_classes": sorted(supported),
            "horizon_frames_after_onset": horizon_frames, "visibility": "contiguous_annotated_visibility",
            "strata": "gt_only_at_episode_onset", "attribution": "unique_optimal_class_and_iou_detection_matching",
            "iou_threshold": MIN_IOU, "unpaced_frames": "no_service_deadline_claim",
            "continuous_visible_reference": "visible_on_consecutive_annotated_frames_outside_active_episode_windows",
            "protection": "explicit_planner_step_labels_on_reconciled_encoded_crops",
        },
        "input": {"tracks_sha256": road["tracks_sha256"], "labels_sha256": road["labels_sha256"],
                  "annotation_population_sha256": road["annotation_population_sha256"], "encoder_sha256": encoder,
                  "detector_sha256": detector, "detection_cache_sha256": manifest.get("detection_cache_sha256"),
                  "run_profile": cfg.get("run_profile"), "precision": cfg.get("precision"),
                  "detector_settings": {key: detector_cfg.get(key) for key in
                                        ("kind", "class_space", "resolution", "rf_variant", "confidence", "iou")},
                  "configured_crop_policy": options.get("crop_policy", "baseline"),
                  "configured_crop_optimizer": options.get("crop_optimizer", "greedy"),
                  "configured_road_reserve": options.get("vru_reserve", 0),
                  **({"configured_road_reserve_policy": options["vru_reserve_policy"],
                      "configured_road_wait_cap": options.get("vru_wait_cap", 3),
                      "configured_road_wait_gap_seconds": options.get("vru_wait_max_gap_seconds", .25)}
                     if "vru_reserve_policy" in options else {})},
        "gt_unlabeled_frames": road["gt_unlabeled_frames"], "accounting": road["accounting"],
        "crop_work": dict(ledger.totals), "excluded_gt_starts": dict(ledger.excluded),
        "episode_starts": dict(ledger.starts), "cohorts": cohorts,
        "continuous_visible_reference": {key: value.report() for key, value in sorted(ledger.reference.items())},
    }
    report.update(synthetic_evidence(manifest))
    if include_objects:
        report["object_frames"] = ledger.objects
    if include_reference_objects:
        report["reference_object_frames"] = ledger.reference_objects
    if output is not None:
        write_json(Path(output), report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("tracks", "ground-truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--role", choices=("development", "final"), default="development")
    parser.add_argument("--horizon-frames", type=int, default=5)
    parser.add_argument("--include-objects", action="store_true", help="Save per-object crop and delivery evidence")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        report = audit_road_crops(args.tracks, args.ground_truth, args.output, role=args.role,
                                  horizon_frames=args.horizon_frames, include_objects=args.include_objects)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json_line({"output": str(args.output), "protocol": ROAD_CROP_AUDIT_PROTOCOL,
                     "offered": report["crop_work"]["offered_frames"]}))


if __name__ == "__main__":
    main()
