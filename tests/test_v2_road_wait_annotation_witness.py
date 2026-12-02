from collections import Counter
from copy import deepcopy
from hashlib import sha256

import pytest

from drivesense.cache_contract import CACHE_VERSION
from drivesense.datasets.bdd100k import TRACK_CLASSES, boxes_for, frames
from drivesense.datasets.common import atomic_file, digest_file, json_line, write_json
from drivesense.learning.detector_supervision import proposal_frame_sha256
from drivesense.tracking import Detection
from drivesense.v2.road_wait_context import AnnotationContext, identity_token
from drivesense.v2.road_wait_intervention import POLICIES, PROTOCOL, InterventionTotals
from drivesense.v2.road_wait_witness import SYNTHETIC, comparison_contract, verify_witness


def _digest(value):
    return sha256(json_line(value).encode("utf-8")).hexdigest()


def _bind(path, manifest, origins):
    totals = InterventionTotals()
    for origin in origins:
        totals.add(origin)
    summary = totals.report()
    with atomic_file(path) as handle:
        for row in ({"kind": "manifest", **manifest}, *origins, {"kind": "complete", **summary}):
            handle.write(json_line(row) + "\n")
    return {**manifest, "summary": summary, "by_sequence": {"street": summary},
            "frame_witness_sha256": digest_file(path)["sha256"]}


@pytest.fixture
def evidence(tmp_path):
    ground_truth = tmp_path / "mot"
    labels = ground_truth / "street.json"
    pedestrian = {"id": "person", "category": "pedestrian", "box2d": {"x1": 4, "x2": 8, "y1": 8, "y2": 12}}
    rider = {"id": "cyclist", "category": "rider", "box2d": {"x1": 55, "x2": 63, "y1": 25, "y2": 40}}
    write_json(labels, [
        {"name": "000001.jpg", "frameIndex": 1, "labels": [pedestrian, {**rider, "attributes": {"occluded": True}}]},
        {"name": "000002.jpg", "frameIndex": 2, "labels": [pedestrian, rider]},
        {"name": "000003.jpg", "frameIndex": 3},
    ])
    source = AnnotationContext({"street": labels})
    token_a, token_b = (identity_token(("street", raw_id)) for raw_id in ("person", "cyclist"))
    budget = {"planning_ms": 2.0, "dispatch_ms": 2.0}
    manifest = {"protocol": PROTOCOL, "scope": {"role": "synthetic", "sequences": ["street"], "policy_sha256": "a" * 64},
                "evidence_status": SYNTHETIC, "control": "same_preintervention_tracker_state",
                "budget_mode": "declared_remaining_ms_by_native_index_modulo_schedule",
                "appearance_mode": "memoized_fixed_rgb_single_crop_no_latency_measurement",
                "reference_policy": "static", "common_continuation_policy": "static", "annotation_context": source.manifest,
                "checkpoint": {"sha256": "b" * 64}, "cost_profile": {"sha256": "c" * 64},
                "replay": {"role": "synthetic", "observation_policy": "selective", "split_policy_sha256": "a" * 64,
                           "detection_cache_sha256": "d" * 64, "cache_pin_sha256": "e" * 64, "index_sha256": "f" * 64,
                           "minimum_iou": .5, "identity_margin": .1, "input_contract": {"appearance_sha256": "0" * 64}},
                "controls": {"budgets": [budget], "rollout_frames": 1, "reserve_ms": 0.0, "vru_reserve": 1, "vru_wait_cap": 2,
                             "vru_wait_max_gap_seconds": .25, "seed": 1, "optimizer": "factorized", "expansion_limit": 3,
                             "tracker": {"max_features": 1}}}
    receipts = []
    for index in range(3):
        context = source.frame("street", index, 100, 100)
        supervision = [[token_a, "matched"], [token_b, "matched"]] if index < 2 else []
        detections = len(supervision)
        pairs = [{"detection_index": detection_index, "predecessor": track, "class": category,
                  "prior_tracker_gap": False, "previous_shared_input_without_trusted_detection": False,
                  "annotation_identity_sha256": token, **dict.fromkeys(POLICIES, "same_id"),
                  "tracker_outcomes": {policy: {"state": "confirmed", "assignment": "matched", "track_id": track}
                                       for policy in POLICIES}}
                 for detection_index, (category, token, track) in enumerate((("pedestrian", token_a, 1), ("rider", token_b, 2)))
                 if index < 2]
        coverage = {"detector_rows": detections, "trusted_unique_detector_rows": detections,
                    "common_anchored_opportunities": len(pairs), "duplicate_trusted_identities": 0,
                    "trusted_detector_rows_without_anchor": 0, "predecessors_without_trusted_detection": 0}
        if detections:
            coverage["proposal_matched"] = detections
        arms = {policy: {"encoded_crops": [i] if index == 0 else [], "revoked_at_dispatch": [], "budget_omissions": [],
                         "wait_promotions": [], "planner_reason": "allocated", "scorer_missing_reasons": []}
                for i, policy in enumerate(POLICIES)}
        receipts.append({"offset": 0, "frame_index": index, "timestamp": index / 5, "crop_budget": budget,
                         "detector_input_sha256": _digest(index), "identity_supervision_sha256": _digest(supervision),
                         "equal_work_this_frame": True, "equal_work_so_far": True,
                         "arms": arms, "identity_pairs": pairs, "identity_coverage": coverage,
                         "annotation_context": context, "annotation_supervision": supervision, "cache_frame_sha256": None,
                         "trusted_annotation_identities": sorted(token for token, _ in supervision)})
    origins = [{"kind": "origin", "sequence": "street", "frame_index": index, "pre_intervention_state_sha256": "4" * 64,
                "identity_supervision_sha256": "5" * 64,
                "current_branch_state_sha256": {"static": "6" * 64, "bounded-wait": ("7" if index == 0 else "6") * 64},
                "confirmed_unique_predecessors": 2 if index < 2 else 0, "ambiguous_predecessor_identities": 0,
                "current_crop_set_changed": index == 0, "current_missing_reason_changed": False,
                "current_effective_input_changed": index == 0, "requested_future_frames": 1,
                "available_future_frames": 1 if index < 2 else 0, "native_window_boundary": "complete" if index < 2 else "sequence_tail",
                "steps": [receipt, {**deepcopy(receipts[1]), "offset": 1}] if index == 0 else [receipt]}
               for index, receipt in enumerate(receipts)]
    return ground_truth, labels, manifest, origins, tmp_path / "frames.jsonl"


def test_verified_native_callbacks_keep_the_unchanged_origin_followup(evidence):
    ground_truth, _, manifest, origins, witness = evidence
    report = _bind(witness, manifest, origins)
    comparison = comparison_contract(report)
    raw = comparison_contract({key: value for key, value in report.items() if key != "annotation_context"})
    assert set(comparison) - set(raw) == {"annotation_context_sha256"}
    assert comparison["annotation_context_sha256"] == _digest(report["annotation_context"])
    verified = []

    def visit(origin, native):
        verified.append((origin["frame_index"], tuple((step["frame_index"], step["annotation_context"]["status"]) for step in native)))

    verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth, consume_native=visit)
    assert verified == [(0, ((0, "known"), (1, "known"))), (1, ((1, "known"), (2, "unknown"))), (2, ((2, "unknown"),))]


def test_annotations_require_exact_original_file_bytes(evidence):
    ground_truth, labels, manifest, origins, witness = evidence
    report = _bind(witness, manifest, origins)
    comparison = comparison_contract(report)
    with pytest.raises(ValueError, match="original MOT annotation directory"):
        verify_witness(witness, report, comparison, lambda record: None)
    intermediate = labels.rename(labels.with_suffix(".tmp"))
    labels = intermediate.rename(labels.with_suffix(".JSON"))
    verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth)
    labels.write_bytes(labels.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="annotation digests differ"):
        verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth)


@pytest.mark.parametrize("mutation, message", [
    ("altered_population", "annotation population disagrees"),
    ("cross_window_population", "matching shared native input"),
    ("false_detector_link", "annotation supervision refers to an identity absent"),
    ("pair_link", "Annotation pair disagrees"),
    ("reassigned_anchor", "frozen identity anchor"),
    ("occluded_category", "category disagrees with the original MOT label"),
    ("partial_step", "annotation evidence is incomplete"),
    ("missing_native_frame", "did not cover all native frames"),
    ("bad_supervision_digest", "detector counts or digest"),
])
def test_annotated_witness_rejects_rehashed_tampering(evidence, mutation, message):
    ground_truth, _, manifest, origins, witness = evidence
    current, follow = origins[0]["steps"]
    if mutation == "altered_population":
        current["annotation_context"]["objects"][0]["strata"].append("dense")
    elif mutation == "cross_window_population":
        follow["annotation_context"]["objects"][0]["strata"].append("dense")
    elif mutation == "false_detector_link":
        for step in (current, follow):
            step["annotation_supervision"][1][0] = "9" * 64
            step["trusted_annotation_identities"] = sorted(token for token, _ in step["annotation_supervision"])
            step["identity_pairs"][1]["annotation_identity_sha256"] = "9" * 64
            step["identity_supervision_sha256"] = _digest(step["annotation_supervision"])
    elif mutation == "pair_link":
        current["identity_pairs"][0]["annotation_identity_sha256"] = current["identity_pairs"][1]["annotation_identity_sha256"]
    elif mutation == "reassigned_anchor":
        for item, track in zip(follow["identity_pairs"], (2, 1), strict=True):
            item["predecessor"] = track
            for outcome in item["tracker_outcomes"].values():
                outcome["track_id"] = track
    elif mutation == "occluded_category":
        current["identity_pairs"][1]["class"] = "pedestrian"
    elif mutation == "partial_step":
        del follow["annotation_supervision"]
    elif mutation == "missing_native_frame":
        origins.pop()
        origins[-1].update(native_window_boundary="sequence_tail", available_future_frames=0)
    else:
        current["identity_supervision_sha256"] = "9" * 64
    report = _bind(witness, manifest, origins)
    with pytest.raises(ValueError, match=message):
        verify_witness(witness, report, comparison_contract(report), lambda record: None, ground_truth=ground_truth)


def _development_inputs(directory, labels, origins, manifest, *, extra_detection=False):
    path = directory / "detections.jsonl"
    index = directory / "appearance.jsonl"
    original = frames(labels)
    fingerprints = {}
    with atomic_file(path) as out, atomic_file(index) as samples:
        out.write(json_line({"type": "detection_cache", "version": CACHE_VERSION, "contract": {},
                             "detector_models": {"detector": {"backend": "pytorch", "sha256": "b" * 64}}}) + "\n")
        out.write(json_line({"frame": {"sequence": "other-split"}, "detections": None}) + "\n")
        for origin in origins:
            step = origin["steps"][0]
            context = step["annotation_context"]
            frame = {"sequence": origin["sequence"], "index": step["frame_index"], "time_seconds": step["timestamp"],
                     "name": context["frame_name"], "width": context["width"], "height": context["height"]}
            raw = original[frame["index"]]
            truth = boxes_for(raw, classes=TRACK_CLASSES, size=(frame["width"], frame["height"]), skipped=Counter(), tracking=True)
            detections = [{"class_id": TRACK_CLASSES.index(box.category), "confidence": .95, "bbox": box.xyxy} for box in truth]
            if truth:
                detections.append({"class_id": len(TRACK_CLASSES)})
            for box in truth:
                samples.write(json_line({"split": "val", "image": f"images/track/val/{frame['sequence']}/{frame['name']}",
                                         "identity": [frame["sequence"], box.identity], "frame_index": raw["frameIndex"],
                                         "time_seconds": step["timestamp"], "bbox_xyxy": box.xyxy,
                                         "category": box.category, "occluded": box.occluded}) + "\n")
            if extra_detection and frame["index"] == 0:
                detections.append({"class_id": TRACK_CLASSES.index("car"), "confidence": .95, "bbox": [20, 20, 30, 30]})
            rgb_sha256 = _digest([frame["sequence"], frame["index"]])
            out.write(json_line({"frame": frame, "rgb_sha256": rgb_sha256, "detections": detections}) + "\n")
            decoded = [Detection(tuple(item["bbox"]), item["confidence"], item["class_id"]) for item in detections
                       if item["class_id"] < len(TRACK_CLASSES)]
            fingerprints[step["frame_index"]] = proposal_frame_sha256(frame, rgb_sha256, decoded)
    for origin in origins:
        for step in origin["steps"]:
            step["cache_frame_sha256"] = fingerprints[step["frame_index"]]
    manifest.pop("evidence_status")
    manifest["scope"]["role"] = manifest["replay"]["role"] = "development"
    manifest["replay"]["detection_cache_sha256"] = digest_file(path)["sha256"]
    manifest["replay"]["index_sha256"] = digest_file(index)["sha256"]
    return path, index


def test_annotated_development_requires_and_filters_the_pinned_cache(evidence, tmp_path):
    ground_truth, labels, manifest, origins, witness = evidence
    cache_path, index = _development_inputs(tmp_path, labels, origins, manifest)
    report = _bind(witness, manifest, origins)
    comparison = comparison_contract(report)
    with pytest.raises(ValueError, match="requires the original registered detection cache"):
        verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth)
    with pytest.raises(ValueError, match="requires the original registered appearance index"):
        verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth, detection_cache=cache_path)
    verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth, detection_cache=cache_path,
                   appearance_index=index)
    cache_path.write_bytes(cache_path.read_bytes().replace(b'"other-split"', b'"renamed-other-split"'))
    with pytest.raises(ValueError, match="cache bytes differ"):
        verify_witness(witness, report, comparison, lambda record: None, ground_truth=ground_truth, detection_cache=cache_path,
                       appearance_index=index)


@pytest.mark.parametrize("mutation, message", [
    ("reproject_dimensions", "frame geometry or order disagrees"),
    ("swap_detection_token_classes", "supervision class disagrees"),
    ("wrong_cache_detector_count", "detector count disagrees"),
    ("wrong_cache_frame_fingerprint", "fingerprint disagrees with the original cache image"),
])
def test_pinned_cache_defeats_rehashed_annotation_geometry_and_shape_changes(evidence, tmp_path, mutation, message):
    ground_truth, labels, manifest, origins, witness = evidence
    cache_path, index = _development_inputs(tmp_path, labels, origins, manifest,
                                            extra_detection=mutation == "wrong_cache_detector_count")
    current = origins[0]["steps"][0]
    if mutation == "reproject_dimensions":
        source = AnnotationContext({"street": labels})
        current["annotation_context"] = source.frame("street", 0, 100, 90)
    elif mutation == "swap_detection_token_classes":
        current["annotation_supervision"].reverse()
        for pair in current["identity_pairs"]:
            pair["detection_index"] = 1 - pair["detection_index"]
        current["identity_supervision_sha256"] = _digest(current["annotation_supervision"])
    elif mutation == "wrong_cache_frame_fingerprint":
        current["cache_frame_sha256"] = "9" * 64
    report = _bind(witness, manifest, origins)
    with pytest.raises(ValueError, match=message):
        verify_witness(witness, report, comparison_contract(report), lambda record: None,
                       ground_truth=ground_truth, detection_cache=cache_path, appearance_index=index)
