from hashlib import sha256

import pytest

from drivesense.datasets.common import write_json
from drivesense.v2 import road_wait_effect as effect


def _token(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _object(identity, category="pedestrian", strata=("all", "small")):
    return {"identity_sha256": _token(identity), "category": category, "strata": list(strata)}


def _pair(identity, *, category="pedestrian", previous_gap=True):
    return {"annotation_identity_sha256": _token(identity), "class": category, "detection_index": 0,
            "predecessor": 10, "previous_shared_input_without_trusted_detection": previous_gap,
            "static": "unassigned", "bounded-wait": "same_id"}


def _step(objects=(), trusted=(), pairs=(), *, known=True, equal=True, attributes=None):
    return {"annotation_context": {"frame_name": "frame.png", "width": 640, "height": 360,
                                   "status": "known" if known else "unknown", "objects": list(objects),
                                   "attributes": attributes or {}},
            "trusted_annotation_identities": [_token(value) for value in trusted], "identity_pairs": list(pairs),
            "equal_work_so_far": equal, "crop_budget": {"planning_ms": 5, "dispatch_ms": 5},
            "arms": {"static": {"encoded_crops": []}, "bounded-wait": {"encoded_crops": []}}}


def _record(steps, *, changed=True, boundary="complete", sequence="clip-a"):
    return {"steps": list(steps), "current_effective_input_changed": changed, "native_window_boundary": boundary,
            "sequence": sequence}


def test_observed_context_and_conditional_effect_use_separate_nested_populations():
    endpoint = effect.Endpoint(1, "pedestrian", "redetected_after_shared_input_gap", 1, 2, 1, "small")
    counts = effect.SequenceCounts(annotation_support=effect._annotation_ledgers())
    start = _step()
    changed = _step([_object("anchored"), _object("new"), _object("unmatched"), _object("other-cohort"),
                     _object("large", strata=("all",)), _object("rider", category="rider")],
                    ["anchored", "new", "other-cohort", "large", "rider", "occluded"],
                    [_pair("anchored"), _pair("occluded"), _pair("other-cohort", previous_gap=False)])
    unchanged = _step([_object("visible"), _object("plain-gt")], ["visible"])
    unequal = _step([_object("visible")], ["visible"], equal=False)
    unknown = _step(known=False)
    no_anchor = _step([_object("before-birth")], ["before-birth"])
    cases = [
        (_record([start, changed]), [start, changed]),
        (_record([start], changed=False), [start, unchanged]),
        (_record([start, unequal]), [start, unequal]),
        (_record([start, unknown]), [start, unknown]),
        (_record([start, no_anchor]), [start, no_anchor]),
        (_record([start], boundary="native_gap"), [start]),
        (_record([start], boundary="sequence_tail"), [start]),
    ]
    for record, native_steps in cases:
        counts.record(record, endpoint)
        counts.record_native(record, native_steps, endpoint)
    report = counts.report()
    observed, equal = (report["annotation_support"][key] for key in ("observed_common", "changed_equal_work"))
    assert observed == {"known_frames": 4, "unknown_frames": 1, "native_gap_frames": 1, "sequence_tail_frames": 1,
                        "unknown_attribute_frames": 0, "visible_gt_object_frames": 8, "trusted_detector_gt_object_frames": 6}
    assert equal == {"known_frames": 2, "unknown_frames": 1, "visible_gt_object_frames": 5,
                     "unknown_attribute_frames": 0, "trusted_detector_gt_object_frames": 4, "anchored_endpoint_pairs": 1}
    assert report["origins"]["unknown_annotation_context"] == report["origins"]["no_trusted_pair_in_stratum"] == 1
    assert report["identity"]["pairs"] == report["identity"]["gained"] == 1
    assert report["origin_support"]["observed_equal_crop_share_of_changed"] == .5
    assert report["origin_support"]["contributing_share_of_observed_equal_crop"] == pytest.approx(1 / 3)
    pooled = effect._estimate(endpoint, {"clip-a": counts, "clip-b": counts}, {"seed": 1, "replicates": 100})
    assert pooled["annotation_support"]["observed_common"]["visible_gt_object_frames"] == 16
    assert pooled["annotation_support"]["changed_equal_work"]["anchored_endpoint_pairs"] == pooled["identity"]["pairs"] == 2
    assert pooled["by_sequence"]["clip-a"]["annotation_support"] == report["annotation_support"]


def test_annotation_enabled_unsliced_and_rider_endpoints_remain_literal():
    start = _step()
    target = _step([_object("a", "motorcycle"), _object("b", "bicycle"), _object("c", "rider")], ["a", "b"],
                   [_pair("a", category="motorcycle")])
    record = _record([start, target])
    for category, gt, links, pairs in (("rider", 1, 0, 0), ("all", 3, 2, 1)):
        endpoint = effect.Endpoint(1, category, "all", 1, 2, 1)
        data = effect.SequenceCounts(annotation_support=effect._annotation_ledgers())
        data.record(record, endpoint)
        data.record_native(record, record["steps"], endpoint)
        report = data.report()
        assert report["annotation_support"]["observed_common"]["visible_gt_object_frames"] == gt
        assert report["annotation_support"]["observed_common"]["trusted_detector_gt_object_frames"] == links
        assert report["annotation_support"]["changed_equal_work"]["anchored_endpoint_pairs"] == report["identity"]["pairs"] == pairs


def test_annotation_support_rejects_missing_native_population_coverage():
    endpoint = effect.Endpoint(1, "pedestrian", "all", 1, 2, 1, "small")
    record = _record([_step(), _step([_object("a")], ["a"], [_pair("a")])])
    counts = effect.SequenceCounts(annotation_support=effect._annotation_ledgers())
    counts.record(record, endpoint)
    with pytest.raises(ValueError, match="denominators do not reconcile"):
        counts.report()


def test_selected_metadata_unknown_is_distinct_from_known_empty_and_nonmatching_frames():
    endpoint = effect.Endpoint(1, "pedestrian", "all", 1, 2, 1, "timeofday:night")
    data = effect.SequenceCounts(annotation_support=effect._annotation_ledgers())
    start = _step()
    for target in (_step(known=False), _step([_object("unknown")], ["unknown"]),
                   _step(attributes={"timeofday": "night"}),
                   _step([_object("day", strata=("all", "timeofday:daytime"))], ["day"], attributes={"timeofday": "daytime"}),
                   _step([_object("night", strata=("all", "timeofday:night"))], ["night"], [_pair("night")],
                         attributes={"timeofday": "night"})):
        record = _record([start, target])
        data.record(record, endpoint)
        data.record_native(record, record["steps"], endpoint)
    report = data.report()
    observed, equal = (report["annotation_support"][key] for key in ("observed_common", "changed_equal_work"))
    assert (observed["known_frames"], observed["unknown_frames"], observed["unknown_attribute_frames"]) == (3, 1, 1)
    assert equal["unknown_attribute_frames"] == 1 and report["origins"]["unknown_annotation_context"] == 2
    assert observed["visible_gt_object_frames"] == equal["anchored_endpoint_pairs"] == 1


def _plan(*, annotation=True, tag="small"):
    comparison = {"reference_policy": "static", "optimizer": "factorized", "road_context_sha256": None,
                  "rollout_frames": 1, "max_features": 2, "vru_reserve": 1, "vru_wait_max_gap_seconds": .25,
                  "reserve_ms": 0, "vru_wait_cap": 3, "expansion_limit": 4096, "seed": 19,
                  "minimum_iou": .5, "identity_margin": .1, "budgets": [{"planning_ms": 5, "dispatch_ms": 5}],
                  **{field: _token(field) for field in effect.ARTIFACT_FIELDS}}
    if annotation:
        comparison["annotation_context_sha256"] = _token("annotations")
    endpoint = {"offset": 1, "category": "pedestrian", "cohort": "all", "min_pairs": 1,
                "min_sequences": 2, "min_discordant": 1}
    if tag is not None:
        endpoint["annotation_slice"] = tag
    return {"protocol": effect.PLAN_PROTOCOL, "scope": {"role": "synthetic", "sequences": ["clip-a"],
                                                       "policy_sha256": _token("policy")},
            "comparison": comparison, "primary": endpoint, "diagnostics": [], "bootstrap": {"seed": 1, "replicates": 100}}


@pytest.mark.parametrize("tag", ["small", "same_class_overlap", "first_visible_annotated", "reappeared_after_annotated_occlusion",
                                 "scene:city street", "timeofday:night"])
def test_plan_validates_annotation_slices(tmp_path, tag):
    path = tmp_path / "plan.json"
    plan = _plan(tag=tag)
    write_json(path, plan)
    loaded, (endpoint,) = effect.read_effect_plan(path, sha256(path.read_bytes()).hexdigest())
    assert loaded == plan and endpoint.report() == plan["primary"]


def test_annotation_plan_rejects_unregistered_unknown_and_duplicate_slices(tmp_path):
    path = tmp_path / "plan.json"
    for value, message in ((_plan(annotation=False), "registered road wait annotation context"),
                           (_plan(tag="scene:unknown"), "Invalid road wait annotation slice")):
        write_json(path, value)
        with pytest.raises(ValueError, match=message):
            effect.read_effect_plan(path, sha256(path.read_bytes()).hexdigest())
    duplicate = _plan(tag=None)
    duplicate["diagnostics"] = [duplicate["primary"] | {"annotation_slice": "all"}]
    write_json(path, duplicate)
    with pytest.raises(ValueError, match="must be distinct"):
        effect.read_effect_plan(path, sha256(path.read_bytes()).hexdigest())


def test_audit_passes_original_labels_and_reads_both_verifier_streams(tmp_path, monkeypatch):
    plan_file, report, witness, labels = [tmp_path / item for item in ("plan.json", "report.json", "frames.jsonl", "labels")]
    plan = _plan()
    write_json(plan_file, plan)
    declared = {"scope": plan["scope"], "frame_witness_sha256": _token("witness"),
                "annotation_context": {"annotation_sha256": {"clip-a": _token("clip-a")}}}
    write_json(report, declared)
    source = [_step(), _step([_object("a")], ["a"], [_pair("a")])]

    def verify(path, published, comparison, consume, *, ground_truth, detection_cache, consume_native, appearance_index,
               development_sequences):
        assert (path, published, comparison, ground_truth) == (witness, declared, plan["comparison"], labels)
        assert detection_cache is None and appearance_index is None and development_sequences is None
        consume(_record(source))
        consume_native(_record([source[0]], changed=False), tuple(source))

    monkeypatch.setattr(effect, "verify_witness", verify)
    digest = sha256(plan_file.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="--ground-truth"):
        effect.audit_road_wait_effect(plan_file, digest, report, witness)
    result = effect.audit_road_wait_effect(plan_file, digest, report, witness, ground_truth=labels)
    assert result["annotation_context"] == declared["annotation_context"]
    support = result["primary"]["annotation_support"]
    assert support["observed_common"]["known_frames"] == 1
    assert support["changed_equal_work"]["anchored_endpoint_pairs"] == 1
    assert "等量干预可信配对" in effect.render_effect(result)


def test_annotation_enabled_development_requires_fixed_cache(tmp_path):
    path = tmp_path / "plan.json"
    plan = _plan()
    plan["scope"]["role"] = "development"
    write_json(path, plan)
    with pytest.raises(ValueError, match="original --detection-cache"):
        effect.audit_road_wait_effect(path, sha256(path.read_bytes()).hexdigest(), tmp_path / "report.json",
                                      tmp_path / "frames.jsonl", ground_truth=tmp_path / "labels")
