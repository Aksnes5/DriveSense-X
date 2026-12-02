import json
from hashlib import sha256
from itertools import chain

import pytest

from drivesense.v2 import road_wait_cases as cases
from drivesense.v2 import road_wait_effect as effect


def _token(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _object(name, *, category="pedestrian", strata=("all", "small")):
    return {"identity_sha256": _token(name), "category": category, "strata": list(strata)}


def _pair(name, before, after, *, previous_gap=True, category="pedestrian"):
    return {"annotation_identity_sha256": _token(name), "class": category, "detection_index": 0,
            "predecessor": 10, "previous_shared_input_without_trusted_detection": previous_gap,
            "static": before, "bounded-wait": after, "tracker_outcomes": {
                "static": {"assignment": "existing"}, "bounded-wait": {"assignment": "new"}}}


def _step(frame, objects=(), trusted=(), pairs=(), *, known=True, equal=True, attributes=None):
    return {"frame_index": frame, "annotation_context": {"status": "known" if known else "unknown",
                                                          "objects": list(objects), "attributes": attributes or {}},
            "trusted_annotation_identities": [_token(name) for name in trusted], "identity_pairs": list(pairs),
            "equal_work_so_far": equal, "crop_budget": {"planning_ms": 5, "dispatch_ms": 5},
            "arms": {"static": {"encoded_crops": []}, "bounded-wait": {"encoded_crops": []}}}


def _window(target, *, sequence="clip-a", changed=True, boundary="complete", materialized=True):
    start = _step(target["frame_index"] - 1)
    steps = [start, target] if changed and materialized else [start]
    record = {"sequence": sequence, "frame_index": start["frame_index"], "steps": steps,
              "current_effective_input_changed": changed, "native_window_boundary": boundary}
    # Native frame records have their own intervention anchors. The target
    # pair ledger is only meaningful in the materialized branch of this origin.
    native = (start, target | {"identity_pairs": []}) if materialized else (start,)
    return record, native


def test_case_counts_reconcile_with_registered_effect_and_report_cohort_exclusions():
    endpoint = effect.Endpoint(1, "pedestrian", "redetected_after_shared_input_gap", 1, 2, 1, "small")
    selector = cases.CaseSelector(endpoint, 3)
    effect_counts = effect.SequenceCounts(annotation_support=effect._annotation_ledgers())
    anchored = ("gained", "lost", "kept", "lost-both", "outside-cohort")
    candidates = [_object(name) for name in (*anchored, "no-anchor", "untrusted-changed")]
    target = _step(
        1, [*candidates, _object("large", strata=("all",)), _object("rider", category="rider")],
        (*anchored, "no-anchor", "large", "rider"),
        [_pair("gained", "unassigned", "same_id"), _pair("lost", "same_id", "different_id"),
         _pair("kept", "same_id", "same_id"), _pair("lost-both", "different_id", "unassigned"),
         _pair("outside-cohort", "unassigned", "same_id", previous_gap=False)],
    )
    records = [
        _window(target),
        _window(_step(4, [_object("untrusted-unchanged"), _object("trusted-unchanged")], ["trusted-unchanged"]),
                changed=False),
        _window(_step(7, [_object("untrusted-unequal"), _object("trusted-unequal")], ["trusted-unequal"], equal=False)),
        _window(_step(10, [_object("annotation-unknown")], known=False)),
        _window(_step(13, [_object("beyond-gap")]), boundary="native_gap", materialized=False),
        _window(_step(16, [_object("beyond-tail")]), boundary="sequence_tail", materialized=False),
    ]
    for record, native in records:
        selector.observe(record, native)
        effect_counts.record(record, endpoint)
        effect_counts.record_native(record, native, endpoint)

    report = selector.report()
    assert report["endpoint"] == endpoint.report()
    assert tuple(report["groups"]) == cases.GROUPS
    for name, amount in zip(cases.GROUPS, (1, 1, 1, 1, 3, 1), strict=True):
        assert report["groups"][name] == {"eligible_cases": amount, "supporting_sequences": 1, "selected_cases": amount}
    assert report["diagnostics"] == {"trusted_in_pair_outside_endpoint_cohort": 1}
    chosen = {name: {row.identity_sha256 for row in selector.selected() if row.group == name} for name in cases.GROUPS}
    assert chosen == dict(zip(cases.GROUPS, [{_token(name)} for name in anchored[:4]] + [
        {_token(name) for name in ("untrusted-changed", "untrusted-unchanged", "untrusted-unequal")},
        {_token("no-anchor")},
    ], strict=True))

    combined = effect_counts.report()
    observed, equal_work = combined["annotation_support"].values()
    group_sizes = [group["eligible_cases"] for group in report["groups"].values()]
    assert group_sizes[:4] == [combined["identity"][name] for name in ("gained", "lost", "kept_in_both", "lost_in_both")]
    assert group_sizes[4] == observed["visible_gt_object_frames"] - observed["trusted_detector_gt_object_frames"]
    assert group_sizes[5] + report["diagnostics"]["trusted_in_pair_outside_endpoint_cohort"] == (
        equal_work["trusted_detector_gt_object_frames"] - equal_work["anchored_endpoint_pairs"])


def test_case_selection_honors_literal_rider_class_and_unknown_metadata():
    endpoint = effect.Endpoint(1, "rider", "all", 1, 2, 1, "timeofday:night")
    selector = cases.CaseSelector(endpoint, 2)
    night = ("all", "timeofday:night")
    objects = [_object("cyclist", category="rider", strata=night), _object("cycle", category="bicycle", strata=night),
               _object("motorcycle", category="motorcycle", strata=night)]
    selector.observe(*_window(_step(1, objects, ["cycle", "motorcycle"], attributes={"timeofday": "night"})))
    selector.observe(*_window(_step(4, objects, ["cyclist", "cycle", "motorcycle"])))
    selector.observe(*_window(_step(7, [_object("rider-day", category="rider", strata=("all", "timeofday:daytime"))],
                                   attributes={"timeofday": "daytime"})))
    assert [(row.group, row.origin_frame_index, row.identity_sha256) for row in selector.selected()] == [
        ("visible_without_trusted_detector", 0, _token("cyclist")),
    ]


def _reference_sample(keys, group, limit):
    def ranked(prefix, parts):
        encoded = json.dumps([prefix, group, *parts], ensure_ascii=False).encode("utf-8")
        return sha256(encoded).hexdigest(), *parts

    ranked_cases = sorted(keys, key=lambda key: ranked("road-wait-case-v1", key))
    sequences = sorted({key[0] for key in keys}, key=lambda seq: ranked("road-wait-case-sequence-v1", (seq,)))
    spread = [next(key for key in ranked_cases if key[0] == sequence) for sequence in sequences[:limit]]
    return tuple((spread + [key for key in ranked_cases if key not in spread])[:limit])


@pytest.mark.parametrize(("sequences", "limit"), [(12, 3), (2, 8), (4, 4)])
def test_bounded_selection_matches_exhaustive_reference_across_sequence_orders(sequences, limit):
    endpoint = effect.Endpoint(1, "all", "all", 1, 2, 1)
    group = "visible_without_trusted_detector"
    blocks, keys = [], []
    for seq in range(sequences):
        sequence = f"道路-{seq}"
        block = []
        for target in range(1, (seq + 1) * 7):
            names = [f"{target}:{row}" for row in range(3)]
            block.append(_window(_step(target, [_object(name) for name in names]), sequence=sequence, changed=False))
            keys.extend((sequence, target - 1, target, _token(name)) for name in names)
        blocks.append(block)

    for order in (blocks, reversed(blocks)):
        selector = cases.CaseSelector(endpoint, limit)
        for record, native in chain.from_iterable(order):
            selector.observe(record, native)
        selected = tuple(row.key for row in selector.selected())
        assert selected == _reference_sample(keys, group, limit)
        assert len({key[0] for key in selected}) == min(limit, sequences)
        assert selector.report()["groups"][group] == {"eligible_cases": len(keys), "supporting_sequences": sequences,
                                                        "selected_cases": limit}
        assert len(selector._groups[group].best_per_sequence) <= limit
        assert len(selector._groups[group].best_overall) <= limit


@pytest.mark.parametrize("limit", [0, True, 1.5, "1", cases.MAX_CASES_PER_GROUP + 1])
def test_invalid_selection_bounds_fail_closed(limit):
    endpoint = effect.Endpoint(0, "all", "all", 1, 2, 1)
    with pytest.raises(ValueError, match="road wait cases per group"):
        cases.CaseSelector(endpoint, limit)
