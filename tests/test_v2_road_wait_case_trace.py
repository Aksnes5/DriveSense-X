from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from drivesense.datasets.common import json_line
from drivesense.v2.road_wait_case_trace import build_case_trace


def _hash(value):
    return sha256(value.encode()).hexdigest()


TARGET, OTHER = _hash("private target identity"), _hash("private unrelated identity")
PRIVATE_PATH = str((Path("private") / "recording.jpg").resolve())


def _object(token=TARGET, *, category="pedestrian", strata=("all", "small")):
    return {"identity_sha256": token, "category": category, "strata": list(strata)}


def _source(index, *, visible=(), links=(), known=True):
    return {"offset": 0, "frame_index": index, "timestamp": index / 5,
            "detector_input_sha256": _hash(f"detector-{index}"), "cache_frame_sha256": _hash(f"cache-{index}"),
            "identity_supervision_sha256": _hash(f"supervision-{index}"),
            "crop_budget": {"planning_ms": 3, "dispatch_ms": 2},
            "annotation_context": {"frame_name": f"{index:04d}.png", "width": 320, "height": 80,
                                   "status": "known" if known else "unknown", "objects": list(visible),
                                   "attributes": {"scene": "city street"} if known else {}},
            "annotation_supervision": [list(row) for row in links],
            "trusted_annotation_identities": sorted({token for token, state in links
                                                     if state == "matched" and links.count((token, state)) == 1}),
            "raw_frame_path": PRIVATE_PATH}


def _arm(crops=(), *, omitted=(), promotions=(), revoked=(), reasons=(), events=()):
    return {"encoded_crops": list(crops), "budget_omissions": list(omitted), "wait_promotions": list(promotions),
            "revoked_at_dispatch": list(revoked), "scorer_missing_reasons": list(reasons), "memory_events": list(events),
            "raw_embedding": [99.21, 87.13]}


def _memory(track, index, action):
    return {"track_id": track, "detection_index": index, "action": action, "unprojected_path": PRIVATE_PATH}


def _pair(index, *, static="same_id", wait="same_id", previous_gap=False):
    def outcome(state):
        if state in ("same_id", "different_id", "tentative"):
            return {"state": "tentative" if state == "tentative" else "confirmed",
                    "track_id": 12 if state == "same_id" else 33,
                    "assignment": "matched" if state == "same_id" else "new", "unprojected_path": PRIVATE_PATH}
        return {"state": state}

    return {"annotation_identity_sha256": TARGET, "predecessor": 12, "class": "pedestrian",
            "prior_tracker_gap": False, "previous_shared_input_without_trusted_detection": previous_gap,
            "detection_index": index, "static": static, "bounded-wait": wait,
            "tracker_outcomes": {"static": outcome(static), "bounded-wait": outcome(wait)}}


def _branch(source, offset, *, pairs=(), static=None, wait=None, cumulative=True):
    static, wait = static or _arm(), wait or _arm()
    equal = len(static["encoded_crops"]) == len(wait["encoded_crops"])
    return {**deepcopy(source), "offset": offset, "identity_pairs": list(pairs), "equal_work_this_frame": equal,
            "equal_work_so_far": cumulative and equal, "arms": {"static": static, "bounded-wait": wait}}


def _origin(sources, branches, *, changed=True, boundary="complete", sequence="city-clip"):
    return {"sequence": sequence, "frame_index": sources[0]["frame_index"], "available_future_frames": len(sources) - 1,
            "native_window_boundary": boundary, "current_effective_input_changed": changed, "steps": list(branches)}


def test_case_preserves_native_frames_and_only_links_reported_crop_and_identity_evidence():
    sources = (
        _source(40, visible=[_object(), _object(OTHER)], links=((OTHER, "matched"), (TARGET, "matched"))),
        _source(41, links=((None, "ignored"),), known=False),
        _source(42),
        _source(43, visible=[_object(strata=("all", "reappeared_after_annotated_occlusion"))], links=((TARGET, "matched"),)),
        _source(44, visible=[_object(OTHER)]),
    )
    branches = (
        _branch(sources[0], 0, pairs=[_pair(1)],
                static=_arm((0,), omitted=(1,), reasons=((12, 1, "budget"), (77, 1, "not-requested")),
                            events=(_memory(77, 0, "direct_write"),)),
                wait=_arm((1,), promotions=(1,), events=(_memory(12, 1, "pending_staged"),))),
        _branch(sources[1], 1, static=_arm(events=(_memory(12, None, "pending_missed"),))),
        _branch(sources[2], 2),
        _branch(sources[3], 3, pairs=[_pair(0, static="different_id", previous_gap=True)],
                static=_arm((0,), events=(_memory(33, 0, "initial_write"),)), wait=_arm((0,))),
        _branch(sources[4], 4),
    )
    report = build_case_trace(_origin(sources, branches), sources, token=TARGET, offset=3, group="gained_same_id",
                              detector_class_space="bdd")
    frames = report["frames"]
    assert report["frozen_predecessor"] == {"track_id": 12, "prior_tracker_gap": False, "first_recorded_offset": 0}
    assert [item["offset"] for item in frames] == [0, 1, 2, 3]
    assert [item["frame_index"] for item in frames] == [40, 41, 42, 43]
    assert [item["ground_truth"]["state"] for item in frames] == ["visible", "unknown", "not_in_visible_population", "visible"]
    assert [item["detector"]["state"] for item in frames] == [
        "trusted_unique", "unknown_ground_truth", "not_in_visible_population", "trusted_unique",
    ]
    assert frames[1]["detector"]["detection_index"] is None and frames[1]["detector"]["rows"] == 1
    assert frames[3]["ground_truth"]["strata"] == ["all", "reappeared_after_annotated_occlusion"]
    assert frames[3]["branch"]["previous_shared_input_without_trusted_detection"] is True
    assert frames[0]["frame_sha256"] != frames[0]["cache_frame_sha256"] == sources[0]["cache_frame_sha256"]
    static, waited = (frames[0]["branch"]["arms"][policy] for policy in ("static", "bounded-wait"))
    assert static["crop_encoded"] is False and static["budget_omission"] is True and static["memory_events"] == []
    assert waited["crop_encoded"] is True and waited["wait_promotion"] is True
    assert waited["memory_events"] == [{"action": "pending_staged", "detection_index": 1, "track_id": 12,
                                         "link": "trusted_detection"}]
    assert static["scorer_missing_reasons"] == ["budget"]
    assert frames[1]["branch"]["arms"]["static"]["memory_events"][0]["link"] == "frozen_predecessor"
    assert frames[1]["branch"]["arms"]["static"]["crop_encoded"] is None
    assert frames[3]["branch"]["arms"]["static"]["tracker_outcome"] == {
        "state": "confirmed", "track_id": 33, "assignment": "new",
    }
    assert report["observed_differences"] == {"first_linked_crop_difference_offset": 0,
                                               "first_same_predecessor_difference_offset": 3,
                                               "first_linked_encoded_crop_offset": {"static": 3, "bounded-wait": 0}}
    encoded = json_line(report)
    for private in (OTHER, "private target identity", PRIVATE_PATH, "raw_embedding", "unprojected_path", "0044.png"):
        assert private not in encoded


def test_unmaterialized_offsets_keep_shared_input_and_never_copy_another_origins_actions():
    first = _source(5)
    second = _source(6, visible=[_object()], links=((TARGET, "matched"),))
    last = _source(7, visible=[_object()], links=((None, "uncertain"),))
    independent = _branch(second, 0, pairs=[_pair(0, static="unassigned")],
                          wait=_arm((0,), events=(_memory(12, 0, "initial_write"),)))
    sources = (first, independent, last)
    origin = _origin(sources, [_branch(first, 0)], changed=False, boundary="sequence_tail")
    report = build_case_trace(origin, sources, token=TARGET, offset=2, group="visible_without_trusted_detector")
    assert report["native_window_boundary"] == "sequence_tail"
    assert report["frozen_predecessor"] is None
    assert report["frames"][1]["detector"]["state"] == "trusted_unique"
    assert report["frames"][2]["detector"]["state"] == "no_trusted_match"
    for frame in report["frames"][1:]:
        assert frame["branch"]["state"] == "not_materialized"
        assert frame["branch"]["arms"] is frame["branch"]["anchored_pair"] is frame["branch"]["equal_work_so_far"] is None
    assert report["observed_differences"]["first_same_predecessor_difference_offset"] is None
    assert list(report["observed_differences"]["first_linked_encoded_crop_offset"].values()) == [None, None]


@pytest.mark.parametrize(("class_space", "state", "mapping"), [
    (None, "no_trusted_match", "unknown"), ("bdd", "no_trusted_match", "mapped"),
    ("coco", "outside_configured_class_space", "outside_configured_class_space"),
])
def test_literal_rider_contract_never_promotes_other_classes_or_calls_no_trusted_match_a_detector_miss(class_space, state, mapping):
    source = _source(0, visible=[_object(category="rider"), _object(OTHER, category="bicycle")], links=((OTHER, "matched"),))
    origin = _origin((source,), [_branch(source, 0)], changed=False)
    report = build_case_trace(origin, (source,), token=TARGET, offset=0, group="visible_without_trusted_detector",
                              detector_class_space=class_space)
    assert report["frames"][0]["detector"] == {"state": state, "rows": 1, "category_mapping": mapping,
                                                "detection_index": None, "matched_indices": []}
    assert "no_trusted_match_does_not_establish_detector_miss" in report["evidence_limits"]


def test_duplicate_detector_matches_are_not_unique_and_cannot_link_crop_actions():
    source = _source(3, visible=[_object()], links=((TARGET, "matched"), (TARGET, "matched")))
    origin = _origin((source,), [_branch(source, 0, static=_arm((0,)), wait=_arm((1,)))])
    frame = build_case_trace(origin, (source,), token=TARGET, offset=0, group="visible_without_trusted_detector")["frames"][0]
    assert frame["detector"]["state"] == "duplicate_matches" and frame["detector"]["matched_indices"] == [0, 1]
    assert frame["detector"]["detection_index"] is None
    assert all(arm["crop_encoded"] is None for arm in frame["branch"]["arms"].values())


def test_trusted_detection_without_frozen_anchor_can_show_crop_actions_but_not_identity_outcomes():
    source = _source(3, visible=[_object()], links=((TARGET, "matched"), (None, "wrong_class")))
    branch = _branch(source, 0, static=_arm((1,), revoked=(0,)), wait=_arm((0,)))
    origin = _origin((source,), [branch])
    report = build_case_trace(origin, (source,), token=TARGET, offset=0, group="trusted_without_anchored_pair")
    frame = report["frames"][0]
    assert report["frozen_predecessor"] is None
    assert frame["branch"]["anchored_pair"] is False and frame["detector"]["state"] == "trusted_unique"
    assert frame["branch"]["arms"]["static"]["revoked_at_dispatch"] is True
    assert all(arm["identity_endpoint"] is None for arm in frame["branch"]["arms"].values())
    branch["equal_work_so_far"] = False
    with pytest.raises(ValueError, match="selection group"):
        build_case_trace(origin, (source,), token=TARGET, offset=0, group="trusted_without_anchored_pair")


def test_frozen_id_on_another_verified_annotation_pair_is_arm_specific():
    source = _source(3, visible=[_object(), _object(OTHER)],
                     links=((TARGET, "matched"), (OTHER, "matched")))
    target = _pair(0, static="different_id")
    target["tracker_outcomes"]["static"]["assignment"] = "matched"
    other = _pair(1, static="different_id") | {"annotation_identity_sha256": OTHER, "predecessor": 33}
    other["tracker_outcomes"] = {"static": {"state": "confirmed", "track_id": 12, "assignment": "matched"},
                                 "bounded-wait": {"state": "confirmed", "track_id": 33, "assignment": "matched"}}
    branch = _branch(source, 0, pairs=[target, other], static=_arm((1,)), wait=_arm((0,)))
    report = build_case_trace(_origin((source,), [branch]), (source,), token=TARGET, offset=0, group="gained_same_id")
    static, wait = (report["frames"][0]["branch"]["arms"][label] for label in ("static", "bounded-wait"))
    assert static["frozen_id_at_other_pair"] == {"identity_sha256": OTHER, "category": "pedestrian", "detection_index": 1,
                                                 "state": "confirmed", "assignment": "matched"}
    assert static["tracker_outcome"]["track_id"] == 33
    assert wait["frozen_id_at_other_pair"] is None
    assert "absence_of_recorded_other_pairs_does_not_exclude_cross_target_assignment" in report["evidence_limits"]


@pytest.mark.parametrize("state", ["unassigned", "same_id"])
def test_case_rejects_memory_receipt_for_a_different_detection_assignment(state):
    source = _source(0, visible=[_object(), _object(OTHER)], links=((TARGET, "matched"), (OTHER, "matched")))
    pair = _pair(0, static=state)
    arm = _arm((0,), events=(_memory(78, 0, "direct_write"),))
    branch = _branch(source, 0, pairs=[pair], static=arm, wait=_arm((1,)))
    group = "gained_same_id" if state == "unassigned" else "kept_same_id_in_both"
    with pytest.raises(ValueError, match="memory receipt disagrees with the paired detection assignment"):
        build_case_trace(_origin((source,), [branch]), (source,), token=TARGET, offset=0, group=group)


def test_trace_rejects_truncation_frame_gaps_and_a_different_branch_input():
    first, last = (_source(index, visible=[_object()]) for index in (0, 1))
    sources = first, last
    origin = _origin(sources, [_branch(first, 0), _branch(last, 1)])
    selection = {"token": TARGET, "offset": 1, "group": "visible_without_trusted_detector"}
    with pytest.raises(ValueError, match="complete native chronology"):
        build_case_trace(origin, (first,), **selection)
    with pytest.raises(ValueError, match="unordered or omitted frame"):
        build_case_trace(origin, (first, _source(2, visible=[_object()])), **selection)
    origin["steps"][1]["cache_frame_sha256"] = _hash("different input")
    with pytest.raises(ValueError, match="differs from its native input"):
        build_case_trace(origin, sources, **selection)


def test_frame_locator_is_stable_and_scoped_to_the_sequence_basename():
    source = _source(0, visible=[_object()])
    origin = _origin((source,), [_branch(source, 0)], changed=False)
    selection = {"token": TARGET, "offset": 0, "group": "visible_without_trusted_detector"}
    report = build_case_trace(origin, (source,), **selection)
    assert report == build_case_trace(origin, (source,), **selection)
    other = build_case_trace(origin | {"sequence": "new-clip"}, (source,), **selection)
    assert report["sequence_sha256"] != other["sequence_sha256"]
    assert report["frames"][0]["frame_sha256"] != other["frames"][0]["frame_sha256"]
    with pytest.raises(ValueError, match="Invalid road wait case sequence"):
        build_case_trace(origin | {"sequence": PRIVATE_PATH}, (source,), **selection)
