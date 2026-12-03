from copy import deepcopy
from hashlib import sha256

import pytest

from drivesense.v2.road_wait_case_trace import build_case_trace
from drivesense.v2.road_wait_intervention import POLICIES
from drivesense.v2.road_wait_path import summarize_pair_path, summarize_pair_paths


TARGET, OTHER = (sha256(name.encode()).hexdigest() for name in ("target", "other"))


def _pair(states=("same_id", "same_id"), *, index=0, token=TARGET, predecessor=7, assignment="new"):
    def outcome(state):
        if state == "same_id":
            return {"state": "confirmed", "track_id": predecessor, "assignment": "matched"}
        if state == "different_id":
            return {"state": "confirmed", "track_id": 19, "assignment": assignment}
        if state == "tentative":
            return {"state": "tentative", "track_id": 21, "assignment": "matched"}
        return {"state": state}

    return {"annotation_identity_sha256": token, "detection_index": index, "class": "pedestrian",
            "predecessor": predecessor, "prior_tracker_gap": False,
            "previous_shared_input_without_trusted_detection": False, **dict(zip(POLICIES, states, strict=True)),
            "tracker_outcomes": {policy: outcome(state) for policy, state in zip(POLICIES, states, strict=True)}}


def _frame(offset, states=("same_id", "same_id"), *, known=True, visible=True, links="unique", rows=None,
           crops=((1,), (0,)), others=(), assignment="new"):
    visible_tokens = ([] if not visible else [TARGET]) + [pair["annotation_identity_sha256"] for pair in others]
    supervision = ([[TARGET, "matched"], [None, "false_positive"], [None, "false_positive"]] if links == "unique"
                   else [[TARGET, "matched"], [TARGET, "matched"], [None, "false_positive"]] if links == "duplicate"
                   else [[None, "false_positive"]] * 3)
    pair_rows = ([_pair(states, assignment=assignment)] if states is not None else []) + list(others)
    for other in others:
        supervision[other["detection_index"]] = [other["annotation_identity_sha256"], "matched"]
    linked = [token for token, state in supervision if state == "matched" and supervision.count([token, state]) == 1]
    native = {
        "offset": 0, "frame_index": offset + 10, "timestamp": (offset + 10) / 5,
        "annotation_context": {"frame_name": f"{offset:04d}.png", "status": "known" if known else "unknown",
                               "objects": [{"identity_sha256": token, "category": "pedestrian", "strata": ["all"]}
                                           for token in visible_tokens], "attributes": {}, "width": 320, "height": 180},
        "annotation_supervision": supervision, "trusted_annotation_identities": linked,
        "detector_input_sha256": "a" * 64, "identity_supervision_sha256": "b" * 64, "cache_frame_sha256": None,
        "crop_budget": {"planning_ms": 3, "dispatch_ms": 3}, "identity_pairs": rows or [],
    }
    branch = {
        **deepcopy(native), "offset": offset, "identity_pairs": pair_rows,
        "arms": {policy: {"encoded_crops": list(encoded), "budget_omissions": [], "wait_promotions": [],
                          "revoked_at_dispatch": [], "scorer_missing_reasons": [], "memory_events": []}
                 for policy, encoded in zip(POLICIES, crops, strict=True)},
        "equal_work_this_frame": True, "equal_work_so_far": True,
    }
    return native, branch


def _window(frames, *, changed=True):
    native, branches = zip(*frames, strict=True)
    return ({"sequence": "synthetic-city", "frame_index": native[0]["frame_index"], "steps": branches,
             "available_future_frames": len(frames) - 1, "native_window_boundary": "complete",
             "current_effective_input_changed": changed}, native)


def _summary(frames, *, offset=None):
    origin, native = _window(frames)
    endpoint = len(frames) - 1 if offset is None else offset
    pair = origin["steps"][endpoint]["identity_pairs"][0]
    return summarize_pair_path(origin, native, pair=pair, endpoint_offset=endpoint)


@pytest.mark.parametrize(("crops", "link", "expected"), [
    (((1,), (0,)), "unique", "gained"),
    (((0,), (1,)), "unique", "lost"),
    (((0, 1), (0, 2)), "unique", "both"),
    (((1,), (2,)), "unique", "neither"),
    (((1,), (0,)), "duplicate", "no_unique_link"),
])
def test_origin_crop_uses_only_actual_encoded_detections(crops, link, expected):
    first = _frame(0, ("same_id", "same_id") if link == "unique" else None, crops=crops, links=link)
    if link == "unique":
        first[1]["arms"]["static"]["revoked_at_dispatch"] = [0] if 0 not in crops[0] else []
        first[1]["arms"]["bounded-wait"]["wait_promotions"] = [0] if 0 in crops[1] else []
    result = _summary([first, _frame(1, crops=((1,), (2,)))])
    assert result["origin_crop"] == expected
    assert result["first_crop_difference_offset"] == (0 if expected in ("gained", "lost") else None)


@pytest.mark.parametrize(("prefix", "expected"), [
    ([], "endpoint_only"),
    ([{}], "all_trusted"),
    ([{"states": None, "links": "none"}], "coverage_gap"),
    ([{"visible": False}], "visibility_gap"),
    ([{"visible": False, "states": None, "links": "none"}, {"states": None, "links": "duplicate"}], "both_known_gaps"),
    ([{"visible": False}, {"states": None, "links": "none"},
      {"known": False, "visible": False, "states": None, "links": "none"}], "annotation_unknown"),
])
def test_prefix_input_distinguishes_known_visibility_coverage_and_unknown_annotations(prefix, expected):
    frames = [_frame(i, **options) for i, options in enumerate(prefix)] + [_frame(len(prefix))]
    assert _summary(frames)["prefix_input"] == expected


def test_observed_trajectory_flags_missing_middle_pair_without_inferring_a_loss():
    first = _frame(0)
    middle = _frame(1, None, links="none")
    terminal = _frame(2)
    result = _summary([first, middle, terminal])
    assert result["first_same_id_difference_offset"] is None
    assert result["prefix_input"] == "coverage_gap"
    assert result["group"] == "kept_same_id_in_both"
    for arm in result["arms"].values():
        assert arm == {"terminal_state": "same_id", "first_same_id_offset": 0, "reconnected_then_lost": False,
                       "same_id_trajectory": "preserved_after_first", "unobserved_after_first_same_id": True,
                       "prior_id_on_other_pair": False}


def test_same_terminal_can_hide_observed_loss_and_confirmation_again_in_only_one_arm():
    result = _summary([_frame(0), _frame(1, ("tentative", "same_id")), _frame(2)])
    assert result["first_same_id_difference_offset"] == 1
    assert result["group"] == "kept_same_id_in_both"
    assert result["arms"]["static"]["same_id_trajectory"] == "confirmed_again_at_terminal"
    assert result["arms"]["bounded-wait"]["same_id_trajectory"] == "preserved_after_first"
    assert not any(arm["unobserved_after_first_same_id"] for arm in result["arms"].values())


def test_identity_can_diverge_before_the_first_linked_crop_difference():
    result = _summary([_frame(0, ("different_id", "same_id"), crops=((1,), (2,))),
                       _frame(1, crops=((1,), (0,)))])
    assert result["group"] == "kept_same_id_in_both" and result["origin_crop"] == "neither"
    assert (result["first_same_id_difference_offset"], result["first_crop_difference_offset"]) == (0, 1)


def test_first_confirmation_at_terminal_and_earlier_confirmation_then_loss_are_distinct():
    result = _summary([_frame(0, ("same_id", "unassigned")), _frame(1, None, links="none"),
                       _frame(2, ("different_id", "same_id"), assignment="matched")])
    static, waited = (result["arms"][policy] for policy in POLICIES)
    assert result["group"] == "gained_same_id" and result["first_same_id_difference_offset"] == 0
    assert static == {"terminal_state": "different_existing_id", "first_same_id_offset": 0,
                      "reconnected_then_lost": True, "same_id_trajectory": "confirmed_then_lost",
                      "unobserved_after_first_same_id": True, "prior_id_on_other_pair": False}
    assert waited["first_same_id_offset"] == 2 and waited["same_id_trajectory"] == "terminal_only"
    assert waited["terminal_state"] == "same_id" and not waited["unobserved_after_first_same_id"]


def test_no_confirmation_keeps_verified_terminal_failure_types_without_a_same_id_difference():
    result = _summary([_frame(0, ("tentative", "unassigned")), _frame(1, ("different_id", "below_tracker_threshold"))])
    assert result["group"] == "lost_same_id_in_both" and result["first_same_id_difference_offset"] is None
    assert result["arms"]["static"]["terminal_state"] == "confirmed_new_id"
    assert result["arms"]["bounded-wait"]["terminal_state"] == "below_tracker_threshold"
    assert all(arm["same_id_trajectory"] == "never_confirmed" and arm["first_same_id_offset"] is None
               for arm in result["arms"].values())


def test_only_current_branch_tracks_another_pair_and_endpoint_truncates_later_actions():
    other = _pair(("different_id", "same_id"), index=1, token=OTHER, predecessor=8, assignment="matched")
    other["tracker_outcomes"]["static"]["track_id"] = 7
    first = _frame(0)
    terminal = _frame(1, ("different_id", "same_id"), others=(other,))
    # A later native origin's branch tracker receipts do not describe this intervention.
    terminal[0]["identity_pairs"] = [_pair(), other]
    second = _summary([first, terminal], offset=1)
    assert second["arms"]["static"]["prior_id_on_other_pair"]
    assert not second["arms"]["bounded-wait"]["prior_id_on_other_pair"]
    initial = _summary([first, terminal], offset=0)
    assert initial["prefix_input"] == "endpoint_only"
    assert not any(arm["prior_id_on_other_pair"] for arm in initial["arms"].values())


def test_batch_matches_bounded_case_trace_differences_for_all_terminal_pairs():
    other_before = _pair(index=1, token=OTHER, predecessor=8)
    other_after = _pair(("tentative", "same_id"), index=1, token=OTHER, predecessor=8)
    origin, native = _window([_frame(0, others=(other_before,)),
                              _frame(1, ("same_id", "different_id"), others=(other_after,))])
    pairs = tuple(reversed(origin["steps"][1]["identity_pairs"]))
    results = list(summarize_pair_paths(origin, native, pairs=pairs, endpoint_offset=1))
    assert len(results) == len(pairs)
    assert [row["group"] for row in results] == ["gained_same_id", "lost_same_id"]
    for pair, result in zip(pairs, results, strict=True):
        trace = build_case_trace(origin, native, token=pair["annotation_identity_sha256"], offset=1, group=result["group"])
        assert result == summarize_pair_path(origin, native, pair=pair, endpoint_offset=1)
        assert result["first_crop_difference_offset"] == trace["observed_differences"]["first_linked_crop_difference_offset"]
        assert result["first_same_id_difference_offset"] == trace["observed_differences"]["first_same_predecessor_difference_offset"]


@pytest.mark.parametrize("issue", ["omitted", "different_predecessor", "different_detection"])
def test_unique_prefix_link_without_expected_anchored_pair_fails_closed(issue):
    initial = _frame(0, None if issue == "omitted" else ("same_id", "same_id"))
    if issue == "different_predecessor":
        initial[1]["identity_pairs"][0]["predecessor"] = 99
    elif issue == "different_detection":
        initial[1]["identity_pairs"][0]["detection_index"] = 1
    with pytest.raises(ValueError, match="frozen predecessor receipts"):
        _summary([initial, _frame(1)])


@pytest.mark.parametrize("issue", ["unequal", "unchanged", "missing", "invisible", "forged"])
def test_only_materialized_equal_work_visible_and_trusted_terminal_pairs_are_accepted(issue):
    frames = [_frame(0), _frame(1, visible=issue != "invisible")]
    origin, native = _window(frames, changed=issue != "unchanged")
    pair = deepcopy(origin["steps"][1]["identity_pairs"][0])
    if issue == "unequal":
        origin["steps"][1]["equal_work_so_far"] = False
    elif issue == "missing":
        origin["steps"] = origin["steps"][:1]
    elif issue == "forged":
        pair["static"] = "unassigned"
    with pytest.raises(ValueError, match="through the endpoint|trusted terminal identity pair"):
        summarize_pair_path(origin, native, pair=pair, endpoint_offset=1)
