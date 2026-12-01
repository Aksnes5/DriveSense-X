from dataclasses import replace

import numpy as np
import pytest

from drivesense.tracking import TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.evidence import CropReplayBudget
from drivesense.v2.road_lab import _encode_marker, _linear_objective
from drivesense.v2.road_wait_intervention import Action, InterventionTotals, RoadWaitIntervention, _identity_receipts, _state_digest
from drivesense.v2.road_wait_lab import _identity_fixture, run_wait_identity_lab
from drivesense.v2.temporal import MISSING_REASONS
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import CostProfile


SIGNATURE = "a" * 64


def _tracker(policy="static", *, shadow=True, capture=True):
    options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint="fixture.json",
                        cost_profile="cost.json", allow_synthetic_cost=True, capture_training=capture, trace=True,
                        vru_reserve=1, vru_reserve_policy=policy)
    model = _linear_objective(SIGNATURE, {"confidence": 1.})
    cost = CostProfile(SIGNATURE, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))
    tracker = V2Tracker(TrackerConfig(max_features=2), options=options, cost=cost, value=model, capture_static_wait=shadow)
    tracker.expected_value_signature = tracker.expected_cost_signature = SIGNATURE
    return tracker


@pytest.fixture(scope="module")
def synthetic():
    return run_wait_identity_lab()


@pytest.mark.parametrize("case,gain,loss", [
    ("returning-waited-walker", 1, 0), ("returning-static-walker", 0, 1),
    ("new-overlap", 0, 0), ("dispatch-contraction", 1, 0),
])
def test_same_origin_wait_can_help_hurt_or_leave_identity_unchanged(synthetic, case, gain, loss):
    scenario = synthetic["cases"][case]
    origin = scenario["origins"][2]
    current, interim, future = origin["steps"]
    assert origin["current_effective_input_changed"] and origin["current_crop_set_changed"]
    assert len(set(origin["current_branch_state_sha256"].values())) == 2
    assert origin["native_window_boundary"] == "complete" and origin["available_future_frames"] == 2
    assert current["arms"]["static"]["encoded_crops"] == (0,)
    assert current["arms"]["bounded-wait"]["encoded_crops"] == (1,)
    assert current["arms"]["bounded-wait"]["wait_promotions"] == (1,)
    assert [event["track_id"] for event in current["arms"]["static"]["memory_events"]] == [1]
    assert [event["track_id"] for event in current["arms"]["bounded-wait"]["memory_events"]] == [2]
    assert [(item["static"], item["bounded-wait"]) for item in current["identity_pairs"]] == [("same_id", "same_id")] * 2
    assert current["equal_work_so_far"] and interim["equal_work_so_far"] and future["equal_work_so_far"]
    assert future["identity_coverage"]["common_anchored_opportunities"] == 2
    transitions = {(item["static"], item["bounded-wait"]): item for item in future["identity_pairs"]}
    if gain:
        row = transitions["different_id", "same_id"]
        assert row["previous_shared_input_without_trusted_detection"]
        result = row["tracker_outcomes"]
        assert result["static"]["assignment"] == "new" and result["bounded-wait"]["assignment"] == "matched"
    if loss:
        row = transitions["same_id", "different_id"]
        assert row["previous_shared_input_without_trusted_detection"]
        result = row["tracker_outcomes"]
        assert result["bounded-wait"]["assignment"] == "new" and result["static"]["assignment"] == "matched"
    assert bool(("different_id", "same_id") in transitions) == bool(gain)
    assert bool(("same_id", "different_id") in transitions) == bool(loss)
    if case == "dispatch-contraction":
        assert current["arms"]["static"]["revoked_at_dispatch"] == (1,)
        assert current["arms"]["bounded-wait"]["revoked_at_dispatch"] == (0,)
        assert {arm["planner_reason"] for arm in interim["arms"].values()} == {"deadline_after_planning"}
        assert not any(arm["encoded_crops"] for arm in interim["arms"].values())
    assert scenario["summary"]["origins"]["all"] == 5


@pytest.mark.parametrize("reference", ["static", "bounded-wait"])
def test_rollouts_and_annotations_do_not_change_committed_reference(reference):
    observations = list(_identity_fixture("sequence", 1))
    renamed = [replace(row, identities=tuple("unrelated-" + identity for identity in row.identities)) for row in observations]
    budget = [CropReplayBudget(3., 3.)]
    short = RoadWaitIntervention(_tracker(reference), _encode_marker, budgets=budget, horizon=0, reference=reference)
    long = RoadWaitIntervention(_tracker(reference), _encode_marker, budgets=budget, horizon=2, reference=reference)
    for index, (original, different_labels) in enumerate(zip(observations, renamed, strict=True)):
        without = short.step(original)
        with_future = long.step(different_labels, renamed[index + 1:index + 3])
        assert without["pre_intervention_state_sha256"] == with_future["pre_intervention_state_sha256"]
        assert without["steps"][0]["arms"] == with_future["steps"][0]["arms"]
        assert without["identity_supervision_sha256"] != with_future["identity_supervision_sha256"]
        assert _state_digest(short.tracker) == _state_digest(long.tracker)


def test_passive_wait_ledger_leaves_static_crops_and_tracking_identical():
    passive, online = _tracker(), _tracker(shadow=False)
    for row in _identity_fixture("static-check", 1):
        results = []
        for tracker in (passive, online):
            output = tracker.update(row.detections, row.timestamp, row.rgb, _encode_marker, source_frame_index=row.frame_index,
                                    replay_crop_budget=CropReplayBudget(3., 3.))
            trace = tracker.last_action.to_dict()
            trace.pop("road_wait", None)
            results.append((output, trace, tracker.last_detection_outcomes, tracker.last_memory_events))
        assert results[0] == results[1]
        assert not any(candidate.road_wait_denials for candidate in passive.last_crop_inputs)
    assert passive.last_action.road_wait is not None and online.last_action.road_wait is None


def test_fixed_budget_passes_actual_crop_omissions_to_temporal_matcher(monkeypatch):
    def wall_clock():
        raise AssertionError("offline crop dispatch read a wall clock")

    def scorer(matrix, query, history, valid, present, reason, relations):
        assert all(MISSING_REASONS[ordinal] == "budget" for ordinal in reason[~present.reshape(-1)])
        return np.full(len(matrix), .9, dtype=np.float32)

    scorer.embedding_dimension = scorer.temporal_slots = 2
    monkeypatch.setattr("drivesense.v2.tracker.perf_counter", wall_clock)
    fixture = _tracker()
    options = replace(fixture.v2_options, temporal="independent-mask", temporal_checkpoint="unused.pt")
    tracker = V2Tracker(TrackerConfig(association="learned", max_features=1), scorer, options=options,
                        value=fixture.value_model, cost=fixture.cost_profile, capture_static_wait=True)
    tracker.expected_value_signature = tracker.expected_cost_signature = SIGNATURE
    engine = RoadWaitIntervention(tracker, _encode_marker, budgets=[CropReplayBudget(3., 3.)], horizon=0)
    records = [engine.step(row) for row in _identity_fixture("temporal", 1)]
    arms = records[2]["steps"][0]["arms"]
    assert arms["static"]["scorer_missing_reasons"] == ((2, 1, "budget"),)
    assert arms["bounded-wait"]["scorer_missing_reasons"] == ((1, 0, "budget"),)


def test_followup_ends_at_native_gap_and_sequences_reset_state():
    observations = list(_identity_fixture("first", 1))
    later = replace(observations[4], frame_index=5)
    engine = RoadWaitIntervention(_tracker(), _encode_marker, budgets=[CropReplayBudget(3., 3.)])
    engine.step(observations[0])
    engine.step(observations[1])
    record = engine.step(observations[2], [observations[3], later])
    assert record["native_window_boundary"] == "native_gap" and record["available_future_frames"] == 1
    assert [step["offset"] for step in record["steps"]] == [0, 1]
    assert record["steps"][1]["identity_coverage"]["predecessors_without_trusted_detection"] == 1
    totals = InterventionTotals()
    totals.add(record)
    assert totals.report()["changed_origin_followup_denominators"] == [
        {"offset": 1, "expected": 1, "observed": 1, "observed_without_trusted_identity": 0},
        {"offset": 2, "expected": 1, "native_gap": 1},
    ]
    engine.step(observations[3])
    engine.step(later)
    assert not engine.tracker.last_action.road_wait.contiguous
    other = replace(observations[0], sequence="second")
    new = engine.step(other)
    assert new["confirmed_unique_predecessors"] == 0
    assert new["pre_intervention_state_sha256"] == _state_digest(_tracker())
    assert not engine.frames
    with pytest.raises(ValueError, match="completed sequence"):
        engine.step(observations[0])


def test_trusted_identity_requires_unique_detection_and_has_independent_state_categories():
    observation = next(_identity_fixture("manual", 1))
    candidates = {0: {"state": "tentative", "assignment": "new", "track_id": 5},
                  1: {"state": "below_tracker_threshold"}}
    action = Action((), (), candidates, (), (), "value", ())
    rows, denominator = _identity_receipts(observation, {"A": 1, "B": 2, "C": 3}, {2}, action, action)
    assert [(row["static"], row["prior_tracker_gap"]) for row in rows] == [("tentative", False), ("below_tracker_threshold", True)]
    assert denominator["predecessors_without_trusted_detection"] == 1
    repeated = replace(observation, identities=("A", "A"))
    rows, denominator = _identity_receipts(repeated, {"A": 1}, set(), action, action)
    assert not rows and denominator["duplicate_trusted_identities"] == 1
    assert denominator["trusted_unique_detector_rows"] == 0


@pytest.mark.parametrize("planning,dispatch", [(2., 3.), (float("inf"), 1.), (2., -.1), (True, 0.)])
def test_declared_budget_validates_order_and_domain(planning, dispatch):
    with pytest.raises(ValueError, match="dispatch_ms <= planning_ms"):
        CropReplayBudget(planning, dispatch)


def test_declared_budget_and_passive_state_are_offline_only():
    tracker = _tracker(shadow=False, capture=False)
    row = next(_identity_fixture("scope", 1))
    budget = CropReplayBudget(3., 3.)
    with pytest.raises(ValueError, match="offline planner replay"):
        tracker.update(row.detections, row.timestamp, row.rgb, _encode_marker, replay_crop_budget=budget)
    with pytest.raises(ValueError, match="without a wall deadline"):
        _tracker().update(row.detections, row.timestamp, row.rgb, _encode_marker, replay_crop_budget=budget, deadline=5.)
    with pytest.raises(ValueError, match="explicit offline value replay"):
        _tracker(capture=False)
