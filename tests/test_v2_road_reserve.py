"""The bounded road wait lives on committed causal opportunities and hard budgets."""

from dataclasses import asdict, replace
from math import ceil
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.core import ExperimentConfig, Frame
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.gates import validate_modules
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.integration import RuntimeV2
from drivesense.v2.road_reserve import RoadReserveWait, unique_road_predecessors
from drivesense.v2.road_wait_lab import _chosen, run_wait_lab
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import CostProfile, CropCandidate, plan_crops


IDENTITY = "a" * 64
PAIR = SimpleNamespace(distance=1., iou=.9)
ROAD = "new_or_uninitialized"


def _model():
    return SimpleNamespace(signature=IDENTITY, predict=lambda features: features[6])


def _cost():
    return CostProfile(IDENTITY, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))


def test_real_tracking_rotates_same_tier_despite_saturated_wait_counts():
    result = run_wait_lab()
    static, wait = (result["arms"][name] for name in ("static", "bounded-wait"))
    assert [_chosen(row) for row in static["rows"][:8]] == [("A",)] * 8
    assert [_chosen(row) for row in wait["rows"][:8]] == [(name,) for name in "AABCDEAB"]
    for expected, candidate in zip(static["rows"], wait["rows"], strict=True):
        assert expected["tracks"] == candidate["tracks"]
        assert len(_chosen(expected)) == len(_chosen(candidate)) <= 1
    rows = wait["rows"]
    assert rows[9]["replay"]["status"] == "late" and _chosen(rows[9]) == ("E",)
    assert rows[10]["v2_evidence"]["action"] is None
    after_drop = rows[11]["v2_evidence"]["action"]["road_wait"]
    assert not after_drop["contiguous"] and all(not item["preceding_denials"] for item in after_drop["candidates"])
    assert wait["summary"]["v2_road_wait"]["advanced_dispatches"] > 0
    assert "road_wait" not in static["rows"][1]["v2_evidence"]["action"]
    assert result == run_wait_lab()


def test_wait_advances_only_with_unique_prior_and_committed_exact_assignment():
    state = RoadReserveWait(2, .25)
    candidates = [CropCandidate(0, 0, road_priority=ROAD), CropCandidate(1, 1, road_priority=ROAD)]
    args = dict(opportunities=candidates, anchors={0: 12, 1: 15}, encoded=(), advanced=())
    first = state.commit(4, contiguous=False, assignments={12: 0, 15: 1}, **args)
    assert {value.next_denials for value in first.candidates} == {1}
    assert state.contiguous(5, .2)
    second = state.commit(5, contiguous=True, assignments={12: 1, 15: 0}, **args)
    assert {value.status for value in second.candidates} == {"predecessor_not_committed"}
    assert not state.waiting

    third = state.commit(6, contiguous=True, assignments={12: 0, 15: 1}, **(args | {"anchors": {0: 12}}))
    assert [item.status for item in third.candidates] == ["anchored_no_crop", "no_unique_predecessor"]
    assert state.waiting[12].first_denied_frame == 6
    assert not state.contiguous(8, .2) and not state.contiguous(7, .4)


def test_bidirectional_graph_rejects_one_to_many_and_a_tentative_alternate():
    tracks = {1: SimpleNamespace(hits=3), 2: SimpleNamespace(hits=1)}
    options = dict(eligible=[0], gate=10., min_iou=.5, confirm_hits=2)
    assert unique_road_predecessors([0], {0: [(1, PAIR)]}, tracks, **options) == {0: 1}
    assert unique_road_predecessors([0], {0: [(1, PAIR), (2, PAIR)]}, tracks, **options) == {}
    assert unique_road_predecessors([0, 1], {0: [(1, PAIR)], 1: [(1, PAIR)]}, tracks, **options) == {}
    weak = SimpleNamespace(distance=1., iou=.3)
    assert unique_road_predecessors([0], {0: [(1, weak)]}, tracks, **options) == {}
    distance_unlikely = SimpleNamespace(distance=30., iou=.8)
    with_alternative = {0: [(1, PAIR), (2, distance_unlikely)]}
    assert unique_road_predecessors([0], with_alternative, tracks, **options) == {0: 1}
    assert unique_road_predecessors([0], with_alternative, tracks, **options, iou_only=True) == {}
    assert unique_road_predecessors([0], with_alternative, tracks, **options, auxiliary={(2, 0)}) == {}


@pytest.mark.parametrize("policy", ["random", "value"])
def test_preserves_absolute_priority_and_only_keeps_promotions_actually_dispatched(policy):
    items = [CropCandidate(0, 0, confidence=.9, road_priority=ROAD),
             CropCandidate(1, 1, confidence=.6, road_priority=ROAD, road_wait_denials=1, road_wait_since_frame=2),
             CropCandidate(2, 2, confidence=.7, road_priority=ROAD, road_wait_denials=1, road_wait_since_frame=4),
             CropCandidate(3, 3, confidence=.2, road_priority="reobservation_candidate")]
    args = dict(policy=policy, hard_limit=2, remaining_ms=4., fallback=(), model=_model(), cost=_cost(),
                expected_model_signature=IDENTITY, expected_cost_signature=IDENTITY, allow_synthetic=True, vru_reserve=2)
    assert plan_crops(items, **args).requested == (1, 3)
    narrowed = plan_crops(items, **args, dispatch_clock=lambda: 2.)
    assert narrowed.requested == (3,) and narrowed.road_wait_promotions == ()
    end = plan_crops(items, **args, dispatch_clock=lambda: 0.)
    assert not end.requested and not end.road_wait_promotions


def test_random_slot_advancement_excludes_candidates_moved_backwards():
    two = [CropCandidate(0, 0, road_priority=ROAD),
           CropCandidate(1, 1, road_priority=ROAD, road_wait_denials=1, road_wait_since_frame=4)]
    result = plan_crops(two, policy="random", hard_limit=2, remaining_ms=4., fallback=(), cost=_cost(), seed=0,
                        expected_cost_signature=IDENTITY, allow_synthetic=True, vru_reserve=2)
    assert result.requested == (0, 1) and result.road_wait_promotions == (1,)


@pytest.mark.parametrize("scheduler", ["random", "value"])
def test_continuously_eligible_same_tier_does_not_starve_under_shuffled_detector_rows(scheduler):
    rng = Random(71)
    for people in (3, 5, 9, 12):
        for slots in (1, 2, min(4, people - 1)):
            for cap in (1, 3):
                state = RoadReserveWait(cap, .25)
                recent_denials = {track_id: 0 for track_id in range(people)}
                cost = CostProfile(IDENTITY, "synthetic", ((slots, 4.),), ((slots, 1),))
                for frame in range(people * 2):
                    track_ids = list(range(people))
                    rng.shuffle(track_ids)
                    contiguous = state.contiguous(frame, .2)
                    anchors = dict(enumerate(track_ids))
                    opportunities = []
                    for index, track_id in anchors.items():
                        past = state.previous(track_id, contiguous=contiguous)
                        opportunities.append(CropCandidate(index, index, confidence=1. - .02 * track_id, road_priority=ROAD,
                                                           road_wait_denials=past.denied if past else 0,
                                                           road_wait_since_frame=past.first_denied_frame if past else None))
                    decision = plan_crops(opportunities, policy=scheduler, hard_limit=slots, remaining_ms=4., fallback=(),
                                          model=_model(), cost=cost, seed=frame, vru_reserve=slots,
                                          expected_model_signature=IDENTITY, expected_cost_signature=IDENTITY, allow_synthetic=True)
                    state.commit(frame, contiguous=contiguous, opportunities=opportunities, anchors=anchors,
                                 assignments={track: index for index, track in anchors.items()},
                                 encoded=decision.requested, advanced=decision.road_wait_promotions)
                    admitted = {anchors[index] for index in decision.requested}
                    assert len(admitted) == slots
                    for track_id in recent_denials:
                        recent_denials[track_id] = 0 if track_id in admitted else recent_denials[track_id] + 1
                    assert max(recent_denials.values()) <= ceil(people / slots) - 1


def test_missing_frame_index_or_failed_encoder_cannot_commit_or_transfer_wait():
    opt = V2Options(crop_policy="value", value_checkpoint="synthetic.json", cost_profile="synthetic-cost.json",
                    vru_reserve=1, vru_reserve_policy="bounded-wait", allow_synthetic_cost=True, trace=True)
    tracking = TrackerConfig(max_features=1, min_feature_quality=.9)
    tracker = V2Tracker(tracking, options=opt, value=_model(), cost=_cost())
    tracker.expected_value_signature = tracker.expected_cost_signature = IDENTITY
    tracker.value_provenance = None
    runtime = RuntimeV2(ExperimentConfig(v2=asdict(opt)), tracker, None)
    image = np.zeros((48, 120, 3), dtype=np.uint8)
    category = TRACK_CLASSES.index("pedestrian")
    detections = [Detection((4, 5, 20, 32), .95, category, quality=.1),
                  Detection((70, 5, 85, 32), .8, category, quality=.1)]

    def encoder(_image, boxes):
        return np.tile([1., 0.], (len(boxes), 1))

    def process(index, time):
        frame = Frame("test", index, f"{index}.jpg", time, image)
        tracker.update(detections, time, image, encoder, **runtime.frame_options(frame, None, 0., None))
        runtime.record(frame, {})

    process(0, 0.)
    process(1, .2)
    fork = tracker.snapshot_state().fork()
    assert fork._road_wait.waiting is not tracker._road_wait.waiting
    assert tracker._road_wait.waiting[2].denied == 1

    def fail(_image, _boxes):
        raise ValueError("encoder fixture failure")

    with pytest.raises(ValueError, match="fixture failure"):
        tracker.update(detections, .4, image, fail, source_frame_index=2)
    assert tracker._road_wait.frame_index == 1 and tracker._road_wait.waiting[2].denied == 1
    process(2, .4)
    assert tracker.last_action.encoded_crops == (1,)
    assert fork._road_wait.frame_index == 1 and 2 in fork._road_wait.waiting
    gate = {"v2_vru_reserve_policy": "bounded-wait", "v2_wait_priority_applied": True}
    validate_modules(gate, {"effective_modules": runtime.modules(), **runtime.summary()})

    tracker.update(detections, .6, image, encoder)
    now = tracker.last_action.road_wait
    assert not now.contiguous and {item.status for item in now.candidates} == {"encoded", "unknown_frame_order"}
    assert tracker._road_wait.waiting == {}
    process(5, .8)
    assert not tracker.last_action.road_wait.contiguous
    tracker.reset()
    assert tracker._road_wait.frame_index is None and not tracker._road_wait.waiting


@pytest.mark.parametrize("field,value", [("vru_wait_cap", 0), ("vru_wait_cap", 17), ("vru_wait_max_gap_seconds", 0.),
                                         ("vru_wait_max_gap_seconds", True), ("vru_reserve", 0)])
def test_requires_a_bounded_carry_and_active_reservation(field, value):
    base = V2Options(crop_policy="random", vru_reserve=1, vru_reserve_policy="bounded-wait")
    with pytest.raises(ValueError, match="wait"):
        replace(base, **{field: value})
