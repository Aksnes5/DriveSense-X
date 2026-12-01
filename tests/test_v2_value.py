import json
import random
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.v2.value import (
    VALUE_FEATURES,
    BranchOutcome,
    CostMeasurement,
    CostProfile,
    CounterfactualSample,
    CropCandidate,
    CropValueModel,
    IdentityTruth,
    counterfactual_label,
    plan_crops,
)


MODEL = "a" * 64
COST = "b" * 64
SNAPSHOT = "c" * 64
INPUT = "d" * 64


def test_road_reservation_uses_existing_budget_and_never_survives_a_missed_dispatch_deadline():
    cost = CostProfile(COST, "synthetic", ((1, 10.), (2, 20.)), ((1, 1), (2, 1)))
    model = SimpleNamespace(signature=MODEL, predict=lambda features: features[6] - .6)
    candidates = [CropCandidate(0, 0, confidence=.9),
                  CropCandidate(1, 1, confidence=.4, road_priority="reobservation_candidate"),
                  CropCandidate(2, 2, confidence=.5, road_priority="ambiguous_identity")]
    inputs = {"policy": "value", "remaining_ms": 25., "reserve_ms": 2., "fallback": (),
              "model": model, "cost": cost, "expected_model_signature": MODEL,
              "expected_cost_signature": COST, "allow_synthetic": True}
    assert plan_crops(candidates, hard_limit=1, **inputs).requested == (0,)
    prioritized = plan_crops(candidates, hard_limit=1, vru_reserve=1, **inputs)
    assert prioritized.requested == (1,)
    assert prioritized.trace[0].status == "road_reserved"
    assert prioritized.trace[0].value < 0
    reduced = plan_crops(candidates, hard_limit=2, vru_reserve=1, dispatch_clock=lambda: 15., **inputs)
    assert reduced.requested == (1,)
    assert {s.index: s.status for s in reduced.trace}[0] == "deadline_after_planning"
    expired = plan_crops(candidates, hard_limit=2, vru_reserve=1, dispatch_clock=lambda: 1., **inputs)
    assert expired.requested == () and expired.estimated_ms == 0.
    assert expired.reason == "deadline_after_planning"
    random_control = plan_crops(candidates, hard_limit=1, vru_reserve=1, **(inputs | {"policy": "random"}))
    assert random_control.requested == (1,)


def test_vru_reservation_is_visible_in_tracker_and_does_not_substitute_bicycle_for_rider():
    from drivesense.datasets.bdd100k import TRACK_CLASSES
    from drivesense.tracking import Detection, TrackerConfig
    from drivesense.v2.config import V2Options
    from drivesense.v2.tracker import V2Tracker

    cost = CostProfile(COST, "synthetic", ((1, 1.),), ((1, 1),))
    model = SimpleNamespace(signature=MODEL, predict=lambda features: features[6])
    opts = V2Options(crop_policy="value", value_checkpoint="value.json", cost_profile="cost.json",
                     vru_reserve=1, allow_synthetic_cost=True, trace=True)
    tracker = V2Tracker(TrackerConfig(max_features=1), options=opts, cost=cost, value=model)
    tracker.expected_value_signature, tracker.expected_cost_signature = MODEL, COST
    calls = []

    def encode(image, boxes):
        calls.extend(boxes.tolist())
        return np.ones((len(boxes), 2))

    image = np.zeros((100, 100, 3), np.uint8)
    boxes = [Detection((0, 0, 20, 20), .99, TRACK_CLASSES.index("bicycle")),
             Detection((25, 0, 45, 20), .7, TRACK_CLASSES.index("pedestrian"))]
    tracker.update(boxes, 0., image, encode)
    assert calls == [[25., 0., 45., 20.]]
    assert tracker.last_action.encoded_crops == (1,)
    assert [item.road_priority for item in tracker.last_crop_inputs] == [None, "new_or_uninitialized"]
    assert tracker.last_action.crop_steps[0].status == "road_reserved"


def test_value_rejection_is_not_reported_as_a_hard_crop_limit():
    cost = CostProfile(COST, "synthetic", ((1, 1.),), ((1, 1),))
    model = SimpleNamespace(signature=MODEL, predict=lambda _features: -.1)
    decision = plan_crops([CropCandidate(0, 0)], policy="value", hard_limit=1,
                          remaining_ms=3., fallback=(), cost=cost, model=model,
                          expected_cost_signature=COST, expected_model_signature=MODEL, allow_synthetic=True)
    assert decision.requested == ()
    assert decision.trace[0].status == "nonpositive_value"


def sample(*, frame=0, value=1, ambiguity=.4, selected=(), opportunities=2):
    return CounterfactualSample(
        "sequence", frame, SNAPSHOT, INPUT, 0,
        (CropCandidate(0, 5, ambiguity=ambiguity), CropCandidate(1, 5)),
        selected, 10.0, max(0, value), max(0, -value), opportunities,
    )


def measured(crops, *times):
    return CostMeasurement(crops, *times)


def test_counterfactual_retains_independent_state_and_signed_outcomes():
    state = {
        "motion": np.array([1.0, 2.0]),
        "memory": {"formal": [[1.0]], "pending": [[2.0]]},
        "history": [5],
        "next_id": 8,
        "rng": random.Random(29),
    }
    detection_data = [{"box": [1, 2, 3, 4]}, {"box": [5, 6, 7, 8]}, {"box": [6, 7, 8, 9]}]
    original_rng = state["rng"].getstate()
    starts = []

    def branch(copy, detections, choices):
        starts.append(copy["rng"].random())
        assert copy["motion"][0] == 1.0 and copy["next_id"] == 8
        assert detections[0]["box"][0] == 1
        copy["motion"][0] += 11
        copy["memory"]["formal"][0].append(9)
        copy["memory"]["pending"][0].append(9)
        copy["history"].append(11)
        copy["next_id"] += 1
        detections[0]["box"][0] += 1
        if 0 in choices:
            return BranchOutcome(choices, {0: 12, 1: 8}, ({0: 7, 1: 8},))
        return BranchOutcome(choices, {0: 7, 1: 8}, ({0: 12, 1: 8},))

    truth = IdentityTruth({0: 106, 1: None, 2: 444}, {7: 106, 8: 302, 12: 401})
    context = {
        "sequence": "clip",
        "frame_index": 7,
        "snapshot": SNAPSHOT,
        "detector_input": INPUT,
        "detections": detection_data,
        "candidates": (CropCandidate(0, 1), CropCandidate(1, 1), CropCandidate(2, 2)),
        "selected": (1,),
        "candidate": 0,
        "remaining_ms": 15,
        "run_branch": branch,
        "truth": truth,
        "future_truth": (truth,),
    }
    record = counterfactual_label(fork_state=lambda: deepcopy(state), **context)
    assert record.delta == -1 and record.opportunities == 1
    assert record.future_delta == 1 and record.future_opportunities == 1
    assert record.selected == (1,)
    assert starts[0] == starts[1]
    assert state["motion"][0] == 1.0 and state["next_id"] == 8
    assert state["memory"] == {"formal": [[1.0]], "pending": [[2.0]]}
    assert state["history"] == [5] and state["rng"].getstate() == original_rng
    assert detection_data[0]["box"][0] == 1
    assert CounterfactualSample.from_dict(json.loads(json.dumps(record.to_dict()))) == record

    with pytest.raises(ValueError, match="independent state"):
        counterfactual_label(fork_state=lambda: state, **context)
    with pytest.raises(ValueError, match="omitted an intended crop"):
        counterfactual_label(fork_state=lambda: object(), **{
            **context, "run_branch": lambda *_: BranchOutcome((), {}, ({},)),
        })


def test_value_fit_learns_signed_labels_and_excludes_optional_future_objective():
    rows = [
        sample(frame=0, value=-1, ambiguity=0.0),
        sample(frame=1, value=-1, ambiguity=.05),
        sample(frame=2, value=1, ambiguity=.95),
        sample(frame=3, value=1, ambiguity=1.0),
        sample(frame=4, value=0, opportunities=0),
    ]
    model = CropValueModel.fit(rows, MODEL, ridge=.1)
    assert model.samples == 4
    assert model.predict(rows[0].feature_row()) < -.8
    assert model.predict(rows[3].feature_row()) > .8
    assert model == CropValueModel.from_dict(json.loads(json.dumps(model.to_dict())))
    with_future = [replace(row, future_delta=1, future_opportunities=1) for row in rows]
    assert model == CropValueModel.fit(with_future, MODEL, ridge=.1)
    with pytest.raises(ValueError, match="Duplicate crop interventions"):
        CropValueModel.fit([rows[0], rows[0]], MODEL)
    with pytest.raises(ValueError, match="No trustworthy"):
        CropValueModel.fit([rows[-1]], MODEL)
    with pytest.raises(ValueError, match="feature order"):
        CropValueModel.from_dict({**model.to_dict(), "features": []})


def test_empirical_cost_is_monotone_bounded_and_provenance_checked():
    observations = [
        *(measured(1, 1, 1, 2, 1, 1, 1) for _ in range(19)),
        measured(1, 1, 1, 3, 1, 1, 1),
        *(measured(2, 1, 1, 1, 1, 1, 1) for _ in range(20)),
        *(measured(4, 2, 2, 4, 2, 1, 1) for _ in range(20)),
    ]
    cost = CostProfile.calibrate(observations, COST, kind="measured")
    assert cost.p95_ms == ((1, 7), (2, 7), (4, 12))
    assert [cost.estimate(crops) for crops in range(6)] == [0, 7, 7, 12, 12, None]
    assert cost == CostProfile.from_dict(json.loads(json.dumps(cost.to_dict())))
    with pytest.raises(ValueError, match="calibration count"):
        CostProfile.calibrate(observations, COST, kind="measured", minimum_samples=3)
    with pytest.raises(ValueError, match="knots"):
        CostProfile.calibrate(observations[:5], COST, kind="measured")
    with pytest.raises(ValueError, match="transfer_ms"):
        measured(1, 1, -1, 4, 2, 1, 1)


def test_budget_recalculates_competing_value_and_declines_stale_profiles():
    crops = (
        CropCandidate(0, 0, ambiguity=1.0),
        CropCandidate(1, 0, ambiguity=.9),
        CropCandidate(2, 2, ambiguity=.2),
    )
    coefficients = [0.0] * len(VALUE_FEATURES)
    coefficients[VALUE_FEATURES.index("component_selected")] = -2.0
    coefficients[VALUE_FEATURES.index("ambiguity")] = .5
    model = CropValueModel(
        MODEL, (0.0,) * len(VALUE_FEATURES), (1.0,) * len(VALUE_FEATURES), tuple(coefficients), .8, 4,
    )
    costs = CostProfile.calibrate(
        [measured(crops, 0, 0, crops + 1, 0, 0, 0) for crops in (1, 2, 3)], COST, kind="synthetic",
    )
    kwargs = {
        "policy": "value",
        "hard_limit": 3,
        "remaining_ms": 5,
        "fallback": (0, 1, 2),
        "model": model,
        "cost": costs,
        "reserve_ms": 1,
        "expected_cost_signature": COST,
        "expected_model_signature": MODEL,
        "allow_synthetic": True,
    }
    choice = plan_crops(crops, **kwargs)
    assert choice.requested == (0, 2) and choice.estimated_ms == 3.0
    assert [(step.index, step.status) for step in choice.trace] == [
        (0, "positive_value"), (2, "positive_value"), (1, "nonpositive_value"),
    ]
    assert plan_crops(crops, **{**kwargs, "allow_synthetic": False}).reason == "fallback_unverified_cost"
    assert plan_crops(crops, **{**kwargs, "expected_cost_signature": MODEL}).reason == "fallback_unverified_cost"
    mismatched = plan_crops(crops, **{**kwargs, "expected_model_signature": COST, "remaining_ms": 3})
    assert mismatched.reason == "fallback_unverified_value" and mismatched.requested == (0,)
    expired = plan_crops(crops, **{**kwargs, "remaining_ms": 1})
    assert expired.requested == () and expired.reason == "deadline_exhausted"

    random_options = {**kwargs, "policy": "random", "hard_limit": 2, "seed": 12}
    shuffled = plan_crops(crops, **random_options)
    assert shuffled == plan_crops(tuple(reversed(crops)), **random_options)
    assert len(shuffled.requested) == 2
    assert shuffled.estimated_ms == 3


def test_tracker_adapter_replays_raw_boxes_without_committing_branches(tmp_path):
    from types import SimpleNamespace

    from drivesense.datasets.common import digest_file, json_line
    from drivesense.tracking import TrackerConfig
    from drivesense.tracking.types import Detection
    from drivesense.v2.config import V2Options
    from drivesense.v2.tracker import V2Tracker
    from drivesense.v2.value_mining import MINING_PROTOCOL, ValueReplayMiner, read_crop_value_records, train_crop_value

    calls = []
    image = np.full((42, 52, 3), 18, dtype=np.uint8)
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=1),
                        options=V2Options(capture_training=True, trace=True))

    def encode(rgb, boxes):
        assert not rgb.flags.writeable
        assert len(boxes) == 1
        calls.append(float(boxes[0, 0]))
        return np.array([[1., 1. + boxes[0, 0]]], dtype=np.float32)

    miner = ValueReplayMiner(tracker, encode, interventions_per_frame=2)
    observed = [Detection((1, 1, 15, 19), .95, 0)]
    first, rows = miner.step("clip1", 0, 0.0, image, observed, [("clip1", "authentic")], ["matched"])
    assert first["action"]["encoded_crops"] == (0,) and rows == ()
    second, rows = miner.step("clip1", 1, .2, image, observed, [("clip1", "authentic")], ["matched"])
    assert second["action"]["encoded_crops"] == () and len(rows) == 1
    assert rows[0].delta == 0 and rows[0].opportunities == 1
    assert tracker.last_action.encoded_crops == ()
    assert tracker._tracks[1].hits == 2 and tracker._next_id == 2 and tracker.metrics.frames == 2
    assert len(calls) == 2

    model_path = tmp_path / "value-model.json"
    rows_path = tmp_path / "value-data.jsonl"
    policy = tmp_path / "policy.json"
    policy.write_text(json_line({"version": 1, "train": ["clip1"], "development": ["clip2"], "final": ["clip3"]}),
                      encoding="utf-8")
    manifest = {"protocol": MINING_PROTOCOL, "kind": "manifest", "role": "train",
                "split_policy_sha256": digest_file(policy)["sha256"], "detection_cache_sha256": INPUT,
                "value_signature": MODEL, "input_contract": {"identity": "synthetic-test-only"}}
    items = [
        manifest, first, second, {"kind": "sample", **rows[0].to_dict()},
        {"kind": "complete", "statistics": dict(miner.stat), "sequences": ["clip1"]},
    ]
    # Old ledgers predate both the explicit road priority and the rollout fields.
    for item in (first, second, items[3]):
        for candidate in item.get("crop_candidates", item.get("candidates", ())):
            candidate.pop("road_priority")
        item.pop("future_delta", None)
        item.pop("future_opportunities", None)
    rows_path.write_text("\n".join(json_line(item) for item in items) + "\n", encoding="utf-8")
    loaded, _, _ = read_crop_value_records(rows_path, policy)
    assert loaded == list(rows)
    fit = train_crop_value(SimpleNamespace(input=rows_path, output=model_path, policy=policy, ridge=1.0))
    learned = CropValueModel.from_dict(json.loads(model_path.read_text(encoding="utf-8")))
    assert fit["training_rows"] == 1 and learned.provenance["training_sequences"] == ["clip1"]
    assert learned.provenance["dataset_sha256"] == digest_file(rows_path)["sha256"]
    with pytest.raises(ValueError, match="provenance"):
        read_crop_value_records(rows_path, policy, role="development")
    with pytest.raises(ValueError, match="Unknown|incomplete"):
        rows_path.write_text("\n".join(json_line(item) for item in items[:-1]) + "\n", encoding="utf-8")
        read_crop_value_records(rows_path, policy)


def test_matched_random_count_and_fallback_preserve_protection_and_priority():
    candidates = (CropCandidate(0, 0), CropCandidate(1, 1), CropCandidate(2, 2, protected=True))
    profile = CostProfile.calibrate(
        [measured(index, 0, 0, index + 1, 0, 0, 0) for index in (1, 2, 3)], COST, kind="synthetic",
    )
    context = {
        "hard_limit": 3, "remaining_ms": 2, "cost": profile, "allow_synthetic": True,
        "expected_cost_signature": COST, "expected_model_signature": MODEL, "fallback": lambda count: (2,)[:count],
    }
    fallback = plan_crops(candidates, policy="value", **context)
    assert fallback.requested == (2,) and fallback.reason == "fallback_unverified_value"
    random = plan_crops(candidates, policy="random", random_count=1, **{**context, "remaining_ms": 10})
    assert random.requested == (2,) and random.reason == "random"
