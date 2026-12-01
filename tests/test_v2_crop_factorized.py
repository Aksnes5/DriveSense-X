"""Independent exhaustive checks for the existing value model's crop objective."""

from dataclasses import asdict
from itertools import permutations
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.core import ExperimentConfig, Frame
from drivesense.gates import validate_modules
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.crop_factorized import search_linear_crops
from drivesense.v2.integration import RuntimeV2
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import VALUE_FEATURES, CostProfile, CropCandidate, CropValueModel, plan_crops


SIGNATURE = "c" * 64


def _model(*, crowd=False):
    names = {"confidence": 1., "component_selected_ambiguity": 3.}
    if not crowd:
        names.update(ambiguity=.4, component_size=-.15, component_selected=-.55, selected=-.35,
                     remaining_ms=.07, history_quality=.11, misses=-.05)
    centers = tuple(0. if crowd else index / 11 for index in range(len(VALUE_FEATURES)))
    scales = tuple(1. if crowd else 1. + index / 7 for index in range(len(VALUE_FEATURES)))
    coefficients = tuple(names.get(name, 0.) * scale for name, scale in zip(VALUE_FEATURES, scales, strict=True))
    return CropValueModel(SIGNATURE, centers, scales, coefficients, 0. if crowd else 1., 1)


def _cost():
    return CostProfile(SIGNATURE, "synthetic", tuple((size, 2. * size) for size in range(1, 6)),
                       tuple((size, 1) for size in range(1, 6)))


def _options(model, **kwargs):
    return {"policy": "value", "hard_limit": 2, "remaining_ms": 5., "fallback": (), "model": model,
            "cost": _cost(), "expected_model_signature": SIGNATURE, "expected_cost_signature": SIGNATURE,
            "allow_synthetic": True, "optimizer": "factorized", **kwargs}


def _crowd():
    return [CropCandidate(index, index, confidence=.9 - index / 20) for index in range(10)] + [
        CropCandidate(index, 10, ambiguity=1., confidence=.1) for index in (10, 11)
    ]


def test_factorization_uses_joint_value_when_beam_prunes_both_seeds():
    candidates = _crowd()
    scorer = _model(crowd=True)
    reference = plan_crops(candidates, **_options(scorer, optimizer="beam", beam_width=8))
    result = plan_crops(candidates, **_options(scorer))
    assert reference.requested == (0, 1) and result.requested == (10, 11)
    assert result.search.optimal_for_model and result.search.completed_depth == 2
    assert result.search.expected_suffix_value == pytest.approx(3.2)
    assert result.search.model_queries == len(candidates)
    assert result == plan_crops(list(reversed(candidates)), **_options(scorer))


def test_factorization_rebuilds_reduced_dispatch_budget_with_same_road_prefix():
    candidates = [CropCandidate(12, 12, confidence=.05, road_priority="reobservation_candidate"), *_crowd()]
    options = _options(_model(crowd=True), hard_limit=3, remaining_ms=7., vru_reserve=1)
    result = plan_crops(candidates, **options)
    assert result.requested == (10, 11, 12)
    narrowed = plan_crops(candidates, **options, dispatch_clock=lambda: 4.)
    assert narrowed.requested == (0, 12)
    assert narrowed.estimated_ms == 4.
    assert {step.index: step.status for step in narrowed.trace} == {
        **{index: "search_not_selected" for index in range(1, 10)},
        0: "factorized_value", 10: "deadline_after_planning", 11: "deadline_after_planning", 12: "road_reserved",
    }
    reserve_only = plan_crops(candidates, **options, dispatch_clock=lambda: 2.)
    assert reserve_only.requested == (12,)


def test_factorized_linear_search_matches_exhaustive_with_different_prefix_and_global_counts():
    rng = Random(173)
    for _ in range(72):
        count = rng.randint(2, 7)
        candidates = [CropCandidate(index, rng.randrange(3)) for index in range(count)]
        prefix = {index: rng.randint(0, 2) for index in range(3)}
        terms = [(rng.randint(-5, 6), rng.randint(-4, 5)) for _ in candidates]
        shared = rng.randint(-2, 2)
        capacity = rng.randint(1, min(count, 5))
        actual = search_linear_crops(candidates, prefix, capacity, lambda item: terms[item.index], shared,
                                     expansion_limit=4096)
        assert actual.evidence.optimal_for_model

        def exhaustive_total(path):
            used = prefix.copy()
            total = 0
            for offset, candidate in enumerate(path, sum(prefix.values())):
                base, local = terms[candidate.index]
                total += base + local * used[candidate.component] + shared * offset
                used[candidate.component] += 1
            return total

        for size, witness in enumerate(actual.by_depth):
            exact = max(exhaustive_total(path) for path in permutations(candidates, size))
            assert witness.total == exact == exhaustive_total(tuple(candidates[index] for index in witness.indices))


def test_factorized_marginals_match_a_nontrivially_standardized_checkpoint():
    candidates = [CropCandidate(index, index % 3, ambiguity=(index + 1) / 8, confidence=(8 - index) / 10,
                                history_quality=.2, misses=index % 2) for index in range(7)]
    model = _model()
    result = plan_crops(candidates, **_options(model, hard_limit=4, remaining_ms=9.))

    def exact(indices):
        counts = [0] * 3
        gains = []
        for used, ordinal in enumerate(indices):
            item = candidates[ordinal]
            already = counts[item.component]
            gains.append(model.predict((item.ambiguity, 0., 0., item.history_quality, item.misses,
                                        0., item.confidence, 0., sum(other.component == item.component for other in candidates),
                                        already, used, already * item.ambiguity, 9., 1.)))
            counts[item.component] += 1
        return gains

    chosen = tuple(step.index for step in result.trace if step.status == "factorized_value")
    best = max(sum(exact(path)) for size in range(5) for path in permutations(range(len(candidates)), size))
    assert result.search.expected_suffix_value == pytest.approx(best)
    assert [step.value for step in result.trace if step.status == "factorized_value"] == pytest.approx(exact(chosen))


def test_partial_search_remains_feasible_and_incompatible_checkpoint_is_disclosed():
    candidates = _crowd()
    options = _options(_model(crowd=True))
    partial = plan_crops(candidates, **(options | {"expansion_limit": 12}))
    assert partial.requested == (0,)
    assert partial.search.status == "expansion_limit" and not partial.search.optimal_for_model
    assert partial.search.completed_depth == 1 and partial.search.expansions == 12
    timed = plan_crops(candidates, **options, dispatch_clock=lambda: 0.)
    assert timed.requested == () and timed.search.status == "planning_time_limit"
    assert timed.search.expansions == 0 and not timed.search.optimal_for_model
    fake = SimpleNamespace(signature=SIGNATURE, predict=lambda _: 1.)
    invalid = plan_crops(candidates, **_options(fake, fallback=(0,)))
    assert invalid.requested == (0,) and invalid.reason == "fallback_incompatible_value_form"


def test_factorized_experiment_requires_a_real_action():
    options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint="v.json", cost_profile="c.json")
    result = {"effective_modules": {"v2_crop_optimizer": options.crop_optimizer}, "v2_crop_actions": {}}
    expected = {"v2_crop_optimizer": "factorized", "v2_factorized_applied": True}
    with pytest.raises(ValueError, match="v2_factorized_applied"):
        validate_modules(expected, result)
    result["v2_crop_actions"]["factorized_value"] = 1
    validate_modules(expected, result)
    with pytest.raises(ValueError, match="requires the value policy"):
        V2Options(crop_policy="random", crop_optimizer="factorized")


def test_tracker_dispatch_logs_an_actual_certified_action_after_protected_births():
    options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint="v.json", cost_profile="c.json",
                        allow_synthetic_cost=True, trace=True)
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2), options=options,
                        value=_model(crowd=True), cost=_cost())
    tracker.value_provenance = None
    tracker.expected_value_signature = tracker.expected_cost_signature = SIGNATURE
    runtime = RuntimeV2(ExperimentConfig(v2=asdict(options)), tracker, None)
    image = np.zeros((55, 100, 3), dtype=np.uint8)
    boxes = [Detection((4, 5, 19, 21), .91, 0), Detection((70, 5, 84, 22), .85, 0)]

    def encode(_image, regions):
        return np.asarray([[1., 0.] if box[0] < 25 else [0., 1.] for box in regions], dtype=np.float32)

    traces = []
    for index in range(2):
        frame = Frame("intersection", index, f"{index:02d}.png", index / 5, image)
        tracker.update(boxes, frame.timestamp, frame.image, encode)
        row = {}
        runtime.record(frame, row)
        traces.append(row["v2_evidence"]["action"])
    assert traces[0]["crop_search"] is None
    assert traces[1]["crop_search"]["optimal_for_model"] is True
    assert traces[1]["encoded_crops"] == (0, 1)
    assert runtime.summary()["v2_factorized_search"] == {
        "without_optional_search": 1, "attempted": 1, "certified_for_model": 1, "certified_and_dispatched": 1,
    }
    expected = {"v2_crop_optimizer": "factorized", "v2_factorized_applied": True, "v2_factorized_certified": True}
    validate_modules(expected, {"effective_modules": runtime.modules(), **runtime.summary()})
