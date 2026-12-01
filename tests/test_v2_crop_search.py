"""Verify bounded lookahead against controlled and exhaustive allocation cases."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.v2.crop_search import search_crops
from drivesense.v2.value import CostProfile, CropCandidate, plan_crops


IDENTITY = "a" * 64


def test_component_complementarity_and_dispatch_reoptimizing_smaller_plan():
    candidates = [CropCandidate(0, 0, confidence=.9), CropCandidate(1, 1, confidence=.6),
                  CropCandidate(2, 1, confidence=.5)]
    model = SimpleNamespace(signature=IDENTITY, predict=lambda f: f[6] + .9 * f[9])
    cost = CostProfile(IDENTITY, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))
    controls = dict(policy="value", hard_limit=2, remaining_ms=5., fallback=(), model=model, cost=cost,
                    expected_model_signature=IDENTITY, expected_cost_signature=IDENTITY, allow_synthetic=True)
    assert plan_crops(candidates, **controls).requested == (0, 1)
    searched = plan_crops(candidates, optimizer="beam", **controls)
    assert searched.requested == (1, 2)
    assert searched.search.expected_suffix_value == pytest.approx(2.0)
    assert {step.status for step in searched.trace} == {"hard_limit", "searched_value"}
    narrowed = plan_crops(candidates, optimizer="beam", dispatch_clock=lambda: 3., **controls)
    assert narrowed.requested == (0,)
    assert narrowed.search.expected_suffix_value == pytest.approx(.9)
    assert {step.index: step.status for step in narrowed.trace} == {
        0: "searched_value", 1: "deadline_after_planning", 2: "deadline_after_planning",
    }


def test_negative_prefix_is_only_sent_when_supported_by_the_whole_feasible_plan():
    candidates = [CropCandidate(0, 0, confidence=.4), CropCandidate(1, 0, confidence=.5)]
    model = SimpleNamespace(signature=IDENTITY, predict=lambda f: f[6] - .6 + 1. * f[9])
    cost = CostProfile(IDENTITY, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))
    controls = dict(policy="value", hard_limit=2, remaining_ms=5., fallback=(), model=model, cost=cost,
                    expected_model_signature=IDENTITY, expected_cost_signature=IDENTITY, allow_synthetic=True)
    assert plan_crops(candidates, **controls).requested == ()
    assert plan_crops(candidates, optimizer="beam", **controls).requested == (0, 1)
    clipped = plan_crops(candidates, optimizer="beam", dispatch_clock=lambda: 3., **controls)
    assert clipped.requested == () and clipped.reason == "deadline_after_planning"


def test_required_road_and_legacy_protection_prefix_survive_search():
    candidates = [CropCandidate(0, 0, confidence=.9), CropCandidate(1, 1, confidence=.6, protected=True),
                  CropCandidate(2, 1, confidence=.5, road_priority="reobservation_candidate")]
    model = SimpleNamespace(signature=IDENTITY, predict=lambda f: f[6])
    cost = CostProfile(IDENTITY, "synthetic", ((1, 2.), (2, 4.), (3, 5.)), ((1, 1), (2, 1), (3, 1)))
    result = plan_crops(candidates, optimizer="beam", policy="value", hard_limit=3, remaining_ms=10.,
                        dispatch_clock=lambda: 3., vru_reserve=1, fallback=(), model=model, cost=cost,
                        expected_model_signature=IDENTITY, expected_cost_signature=IDENTITY, allow_synthetic=True)
    assert result.requested == (2,)
    assert result.trace[0].status == "road_reserved"


def test_merge_by_selected_set_matches_small_exhaustive_oracle():
    rng = np.random.default_rng(27)
    candidates = [CropCandidate(index, index % 3) for index in range(6)]
    by_index = {item.index: item for item in candidates}
    for _ in range(15):
        cube = rng.integers(-4, 6, size=(6, 4, 5))

        def value(item, component, total):
            return cube[item.index, component, total]

        def objective(order):
            prior = []
            total = 0
            for index in order:
                candidate = by_index[index]
                total += value(candidate, 1 + prior.count(0) if candidate.component == 0
                               else prior.count(candidate.component), 1 + len(prior))
                prior.append(candidate.component)
            return total

        searched = search_crops(candidates, {0: 1}, 4, value, width=32, expansion_limit=4000)
        for cap in range(5):
            choices = [order for size in range(cap + 1) for order in permutations(by_index, size)]
            expected = min(choices, key=lambda order: (-objective(order), len(order), order))
            actual = searched.best_within(cap)
            assert actual.indices == expected and actual.total == objective(expected)


def test_search_work_is_bounded_and_bad_speculative_score_marks_failure():
    candidates = [CropCandidate(index, index % 2) for index in range(8)]
    capped = search_crops(candidates, {}, 5, lambda *_: 1, width=8, expansion_limit=9)
    assert capped.evidence.expansions == 9
    assert capped.evidence.status == "expansion_limit"
    assert set(capped.best_within(5).indices) <= set(range(8))
    expired = search_crops(candidates, {}, 5, lambda *_: 1, width=8, expansion_limit=9, has_time=lambda: False)
    assert expired.evidence.expansions == 0 and expired.best_within(5).indices == ()
    failed = search_crops(candidates, {}, 5, lambda *_: np.inf, width=8, expansion_limit=9)
    assert failed.evidence.status == "nonfinite_value" and not failed.by_depth
