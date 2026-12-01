"""The road research demonstration must reproduce actual fixed interventions."""

import pytest

from drivesense.v2.road_lab import optimizer_study, render_markdown, run_lab


def test_synthetic_crossing_exposes_delayed_harm_and_gain():
    study = run_lab()
    results = {(scenario, row["frame"], row["detection"]): row
               for scenario, continuation in study["continuations"].items() for row in continuation["effects"]}
    harmful = results["delayed_harm", 1, 0]
    assert harmful["immediate"] == 0
    assert harmful["future"] == -1 and harmful["future_opportunities"] == 3
    helpful = results["recovery_gain", 3, 1]
    assert helpful["immediate"] == 1
    assert helpful["future"] == 1 and helpful["future_opportunities"] == 2
    assert study["continuations"]["delayed_harm"]["statistics"]["ambiguous_origin_identities"] == 6
    assert study == run_lab()
    assert "SERVER_VALIDATION_PENDING" in render_markdown(study)


def test_road_lab_shows_budget_shrink_reoptimization_on_the_same_model():
    arms = run_lab()["allocation"]
    assert arms["greedy"]["crops"] == [0, 1]
    assert arms["beam"]["crops"] == [1, 2]
    assert arms["beam"]["modeled_value"] == pytest.approx(2.)
    assert arms["beam_reduced_at_dispatch"]["crops"] == [0]


def test_optimizer_study_uses_complete_oracle_and_reports_work():
    study = optimizer_study(4, seed=17)
    assert study["regimes"]["additive"]["greedy"]["exact_optima"] == 4
    for arms in study["regimes"].values():
        assert len(arms) == 3 and all(0 <= arm["exact_optima"] <= 4 for arm in arms.values())
        assert 0 < arms["beam_width_8"]["max_expansions"] <= 4096
