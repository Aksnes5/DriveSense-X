"""Keep recorded BDD metrics separate from downstream synthetic scenarios."""
import json
from pathlib import Path

import pytest
from drivesense.analytics import bdd_real_evidence_pipeline as audit


def flow(**overrides):
    args = dict(overall_recall=.6, high_conf_recall=.6, vehicle_recall=.6, human_recall=.6,
                small_object_recall=.6, full_p95_ms=40, selective_p95_ms=20, no_app_p95_ms=5)
    return audit.propagate_bdd_perception_to_corridor_flow(**{**args, **overrides})


def test_same_recall_uses_identical_random_draws():
    out = flow()
    assert out["low_conf_density_error_reduction_pp"] == 0
    scenarios = out["recall_bias_propagation"]
    assert scenarios["vehicle_class_yolo11n"] == scenarios["human_vru_yolo11n"]


def test_zero_recall_and_zero_latency_are_valid():
    out = flow(overall_recall=0., selective_p95_ms=0.)
    missed = out["recall_bias_propagation"]["low_conf_cascade_overall"]
    assert missed["recall_used"] == missed["observed_density_vpkm"] == 0
    assert out["latency_braking_margin_50kmh"]["selective_p95_ms"] == 0.


@pytest.mark.parametrize("bad", [dict(overall_recall=-.05), dict(human_recall=1.05),
                                 dict(small_object_recall=float("nan")), dict(full_p95_ms=-5.)])
def test_invalid_measurements_are_not_clipped(bad):
    with pytest.raises(ValueError):
        flow(**bad)


def test_missing_telemetry_is_not_imputed(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    real = audit._enrich_arm_with_runtime
    def no_latency(arm, handoff):
        return dict(real(arm, handoff), p95_ms=None)
    monkeypatch.setattr(audit, "_enrich_arm_with_runtime", no_latency)
    report = audit.run_bdd_real_evidence_audit(root)
    assert report["corridor_flow_propagation"]["latency_braking_margin_50kmh"] is None
    assert report["key_findings"]["full_heuristic_p95_ms"] is None
    json.dumps(report, allow_nan=False)


def test_dominance_requires_at_least_equal_quality():
    out = audit.run_bdd_real_evidence_audit(Path(__file__).resolve().parents[1])
    findings = out["key_findings"]
    historical = next(a for a in out["arms_28"] if a["arm"] == "e02-historical-value")
    assert findings["selective_ambiguity_crops"] < historical["encoded_crops"]
    assert findings["selective_ambiguity_human_hota"] < historical["HUMAN_HOTA"]
    assert not findings["historical_value_dominated_by_ambiguity"]


@pytest.mark.parametrize("bad", [dict(pos_weight=0), dict(pos_weight=float("inf")),
                                 dict(match_threshold=-1), dict(match_threshold=1)])
def test_prior_correction_needs_finite_odds(bad):
    with pytest.raises(ValueError):
        audit.compute_prior_shift_curve(**bad)
