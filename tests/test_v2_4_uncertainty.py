from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.tracking.geometry_recovery import MAX_CENTER_ENVELOPE, center_radius


B0 = TrackerConfig(association="iou")
B1 = replace(B0, geometry_recovery=True)
B2 = replace(B1, uncertainty_aware_geometry_recovery=True)


def detection(x=0, cls=0):
    return Detection((x, 0, x + 20, 25), .95, cls)


def run(config, cases):
    tracker = AdaptiveTracker(config)
    history = []
    for time, values in cases:
        tracks = tracker.update(values, time)
        history.append(([track.track_id for track in tracks], tracker.last_geometry_recovery))
    return history


def test_uncertainty_gate_rejects_broad_history_despite_smaller_innovation():
    broad = [(0, [detection()]), (.2, []), (.8, [detection(11)])]
    stable = [(0, [detection()]), (.2, [detection()]), (.4, [detection()]), (.6, []), (.8, [detection(11)])]
    assert run(B1, broad)[-1][0] == [1]
    got_broad, got_stable = run(B2, broad)[-1], run(B2, stable)[-1]
    assert got_broad[0] == [2] and got_broad[1][0]["reason"] == "center_uncertainty"
    assert got_stable[0] == [1] and got_stable[1][0]["committed"]
    assert got_broad[1][0]["innovation_squared"] < got_stable[1][0]["innovation_squared"]
    assert got_broad[1][0]["center_envelope"] > MAX_CENTER_ENVELOPE > got_stable[1][0]["center_envelope"]


@pytest.mark.parametrize("mutation", ["nonfinite", "zero_axis", "negative_axis", "asymmetric"])
def test_invalid_covariance_is_refused(mutation):
    covariance = np.eye(8)
    assert center_radius(covariance, 20., 25.) > 0
    if mutation == "nonfinite":
        covariance[7, 7] = np.nan
    elif mutation == "zero_axis":
        covariance[0, 0] = 0
    elif mutation == "negative_axis":
        covariance[4, 4] = -1
    else:
        covariance[0, 1] = 2
    assert center_radius(covariance, 20., 25.) is None


def test_recovery_does_not_relax_competition_or_resurrect_expired_tracks():
    prefix = [(0, [detection(), detection(22)]), (.2, [])]
    competitive = prefix + [(.8, [detection(11)])]
    assert run(B2, competitive)[-1][0] == [3]
    assert {row["reason"] for row in run(B2, competitive)[-1][1]} == {"competition"}
    expired = [(0, [detection()]), (.2, []), (2., [detection(11)])]
    assert run(B2, expired)[-1] == ([2], [])
    ordinary = [(0, [detection()]), (.2, [detection(2)])]
    assert run(B0, ordinary) == run(B1, ordinary) == run(B2, ordinary)


def test_off_switch_and_causal_prefix():
    common = [(0, [detection()]), (.2, []), (.8, [detection(11)])]
    assert run(replace(B2, uncertainty_aware_geometry_recovery=False), common) == run(B1, common)
    assert run(B2, common + [(1., [detection(12)])])[:len(common)] == run(B2, common)
    assert run(B2, common + [(1., [detection(80, 2)])])[:len(common)] == run(B2, common)
    with pytest.raises(ValueError, match="requires the B1"):
        replace(B0, uncertainty_aware_geometry_recovery=True)


def test_formal_candidate_matrix_is_single_factor():
    from scripts.phase0b.audit_matrix_and_cli import audit_strict_ab_pairs

    root = Path(__file__).resolve().parents[1]
    baseline = (root / "research_handoff/v2_1_phase0b_20261204/metrics/arms/e02-no-appearance-iou"
                / "e02-no-appearance-iou.config.json")
    matrix = root / "review/v2_4_incremental_motion/V2_4_CONDITIONAL_EXPERIMENT_MATRIX.json"
    result = audit_strict_ab_pairs(matrix, baseline)
    assert result["passed"]
    assert [pair["actual_diff_keys"] for pair in result["pairs"]] == [
        ["tracker.geometry_recovery"], ["tracker.uncertainty_aware_geometry_recovery"]]
