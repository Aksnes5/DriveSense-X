"""Preregistered paired bounds and sequence omissions on native road-service ledgers."""

from copy import deepcopy

import pytest

from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.v2.road_sensitivity import AUDIT_PROTOCOL, PLAN_PROTOCOL, _Endpoint, _audit_cell, audit_road_sensitivity, main

from test_v2_road_service_curve import reports  # noqa: F401


MARKED = "reappeared_after_annotated_occlusion"
FIRST = "first_visible_annotated"
POLICY_SHA = "d" * 64


def endpoint(*, cohort=MARKED, stratum="all", metric="unique_confirmation", horizon=100, margin=0, minimum=1, sequences=1):
    return {"cohort": cohort, "stratum": stratum, "metric": metric, "horizon": horizon, "max_loss_pp": margin,
            "min_informative_episodes": minimum, "min_sequences": sequences}


def registration(path, *, unit="service_ms", primary=None, grid=None, policy=POLICY_SHA):
    plan = {"protocol": PLAN_PROTOCOL, "scope": {"role": "development", "split_policy_sha256": policy},
            "unit": unit, "primary": endpoint() if primary is None else primary,
            "sensitivity": [endpoint(metric="same_id_recovery", horizon=500)] if grid is None else grid}
    write_json(path, plan)
    return path, digest_file(path)["sha256"]


def test_real_episode_ledgers_keep_primary_and_diagnostic_grid_separate(reports, tmp_path):
    ledgers = reports()
    grid = [endpoint(metric="same_id_recovery", horizon=500), endpoint(cohort=FIRST, stratum="class:rider"),
            endpoint(stratum="legitimate_but_empty")]
    plan, digest = registration(tmp_path / "plan.json", grid=grid)
    report = audit_road_sensitivity(plan, digest, *ledgers)
    assert report["protocol"] == AUDIT_PROTOCOL and report["plan_sha256"] == digest
    assert report["primary"]["stable_under_omission"] is True
    primary = report["primary"]["pooled"]
    assert primary["episode_starts"] == primary["joint_definite_supported_episodes"] == 2
    assert primary["verified_difference_pp"] == 50.
    assert primary["identification_bounds_pp"] == {"lower": 50., "upper": 50.}
    identity, rider, empty = report["sensitivity"]
    assert identity["pooled"]["verified_difference_pp"] == 0.
    assert identity["pooled"]["identification_bounds_pp"] == {"lower": -50., "upper": 0.}
    assert identity["pooled"]["decision"] == "unresolved_under_bounds"
    omissions = {point["omitted_sequence"]: point for point in identity["leave_one_sequence_out"]}
    assert omissions["clip1"]["decision"] == "insufficient_evidence"
    assert omissions["clip2"]["decision"] == "noninferior_under_bounds"
    assert identity["pooled"]["candidate"]["statuses"] == {"no_prior_id": 1, "verified": 1}
    assert rider["pooled"]["episode_starts"] == 1 and rider["pooled"]["detector_supported_episode_starts"] == 0
    assert rider["pooled"]["decision"] == "insufficient_evidence"
    assert empty["pooled"]["episode_starts"] == 0 and empty["pooled"]["identification_bounds_pp"] is None
    assert report["stability"] == {"primary_pooled_decision": "noninferior_under_bounds",
                                   "primary_stable_under_omission": True, "sensitivity_cells_stable_under_omission": 0,
                                   "sensitivity_cells_declared": 3, "all_declared_cells_support_noninferiority": False}


def test_pooled_conclusion_can_fail_when_high_leverage_sequence_is_omitted():
    def episode(sequence, hit=False):
        return {"sequence": sequence, "supported_category": True, "start_frame": 1, "last_visible_frame": 1,
                "followup_service_ms": 100, "close_reason": "sequence_end", "prior_track_id": None,
                "first_ambiguous": {}, "first_verified": {"unique_confirmation": {"frames": 0, "service_ms": 20}}
                if hit else {}}

    favorable = episode("helps"), episode("helps", True)
    unfavorable = episode("hurts", True), episode("hurts")
    result = _audit_cell([favorable, favorable, unfavorable], _Endpoint.read(endpoint(), "service_ms"),
                         None, "service_ms", 200, 100)
    assert result["pooled"]["decision"] == "noninferior_under_bounds"
    assert result["pooled"]["verified_difference_pp"] == pytest.approx(100 / 3)
    assert result["by_sequence"]["helps"]["episode_starts"] == 2
    assert not result["stable_under_omission"]
    worst = result["leave_one_sequence_out"][0]
    assert worst["omitted_sequence"] == "helps" and worst["decision"] == "material_loss_under_bounds"
    assert worst["identification_bounds_pp"] == {"lower": -100., "upper": -100.}


def test_support_gates_apply_to_each_reduced_population(reports, tmp_path):
    plan, digest = registration(tmp_path / "plan.json", primary=endpoint(minimum=2, sequences=2))
    result = audit_road_sensitivity(plan, digest, *reports())
    assert result["primary"]["pooled"]["decision"] == "noninferior_under_bounds"
    assert [row["decision"] for row in result["primary"]["leave_one_sequence_out"]] == ["insufficient_evidence"] * 2
    assert not result["primary"]["stable_under_omission"]


def test_registered_scope_and_digest_fail_closed(reports, tmp_path):
    paths = reports()
    plan, digest = registration(tmp_path / "plan.json")
    changed = read_json(plan)
    changed["primary"]["max_loss_pp"] = 10
    write_json(plan, changed)
    with pytest.raises(ValueError, match="differs from the registered SHA-256"):
        audit_road_sensitivity(plan, digest, *paths)
    plan, digest = registration(plan, policy="b" * 64)
    with pytest.raises(ValueError, match="registered sequence scope"):
        audit_road_sensitivity(plan, digest, *paths)


@pytest.mark.parametrize(("variant", "error"), [
    ({"horizon": 1.1}, "integral for frames"), ({"horizon": True}, "nonnegative"),
    ({"horizon": 10**400}, "nonnegative"),
    ({"min_sequences": 0}, "positive minimum"), ({"max_loss_pp": 101}, "between zero and 100"),
    ({"cohort": FIRST, "metric": "same_id_recovery"}, "available for its declared road cohort"),
])
def test_invalid_declared_endpoints_are_rejected(variant, error):
    with pytest.raises(ValueError, match=error):
        _Endpoint.read({**endpoint(), **variant}, "frames")


def test_duplicate_grid_cell_cannot_change_the_threshold_post_hoc(reports, tmp_path):
    plan, digest = registration(tmp_path / "plan.json", grid=[endpoint(margin=20)])
    with pytest.raises(ValueError, match="exactly once"):
        audit_road_sensitivity(plan, digest, *reports())


def test_digest_pinned_plan_cannot_hide_duplicate_json_members(reports, tmp_path):
    plan, _ = registration(tmp_path / "plan.json")
    raw = plan.read_text(encoding="utf-8").replace('"max_loss_pp": 0', '"max_loss_pp": 0, "max_loss_pp": 1', 1)
    plan.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON keys"):
        audit_road_sensitivity(plan, digest_file(plan)["sha256"], *reports())


def test_offline_evidence_only_supports_native_frame_analysis(reports, tmp_path, capsys):
    baseline, candidate, paired = reports("offline")
    plan, digest = registration(tmp_path / "plan.json")
    with pytest.raises(ValueError, match="matched paced replay"):
        audit_road_sensitivity(plan, digest, baseline, candidate, paired)
    plan, digest = registration(plan, unit="frames", primary=endpoint(horizon=0), grid=[endpoint(horizon=2)])
    output = tmp_path / "audit.json"
    argv = ["--plan", str(plan), "--plan-sha256", digest, "--baseline", str(baseline), "--candidate", str(candidate),
            "--paired-report", str(paired), "--output", str(output)]
    main(argv)
    result = read_json(output)
    assert result["unit"] == "frames" and result["configured_frame_deadline_ms"] is None
    assert AUDIT_PROTOCOL in capsys.readouterr().out
    with pytest.raises(SystemExit, match="2"):
        main(argv)
    assert read_json(output) == result


def test_tampered_ledger_disagrees_with_published_hits(reports, tmp_path):
    baseline, candidate, paired = reports()
    original = read_json(candidate)
    changed = deepcopy(original)
    episode = next(item for item in changed["episodes"] if item["sequence"] == "clip1")
    episode["first_verified"].clear()
    write_json(candidate, changed)
    plan, digest = registration(tmp_path / "plan.json")
    with pytest.raises(ValueError, match="hits disagree"):
        audit_road_sensitivity(plan, digest, baseline, candidate, paired)
