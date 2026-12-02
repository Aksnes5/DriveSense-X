from copy import deepcopy
import json

import pytest

from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.v2.road_wait_effect import Endpoint, PairCounts, SequenceCounts, _estimate, audit_road_wait_effect
from drivesense.v2.road_wait_lab import export_wait_effect, run_wait_identity_lab
from drivesense.v2.road_wait_witness import json_object


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    directory = tmp_path_factory.mktemp("wait-effect")
    export_wait_effect(run_wait_identity_lab(), directory)
    return tuple(directory / path for path in ("wait-effect-plan.json", "wait-effect-input.json", "wait-effect-input.jsonl"))


def _audit(paths, output=None, *, markdown=None):
    plan, report, witness = paths
    return audit_road_wait_effect(plan, digest_file(plan)["sha256"], report, witness, output, markdown=markdown)


def test_wait_effect_demo_exposes_cancellation_and_missing_rider_support(evidence, tmp_path):
    report, note = tmp_path / "sequence-effect.json", tmp_path / "sequence-effect.md"
    effect = _audit(evidence, report, markdown=note)
    assert effect == read_json(report) == _audit(evidence)
    assert effect["evidence_status"] == "SYNTHETIC_CONTRACT_ONLY"
    primary, (pedestrian, rider) = effect["primary"], effect["diagnostics"]
    assert primary["contributing_sequences"] == primary["discordant_sequences"] == 2
    assert primary["identity"]["pairs"] == 2 and primary["identity"]["gained"] == primary["identity"]["lost"] == 1
    assert primary["status"] == "sequence_sensitive" and primary["sequence_balanced_difference_pp"] == 0
    assert primary["omission_changes_direction"]
    assert {row["sequence_balanced_difference_pp"] for row in primary["leave_one_sequence_out"]} == {-100, 100}
    assert primary["paired_sequence_bootstrap_95_pp"] == {"pooled": [-100, 100], "sequence_balanced": [-100, 100]}
    assert primary["identity_transitions"] == {"confirmed_new_id->same_id": 1, "same_id->confirmed_new_id": 1}
    by_crop = primary["by_origin_crop_transition"]
    assert by_crop["gained_crop"]["gained"] == 1 and by_crop["lost_crop"]["lost"] == 1
    assert sum(row["pairs"] for row in by_crop.values()) == primary["identity"]["pairs"]
    assert pedestrian["identity"]["pairs"] == 6
    assert pedestrian["by_sequence"]["new-overlap"]["identity"]["lost_in_both"] == 2
    assert rider["status"] == "insufficient_support" and rider["identity"]["difference_pp"] is None
    assert rider["paired_sequence_bootstrap_95_pp"] is None
    assert rider["origins"]["no_trusted_pair_in_stratum"] > 0
    assert all(row["origins"]["all"] == sum(value for key, value in row["origins"].items() if key != "all")
               for row in (primary, pedestrian, rider))
    assert "SYNTHETIC_CONTRACT_ONLY" in note.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="fresh"):
        _audit(evidence, report)


def _estimate_pairs(rows):
    endpoint = Endpoint(2, "pedestrian", "all", min_pairs=2, min_sequences=2, min_discordant=1)
    return _estimate(endpoint, {str(index): SequenceCounts(pairs=row) for index, row in enumerate(rows)},
                     {"seed": 19, "replicates": 2000})


@pytest.mark.parametrize("rows,status", [
    ([PairCounts(3, 1, 0, 0)] * 4, "positive_direction"),
    ([PairCounts(3, 0, 1, 0)] * 4, "negative_direction"),
    ([PairCounts(4, 0, 0, 1)] * 4, "insufficient_support"),
    ([PairCounts(2, 2, 0, 0)] * 3 + [PairCounts(2, 0, 2, 0)] * 2, "sequence_sensitive"),
    ([PairCounts(2, 2, 0, 0)] * 4 + [PairCounts(2, 0, 2, 0)] * 2, "unresolved_direction"),
])
def test_direction_depends_on_paired_support_intervals_and_sequence_stability(rows, status):
    result = _estimate_pairs(rows)
    assert result["status"] == status
    if status == "insufficient_support":
        assert result["support_shortfalls"] == ["discordant_pairs"] and result["identity"]["difference_pp"] == 0
    if status == "unresolved_direction":
        low, high = result["paired_sequence_bootstrap_95_pp"]["sequence_balanced"]
        assert low <= 0 < high and not result["omission_changes_direction"]


def test_long_video_cannot_hide_a_reversal_under_sequence_equal_weight():
    result = _estimate_pairs([PairCounts(74, 6, 0, 0), *([PairCounts(1, 0, 1, 0)] * 3)])
    assert result["status"] == "weighting_sensitive"
    assert result["identity"]["difference_pp"] == pytest.approx(300 / 86)
    assert result["sequence_balanced_difference_pp"] == pytest.approx(-35.625)
    assert result["max_sequence_share_of_absolute_net"] == pytest.approx(6 / 9)


def test_disagreement_between_point_and_resampled_direction_keeps_direction_unresolved(monkeypatch):
    monkeypatch.setattr("drivesense.v2.road_wait_effect._bootstrap",
                        lambda *_args, **_kwargs: {"pooled": [-2., -1.], "sequence_balanced": [-3., -2.]})
    result = _estimate_pairs([PairCounts(3, 1, 0, 0)] * 4)
    assert result["sequence_balanced_difference_pp"] == 25.
    assert result["status"] == "unresolved_direction"


@pytest.mark.parametrize("mutation,message", [
    ("disabled_effect", "exposure disagrees"),
    ("wrong_work", "equal-work flag disagrees"),
    ("forged_outcome", "identity attribution disagrees"),
    ("gap_status", "identity attribution disagrees"),
    ("wrong_budget", "frame identity, budget or offset"),
    ("mismatched_shared_input", "matching shared native input"),
    ("missing_origin", "censoring disagrees"),
    ("truncated", "incomplete"),
    ("footer_total", "aggregate counts disagree"),
    ("published_total", "aggregate counts disagree"),
    ("append_after_completion", "after road wait witness completion"),
    ("manifest", "manifest differ"),
])
def test_witness_fails_closed_even_if_malformed_bytes_are_rehashed(evidence, tmp_path, mutation, message):
    plan, report, witness = evidence
    rows = [json.loads(line) for line in witness.read_text(encoding="utf-8").splitlines()]
    receipt = read_json(report)
    origin = next(row for row in rows if row.get("sequence") == "returning-waited-walker" and row["frame_index"] == 2)
    step = origin["steps"][2]
    pair = next(item for item in step["identity_pairs"] if item["previous_shared_input_without_trusted_detection"])
    if mutation == "disabled_effect":
        origin["current_effective_input_changed"] = False
    elif mutation == "wrong_work":
        step["equal_work_so_far"] = False
    elif mutation == "forged_outcome":
        pair["static"] = "same_id"
    elif mutation == "gap_status":
        pair["previous_shared_input_without_trusted_detection"] = False
    elif mutation == "wrong_budget":
        step["crop_budget"]["dispatch_ms"] = 2.
    elif mutation == "mismatched_shared_input":
        step["detector_input_sha256"] = "d" * 64
    elif mutation == "missing_origin":
        rows.remove(next(row for row in rows if row.get("sequence") == origin["sequence"] and row.get("frame_index") == 3))
    elif mutation == "truncated":
        rows.pop()
    elif mutation == "footer_total":
        rows[-1]["origins"]["all"] += 1
    elif mutation == "published_total":
        receipt["by_sequence"][origin["sequence"]]["origins"]["all"] += 1
    elif mutation == "append_after_completion":
        rows.append(origin)
    else:
        rows[0]["common_continuation_policy"] = "bounded-wait"
    damaged, bound_report, output = tmp_path / "witness.jsonl", tmp_path / "report.json", tmp_path / "no-result.json"
    damaged.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    receipt["frame_witness_sha256"] = digest_file(damaged)["sha256"]
    write_json(bound_report, receipt)
    with pytest.raises(ValueError, match=message):
        _audit((plan, bound_report, damaged), output)
    assert not output.exists()


def test_plan_and_raw_witness_bytes_are_fixed_independently(evidence, tmp_path):
    plan, report, witness = evidence
    wrong = tmp_path / "substituted.jsonl"
    wrong.write_bytes(witness.read_bytes().replace(b'"kind": "manifest"', b'"kind" : "manifest"', 1))
    with pytest.raises(ValueError, match="witness bytes differ"):
        _audit((plan, report, wrong))
    other = tmp_path / "different-plan.json"
    raw = read_json(plan)
    raw["comparison"]["minimum_iou"] = .6
    write_json(other, raw)
    with pytest.raises(ValueError, match="registered road wait effect plan SHA-256"):
        audit_road_wait_effect(other, digest_file(plan)["sha256"], report, witness)
    with pytest.raises(ValueError, match="registered replay contract"):
        _audit((other, report, witness))
    raw["scope"]["role"] = "final"
    write_json(other, raw)
    with pytest.raises(ValueError, match="development sequence scope"):
        _audit((other, report, witness))


def test_unequal_work_and_censoring_use_distinct_origin_denominators():
    origin = run_wait_identity_lab()["cases"]["returning-waited-walker"]["origins"][2]
    endpoint = Endpoint(2, "pedestrian", "all", 2, 2, 1)
    counts = SequenceCounts()
    for reason in ("native_gap", "sequence_tail"):
        counts.record({**origin, "steps": origin["steps"][:2], "native_window_boundary": reason}, endpoint)
    different = deepcopy(origin)
    different["steps"][2]["equal_work_so_far"] = False
    counts.record(different, endpoint)
    counts.record(origin, endpoint)
    statuses = counts.report()["origins"]
    assert statuses["all"] == 4
    assert [statuses[key] for key in ("native_gap", "sequence_tail", "unequal_crop_history", "contributing")] == [1] * 4


@pytest.mark.parametrize("malformed", [b'{"a": 1, "a": 2}', b'{"a": NaN}', b'{"a": 1e400}'])
def test_nonfinite_or_ambiguous_json_is_inadmissible(malformed):
    with pytest.raises(ValueError, match="duplicate JSON keys|nonfinite number"):
        json_object(malformed)
