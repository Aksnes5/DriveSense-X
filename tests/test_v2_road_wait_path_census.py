"""Exercise the full path census, its denominators, and read-only checks."""

from hashlib import sha256
import json

import pytest

from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.v2.road_wait_effect import audit_road_wait_effect, main
from drivesense.v2.road_wait_lab import export_annotation_wait_lab, export_transient_wait_lab, export_wait_effect, run_wait_identity_lab
from drivesense.v2.road_wait_path import _Step
from drivesense.v2.road_wait_path_census import PROTOCOL, _IdentityRecurrence, _difference_order


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "annotated"
    effect = export_annotation_wait_lab(root)
    plan = root / "wait-effect-plan.json"
    return root, effect, (plan, digest_file(plan)["sha256"], root / "wait-effect-input.json", root / "wait-effect-input.jsonl")


def test_census_covers_full_reappearance_overlap_and_rider_populations(bundle):
    root, effect, (_, plan_sha, source, witness) = bundle
    for path, index in (("path-audit", 0), ("overlap-path-audit", 3), ("rider-path-audit", 5)):
        census = read_json(root / path / "path-audit.json")
        aggregate = (effect["primary"], *effect["diagnostics"])[index]
        assert census["protocol"] == PROTOCOL and census["endpoint_index"] == index
        assert census["evidence_status"] == "SYNTHETIC_CONTRACT_ONLY"
        assert census["server_validation"] == "SERVER_VALIDATION_PENDING"
        assert census["endpoint"] == aggregate["endpoint"] and census["origins"] == aggregate["origins"]
        assert census["annotation_support"] == aggregate["annotation_support"]
        assert census["bindings"] == {
            "plan_sha256": plan_sha, "intervention_report_sha256": digest_file(source)["sha256"],
            "frame_witness_sha256": digest_file(witness)["sha256"],
            "effect_report_content_sha256": sha256(json_line(effect).encode("utf-8")).hexdigest(),
            "plan_bound_before_replay": False, "cache_proposal_supervision_reverified": False,
        }
        assert census["overall"]["pairs"] == aggregate["identity"]["pairs"]
        assert census["overall"]["sequences"] == aggregate["contributing_sequences"]
        assert sum(item["pairs"] for item in census["by_sequence"].values()) == census["overall"]["pairs"]
        assert census["terminal_transitions"] == aggregate["identity_transitions"]
        for factor in ("by_origin_crop", "by_prefix_input", "by_first_difference_order"):
            assert sum(item["pairs"] for item in census[factor].values()) == census["overall"]["pairs"]

    returning = read_json(root / "path-audit" / "path-audit.json")
    assert returning["by_prefix_input"]["visibility_gap"]["pairs"] == 2
    assert returning["by_first_difference_order"]["crop_first"]["pairs"] == 2
    assert returning["first_crop_difference_offsets"] == {"0": 2, "1": 0, "2": 0, "not_observed": 0}
    assert returning["first_same_id_difference_offsets"] == {"0": 0, "1": 0, "2": 2, "not_observed": 0}
    assert returning["identity_recurrence"] == {
        "distinct_sequence_identities": 2, "repeated_sequence_identities": 0, "opposite_direction_identities": 0,
        "max_windows_per_identity": 1, "windows_per_identity": {"1": 2},
    }
    for arm in returning["arms"].values():
        assert arm["trajectories"]["preserved_after_first"] == arm["trajectories"]["confirmed_then_lost"] == 1
        assert arm["unobserved_after_first_same_id"] == 2
        assert arm["terminal_states"]["confirmed_new_id"] == arm["terminal_states"]["same_id"] == 1

    overlap = read_json(root / "overlap-path-audit" / "path-audit.json")
    assert overlap["by_prefix_input"]["all_trusted"]["pairs"] == 2
    assert overlap["by_first_difference_order"]["crop_only_observed"]["pairs"] == 2
    assert overlap["terminal_transitions"] == {"confirmed_new_id->confirmed_new_id": 2}
    assert all(arm["trajectories"]["confirmed_then_lost"] == 2 for arm in overlap["arms"].values())
    rider = read_json(root / "rider-path-audit" / "path-audit.json")
    assert rider["annotation_support"]["observed_common"]["visible_gt_object_frames"] == 9
    assert rider["overall"]["pairs"] == rider["overall"]["sequences"] == 0
    assert "缺少可比较的身份配对" in (root / "rider-path-audit" / "path-audit.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(("crop", "identity", "order"), [
    (0, 2, "crop_first"), (0, 0, "same_offset"), (2, 0, "identity_first"),
    (0, None, "crop_only_observed"), (None, 0, "identity_only_observed"), (None, None, "neither_observed"),
])
def test_first_difference_order_including_offset_zero(crop, identity, order):
    assert _difference_order(crop, identity) == order


def test_identity_recurrence_counts_repeats_and_opposite_directions_within_video():
    recurrence = _IdentityRecurrence()
    for sequence, token, group in (
        ("first", "a", "gained_same_id"), ("first", "a", "lost_same_id"), ("first", "a", "gained_same_id"),
        ("first", "b", "lost_same_id_in_both"), ("second", "a", "kept_same_id_in_both"),
        ("second", "c", "lost_same_id"), ("second", "c", "lost_same_id_in_both"),
    ):
        recurrence.add(sequence, token, group)
    assert len(recurrence.active) == 2
    assert recurrence.report(7) == {
        "distinct_sequence_identities": 4, "repeated_sequence_identities": 2, "opposite_direction_identities": 1,
        "max_windows_per_identity": 3, "windows_per_identity": {"1": 2, "2": 1, "3": 1},
    }
    with pytest.raises(ValueError, match="verified path denominator"):
        recurrence.report(8)


def test_real_tracker_fixture_can_hide_a_confirmed_new_id_at_the_endpoint(tmp_path):
    root = tmp_path / "transient"
    effect = export_transient_wait_lab(root)
    census = read_json(root / "path-audit" / "path-audit.json")
    assert effect["primary"]["identity"]["kept_in_both"] == 2
    assert effect["primary"]["identity"]["discordant_pairs"] == 0
    assert census["first_same_id_difference_offsets"] == {"0": 0, "1": 0, "2": 1, "3": 0, "not_observed": 1}
    assert census["arms"]["static"]["trajectories"]["preserved_after_first"] == 2
    assert census["arms"]["bounded-wait"]["trajectories"]["confirmed_again_at_terminal"] == 1
    assert census["by_first_difference_order"]["crop_first"]["groups"]["kept_same_id_in_both"] == 1
    book = read_json(root / "casebook" / "casebook.json")
    cases = book["groups"]["kept_same_id_in_both"]["cases"]
    case, = [case for case in cases if case["observed_differences"]["first_same_predecessor_difference_offset"] == 2]
    assert [frame["frame_index"] for frame in case["frames"]] == [2, 3, 4, 5]
    assert case["frames"][1]["detector"]["state"] == "not_in_visible_population"
    divergent = case["frames"][2]["branch"]["arms"]["bounded-wait"]["tracker_outcome"]
    assert divergent == {"state": "confirmed", "assignment": "new", "track_id": 3}
    final = case["frames"][-1]["branch"]["arms"]
    assert all(arm["identity_endpoint"] == "same_id" and arm["tracker_outcome"]["track_id"] == 1 for arm in final.values())


def test_census_uses_registered_cohort_and_handles_endpoint_at_origin(bundle, tmp_path):
    root, _, (plan, _, source, witness) = bundle
    annotation_plan = read_json(plan)
    original = annotation_plan["primary"]
    changes = (
        ({"offset": 0, "annotation_slice": "all"}, "endpoint_only", 6),
        ({"cohort": "adjacent_trusted_input"}, "visibility_gap", 0),
        ({"cohort": "redetected_after_shared_input_gap"}, "visibility_gap", 2),
    )
    for index, (override, prefix, expected_pairs) in enumerate(changes):
        updated_plan, output = tmp_path / f"plan-{index}.json", tmp_path / f"path-{index}"
        write_json(updated_plan, annotation_plan | {"primary": original | override})
        result = audit_road_wait_effect(updated_plan, digest_file(updated_plan)["sha256"], source, witness,
                                        ground_truth=root / "labels", path_audit_dir=output)
        census = read_json(output / "path-audit.json")
        assert census["overall"]["pairs"] == result["primary"]["identity"]["pairs"] == expected_pairs
        assert census["by_prefix_input"][prefix]["pairs"] == expected_pairs
        if override.get("offset") == 0:
            for arm in census["arms"].values():
                assert arm["first_same_id_offsets"] == {"0": expected_pairs, "not_observed": 0}
                assert arm["trajectories"]["terminal_only"] == expected_pairs


def test_path_census_is_independent_of_case_selection(bundle, tmp_path):
    root, _, arguments = bundle
    output = tmp_path / "full-paths"
    audit_road_wait_effect(*arguments, ground_truth=root / "labels", casebook_dir=tmp_path / "unrelated-casebook",
                           case_endpoint=5, cases_per_group=8, path_audit_dir=output)
    for filename in ("path-audit.json", "path-audit.md"):
        assert (output / filename).read_bytes() == (root / "path-audit" / filename).read_bytes()


def test_batch_indexes_shared_origin_frames_only_once(bundle, tmp_path, monkeypatch):
    root, _, arguments = bundle
    indexed = []
    original = _Step.index

    def record_index(cls, source, branch):
        indexed.append(branch)
        return original(source, branch)

    monkeypatch.setattr(_Step, "index", classmethod(record_index))
    audit_road_wait_effect(*arguments, ground_truth=root / "labels", path_endpoint="all",
                           path_audit_dir=tmp_path / "batch")
    # Two returning-person windows need offsets 0..2. The overlap window uses 0..1.
    assert len(indexed) == len({id(branch) for branch in indexed}) == 8


def test_path_check_is_read_only_and_reports_the_selected_endpoint(bundle, monkeypatch, capsys):
    root, effect, (plan, plan_sha, source, witness) = bundle
    path = root / "rider-path-audit"
    files = {f.name: f.read_bytes() for f in path.iterdir()}
    monkeypatch.setattr("sys.argv", ["road_wait_effect", "--plan", str(plan), "--plan-sha256", plan_sha,
                                    "--report", str(source), "--frame-witness", str(witness), "--ground-truth",
                                    str(root / "labels"), "--check-path-audit-dir", str(path), "--path-endpoint", "5"])
    main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {"protocol": effect["protocol"], "output": None, "primary_status": effect["primary"]["status"],
                       "path_audit_status": "VERIFIED", "path_endpoint": 5, "path_endpoint_status": "insufficient_support"}
    assert {f.name: f.read_bytes() for f in path.iterdir()} == files


@pytest.mark.parametrize("filename", ["path-audit.json", "path-audit.md"])
def test_changed_path_artifact_rejects_verification_before_output(bundle, tmp_path, filename):
    root, _, arguments = bundle
    directory = root / "path-audit"
    target = directory / filename
    if filename.endswith(".json"):
        artifact = read_json(target)
        artifact["arms"]["bounded-wait"]["unobserved_after_first_same_id"] += 1
        write_json(target, artifact)
    else:
        target.write_bytes(target.read_bytes() + b"\nUnverified claim\n")
    aggregate, casebook = tmp_path / "effect.json", tmp_path / "book"
    with pytest.raises(ValueError, match=r"Path audit (JSON|Markdown) differs"):
        audit_road_wait_effect(*arguments, aggregate, ground_truth=root / "labels",
                               check_path_audit_dir=directory, casebook_dir=casebook)
    assert not aggregate.exists() and not casebook.exists()


def test_unannotated_and_conflicting_outputs_reject_path_audit(bundle, tmp_path):
    root, _, arguments = bundle
    path = tmp_path / "not-created"
    with pytest.raises(ValueError, match="disjoint"):
        audit_road_wait_effect(*arguments, ground_truth=root / "labels", path_audit_dir=path, casebook_dir=path / "casebook")
    with pytest.raises(ValueError, match="path audit directory when selecting an endpoint"):
        audit_road_wait_effect(*arguments, ground_truth=root / "labels", path_endpoint=1)
    with pytest.raises(ValueError, match="endpoint must be an index"):
        audit_road_wait_effect(*arguments, ground_truth=root / "labels", path_audit_dir=path, path_endpoint=True)

    legacy = tmp_path / "legacy"
    export_wait_effect(run_wait_identity_lab(), legacy)
    plan = legacy / "wait-effect-plan.json"
    with pytest.raises(ValueError, match="Path audits require a registered road wait annotation context"):
        audit_road_wait_effect(plan, digest_file(plan)["sha256"], legacy / "wait-effect-input.json",
                               legacy / "wait-effect-input.jsonl", path_audit_dir=path)
    assert not path.exists()
