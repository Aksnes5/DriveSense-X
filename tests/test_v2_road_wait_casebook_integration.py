"""Exercise the optional casebooks through the actual verified audit and lab."""

import json
from hashlib import sha256

import pytest

from drivesense.datasets.common import digest_file, json_line, read_json
from drivesense.v2.road_wait_effect import CASEBOOK_PROTOCOL, audit_road_wait_effect, main
from drivesense.v2.road_wait_lab import export_annotation_wait_lab, export_wait_effect, run_wait_identity_lab


@pytest.fixture
def annotated_bundle(tmp_path):
    directory = tmp_path / "annotated"
    effect = export_annotation_wait_lab(directory)
    plan = directory / "wait-effect-plan.json"
    return directory, effect, (plan, digest_file(plan)["sha256"], directory / "wait-effect-input.json",
                               directory / "wait-effect-input.jsonl")


def test_synthetic_casebooks_reconcile_actions_and_all_registered_denominators(annotated_bundle):
    directory, effect, (_, plan_sha256, source, witness) = annotated_bundle
    for name, index in (("casebook", 0), ("overlap-casebook", 3), ("rider-casebook", 5)):
        book = read_json(directory / name / "casebook.json")
        endpoint = (effect["primary"], *effect["diagnostics"])[index]
        assert book["protocol"] == CASEBOOK_PROTOCOL
        assert book["evidence_status"] == "SYNTHETIC_CONTRACT_ONLY"
        assert book["server_validation"] == "SERVER_VALIDATION_PENDING"
        assert book["detector_class_space"] is None
        assert book["endpoint_index"] == index
        assert book["endpoint"] == endpoint["endpoint"]
        assert book["annotation_support"] == endpoint["annotation_support"]
        assert book["identity_effect"]["identity"] == endpoint["identity"]
        assert book["bindings"] == {
            "plan_sha256": plan_sha256, "intervention_report_sha256": digest_file(source)["sha256"],
            "frame_witness_sha256": digest_file(witness)["sha256"],
            "effect_report_content_sha256": sha256(json_line(effect).encode("utf-8")).hexdigest(),
            "plan_bound_before_replay": False, "cache_proposal_supervision_reverified": False,
        }
    main_groups = read_json(directory / "casebook" / "casebook.json")["groups"]
    for group, winner in (("gained_same_id", "bounded-wait"), ("lost_same_id", "static")):
        assert main_groups[group]["eligible_cases"] == main_groups[group]["supporting_sequences"] == 1
        case, = main_groups[group]["cases"]
        origin, gap, terminal = case["frames"]
        assert [row["frame_index"] for row in (origin, gap, terminal)] == [2, 3, 4]
        assert origin["branch"]["arms"][winner]["crop_encoded"]
        assert {"direct_write"} == {event["action"] for event in origin["branch"]["arms"][winner]["memory_events"]}
        assert gap["ground_truth"]["state"] == "not_in_visible_population"
        assert terminal["detector"]["state"] == "trusted_unique"
        assert terminal["branch"]["previous_shared_input_without_trusted_detection"]
        assert terminal["branch"]["arms"][winner]["identity_endpoint"] == "same_id"

    overlap = read_json(directory / "overlap-casebook" / "casebook.json")["groups"]["lost_same_id_in_both"]
    assert (overlap["eligible_cases"], overlap["supporting_sequences"], overlap["selected_cases"]) == (2, 1, 1)
    terminal = overlap["cases"][0]["frames"][-1]
    assert terminal["detector"]["state"] == "trusted_unique"
    assert all(arm["tracker_outcome"]["assignment"] == "new" for arm in terminal["branch"]["arms"].values())

    riders = read_json(directory / "rider-casebook" / "casebook.json")["groups"]["visible_without_trusted_detector"]
    assert (riders["eligible_cases"], riders["supporting_sequences"], riders["selected_cases"]) == (9, 3, 1)
    target = riders["cases"][0]["frames"][-1]
    assert target["detector"]["state"] == "no_trusted_match"
    assert target["branch"]["state"] == "not_materialized" and target["branch"]["arms"] is None


def test_cli_casebook_emits_deterministic_bytes_and_leaves_effect_schema_unchanged(annotated_bundle, tmp_path, monkeypatch):
    root, effect, (plan, plan_sha256, report, witness) = annotated_bundle
    work = tmp_path / "repeated"
    argv = ["road_wait_effect", "--plan", str(plan), "--plan-sha256", plan_sha256, "--report", str(report),
            "--frame-witness", str(witness), "--ground-truth", str(root / "labels"),
            "--output", str(work / "effect.json"), "--markdown", str(work / "effect.md"),
            "--casebook-dir", str(work / "book"), "--case-endpoint", "0", "--cases-per-group", "1"]
    monkeypatch.setattr("sys.argv", argv)
    main()
    assert read_json(work / "effect.json") == effect
    assert (work / "effect.json").read_bytes() == (root / "wait-effect.json").read_bytes()
    assert (work / "effect.md").read_bytes() == (root / "wait-effect.md").read_bytes()
    for filename in ("casebook.json", "casebook.md"):
        assert (work / "book" / filename).read_bytes() == (root / "casebook" / filename).read_bytes()


def test_cli_checks_existing_casebook_without_writing_outputs(annotated_bundle, monkeypatch, capsys):
    root, effect, (plan, plan_sha, report, witness) = annotated_bundle
    directory = root / "rider-casebook"
    before = {path.name: digest_file(path) for path in directory.iterdir()}
    monkeypatch.setattr("sys.argv", ["road_wait_effect", "--plan", str(plan), "--plan-sha256", plan_sha, "--report", str(report),
                                    "--frame-witness", str(witness), "--ground-truth", str(root / "labels"),
                                    "--check-casebook-dir", str(directory), "--case-endpoint", "5"])
    main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {"protocol": effect["protocol"], "output": None, "primary_status": effect["primary"]["status"],
                       "casebook_status": "VERIFIED", "casebook_endpoint": 5, "casebook_endpoint_status": "insufficient_support"}
    assert before == {path.name: digest_file(path) for path in directory.iterdir()}


@pytest.mark.parametrize(("filename", "message"), [("casebook.json", "JSON differs"), ("casebook.md", "Markdown differs")])
def test_casebook_check_rejects_tampered_content(annotated_bundle, tmp_path, filename, message):
    root, _, arguments = annotated_bundle
    directory = root / "casebook"
    target = directory / filename
    if filename.endswith(".json"):
        content = read_json(target)
        content["groups"]["gained_same_id"]["eligible_cases"] = 100
        target.write_text(json_line(content), encoding="utf-8")
    else:
        target.write_bytes(target.read_bytes() + b"\nAltered interpretation\n")
    invalid = digest_file(target)
    effect = tmp_path / "should-not-exist.json"
    with pytest.raises(ValueError, match=message):
        audit_road_wait_effect(*arguments, effect, ground_truth=root / "labels", check_casebook_dir=directory)
    assert not effect.exists() and digest_file(target) == invalid


def test_casebook_check_rejects_a_different_endpoint_or_overlapping_output(annotated_bundle, tmp_path):
    root, _, arguments = annotated_bundle
    directory, labels = root / "casebook", root / "labels"
    with pytest.raises(ValueError, match="registered selection"):
        audit_road_wait_effect(*arguments, ground_truth=labels, check_casebook_dir=directory, case_endpoint=1)
    with pytest.raises(ValueError, match="disjoint"):
        audit_road_wait_effect(*arguments, directory / "effect.json", ground_truth=labels, check_casebook_dir=directory)
    with pytest.raises(ValueError, match="either publishing or verifying"):
        audit_road_wait_effect(*arguments, ground_truth=labels, check_casebook_dir=directory, casebook_dir=tmp_path / "new")
    assert {path.name for path in directory.iterdir()} == {"casebook.json", "casebook.md"}


@pytest.mark.parametrize(("options", "message"), [
    ({"case_endpoint": 6}, "endpoint"),
    ({"case_endpoint": True}, "endpoint"),
    ({"cases_per_group": 9}, "1 to 8"),
])
def test_invalid_casebook_selection_publishes_no_artifacts(annotated_bundle, tmp_path, options, message):
    root, _, arguments = annotated_bundle
    target = tmp_path / "too-far"
    with pytest.raises(ValueError, match=message):
        audit_road_wait_effect(*arguments, tmp_path / "invalid.json", ground_truth=root / "labels", casebook_dir=target, **options)
    assert not target.exists() and not (tmp_path / "invalid.json").exists()


def test_casebook_refuses_existing_or_overlapping_outputs(annotated_bundle, tmp_path):
    root, _, arguments = annotated_bundle
    target = tmp_path / "overlap"
    for output, directory in ((target / "effect.json", target), (target, target / "nested"), (None, root / "casebook")):
        with pytest.raises(ValueError, match="fresh.*disjoint"):
            audit_road_wait_effect(*arguments, output, ground_truth=root / "labels", casebook_dir=directory)
    assert not target.exists()


def test_casebook_refuses_conflicting_effect_and_directory_ancestors(annotated_bundle, tmp_path):
    root, _, arguments = annotated_bundle
    blocking_file = tmp_path / "occupied"
    blocking_file.write_bytes(b"keep")
    occupied = blocking_file / "subdirectory"
    new_effect, new_book = tmp_path / "effect.json", tmp_path / "new-book"
    for output, markdown in ((occupied / "effect.json", None), (new_effect, new_effect / "nested.md")):
        with pytest.raises(ValueError, match="distinct fresh road wait effect outputs"):
            audit_road_wait_effect(*arguments, output, ground_truth=root / "labels", markdown=markdown, casebook_dir=new_book)
    with pytest.raises(ValueError, match="fresh road wait casebook directory"):
        audit_road_wait_effect(*arguments, new_effect, ground_truth=root / "labels", casebook_dir=occupied / "book")
    assert not new_book.exists() and not new_effect.exists()
    assert blocking_file.read_bytes() == b"keep"


def test_casebook_requires_annotations_and_refuses_a_matching_option_without_output(tmp_path, annotated_bundle):
    name, target = tmp_path / "legacy", tmp_path / "must-not-exist"
    export_wait_effect(run_wait_identity_lab(), name)
    plan = name / "wait-effect-plan.json"
    with pytest.raises(ValueError, match="registered road wait annotation context"):
        audit_road_wait_effect(plan, digest_file(plan)["sha256"], name / "wait-effect-input.json",
                               name / "wait-effect-input.jsonl", casebook_dir=target)
    assert not target.exists()
    root, _, arguments = annotated_bundle
    with pytest.raises(ValueError, match="Specify a road wait casebook directory"):
        audit_road_wait_effect(*arguments, ground_truth=root / "labels", cases_per_group=2)


def test_casebook_refuses_invalid_completion_after_the_stream(annotated_bundle, tmp_path):
    root, _, (plan, plan_sha, report, witness) = annotated_bundle
    # Re-encode only the completion record. The streamed candidates are valid,
    # but the full byte digest then disagrees with the report's declaration.
    lines = witness.read_bytes().splitlines()
    footer = json.loads(lines[-1])
    assert footer["kind"] == "complete"
    edited = tmp_path / "edited.jsonl"
    edited.write_bytes(b"\n".join([*lines[:-1], json.dumps(footer, separators=(",", ":")).encode("utf-8")]) + b"\n")
    assert digest_file(edited) != digest_file(witness)
    target = tmp_path / "rejected-book"
    with pytest.raises(ValueError, match="witness bytes differ"):
        audit_road_wait_effect(plan, plan_sha, report, edited, tmp_path / "effect.json",
                               ground_truth=root / "labels", markdown=tmp_path / "effect.md", casebook_dir=target)
    assert not any(path.exists() for path in (target, tmp_path / "effect.json", tmp_path / "effect.md"))
    assert not list(tmp_path.glob(".road-wait-casebook-*"))
