"""Verify one-pass publishing and read-only checking of all registered endpoints."""

import json
from hashlib import sha256

import pytest

from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.v2 import road_wait_effect as effect
from drivesense.v2.road_wait_lab import export_annotation_wait_lab


INDEX_PROTOCOL = "drivesense-road-wait-path-audit-index-v1"
ENDPOINT_ARTIFACTS = ("path-audit.json", "path-audit.md")


@pytest.fixture(scope="module")
def annotated_input(tmp_path_factory):
    directory = tmp_path_factory.mktemp("batch-path-source")
    summary = export_annotation_wait_lab(directory)
    plan = directory / "wait-effect-plan.json"
    arguments = plan, digest_file(plan)["sha256"], directory / "wait-effect-input.json", directory / "wait-effect-input.jsonl"
    return arguments, directory / "labels", summary


def _snapshot(directory):
    return {path.relative_to(directory).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else None
            for path in directory.rglob("*")}


def _count_verifier(monkeypatch):
    actual = effect.verify_witness
    visits = []

    def count(path, *args, **kwargs):
        visits.append(path)
        return actual(path, *args, **kwargs)

    monkeypatch.setattr(effect, "verify_witness", count)
    return visits


def test_batch_matches_every_single_endpoint_using_one_verified_stream(annotated_input, tmp_path, monkeypatch):
    arguments, labels, expected = annotated_input
    batch = tmp_path / "all"
    visits = _count_verifier(monkeypatch)
    summary = effect.audit_road_wait_effect(*arguments, ground_truth=labels, path_audit_dir=batch, path_endpoint="all")
    assert summary == expected and visits == [arguments[-1]]

    index = read_json(batch / "index.json")
    index_markdown = (batch / "index.md").read_text(encoding="utf-8")
    endpoints = (summary["primary"], *summary["diagnostics"])
    assert index["protocol"] == INDEX_PROTOCOL
    assert index["evidence_status"] == summary["evidence_status"]
    assert index["server_validation"] == summary["server_validation"]
    assert {path.name for path in batch.iterdir()} == {"index.md", "index.json", *(f"endpoint-{i}" for i in range(len(endpoints)))}
    assert len(index["endpoints"]) == len(endpoints)
    assert [row["pairs"] for row in index["endpoints"]] == [2, 2, 2, 2, 2, 0]
    for i, (row, aggregate) in enumerate(zip(index["endpoints"], endpoints, strict=True)):
        single = tmp_path / f"single-{i}"
        effect.audit_road_wait_effect(*arguments, ground_truth=labels, path_audit_dir=single, path_endpoint=i)
        included = batch / f"endpoint-{i}"
        for name in ENDPOINT_ARTIFACTS:
            assert (included / name).read_bytes() == (single / name).read_bytes()
        report = read_json(included / "path-audit.json")
        assert f"(endpoint-{i}/path-audit.md)" in index_markdown and index["bindings"] == report["bindings"]
        assert row["endpoint_index"] == i and row["endpoint"] == aggregate["endpoint"]
        assert row["pairs"] == aggregate["identity"]["pairs"] and row["sequences"] == aggregate["contributing_sequences"]
        assert row["identity_status"] == aggregate["status"]
        assert row["report_content_sha256"] == sha256(json_line(report).encode("utf-8")).hexdigest()
        assert row["markdown_sha256"] == digest_file(included / "path-audit.md")["sha256"]


def test_batch_cli_publishes_and_then_checks_without_modifying_artifacts(annotated_input, tmp_path, monkeypatch, capsys):
    arguments, labels, _ = annotated_input
    plan, plan_sha, report, witness = arguments
    batch, aggregate = tmp_path / "all", tmp_path / "effect.json"
    argv = ["road_wait_effect", "--plan", str(plan), "--plan-sha256", plan_sha, "--report", str(report),
            "--frame-witness", str(witness), "--ground-truth", str(labels), "--path-endpoint", "all"]
    visits = _count_verifier(monkeypatch)
    monkeypatch.setattr("sys.argv", argv + ["--output", str(aggregate), "--path-audit-dir", str(batch)])
    effect.main()
    capsys.readouterr()
    assert aggregate.is_file() and visits == [witness]

    before = _snapshot(batch)
    monkeypatch.setattr("sys.argv", argv + ["--check-path-audit-dir", str(batch)])
    effect.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["path_audit_status"] == "VERIFIED" and receipt["path_endpoint"] == "all"
    assert receipt["path_endpoints_checked"] == len(read_json(batch / "index.json")["endpoints"])
    assert visits == [witness, witness] and _snapshot(batch) == before


@pytest.mark.parametrize("damage", ["rebound-endpoint", "endpoint-markdown", "index-json", "index-markdown",
                                   "extra-root-directory", "extra-child-file", "missing-endpoint-file"])
def test_batch_rejects_incomplete_or_modified_inventory_before_any_other_output(annotated_input, tmp_path, damage):
    arguments, labels, _ = annotated_input
    batch = tmp_path / "all"
    effect.audit_road_wait_effect(*arguments, ground_truth=labels, path_audit_dir=batch, path_endpoint="all")
    index_file = batch / "index.json"
    index = read_json(index_file)
    last = batch / f"endpoint-{len(index['endpoints']) - 1}"
    if damage == "rebound-endpoint":
        changed = read_json(last / "path-audit.json")
        changed["annotation_support"]["observed_common"]["visible_gt_object_frames"] += 1
        write_json(last / "path-audit.json", changed)
        index["endpoints"][-1]["report_content_sha256"] = sha256(json_line(changed).encode("utf-8")).hexdigest()
        write_json(index_file, index)
    elif damage in ("endpoint-markdown", "index-markdown"):
        target = last / "path-audit.md" if damage == "endpoint-markdown" else batch / "index.md"
        target.write_bytes(target.read_bytes() + b"\nUnsupported conclusion\n")
    elif damage == "index-json":
        index["endpoints"].reverse()
        write_json(index_file, index)
    elif damage == "extra-root-directory":
        (batch / "endpoint-99").mkdir()
    elif damage == "extra-child-file":
        (last / "extra.json").write_text("{}", encoding="utf-8")
    else:
        (last / "path-audit.json").unlink()

    snapshot = _snapshot(batch)
    output, markdown, book = tmp_path / "effect.json", tmp_path / "effect.md", tmp_path / "casebook"
    with pytest.raises((ValueError, OSError)):
        effect.audit_road_wait_effect(*arguments, output, ground_truth=labels, markdown=markdown, casebook_dir=book,
                                      check_path_audit_dir=batch, path_endpoint="all")
    assert all(not path.exists() for path in (output, markdown, book))
    assert _snapshot(batch) == snapshot
