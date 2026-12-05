from hashlib import sha256

import pytest

from drivesense.datasets.common import digest_file, write_json
from drivesense.v2.pareto import load_arms_from_run_dir
from scripts.phase0b.analyze_handoff import verify_compact_manifest
from scripts.phase0b.run_e08_synthesis import _collect_arm_artifacts, build_verified_receipt_index


ARM = "e02-no-appearance-iou"


def _result(root, *, status="passed"):
    root.mkdir(parents=True, exist_ok=True)
    payload = {"encoded_crops": 0, "mot": {"HUMAN": {"HOTA": .19}, "VEHICLE": {"HOTA": .35}}}
    write_json(root / "results.json", [{"case": ARM, "status": status, "result": payload}])
    write_json(root / f"{ARM}.tracks.runtime.json", {"encoded_crops": 0})


def _collect(root, matrix, verified=None, policy=None):
    return _collect_arm_artifacts(root, verified, matrix.resolve(), {ARM}, policy)


def test_runtime_suffix_normalization_and_failed_case_cannot_reappear(tmp_path):
    _result(tmp_path)
    (arm,) = load_arms_from_run_dir(tmp_path)
    assert arm["arm_id"] == ARM and arm["HOTA_HUMAN"] == .19
    _result(tmp_path, status="failed")
    assert load_arms_from_run_dir(tmp_path) == []
    (tmp_path / "results.json").unlink()
    assert [row["arm_id"] for row in load_arms_from_run_dir(tmp_path)] == [ARM]
    write_json(tmp_path / f"{ARM}.runtime.json", {"encoded_crops": 665})
    with pytest.raises(ValueError, match="Conflicting runtime files"):
        load_arms_from_run_dir(tmp_path)


def test_e08_uses_only_registered_results_and_reserves_embedded_mot_for_aggregate(tmp_path):
    root, matrix = tmp_path / "arms", tmp_path / "matrix.json"
    d = root / ARM
    _result(d)
    write_json(d / "unmeasured.tracks.runtime.json", {"encoded_crops": 144})
    write_json(d / f"{ARM}.tracks.mot.json", {"summary": {"HOTA_HUMAN": 1.0}})
    write_json(root / "stale" / "results.json", [{"case": "stale", "status": "passed"}])
    arms, per_sequence, _, runtime, _ = _collect(root, matrix)
    assert [row["arm_id"] for row in arms] == [ARM]
    assert arms[0]["HOTA_HUMAN"] == .19
    assert per_sequence == {} and set(runtime) == {ARM}
    _result(root / "duplicated")
    with pytest.raises(ValueError, match="Duplicate verified result"):
        _collect(root, matrix)


def test_e08_requires_matching_task_and_bound_inputs_in_receipt_mode(tmp_path):
    root, matrix, config, policy, receipts = (tmp_path / part for part in ("arms", "matrix.json", "base.json", "policy.json", "receipts"))
    d = root / ARM
    _result(d)
    mot = d / f"{ARM}.mot.json"
    write_json(mot, {"metrics": {"HUMAN": {"HOTA": .19}}, "per_sequence": {"clip": {"HUMAN": {"HOTA": .19}}}})
    write_json(matrix, {"cases": {ARM: {}}})
    write_json(config, {"detector": {"resolution": 640}})
    write_json(policy, {"development": ["clip"]})
    write_json(d / f"{ARM}.events.json", {"unreceipted": True})
    receipt = {"task_id": f"E02_arm_{ARM}", "acceptance_verdict": {"engineering_ok": True},
               "argv": ["--case", ARM, "--matrix", str(matrix), "--config", str(config),
                        "--evaluation-role", "development", "--split-policy", str(policy)],
               "input_digests": {str(path): digest_file(path)["sha256"] for path in (matrix, config, policy)},
               "output_digests": {str(path): digest_file(path)["sha256"] for path in (d / "results.json", mot)}}
    rf = receipts / "arm.receipt.json"
    write_json(rf, receipt)
    verified = build_verified_receipt_index(receipts)
    with pytest.raises(ValueError, match="requires the original development split"):
        _collect(root, matrix, verified)
    arms, official, events, _, skipped = _collect(root, matrix, verified, policy)
    assert [row["arm_id"] for row in arms] == [ARM] and set(official) == {ARM}
    assert events == {} and len(skipped) == 1
    write_json(rf, receipt | {"task_id": "E02_arm_some_other_case"})
    assert _collect(root, matrix, build_verified_receipt_index(receipts), policy)[0] == []
    write_json(rf, receipt)
    write_json(config, {"detector": {"resolution": 960}})
    assert _collect(root, matrix, build_verified_receipt_index(receipts), policy)[0] == []
    write_json(config, {"detector": {"resolution": 640}})
    write_json(policy, {"development": ["other"]})
    assert _collect(root, matrix, build_verified_receipt_index(receipts), policy)[0] == []
    with pytest.raises(ValueError, match="receipt directory does not exist"):
        build_verified_receipt_index(tmp_path / "missing")


def test_manifest_distinguishes_git_only_asset_note_and_rejects_tampering(tmp_path):
    contents = b"evidence\n"
    signature = sha256(contents).hexdigest()
    item = tmp_path / "record.json"
    item.write_bytes(contents)
    manifest = tmp_path / "HANDOFF_MANIFEST.json"
    write_json(manifest, {"protocol": "drivesense-v2_1-phase0b-handoff-v1", "base_commit": "a" * 40,
                          "files": [{"path": item.name, "sha256": signature, "bytes": len(contents)}]})
    (tmp_path / "checksums.sha256").write_text(
        f"{signature}  {item.name}\n{digest_file(manifest)['sha256']}  {manifest.name}\n", encoding="utf-8")
    write_json(tmp_path / "SERVER_ONLY_LARGE_ASSETS.json", {})
    assert verify_compact_manifest(tmp_path)["git_only_unlisted_files"] == ["SERVER_ONLY_LARGE_ASSETS.json"]
    item.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_compact_manifest(tmp_path)
