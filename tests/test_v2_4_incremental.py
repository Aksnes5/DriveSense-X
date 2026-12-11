from argparse import Namespace
from copy import deepcopy
from importlib.util import find_spec
import os
from pathlib import Path

from PIL import Image
import pytest

from drivesense.core import load_config
from drivesense.datasets.common import read_json, write_json
from drivesense.runtime import cache_detections
from drivesense.tracking import Detection
from scripts.phase0b import v23_sequences as seq, v24_benchmark as bench, v24_reuse as reuse
from scripts.phase0b.v23_reuse import digest


def test_command_tamper_or_manual_success_cannot_enroll(tmp_path):
    path = tmp_path / "control.json"
    env, scope = (tmp_path / name for name in ("environment.json", "scope.json"))
    write_json(scope, {"role": "development"})
    write_json(env, {})
    j = {"id": "plot", "stage": "report", "producer": "a"*40, "environment": digest(env),
         "scope": {"role": "development", "sha256": digest(scope)}, "parameters": {"layout": "a"},
         "command": ["some.py", "{out:report.json}"], "resource": "cpu", "outputs": ["report.json"],
         "inputs": {"environment": reuse.source(env), "scope": reuse.source(scope)}}
    bound, task = reuse.task_for(j, {}, tmp_path / "out", path)
    write_json(path, bound)
    reuse.validate_binding(task, require_runtime=False)
    fake = deepcopy(task)
    fake["argv"] = ["different.py", *fake["argv"][1:]]
    with pytest.raises(ValueError, match="Actual Watchdog"):
        reuse.validate_binding(fake, require_runtime=False)
    receipt = tmp_path / "receipt.json"
    write_json(receipt, {"code_sha256": "b" * 64, "exit_code": 0})
    with pytest.raises(ValueError, match="trusted Watchdog"):
        reuse.enroll(task, receipt, b"trusted-origin")


def test_resume_waits_for_a_previous_live_watchdog_task(tmp_path):
    attempt = tmp_path / "wave-previous"
    write_json(attempt / "dag.json", {"protocol": reuse.PROTOCOL, "tasks": []})
    identity = reuse.is_same_live_process(os.getpid(), None)
    assert identity
    write_json(attempt / "watchdog/watchdog_state.json", {"tasks": {
        "old-task": {"status": "RUNNING", "pid": os.getpid()}}})
    with pytest.raises(RuntimeError, match="still running: old-task"):
        reuse.recover_waves(tmp_path, reuse.Registry(tmp_path / "private"), {}, b"unused")


def test_registry_cannot_replace_or_use_an_incomplete_origin_key(tmp_path):
    registry = reuse.Registry(tmp_path / "private")
    registry.initialize()
    registry.write({})
    assert registry.read() == {}
    registry.key_file.write_bytes(b"")
    registry.initialize()
    with pytest.raises(ValueError, match="Incomplete Watchdog key"):
        registry.read()
    registry.key_file.unlink()
    with pytest.raises(ValueError, match="requires its original Watchdog key"):
        registry.initialize()
    assert not registry.key_file.exists()


def test_real_watchdog_b0_b1_cache_only_enrollment_and_resume(tmp_path, monkeypatch):
    archive = os.environ.get("DRIVESENSE_TEST_TRACKEVAL_ARCHIVE")
    te = find_spec("trackeval")
    if not archive or te is None:
        pytest.skip("Fixed TrackEval asset required")
    names = [f"dev{i}" for i in range(5)]
    source = tmp_path / "images/track/val"
    gt = tmp_path / "gt"
    for name in [*names, "sealed"]:
        folder = source / name
        folder.mkdir(parents=True)
        records = []
        for i in range(3):
            fname = f"{i}.jpg"
            Image.new("RGB", (80, 40), (i*50, 20, 80)).save(folder / fname)
            x = 2 if i == 0 else 13
            label = {"category": "pedestrian", "id": "ped",
                     "box2d": {"x1": x, "y1": 0, "x2": x+19, "y2": 19}}
            records.append({"name": fname, "frameIndex": i, "labels": [] if i == 1 else [label]})
        if name in names:
            write_json(gt / f"{name}.json", records)
    policy, base, weights = (tmp_path / name for name in ("policy.json", "base.json", "model.pt"))
    weights.write_bytes(b"local detector stub identity")
    write_json(policy, {"version": 1, "train": ["train"], "development": names, "final": ["sealed"]})
    write_json(base, {"device": "cpu", "fps": 2.5, "tracker_kind": "adaptive", "run_profile": "no-appearance",
                      "event_audit": True, "detector": {"weights": str(weights), "class_space": "coco"},
                      "tracker": {"association": "iou", "max_features": 0}})

    class Detector:
        def __init__(self, *_):
            pass

        def predict(self, frames, resolution):
            return [[Detection((2, 0, 22, 20) if f.index == 0 else (13, 0, 33, 20), .95, 0)]
                    if f.index != 1 else [] for f in frames]

    monkeypatch.setattr(seq, "cache_detections", lambda args, config: cache_detections(args, config, Detector))
    binding = seq.scope(source, load_config(base), policy)
    prepared = tmp_path / "prepared"
    index = {}
    for name in names:
        output = tmp_path / "cache" / f"{name}.jsonl"
        seq.sequence_job(Namespace(sequence=name, config=base, policy=policy, source=source, output=output,
                                    cache=None, capture_detector_input=False), binding)
        index[name] = {**reuse.source(output), "pin_sha256": digest(output.with_suffix(".jsonl.pin.json"))}
    protocol = read_json(bench.PLAN)
    protocol["screen"]["min_commits"] = 1
    for name, value in {"scope": binding, "environment": reuse.environment(), "cache-index": index, "protocol": protocol,
                        "gt-index": bench.ground_truth_index(gt, names)}.items():
        write_json(prepared / f"{name}.json", value)
    git_sha = reuse.git_head()
    monkeypatch.setattr(reuse, "clean_producer", lambda: git_sha)
    args = Namespace(base=base, producer=git_sha, source=source, policy=policy, gt=gt,
                     trackeval_root=Path(te.origin).resolve().parents[1], trackeval_archive=Path(archive))
    request = bench.build_request(args, protocol, binding, index, prepared)
    run, registry = tmp_path / "run", reuse.Registry(tmp_path / "private-registry")
    opts = {"device": "cpu", "poll_sleep_seconds": .05, "max_retries": 0}
    initial = reuse.wave(request, {})
    assert sum(row["action"] == "CPU_TRACK" for row in initial.values()) == 10
    result = reuse.execute(request, registry, run, watchdog_options=opts)
    assert not result["failed_this_session"], result
    assert all(item["action"] == "REUSE" for item in result["tasks"].values())
    score = read_json(Path(result["tasks"]["scientific-screen"]["outputs"]["screen.json"]["path"]))
    assert score["recovery"]["counts"]["committed"] == 5
    assert score["status"] == result["tasks"]["scientific-screen"]["scientific_status"]
    assert score["status"] == "SCIENTIFIC_PASS"
    waves = list(run.glob("wave-*"))
    assert reuse.execute(request, registry, run, watchdog_options=opts) == result
    assert list(run.glob("wave-*")) == waves
    catalog = registry.read()
    del catalog[result["tasks"]["b0-dev0"]["key"]]
    registry.write(catalog)
    recovered = reuse.execute(request, registry, run, watchdog_options=opts)
    assert recovered == {**result, "recovered_from_prior_waves": ["b0-dev0"]}
    assert list(run.glob("wave-*")) == waves
    updated = deepcopy(request)
    updated["tasks"][-1]["parameters"] = {"bootstrap_revision": "different"}
    only_stat = reuse.wave(updated, registry.read())
    assert [k for k, v in only_stat.items() if v["action"] != "REUSE"] == ["scientific-screen"]
    assert only_stat["scientific-screen"]["action"] == "CPU_STATISTICS"
    write_json(run / "request.json", request)
    write_json(run / "V2_4_RUN_SUMMARY.json", {**result, "scientific_status": score["status"]})
    bundle = tmp_path / "handoff"
    write_json(run / "private-input.json", {"not_for_handoff": True})
    packaged = bench.handoff(result, run, bundle)
    assert "deliverables/scientific-screen-screen.json" in packaged["files"]
    assert "private-input.json" not in packaged["files"]
    assert not tuple(bundle.rglob("*.jsonl"))
    manifest_sha = digest(bundle / "HANDOFF_MANIFEST.json")
    assert bench.verify_handoff(bundle, manifest_sha) == {
        "manifest_sha256": manifest_sha, "verified_files": packaged["file_count"],
        "scientific_status": "SCIENTIFIC_PASS", "screen_recomputed": True,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        bench.verify_handoff(bundle, "0" * 64)
    write_json(bundle / "deliverables/recovery-audit-audit.json", {})
    with pytest.raises(ValueError, match="Invalid handoff member"):
        bench.verify_handoff(bundle, manifest_sha)
    changed_gt = tmp_path / "different-synthetic-gt"
    for name in names:
        rows = read_json(gt / f"{name}.json")
        rows[2]["labels"][0]["id"] = "other-ped"
        write_json(changed_gt / f"{name}.json", rows)
    lab = tmp_path / "changed-index.json"
    write_json(lab, bench.ground_truth_index(changed_gt, names))
    negative = deepcopy(request)
    for job in negative["tasks"]:
        if "gt-index" in job["inputs"]:
            job["inputs"]["gt-index"] = reuse.source(lab)
            job["command"] = [str(changed_gt) if value == str(gt) else value for value in job["command"]]
    negative_initial = reuse.wave(negative, registry.read())
    assert {v["action"] for k, v in negative_initial.items() if "-dev" in k} == {"REUSE"}
    negative_result = reuse.execute(negative, registry, run, watchdog_options=opts)
    assert negative_result["tasks"]["scientific-screen"]["scientific_status"] == "SCIENTIFIC_FAIL"
    assert reuse.execute(negative, registry, run, watchdog_options=opts) == negative_result
    write_json(run / "request.json", negative)
    write_json(run / "V2_4_RUN_SUMMARY.json", {**negative_result, "scientific_status": "SCIENTIFIC_FAIL"})
    negative_bundle = tmp_path / "negative-handoff"
    bench.handoff(negative_result, run, negative_bundle)
    assert bench.verify_handoff(negative_bundle)["scientific_status"] == "SCIENTIFIC_FAIL"
    partial = {**negative_result, "tasks": {**negative_result["tasks"], "scientific-screen": {
        "action": "BLOCKED_INPUT"}}, "scientific_status": "INCONCLUSIVE"}
    write_json(run / "V2_4_RUN_SUMMARY.json", partial)
    partial_bundle = tmp_path / "partial-handoff"
    bench.handoff(partial, run, partial_bundle)
    checked = bench.verify_handoff(partial_bundle)
    assert (checked["scientific_status"], checked["screen_recomputed"]) == ("INCONCLUSIVE", False)
    from shutil import copyfile

    selected = result["tasks"]["b0-dev0"]
    moved = {}
    for name, artifact in selected["outputs"].items():
        copy = tmp_path / f"migrated-{name}"
        copyfile(artifact["path"], copy)
        moved[name] = copy
    registry.relocate(selected["key"], moved)
    relocated = reuse.wave(request, registry.read())
    assert all(v["action"] == "REUSE" for v in relocated.values())
    assert relocated["b0-dev0"]["outputs"]["tracks.jsonl"]["path"] == str(moved["tracks.jsonl"])
