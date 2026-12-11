from argparse import Namespace
from copy import deepcopy
import importlib.util
import os
from pathlib import Path

from PIL import Image
import pytest

from drivesense.core import load_config, read_lines
from drivesense.datasets.common import read_json, write_json
from drivesense.runtime import cache_detections, infer
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from scripts.phase0b import v23_reuse as reuse, v23_sequences as seq
from scripts.phase0b import v23_diagnostics as diagnostic


def box(dx=0, cls=0, w=20):
    return Detection((dx, 0, dx + w, 20), .95, cls)


def run_track(enabled, rows):
    track = AdaptiveTracker(TrackerConfig(association="iou", geometry_recovery=enabled))
    last = []
    for time, dets in rows:
        last = track.update(dets, time)
    return [item.track_id for item in last], track


def test_geometry_recovery_commits_only_an_unmatched_lost_track():
    data = [(0, [box()]), (.2, []), (.8, [box(11)])]
    base, _ = run_track(False, data)
    fixed, tracker = run_track(True, data)
    assert base == [2] and fixed == [1]
    assert tracker.online_stats["geometry_recovery_committed"] == 1
    assert tracker.last_assignments == {1: 0}


@pytest.mark.parametrize("last,time", [
    ([box(11, cls=2)], .8), ([box(11), box(12)], .8), ([box(11)], 1.7),
    ([box(70)], .8), ([box(16, w=5)], .8), ([box(2)], .8), ([], .8),
])
def test_geometry_recovery_rejects_or_preserves_ordinary_matching(last, time):
    stream = [(0, [box()]), (.2, []), (time, last)]
    assert run_track(True, stream)[0] == run_track(False, stream)[0]
    assert run_track(True, stream)[1].online_stats["geometry_recovery_committed"] == 0


def test_geometry_does_not_double_claim_a_detection_or_touch_live_tracks():
    stream = [(0, [box(), box(22)]), (.2, []), (.8, [box(11)])]
    assert run_track(True, stream)[0] == run_track(False, stream)[0] == [3]
    assert run_track(True, [(0, [box()]), (.8, [box(11)])])[0] == [2]


@pytest.fixture
def pending_plan(tmp_path):
    env, raw = tmp_path / "env.json", tmp_path / "image"
    env.write_bytes(b"pinned env")
    raw.write_bytes(b"same source")
    stages = ["detect", "appearance", "track", "evaluate", "statistics", "report"]
    tasks, catalog, keys = [], {}, {}
    for j, name in enumerate(stages):
        needs = {"track": ["detect", "appearance"], "evaluate": ["track"], "statistics": ["evaluate"],
                 "report": ["statistics"]}.get(name, [])
        task = {"id": name, "stage": name, "needs": needs, "producer_git_sha": f"{j+1:x}" * 40,
                "environment_sha256": reuse.digest(env), "scope": {"role": "development", "sha256": "9" * 64},
                "parameters": {key: f"fixed-{key}" for key in reuse.FIELDS[name]},
                "inputs": {key: {"path": str(path), "sha256": reuse.digest(path)}
                           for key, path in (("environment", env), ("raw", raw))},
                "command_contract": [name, "pinned"], "outputs": ["data"]}
        keys[name] = reuse.stage_identity(task, {dep: keys[dep] for dep in needs})
        out, receipt, binding = (tmp_path / f"{name}.{suffix}" for suffix in ("json", "receipt.json", "binding.json"))
        write_json(out, {"case": name})
        write_json(binding, reuse.stage_binding(task, keys[name]))
        output = {"path": str(out), "original_path": str(out), "sha256": reuse.digest(out)}
        origin_inputs = {k: item["path"] for k, item in task["inputs"].items()}
        write_json(receipt, {"protocol": "drivesense-v2_1-task-receipt-v1", "task_fingerprint": "a" * 64,
                             "code_sha256": "b" * 64, "task_id": name, "exit_code": 0, "argv": [name],
                             "producer_git_sha": task["producer_git_sha"],
                             "input_digests": {**{item["path"]: item["sha256"] for item in task["inputs"].values()},
                                               str(binding): reuse.digest(binding)},
                             "output_digests": {str(out): output["sha256"]}, "acceptance_verdict": {
                                 "engineering_ok": True, "scientific_status": "SCIENTIFIC_FAIL"}})
        catalog[name] = {"stage_key": keys[name], "original_receipt": {"path": str(receipt), "sha256": reuse.digest(receipt)},
                         "original_task_id": name, "original_code_sha256": "b" * 64, "original_argv": [name],
                         "producer_git_sha": task["producer_git_sha"], "original_inputs": origin_inputs,
                         "stage_binding": {"path": str(binding), "original_path": str(binding), "sha256": reuse.digest(binding)},
                         "upstream_outputs": {dep: {"data": catalog[dep]["outputs"]["data"]["sha256"]} for dep in needs},
                         "outputs": {"data": output}}
        tasks.append(task)
    return {"tasks": tasks}, catalog


@pytest.mark.parametrize("change,reused", [
    ("docs", 6), ("report", 5), ("statistics", 4), ("evaluate", 3), ("track", 2),
    ("resolution", 1), ("model", 1), ("scope", 1), ("broken", 1), ("no_provenance", 1),
])
def test_minimal_recompute_and_negative_result_reuse(pending_plan, change, reused):
    request, catalog = deepcopy(pending_plan)
    if change in {"report", "statistics", "evaluate", "track"}:
        next(task for task in request["tasks"] if task["stage"] == change)["producer_git_sha"] = "e" * 40
    elif change in {"resolution", "model"}:
        request["tasks"][0]["parameters"]["detector" if change == "resolution" else "model"] = {"changed": True}
    elif change == "scope":
        request["tasks"][0]["scope"]["sha256"] = "0" * 64
    elif change == "broken":
        Path(catalog["detect"]["outputs"]["data"]["path"]).write_bytes(b"bad cache")
    elif change == "no_provenance":
        del catalog["detect"]["stage_binding"]
    report = reuse.plan(request, catalog)
    kept = [row for row in report["tasks"] if row["action"] == "REUSE"]
    assert len(kept) == reused
    assert all(row["consumption"]["scientific_status"] == "SCIENTIFIC_FAIL" for row in kept)


def test_mutated_input_bytes_block_reuse_and_execution(pending_plan):
    request, catalog = pending_plan
    Path(request["tasks"][0]["inputs"]["raw"]["path"]).write_bytes(b"changed image")
    assert all(x["action"] == "BLOCKED_MISSING_INPUT" for x in reuse.plan(request, catalog)["tasks"])


@pytest.fixture
def sequence_inputs(tmp_path):
    source, weights, policy, cfg = (tmp_path / p for p in ("images/track/val", "fixed.pt", "policy.json", "config.json"))
    for name in ("dev1", "dev2", "final1"):
        directory = source / name
        directory.mkdir(parents=True)
        for i in range(2):
            Image.new("RGB", (64, 32), (20*i, 0, 0)).save(directory / f"{i}.jpg")
    weights.write_bytes(b"detector dummy")
    write_json(policy, {"version": 1, "train": ["train1"], "development": ["dev1", "dev2"], "final": ["final1"]})
    write_json(cfg, {"device": "cpu", "fps": 5, "run_profile": "no-appearance", "event_audit": True,
                     "detector": {"weights": str(weights), "class_space": "coco"},
                     "tracker": {"association": "iou", "max_features": 0}})
    binding = seq.scope(source, load_config(cfg), policy)
    return source, policy, cfg, binding


def test_resumable_cache_and_track_shards_merge(sequence_inputs, tmp_path, monkeypatch):
    source, policy, cfg, binding = sequence_inputs
    loads = []

    class FakeDetector:
        def __init__(self, *_):
            loads.append("detector")

        def predict(self, frames, resolution):
            return [[box(2)] for _ in frames]

    monkeypatch.setattr(seq, "cache_detections", lambda args, config: cache_detections(args, config, FakeDetector))
    cache_root, track_root = tmp_path / "cache", tmp_path / "track"

    def job(sequence, cache=False):
        return Namespace(source=source, policy=policy, config=cfg, sequence=sequence,
                         output=(track_root if cache else cache_root) / f"{sequence}.jsonl",
                         cache=cache_root / f"{sequence}.jsonl" if cache else None, capture_detector_input=False)

    assert seq.sequence_job(job("dev1"), binding) == "COMPUTED"
    assert seq.sequence_job(job("dev1"), binding) == "REUSED"
    scope_path, schedule_path = tmp_path / "scope.json", tmp_path / "dag.json"
    write_json(scope_path, binding)
    seq.schedule(Namespace(source=source, policy=policy, config=cfg, binding=scope_path, cache_dir=None,
                           origin_sha256=None, output=schedule_path, shards_dir=cache_root), binding)
    scheduled = read_json(schedule_path)
    assert scheduled["sequences"] == {"dev1": "REUSE", "dev2": "GPU_DETECT"}
    assert [task["id"] for task in scheduled["tasks"]] == ["detection_cache-dev2"]
    assert seq.sequence_job(job("dev2"), binding) == "COMPUTED"
    assert len(loads) == 2
    b1 = tmp_path / "b1.json"
    alt = read_json(cfg)
    alt["tracker"]["geometry_recovery"] = True
    write_json(b1, alt)
    seq.admissible(job("dev1").output, binding, "dev1", "detection_cache", b1, None)
    inputs, deps = tmp_path / "shards.json", tmp_path / "dep.json"
    for name in ("dev1", "dev2"):
        assert seq.sequence_job(job(name, True), binding) == "COMPUTED"
    write_json(inputs, {name: str(job(name, True).output) for name in ("dev1", "dev2")})
    write_json(deps, {name: reuse.digest(job(name).output) for name in ("dev1", "dev2")})
    result = tmp_path / "merged.jsonl"
    seq.merge(Namespace(shards=inputs, dependencies=deps, output=result, config=cfg, kind="tracks"), binding)
    header, *rows = list(read_lines(result))
    assert header["manifest"]["evaluation_scope"]["sequences"] == ["dev1", "dev2"]
    assert [(f["frame"]["sequence"], f["tracks"][0]["track_id"]) for f in rows] == [
        ("dev1", 1), ("dev1", 1), ("dev2", 1), ("dev2", 1)]
    receipt = seq.receipt_path(job("dev2", True).output)
    changed = read_json(receipt)
    changed["producer_git_sha"] = "0" * 40
    write_json(receipt, changed)
    with pytest.raises(ValueError, match="Mixed tracker producers"):
        seq.merge(Namespace(shards=inputs, dependencies=deps, output=tmp_path / "mixed.jsonl",
                            config=cfg, kind="tracks"), binding)
    damaged = job("dev1").output
    damaged.write_bytes(damaged.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        seq.sequence_job(job("dev1"), binding)
    assert len(loads) == 2
    with pytest.raises(ValueError, match="outside"):
        seq.sequence_job(job("final1"), binding)


def test_historical_projection_resumes_matching_shard_and_rejects_corruption(sequence_inputs, tmp_path, monkeypatch):
    source, policy, cfg, binding = sequence_inputs

    class Tiny:
        def __init__(self, *_):
            pass

        def predict(self, frames, resolution):
            return [[box(2)] for _ in frames]

    monkeypatch.setattr(seq, "cache_detections", lambda args, config: cache_detections(args, config, Tiny))
    parent = tmp_path / "original.jsonl"
    seq.sequence_job(Namespace(sequence="dev1", config=cfg, policy=policy, source=source, output=parent,
                               cache=None, capture_detector_input=False), binding)
    header, *rows = read_lines(parent)
    origin = reuse.digest(parent)
    resumed = tmp_path / "resumed.jsonl"
    resumed.write_bytes(parent.read_bytes())
    body_sha = reuse.digest(resumed)
    seq.project_historical_shard(resumed, header, rows, binding, "dev1", cfg, origin)
    assert resumed.with_suffix(".jsonl.pin.json").is_file()
    proof = seq.receipt_path(resumed)
    proof_sha = reuse.digest(proof)
    seq.project_historical_shard(resumed, header, rows, binding, "dev1", cfg, origin)
    assert reuse.digest(resumed) == body_sha and reuse.digest(proof) == proof_sha
    damaged = tmp_path / "damaged.jsonl"
    damaged.write_bytes(resumed.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        seq.project_historical_shard(damaged, header, rows, binding, "dev1", cfg, origin)
    assert not damaged.with_suffix(".jsonl.pin.json").exists()
    assert not seq.receipt_path(damaged).exists()


def test_live_capture_replays_exact_boxes_then_oracle_changes_only_id(sequence_inputs, tmp_path, monkeypatch):
    source, policy, cfg_path, binding = sequence_inputs
    cfg = load_config(cfg_path)
    live = tmp_path / "live.jsonl"
    scope = {"role": "development", "sequences": list(binding["sequences"]), "policy_sha256": reuse.digest(policy)}

    class Tiny:
        def __init__(self, *_):
            pass

        def predict(self, frames, resolution):
            # Traffic light is removed before tracking. The capture preserves its raw detector box.
            return [[box(2), box(28, cls=8)] for _ in frames]

    live_args = Namespace(source=str(source), source_kind="mot", output=live, cache=None, debug=False, video=None,
                          evaluation_scope=scope, measure_source_identity=True, capture_mot_detections=True)
    live_result = infer(live_args, cfg, detector_factory=Tiny)
    assert live_result["measurement_mode"] == "offline"
    cache_dir = tmp_path / "cache"
    seq.extract_live(Namespace(config=cfg_path, live=live, live_sha256=reuse.digest(live),
                               source=source, output=cache_dir), binding)
    cache = cache_dir / "dev1.jsonl"
    cached = list(read_lines(cache))
    assert [item["class_id"] for item in cached[1]["detections"]] == [0, 8]
    out = tmp_path / "replay.jsonl"
    seq.sequence_job(Namespace(sequence="dev1", config=cfg_path, policy=policy, cache=cache, source=source,
                               output=out, capture_detector_input=False), binding)
    assert [row["tracks"] for row in list(read_lines(out))[1:]] == [
        row["tracks"] for row in list(read_lines(live))[1:] if row["frame"]["sequence"] == "dev1"]
    gt = tmp_path / "gt"
    for name in scope["sequences"]:
        write_json(gt / f"{name}.json", [
            {"name": f"{i}.jpg", "frameIndex": i, "labels": [
                {"id": "human", "category": "pedestrian", "box2d": {"x1": 2, "y1": 0, "x2": 20, "y2": 18}}]}
            for i in range(2)
        ])
    with pytest.raises(ValueError, match="score floor"):
        diagnostic.threshold_diagnostic(Namespace(cache=cache, pin=cache.with_suffix(".jsonl.pin.json"),
                                                   cache_sha256=reuse.digest(cache), policy=policy, thresholds=[.001]))
    shard_list, dependencies, merged = (tmp_path / name for name in ("shards.json", "deps.json", "all.cache.jsonl"))
    write_json(shard_list, {name: str(cache_dir / f"{name}.jsonl") for name in scope["sequences"]})
    write_json(dependencies, {name: reuse.digest(live) for name in scope["sequences"]})
    seq.merge(Namespace(shards=shard_list, dependencies=dependencies, output=merged, config=cfg_path,
                        kind="detection_cache"), binding)
    detection_report = tmp_path / "thresholds.json"
    diagnostic.threshold_diagnostic(Namespace(cache=merged, pin=merged.with_suffix(".jsonl.pin.json"),
        cache_sha256=reuse.digest(merged), policy=policy, thresholds=[.25, .95], output=detection_report,
        gt=gt, tracks=live, tracks_sha256=reuse.digest(live), high=.5))
    counts = read_json(detection_report)["counts"]
    assert counts["candidate/0.25/all"]["matched_iou"] == 4
    assert counts["tracking/transition/first"]["gt"] == 2
    archive = os.environ.get("DRIVESENSE_TEST_TRACKEVAL_ARCHIVE")
    evaluator = importlib.util.find_spec("trackeval")
    if not archive or evaluator is None:
        pytest.skip("Official pinned TrackEval archive needed for controlled Oracle integration")
    result = tmp_path / "oracle"
    diagnostic.oracle(Namespace(tracks=live, tracks_sha256=reuse.digest(live), policy=policy, gt=gt, output=result,
                                trackeval_root=Path(evaluator.origin).resolve().parents[1],
                                trackeval_archive=Path(archive)))
    left, right = (list(read_lines(path))[1:] for path in (live, result / "O1.identity-only.tracks.jsonl"))
    assert any(a["tracks"] != b["tracks"] for a, b in zip(left, right, strict=True))
    for a, b in zip(left, right, strict=True):
        assert {k: v for k, v in a.items() if k != "tracks"} == {k: v for k, v in b.items() if k != "tracks"}
        assert [{k: v for k, v in t.items() if k != "track_id"} for t in a["tracks"]] == [
            {k: v for k, v in t.items() if k != "track_id"} for t in b["tracks"]]
    assert read_json(result / "O1.mot.json")["run_provenance"]["oracle"]["non_deployable"]
    from drivesense import evaluation

    original = evaluation.evaluate_mot
    evaluated = []

    def evaluate_only_oracles(args):
        evaluated.append(args.predictions.name)
        return original(args)

    monkeypatch.setattr(evaluation, "evaluate_mot", evaluate_only_oracles)
    archived = result / "O0.mot.json"
    gt_index = tmp_path / "labels-proof.json"
    write_json(gt_index, read_json(archived)["annotation_sha256"])
    reuse_output = tmp_path / "oracle-reuse"
    diagnostic.oracle(Namespace(tracks=live, tracks_sha256=reuse.digest(live), policy=policy, gt=gt,
                                output=reuse_output, trackeval_root=Path(evaluator.origin).resolve().parents[1],
                                trackeval_archive=Path(archive), o0_mot=archived, o0_mot_sha256=reuse.digest(archived),
                                gt_index=gt_index, gt_index_sha256=reuse.digest(gt_index)))
    assert evaluated == ["O1.identity-only.tracks.jsonl", "O2.remove-unmatched.tracks.jsonl"]
    assert read_json(reuse_output / "O0.mot.json") == read_json(archived)
    assert read_json(reuse_output / "oracle.json")["fixed_prediction_set"] == diagnostic.oracle_geometry_digest(live)
