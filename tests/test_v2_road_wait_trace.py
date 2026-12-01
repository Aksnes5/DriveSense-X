"""Audit recorded waiting state independently of GT and catch false scheduler receipts."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense import runtime
from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2 import tracker as tracker_module
from drivesense.v2.config import V2Options
from drivesense.v2.road_crop_wait import audit_road_crop_wait
from drivesense.v2.road_lab import _linear_objective
from drivesense.v2.road_wait_lab import SEQUENCE, _fixture, export_evidence, main as lab_cli, run_wait_lab
from drivesense.v2.road_wait_trace import audit_wait_trace, main
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import CostProfile


@pytest.fixture
def streams(tmp_path):
    root = tmp_path / "logs"
    export_evidence(run_wait_lab(), root)
    return root / "static.tracks.jsonl", root / "bounded-wait.tracks.jsonl"


def test_exported_runtime_receipts_bind_physical_late_work_and_reset(streams, tmp_path, monkeypatch):
    _, path = streams
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["road_wait_trace", "--tracks", str(path), "--output", str(output), "--include-frames"])
    main()
    report = read_json(output)
    assert report["tracks_sha256"] == digest_file(path)["sha256"]
    assert report["evidence_level"] == "synthetic_contract_only"
    assert report["counts"]["offered_frames"] == 12
    assert report["counts"]["processed_frames"] == report["counts"]["encoded_crops"] == 11
    assert report["counts"]["encoded_on_late_frames"] == 1 and report["counts"]["priority_advancement_receipts"] == 6
    assert report["frames"][10]["wait"] is None
    assert not report["frames"][11]["wait"]["contiguous"]
    assert not any(row["preceding_denials"] for row in report["frames"][11]["wait"]["candidates"])
    assert report["native_frame_scope"] == "contiguous_through_each_logged_end"


def test_static_trace_cannot_support_wait_state_reconciliation(streams):
    with pytest.raises(ValueError, match="bounded-wait trace"):
        audit_wait_trace(streams[0])


def test_one_command_exports_a_complete_marked_casebook_bundle(tmp_path, monkeypatch):
    directory = tmp_path / "casebook"
    monkeypatch.setattr(sys, "argv", ["road_wait_lab", "--evidence-dir", str(directory), "--with-reports",
                                      "--output", str(directory / "walkthrough.md")])
    lab_cli()
    for item in ("bounded-wait-episodes", "paired-road", "service-curve", "failure-400ms", "crop-wait",
                 "sensitivity-report", "wait-transition-check"):
        report = read_json(directory / f"{item}.json")
        assert report["evidence_level"] == "synthetic_contract_only"
        assert report["synthetic_provenance"] == run_wait_lab()["protocol"]
    sensitivity = read_json(directory / "sensitivity-report.json")
    assert sensitivity["primary"]["pooled"]["decision"] == "insufficient_evidence"
    casebook = (directory / "casebook.md").read_text(encoding="utf-8")
    assert "SYNTHETIC_CONTRACT_ONLY" in casebook and "帧丢弃" in casebook
    assert "前八帧" in (directory / "walkthrough.md").read_text(encoding="utf-8")


def test_lab_does_not_publish_a_partial_bundle_on_output_collision(tmp_path, monkeypatch):
    directory = tmp_path / "casebook"
    monkeypatch.setattr(sys, "argv", ["road_wait_lab", "--evidence-dir", str(directory), "--with-reports",
                                      "--output", str(directory / "casebook.md")])
    with pytest.raises(SystemExit, match="2"):
        lab_cli()
    assert not directory.exists() and not list(tmp_path.glob(".road-wait-lab-*"))


def test_paired_wait_audit_is_independent_of_scheduler_wait_receipts(streams):
    static, candidate = streams
    truth = static.parent / "labels"
    paired = audit_road_crop_wait(static, candidate, truth, include_windows=True, require_wait_only_change=True)
    control = paired["input"]["fixed_comparison_contract"]["wait_only_control"]
    assert control["static_vs_bounded_wait"]
    steady = paired["cohorts"]["continuous_visible_reference"]["class:pedestrian"]
    joint = steady["paired_jointly_auditable_eligible"]
    assert joint["baseline"] == joint["candidate"] and joint["baseline"]["denominator"] == 47
    assert joint["baseline"]["encoded"] == 9
    assert max(map(int, steady["baseline"]["longest_observed_eligible_skip_run_distribution"])) == 6
    assert max(map(int, steady["candidate"]["longest_observed_eligible_skip_run_distribution"])) == 4
    rows = [json.loads(line) for line in candidate.read_text(encoding="utf-8").splitlines()]
    for row in rows[1:]:
        action = row["v2_evidence"]["action"]
        if action:
            action.pop("road_wait")
    without_receipts = candidate.with_name("without-wait-fields.jsonl")
    without_receipts.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    independent = audit_road_crop_wait(static, without_receipts, truth, include_windows=True, require_wait_only_change=True)
    assert independent["cohorts"] == paired["cohorts"] and independent["windows"] == paired["windows"]


@pytest.mark.parametrize("different", ["cap", "weights"])
def test_strict_wait_pair_rejects_changed_crop_limit_or_value_checkpoint(streams, different):
    static, candidate = streams
    rows = [json.loads(line) for line in candidate.read_text(encoding="utf-8").splitlines()]
    manifest = rows[0]["manifest"]
    if different == "cap":
        manifest["config"]["tracker"]["max_features"] = 2
    else:
        manifest["models"]["v2_value_checkpoint"]["sha256"] = "f" * 64
    candidate.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="differs in more than reservation ordering"):
        audit_road_crop_wait(static, candidate, static.parent / "labels", require_wait_only_change=True)


def test_native_paced_runtime_advances_wait_only_in_processed_frames(tmp_path, monkeypatch):
    source = tmp_path / "cam"
    sequence = source / "clip"
    sequence.mkdir(parents=True)
    for index in range(6):
        Image.new("RGB", (120, 45)).save(sequence / f"{index:03d}.png")
    now = [100.]

    def advance(seconds):
        now[0] += seconds

    def encode(_rgb, boxes):
        advance(.006)
        return np.tile([1., 0.], (len(boxes), 1)).astype(np.float32)

    category = TRACK_CLASSES.index("pedestrian")
    detections = [Detection((5, 5, 21, 34), .96, category, quality=.1),
                  Detection((69, 5, 85, 34), .82, category, quality=.1)]

    class Detector:
        def predict(self, frames, _resolution):
            advance(.31 if frames[0].index == 2 else .004)
            return [detections] * len(frames)

    monkeypatch.setattr(runtime, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runtime, "sleep", advance)
    monkeypatch.setattr(runtime, "create_encoder", lambda _: encode)
    monkeypatch.setattr(tracker_module, "perf_counter", lambda: now[0])
    paths = {}
    for name in ("detector.pt", "encoder.pt", "value.json", "cost.json"):
        path = tmp_path / name
        path.write_text("local fixture digest only\n", encoding="utf-8")
        paths[name] = str(path)
    signature = "f" * 64
    options = V2Options(crop_policy="value", cost_profile=paths["cost.json"], value_checkpoint=paths["value.json"],
                        vru_reserve=1, vru_reserve_policy="bounded-wait", trace=True, allow_synthetic_cost=True)
    tracking = TrackerConfig(max_features=1, min_feature_quality=.9)
    profile = CostProfile(signature, "synthetic", ((1, 2.),), ((1, 1),))
    tracker = V2Tracker(tracking, options=options, cost=profile,
                        value=SimpleNamespace(signature=signature, predict=lambda features: features[6]))
    tracker.expected_value_signature = tracker.expected_cost_signature = signature
    tracker.value_provenance = None
    cfg = ExperimentConfig(detector=DetectorConfig(weights=paths["detector.pt"]), encoder_checkpoint=paths["encoder.pt"],
                           tracker=asdict(tracking), v2=asdict(options), fps=5, replay_fps=5., replay_deadline_ms=80.,
                           event_audit=True)
    output = tmp_path / "tracks.jsonl"
    scope = {"role": "development", "policy_sha256": "c" * 64, "sequences": ["clip"]}
    args = SimpleNamespace(source=str(source), source_kind="mot", output=output, cache=None, video=None, debug=False,
                           evaluation_scope=scope, expected_modules={"v2_wait_priority_applied": True})
    result = runtime.infer(args, cfg, detector_factory=lambda *_: Detector(), tracker=tracker)
    assert result["frame_counts"]["dropped"] == result["frame_counts"]["late"] == 1
    proof = audit_wait_trace(output, include_frames=True)
    assert proof["counts"]["encoded_crops"] == proof["counts"]["timely_frames"] == 4
    assert proof["frames"][2]["delivery"] == "late"
    assert proof["frames"][3]["delivery"] == "dropped"
    assert not proof["frames"][4]["wait"]["contiguous"]
    assert proof["counts"]["priority_advancement_receipts"] == 1


def test_registered_wait_pair_can_replay_one_pinned_cache_through_normal_runtime(tmp_path, monkeypatch):
    src = tmp_path / "rgb"
    images = src / SEQUENCE
    images.mkdir(parents=True)
    observations = [_fixture(index) for index in range(8)]
    for frame, _, _ in observations:
        Image.fromarray(frame.image).save(images / frame.name)
    truth = tmp_path / "truth"
    write_json(truth / f"{SEQUENCE}.json", [row[2] for row in observations])
    weights, encoder, value_path, cost_path = (tmp_path / name for name in ("detector.pt", "encoder.pt", "value.json", "cost.json"))
    weights.write_bytes(b"detector fixture bytes only")
    encoder.write_bytes(b"encoder fixture bytes only")
    signature = "e" * 64
    value = _linear_objective(signature, {"confidence": 1.})
    cost = CostProfile(signature, "synthetic", ((1, 1.),), ((1, 1),))
    write_json(value_path, value.to_dict())
    write_json(cost_path, cost.to_dict())
    options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint=str(value_path),
                        cost_profile=str(cost_path), vru_reserve=1, trace=True, allow_synthetic_cost=True)
    tracking = TrackerConfig(max_features=1, min_feature_quality=1.)
    shared = ExperimentConfig(detector=DetectorConfig(weights=str(weights)), encoder_checkpoint=str(encoder),
                              tracker=asdict(tracking), v2=asdict(options), fps=5, event_audit=True)

    class FixtureDetector:
        def predict(self, frames, _resolution):
            return [observations[frame.index][1] for frame in frames]

    cache = tmp_path / "detector-cache.jsonl"
    pinned = runtime.cache_detections(SimpleNamespace(source=str(src), source_kind="mot", output=cache), shared,
                                      detector_factory=lambda *_: FixtureDetector())
    monkeypatch.setattr(runtime, "create_encoder", lambda _: lambda _rgb, boxes: np.tile([1., 0.], (len(boxes), 1)))
    scope = {"role": "development", "policy_sha256": "b" * 64, "sequences": [SEQUENCE]}
    paths = []
    for policy in ("static", "bounded-wait"):
        path = tmp_path / f"{policy}.jsonl"
        active = replace(options, vru_reserve_policy=policy)
        tracker = V2Tracker(tracking, options=active, value=value, cost=cost)
        tracker.expected_value_signature = tracker.expected_cost_signature = signature
        tracker.value_provenance = None
        args = SimpleNamespace(source=str(src), source_kind="mot", output=path, cache=cache,
                               cache_pin=Path(pinned["pin"]), video=None, debug=False, evaluation_scope=scope,
                               measure_source_identity=True)
        runtime.infer(args, replace(shared, v2=asdict(active)), tracker=tracker)
        paths.append(path)
    paired = audit_road_crop_wait(*paths, truth, require_wait_only_change=True, include_windows=True)
    assert paired["measurement_mode"] == "cache_replay"
    assert paired["input"]["fixed_comparison_contract"]["cache_sha256"] == pinned["sha256"]
    assert paired["input"]["frames_with_ordered_detector_rows_verified_in_both"] == 8
    assert audit_wait_trace(paths[1])["counts"]["priority_advancement_receipts"] > 0


@pytest.mark.parametrize(("fault", "expected"), [
    ("gap", "continuity"), ("carry", "stale or uncommitted"), ("advanced", "lacks carried wait"),
    ("wrong_id", "actual crop or committed association"), ("extra_edge", "unique pre-association predecessor"),
    ("omit", "recorded priority candidates"), ("hard_cap", "hard crop or road"), ("sealed_total", "sealed native frame"),
])
def test_tampered_receipts_are_never_treated_as_verified(streams, fault, expected):
    _, path = streams
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    frame = rows[3]
    action = frame["v2_evidence"]["action"]
    candidates = action["road_wait"]["candidates"]
    if fault == "gap":
        rows[12]["v2_evidence"]["action"]["road_wait"]["contiguous"] = True
    elif fault == "carry":
        candidates[1]["preceding_denials"] = 0
    elif fault == "advanced":
        candidates[0]["advanced_by_wait"] = True
    elif fault == "wrong_id":
        frame["detections"][1]["assignment"] = "new"
    elif fault == "extra_edge":
        action["auxiliary_pending"].append([1, 1])
    elif fault == "omit":
        candidates.pop()
    elif fault == "hard_cap":
        action["budget"] = 0
    else:
        rows[0]["manifest"]["evaluation_scope"]["core_evidence"] = {"frames_per_sequence": {"scripted-pedestrian-queue": 13}}
    path.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match=expected):
        audit_wait_trace(path)
