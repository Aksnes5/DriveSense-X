"""Synthetic V2 pipeline checks with the frozen V1 adapter as a control."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from drivesense.core import ExperimentConfig, runtime_manifest
from drivesense.experiments import resolve
from drivesense.runtime import infer
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.motion import CenterDistribution
from drivesense.v2.tracker import V2Tracker


IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


def det(x=4., confidence=.9, embedding=None):
    return Detection((x, 6., x + 12., 20.), confidence, 0, embedding)


def encode(_rgb, boxes):
    return np.tile(np.array([1., 0.], dtype=np.float32), (len(boxes), 1))


def test_evidence_profile_preserves_frozen_golden_output_and_v1_metadata():
    config = TrackerConfig(scheduler="ambiguity", memory_write="confirm")
    v1 = AdaptiveTracker(config)
    v2 = V2Tracker(config, options=V2Options(trace=True))
    steps = [[det()], [det(5)], [det(6, .2)], [], [det(8)]]
    actual_ids = []
    for tick, detections in enumerate(steps):
        kwargs = dict(timestamp=tick / 5, frame=IMAGE, encoder=encode)
        original, observed = v1.update(detections, **kwargs), v2.update(detections, **kwargs)
        assert observed == original
        assert v1.last_debug == v2.last_debug
        assert v1.last_detection_outcomes == v2.last_detection_outcomes
        assert v1.last_crop_counts == v2.last_crop_counts
        assert v1.memory_occupancy() == v2.memory_occupancy()
        assert asdict(v1.metrics) == asdict(v2.metrics)
        actual_ids.append([track.track_id for track in observed])
    assert actual_ids == [[1], [1], [1], [], [1]]
    assert "v2" not in runtime_manifest(ExperimentConfig())["config"]
    assert v2.last_action.after_geometry == ((1, 0),)
    assert v2.last_evidence[0].source_time == .8


def test_snapshot_preserves_rng_pending_bank_and_allocator_without_aliases():
    from drivesense.tracking.memory import MemoryItem

    tracker = V2Tracker(TrackerConfig(memory_write="confirm"), options=V2Options(trace=True, capture_training=True))
    tracker.update([det(embedding=np.array([1., 0.]))], 0.)
    state = tracker._tracks[1]
    state.memory.pending = MemoryItem(np.array([0., 1.]), .9, 0., .9, .9)
    state.memory_banks["archive"] = state.memory
    snap = tracker.snapshot_state()
    first, second = snap.fork(), snap.fork()
    first._tracks[1].motion.covariance[0, 0] = 100.
    first._tracks[1].memory.pending = None
    first._tracks[1].history.clear()
    first._tracks[1].memory.clear()
    first._next_id = 99
    assert first.rng.random() == second.rng.random() == tracker.rng.random()
    assert second._tracks[1].memory is second._tracks[1].memory_banks["archive"]
    assert second._tracks[1].memory is not tracker._tracks[1].memory
    assert second._tracks[1].motion.covariance[0, 0] != 100.
    assert second._tracks[1].memory.pending is not None
    assert len(tracker._tracks[1].history) == len(second._tracks[1].history) == 1
    assert tracker._next_id == second._next_id == 2


def test_missing_current_query_still_reads_history_in_v2_tracker():
    calls = []

    def score(matrix, query, history, valid, present, reason, relations):
        calls.append((query.copy(), valid.copy(), present.copy()))
        return np.full(len(matrix), .9, dtype=np.float32)

    score.embedding_dimension = score.temporal_slots = 2
    tracker = V2Tracker(TrackerConfig(association="learned"), score, options=V2Options(
        temporal="independent-mask", temporal_checkpoint="synthetic-test.pt", trace=True,
    ))
    tracker.update([det(embedding=np.array([1., 0.]))], 0.)
    output = tracker.update([det()], .2)
    assert output[0].track_id == 1
    query, valid, present = calls[-1]
    assert not query.any() and valid.any() and not present.any()
    assert tracker.last_evidence[0].appearance == "missing"
    assert tracker.temporal_visual_pairs == 1


def test_auxiliary_candidate_is_uncommitted_until_current_appearance_exists():
    class ControlledMotion:
        def predict(self, example):
            return CenterDistribution(np.array([42., 13.]), np.diag([9., 9.]), np.array([12., 14.]))

    tracker = V2Tracker(TrackerConfig(scheduler="full"), options=V2Options(motion="recovery", trace=True),
                        motion=ControlledMotion())
    tracker.update([det(embedding=np.array([1., 0.]))], 0.)
    tracker.update([det(embedding=np.array([1., 0.]))], .1)
    assert tracker.update([], .2) == []
    without, with_current = tracker.snapshot_state().fork(), tracker.snapshot_state().fork()
    missing = without.update([det(36.)], .3)
    measured = with_current.update([det(36.)], .3, IMAGE, encode)
    assert without.last_action.auxiliary_pending == with_current.last_action.auxiliary_pending == ((1, 0),)
    assert (1, 0) not in without.last_action.after_identity
    assert (1, 0) in with_current.last_action.after_identity
    assert [t.track_id for t in missing] == [2]
    assert [t.track_id for t in measured] == [1]


def test_fake_image_pipeline_emits_v2_events_and_keeps_legacy_protocol_boundary(tmp_path):
    class Detector:
        def predict(self, frames, resolution):
            return [[det()] if frame.index == 0 else [] for frame in frames]

    source = tmp_path / "sequence"
    source.mkdir()
    for index in range(2):
        Image.fromarray(IMAGE).save(source / f"{index:06d}.png")
    cfg = ExperimentConfig(v2=asdict(V2Options(trace=True, events=True, motion="shadow")))
    args = SimpleNamespace(source=str(source), source_kind="sequence", output=tmp_path / "tracks.jsonl",
                           cache=None, video=None, debug=False)
    stats = infer(args, cfg, detector_factory=lambda *_: Detector())
    import json
    rows = [json.loads(row) for row in args.output.read_text().splitlines()]
    assert rows[0]["manifest"]["v2"]["event_protocol"] == "drivesense-road-observability-v1"
    assert "detection_attribution" not in rows[0]["manifest"]
    assert rows[1]["v2_road_events"]["track_evidence"][0]["status"] == "observed"
    assert not rows[2]["detections"] and rows[2]["v2_motion"]["distributions"]
    assert rows[2]["tracks"] == []
    assert stats["frame_counts"]["planned"] == 2


def test_v2_experiment_plan_keeps_all_legacy_case_ids():
    root = Path(__file__).resolve().parents[1] / "configs"
    v2 = resolve(root / "experiments.v2.json", root / "mot.v2.example.json", None)
    assert len(v2) >= 18
    assert all(case["protocol"] == "drivesense-v2-research-v1" for case in v2)
    assert sum(not case["cache"] for case in v2) == 2
    for name, count in (("core", 7), ("refinement", 5)):
        old = resolve(root / f"experiments.{name}.json", root / "mot.core.example.json", None)
        assert len(old) == count
        assert all("v2" not in case["config"] for case in old)
