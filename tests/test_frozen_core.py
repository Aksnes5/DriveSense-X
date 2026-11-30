from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense import runtime
from drivesense.core import DetectorConfig, ExperimentConfig, read_lines
from drivesense.datasets.common import write_json
from drivesense.evaluation import mot_prediction
from drivesense.events import evaluate_events
from drivesense.experiments import core_evidence, resolve
from drivesense.routing import CrossArchitectureRouter
from drivesense.routing_fit import pareto
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig


BOX = (2, 2, 12, 12)


def test_motion_uncertainty_is_not_scaled_twice_and_far_alternatives_are_clear():
    tracker = AdaptiveTracker(TrackerConfig())
    tracker.update([Detection(BOX, .99, 2), Detection((10, 2, 20, 12), .98, 2)], 0)
    query = [Detection(BOX, .99, 2)]
    _, ranked = tracker._geometry(query, [0])
    assert len(ranked[0]) == 2
    assert all(pair.ambiguity == 0. for _, pair in ranked[0])
    tracker.update(query, .2)
    ambiguity, _, uncertainty = tracker.routing_observation()
    assert ambiguity == 0
    assert uncertainty > 0
    assert uncertainty == pytest.approx(np.mean([t.motion.uncertainty for t in tracker._tracks.values()]))


def test_scene_ambiguity_averages_best_candidates_without_erasing_a_tie():
    tracker = AdaptiveTracker(TrackerConfig())
    competing = Detection(BOX, .99, 2)
    clear = Detection((20, 20, 30, 30), .99, 0)
    tracker.update([competing, competing, clear], 0.)
    tracker.update([competing, clear], .2)
    assert tracker.routing_observation()[0] == pytest.approx(.5)


def test_router_distinguishes_startup_empty_and_confident_observations(tmp_path):
    light, heavy = tmp_path / "fake.pt", tmp_path / "fake.pth"
    light.write_bytes(b"mock light")
    heavy.write_bytes(b"mock heavy")
    cfg = ExperimentConfig(
        detector=DetectorConfig(weights=str(light)),
        routing={"strategy": "confidence", "enter_heavy": .35, "leave_heavy": .15, "switch_penalty": .01,
                 "dwell_frames": 1, "heavy": {"kind": "rfdetr", "rf_variant": "small", "weights": str(heavy)}},
    )
    router = CrossArchitectureRouter(cfg)
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    slot, decision = router.choose(image)
    assert slot == "light" and decision["prior_detection_empty"] is None
    router.observe([], 1024, 0.)
    slot, decision = router.choose(image)
    assert slot == "heavy"
    assert decision["prior_detection_empty"] is True and decision["features"][-1] == 1.
    router.observe([Detection(BOX, .99, 2)], 1024, 0.)
    slot, decision = router.choose(image)
    assert slot == "light"
    assert decision["prior_detection_empty"] is False and decision["features"][-1] == 0.


def image_source(root, num):
    root.mkdir(parents=True)
    for index in range(num):
        Image.new("RGB", (32, 32), (80, 100, index)).save(root / f"{index}.png")
    return root


def fake_clock(monkeypatch):
    time = [10.0]

    def advance(elapsed):
        time[0] += elapsed

    monkeypatch.setattr(runtime, "perf_counter", lambda: time[0])
    monkeypatch.setattr(runtime, "sleep", advance)
    return advance


def test_paced_replay_accounts_for_all_offered_frames(tmp_path, monkeypatch):
    images = image_source(tmp_path / "road", 4)
    advance = fake_clock(monkeypatch)
    called = []

    def predict(frames, _):
        index = frames[0].index
        called.append(index)
        advance(.23 if index == 0 else .02)
        return [[Detection(BOX, .9, 2)]]

    args = Namespace(source=str(images), source_kind="sequence", output=tmp_path / "tracks.jsonl",
                     cache=None, debug=False, video=None)
    cfg = ExperimentConfig(event_audit=True, replay_fps=10, replay_deadline_ms=100)
    result = runtime.infer(args, cfg, detector_factory=lambda *_: SimpleNamespace(predict=predict))
    assert called == [0, 2, 3]
    assert result["frame_counts"] == {"planned": 4, "processed": 3, "dropped": 1, "timely": 2, "late": 1, "timeouts": 2}
    assert result["measurement_mode"] == "paced_replay"
    assert result["offline_throughput_fps"] is result["cache_replay_fps"] is result["wall_fps"] is None
    rows = list(read_lines(args.output))[1:]
    assert [row["replay"]["status"] for row in rows] == ["late", "dropped", "timely", "timely"]
    assert [row["replay"]["scheduled_ms"] for row in rows] == pytest.approx([0, 100, 200, 300])
    assert [row["frame"]["index"] for row in rows] == [0, 1, 2, 3]
    assert not mot_prediction(rows[0], 0)["labels"]
    assert not mot_prediction(rows[1], 1)["labels"]
    assert len(mot_prediction(rows[2], 2)["labels"]) == 1


def test_full_crop_policy_reports_runtime_throttle(tmp_path, monkeypatch):
    images = image_source(tmp_path / "road", 2)
    advance = fake_clock(monkeypatch)
    checkpoint = tmp_path / "mock.pt"
    checkpoint.write_bytes(b"mock")
    monkeypatch.setattr(runtime, "create_encoder", lambda _: lambda frame, boxes: np.ones((len(boxes), 2)))

    def predict(frames, _):
        advance(.05)
        return [[Detection(BOX, .9, 2)] for frame in frames]

    args = Namespace(source=str(images), source_kind="sequence", output=tmp_path / "tracks.jsonl",
                     cache=None, debug=False, video=None)
    cfg = ExperimentConfig(encoder_checkpoint=str(checkpoint), tracker={"scheduler": "full"}, latency_budget_ms=10)
    result = runtime.infer(args, cfg, detector_factory=lambda *_: SimpleNamespace(predict=predict))
    assert result["measurement_mode"] == "offline" and result["offline_throughput_fps"] > 0
    assert result["appearance_coverage"] == {
        "eligible_crops": 2, "encoded_crops": 1, "skipped_by_cap": 1,
        "coverage": .5, "limited_frames_by_reason": {"previous_frame_latency": 1},
    }
    rows = list(read_lines(args.output))[1:]
    assert rows[1]["appearance_work"]["effective_crop_cap"] == 0
    assert rows[1]["appearance_work"]["limit_reasons"] == ["previous_frame_latency"]


def test_event_evaluation_distinguishes_miss_assignment_and_confirmation(tmp_path):
    from drivesense.datasets.common import json_line

    gt = tmp_path / "gt"
    gt.mkdir()
    label = {"category": "car", "id": "a", "box2d": dict(zip(("x1", "y1", "x2", "y2"), (2, 2, 11, 11)))}
    observations = [
        [], [label], [label], [label], [label], [label | {"attributes": {"occluded": True}}],
        [label], [label], [], [label],
    ]
    write_json(gt / "road.json", [{"name": f"{i}.png", "frameIndex": i, "labels": labels}
                                  for i, labels in enumerate(observations)])
    trace = tmp_path / "tracks.jsonl"
    meta = {"type": "tracks", "version": 1, "manifest": {
        "detection_attribution": 1, "source": {"kind": "mot"}, "config": {"frame_stride": 1},
        "evaluation_scope": {"role": "development", "sequences": ["road"]},
    }}
    rows = [meta]
    variants = {2: ("unassigned", None), 3: ("tentative", 9), 4: ("confirmed", 9),
                6: ("confirmed", 12), 7: ("confirmed", 9)}
    for i in range(len(observations)):
        row = {"frame": {"sequence": "road", "name": f"{i}.png", "index": i, "width": 32, "height": 32},
               "detections": [], "tracks": []}
        if i in variants:
            state, track_id = variants[i]
            row["detections"].append({"bbox": BOX, "class_id": 2, "state": state, "track_id": track_id})
            if state == "confirmed":
                row["tracks"].append({"bbox": BOX, "class_id": 2, "track_id": track_id})
        rows.append(row)
    trace.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    result = evaluate_events(Namespace(ground_truth=gt, predictions=trace, output=tmp_path / "report.json"))
    car = result["by_class"]["car"]
    first = car["newly_visible"]
    assert first["visible_observations"] == 4 and first["episodes"] == 1
    assert first["detector_miss"] == first["association_failure"] == first["confirmation_pending"] == 1
    assert first["detection_delay_1"] == first["track_delay_3"] == 1
    assert car["occlusion_marked_reappearance"]["reappearance_wrong_id_observations"] == 1
    assert car["occlusion_marked_reappearance"]["same_id_delay_1"] == 1
    assert car["visibility_gap_reappearance"]["detection_within_2_sequence_boundary"] == 1


def test_frozen_pair_controls_and_final_raw_evidence(tmp_path):
    cases = resolve(Path("configs/experiments.core.json"), Path("configs/mot.core.example.json"), None)
    quality = [item for item in cases if item["cache"]]
    assert len(quality) == 4
    assert all(item["config"]["detector"] == quality[0]["config"]["detector"] for item in quality)
    assert all(item["config"]["encoder_checkpoint"] == quality[0]["config"]["encoder_checkpoint"] for item in quality)
    assert {(item["config"]["tracker"]["scheduler"], item["config"]["tracker"]["association"]) for item in quality} == {
        ("full", "heuristic"), ("full", "learned"), ("ambiguity", "heuristic"), ("ambiguity", "learned"),
    }
    assert all(not item["config"]["routing"] for item in cases)
    val = tmp_path / "images" / "track" / "val"
    image_source(val / "dev", 1)
    final = image_source(val / "final", 1)
    gt = tmp_path / "labels"
    gt.mkdir()
    policy = {"train": {"train"}, "development": {"dev"}, "final": {"final"}}
    args = Namespace(source=val, ground_truth=gt)
    write_json(gt / "final.json", {"fixture": 1})
    sealed = core_evidence(args, policy)
    write_json(gt / "final.json", {"fixture": 2})
    assert core_evidence(args, policy)["labels_sha256"] != sealed["labels_sha256"]
    Image.new("RGB", (32, 32), (5, 6, 7)).save(final / "0.png")
    assert core_evidence(args, policy)["images_sha256"] != sealed["images_sha256"]


def test_pareto_never_mixes_paced_and_unpaced_modes(tmp_path):
    scope = {"role": "development"}
    contract = {"frames_sha256": "same"}
    counts = {"planned": 4, "processed": 3, "timely": 2, "late": 1, "dropped": 1, "timeouts": 2}
    shared = {"evaluation_scope": scope, "source_contract": contract, "mot": {"car": {"HOTA": .8}}}
    records = [
        {"case": "offline", "status": "passed", "result": shared | {
            "measurement_mode": "offline", "wall_fps": 12, "ready_to_result_latency": {"p95_ms": 25},
        }},
        {"case": "paced", "status": "passed", "result": shared | {
            "measurement_mode": "paced_replay", "wall_fps": None, "frame_counts": counts,
            "paced_replay": {"scheduled_to_result_latency": {"p95_ms": 150}},
        }},
    ]
    path = tmp_path / "results.json"
    write_json(path, records)
    args = Namespace(results=path, output=tmp_path / "frontier.json", mode="paced_replay", metric="car.HOTA")
    result = pareto(args)
    assert result["measurement_mode"] == "paced_replay"
    assert result["points"] == [{"case": "paced", "accuracy": .8, "scheduled_p95_ms": 150, "frame_counts": counts}]
