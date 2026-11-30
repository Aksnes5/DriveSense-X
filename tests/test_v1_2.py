from argparse import Namespace
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense.cache_contract import detector_contract
from drivesense.core import DetectorConfig, ExperimentConfig, Frame, load_config
from drivesense.datasets.bdd100k import DET_CLASSES
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.experiments import resolve
from drivesense.gates import require_tracking_inputs, validate_modules
from drivesense.learning.foundation import pool_tokens, token_layout
from drivesense.prototypes import feature_boxes, mask_box
from drivesense.rf_detr import RFDETRDetector, prepare
from drivesense.routing import CrossArchitectureRouter, ROUTER_FORMAT, SIGNALS
from drivesense.routing_fit import fit, pareto
from drivesense.runtime import infer, cache_detections
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.tracking.memory import AppearanceMemory
from drivesense.tracking.temporal import temporal_pair


def routes(root, strategy="periodic", **extra):
    light, heavy = root / "fake.pt", root / "fake.pth"
    light.write_bytes(b"fake-cnn")
    heavy.write_bytes(b"fake-transformer")
    return ExperimentConfig(
        detector=DetectorConfig(weights=str(light)),
        tracker={"association": "iou"}, run_profile="detector-control",
        routing={"heavy": {"kind": "rfdetr", "rf_variant": "small", "weights": str(heavy), "resolution": 512},
                 "strategy": strategy, "dwell_frames": 1, "refresh_interval": 2, **extra},
    )


@pytest.mark.parametrize("mode", ["fixed-light", "fixed-heavy", "periodic", "confidence", "scene", "uncertainty", "budget"])
def test_causal_router_modes(tmp_path, mode):
    cfg = routes(tmp_path, mode, enter_heavy=.35, leave_heavy=.15, switch_penalty=.02)
    router = CrossArchitectureRouter(cfg)
    img = np.zeros((16, 32, 3), dtype=np.uint8)
    slot, info = router.choose(img)
    assert slot == ("heavy" if mode == "fixed-heavy" else "light")
    assert info["features"][:6] == [0.] * 6
    router.observe([Detection((0, 0, 1, 1), .1, 2)] * 40, 512, 1., (1., 1., 1.))
    slot, info = router.choose(img)
    assert slot == ("light" if mode == "fixed-light" else "heavy")
    assert info["features"][0] == 1
    if mode == "fixed-heavy":
        with pytest.raises(ValueError, match="memory floor"):
            router.choose(img, pressure=True)
    else:
        assert router.choose(img, pressure=True)[0] == "light"


def test_native_rf_adapter_batch_geometry_and_precision(tmp_path):
    specs = DetectorConfig(kind="rfdetr", rf_variant="small", resolution=512, class_space="bdd", max_detections=1)
    fake = SimpleNamespace(class_names=list(DET_CLASSES))
    frame = Frame("test", 0, "frame.png", 0., np.zeros((16, 24, 3), dtype=np.uint8))

    def predict(images, **kwargs):
        assert all(img is frame.image for img in images)
        assert kwargs == {"threshold": .1, "shape": (256, 256), "include_source_image": False}
        output = SimpleNamespace(xyxy=[[-4, 9, 15, 20], [2, 2, 3, 3]], confidence=[.8, .2], class_id=[2, 1])
        return [output] * len(images)

    fake.predict = predict
    detector = RFDETRDetector(specs, tmp_path / "unused.pth", "cpu", "fp32", model_factory=lambda *_: fake)
    batch = detector.predict([frame, frame], 256)
    assert batch == [[Detection((0., 9., 15., 16.), .8, 2)]] * 2
    with pytest.raises(ValueError, match="multiple of 32"):
        detector.predict([frame], 350)
    with pytest.raises(ValueError, match="forced FP16"):
        RFDETRDetector(specs, None, "cuda:0", "fp16", model_factory=lambda *_: fake)


def test_rf_cache_and_single_detector_per_live_frame(tmp_path):
    cfg = routes(tmp_path)
    images = tmp_path / "images"
    images.mkdir()
    for i in range(7):
        Image.new("RGB", (32, 16), (10 + i, 30, 50)).save(images / f"{i}.png")
    calls = []

    def factory(detector, _weights, _device, _precision):
        def predict(frames, _resolution):
            calls.extend((frame.index, detector.kind) for frame in frames)
            return [[Detection((1, 1, 12, 10), .95, 2)] for _ in frames]
        return SimpleNamespace(predict=predict)

    args = Namespace(source=str(images), source_kind="sequence", output=tmp_path / "tracks.jsonl",
                     cache=None, video=None, debug=False, expected_switches=True)
    result = infer(args, cfg, detector_factory=factory)
    assert [i for i, _ in calls] == list(range(7))
    assert set(kind for _, kind in calls) == {"yolo", "rfdetr"}
    assert result["model_switches"] > 0 and result["foundation_detector_calls"] > 0
    assert result["routing_overhead"]["count"] == 7
    assert result["detector_cold_load_latency"]["count"] == 2
    assert result["wall_fps"] > 0 and result["cache_replay_fps"] is None
    with pytest.raises(ValueError, match="evaluated live"):
        detector_contract(cfg, args)

    rf = DetectorConfig(**cfg.routing["heavy"])
    config = replace(cfg, routing={}, detector=rf)
    path = tmp_path / "fixed.jsonl"
    fixed_args = Namespace(**(vars(args) | {"output": path, "expected_switches": False}))
    cache_detections(fixed_args, config, detector_factory=factory)
    replay_args = Namespace(**(vars(args) | {"output": tmp_path / "replay.jsonl", "cache": path, "expected_switches": False}))
    replay = infer(replay_args, config)
    assert replay["wall_fps"] is None and replay["cache_replay_fps"] > 0
    Path(rf.weights).write_bytes(b"changed")
    replay_args.output = tmp_path / "failed.jsonl"
    with pytest.raises(ValueError, match="identity|weights"):
        infer(replay_args, config)
    assert not replay_args.output.exists()


def test_light_heavy_fitting_rejects_final_rows_before_reading_gt(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["t"], "development": ["d"], "final": ["f"]})
    fixed = {}
    for slot in ("light", "heavy"):
        path = tmp_path / f"{slot}.jsonl"
        header = {"type": "tracks", "version": 1, "manifest": {"config": {"routing": {"strategy": f"fixed-{slot}"},
                  "frame_stride": 1}, "source": {"kind": "mot"}, "effective_modules": {"routing": f"fixed-{slot}"},
                  "evaluation_scope": {"role": "final", "sequences": ["f"], "policy_sha256": digest_file(policy)["sha256"]}}}
        path.write_text(json.dumps(header) + "\n", encoding="utf-8")
        fixed[slot] = path
    with pytest.raises(ValueError, match="cannot read final"):
        fit(Namespace(**fixed, split_policy=policy, ground_truth=tmp_path / "absent",
                      output=tmp_path / "router.json", cost_weight=.01, reference_ms=30, l2=.01))


def test_learned_route_trains_with_matching_causal_traces(tmp_path):
    cfg = routes(tmp_path, "fixed-light")
    identities = CrossArchitectureRouter(cfg).identities
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["road"], "development": ["dev"], "final": ["final"]})
    scope = {"role": "train", "sequences": ["road"], "policy_sha256": digest_file(policy)["sha256"]}
    truth = tmp_path / "gt"
    truth.mkdir()
    gt = [{"name": f"{i}.jpg", "labels": [{"id": 1, "category": "car",
           "box2d": {"x1": 100, "y1": 100, "x2": 199, "y2": 199}}]} for i in range(6)]
    write_json(truth / "road.json", gt)
    traces = {}
    for slot in ("light", "heavy"):
        header = {"type": "tracks", "version": 1, "manifest": {
            "config": {"routing": {"strategy": f"fixed-{slot}"}, "frame_stride": 1, "precision": "fp32"},
            "source": {"kind": "mot"}, "effective_modules": {"routing": f"fixed-{slot}"},
            "routing_detectors": identities, "evaluation_scope": scope, "routing_signal_schema": ROUTER_FORMAT,
        }}
        rows = [header]
        for i in range(6):
            found = (i % 2 == 0) == (slot == "light")
            rows.append({
                "frame": {"sequence": "road", "name": f"{i}.jpg", "index": i, "width": 1280, "height": 720},
                "rgb_sha256": f"{i:064x}", "compute_ms": 3. if slot == "light" else 12.,
                "detector": {"name": slot, "model_sha256": identities[slot]["sha256"], "cold_load_ms": 0.,
                             "routing": {"features": [float(i % 2)] * len(SIGNALS)}},
                "tracks": [{"bbox": [100, 100, 200, 200], "class_id": 2}] if found else [],
            })
        traces[slot] = tmp_path / f"{slot}.jsonl"
        traces[slot].write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    artifact = tmp_path / "router.json"
    result = fit(Namespace(**traces, split_policy=policy, ground_truth=truth, output=artifact,
                           cost_weight=.1, reference_ms=30., l2=.01))
    assert result["pairs"] == 12 and result["heavy_targets"] == 6
    assert CrossArchitectureRouter(replace(cfg, routing=cfg.routing | {
        "strategy": "learned", "checkpoint": str(artifact),
    })).weights[0] > 0
    Path(cfg.routing["heavy"]["weights"]).write_bytes(b"bad identity")
    with pytest.raises(ValueError, match="incompatible"):
        CrossArchitectureRouter(replace(cfg, routing=cfg.routing | {"strategy": "learned", "checkpoint": str(artifact)}))


def test_pareto_excludes_cache_and_rejects_mismatched_cadence(tmp_path):
    def row(name, accuracy, latency, *, fps=5, cache=False):
        return {"status": "passed", "case": name, "result": {"wall_fps": None if cache else 100,
                "mot": {"COMBINED": {"HOTA": accuracy}}, "ready_to_result_latency": {"p95_ms": latency},
                "source_contract": {"fps": fps}, "evaluation_scope": {"role": "development"}}}

    summary = tmp_path / "results.json"
    rows = [row("a", 60, 5), row("b", 70, 10), row("c", 65, 12), row("cache", 90, 1, cache=True)]
    args = Namespace(results=summary, output=tmp_path / "frontier.json", metric="COMBINED.HOTA")
    write_json(summary, rows)
    assert [p["case"] for p in pareto(args)["pareto"]] == ["a", "b"]
    write_json(summary, rows + [row("bad", 100, 1, fps=2)])
    with pytest.raises(ValueError, match="cadence"):
        pareto(args)


def test_foundation_geometry_masks_and_disjoint_memory():
    rows, cols, first = token_layout(32, 48, SimpleNamespace(patch_size=16, num_register_tokens=2))
    tokens = np.arange(18, dtype=np.float32).reshape(1, 9, 2)
    assert (rows, cols, first) == (2, 3, 3)
    np.testing.assert_array_equal(pool_tokens(tokens, rows, cols, first, "cls", 1), tokens[:, 0])
    np.testing.assert_array_equal(pool_tokens(tokens, rows, cols, first, "patch-mean", 1), tokens[:, 3:].mean(axis=1))
    np.testing.assert_array_equal(pool_tokens(tokens, rows, cols, first, "roi-patches", .4), tokens[:, 4])
    with pytest.raises(ValueError, match="patch"):
        token_layout(31, 48, SimpleNamespace(patch_size=16))

    memory = AppearanceMemory(policy="fifo")
    memory.admit([1, 0], 1., 2.)
    q, history, mask = temporal_pair(
        memory.items, [0, 1], 3., 3, 2, [(1., (0, 0, 4, 4)), (2., (2, 0, 6, 4))],
    )
    np.testing.assert_array_equal(q, [0, 1])
    np.testing.assert_array_equal(mask, [True, False, False])
    np.testing.assert_array_equal(history[0, :2], [1, 0])
    assert history[0, 2] == .5
    assert history[0, -2] == .5
    assert not temporal_pair(memory.items, None, 3., 3, 2)[2].any()

    tracker = AdaptiveTracker(TrackerConfig(confirm_hits=1, association="heuristic"))
    d = Detection((1, 1, 12, 10), .95, 2, embedding=[1, 0])
    a, = tracker.update([d], 0)
    tracker.select_appearance_space("refresh")
    b, = tracker.update([replace(d, embedding=[0, 1, 0])], .2)
    tracker.select_appearance_space("primary")
    c, = tracker.update([d], .4)
    assert a.track_id == b.track_id == c.track_id
    assert tracker._tracks[a.track_id].memory.items[0].embedding.shape == (2,)


def test_temporal_scorer_consumes_only_past_valid_tokens():
    calls = []

    def score(features, query, history, valid):
        calls.append((query.copy(), history.copy(), valid.copy()))
        return np.full(len(features), .95, dtype=np.float32)

    score.temporal_slots = 3
    score.embedding_dimension = 2
    tracker = AdaptiveTracker(TrackerConfig(association="learned", confirm_hits=1), scorer=score)
    first = Detection((1, 1, 12, 10), .95, 2, embedding=[1., 0.])
    second = replace(first, embedding=[.8, .6])
    tr, = tracker.update([first], 0.)
    assert not calls
    observed, = tracker.update([second], .2)
    assert observed.track_id == tr.track_id
    q, h, mask = calls[0]
    np.testing.assert_allclose(q[0], [.8, .6])
    np.testing.assert_array_equal(h[0, 0, :2], [1., 0.])
    np.testing.assert_array_equal(mask[0], [True, False, False])
    assert tracker.temporal_visual_pairs == 1


def test_rf_bdd_converter_and_split_contract(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["a"], "development": ["b"], "final": ["c"]})
    source = tmp_path / "yolo"
    for part, img in (("train", "a"), ("val", "b")):
        (source / "images" / part).mkdir(parents=True)
        (source / "labels" / part).mkdir(parents=True)
        Image.new("RGB", (40, 20)).save(source / "images" / part / f"{img}.png")
        (source / "labels" / part / f"{img}.txt").write_text("2 .5 .5 .5 .5\n", encoding="utf-8")
    write_json(source / "manifest.json", {"split_policy_sha256": digest_file(policy)["sha256"]})
    out = tmp_path / "rfdetr"
    result = prepare(Namespace(dataset=source, output=out, split_policy=policy))
    assert set(result["coco_annotations"]) == {"train", "valid"}
    obj = json.loads((out / "train" / "_annotations.coco.json").read_text())["annotations"][0]
    assert obj["category_id"] == 3 and obj["bbox"] == [10, 5, 20, 10]
    (source / "images" / "val" / "b.png").rename(source / "images" / "val" / "c.png")
    with pytest.raises(ValueError, match="Final"):
        prepare(Namespace(dataset=source, output=tmp_path / "bad", split_policy=policy))


def test_v12_case_expectations_and_prototype_math():
    config = Path("configs/mot.v1_2.example.json")
    base = load_config(config)
    assert base.detector.kind == "yolo"
    matrix = resolve(Path("configs/experiments.v1_2.json"), config, None)
    assert {item["case"].split("-")[0] for item in matrix} == {f"E{i}" for i in range(10, 17)}
    for case in matrix:
        if case.get("unavailable"):
            continue
        assert case["config"]["frame_stride"] == 1
    with pytest.raises(ValueError, match="appearance_backbone"):
        validate_modules({"appearance_backbone": "dinov3"}, {"effective_modules": {"appearance_provenance": {"backbone": "dinov2"}}})
    with pytest.raises(ValueError, match="fixed checkpoint space"):
        require_tracking_inputs(replace(base, tracker={"association": "learned"}, encoder_checkpoint="x",
                                        refresh_interval=12, refresh_encoder_checkpoint="y"))
    np.testing.assert_array_equal(feature_boxes([[4, 2, 20, 10]], (10, 20), (5, 10)), [[2, 1, 10, 5]])
    assert mask_box([[0, 0], [1, 0]]) == [0, 1, 1, 2]
    assert mask_box([[0, 0]]) is None
