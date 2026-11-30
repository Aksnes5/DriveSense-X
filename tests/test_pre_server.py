"""Regression coverage for formal gating, cache identity, detector supervision and recovery."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from drivesense.core import DetectorConfig, ExperimentConfig, load_config
from drivesense.datasets.bdd100k import export_reid
from drivesense.datasets.common import read_json, write_json
from drivesense.datasets.partitions import create_policy, load_policy
from drivesense.experiments import execute, resolve
from drivesense.gates import require_tracking_inputs
from drivesense.learning import association
from drivesense.learning.detector_supervision import identify_proposals, update_identity_anchors
from drivesense.runtime import CacheReader, cache_detections, infer
from drivesense.server_stages import run as run_stages
from drivesense.tracking import Detection
from drivesense.validation import run as run_validation


REPO = Path(__file__).resolve().parents[1]


def weight(tmp_path, name, content):
    target = tmp_path / name
    target.write_bytes(content)
    return target


class SyntheticDetector:
    def __init__(self, *_):
        pass

    def predict(self, frames, _resolution):
        return [[Detection((6, 5, 26, 20), .95, 2), Detection((10, 5, 30, 20), .95, 2)]
                if frame.index != 3 else [] for frame in frames]


def cache_fixture(tmp_path):
    sequence = tmp_path / "test-frames"
    sequence.mkdir()
    for index in range(2):
        Image.new("RGB", (32, 24), (10, 20, 30)).save(sequence / f"{index}.png")
    artifact = weight(tmp_path, "yolo-a.pt", b"test model A")
    cfg = ExperimentConfig(detector=DetectorConfig(weights=str(artifact)))
    opts = NS(source=str(sequence), source_kind="sequence", output=tmp_path / "detect.jsonl")
    result = cache_detections(opts, cfg, detector_factory=SyntheticDetector)
    return Path(result["output"]), Path(result["pin"]), cfg, opts


def test_cache_rejects_different_weights_with_same_detector_options(tmp_path):
    path, pin, cfg, opts = cache_fixture(tmp_path)
    different = weight(tmp_path, "yolo-b.pt", b"test model B")
    changed = replace(cfg, detector=replace(cfg.detector, weights=str(different)))
    for optional_pin in (None, pin):
        with pytest.raises(ValueError, match="model SHA-256 or backend"):
            CacheReader(path, changed, opts, optional_pin)
    different.write_bytes(Path(cfg.detector.weights).read_bytes())
    replacement = CacheReader(path, changed, opts)
    replacement.close()
    wrong_backend = weight(tmp_path, "model.onnx", different.read_bytes())
    with pytest.raises(ValueError, match="backend"):
        CacheReader(path, replace(cfg, detector=replace(cfg.detector, weights=str(wrong_backend))), opts)


def test_pin_replay_without_weights_refuses_unpinned_or_tampered_cache(tmp_path):
    path, pin, cfg, opts = cache_fixture(tmp_path)
    offline = replace(cfg, detector=replace(cfg.detector, weights=None))
    with pytest.raises(ValueError, match="trusted"):
        CacheReader(path, offline, opts)
    CacheReader(path, offline, opts, pin).close()
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="trusted pin"):
        CacheReader(path, offline, opts, pin)


@pytest.mark.parametrize(("change", "match"), [
    ({"precision": "amp"}, "precision"),
    ({"batch_size": 2}, "batch_size"),
    ({"fps": 10}, "fps_override"),
    ({"perturbation": {"blur_radius": 1}}, "perturbation"),
])
def test_cache_refuses_changed_inference_contract(tmp_path, change, match):
    path, _, cfg, opts = cache_fixture(tmp_path)
    with pytest.raises(ValueError, match=match):
        CacheReader(path, replace(cfg, **change), opts)


def test_cache_refuses_source_swap_and_old_version(tmp_path):
    path, _, cfg, opts = cache_fixture(tmp_path)
    with pytest.raises(ValueError, match="source"):
        CacheReader(path, cfg, NS(source=str(tmp_path / "other"), source_kind="sequence"))
    original = path.read_text().splitlines()
    header = json.loads(original[0])
    header["version"] = 1
    path.write_text(json.dumps(header) + "\n" + "\n".join(original[1:]))
    with pytest.raises(ValueError, match="regenerate a v2"):
        CacheReader(path, cfg, opts)


def test_formal_matrix_demands_appearance_and_a_learned_matcher(tmp_path):
    matrix = REPO / "configs/experiments.v1.json"
    base = REPO / "configs/mot.adaptive.example.json"
    names = ["E3-ema", "E4-learned", "E5-reuse", "E9-full"]
    for case in resolve(matrix, base, names):
        item = tmp_path / f"{case['case']}.json"
        write_json(item, case["config"])
        cfg = load_config(item)
        with pytest.raises(ValueError, match="appearance encoder"):
            require_tracking_inputs(cfg)
    appearance = weight(tmp_path, "appearance.pt", b"test appearance metadata")
    cfg = ExperimentConfig(run_profile="learned-association", tracker={"association": "learned"},
                           encoder_checkpoint=str(appearance))
    with pytest.raises(ValueError, match="association checkpoint"):
        require_tracking_inputs(cfg)


def test_formal_visual_run_needs_actual_embeddings_and_disallows_replay_wall_fps(tmp_path, monkeypatch):
    path, pin, cfg, opts = cache_fixture(tmp_path)
    encoder_artifact = weight(tmp_path, "appearance.pt", b"synthetic encoder identity")
    cfg = replace(cfg, run_profile="trained-appearance", encoder_checkpoint=str(encoder_artifact),
                  tracker={"scheduler": "budget", "max_features": 0})
    opts.output, opts.cache, opts.cache_pin = tmp_path / "tracks.jsonl", path, pin
    opts.video, opts.debug = None, False

    def encoder(_frame, boxes):
        return np.tile([1.0, 0.0], (len(boxes), 1))

    encoder.provenance = {"epoch": 1, "train_sequences": ["train-a"]}
    monkeypatch.setattr("drivesense.runtime.create_encoder", lambda _cfg: encoder)
    with pytest.raises(ValueError, match="produced no embeddings"):
        infer(opts, cfg)
    assert not opts.output.exists()
    result = infer(opts, replace(cfg, tracker={"scheduler": "full"}))
    assert result["encoded_crops"] > 0
    assert result["wall_fps"] is None and result["cache_replay_fps"] > 0


def test_learned_checkpoint_rejects_mismatched_appearance(tmp_path, monkeypatch):
    from drivesense.runtime import create_tracker

    encoder, matcher = (weight(tmp_path, f"{name}.pt", name.encode()) for name in ("encoder", "matcher"))
    fake = NS(appearance_sha256="0" * 64, completed_epochs=1)
    monkeypatch.setattr("drivesense.learning.load_association_scorer", lambda *_args, **_opts: fake)
    cfg = ExperimentConfig(run_profile="learned-association", tracker={"association": "learned"},
                           encoder_checkpoint=str(encoder), association_checkpoint=str(matcher))
    with pytest.raises(ValueError, match="different digests"):
        create_tracker(cfg)


def test_failure_isolated_by_case(tmp_path, monkeypatch):
    base = tmp_path / "base.json"
    matrix = tmp_path / "matrix.json"
    write_json(base, {})
    write_json(matrix, {"version": 1, "cases": {
        "bad": {"label": "missing encoder", "cache": False, "overrides": {"run_profile": "full-system"}},
        "other": {"label": "geometry", "cache": False, "overrides": {
            "run_profile": "geometry-smoke", "tracker": {"association": "iou"}}},
    }})

    def independent(_args, cfg):
        require_tracking_inputs(cfg)
        return {"run_profile": cfg.run_profile}

    monkeypatch.setattr("drivesense.runtime.infer", independent)
    args = NS(command="run-experiments", matrix=matrix, config=base, case=None, output=tmp_path / "out",
              source=str(tmp_path), source_kind="sequence", ground_truth=None, cache=None)
    result = execute(args)
    assert result["failed"] == ["bad"]
    assert [row["status"] for row in read_json(Path(result["results"]))] == ["failed", "passed"]


def test_proposals_handle_misses_duplicates_class_errors_crowd_and_conflicts():
    truth = [NS(category="car", bbox=(0, 0, 10, 10), occluded=False, key=("s", "1")),
             NS(category="car", bbox=(30, 30, 40, 40), occluded=True, key=("s", "2"))]
    proposals = [
        Detection((0, 0, 10, 10), .9, 2), Detection((0, 0, 9, 10), .8, 2),
        Detection((30, 30, 40, 40), .9, 3), Detection((60, 60, 70, 70), .9, 2),
        Detection((50, 50, 55, 55), .9, 2),
    ]
    identities, statuses, counts = identify_proposals(proposals, truth, [(48, 48, 56, 56)], .5, .08)
    assert identities == [("s", "1"), None, None, None, None]
    assert statuses == ["matched", "uncertain", "wrong_class", "false_positive", "ignored"]
    assert counts["unassigned_ground_truth"] == 1 and counts["occluded_ground_truth"] == 1
    statistics, quarantined, anchors = Counter(), set(), {1: ("s", "2")}
    update_identity_anchors(anchors, quarantined, {1: 0}, identities, statuses, statistics)
    update_identity_anchors(anchors, quarantined, {1: 0}, identities, statuses, statistics)
    assert anchors == {} and quarantined == {1} and statistics["contaminated_tracks"] == 1


@pytest.mark.parametrize("kind", ["yolo", "rfdetr"])
def test_detector_cache_mining_checks_raw_ids_and_accounts_for_empty_detections(tmp_path, monkeypatch, kind):
    raw = tmp_path / "bdd"
    train = raw / "images/track/train/sequence"
    train.mkdir(parents=True)
    for name in ("dev", "final"):
        (raw / "images/track/val" / name).mkdir(parents=True)
    annotation = raw / "labels/box_track_20/train/sequence.json"
    frames = []
    for index in range(4):
        name = f"{index}.jpg"
        Image.new("RGB", (40, 25), (100, 120, 140)).save(train / name)
        frames.append({"name": name, "frameIndex": index, "labels": [
            {"category": "car", "id": str(i), "box2d": {"x1": x, "y1": 5, "x2": x + 19, "y2": 19}}
            for i, x in enumerate((6, 10))
        ]})
    write_json(annotation, frames)
    index = tmp_path / "train.jsonl"
    export_reid(raw, index, subset=True)
    policy = tmp_path / "policy.json"
    create_policy(raw, policy, seed=19, development_fraction=.5)
    assert load_policy(policy)["train"] == {"sequence"}
    cfg_path = tmp_path / "config.json"
    extension = "pth" if kind == "rfdetr" else "pt"
    weight(tmp_path, f"detector.{extension}", b"synthetic detector identity")
    detector = {"weights": f"detector.{extension}", "kind": kind}
    if kind == "rfdetr":
        detector["rf_variant"] = "small"
    write_json(cfg_path, {"detector": detector})
    cache = tmp_path / "train.cache.jsonl"
    cache_detections(NS(source=str(train.parent), source_kind="mot", output=cache),
                     load_config(cfg_path), detector_factory=SyntheticDetector)
    checkpoint = weight(tmp_path, "appearance.pt", b"synthetic checkpoint identity")
    monkeypatch.setattr(association, "load_checkpoint", lambda *_: {"train_sequences": []})
    monkeypatch.setattr(association, "load_appearance_encoder",
                        lambda *_args, **_kwargs: lambda _image, boxes: np.tile([1., 0.], (len(boxes), 1)))
    args = NS(root=raw, index=index, split="train", checkpoint=checkpoint, output=tmp_path / "pairs.npz",
              device="cpu", precision="fp32", batch_size=32, observation_noise=0,
              negatives_per_positive=2, max_frames=0, seed=19,
              detection_cache=cache, detector_config=cfg_path, split_policy=policy,
              minimum_iou=.5, identity_margin=.08, temporal_slots=2)
    summary = association.build_association_data(args)
    assert summary["matched"] == 6 and summary["unassigned_ground_truth"] == 2
    assert summary["positive_pairs"] and summary["negative_pairs"]
    assert summary["frames"] == 4 and summary["observation_source"] == f"{kind}-cache"
    _, _, metadata = association.read_candidate_data(args.output, "train", formal=True)
    assert metadata["split_policy_sha256"]
    assert metadata["input_contract"]["inputs"]["detector"]["options"]["kind"] == kind
    from drivesense.learning.temporal import dataset

    arrays, _, grouping = dataset(args.output, "train")
    assert arrays[2].shape[1:] == (2, 8) and arrays[3].any()
    assert sum(map(len, grouping[2])) == summary["edges_retained"]
    from drivesense.learning.contract import require_same_inputs, validate_checkpoint_contract

    protocol = {"batch_size": 128, "seed": 19, "accumulate": 2, "nominal_effective_batch": 256,
                "sampling": "frame-components-v1", "ranking_weight": 0.0}
    state = metadata | {
        "architecture": "temporal-cross-attention", "slots": 2, "embedding_dimension": 2,
        "data_sha256": "f" * 64, "training_objective": "weighted-bce-v1", "training_protocol": protocol,
    }
    validate_checkpoint_contract(state)
    with pytest.raises(ValueError, match="objective"):
        validate_checkpoint_contract(state | {"training_objective": "bidirectional-competition-v1"})
    with pytest.raises(ValueError, match="provenance"):
        validate_checkpoint_contract(state | {"slots": 3})
    with pytest.raises(ValueError, match="feature schema"):
        validate_checkpoint_contract(state | {"input_contract": None})
    original = metadata["input_contract"]["inputs"]
    probe = original | {"tracker": original["tracker"] | {"memory_write": "confirm", "memory_capacity": 5}}
    require_same_inputs(original, probe, compare_memory_write=True)
    with pytest.raises(ValueError, match="tracker"):
        require_same_inputs(original, probe)
    with pytest.raises(ValueError, match="detector"):
        require_same_inputs(original, original | {"detector": original["detector"] | {"preprocessing": "wrong"}})
    weight(tmp_path, f"detector.{extension}", b"other detector identity")
    with pytest.raises(ValueError, match="model SHA-256"):
        association.build_association_data(args)
    weight(tmp_path, f"detector.{extension}", b"synthetic detector identity")
    frames[0]["labels"][0]["id"] = "rewritten"
    write_json(annotation, frames)
    with pytest.raises(ValueError, match="raw identities"):
        association.build_association_data(args)


def test_policy_rejects_overlap_case_insensitively(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["a"], "development": ["b"], "final": ["B"]})
    with pytest.raises(ValueError, match="overlap"):
        load_policy(policy)


def test_final_scope_requires_seal_and_checks_checkpoint_bytes(tmp_path, monkeypatch):
    source = tmp_path / "images/track/val"
    for name in ("dev", "final"):
        (source / name).mkdir(parents=True)
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["train"], "development": ["dev"], "final": ["final"]})
    model = weight(tmp_path, "model.pt", b"before seal")
    base, matrix = tmp_path / "base.json", tmp_path / "matrix.json"
    write_json(base, {"detector": {"weights": "model.pt"}})
    write_json(matrix, {"version": 1, "cases": {"control": {
        "label": "control", "cache": False,
        "overrides": {"run_profile": "detector-control", "tracker": {"association": "iou"}},
    }}})
    opts = NS(command="experiment-plan", config=base, matrix=matrix, case=None,
              output=tmp_path / "sealed", seal_final=True, split_policy=policy, cache=None,
              cache_pin=None)
    seal = Path(execute(opts)["final_seal"])
    opts.command, opts.seal_final, opts.output = "run-experiments", False, tmp_path / "run"
    opts.source, opts.source_kind, opts.evaluation_role = str(source), "mot", "final"
    opts.ground_truth = None
    with pytest.raises(ValueError, match="frozen"):
        execute(opts)
    opts.final_seal = seal
    model.write_bytes(b"after seal")
    monkeypatch.setattr("drivesense.runtime.infer", lambda *_: pytest.fail("Should reject the changed model first"))
    assert execute(opts)["failed"] == ["control"]
    assert "changed after" in read_json(opts.output / "results.json")[0]["error"]


def test_detector_export_excludes_final_mot_keyframes(tmp_path):
    from drivesense.datasets.bdd100k import convert_yolo

    root = tmp_path / "bdd"
    for split, names in (("train", ["train"]), ("val", ["dev", "final"])):
        for name in names:
            (root / "images" / "track" / split / name).mkdir(parents=True)
        image_dir = root / "images" / "100k" / split
        image_dir.mkdir(parents=True)
        annotations = []
        for name in names:
            Image.new("RGB", (40, 30)).save(image_dir / f"{name}.jpg")
            annotations.append({"name": f"{name}.jpg", "labels": [
                {"category": "car", "box2d": {"x1": 1, "y1": 2, "x2": 5, "y2": 6}},
            ]})
        write_json(root / "labels" / "det_20" / f"det_{split}.json", annotations)
    policy = tmp_path / "partition.json"
    write_json(policy, {"version": 1, "train": ["train"], "development": ["dev"], "final": ["final"]})
    output = tmp_path / "yolo"
    report = convert_yolo(root, output, subset=True, mode="copy", policy_path=policy)
    assert report["final_sequences_excluded_from_det_validation"] == 1
    assert [path.name for path in (output / "images/val").iterdir()] == ["dev.jpg"]


def test_stage_retry_keeps_independent_successes_and_records_attempts(tmp_path):
    plan = tmp_path / "plan.json"
    write_json(plan, {"version": 1, "jobs": [
        {"id": "failure", "stage": "S0", "argv": ["-m", "drivesense", "doctor"]},
        {"id": "independent", "stage": "S0", "argv": ["-m", "pip", "check"]},
        {"id": "dependent", "stage": "S1", "needs": ["failure"], "argv": ["-m", "drivesense", "--help"]},
    ]})
    opts = NS(plan=plan, output=tmp_path / "state", stage=None, execute=False,
              retry_failed=False, gpu_index=0, min_free_mib=0)
    assert run_stages(opts)["status"] == "planned"
    assert not opts.output.exists()
    calls = []

    def launch(argv, **kwargs):
        calls.append(argv[-1])
        kwargs["stdout"].write("synthetic process output\n")
        return NS(returncode=int(len(calls) == 1))

    resource = lambda _index: {"gpu": None, "compute_processes": []}
    opts.execute = True
    assert run_stages(opts, launch=launch, inspect=resource)["incomplete"] == ["failure", "dependent"]
    opts.retry_failed = True
    assert run_stages(opts, launch=launch, inspect=resource)["status"] == "passed"
    assert calls == ["doctor", "check", "doctor", "--help"]
    assert (opts.output / "failure.2.log").exists()


def test_stage_uses_only_the_checked_device_and_blocks_busy_gpu(tmp_path):
    plan = tmp_path / "plan.json"
    write_json(plan, {"version": 1, "jobs": [
        {"id": "gpu", "stage": "S1", "gpu": True, "argv": ["-m", "drivesense", "doctor"]},
    ]})
    opts = NS(plan=plan, output=tmp_path / "state", stage=None, execute=True,
              retry_failed=False, gpu_index=2, min_free_mib=12000)
    info = {"gpu": {"uuid": "GPU-fixture", "free_mib": 20000}, "compute_processes": ["existing job"]}
    assert run_stages(opts, launch=lambda *_a, **_kw: pytest.fail("GPU is busy"),
                      inspect=lambda _i: info)["incomplete"] == ["gpu"]
    info["compute_processes"] = []

    def launch(_argv, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-fixture"
        return NS(returncode=0)

    assert run_stages(opts, launch=launch, inspect=lambda _i: info)["status"] == "passed"


def test_model_validation_is_explicit_and_all_backbones_are_listed():
    assert {"resnet", "dinov2", "yolo", "lstm", "onnx-detector", "tensorrt-detector"} <= set(
        run_validation(NS(list=True))["available"]
    )
    with pytest.raises(ValueError, match="explicitly"):
        run_validation(NS(list=False, execute=False))
