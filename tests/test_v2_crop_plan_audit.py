"""Held-out whole-plan scoring compares identical states and separates actual from modeled gain."""

from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense.core import load_config
from drivesense.datasets.bdd100k import export_reid
from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.learning.data import index_validation
from drivesense.runtime import cache_detections
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2 import crop_plan_audit as audit
from drivesense.v2 import mining
from drivesense.v2.road_lab import HARM_CROSSING, _crossing, _encode_marker
from drivesense.v2 import road_wait_intervention
from drivesense.v2.road_wait_effect import PLAN_PROTOCOL, audit_road_wait_effect
from drivesense.v2.road_wait_witness import comparison_contract
from drivesense.v2.temporal import MISSING_REASONS
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import MINING_PROTOCOL, VALUE_FEATURES, BranchOutcome, CostProfile, CropCandidate, CropValueModel, IdentityTruth
from drivesense.v2.value_mining import ValueReplayMiner, mine_crop_value, train_crop_value


SIG = "a" * 64
COST = "b" * 64
TRAIN = "c" * 64
DEV = "d" * 64


def _model():
    coefficients = {"confidence": 1., "component_selected_ambiguity": 3.}
    return CropValueModel(SIG, (0.,) * len(VALUE_FEATURES), (1.,) * len(VALUE_FEATURES),
                          tuple(coefficients.get(name, 0.) for name in VALUE_FEATURES), 0., 2)


def _profile():
    return CostProfile(COST, "measured", ((1, 2.), (2, 4.)), ((1, 20), (2, 20)))


def test_whole_plan_gain_can_coincide_with_harm_and_reuses_identical_crop_sets():
    candidates = [CropCandidate(index, index, confidence=.9 - index / 20) for index in range(10)] + [
        CropCandidate(index, 10, confidence=.1, ambiguity=1.) for index in (10, 11)
    ]
    states = []

    def fork():
        state = {}
        states.append(state)
        return state

    def apply(state, detections, crops, *, crop_budget, budget_omissions):
        assert not state and detections == tuple(range(12))
        assert crop_budget == 2 and set(crops).isdisjoint(budget_omissions)
        state["crops"] = crops
        return BranchOutcome(crops, {10: 1} if 0 in crops else {}, ({},) if 0 in crops else ({10: 1},))

    truth = IdentityTruth({10: "pedestrian"}, {1: "pedestrian"})
    prepared = SimpleNamespace(bound=2, candidates=candidates, snapshot=SimpleNamespace(fork=fork),
                               current=SimpleNamespace(detections=tuple(range(12))), truth=truth,
                               future_truth=(truth,), apply=apply)
    result = audit.compare_plans(prepared, model=_model(), cost=_profile(), planning_ms=4., reserve_ms=0., max_crops=2)
    assert result["unique_branches"] == 2 and len(states) == 2
    assert result["arms"]["factorized"]["encoded_crops"] == [10, 11]
    assert result["arms"]["factorized"]["modeled_ordered_path_value"] == pytest.approx(3.2)
    assert result["arms"]["factorized"]["current_errors"] == 1
    assert result["arms"]["factorized"]["future_errors"] == 0
    assert result["arms"]["greedy"]["current_errors"] == 0
    assert result["arms"]["greedy"]["future_errors"] == 1
    summary = audit.WholePlanSummary()
    summary.add({"status": "compared", "rollout_status": "complete", **result})
    row = summary.report()["candidate_vs_greedy"]["factorized"]["different_plan_same_count"]
    assert row["higher_modeled_value_with_current_harm_frames"] == 1
    assert row["higher_modeled_value_with_future_harm_frames"] == 0
    assert row["future_scored_higher_modeled_value_frames"] == row["future_scored_frames"] == 1
    assert row["greedy_crops"] == row["candidate_crops"] == 2


def test_live_reference_advances_once_with_same_native_frame_forks():
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2),
                        options=V2Options(capture_training=True, trace=True))
    miner = ValueReplayMiner(tracker, _encode_marker, rollout_frames=2, unique_anchors=True)
    rows = list(_crossing("road-dev", HARM_CROSSING, 23))
    compared = 0
    for index, current in enumerate(rows):
        witness, prepared = miner.prepare(current, rows[index + 1:index + 3])
        if prepared:
            before = dict(tracker.last_assignments), tracker._next_id
            result = audit.compare_plans(prepared, model=_model(), cost=_profile(), planning_ms=4., reserve_ms=0., max_crops=2)
            assert before == (tracker.last_assignments, tracker._next_id)
            assert result["current_opportunities"] >= 1
            assert result["future_opportunities"] == witness["rollout"]["opportunities"]
            compared += 1
        assert tracker.metrics.frames == index + 1
    assert compared > 0 and miner.stat["ambiguous_origin_identities"] > 0


def test_budget_omission_reaches_the_same_attention_input_as_an_online_cap():
    received = []

    def scorer(matrix, query, history, valid, present, reason, relations):
        received.append(tuple(MISSING_REASONS[item] for item in reason))
        return np.full(len(matrix), .9, dtype=np.float32)

    scorer.embedding_dimension = scorer.temporal_slots = 2
    options = V2Options(capture_training=True, trace=True, temporal="independent-mask", temporal_checkpoint="unused.pt")
    tracker = V2Tracker(TrackerConfig(association="learned", scheduler="ambiguity", max_features=1), scorer, options=options)
    frame = np.zeros((32, 48, 3), dtype=np.uint8)
    detections = [Detection((5, 5, 18, 22), .96, 0)]

    def encode(_image, boxes):
        return np.asarray([[1., 0.]] * len(boxes), dtype=np.float32)

    tracker.update(detections, 0., frame, encode)
    snapshot = tracker.snapshot_state()
    snapshot.fork().update(detections, .2, frame, encode, forced_crops=())
    snapshot.fork().update(detections, .2, frame, encode, forced_crops=(), forced_budget_omissions=(0,))
    snapshot.fork().update(detections, .2, frame, encode, feature_budget=0)
    assert received == [("not-requested",), ("budget",), ("budget",)]
    with pytest.raises(ValueError, match="unselected current crop candidates"):
        snapshot.fork().update(detections, .2, frame, encode, forced_crops=(0,), forced_budget_omissions=(0,))
    with pytest.raises(ValueError, match="requires an offline crop intervention"):
        tracker.update(detections, .2, frame, encode, forced_budget_omissions=(0,))


def test_json_witness_and_checkpoints_are_bound_to_disjoint_development(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["final"]})
    policy_sha = digest_file(policy)["sha256"]
    checkpoint, profile = tmp_path / "value.json", tmp_path / "cost.json"
    training = {"role": "train", "mining_protocol": MINING_PROTOCOL, "split_policy_sha256": policy_sha,
                "detection_cache_sha256": TRAIN, "reference_observation_policy": "selective",
                "dataset_sha256": "e" * 64, "training_sequences": ["fit"]}
    value_model = replace(_model(), provenance=training)
    write_json(checkpoint, value_model.to_dict())
    write_json(profile, _profile().to_dict())
    cache_digest = DEV

    @contextmanager
    def replay(_args, *, allow_integrated, allow_road):
        assert allow_integrated and allow_road
        tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2),
                            options=V2Options(capture_training=True, trace=True))
        rows = _crossing("dev", HARM_CROSSING, 23)
        frames = ((row.sequence, row.frame_index, row.timestamp, row.rgb, row.detections,
                   row.identities, row.statuses, {}) for row in rows)
        yield SimpleNamespace(cfg=SimpleNamespace(camera_motion="none"), frames=frames, road=None, contract={},
                              tracker=tracker, encoder=_encode_marker, manifest={"split_policy_sha256": policy_sha,
                                                                                "detection_cache_sha256": cache_digest})

    monkeypatch.setattr(audit, "fixed_replay", replay)
    monkeypatch.setattr(audit, "value_signature", lambda *_: SIG)
    monkeypatch.setattr(audit, "cost_signature", lambda _: COST)
    args = Namespace(role="development", observation_policy="selective", policy=policy, checkpoint=checkpoint,
                     cost_profile=profile, output=tmp_path / "audit.json", frame_witness=tmp_path / "frames.jsonl",
                     planning_ms=4., reserve_ms=0., max_crops=2, beam_width=8, expansion_limit=4096, rollout_frames=2)
    report = audit.audit_whole_plans(args)
    assert report == read_json(args.output)
    rows = [json.loads(line) for line in args.frame_witness.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["checkpoint"]["sha256"] == digest_file(checkpoint)["sha256"]
    assert rows[-1]["kind"] == "complete" and rows[-1]["frames"]["offered"] == len(HARM_CROSSING)
    assert report["frame_witness_sha256"] == digest_file(args.frame_witness)["sha256"]
    assert report["budget_mode"] == "declared_cost_table_no_paced_clock"
    assert report["current_intervention"] == ["encoded_crop_set", "budget_omission_signal"] and report["vru_reserve"] == 0
    with pytest.raises(ValueError, match="distinct fresh"):
        audit.audit_whole_plans(args)
    args.output, args.frame_witness = tmp_path / "other.json", None
    cache_digest = TRAIN
    with pytest.raises(ValueError, match="incompatible or reused inputs"):
        audit.audit_whole_plans(args)
    args.role = "final"
    with pytest.raises(ValueError, match="only held-out development"):
        audit.audit_whole_plans(args)


@pytest.mark.parametrize("detector_kind", ("yolo", "rfdetr"))
def test_cli_from_pinned_raw_native_cache_through_fitting_and_heldout_scoring(tmp_path, monkeypatch, detector_kind):
    dataset = tmp_path / "bdd"
    synthetic_detections = {}
    for split, sequence in (("train", "fit"), ("val", "dev"), ("val", "sealed")):
        images = dataset / "images" / "track" / split / sequence
        images.mkdir(parents=True)
        annotations = []
        for row in _crossing(sequence, HARM_CROSSING[:5], 23):
            name = f"{row.frame_index:03d}.png"
            Image.fromarray(row.rgb).save(images / name)
            synthetic_detections[sequence, row.frame_index] = row.detections
            labels = []
            for identity, detection in zip(row.identities, row.detections, strict=True):
                x1, y1, x2, y2 = detection.bbox
                labels.append({"id": identity, "category": "pedestrian",
                               "box2d": {"x1": x1, "y1": y1, "x2": x2 - 1, "y2": y2 - 1}})
            annotations.append({"name": name, "frameIndex": row.frame_index, "labels": labels,
                                "attributes": {"timeofday": "night", "scene": "city intersection"}})
        write_json(dataset / "labels" / "box_track_20" / split / f"{sequence}.json", annotations)

    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["sealed"]})
    fit_index, development_index = tmp_path / "fit.jsonl", tmp_path / "dev.jsonl"
    export_reid(dataset, fit_index, subset=True)
    index_validation(dataset, development_index, subset=True, policy_path=policy, role="development")
    cfg_path = tmp_path / "config.json"
    detector_artifact = tmp_path / ("detector.pth" if detector_kind == "rfdetr" else "detector.pt")
    detector_artifact.write_bytes(b"fixture detector identity only")
    (tmp_path / "appearance.pt").write_bytes(b"fixture encoder identity only")
    detector_cfg = {"kind": detector_kind, "weights": detector_artifact.name, "class_space": "bdd"}
    if detector_kind == "rfdetr":
        detector_cfg.update(rf_variant="small", resolution=512)
    write_json(cfg_path, {"detector": detector_cfg, "fps": 5,
                          "encoder_checkpoint": "appearance.pt", "tracker": {"scheduler": "ambiguity", "max_features": 2}})
    cfg = load_config(cfg_path)

    class ScriptedDetector:
        def predict(self, frames, _resolution):
            return [synthetic_detections[frame.sequence, frame.index] for frame in frames]

    cache = {}
    for split in ("train", "val"):
        target = tmp_path / f"{split}.cache.jsonl"
        result = cache_detections(Namespace(source=str(dataset / "images" / "track" / split), source_kind="mot", output=target),
                                  cfg, detector_factory=lambda *_: ScriptedDetector())
        cache[split] = target, result["pin"]

    monkeypatch.setattr(mining, "load_checkpoint", lambda *_: {"train_sequences": ["fit"]})
    monkeypatch.setattr(mining, "load_appearance_encoder", lambda *_args, **_kwargs: _encode_marker)
    ledger, checkpoint, profile = (tmp_path / filename for filename in ("train-value.jsonl", "value.json", "profile.json"))
    common = dict(root=dataset, policy=policy, detector_config=cfg_path, observation_policy="selective",
                  sequence=None, minimum_iou=.5, identity_margin=.1)
    mine_crop_value(Namespace(**common, role="train", index=fit_index, detection_cache=cache["train"][0],
                              cache_pin=cache["train"][1], rollout_frames=2, interventions_per_frame=2,
                              seed=19, output=ledger))
    training = train_crop_value(Namespace(input=ledger, output=checkpoint, policy=policy, ridge=1.,
                                          future_weight=0., complete_rollouts_only=True))
    assert training["training_sequences"] == ["fit"]
    write_json(profile, replace(_profile(), signature=audit.cost_signature(cfg)).to_dict())

    output, frames = tmp_path / "study.json", tmp_path / "witness.jsonl"
    options = {"root": dataset, "index": development_index, "policy": policy, "detector-config": cfg_path,
               "detection-cache": cache["val"][0], "cache-pin": cache["val"][1], "role": "development",
               "checkpoint": checkpoint, "cost-profile": profile, "output": output, "frame-witness": frames,
               "planning-ms": 4, "reserve-ms": 0, "max-crops": 2}
    monkeypatch.setattr(sys, "argv", ["crop_plan_audit", *(item for key, value in options.items() for item in (f"--{key}", str(value)))])
    audit.main()
    report = read_json(output)
    assert report["reference_tracker_policy_verified"]
    assert set(report["by_sequence"]) == {"dev"} and report["summary"]["supported_comparisons"]
    assert report["summary"]["frames"]["offered"] == 5
    assert report["frame_witness_sha256"] == digest_file(frames)["sha256"]

    wait_report, wait_witness = tmp_path / "wait.json", tmp_path / "wait-witness.jsonl"
    options.pop("planning-ms")
    options.update({"output": wait_report, "frame-witness": wait_witness, "budget": "5:3"})
    argv = ["road_wait_intervention", *(item for key, value in options.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    road_wait_intervention.main()
    report = read_json(wait_report)
    witness_rows = [json.loads(line) for line in wait_witness.read_text(encoding="utf-8").splitlines()]
    assert report["protocol"] == road_wait_intervention.PROTOCOL
    assert set(report["by_sequence"]) == {"dev"} and report["summary"]["origins"]["all"] == 5
    assert report["checkpoint"]["fitting"]["training_sequences"] == ["fit"]
    assert report["frame_witness_sha256"] == digest_file(wait_witness)["sha256"]
    assert witness_rows[-1]["kind"] == "complete"
    assert witness_rows[1]["steps"][0]["crop_budget"] == {"planning_ms": 5., "dispatch_ms": 3.}
    assert all(row["sequence"] == "dev" for row in witness_rows[1:-1])

    effect_plan = tmp_path / "effect-plan.json"
    effect_output = tmp_path / "effect.json"
    plan_record = {"protocol": PLAN_PROTOCOL, "scope": report["scope"], "comparison": comparison_contract(report),
                   "primary": {"offset": 2, "category": "pedestrian", "cohort": "all", "min_pairs": 2,
                               "min_sequences": 2, "min_discordant": 1},
                   "diagnostics": [], "bootstrap": {"seed": 19, "replicates": 100}}
    write_json(effect_plan, plan_record)
    plan_digest = digest_file(effect_plan)["sha256"]
    effects = audit_road_wait_effect(effect_plan, plan_digest, wait_report, wait_witness, effect_output, split_policy=policy)
    assert effects["evidence_status"] == "HELD_OUT_DEVELOPMENT_DIAGNOSTIC" and effects["development_split_verified"]
    assert not effects["plan_bound_before_replay"]
    assert effects["primary"]["origins"]["all"] == 5 and effects["primary"]["status"] == "insufficient_support"
    assert effects["intervention_report_sha256"] == digest_file(wait_report)["sha256"]
    with pytest.raises(ValueError, match="requires the registered --split-policy"):
        audit_road_wait_effect(effect_plan, plan_digest, wait_report, wait_witness)
    reused = tmp_path / "overlapping-fit.json"
    reused_report = read_json(wait_report)
    reused_report["checkpoint"]["fitting"]["detection_cache_sha256"] = plan_record["comparison"]["detection_cache_sha256"]
    write_json(reused, reused_report)
    with pytest.raises(ValueError, match="fitting provenance overlaps"):
        audit_road_wait_effect(effect_plan, plan_digest, reused, wait_witness, split_policy=policy)
    wrong_scope = tmp_path / "wrong-scope.json"
    write_json(wrong_scope, plan_record | {"scope": plan_record["scope"] | {"sequences": ["sealed"]}})
    with pytest.raises(ValueError, match="registered development split policy"):
        audit_road_wait_effect(wrong_scope, digest_file(wrong_scope)["sha256"], wait_report, wait_witness, split_policy=policy)

    replay_cfg = tmp_path / "cache-only.json"
    raw = read_json(cfg_path)
    raw["detector"]["weights"] = None
    write_json(replay_cfg, raw)
    detector_artifact.rename(tmp_path / "detector.fixture")
    options.update({"detector-config": replay_cfg, "output": tmp_path / "wait-cache-only.json",
                    "frame-witness": tmp_path / "wait-cache-only.jsonl", "effect-plan": effect_plan,
                    "effect-plan-sha256": plan_digest})
    argv = ["road_wait_intervention", *(item for key, value in options.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    road_wait_intervention.main()
    assert read_json(options["output"])["summary"] == report["summary"]
    effects = audit_road_wait_effect(effect_plan, plan_digest, options["output"], options["frame-witness"], split_policy=policy)
    assert effects["plan_bound_before_replay"] and effects["plan_sha256"] == plan_digest
    assert effects["primary"]["status"] == "insufficient_support"

    from drivesense.v2.road_wait_context import AnnotationContext

    labels = dataset / "labels" / "box_track_20" / "val"
    manifest = {**report, "annotation_context": AnnotationContext({"dev": labels / "dev.json"}).manifest}
    context_plan = tmp_path / "context-plan.json"
    write_json(context_plan, plan_record | {"comparison": comparison_contract(manifest),
                                           "primary": plan_record["primary"] | {"annotation_slice": "timeofday:night"}})
    context_digest = digest_file(context_plan)["sha256"]
    context_outputs = options | {"output": tmp_path / "wait-context.json", "frame-witness": tmp_path / "wait-context.jsonl",
                                 "effect-plan": context_plan, "effect-plan-sha256": context_digest}
    bad_annotations = read_json(context_plan)
    bad_annotations["comparison"]["annotation_context_sha256"] = "0" * 64
    bad_plan = tmp_path / "bad-annotation-plan.json"
    write_json(bad_plan, bad_annotations)
    wrong = context_outputs | {"effect-plan": bad_plan, "effect-plan-sha256": digest_file(bad_plan)["sha256"]}
    argv = ["road_wait_intervention", "--annotation-context",
            *(item for key, value in wrong.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)

    def unexpected_annotation_encoding(*_args, **_kwargs):
        pytest.fail("An annotation digest mismatch must be rejected before loading the appearance encoder")

    with monkeypatch.context() as check_annotation:
        check_annotation.setattr(mining, "load_appearance_encoder", unexpected_annotation_encoding)
        with pytest.raises(SystemExit) as failure:
            road_wait_intervention.main()
    assert failure.value.code == 2 and not context_outputs["frame-witness"].exists()

    argv = ["road_wait_intervention", "--annotation-context",
            *(item for key, value in context_outputs.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    road_wait_intervention.main()
    annotated = read_json(context_outputs["output"])
    assert annotated["annotation_context"] == manifest["annotation_context"]
    assert annotated["summary"] == report["summary"]  # Report diagnostics do not enter the tracker.
    casebook, path_audit = tmp_path / "checked-context-cases", tmp_path / "checked-context-paths"
    result = audit_road_wait_effect(context_plan, context_digest, context_outputs["output"], context_outputs["frame-witness"],
                                    split_policy=policy, ground_truth=labels, detection_cache=cache["val"][0],
                                    appearance_index=development_index, casebook_dir=casebook, path_audit_dir=path_audit)
    assert result["plan_bound_before_replay"] and result["primary"]["annotation_support"]["observed_common"]["visible_gt_object_frames"] > 0
    assert result["primary"]["status"] == "insufficient_support" and result["cache_proposal_supervision_reverified"]
    case_evidence = read_json(casebook / "casebook.json")
    assert case_evidence["detector_class_space"] == "bdd"
    assert case_evidence["bindings"]["plan_bound_before_replay"] and case_evidence["bindings"]["cache_proposal_supervision_reverified"]
    assert case_evidence["annotation_support"] == result["primary"]["annotation_support"]
    path_evidence = read_json(path_audit / "path-audit.json")
    assert path_evidence["bindings"] == case_evidence["bindings"]
    assert path_evidence["overall"]["pairs"] == result["primary"]["identity"]["pairs"]
    with pytest.raises(ValueError, match="original --appearance-index"):
        audit_road_wait_effect(context_plan, context_digest, context_outputs["output"], context_outputs["frame-witness"],
                               split_policy=policy, ground_truth=labels, detection_cache=cache["val"][0])

    changed_labels = tmp_path / "changed-labels"
    changed_labels.mkdir()
    (changed_labels / "dev.json").write_bytes((labels / "dev.json").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="annotation|ground.truth"):
        audit_road_wait_effect(context_plan, context_digest, context_outputs["output"], context_outputs["frame-witness"],
                               split_policy=policy, ground_truth=changed_labels, detection_cache=cache["val"][0],
                               appearance_index=development_index)

    # Both identities exist in the same source frame and are of the same class. Rehashing
    # an exchanged detector-to-GT order must still fail the independent proposal check.
    candidate_rows = [json.loads(line) for line in context_outputs["frame-witness"].read_text(encoding="utf-8").splitlines()]
    first = candidate_rows[1]["steps"][0]
    supervision = first["annotation_supervision"]
    assert first["frame_index"] == 0 and len(supervision) == 2 and all(status == "matched" for _, status in supervision)
    assert not first["identity_pairs"]
    supervision.reverse()
    first["identity_supervision_sha256"] = sha256(json_line(supervision).encode("utf-8")).hexdigest()
    swapped_witness = tmp_path / "swapped-context.jsonl"
    swapped_witness.write_text("".join(json_line(row) + "\n" for row in candidate_rows), encoding="utf-8")
    swapped_report = tmp_path / "swapped-context.json"
    write_json(swapped_report, annotated | {"frame_witness_sha256": digest_file(swapped_witness)["sha256"]})
    rejected_json, rejected_markdown = tmp_path / "rejected-audit.json", tmp_path / "rejected-audit.md"
    rejected_book = tmp_path / "rejected-audit-cases"
    rejected_paths = tmp_path / "rejected-audit-paths"
    with pytest.raises(ValueError, match="independently matched cache proposals"):
        audit_road_wait_effect(context_plan, context_digest, swapped_report, swapped_witness, rejected_json, split_policy=policy,
                               ground_truth=labels, detection_cache=cache["val"][0], appearance_index=development_index,
                               markdown=rejected_markdown, casebook_dir=rejected_book, path_audit_dir=rejected_paths)
    assert not any(path.exists() for path in (rejected_json, rejected_markdown, rejected_book, rejected_paths))

    # A class-space claim from a header with unchanged detection rows still
    # requires the exact originally registered detection-cache bytes.
    cache_header, tail = cache["val"][0].read_bytes().split(b"\n", maxsplit=1)
    changed_header = json.loads(cache_header)
    changed_header["contract"]["detector"]["class_space"] = "coco"
    wrong_cache = tmp_path / "unregistered-class-space.jsonl"
    wrong_cache.write_bytes(json_line(changed_header).encode("utf-8") + b"\n" + tail)
    with pytest.raises(ValueError, match="cache bytes differ"):
        audit_road_wait_effect(context_plan, context_digest, context_outputs["output"], context_outputs["frame-witness"],
                               rejected_json, split_policy=policy, ground_truth=labels, detection_cache=wrong_cache,
                               appearance_index=development_index, markdown=rejected_markdown, casebook_dir=rejected_book,
                               path_audit_dir=rejected_paths)
    assert not any(path.exists() for path in (rejected_json, rejected_markdown, rejected_book, rejected_paths))

    changed_index = tmp_path / "changed-index.jsonl"
    lines = development_index.read_bytes().splitlines()
    changed_index.write_bytes(b" \n".join(lines) + b"\n")
    with pytest.raises(ValueError, match="appearance index bytes differ"):
        audit_road_wait_effect(context_plan, context_digest, context_outputs["output"], context_outputs["frame-witness"],
                               split_policy=policy, ground_truth=labels, detection_cache=cache["val"][0],
                               appearance_index=changed_index)

    alternative = tmp_path / "alternative-effect-plan.json"
    write_json(alternative, plan_record | {"primary": plan_record["primary"] | {"min_pairs": 3}})
    with pytest.raises(ValueError, match="bound to a different effect plan"):
        audit_road_wait_effect(alternative, digest_file(alternative)["sha256"], options["output"], options["frame-witness"],
                               split_policy=policy)

    wrong_budget = options | {"budget": "5:2", "output": tmp_path / "mismatched-budget.json",
                              "frame-witness": tmp_path / "mismatched-budget.jsonl"}
    argv = ["road_wait_intervention", *(item for key, value in wrong_budget.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    def unexpected_appearance_load(*_args, **_kwargs):
        pytest.fail("A budget mismatch must be rejected before loading the appearance encoder")

    with monkeypatch.context() as budget_check:
        budget_check.setattr(mining, "load_appearance_encoder", unexpected_appearance_load)
        with pytest.raises(SystemExit) as failure:
            road_wait_intervention.main()
    assert failure.value.code == 2
    assert not wrong_budget["output"].exists() and not wrong_budget["frame-witness"].exists()

    options.pop("effect-plan")
    options.pop("effect-plan-sha256")
    options.update({"sequence": "sealed", "output": tmp_path / "must-not-write.json",
                    "frame-witness": tmp_path / "must-not-write.jsonl"})
    argv = ["road_wait_intervention", *(item for key, value in options.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as failure:
        road_wait_intervention.main()
    assert failure.value.code == 2
    assert not options["output"].exists() and not options["frame-witness"].exists()

    options.pop("sequence")
    options["cache-pin"] = cache["train"][1]
    argv = ["road_wait_intervention", *(item for key, value in options.items() for item in (f"--{key}", str(value)))]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as failure:
        road_wait_intervention.main()
    assert failure.value.code == 2
    assert not options["output"].exists() and not options["frame-witness"].exists()
