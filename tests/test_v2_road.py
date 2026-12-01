from hashlib import sha256
import json

import numpy as np
from PIL import Image
import pytest

from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.v2.observability import (
    ROAD_AUDIT_PROTOCOL,
    ROAD_EVENT_PROTOCOL,
    BDDObservabilityAudit,
    RoadObservability,
    TrackFrameEvidence,
    evaluate_road_files,
    frame_accounting,
)
from drivesense.v2.road import (
    ROAD_PROTOCOL,
    ROAD_SPATIAL_CONTRACT,
    FrozenPatchRoad,
    RoadAlignment,
    RoadContext,
    RoadHead,
    RoadReplay,
    build_bdd_road_index,
    fit_road_head,
)


SHA = "a" * 64
RGB = "b" * 64
TARGET = "c" * 64
PIXELS = np.array([[[1, 0, 0], [0, 1, 0]], [[0, 0, 1], [1, 0, 0]]], dtype=np.float32)


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def road_sample(context, *, rgb=RGB, frame=2, time=1.0, sequence="road"):
    return context.sample((30, 33, 49, 50), sequence=sequence, frame_index=frame, timestamp=time,
                          image_shape=(100, 100, 3), rgb_sha256=rgb)


def test_current_road_context_requires_exact_frame_and_owns_immutable_area():
    original = PIXELS.copy()
    context = RoadContext("road", 2, 1.0, (100, 100), original, SHA, RGB, max_age=1)
    original[:] = 0
    with pytest.raises(ValueError):
        context.probabilities.setflags(write=True)
    result = road_sample(context)
    assert result.status == "valid"
    assert result.direct > 0 and result.boundary > 0
    assert road_sample(context, rgb="f" * 64).reason == "source_frame_mismatch"
    assert road_sample(context, frame=3, time=1.10).reason == "unverified_alignment"
    assert road_sample(context, frame=1, time=.8).reason == "future_or_invalid"
    assert road_sample(context, sequence="other").reason == "different_sequence"
    assert road_sample(context, frame=3, time=3).reason == "expired"


def test_road_alignment_needs_transform_pair_and_rejects_geometry_or_hash_mismatch():
    alignment = RoadAlignment(3, (100, 100), TARGET, RGB, ((1, 0, 5), (0, 1, 0), (0, 0, 1)), SHA)
    context = RoadContext("road", 2, 1, (100, 100), PIXELS, SHA, RGB, max_age=.5, alignment=alignment)
    assert road_sample(context, rgb=TARGET, frame=3, time=1.2).status == "valid"
    assert road_sample(context, rgb=RGB, frame=3, time=1.2).reason == "unverified_alignment"
    assert road_sample(context, rgb=TARGET, frame=4, time=1.2).reason == "unverified_alignment"
    with pytest.raises(ValueError, match="alignment"):
        RoadAlignment(3, (100, 100), TARGET, RGB, ((1, 1, 0), (0, 0, 0), (0, 0, 1)), SHA)


def test_replay_binds_same_frame_and_probability_digest(tmp_path):
    probabilities = tmp_path / "probabilities.npy"
    np.save(probabilities, PIXELS)
    manifest = tmp_path / "manifest.json"
    row = {"sequence": "road", "frame_index": 2, "timestamp": 1., "image_shape": [100, 100], "source_rgb_sha256": RGB,
           "probabilities": probabilities.name, "probability_sha256": file_sha(probabilities)}
    scope = tmp_path / "source-scope.json"
    dump(scope, {"protocol": "drivesense-road-source-scope-v1", "model_sha256": SHA, "refinement_video_ids": ["pretraining-a"]})
    dump(manifest, {"protocol": ROAD_PROTOCOL, "spatial_contract": ROAD_SPATIAL_CONTRACT, "model_sha256": SHA,
                    "source_scope": {"path": scope.name, "sha256": file_sha(scope)},
                    "fit_videos": ["one"], "roles_sha256": TARGET, "license_reference": "synthetic fixture", "frames": [row]})
    replay = RoadReplay.load(manifest)
    replay.require_confirmatory(["two"], TARGET)
    with pytest.raises(ValueError, match="disjoint"):
        replay.require_confirmatory(["ONE"], TARGET)
    assert replay.at("road", 2, 1., (100, 100, 3), RGB) is not None
    assert replay.at("road", 2, 1., (100, 100, 3), TARGET) is None
    np.save(probabilities, np.ones_like(PIXELS) / 3)
    with pytest.raises(ValueError, match="digest"):
        replay.at("road", 2, 1., (100, 100, 3), RGB)


def make_bdd_road_fixture(root, split, name, targets):
    image = root / "images" / "100k" / split / f"{name}.jpg"
    mask = root / "labels" / "drivable" / "masks" / split / f"{name}.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    mask.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.zeros((*targets.shape, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image)
    Image.fromarray(targets.astype(np.uint8)).save(mask)
    return image


def test_bdd_keyframe_head_learns_masked_dense_labels_and_does_not_fit_development(tmp_path):
    y = np.array([[0, 1, 2], [0, 1, 255]])
    train_image = make_bdd_road_fixture(tmp_path, "train", "video-a", y)
    make_bdd_road_fixture(tmp_path, "val", "video-b", y)
    make_bdd_road_fixture(tmp_path, "train", "unresolved-ignored", y)
    split = tmp_path / "roles.json"
    dump(split, {"version": 1, "train": ["video-a"], "development": ["video-b"], "final": ["video-c"]})
    index = tmp_path / "index.json"
    built = build_bdd_road_index(tmp_path, split, index)
    assert [(item["video"], item["role"]) for item in built["samples"]] == [
        ("video-a", "train"), ("video-b", "development"),
    ]
    assert all(item["frame_identity"] == "bdd100k-keyframe-10s" for item in built["samples"])
    x = np.eye(3)[np.minimum(y, 2)]
    pack = tmp_path / "patches.npy"
    np.save(pack, x)
    features = tmp_path / "patches.json"
    dump(features, {"protocol": "drivesense-road-frozen-patches-v1", "spatial_contract": ROAD_SPATIAL_CONTRACT,
                    "index_sha256": file_sha(index), "feature_model_sha256": SHA, "videos": {"video-a": {"image_sha256": file_sha(train_image),
                                                                        "patches": pack.name, "sha256": file_sha(pack)}}})
    output = tmp_path / "head.json"
    head = fit_road_head(index, tmp_path, features, output=output, epochs=10, rate=.35)
    assert head.fit_videos == ("video-a",)
    assert head.checkpoint_sha256 == file_sha(output)
    assert RoadHead.load(output).predict(x).argmax(axis=-1)[y < 3].tolist() == y[y < 3].tolist()
    adapter = FrozenPatchRoad(head, lambda image: x, SHA)
    rgb = np.zeros((16, 9, 3), dtype=np.uint8)
    assert adapter(rgb, sequence="video-a", frame_index=3, timestamp=1., rgb_sha256=RGB).probabilities.shape == (2, 3, 3)
    with pytest.raises(ValueError, match="incompatible"):
        FrozenPatchRoad(head, lambda image: x, TARGET)


def test_cross_task_road_roles_cannot_reintroduce_final_videos_for_training(tmp_path):
    split, extras = tmp_path / "roles.json", tmp_path / "extra.json"
    dump(split, {"version": 1, "train": ["a"], "development": ["b"], "final": ["c"]})
    dump(extras, {"version": 1, "train": ["C"], "development": [], "final": []})
    with pytest.raises(ValueError, match="reassign"):
        build_bdd_road_index(tmp_path, split, tmp_path / "index.json", extra_roles=extras)


BOX = (1., 2., 18., 20.)
CAR = TRACK_CLASSES.index("car")


def make_row(frame, seq="road", *, label=None, outputs=(), detections=(), status=None):
    row = {"frame": {"sequence": seq, "index": frame, "name": label or f"{frame}.jpg", "width": 100, "height": 100},
           "tracks": list(outputs), "detections": list(detections)}
    if status:
        row["replay"] = {"status": status, "finished_ms": frame * 100, "reason": "deadline_before_detection"}
    return row


def live_row(frame, *, state=None, status="timely"):
    dets = []
    tracks = []
    if state:
        dets.append({"bbox": BOX, "class_id": CAR, "state": state, "track_id": 7})
        if state == "confirmed":
            tracks.append({"bbox": BOX, "class_id": CAR, "track_id": 7})
    return make_row(frame, outputs=tracks, detections=dets, status=status)


def observe(auditor, row, states=()):
    return auditor.observe(row, sequence="road", frame_index=row["frame"]["index"],
                           timestamp=row["frame"]["index"] / 5, image_shape=(100, 100), states=states)


def test_observability_separates_observed_predicted_unknown_expired_and_drop():
    auditor = RoadObservability(max_age=.25)
    assert observe(auditor, live_row(0, state="confirmed"))["track_evidence"][0]["status"] == "observed"
    assert observe(auditor, live_row(1, status="dropped"))["events"] == [
        {"kind": "frame_dropped", "reason": "deadline_before_detection"},
    ]
    live = observe(auditor, live_row(2, state="confirmed", status="late"))
    assert live["track_evidence"][0]["status"] == "observed" and not live["delivered_by_deadline"]
    assert not any(event["kind"] == "track_reobserved" for event in live["events"])
    row = live_row(3, state="unassigned")
    row["appearance_work"] = {"limit_reasons": ["fixture_budget"]}
    predicted = observe(auditor, row, [TrackFrameEvidence(7, CAR, .4, 2, BOX)])
    assert predicted["track_evidence"][0]["status"] == "predicted"
    assert {event["kind"] for event in predicted["events"]} >= {
        "occlusion_proxy", "appearance_budget_limited", "track_observation_gap", "detected_unconfirmed",
    }
    assert observe(auditor, live_row(4), [TrackFrameEvidence(7, CAR, .4)])["track_evidence"][0]["status"] == "expired"
    actual = observe(auditor, live_row(5, state="confirmed"))
    assert {"kind": "track_reobserved", "track_id": 7, "prior_occlusion_proxy": True} in actual["events"]
    unknown = observe(auditor, live_row(6), [TrackFrameEvidence(9, CAR, 1.2)])
    assert unknown["track_evidence"][0]["status"] == "unknown"


def label(name, ident="p", category="car", *, occluded=False):
    return {"name": name, "attributes": {"timeofday": "night"}, "labels": [
        {"id": ident, "category": category, "box2d": dict(zip(("x1", "y1", "x2", "y2"), BOX)),
         "attributes": {"occluded": occluded}},
    ]}


def test_offline_events_use_actual_annotation_identity_and_rider_coverage():
    audit = BDDObservabilityAudit(["car", "bicycle"], dense_count=2)
    audit.consume(label("0.jpg"), live_row(0, state="confirmed"))
    audit.consume(label("1.jpg", occluded=True), live_row(1, status="late"))
    audit.consume(label("2.jpg"), live_row(2, state="confirmed"))
    bike = {"state": "confirmed", "class_id": TRACK_CLASSES.index("bicycle"), "track_id": 2, "bbox": BOX}
    audit.consume(label("3.jpg", "r", "rider"), make_row(3, outputs=[bike], detections=[bike], status="timely"))
    audit.consume(label("4.jpg", "new"), live_row(4, status="dropped"))
    report = audit.report(planned=6)
    assert report["strata"]["reappeared_after_annotated_occlusion"]["identity_restored"] == 1
    assert report["strata"]["first_visible_annotated"]["dropped_frame"] == 1
    assert report["strata"]["class:rider"]["unsupported_gt"] == 1
    assert report["strata"]["class:rider"]["detector_miss"] == 1
    assert report["strata"]["left_censored"]["eligible_gt"] == 1
    assert report["accounting"] == {"planned": 6, "processed": 4, "completed": 4, "timely": 3, "timed_out": 1,
                                    "dropped": 1, "unfinished": 1, "completed_unpaced": 0}
    assert any(event["scope"] == "offline_gt" for event in report["events"])


def test_annotation_reader_aligns_sorted_names_and_retains_missing_frames(tmp_path):
    counts = frame_accounting([{}, {}])
    assert counts["completed_unpaced"] == 2 and counts["timely"] == 0
    with pytest.raises(ValueError, match="cannot mix"):
        frame_accounting([{}, {"replay": {"status": "timely"}}])
    rows = [make_row(0, label="missing-index-is-ok.jpg"), make_row(1)]
    preds = tmp_path / "tracks.jsonl"
    preds.write_text("\n".join(map(json.dumps, [{"type": "tracks"}, *rows])) + "\n", encoding="utf-8")
    dump(tmp_path / "road.json", [label("missing-index-is-ok.jpg") | {"frameIndex": 129}])
    report = evaluate_road_files(preds, tmp_path, tmp_path / "output.json", supported_classes=["car"])
    assert report["gt_missing_frames"] == 1 and report["accounting"]["planned"] == 2
    assert report["events"][0]["outcome"] == "detector_miss"


def test_population_and_sequence_strata_invariant_to_deadlines_and_budget_limits():
    timely = BDDObservabilityAudit(["car", "pedestrian"])
    overloaded = BDDObservabilityAudit(["car", "pedestrian"])
    mixed = label("0.jpg")
    mixed["attributes"] |= {"scene": "city intersection", "weather": "rainy"}
    mixed["labels"] += label("0.jpg", "walker", "pedestrian")["labels"]
    limited = live_row(0, state="confirmed", status="late")
    limited["appearance_work"] = {"limit_reasons": ["deadline_exhausted"]}
    timely.consume(mixed, live_row(0, state="confirmed"))
    overloaded.consume(mixed, limited)
    left, right = timely.report(), overloaded.report()
    assert left["annotation_population_sha256"] == right["annotation_population_sha256"]
    assert left["protocol"] == ROAD_AUDIT_PROTOCOL
    assert left["runtime_event_protocol"] == ROAD_EVENT_PROTOCOL
    assert left["strata"]["intersection"]["eligible_gt"] == right["strata"]["intersection"]["eligible_gt"] == 2
    assert left["by_sequence"]["road"]["mixed_traffic"]["confirmed"] == 1
    assert right["by_sequence"]["road"]["mixed_traffic"]["late_frame"] == 2
    assert right["strata"]["timeofday:night"]["eligible_gt"] == 2
    assert right["strata"]["weather:rainy"]["eligible_gt"] == 2
    assert "resource_pressure_diagnostic" not in right["strata"]
    assert right["diagnostics"]["resource_pressure_diagnostic"]["late_frame"] == 2
    assert not left["diagnostics"]


def test_visibility_censoring_does_not_invent_first_appearance_or_identity_restoration():
    audit = BDDObservabilityAudit(["car"])
    audit.consume(label("0.jpg"), live_row(0, state="confirmed"))
    audit.consume(None, live_row(1, status="dropped"))
    audit.consume(label("2.jpg"), live_row(2, state="confirmed"))
    audit.consume(label("3.jpg", "new"), live_row(3, state="confirmed"))
    report = audit.report()
    assert report["strata"]["visibility_gap_censored"]["eligible_gt"] == 1
    assert "gt_with_prior_track_anchor" not in report["strata"]["visibility_gap_censored"]
    assert report["strata"]["first_visibility_censored"]["eligible_gt"] == 1
    assert "first_visible_annotated" not in report["strata"]
    assert not {"identity_restored", "identity_discontinuous"} & report["strata"]["all"].keys()


def test_visible_empty_frame_establishes_unmarked_gap_and_ambiguous_id_clears_anchor():
    audit = BDDObservabilityAudit(["car"])
    audit.consume(label("0.jpg"), live_row(0, state="confirmed"))
    empty = label("1.jpg") | {"labels": []}
    audit.consume(empty, live_row(1))
    audit.consume(label("2.jpg"), live_row(2, state="confirmed"))
    det = {"bbox": BOX, "class_id": CAR, "state": "confirmed", "track_id": 7}
    alt = det | {"track_id": 8}
    audit.consume(label("3.jpg"), make_row(3, outputs=[det, alt], detections=[det, alt], status="timely"))
    audit.consume(label("4.jpg", occluded=True), live_row(4))
    audit.consume(label("5.jpg"), live_row(5, state="confirmed"))
    report = audit.report()
    assert report["strata"]["reappeared_after_unmarked_visibility_gap"]["identity_restored"] == 1
    assert report["strata"]["reappeared_after_annotated_occlusion"]["confirmed"] == 1
    assert "identity_restored" not in report["strata"]["reappeared_after_annotated_occlusion"]
    assert report["strata"]["all"]["identity_ambiguous"] == 1
    assert report["strata"]["all"]["localized_delivery"] == 4


def test_final_audit_checks_entire_sealed_frame_stream_and_needs_no_output_file(tmp_path):
    gt = tmp_path / "road.json"
    dump(gt, [label("0.jpg") | {"frameIndex": 0}, label("1.jpg") | {"frameIndex": 1, "labels": None}])
    scope = {
        "role": "final",
        "sequences": ["road"],
        "final_seal_sha256": SHA,
        "core_evidence": {"labels_sha256": {"road": file_sha(gt)}, "frames_per_sequence": {"road": 2}},
    }
    header = {"type": "tracks", "manifest": {"evaluation_scope": scope}}
    preds = tmp_path / "tracks.jsonl"

    def publish(*rows):
        preds.write_text("\n".join(map(json.dumps, [header, *rows])) + "\n", encoding="utf-8")

    publish(live_row(0, state="confirmed"))
    with pytest.raises(ValueError, match="every sealed sequence and frame"):
        evaluate_road_files(preds, tmp_path, supported_classes=["car"])
    publish(live_row(0, state="confirmed"), live_row(1, status="dropped"))
    report = evaluate_road_files(preds, tmp_path, supported_classes=["car"])
    assert report["evaluation_scope"] == scope
    assert report["gt_missing_frames"] == 0 and report["gt_unlabeled_frames"] == 1
    assert report["strata"]["all"]["eligible_gt"] == 1
    assert report["accounting"]["planned"] == 2
    assert report["annotation_frames_by_sequence"] == {"road": 2}
