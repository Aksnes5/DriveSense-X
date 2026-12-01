"""Held-out crop diagnostics with synthetic runtime receipts and native BDD geometry."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense import runtime
from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.v2 import EVIDENCE_PROTOCOL, PROTOCOL
from drivesense.tracking import Detection
from drivesense.v2.road_crop_audit import ROAD_CROP_AUDIT_PROTOCOL, audit_road_crops


SEQUENCE = "road_clip"
SHA = "c" * 64
ENCODER = "e" * 64
LABEL = TRACK_CLASSES.index("pedestrian")
LEFT = (6, 8, 17, 30)
RIGHT = (54, 8, 69, 34)
MARKED = "reappeared_after_annotated_occlusion"
FIRST = "first_visible_annotated"


def person(identity, bounds=LEFT, *, category="pedestrian", occluded=False):
    return {"id": identity, "category": category, "attributes": {"occluded": occluded},
            "box2d": dict(zip(("x1", "y1", "x2", "y2"), bounds))}


def box(track=7, bounds=LEFT, *, score=.8, state="confirmed", category=LABEL):
    x1, y1, x2, y2 = bounds
    return {"track_id": track, "class_id": category, "bbox": [x1, y1, x2 + 1, y2 + 1],
            "state": state, "confidence": score}


def write_stream(path, header, rows):
    path.write_text("".join(json_line(value) + "\n" for value in (header, *rows)), encoding="utf-8")


def fixture(tmp_path, frames, *, mode="paced_replay", role="development"):
    annotations = tmp_path / f"{SEQUENCE}.json"
    write_json(annotations, [
        {"frameIndex": index, "name": f"{index:07}.jpg", "labels": labels,
         "attributes": {"timeofday": "night", "scene": "city intersection"}}
        for index, (labels, _, _) in enumerate(frames)
    ])
    paced = mode == "paced_replay"
    config = ExperimentConfig(detector=DetectorConfig(class_space="coco"), event_audit=True, v2={"trace": True},
                              replay_fps=5 if paced else None, replay_deadline_ms=100 if paced else None)
    manifest = {
        "measurement_mode": mode, "detection_attribution": 1, "config": asdict(config), "source": {"kind": "mot"},
        "evaluation_scope": {"role": role, "sequences": [SEQUENCE], "policy_sha256": SHA},
        "models": {"detector": {"sha256": SHA}, "encoder": {"sha256": ENCODER}},
        "v2": {"v2_protocol": PROTOCOL, "evidence_protocol": EVIDENCE_PROTOCOL},
    }
    if not paced and mode == "cache_replay":
        manifest["detection_cache"] = {"detector_models": {"detector": {"sha256": SHA}}}
        manifest["detection_cache_sha256"] = "d" * 64
        manifest["models"].pop("detector")
    if role == "final":
        manifest["evaluation_scope"].update(
            final_seal_sha256="f" * 64, core_evidence={
                "labels_sha256": {SEQUENCE: digest_file(annotations)["sha256"]},
                "frames_per_sequence": {SEQUENCE: len(frames)},
            },
        )
    rows = []
    for index, (_, detections, elapsed) in enumerate(frames):
        time = index / 5
        row = {
            "frame": {"sequence": SEQUENCE, "index": index, "name": f"{index:07}.jpg", "time_seconds": time,
                      "width": 100, "height": 100},
            "detector": {"name": "base", "model_sha256": SHA} if elapsed is not None else None,
            "detections": detections, "tracks": [item for item in detections if item["state"] == "confirmed"],
            "v2_evidence": {"protocol": EVIDENCE_PROTOCOL, "source_time": time, "action": None},
        }
        if elapsed is not None:
            row["v2_evidence"]["action"] = {"timestamp": time, "requested_crops": [], "encoded_crops": [],
                                           "externally_supplied": [], "crop_steps": []}
            row["appearance_work"] = {"eligible_crops": sum(item["confidence"] >= .5 for item in detections),
                                       "encoded_crops": 0}
        if paced:
            row["replay"] = {"scheduled_ms": 200 * index,
                             "finished_ms": None if elapsed is None else 200 * index + elapsed,
                             "status": "dropped" if elapsed is None else "late" if elapsed > 100 else "timely"}
        rows.append(row)
    path = tmp_path / "tracks.jsonl"
    header = {"type": "tracks", "version": 1, "manifest": manifest}
    write_stream(path, header, rows)
    return header, rows, path


def encode(row, *indices, steps=()):
    row["v2_evidence"]["action"].update(requested_crops=list(indices), encoded_crops=list(indices),
                                       crop_steps=list(steps))
    row["appearance_work"]["encoded_crops"] = len(indices)


def test_physical_late_crop_and_gt_episode_outcome_use_separate_denominators(tmp_path):
    frames = [
        ([person("A")], [box()], 20),
        ([person("A", occluded=True)], [], 20),
        ([person("A"), person("R", RIGHT, category="rider")], [box()], 116),
        ([person("A")], [box(9)], 25),
        ([person("A")], [], None),
        ([person("A")], [box()], 25),
        ([person("A")], [], 21),
        ([person("A")], [box(score=.05, state="below_tracker_threshold")], 28),
        ([person("A")], [box()], 20),
    ]
    header, rows, path = fixture(tmp_path, frames)
    encode(rows[2], 0, steps=({"index": 0, "status": "road_reserved", "road_priority": "reobservation_candidate"},))
    encode(rows[5], 0)
    rows[5].pop("v2_evidence")
    rows[8]["v2_evidence"]["action"]["externally_supplied"] = [0]
    rows[8]["appearance_work"]["eligible_crops"] = 0
    write_stream(path, header, rows)

    output = tmp_path / "crop.json"
    result = audit_road_crops(path, tmp_path, output, horizon_frames=6, include_objects=True)
    assert output.is_file() and result["protocol"] == ROAD_CROP_AUDIT_PROTOCOL
    assert result["crop_work"]["offered_frames"] == 9
    assert result["crop_work"]["completed_frames"] == 8
    assert result["crop_work"]["reported_encoded_crops"] == 2
    assert result["crop_work"]["reported_encoded_on_late_frames"] == 1
    assert result["crop_work"]["reported_encoded_crops_without_index_evidence"] == 1
    assert result["crop_work"]["completed_frames_without_reconciled_crop_evidence"] == 1
    assert result["crop_work"]["encoded_linked_to_episode_window"] == 1
    assert result["episode_starts"] == {MARKED: 1, FIRST: 1}
    assert result["excluded_gt_starts"] == {"left_censored": 1}

    after_return = result["cohorts"][MARKED]
    onset = after_return["onset"]["all"]
    assert onset == after_return["onset"]["nighttime"]
    assert onset["rates"]["encoded_per_reconciled_supported_crop_eligible"] == {
        "count": 1, "denominator": 1, "fraction": 1.0,
    }
    assert onset["counts"]["encoded_on_late_frames"] == onset["counts"]["road_reserved_encoded"] == 1
    assert onset["allocation"] == {"encoded": 1}
    assert onset["association_outcomes"] == {"late_frame": 1}
    assert onset["verified_id_continuity"] == {}
    assert onset["supported_by_allocation"]["encoded"] == {
        "visible_object_frames": 1, "delivery:late": 1, "attribution:late_frame": 1,
    }

    near = after_return["followup_1_to_2"]["all"]
    assert near["delivery"] == {"timely": 1, "dropped": 1}
    assert near["allocation"] == {"eligible_not_encoded": 1, "dropped_before_crop_work": 1}
    assert near["verified_id_continuity"] == {"different_id": 1}
    distant = after_return["followup_after_2"]["all"]
    assert distant["allocation"] == {"crop_evidence_missing": 1, "no_matching_detector_box": 1,
                                     "below_crop_threshold": 1, "externally_supplied_feature": 1}
    assert distant["verified_id_continuity"] == {"same_id": 2}
    assert distant["rates"]["encoded_per_supported_visible"] == {"count": 0, "denominator": 4, "fraction": 0.0}
    assert distant["rates"]["encoded_per_reconciled_supported_crop_eligible"]["fraction"] is None
    rider = result["cohorts"][FIRST]["onset"]["class:rider"]
    assert rider["counts"]["unsupported_visible_object_frames"] == 1
    assert rider["rates"]["encoded_per_supported_visible"]["denominator"] == 0
    onset_receipt = next(item for item in result["object_frames"] if item["gt_id"] == "A" and item["frame"] == 2)
    assert onset_receipt["detection_index"] == 0 and onset_receipt["same_as_prior_id"] is None


def test_censors_alternate_optimal_box_links_and_keeps_unlinked_compute(tmp_path):
    frames = [
        ([], [], 20),
        ([person("A"), person("B")], [box(1), box(2), box(3, RIGHT)], 20),
    ]
    header, rows, path = fixture(tmp_path, frames)
    encode(rows[1], 0, 2, steps=({"index": 0, "status": "factorized_value", "road_priority": None},))
    write_stream(path, header, rows)
    result = audit_road_crops(path, tmp_path, include_objects=True, horizon_frames=0)
    assert result["crop_work"]["reconciled_encoded_crops"] == 2
    assert result["crop_work"]["reconciled_crops_not_linked_to_unique_visible_gt"] == 2
    onset = result["cohorts"][FIRST]["onset"]["same_class_overlap"]
    assert onset["allocation"] == {"detector_attribution_ambiguous": 2}
    assert onset["association_outcomes"] == {"identity_ambiguous": 2}
    assert all(item["detection_index"] is None for item in result["object_frames"])


def test_reference_excludes_onset_and_censored_unknown_frames(tmp_path):
    frames = [
        ([], [], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box(state="tentative")], 20),
        (None, [box()], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box()], 20),
    ]
    header, rows, path = fixture(tmp_path, frames)
    for index in (3, 4, 5):
        encode(rows[index], 0)
    write_stream(path, header, rows)
    result = audit_road_crops(path, tmp_path, horizon_frames=1)
    ref = result["continuous_visible_reference"]["all"]
    assert result["gt_unlabeled_frames"] == 1
    assert result["excluded_gt_starts"] == {"visibility_gap_censored": 1}
    assert result["crop_work"]["reconciled_encoded_crops"] == 3
    assert result["crop_work"]["encoded_linked_to_continuous_reference"] == 1
    assert result["crop_work"]["reconciled_crops_not_linked_to_unique_visible_gt"] == 1
    assert ref["rates"]["encoded_per_reconciled_supported_crop_eligible"] == {
        "count": 1, "denominator": 2, "fraction": .5,
    }
    assert ref["association_outcomes"] == {"confirmation_pending": 1, "confirmed": 1}
    assert ref["supported_by_allocation"]["encoded"]["attribution:confirmation_pending"] == 1
    assert set(result["cohorts"][FIRST]) == {"onset", "followup_1_to_2"}


def test_unpaced_cache_and_final_seal_are_explicit(tmp_path):
    header, rows, path = fixture(tmp_path, [([], [], 20), ([person("A")], [box()], 20)],
                                 mode="cache_replay", role="final")
    rows[1]["detector"].pop("model_sha256")
    encode(rows[1], 0, steps=({"index": 0, "status": "factorized_value", "road_priority": None},))
    write_stream(path, header, rows)
    with pytest.raises(ValueError, match="requested held-out role"):
        audit_road_crops(path, tmp_path)
    report = audit_road_crops(path, tmp_path, role="final")
    onset = report["cohorts"][FIRST]["onset"]["all"]
    assert report["evaluation_scope"]["role"] == "final"
    assert report["input"]["detection_cache_sha256"] == "d" * 64
    assert report["scope"]["unpaced_frames"] == "no_service_deadline_claim"
    assert onset["delivery"] == {"unpaced_completed": 1}
    assert onset["planner_steps"] == {"factorized_value": 1}
    assert onset["association_outcomes"] == {"confirmed": 1}

    header["manifest"]["evaluation_scope"]["core_evidence"]["labels_sha256"][SEQUENCE] = "b" * 64
    write_stream(path, header, rows)
    with pytest.raises(ValueError, match="changed after final sealing"):
        audit_road_crops(path, tmp_path, role="final")


def test_reads_actual_runtime_receipts_from_local_stub_models(tmp_path, monkeypatch):
    frame_dir = tmp_path / "images" / SEQUENCE
    frame_dir.mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (100, 100), (index, 70, 140)).save(frame_dir / f"{index:07}.jpg")
    frame_labels = [[], [person("A")], [person("A")]]
    write_json(tmp_path / f"{SEQUENCE}.json", [
        {"frameIndex": index, "name": f"{index:07}.jpg", "labels": labels}
        for index, labels in enumerate(frame_labels)
    ])
    detector, encoder = tmp_path / "fake-detector.pt", tmp_path / "fake-encoder.pt"
    detector.write_bytes(b"synthetic detector identity")
    encoder.write_bytes(b"synthetic encoder identity")
    monkeypatch.setattr(runtime, "create_encoder", lambda _: lambda _image, boxes: np.ones((len(boxes), 2)))

    def detect(frames, _resolution):
        return [[] if not frame.index else [Detection((6., 8., 18., 31.), .85, LABEL)] for frame in frames]

    config = ExperimentConfig(
        detector=DetectorConfig(class_space="coco", weights=str(detector)), event_audit=True,
        encoder_checkpoint=str(encoder), tracker={"scheduler": "full", "confirm_hits": 1}, v2={"trace": True},
    )
    args = SimpleNamespace(
        source=str(frame_dir.parent), source_kind="mot", output=tmp_path / "runtime.jsonl", cache=None,
        video=None, debug=False, evaluation_scope={"role": "development", "sequences": [SEQUENCE], "policy_sha256": SHA},
    )
    runtime.infer(args, config, detector_factory=lambda *_: SimpleNamespace(predict=detect))
    result = audit_road_crops(args.output, tmp_path, include_objects=True)
    assert result["input"]["detector_sha256"] == digest_file(detector)["sha256"]
    assert result["input"]["encoder_sha256"] == digest_file(encoder)["sha256"]
    assert result["crop_work"]["reported_encoded_crops"] == 2
    assert result["crop_work"]["reconciled_crops_not_linked_to_unique_visible_gt"] == 0
    assert [item["allocation"] for item in result["object_frames"]] == ["encoded", "encoded"]
    assert [item["association_outcome"] for item in result["object_frames"]] == ["confirmed", "confirmed"]


@pytest.mark.parametrize(("fault", "error"), [
    ("missing_frame", "complete annotated"), ("wrong_detector", "registered fixed detector"),
    ("miscount", "contradict measured"), ("bad_eligibility", "eligibility"),
    ("dropped_work", "Dropped road frame"), ("wrong_cadence", "recorded offered cadence"),
    ("stale_action", "stale V2 crop action"), ("refresh", "fixed detector and encoder"),
])
def test_rejects_incompatible_workload_and_crop_evidence(tmp_path, fault, error):
    header, rows, path = fixture(tmp_path, [([], [], 20), ([person("A")], [box()], 20)])
    if fault == "missing_frame":
        rows.pop()
    elif fault == "wrong_detector":
        rows[1]["detector"]["model_sha256"] = "b" * 64
    elif fault == "miscount":
        rows[1]["appearance_work"]["encoded_crops"] = 1
    elif fault == "bad_eligibility":
        rows[1]["appearance_work"]["eligible_crops"] = 0
    elif fault == "dropped_work":
        rows[1]["replay"].update(status="dropped", finished_ms=None)
        rows[1]["detector"] = None
    elif fault == "wrong_cadence":
        rows[1]["replay"]["scheduled_ms"] = 210
    elif fault == "stale_action":
        rows[1]["v2_evidence"]["action"]["timestamp"] = 0
    elif fault == "refresh":
        header["manifest"]["config"]["refresh_interval"] = 5
    write_stream(path, header, rows)
    with pytest.raises(ValueError, match=error):
        audit_road_crops(path, tmp_path)
