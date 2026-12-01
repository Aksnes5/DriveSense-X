"""Pair policy traces on the same synthetic GT windows and real geometry."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense import runtime
from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.common import write_json
from drivesense.tracking import Detection
from drivesense.v2.road_crop_audit import audit_road_crops
from drivesense.v2.road_crop_wait import CONTINUOUS, PROTOCOL, audit_road_crop_wait
from test_v2_road_crop_audit import LABEL, MARKED, RIGHT, SEQUENCE, SHA, box, encode, fixture, person, write_stream


def streams(tmp_path, frames, *, mode="paced_replay", role="development"):
    header, rows, baseline = fixture(tmp_path, frames, mode=mode, role=role)
    detector = header["manifest"]["config"]["detector"]
    for index, row in enumerate(rows):
        row["rgb_sha256"] = f"{index:064x}"
        if row["detector"] is not None:
            row["detector"].update(kind=detector["kind"], resolution=detector["resolution"])
    return header, rows, deepcopy(rows), baseline, tmp_path / "candidate.jsonl"


def paired(tmp_path, generated, **kwargs):
    header, left, right, baseline, candidate = generated
    write_stream(baseline, header, left)
    write_stream(candidate, header, right)
    return audit_road_crop_wait(baseline, candidate, tmp_path, **kwargs)


def test_pairs_crop_wait_censor_and_longest_skip_with_late_physical_work(tmp_path):
    frames = [
        ([person("A")], [box()], 20),
        ([person("A", occluded=True)], [], 20),
        ([person("A")], [box()], 116),
        ([person("A")], [box()], 25),
        ([person("A"), person("R", RIGHT, category="rider")], [box()], 25),
        *[([person("A")], [box()], 25)] * 5,
    ]
    generated = streams(tmp_path, frames)
    _, left, right, _, _ = generated
    encode(left[2], 0, steps=({"index": 0, "status": "road_reserved", "road_priority": "reobservation_candidate"},))
    right[3].update(detector=None, detections=[], tracks=[])
    right[3].pop("appearance_work")
    right[3]["v2_evidence"]["action"] = None
    right[3]["replay"].update(status="dropped", finished_ms=None)
    encode(right[4], 0)
    encode(left[8], 0)
    output = tmp_path / "wait.json"
    result = paired(tmp_path, generated, output=output, horizon_frames=3, include_windows=True)
    assert output.is_file() and result["protocol"] == PROTOCOL
    assert result["scope"]["supported_protected_classes"] == ["pedestrian"]
    assert result["scope"]["excluded_unsupported_protected_classes"] == ["rider"]
    assert result["input"]["offered_frames"] == 10
    assert result["input"]["frames_with_ordered_detector_rows_verified_in_both"] == 9
    assert result["input"]["frames_without_both_detector_rows"] == 1
    marked = result["cohorts"][MARKED]["class:pedestrian"]
    assert marked["windows"] == 1
    assert marked["baseline"]["first_crop_status"] == {"verified_crop": 1}
    assert marked["baseline"]["counts"]["encoded_on_late_frames"] == 1
    assert marked["baseline"]["counts"]["encoded_on_timely_frames"] == 0
    assert marked["baseline"]["counts"]["road_reserved_encoded"] == 1
    assert marked["candidate"]["first_crop_censor_reasons"] == {"dropped_before_crop_work": 1}
    assert marked["candidate"]["counts"]["encoded_on_timely_frames"] == 1
    assert marked["candidate"]["counts"]["delivery:dropped"] == 1
    assert marked["baseline"]["longest_observed_eligible_skip_run_distribution"] == {3: 1}
    assert marked["candidate"]["longest_observed_eligible_skip_run_distribution"] == {1: 1}
    assert marked["paired_first_crop_by_frame_offset"][0] == {"verified_crop|known_no_crop": 1}
    assert marked["paired_first_crop_by_frame_offset"][2] == {"verified_crop|censored": 1}
    assert marked["paired_exact_first_crop_offset_difference"]["windows_with_two_verified_first_crops"] == 0
    assert marked["paired_observed_skip_run_difference"]["windows_without_evidence_gaps"] == 0
    assert marked["paired_jointly_auditable_eligible"]["candidate"]["denominator"] == 3
    assert marked["paired_jointly_auditable_eligible"]["candidate_minus_baseline_fraction"] == 0
    episode = next(item for item in result["windows"] if item["cohort"] == MARKED)
    assert episode["candidate"]["verified_crop_offset"] is None
    assert episode["candidate"]["first_recorded_crop_offset"] == 2
    assert episode["candidate"]["contiguous_known_frames"] == 1
    reference = result["cohorts"][CONTINUOUS]["all"]
    assert reference["windows"] == 1
    assert reference["baseline"]["verified_first_crop_offset_distribution"] == {2: 1}
    assert reference["baseline"]["eligible_skips_before_verified_crop_distribution"] == {2: 1}
    assert reference["candidate"]["first_crop_status"] == {"no_crop_through_horizon": 1}


def test_missing_ambiguous_and_known_ineligible_break_eligible_skip_runs(tmp_path):
    frames = [
        ([person("A")], [box()], 20),
        ([person("A", occluded=True)], [], 20),
        ([person("A")], [box(), box(8)], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box(score=.2, state="below_tracker_threshold")], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box()], 20),
        ([person("A")], [box()], 20),
    ]
    generated = streams(tmp_path, frames)
    _, left, right, _, _ = generated
    right[5].pop("v2_evidence")
    encode(left[7], 0)
    encode(right[7], 0)
    result = paired(tmp_path, generated, horizon_frames=6, include_windows=True)
    report = result["cohorts"][MARKED]["all"]
    assert report["baseline"]["first_crop_censor_reasons"] == {"detector_attribution_ambiguous": 1}
    assert report["candidate"]["counts"]["allocation:crop_evidence_missing"] == 1
    assert report["baseline"]["counts"]["allocation:below_crop_threshold"] == 1
    assert report["baseline"]["longest_observed_eligible_skip_run_distribution"] == {2: 1}
    assert report["candidate"]["longest_observed_eligible_skip_run_distribution"] == {1: 1}
    assert result["windows"][0]["baseline"]["first_recorded_crop_offset"] == 5
    assert result["windows"][0]["baseline"]["verified_crop_offset"] is None


def test_partial_reference_window_keep_exact_hits_and_gt_end_censor(tmp_path):
    frames = [([], [], 20)] + [([person("A")], [box()], 20)] * 5
    generated = streams(tmp_path, frames, mode="offline")
    _, left, right, _, _ = generated
    encode(left[4], 0)
    encode(right[5], 0)
    result = paired(tmp_path, generated, horizon_frames=2, include_windows=True)
    group = result["cohorts"][CONTINUOUS]["all"]
    assert result["measurement_mode"] == "offline"
    assert group["baseline"]["counts"]["delivery:unpaced_completed"] == 2
    assert group["paired_exact_first_crop_offset_difference"] == {
        "windows_with_two_verified_first_crops": 1, "candidate_minus_baseline_distribution": {1: 1},
    }
    assert group["paired_first_crop_by_frame_offset"][2] == {"verified_crop|verified_crop": 1}
    right[5]["v2_evidence"]["action"].update(requested_crops=[], encoded_crops=[])
    right[5]["appearance_work"]["encoded_crops"] = 0
    result = paired(tmp_path, generated, horizon_frames=2)
    group = result["cohorts"][CONTINUOUS]["all"]
    assert group["candidate"]["first_crop_censor_reasons"] == {"gt_window_end": 1}
    assert group["paired_first_crop_by_frame_offset"][2] == {"verified_crop|censored": 1}


def test_reference_receipts_leave_existing_crop_reports_unchanged_by_default(tmp_path):
    generated = streams(tmp_path, [([person("A")], [box()], 20)] * 2)
    header, left, _, baseline, _ = generated
    write_stream(baseline, header, left)
    previous = audit_road_crops(baseline, tmp_path, include_objects=True)
    expanded = audit_road_crops(baseline, tmp_path, include_objects=True, include_reference_objects=True)
    refs = expanded.pop("reference_object_frames")
    assert previous == expanded
    assert [(row["gt_id"], row["frame"]) for row in refs] == [("A", 1)]


def test_synthetic_scope_survives_single_and_paired_audits(tmp_path):
    generated = streams(tmp_path, [([person("A")], [box()], 20)] * 2)
    header, _, right, baseline, candidate = generated
    marker = "scripted-crop-fixture-v1"
    header["manifest"]["synthetic_provenance"] = marker
    report = paired(tmp_path, generated)
    single = audit_road_crops(baseline, tmp_path)
    for item in (single, report):
        assert item["evidence_level"] == "synthetic_contract_only"
        assert item["synthetic_provenance"] == marker

    ordinary = deepcopy(header)
    ordinary["manifest"].pop("synthetic_provenance")
    write_stream(candidate, ordinary, right)
    with pytest.raises(ValueError, match="matching synthetic provenance"):
        audit_road_crop_wait(baseline, candidate, tmp_path)
    ordinary["manifest"]["synthetic_provenance"] = []
    write_stream(candidate, ordinary, right)
    with pytest.raises(ValueError, match="explicit provenance label"):
        audit_road_crops(candidate, tmp_path)


def test_pairs_normal_runtime_streams_with_local_model_stubs(tmp_path, monkeypatch):
    frames = tmp_path / "images" / SEQUENCE
    frames.mkdir(parents=True)
    labels = [person("A"), person("A", occluded=True), person("A"), person("A")]
    write_json(tmp_path / f"{SEQUENCE}.json", [
        {"frameIndex": index, "name": f"{index:07}.jpg", "labels": [label]} for index, label in enumerate(labels)
    ])
    for index in range(len(labels)):
        Image.new("RGB", (100, 100), (index, 20, 40)).save(frames / f"{index:07}.jpg")
    detection_model, encoder = tmp_path / "detector.pt", tmp_path / "encoder.pt"
    detection_model.write_bytes(b"local detector stub")
    encoder.write_bytes(b"local encoder stub")
    monkeypatch.setattr(runtime, "create_encoder", lambda _: lambda _image, boxes: np.ones((len(boxes), 2)))

    def detections(batch, _resolution):
        return [[] if frame.index == 1 else [Detection((6., 8., 18., 31.), .85, LABEL)] for frame in batch]

    paths = []
    for name, cap in (("full", None), ("none", 0)):
        paths.append(tmp_path / f"{name}.jsonl")
        cfg = ExperimentConfig(
            detector=DetectorConfig(class_space="coco", weights=str(detection_model)), event_audit=True,
            encoder_checkpoint=str(encoder), tracker={"scheduler": "full", "confirm_hits": 1, "max_features": cap},
            v2={"trace": True},
        )
        args = SimpleNamespace(source=str(frames.parent), source_kind="mot", output=paths[-1], cache=None,
                               video=None, debug=False, measure_source_identity=True,
                               evaluation_scope={"role": "development", "sequences": [SEQUENCE], "policy_sha256": SHA})
        runtime.infer(args, cfg, detector_factory=lambda *_: SimpleNamespace(predict=detections))
    report = audit_road_crop_wait(*paths, tmp_path, horizon_frames=1)
    row = report["cohorts"][MARKED]["all"]
    assert report["input"]["frames_with_ordered_detector_rows_verified_in_both"] == len(labels)
    assert row["paired_jointly_auditable_eligible"]["baseline"]["fraction"] == 1.
    assert row["paired_jointly_auditable_eligible"]["candidate"]["fraction"] == 0.
    assert row["candidate"]["first_crop_status"] == {"no_crop_through_horizon": 1}


@pytest.mark.parametrize(("corruption", "error"), [
    ("rgb", "identical RGB"), ("detection", "detector boxes, scores or classes"),
    ("planned", "same ordered native"), ("encoder", "same fixed detector"),
    ("hardware", "report different device"), ("role", "requested held-out role"),
])
def test_pair_rejects_different_native_input_or_role(tmp_path, corruption, error):
    header, left, right, baseline, candidate = streams(
        tmp_path, [([person("A")], [box()], 20)] * 2,
        role="final" if corruption == "role" else "development",
    )
    other = deepcopy(header)
    if corruption == "rgb":
        right[0].update(rgb_sha256="0" * 63 + "9")
    elif corruption == "detection":
        right[0]["detections"][0].update(confidence=.92)
    elif corruption == "planned":
        right.pop()
    elif corruption == "encoder":
        other["manifest"]["models"]["encoder"]["sha256"] = SHA
    elif corruption == "hardware":
        other["manifest"]["paced_hardware"] = {"device": "different"}
    write_stream(baseline, header, left)
    write_stream(candidate, other, right)
    with pytest.raises(ValueError, match=error):
        audit_road_crop_wait(baseline, candidate, tmp_path)
