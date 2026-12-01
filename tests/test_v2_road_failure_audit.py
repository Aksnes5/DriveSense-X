"""Offline attribution preserves offered populations and separates road failure stages."""

from copy import deepcopy
from dataclasses import asdict, replace
import sys

import pytest

from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import json_line, read_json, write_json
from drivesense.v2.road_compare import compare_roads
from drivesense.v2.road_episodes import RoadEpisodeFrame, evaluate_road_episodes
from drivesense.v2.road_failure_audit import FAILURE_PROTOCOL, _classify, audit_road_failures, main
from drivesense.v2.road_service_curve import compare_service_curves


BOX = [10, 20, 30, 50]
CATEGORY = TRACK_CLASSES.index("pedestrian")
RECOVERY = "reappeared_after_annotated_occlusion"


@pytest.fixture
def road(tmp_path):
    def fixture(*, mode="paced_replay", category="pedestrian", class_space="bdd", first_seen=False,
                replay_deadline_ms=100, single_visible_return=False):
        paced = mode == "paced_replay"
        config = ExperimentConfig(
            detector=DetectorConfig(weights="detector.pt", class_space=class_space),
            encoder_checkpoint="encoder.pt", event_audit=True,
            replay_fps=5 if paced else None, replay_deadline_ms=replay_deadline_ms if paced else None,
        )
        header = {"type": "tracks", "version": 1, "manifest": {
            "measurement_mode": mode, "config": asdict(config), "source": {"kind": "mot"},
            "models": {"detector": {"sha256": "a" * 64}, "encoder": {"sha256": "c" * 64}},
            "evaluation_scope": {"role": "development", "sequences": ["clip"], "policy_sha256": "d" * 64},
        }}
        labels, rows = [], []
        for index in range(4):
            name = f"{index:07}.jpg"
            labels.append({"frameIndex": index, "name": name, "attributes": {"timeofday": "night"},
                           "labels": [{"id": "person", "category": category,
                                       "box2d": dict(zip(("x1", "y1", "x2", "y2"), BOX)),
                                       "attributes": {"occluded": index == 1}}]})
            if first_seen and index < 2 or single_visible_return and index == 3:
                labels[-1]["labels"] = []
            row = {"frame": {"sequence": "clip", "index": index, "name": name, "time_seconds": index / 5,
                             "width": 100, "height": 100},
                   "rgb_sha256": f"{index:064x}", "appearance_work": {"eligible_crops": 1, "encoded_crops": 1},
                   "detector": {"name": "base", "resolution": 640, "kind": "yolo", "model_sha256": "a" * 64},
                   "detections": [{"bbox": BOX, "class_id": CATEGORY, "confidence": .9, "state": "confirmed",
                                   "track_id": 7, "assignment": "new" if index == 0 else "matched"}],
                   "tracks": [{"bbox": BOX, "class_id": CATEGORY, "track_id": 7}]}
            if paced:
                row["replay"] = {"status": "timely", "scheduled_ms": 200 * index, "finished_ms": 200 * index + 10}
            rows.append(row)
        truth = tmp_path / "truth"
        write_json(truth / "clip.json", labels)

        def audit(candidate, **options):
            outputs = [tmp_path / "reference.jsonl", tmp_path / "candidate.jsonl"]
            for path, arm in zip(outputs, (rows, candidate), strict=True):
                path.write_text("\n".join(map(json_line, [header, *arm])) + "\n", encoding="utf-8")
            return audit_road_failures(*outputs, truth, **options)

        return rows, audit

    return fixture


def change_id(row, track_id, assignment):
    row["detections"][0].update(track_id=track_id, assignment=assignment)
    row["tracks"][0]["track_id"] = track_id


def test_new_id_stays_a_reset_through_later_matches(road):
    rows, audit = road()
    candidate = deepcopy(rows)
    change_id(candidate[2], 8, "new")
    change_id(candidate[3], 8, "matched")
    report = audit(candidate, horizon=300, include_episodes=True)

    assert report["protocol"] == FAILURE_PROTOCOL
    assert report["planned_frames"] == 4 and report["episode_starts"] == 1
    assert report["excluded_starts"] == {"left_censored": 1}
    recovery = report["cohorts"][RECOVERY]["all"]["same_id_recovery"]
    assert recovery["episode_starts"] == recovery["detector_supported_episode_starts"] == 1
    assert recovery["reason_transitions"] == {"verified": {"fresh_id_reset": 1}}
    assert recovery["candidate"]["observations_with_barrier"] == {"fresh_id_reset": 2}
    assert recovery["candidate"]["verified_rate_all_episode_starts"] == 0
    assert report["by_sequence"]["clip"][RECOVERY]["all"]["same_id_recovery"] == recovery
    confirmation = report["cohorts"][RECOVERY]["all"]["unique_confirmation"]
    assert confirmation["reason_transitions"] == {"verified": {"verified": 1}}
    evidence = report["episodes"][0]["candidate"]["same_id_recovery"]["evidence"]
    assert [(row["track_id"], row["recorded_assignment"], row["stage"]) for row in evidence] == [
        (8, "new", "fresh_id_reset"), (8, "matched", "fresh_id_reset"),
    ]


@pytest.mark.parametrize(("assignment", "reason"), [("matched", "different_existing_id"),
                                                        (None, "different_id_unclassified")])
def test_different_id_requires_recorded_assignment_before_attribution(road, assignment, reason):
    rows, audit = road()
    candidate = deepcopy(rows)
    change_id(candidate[2], 8, assignment)
    if assignment is None:
        del candidate[2]["detections"][0]["assignment"]
    result = audit(candidate, horizon=100)
    assert result["cohorts"][RECOVERY]["all"]["same_id_recovery"]["reason_transitions"] == {"verified": {reason: 1}}
    assert "episodes" not in result


@pytest.mark.parametrize("delivery", ["late", "dropped"])
def test_frame_deadline_is_required_to_attribute_delivery_failure(road, delivery):
    rows, audit = road()
    candidate = deepcopy(rows)
    candidate[2]["replay"].update(status=delivery, finished_ms=510 if delivery == "late" else None)
    if delivery == "dropped":
        candidate[2].update(detector=None, tracks=[], detections=[], appearance_work={})

    early = audit(candidate, horizon=50, include_episodes=True)
    early_arm = early["episodes"][0]["candidate"]["same_id_recovery"]
    assert early_arm["reason"] == "delivery_pending_at_horizon"
    assert early_arm["evidence"][0]["official_outcome"] is None
    assert early_arm["evidence"][0]["track_id"] is None
    assert early_arm["evidence"][0]["frame_deadline_offset_ms"] == 100

    at_deadline = audit(candidate, horizon=100)
    assert at_deadline["planned_frames"] == 4
    recovery = at_deadline["cohorts"][RECOVERY]["all"]["same_id_recovery"]
    assert recovery["episode_starts"] == 1
    assert recovery["reason_transitions"] == {"verified": {f"{delivery}_frame": 1}}


def test_eventually_correct_recovery_preserves_earlier_observed_ambiguity(road):
    rows, audit = road()
    rows[2]["detections"].append({**rows[2]["detections"][0], "track_id": 8})
    rows[2]["tracks"].append({**rows[2]["tracks"][0], "track_id": 8})
    rows[2]["appearance_work"].update(eligible_crops=2, encoded_crops=2)
    result = audit(deepcopy(rows), horizon=220, include_episodes=True)
    recovery = result["episodes"][0]["candidate"]["same_id_recovery"]
    assert recovery["reason"] == "verified"
    assert recovery["ambiguous_stages"] == ["identity_ambiguous"]
    assert recovery["verified_offset"] == {"frame_offset": 1, "service_ms": 210}
    short = audit(deepcopy(rows), horizon=100, include_episodes=True)
    assert short["episodes"][0]["candidate"]["same_id_recovery"]["terminal"] == "ambiguous"


def test_ambiguous_nonconfirmation_stage_is_known_to_miss_the_endpoint(road):
    rows, audit = road()
    rows[2]["detections"].append({**rows[2]["detections"][0], "track_id": 8})
    rows[2]["tracks"].append({**rows[2]["tracks"][0], "track_id": 8})
    rows[2]["appearance_work"].update(eligible_crops=2, encoded_crops=2)
    candidate = deepcopy(rows)
    candidate[2]["detections"][0].update(state="unassigned", track_id=None)
    candidate[2]["detections"][1].update(state="tentative")
    candidate[2]["tracks"] = []
    result = audit(candidate, horizon=100, include_episodes=True)
    recovery = result["episodes"][0]["candidate"]["same_id_recovery"]
    assert recovery["reason"] == "stage_ambiguous" and recovery["terminal"] == "blocked"
    assert recovery["ambiguous_stages"] == ["stage_ambiguous"]
    assert recovery["endpoint_uncertainty_stages"] == []
    counts = result["cohorts"][RECOVERY]["all"]["same_id_recovery"]["candidate"]
    assert counts["episodes_with_ambiguous_evidence"] == 1
    assert counts["episodes_with_endpoint_uncertainty_evidence"] == 0


def test_predecessor_and_unsupported_category_keep_their_denominators(road):
    rows, audit = road()
    candidate = deepcopy(rows)
    candidate[0]["detections"][0].update(state="tentative", track_id=None)
    candidate[0]["tracks"] = []
    result = audit(candidate, horizon=100)
    recovery = result["cohorts"][RECOVERY]["all"]["same_id_recovery"]
    assert recovery["episode_starts"] == 1
    assert recovery["reason_transitions"] == {"verified": {"unavailable_predecessor": 1}}
    assert recovery["candidate"]["episodes_with_observed_barrier"] == {"unique_confirmation_without_predecessor": 1}
    assert result["cohorts"][RECOVERY]["all"]["unique_confirmation"]["candidate"]["terminal"] == {"verified": 1}

    rider, audit = road(category="rider", class_space="coco")
    result = audit(deepcopy(rider), horizon=100)
    recovery = result["cohorts"][RECOVERY]["class:rider"]["same_id_recovery"]
    assert recovery["episode_starts"] == 1 and recovery["detector_supported_episode_starts"] == 0
    assert recovery["candidate"]["terminal"] == {"unsupported": 1}
    assert recovery["candidate"]["episodes_with_observed_barrier"] == {"unsupported_detector_class": 1}


def test_short_annotation_followup_is_not_a_perception_failure(road):
    rows, audit = road()
    candidate = deepcopy(rows)
    for row in candidate[2:]:
        row["detections"][0].update(state="unassigned", track_id=None)
        row["tracks"] = []
    outcome = audit(candidate, horizon=400, include_episodes=True)["episodes"][0]["candidate"]["same_id_recovery"]
    assert outcome["terminal"] == "censored"
    assert outcome["reason"] == "right_censored_sequence_end"
    assert outcome["most_advanced_observed_blockers"] == ["association_failure"]


@pytest.mark.parametrize(("deadline", "horizon", "terminal", "reason"), [
    (100, 150, "blocked", "association_failure"),
    (100, 200, "censored", "right_censored_visibility_ended"),
    (250, 220, "censored", "right_censored_visibility_ended"),
])
def test_censoring_tracks_the_first_unobserved_offer_not_the_frame_deadline(road, tmp_path, deadline, horizon, terminal, reason):
    rows, audit = road(replay_deadline_ms=deadline, single_visible_return=True)
    candidate = deepcopy(rows)
    candidate[2]["detections"][0].update(state="unassigned", track_id=None)
    candidate[2]["tracks"] = []
    report = audit(candidate, horizon=horizon, include_episodes=True)
    assert report["censoring_rule"] == "first_unobserved_native_frame_offer"
    result = report["episodes"][0]["candidate"]["same_id_recovery"]
    assert result["first_unobserved_offer"] == 200
    assert (result["terminal"], result["reason"]) == (terminal, reason)
    assert result["most_advanced_observed_blockers"] == ["association_failure"]
    truth = tmp_path / "truth"
    tracks = [tmp_path / f"{role}.jsonl" for role in ("reference", "candidate")]
    ledgers = [tmp_path / f"{role}-ledger.json" for role in ("reference", "candidate")]
    for source, ledger in zip(tracks, ledgers, strict=True):
        evaluate_road_episodes(source, truth, ledger, include_episodes=True)
    paired = tmp_path / "paired.json"
    write_json(paired, compare_roads(*tracks, truth, samples=0, service_episodes=True))
    curve = compare_service_curves(*ledgers, paired, horizons=[horizon])
    status = curve["curves"][RECOVERY]["all"]["metrics"]["same_id_recovery"][0]["candidate"]["counts"]
    assert status == {("known_miss" if terminal == "blocked" else reason): 1}


def test_common_detector_miss_does_not_hide_a_later_localization_failure(road):
    rows, audit = road()
    rows[2].update(detections=[], tracks=[], appearance_work={"eligible_crops": 0, "encoded_crops": 0})
    candidate = deepcopy(rows)
    candidate[3]["tracks"][0]["bbox"] = [60, 60, 80, 90]
    result = audit(candidate, horizon=300, include_episodes=True)
    recovery = result["cohorts"][RECOVERY]["all"]["same_id_recovery"]
    assert recovery["reason_transitions"] == {"verified": {"track_localization_failure": 1}}
    assert recovery["reference"]["episodes_with_observed_barrier"] == {"detector_miss": 1}
    assert recovery["candidate"]["episodes_with_observed_barrier"] == {
        "detector_miss": 1, "track_localization_failure": 1,
    }


def test_frame_horizon_available_for_offline_but_not_a_service_time(road):
    rows, audit = road(mode="offline")
    with pytest.raises(ValueError, match="requires paced replay"):
        audit(deepcopy(rows), horizon=100)
    report = audit(deepcopy(rows), unit="frames", horizon=0, include_episodes=True)
    assert report["horizon"] == {"unit": "frames", "value": 0}
    assert report["episodes"][0]["candidate"]["same_id_recovery"]["verified_offset"] == {
        "frame_offset": 0, "service_ms": None,
    }


def test_cli_reports_first_visibility_separately_and_protects_existing_output(tmp_path, road, monkeypatch):
    rows, audit = road(first_seen=True)
    expected = audit(deepcopy(rows), unit="frames", horizon=0)
    output = tmp_path / "failures.json"
    monkeypatch.setattr(sys, "argv", ["road_failure_audit", "--reference", str(tmp_path / "reference.jsonl"),
                                    "--candidate", str(tmp_path / "candidate.jsonl"),
                                    "--ground-truth", str(tmp_path / "truth"),
                                    "--horizon-frames", "0", "--output", str(output)])
    main()
    report = read_json(output)
    assert report == expected
    first = report["cohorts"]["first_visible_annotated"]["all"]
    assert set(first) == {"unique_confirmation"}
    assert first["unique_confirmation"]["reason_transitions"] == {"verified": {"verified": 1}}
    with pytest.raises(SystemExit, match="2"):
        main()
    assert read_json(output) == expected


def test_failure_report_rejects_different_detector_input(road):
    rows, audit = road()
    candidate = deepcopy(rows)
    candidate[2]["detections"][0]["confidence"] = .65
    with pytest.raises(ValueError, match="different ordered detector"):
        audit(candidate, horizon=100)


@pytest.mark.parametrize("stage", ["detector_miss", "below_tracker_threshold", "association_failure",
                                    "confirmation_pending", "track_localization_failure"])
def test_audited_detector_and_tracking_stages_remain_distinct(stage):
    detail = {"prior_track_id": 1, "last_visible_frame": 5, "start_frame": 5, "followup_service_ms": 100,
              "supported_category": True, "close_reason": "sequence_end"}
    missing = RoadEpisodeFrame(5, 0, 0, 70, 100, stage, None, None)
    early = _classify(detail, [missing], "same_id_recovery", "service_ms", 40,
                      include_evidence=True, period=200, deadline=100)
    assert early["evidence"][0]["official_outcome"] is None
    assert early["reason"] == "delivery_pending_at_horizon"
    boundary = _classify(detail, [missing], "same_id_recovery", "service_ms", 70,
                         include_evidence=False, period=200, deadline=100)
    assert boundary["reason"] == stage

    offered_later = replace(missing, frame_index=6, frame_offset=1, offered_offset_ms=200)
    result = _classify(detail, [missing, offered_later], "same_id_recovery", "service_ms", 100,
                       include_evidence=True, period=200, deadline=100)
    assert result["barrier_counts"] == {stage: 1}
    assert len(result["evidence"]) == 1
