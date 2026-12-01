"""Synthetic service-episode tests with real P0 geometry and road audit."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import json_line, write_json
from drivesense.v2.road_episodes import EPISODE_PROTOCOL, evaluate_road_episodes


MARKED = "reappeared_after_annotated_occlusion"
UNMARKED = "reappeared_after_unmarked_visibility_gap"
FIRST = "first_visible_annotated"
SEQUENCE = "clip_001"
PEDESTRIAN = TRACK_CLASSES.index("pedestrian")
RIDER = TRACK_CLASSES.index("rider")
SHA = "a" * 64
A = (6, 8, 17, 30)
B = (54, 8, 69, 34)


def person(ident, box=A, *, occluded=False, category="pedestrian"):
    return {"id": ident, "category": category, "attributes": {"occluded": occluded},
            "box2d": dict(zip(("x1", "y1", "x2", "y2"), box))}


def box(track, locations=A, *, state="confirmed", category=PEDESTRIAN):
    x1, y1, x2, y2 = locations
    return {"track_id": track, "class_id": category, "bbox": [x1, y1, x2 + 1, y2 + 1], "state": state}


def fixture(tmp_path, specifications, *, mode="paced_replay", include_episodes=True):
    write_json(tmp_path / f"{SEQUENCE}.json", [
        {"frameIndex": index, "name": f"{index:07}.jpg", "labels": labels,
         "attributes": {"timeofday": "night", "scene": "city intersection"}}
        for index, (labels, _, _) in enumerate(specifications)
    ])
    paced = mode == "paced_replay"
    cfg = ExperimentConfig(detector=DetectorConfig(class_space="coco"), event_audit=True,
                           replay_fps=5 if paced else None, replay_deadline_ms=100 if paced else None)
    manifest = {"measurement_mode": mode, "config": asdict(cfg), "source": {"kind": "mot"},
                "detection_attribution": 1,
                "evaluation_scope": {"role": "development", "sequences": [SEQUENCE], "policy_sha256": SHA}}
    header = {"type": "tracks", "version": 1, "manifest": manifest}
    rows = []
    for index, (_, detections, completion) in enumerate(specifications):
        row = {"frame": {"sequence": SEQUENCE, "index": index, "name": f"{index:07}.jpg",
                         "time_seconds": index / 5, "width": 100, "height": 100},
               "detections": detections, "tracks": [det for det in detections if det["state"] == "confirmed"]}
        if paced:
            row["replay"] = {"scheduled_ms": 200 * index,
                             "finished_ms": None if completion is None else 200 * index + completion,
                             "status": "dropped" if completion is None else "late" if completion > 100 else "timely"}
        rows.append(row)
    tracks = tmp_path / "tracks.jsonl"
    write_tracks(tracks, header, rows)
    return header, rows, tracks


def write_tracks(path, header, rows):
    path.write_text("".join(json_line(item) + "\n" for item in [header, *rows]), encoding="utf-8")


def cohort(report, name, stratum="all"):
    return report["cohorts"][name][stratum]


def within(group, unit, horizon, metric):
    return group["within_horizon"][unit][str(horizon)][metric]


def test_paced_reappearance_uses_first_timely_delivery_and_fixed_prior_id(tmp_path):
    specs = [
        ([person("A")], [box(7)], 20),
        ([person("A", occluded=True), person("B", B)], [], 25),
        ([person("A"), person("B", B)], [box(7)], 115),
        ([person("A"), person("B", B)], [], None),
        ([person("A"), person("B", B)], [box(8), box(10, B, state="tentative")], 32),
        ([person("A")], [box(7)], 30),
        ([], [], 35),
        ([person("A")], [box(7), box(8)], 40),
        (None, [], 30),
        ([person("A")], [box(7)], 20),
    ]
    _, _, tracks = fixture(tmp_path, specs)
    output = tmp_path / "episodes.json"
    result = evaluate_road_episodes(tracks, tmp_path, output, include_episodes=True)
    assert output.is_file() and result["protocol"] == EPISODE_PROTOCOL
    assert result["excluded_starts"] == {"left_censored": 1, "visibility_gap_censored": 1}
    assert result["gt_unlabeled_frames"] == 1 and result["accounting"]["planned"] == 10
    marked = cohort(result, MARKED)
    assert cohort(result, MARKED, "nighttime") == marked
    assert marked["episodes"] == marked["prior_unique_id_episodes"] == marked["wrong_confirmations"] == 1
    assert marked["first_frame_outcomes"] == {"late_frame": 1}
    assert marked["observation_outcomes"] == {"late_frame": 1, "dropped_frame": 1, "confirmed": 2}
    assert within(marked, "frames", 2, "unique_confirmation") == {"hit": 1}
    assert within(marked, "frames", 2, "same_id_recovery") == {"unmet_with_observed_followup": 1}
    assert within(marked, "service_ms", 400, "localized_delivery") == {"unmet_with_observed_followup": 1}
    assert within(marked, "service_ms", 1000, "same_id_recovery") == {"hit": 1}
    episode = next(item for item in result["episodes"] if item["kind"] == MARKED)
    assert episode["prior_track_id"] == 7
    assert episode["first_verified"]["unique_confirmation"] == {"frames": 2, "service_ms": 432}
    assert episode["first_verified"]["same_id_recovery"] == {"frames": 3, "service_ms": 630}
    first = cohort(result, FIRST)
    assert first["first_frame_outcomes"] == {"detector_miss": 1}
    assert first["observation_outcomes"]["confirmation_pending"] == 1
    assert within(first, "frames", 5, "unique_confirmation") == {"right_censored_visibility_ended": 1}
    unmarked = cohort(result, UNMARKED)
    assert unmarked["first_frame_outcomes"] == {"identity_ambiguous": 1}
    assert unmarked["close_reasons"] == {"annotation_unknown": 1}
    assert within(unmarked, "frames", 0, "localized_delivery") == {"hit": 1}
    assert within(unmarked, "frames", 0, "same_id_recovery") == {"ambiguous": 1}


def test_unpaced_class_coverage_no_prior_id_and_sequence_end_are_explicit(tmp_path):
    specs = [
        ([person("A")], [], 20),
        ([person("A", occluded=True)], [], 25),
        ([person("A"), person("R", B, category="rider")], [box(12)], 20),
    ]
    _, _, tracks = fixture(tmp_path, specs, mode="cache_replay")
    result = evaluate_road_episodes(tracks, tmp_path)
    marked = cohort(result, MARKED)
    assert result["service_horizons_ms"] == [] and result["deadline_ms"] is None
    assert "service_ms" not in marked["within_horizon"]
    assert within(marked, "frames", 0, "unique_confirmation") == {"hit": 1}
    assert within(marked, "frames", 0, "same_id_recovery") == {"no_prior_id": 1}
    rider = cohort(result, FIRST, "class:rider")
    assert rider["supported_episodes"] == 0
    assert within(rider, "frames", 2, "unique_confirmation") == {"right_censored_sequence_end": 1}


def test_population_digest_excludes_drop_and_tracker_policy(tmp_path):
    specs = [([person("A")], [box(3)], 20), ([], [], 25), ([person("A")], [box(3)], 20)]
    header, rows, tracks = fixture(tmp_path, specs)
    baseline = evaluate_road_episodes(tracks, tmp_path)
    candidate_rows = deepcopy(rows)
    candidate_rows[-1]["replay"].update(status="dropped", finished_ms=None)
    candidate_rows[-1].update(detections=[], tracks=[])
    candidate_path = tmp_path / "candidate.jsonl"
    write_tracks(candidate_path, header, candidate_rows)
    candidate = evaluate_road_episodes(candidate_path, tmp_path)
    assert baseline["cohort_population_sha256"] == candidate["cohort_population_sha256"]
    assert baseline["annotation_population_sha256"] == candidate["annotation_population_sha256"]
    assert baseline["tracks_sha256"] != candidate["tracks_sha256"]
    assert within(cohort(baseline, UNMARKED), "frames", 0, "same_id_recovery") == {"hit": 1}
    assert within(cohort(candidate, UNMARKED), "frames", 0, "same_id_recovery") == {"unmet_with_observed_followup": 1}


@pytest.mark.parametrize(("disruption", "error"), [
    ("truncated", "complete annotated"),
    ("cadence", "offered cadence"),
    ("deadline", "frame deadline"),
    ("source_time", "native frame order"),
    ("fit_role", "development or final"),
])
def test_rejects_incomplete_or_incompatible_artifacts(tmp_path, disruption, error):
    specs = [([], [], 20), ([person("A")], [], 25)]
    header, rows, tracks = fixture(tmp_path, specs)
    if disruption == "truncated":
        rows.pop()
    elif disruption == "cadence":
        rows[-1]["replay"]["scheduled_ms"] = 220
    elif disruption == "deadline":
        rows[-1]["replay"]["finished_ms"] = 310
    elif disruption == "source_time":
        rows[-1]["frame"]["time_seconds"] = .18
    elif disruption == "fit_role":
        header["manifest"]["evaluation_scope"]["role"] = "train"
    write_tracks(tracks, header, rows)
    with pytest.raises(ValueError, match=error):
        evaluate_road_episodes(tracks, tmp_path)
