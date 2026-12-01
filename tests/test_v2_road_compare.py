"""Paired road evaluation checks full offered input and immutable cohort identity."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import json_line, write_json
from drivesense.v2.road_compare import compare_roads


SEQUENCES = ["clip1", "clip2"]
WEIGHTS = "a" * 64
PEDESTRIAN = TRACK_CLASSES.index("pedestrian")
PERSON = [10, 20, 30, 50]


def write_run(path, manifest, rows):
    header = {"type": "tracks", "version": 1, "manifest": manifest}
    path.write_text("\n".join(map(json_line, [header, *rows])) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def run(tmp_path):
    truth = tmp_path / "truth"
    truth.mkdir()

    def fixture(mode="paced_replay"):
        paced = mode == "paced_replay"
        cfg = ExperimentConfig(
            detector=DetectorConfig(weights="detector.pt"), encoder_checkpoint="encoder.pt",
            event_audit=True, replay_fps=5 if paced else None, replay_deadline_ms=100 if paced else None,
        )
        manifest = {
            "measurement_mode": mode, "config": asdict(cfg), "source": {"kind": "mot"},
            "models": {"detector": {"sha256": WEIGHTS}, "encoder": {"sha256": "c" * 64}},
            "evaluation_scope": {"role": "development", "sequences": SEQUENCES, "policy_sha256": "d" * 64},
        }
        if mode == "cache_replay":
            manifest["detection_cache_sha256"] = "1" * 64
            manifest["detection_cache"] = {
                "type": "detection_cache", "version": 2, "contract": {"input": "synthetic"},
                "detector_models": {"detector": {"sha256": WEIGHTS, "backend": "pytorch"}},
            }
            manifest["models"].pop("detector")
        rows = []
        for sequence in SEQUENCES:
            annotations = []
            for i in range(3):
                name = f"{i:07}.jpg"
                annotations.append({"frameIndex": i, "name": name, "attributes": {"timeofday": "night"},
                                    "labels": [{"id": "person", "category": "pedestrian",
                                                "box2d": dict(zip(("x1", "y1", "x2", "y2"), PERSON)),
                                                "attributes": {"occluded": i == 1}}]})
                row = {
                    "frame": {"sequence": sequence, "index": i, "name": name, "time_seconds": i * .2,
                              "width": 100, "height": 100},
                    "rgb_sha256": f"{len(rows):064x}",
                    "detector": {"name": "base", "resolution": 640, "kind": "yolo"},
                    "detections": [{"bbox": PERSON, "class_id": PEDESTRIAN, "confidence": .9,
                                    "state": "confirmed", "track_id": 1}],
                    "tracks": [{"bbox": PERSON, "class_id": PEDESTRIAN, "track_id": 1}],
                    "appearance_work": {"eligible_crops": 1, "encoded_crops": 1},
                }
                if mode != "cache_replay":
                    row["detector"]["model_sha256"] = WEIGHTS
                if paced:
                    start = 200 * len(rows)
                    row["replay"] = {"status": "timely", "scheduled_ms": start, "finished_ms": start + 10}
                rows.append(row)
            write_json(truth / f"{sequence}.json", annotations)
        return manifest, rows, truth

    return fixture


def test_paced_pairs_include_deadline_misses_on_the_same_road_population(tmp_path, run):
    manifest, baseline, truth = run()
    candidate = deepcopy(baseline)
    candidate[2]["replay"].update(status="late", finished_ms=501)
    candidate[5].update(detector=None, tracks=[], detections=[], appearance_work={})
    candidate[5]["replay"].update(status="dropped", finished_ms=None)
    candidate[0]["appearance_work"]["encoded_crops"] = 0
    result = compare_roads(write_run(tmp_path / "full.jsonl", manifest, baseline),
                           write_run(tmp_path / "candidate.jsonl", manifest, candidate), truth,
                           samples=80, service_episodes=True)
    assert result["planned_frames"] == 6
    assert result["deadline_outcomes"]["timely"]["difference"] == pytest.approx(-2 / 6)
    assert result["deadline_outcomes"]["timely"]["paired_sequence_bootstrap_95"] == pytest.approx([-2 / 6] * 2)
    assert result["crops_per_offered_frame"]["candidate"] == pytest.approx(4 / 6)
    assert result["strata"]["all"]["eligible_gt"] == 4
    assert result["strata"]["all"]["late_frame"]["candidate_count"] == 1
    assert result["strata"]["all"]["dropped_frame"]["candidate_count"] == 1
    assert "resource_pressure_diagnostic" not in result["strata"]
    episodes = result["service_episodes"]["cohorts"]["reappeared_after_annotated_occlusion"]["all"]
    confirmation = episodes["within_horizon"]["service_ms"]["100"]["unique_confirmation"]
    assert episodes["episodes"] == 2 and confirmation["hit"]["difference"] == -1.


@pytest.mark.parametrize(("change", "error"), [
    ("rgb", "RGB evidence"),
    ("boxes", "different ordered detector"),
    ("deadline", "contract differs"),
    ("clock", "deadline clock"),
    ("truncated", "complete annotated"),
    ("cache-id", "contract differs"),
])
def test_comparison_rejects_unmatched_evidence(tmp_path, run, change, error):
    manifest, baseline, truth = run("cache_replay" if change == "cache-id" else "paced_replay")
    candidate, other = deepcopy(baseline), deepcopy(manifest)
    if change == "rgb":
        candidate[2]["rgb_sha256"] = "f" * 64
    elif change == "boxes":
        candidate[2]["detections"][0]["confidence"] = .8
    elif change == "deadline":
        other["config"]["replay_deadline_ms"] = 160
    elif change == "clock":
        candidate[2]["replay"]["finished_ms"] = 510
    elif change == "truncated":
        baseline.pop()
        candidate.pop()
    else:
        other["detection_cache_sha256"] = "2" * 64
    with pytest.raises(ValueError, match=error):
        compare_roads(write_run(tmp_path / "full.jsonl", manifest, baseline),
                      write_run(tmp_path / "candidate.jsonl", other, candidate), truth)


def test_historical_cache_rows_get_weight_identity_from_pinned_header(tmp_path, run):
    manifest, baseline, truth = run("cache_replay")
    candidate = deepcopy(baseline)
    candidate[2]["tracks"] = []
    candidate[2]["detections"][0].update(state="unassigned", track_id=None)
    result = compare_roads(write_run(tmp_path / "full.jsonl", manifest, baseline),
                           write_run(tmp_path / "candidate.jsonl", manifest, candidate), truth,
                           samples=0)
    assert result["deadline_outcomes"] == {}
    assert result["contract"]["detector_sha256"] == WEIGHTS
    assert result["strata"]["all"]["association_failure"]["difference"] == pytest.approx(.25)
    assert result["strata"]["all"]["confirmed"]["paired_sequence_bootstrap_95"] is None


def test_v2_final_plan_pins_offline_road_protocol(tmp_path, monkeypatch):
    from drivesense import experiments
    from drivesense.datasets.common import read_json
    from drivesense.v2.observability import ROAD_AUDIT_PROTOCOL

    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["test"]})
    monkeypatch.setattr(experiments, "case_identity", lambda *_: {"case_sha256": WEIGHTS})
    monkeypatch.setattr(experiments, "core_evidence", lambda *_: {"implementation_sha256": WEIGHTS})
    cfg = Path(__file__).resolve().parents[1] / "configs"
    result = experiments.execute(SimpleNamespace(
        command="experiment-plan", seal_final=True, matrix=cfg / "experiments.v2.json",
        config=cfg / "mot.v2.example.json", case=["road-events"], output=tmp_path / "plan", split_policy=policy,
    ))
    assert read_json(Path(result["final_seal"]))["v2_protocol"]["road_audit"] == ROAD_AUDIT_PROTOCOL
