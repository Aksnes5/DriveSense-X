"""Exercise the recorded road operating-point study with local synthetic evidence."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from drivesense.core import CudaMeasurements, DetectorConfig, ExperimentConfig, PACED_HARDWARE_PROTOCOL
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.v2.road_frontier import STUDY_PROTOCOL, analyze_road_frontier


SEEDS = (19, 23)
SEQUENCES = ("north", "south")
CATEGORY = TRACK_CLASSES.index("pedestrian")
BOX = [10, 20, 30, 50]


@pytest.fixture
def study(tmp_path):
    truth = tmp_path / "labels"
    truth.mkdir()
    for seq in SEQUENCES:
        labels = []
        for frame in range(3):
            rows = []
            for name, category, box in (("walker", "pedestrian", BOX), ("cyclist", "rider", [55, 20, 75, 50])):
                rows.append({"id": name, "category": category, "box2d": dict(zip(("x1", "y1", "x2", "y2"), box)),
                             "attributes": {"occluded": frame == 1}})
            labels.append({"frameIndex": frame, "name": f"{frame}.jpg", "labels": rows})
        write_json(truth / f"{seq}.json", labels)

    def arm(name, *, crops, dropped_seed=None, amend=None):
        runs = []
        for seed in SEEDS:
            cfg = ExperimentConfig(detector=DetectorConfig(weights="detector.pt"), encoder_checkpoint="encoder.pt",
                                   tracker={"max_features": crops}, seed=seed, event_audit=True,
                                   replay_fps=5, replay_deadline_ms=100)
            manifest = {
                "measurement_mode": "paced_replay", "config": asdict(cfg), "source": {"kind": "mot"},
                "models": {"detector": {"sha256": "a" * 64}, "encoder": {"sha256": "b" * 64}},
                "evaluation_scope": {"role": "development", "sequences": list(SEQUENCES), "policy_sha256": "c" * 64},
                "paced_hardware": CudaMeasurements("cpu").paced_hardware(), "python": "3.11", "platform": "fixture",
                "dependencies": {"numpy": "2.2"},
            }
            rows = []
            for seq in SEQUENCES:
                for frame in range(3):
                    start = 200 * len(rows)
                    detection = {"bbox": BOX, "class_id": CATEGORY, "confidence": .9, "state": "confirmed", "track_id": 1}
                    row = {"frame": {"sequence": seq, "index": frame, "name": f"{frame}.jpg", "time_seconds": frame / 5,
                                     "width": 100, "height": 100}, "rgb_sha256": f"{len(rows):064x}",
                           "detector": {"name": "base", "kind": "yolo", "model_sha256": "a" * 64, "resolution": 640},
                           "detections": [detection], "tracks": [detection],
                           "appearance_work": {"eligible_crops": 1, "encoded_crops": crops},
                           "replay": {"status": "timely", "scheduled_ms": start,
                                      "finished_ms": start + {"full": 10, "lean": 11, "unsafe": 12}[name]}}
                    if seed == dropped_seed and frame == 2:
                        row.update(detector=None, tracks=[], detections=[])
                        row["replay"].update(status="dropped", finished_ms=None)
                    rows.append(row)
            if amend:
                amend(seed, manifest, rows)
            path = tmp_path / f"{name}-{seed}.tracks.jsonl"
            header = {"type": "tracks", "version": 1, "manifest": manifest}
            path.write_text("\n".join(map(json_line, [header, *rows])) + "\n", encoding="utf-8")
            runs.append({"seed": seed, "tracks": path.name, "sha256": digest_file(path)["sha256"]})
        return {"name": name, "runs": runs}

    primary = {"cohort": "reappeared_after_annotated_occlusion", "stratum": "all", "metric": "same_id_recovery",
               "horizon_ms": 100, "minimum_episodes": 2, "minimum_sequences": 2}
    record = {"protocol": STUDY_PROTOCOL, "seeds": list(SEEDS), "reference": arm("full", crops=1),
              "candidates": [], "primary": primary, "bootstrap_replicates": 100,
              "timely_max_loss_pp": 0., "protections": [primary | {"stratum": "class:pedestrian", "max_loss_pp": 0.}]}

    def evaluate():
        path = tmp_path / "registered.json"
        write_json(path, record)
        return analyze_road_frontier(path, truth)

    return record, arm, evaluate


def test_frontier_uses_offered_frames_and_requires_every_seed_to_pass(study):
    plan, arm, evaluate = study
    plan["candidates"] = [arm("lean", crops=0), arm("unsafe", crops=0, dropped_seed=SEEDS[1])]
    report = evaluate()
    assert report["nominal_pareto"] == report["conservative_pareto"] == ["lean"]
    reference, lean, unsafe = report["points"]
    assert (reference["quality_mean"], lean["quality_mean"], unsafe["quality_mean"]) == (.5, .5, .25)
    assert lean["crops_per_offered_frame_mean"] == 0
    first, second = [unsafe["by_seed"][str(seed)] for seed in SEEDS]
    assert first["passes_protection"] and not second["passes_protection"] and not unsafe["passes_protection"]
    assert second["deadline_outcomes"]["timely"]["denominator"] == len(SEQUENCES) * 3
    assert second["protected_endpoints"][0]["status"] == "regression"
    evidence = lean["by_seed"][str(SEEDS[0])]["primary"]
    assert evidence["episode_starts"] == 4 and evidence["supported_episode_starts"] == 2


def test_unobserved_rider_resource_protection_is_not_certified(study):
    plan, arm, evaluate = study
    plan["candidates"] = [arm("lean", crops=0)]
    plan["protections"][0]["stratum"] = "class:rider"
    report = evaluate()
    assert report["nominal_pareto"] == report["conservative_pareto"] == []
    guard = report["points"][1]["by_seed"][str(SEEDS[0])]["protected_endpoints"][0]
    assert guard["episode_starts"] == 2 and guard["supported_episode_starts"] == 0
    assert guard["status"] == "insufficient_support"


def test_frontier_supports_registered_horizons_outside_default_road_report(study):
    plan, arm, evaluate = study
    plan["candidates"] = [arm("lean", crops=0)]
    plan["primary"]["horizon_ms"] = 150
    plan["protections"][0]["horizon_ms"] = 350
    report = evaluate()
    assert report["primary_endpoint"]["horizon_ms"] == 150
    assert report["conservative_pareto"] == ["lean"]
    guard = report["points"][1]["by_seed"][str(SEEDS[0])]["protected_endpoints"][0]
    assert guard["endpoint"]["horizon_ms"] == 350 and guard["status"] == "within_margin"


def test_no_pre_occlusion_identity_blocks_an_apparent_tie(study):
    plan, arm, evaluate = study

    def lose_predecessor(_seed, _manifest, rows):
        for row in rows:
            if row["frame"]["index"] == 0:
                row["tracks"] = []
                row["detections"][0].update(state="unassigned", track_id=None)

    plan["candidates"] = [arm("lean", crops=0, amend=lose_predecessor)]
    report = evaluate()
    assert report["conservative_pareto"] == ["full"]
    guard = report["points"][1]["by_seed"][str(SEEDS[0])]["protected_endpoints"][0]
    assert guard["dispositions"]["no_prior_id"]["candidate_count"] == 2
    assert guard["status"] == "insufficient_support"


@pytest.mark.parametrize(("what", "error"), [
    ("mode", "paced development"), ("missing_hardware", "recorded execution hardware"),
    ("queue", "hardware or queue"), ("changed_scheme", "preserve its method"),
    ("cuda_index", "lacks comparable accelerator"), ("seed", "registered runtime seed"),
    ("bad_rgb", "identical RGB evidence"), ("digest", "registered tracks digest"),
])
def test_study_fails_closed_on_comparability_errors(study, what, error):
    plan, arm, evaluate = study

    def change(seed, manifest, rows):
        if seed != SEEDS[1]:
            return
        if what == "mode":
            manifest["measurement_mode"] = "cache_replay"
        elif what == "missing_hardware":
            manifest.pop("paced_hardware")
        elif what == "queue":
            manifest["config"]["queue_size"] = 2
        elif what == "changed_scheme":
            manifest["config"]["tracker"]["max_features"] = 2
        elif what == "cuda_index":
            manifest["config"]["device"] = "cuda:0"
        elif what == "seed":
            manifest["config"]["seed"] = 90
        elif what == "bad_rgb":
            rows[2]["rgb_sha256"] = "f" * 64

    candidate = arm("lean", crops=0, amend=change)
    plan["candidates"] = [candidate]
    if what == "digest":
        candidate["runs"][1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=error):
        evaluate()


def test_paced_device_stamp_uses_no_cuda_for_cpu_and_omits_serial_fields():
    timing = CudaMeasurements("cpu")
    cpu = timing.paced_hardware()
    assert cpu["protocol"] == PACED_HARDWARE_PROTOCOL and cpu["accelerator"] is None
    mock = SimpleNamespace(name="example", total_memory=48 << 30, major=8, minor=6,
                           multi_processor_count=84, uuid="mock-private-uuid")
    timing.torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda device: mock),
                                   version=SimpleNamespace(cuda="12.mock"))
    timing.device = "cuda:0"
    assert timing.paced_hardware()["accelerator"] == {"name": "example", "total_memory_bytes": 48 << 30,
                                                     "compute_capability": [8, 6], "multiprocessors": 84,
                                                     "cuda_runtime": "12.mock"}
