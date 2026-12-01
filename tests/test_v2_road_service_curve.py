"""Road-service detection, confirmation and identity delay share the real audited GT denominator."""

from copy import deepcopy
from dataclasses import asdict
from itertools import product

import pytest

from drivesense.core import DetectorConfig, ExperimentConfig
from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.v2.road_compare import compare_roads
from drivesense.v2.road_episodes import evaluate_road_episodes
from drivesense.v2.road_service_curve import CURVE_PROTOCOL, _bounds, _compare_at, compare_service_curves, main


FIRST = "first_visible_annotated"
MARKED = "reappeared_after_annotated_occlusion"
CLASS = TRACK_CLASSES.index("pedestrian")
A, B = (6, 8, 17, 30), (54, 8, 69, 34)
WEIGHTS = "a" * 64
SEQUENCES = ["clip1", "clip2"]


def _object(identity, box=A, *, occluded=False, category="pedestrian"):
    return {"id": identity, "category": category, "attributes": {"occluded": occluded},
            "box2d": dict(zip(("x1", "y1", "x2", "y2"), box))}


def _detection(track, box=A):
    x1, y1, x2, y2 = box
    return {"track_id": track, "class_id": CLASS, "bbox": [x1, y1, x2 + 1, y2 + 1], "confidence": .9,
            "state": "unassigned" if track is None else "confirmed"}


def _write_tracks(path, manifest, rows):
    header = {"type": "tracks", "version": 1, "manifest": manifest}
    path.write_text("".join(json_line(row) + "\n" for row in [header, *rows]), encoding="utf-8")


@pytest.fixture
def reports(tmp_path):
    def create(mode="paced_replay", *, first_ambiguous=False):
        paced = mode == "paced_replay"
        config = ExperimentConfig(
            detector=DetectorConfig(weights="detector.pt", class_space="coco"), encoder_checkpoint="encoder.pt",
            event_audit=True, replay_fps=5 if paced else None, replay_deadline_ms=100 if paced else None,
        )
        manifest = {
            "measurement_mode": mode, "config": asdict(config), "source": {"kind": "mot"},
            "models": {"detector": {"sha256": WEIGHTS}, "encoder": {"sha256": "c" * 64}},
            "evaluation_scope": {"role": "development", "sequences": SEQUENCES, "policy_sha256": "d" * 64},
        }
        specifications = {
            "clip1": [
                ([_object("A")], [_detection(7)], 20),
                ([_object("A", occluded=True)], [], 20),
                ([_object("A")], [_detection(7)], 115),
                ([_object("A")], [_detection(8)], 30),
                ([_object("A")], [_detection(7)], 20),
            ],
            "clip2": [
                ([_object("B", B)], [_detection(11, B)], 20),
                ([_object("B", B, occluded=True)], [], 20),
                ([_object("B", B), _object("R", category="rider")], [], 20),
            ],
        }
        if first_ambiguous:
            specifications["clip2"].append(([_object("C")], [_detection(1), _detection(2)], 20))
        rows = []
        gt = tmp_path / "truth"
        gt.mkdir()
        for sequence, items in specifications.items():
            labels = []
            for index, (objects, detections, completion) in enumerate(items):
                frame_name = f"{index:07}.jpg"
                labels.append({"frameIndex": index, "name": frame_name, "labels": objects,
                               "attributes": {"timeofday": "night"}})
                row = {"frame": {"sequence": sequence, "index": index, "name": frame_name, "time_seconds": index / 5,
                                 "width": 100, "height": 100},
                       "rgb_sha256": f"{len(rows):064x}",
                       "detector": {"name": "base", "resolution": 640, "kind": "yolo", "model_sha256": WEIGHTS},
                       "detections": detections, "tracks": list(detections),
                       "appearance_work": {"eligible_crops": len(detections), "encoded_crops": len(detections)}}
                if paced:
                    scheduled = len(rows) * 200
                    row["replay"] = {"scheduled_ms": scheduled, "finished_ms": scheduled + completion,
                                     "status": "timely" if completion <= 100 else "late"}
                rows.append(row)
            write_json(gt / f"{sequence}.json", labels)
        changed = deepcopy(rows)
        if paced:
            changed[2]["replay"].update(status="timely", finished_ms=420)
        changed[3]["detections"][0]["track_id"] = 7
        changed[3]["tracks"][0]["track_id"] = 7
        changed[5]["detections"][0].update(state="unassigned", track_id=None)
        changed[5]["tracks"] = []
        baseline_track, candidate_track = tmp_path / "baseline.jsonl", tmp_path / "candidate.jsonl"
        _write_tracks(baseline_track, manifest, rows)
        _write_tracks(candidate_track, manifest, changed)
        baseline, candidate, pair = (tmp_path / f"{arm}.json" for arm in ("baseline", "candidate", "pair"))
        evaluate_road_episodes(baseline_track, gt, baseline, include_episodes=True)
        evaluate_road_episodes(candidate_track, gt, candidate, include_episodes=True)
        write_json(pair, compare_roads(baseline_track, candidate_track, gt, samples=0, service_episodes=True))
        return baseline, candidate, pair

    return create


def test_real_ledger_pair_counts_late_delivery_censoring_and_missing_prior(reports, tmp_path, capsys):
    baseline, candidate, pair = reports()
    out = tmp_path / "curves.json"
    main(["--baseline", str(baseline), "--candidate", str(candidate), "--paired-report", str(pair), "--output", str(out),
          "--stratum", "all", "--horizon", "100", "--horizon", "500"])
    result = read_json(out)
    assert CURVE_PROTOCOL in capsys.readouterr().out
    assert result["unit"] == "service_ms" and result["protocol"] == CURVE_PROTOCOL
    assert result["offered_fps"] == 5 and result["configured_frame_deadline_ms"] == 100
    assert result["artifact_sha256"]["verified_pair"] == digest_file(pair)["sha256"]
    assert result["excluded_starts"] == {"left_censored": 2}
    reappeared = result["curves"][MARKED]["all"]
    assert (reappeared["episodes"], reappeared["supported_episodes"], reappeared["sequences"]) == (2, 2, 2)
    assert reappeared["prior_anchor_episodes"] == {"both": 1, "baseline_only": 1, "candidate_only": 0, "neither": 0}
    confirmation = reappeared["metrics"]["unique_confirmation"][0]
    assert confirmation["baseline"]["counts"] == {"known_miss": 2}
    assert confirmation["candidate"]["counts"] == {"known_miss": 1, "verified": 1}
    assert confirmation["paired"]["timely_fraction_difference_bounds"] == {"lower": .5, "upper": .5}
    identity = reappeared["metrics"]["same_id_recovery"][1]
    assert identity["baseline"]["counts"] == {"right_censored_sequence_end": 1, "verified": 1}
    assert identity["candidate"]["counts"] == {"no_prior_id": 1, "verified": 1}
    assert identity["baseline"]["clipped_delay_mean"] == {"lower": 310., "upper": 460.}
    assert identity["candidate"]["clipped_delay_mean"] == {"lower": 260., "upper": 260.}
    assert identity["paired"]["timely_fraction_difference_bounds"] == {"lower": -.5, "upper": 0.}
    assert identity["paired"]["clipped_delay_mean_difference_bounds"] == {"lower": -200., "upper": -50.}
    assert identity["paired"]["episode_losses"] == {"definite": 0, "possible": 1}
    first = result["curves"][FIRST]["all"]
    assert "same_id_recovery" not in first["metrics"]
    assert first["metrics"]["unique_confirmation"][1]["baseline"]["counts"] == {"unsupported_class": 1}
    assert first["metrics"]["unique_confirmation"][1]["baseline"]["possible_by_horizon_fraction"] == 0.


def test_frame_grid_without_timing_and_first_visibility_ambiguity(reports):
    paths = reports("offline", first_ambiguous=True)
    summary = compare_service_curves(*paths)
    assert summary["unit"] == "frames" and summary["horizons"] == [0, 1, 2, 5]
    first = summary["curves"][FIRST]["all"]["metrics"]
    censor = first["unique_confirmation"][0]["candidate"]
    assert censor["counts"] == {"ambiguous": 1, "unsupported_class": 1}
    assert censor["verified_by_horizon_fraction"] == 0. and censor["possible_by_horizon_fraction"] == .5
    with pytest.raises(ValueError, match="matched paced replay"):
        compare_service_curves(*paths, unit="service_ms")
    with pytest.raises(ValueError, match="integral for native frames"):
        compare_service_curves(*paths, horizons=[0, 2.5])
    with pytest.raises(ValueError, match="stratum has no"):
        compare_service_curves(*paths, strata=["unsupported-tag"])


def test_earlier_paired_report_infers_shared_excluded_counts_from_both_detailed_ledgers(reports):
    baseline, candidate, pair = reports()
    old = read_json(pair)
    del old["service_episodes"]["excluded_starts"]
    write_json(pair, old)
    result = compare_service_curves(baseline, candidate, pair)
    assert result["excluded_starts"] == {"left_censored": 2}
    altered = read_json(candidate)
    altered["excluded_starts"]["left_censored"] = 3
    write_json(candidate, altered)
    with pytest.raises(ValueError, match="annotation or attribution rules"):
        compare_service_curves(baseline, candidate, pair)


def test_ambiguity_before_verified_event_bounds_the_earliest_possible_delay():
    metric = "unique_confirmation"
    episode = {"supported_category": True, "start_frame": 2, "last_visible_frame": 4, "followup_service_ms": 500,
               "close_reason": "annotation_unknown", "first_verified": {metric: {"frames": 2, "service_ms": 440}},
               "first_ambiguous": {metric: {"frames": 0, "service_ms": 20}}}
    before = _bounds(episode, metric, "service_ms", 100, 200, 100)
    assert before.status == "ambiguous" and before.possible and not before.verified
    assert (before.delay_lower, before.delay_upper) == (20, 100)
    after = _bounds(episode, metric, "service_ms", 500, 200, 100)
    assert after.status == "verified" and (after.delay_lower, after.delay_upper) == (20, 440)


@pytest.mark.parametrize("deadline", (50, 250))
def test_first_unobserved_offer_bounds_censoring_independently_of_deadline(deadline):
    metric = "unique_confirmation"
    episode = {"supported_category": True, "start_frame": 2, "last_visible_frame": 2, "followup_service_ms": deadline,
               "close_reason": "annotation_unknown", "first_verified": {}, "first_ambiguous": {}}
    before = _bounds(episode, metric, "service_ms", 199, 200, deadline)
    assert before.status == "known_miss" and (before.delay_lower, before.delay_upper) == (199, 199)
    after = _bounds(episode, metric, "service_ms", 300, 200, deadline)
    assert after.status == "right_censored_annotation_unknown"
    assert (after.delay_lower, after.delay_upper) == (200, 300)


def test_paired_timely_identification_bounds_match_exhaustive_completions():
    metric = "unique_confirmation"
    base = {"supported_category": True, "start_frame": 2, "last_visible_frame": 2, "close_reason": "visibility_ended",
            "first_verified": {}, "first_ambiguous": {}}
    hit = {**base, "first_verified": {metric: {"frames": 0, "service_ms": None}}}
    miss = {**base, "last_visible_frame": 3}
    arms = ([hit, base, miss, base], [base, base, hit, miss])
    compared = _compare_at(*arms, metric, "frames", 1, None, None)["paired"]
    first_states = product([1], [0, 1], [0], [0, 1])
    second_states = list(product([0, 1], [0, 1], [1], [0]))
    differences = [(sum(right) - sum(left)) / 4 for left in first_states for right in second_states]
    assert compared["timely_fraction_difference_bounds"] == {"lower": min(differences), "upper": max(differences)}
    assert compared["episode_wins"] == {"definite": 1, "possible": 2}
    assert compared["episode_losses"] == {"definite": 0, "possible": 3}


@pytest.mark.parametrize(("tamper", "error"), [
    ("tracks", "ledger disagrees"),
    ("population", "common annotation cohort"),
    ("details", "--include-episodes"),
    ("clock", "outside a timely frame"),
    ("hits", "hits disagree"),
])
def test_curve_rejects_unmatched_or_contradictory_inputs(reports, tamper, error):
    baseline, candidate, paired = reports()
    report = read_json(candidate)
    if tamper == "tracks":
        report["tracks_sha256"] = "e" * 64
    elif tamper == "population":
        report["episodes"][0]["gt_id"] = "other"
    elif tamper == "details":
        del report["episodes"]
    elif tamper == "clock":
        report["episodes"][0]["first_verified"]["unique_confirmation"]["service_ms"] = 310
    else:
        report["episodes"][0]["first_verified"].clear()
    write_json(candidate, report)
    with pytest.raises(ValueError, match=error):
        compare_service_curves(baseline, candidate, paired)
