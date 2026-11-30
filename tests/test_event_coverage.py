from argparse import Namespace
from itertools import product
from math import fsum
from pathlib import Path

import numpy as np
import pytest

from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.datasets.partitions import load_policy
from drivesense.events import EVENT_PROTOCOL, MIN_IOU, coverage_assignment, evaluate_events, outcomes
from drivesense.experiments import core_evidence, execute
from drivesense.tracking.association import assign, pairwise_iou


CAR = TRACK_CLASSES.index("car")
PERSON = TRACK_CLASSES.index("pedestrian")
A = (4, 0, 14, 10)
B = (7, 0, 17, 10)
Y = (1, 0, 11, 10)


def detection(box, *, category=CAR, state="unassigned", track_id=None):
    return {"bbox": box, "class_id": category, "state": state, "track_id": track_id}


def frame(*detections, tracks=()):
    return {"detections": list(detections), "tracks": list(tracks)}


def test_geometry_regression_two_legal_matches_instead_of_false_miss():
    overlaps = pairwise_iou([A, B], [A, Y])
    np.testing.assert_allclose(overlaps, [[1, 7 / 13], [7 / 13, 1 / 4]])
    assert assign(1 - overlaps, 1 - MIN_IOU) == [(0, 0)]
    assert coverage_assignment(overlaps, overlaps >= MIN_IOU) == ([(0, 1), (1, 0)], set(), {})
    states, coverage = outcomes(frame(detection(A), detection(Y, state="tentative")),
                               [("a", CAR, A), ("b", CAR, B)])
    assert states == [("confirmation_pending", None), ("association_failure", None)]
    assert coverage["car"]["matched_observations"] == 2
    assert coverage["car"]["unmatched_observations"] == 0


def test_overlapping_boxes_do_not_share_detections_and_use_maximum_total_iou():
    row = frame(detection(B, state="tentative"), detection(A, state="below_tracker_threshold"),
                detection((2, 0, 12, 10)), detection((20, 0, 30, 10)))
    states, coverage = outcomes(row, [("a", CAR, A), ("b", CAR, B), ("c", CAR, (20, 0, 30, 10))])
    assert states == [("below_tracker_threshold", None), ("confirmation_pending", None),
                      ("association_failure", None)]
    assert coverage["car"]["matched_observations"] == 3
    assert coverage["car"]["equivalent_pairing_observations"] == 0


def test_class_mismatch_and_exact_iou_threshold():
    box = (0, 0, 10, 10)
    exact = (0, 0, 5, 10)
    below = (0, 0, np.nextafter(5., 0.), 10)
    visible = [("a", CAR, box)]
    assert pairwise_iou([box], [exact, below])[0, 0] == MIN_IOU
    assert pairwise_iou([box], [exact, below])[0, 1] < MIN_IOU
    assert outcomes(frame(detection(exact)), visible)[0] == [("association_failure", None)]
    for item in (detection(below), detection(box, category=PERSON)):
        assert outcomes(frame(item), visible)[0] == [("detector_miss", None)]


def test_empty_input_and_shortage_leave_unmatched_observations():
    visible = [("a", CAR, A), ("b", CAR, B)]
    assert outcomes(frame(detection(A)), []) == ([], {})
    assert outcomes(frame(), [])[0] == []
    states, coverage = outcomes(frame(), visible)
    assert states == [("detector_miss", None)] * 2
    assert coverage["car"]["unmatched_observations"] == 2
    states, coverage = outcomes(frame(detection(A)), visible)
    assert states == [("association_failure", None), ("detector_miss", None)]
    assert coverage["car"]["matched_observations"] == coverage["car"]["unmatched_observations"] == 1


def test_output_localization_remains_separate_from_detection_coverage():
    row = frame(detection(A, state="confirmed", track_id=4), tracks=[detection((15, 0, 25, 10), track_id=4)])
    states, coverage = outcomes(row, [("a", CAR, A)])
    assert states == [("track_localization_failure", None)]
    assert coverage["car"]["matched_observations"] == 1


def test_equal_optima_keep_counts_without_arbitrarily_assigning_identity():
    visible = [("a", CAR, A), ("b", CAR, A)]
    first = detection(A, state="confirmed", track_id=1)
    second = detection(A, state="confirmed", track_id=2)
    expected = [("identity_ambiguous", None)] * 2
    for items in ((first, second), (second, first), (first, second)):
        states, coverage = outcomes(frame(*items, tracks=items), visible)
        assert states == expected
        assert coverage["car"]["matched_observations"] == coverage["car"]["equivalent_pairing_observations"] == 2
    states, coverage = outcomes(frame(first, tracks=[first]), visible)
    assert states == [("coverage_ambiguous", None)] * 2
    assert coverage["car"]["matched_observations"] == coverage["car"]["unmatched_observations"] == 1
    assert coverage["car"]["equivalent_pairing_observations"] == 2
    states, coverage = outcomes(frame(detection(A), detection(A)), visible)
    assert states == [("association_failure", None)] * 2
    assert coverage["car"]["equivalent_pairing_observations"] == 2
    states, _ = outcomes(frame(detection(A), detection(A, state="tentative")), visible)
    assert states == [("stage_ambiguous", None)] * 2
    states, _ = outcomes(frame(first, detection(A), tracks=[first]), visible)
    assert states == [("attribution_ambiguous", None)] * 2
    states, coverage = outcomes(frame(detection(A, state="tentative")), [("person", PERSON, A), *visible])
    assert states == [("detector_miss", None), ("coverage_ambiguous", None), ("coverage_ambiguous", None)]
    assert coverage["pedestrian"]["unmatched_observations"] == 1


@pytest.mark.parametrize("status", ["late", "dropped"])
def test_deadline_failures_never_enter_detection_coverage(status):
    row = frame(detection(A, state="confirmed", track_id=1)) | {"replay": {"status": status}}
    assert outcomes(row, [("a", CAR, A)]) == ([(status + "_frame", None)], {})
    assert outcomes({"replay": {"status": status}}, [("a", CAR, A)]) == ([(status + "_frame", None)], {})


def exhaustive_optima(overlaps, valid):
    rows, cols = overlaps.shape
    best, optima = (-1, 0.), []
    for choices in product(range(-1, cols), repeat=rows):
        used = {col for col in choices if col >= 0}
        edges = [(row, col) for row, col in enumerate(choices) if col >= 0]
        if len(used) != len(edges) or any(not valid[row, col] for row, col in edges):
            continue
        score = (len(edges), fsum(overlaps[row, col] for row, col in edges))
        if score > best:
            best, optima = score, []
        if score == best:
            optima.append(choices)
    return best, optima


def test_small_matrices_match_independent_exhaustive_objectives_and_ambiguity():
    rng = np.random.default_rng(19)
    for rows, cols in product(range(1, 5), repeat=2):
        for _ in range(40):
            overlaps = rng.choice([0., .25, .5, .625, .75, .875, 1.], (rows, cols))
            valid = (overlaps >= MIN_IOU) & (rng.random((rows, cols)) >= .25)
            pairs, coverage_ambiguous, alternate_matches = coverage_assignment(overlaps, valid)
            best, optima = exhaustive_optima(overlaps, valid)
            assert len({row for row, _ in pairs}) == len({col for _, col in pairs}) == len(pairs)
            assert all(valid[row, col] for row, col in pairs)
            assert (len(pairs), fsum(overlaps[row, col] for row, col in pairs)) == best
            selected = dict(pairs)
            possible = [set(choices[row] for choices in optima) for row in range(rows)]
            assert coverage_ambiguous == {row for row, options in enumerate(possible) if -1 in options and len(options) > 1}
            assert alternate_matches == {row: sorted(options - {selected[row]}) for row, options in enumerate(possible)
                                         if -1 not in options and len(options) > 1}
            assert coverage_assignment(overlaps, valid) == (pairs, coverage_ambiguous, alternate_matches)


def event_fixture(tmp_path, sample_rows, scope=None):
    gt = tmp_path / "gt"
    gt.mkdir()
    labels, rows = [], []
    for index, (ids, row) in enumerate(sample_rows):
        name = f"{index}.png"
        labels.append({"name": name, "frameIndex": index, "labels": [
            {"id": identity, "category": "car", "box2d": dict(zip(("x1", "y1", "x2", "y2"), A))}
            for identity in ids
        ]})
        rows.append(row | {"frame": {
            "sequence": "road", "name": name, "index": index, "width": 32, "height": 32,
        }})
    write_json(gt / "road.json", labels)
    trace = tmp_path / "trace.jsonl"
    scope = {"role": "development", "sequences": ["road"]} | (scope or {})
    if scope.get("core_evidence") and scope["core_evidence"].get("labels_sha256") == "fixture":
        scope["core_evidence"]["labels_sha256"] = {"road": digest_file(gt / "road.json")["sha256"]}
    header = {"type": "tracks", "version": 1, "manifest": {
        "detection_attribution": 1, "source": {"kind": "mot"}, "config": {"frame_stride": 1},
        "evaluation_scope": scope,
    }}
    trace.write_text("".join(json_line(row) + "\n" for row in [header, *rows]), encoding="utf-8")
    return Namespace(ground_truth=gt, predictions=trace, output=tmp_path / "events.json")


def test_event_counts_keep_ambiguous_delays_censoring_and_deadline_denominators(tmp_path):
    first = detection(A, state="confirmed", track_id=1)
    second = detection(A, state="confirmed", track_id=2)
    args = event_fixture(tmp_path, [
        ([], frame()),
        (["a", "b"], frame(first, tracks=[first])),
        (["a", "b"], frame(first, second, tracks=[first, second])),
        (["a", "b"], {"replay": {"status": "late"}}),
        (["a", "b"], {"replay": {"status": "dropped"}}),
        ([], frame()),
        (["a", "b"], frame(first, tracks=[first])),
    ])
    report = evaluate_events(args)
    first_events = report["by_class"]["car"]["newly_visible"]
    assert first_events["episodes"] == 2 and first_events["visible_observations"] == 8
    assert first_events["coverage_ambiguous"] == first_events["identity_ambiguous"] == 2
    assert first_events["late_frame"] == first_events["dropped_frame"] == 2
    assert first_events["detection_delay_ambiguous"] == first_events["detection_within_0_ambiguous"] == 2
    assert first_events["detection_within_1_hit"] == first_events["track_within_1_hit"] == 2
    assert first_events["track_within_0_ambiguous"] == 2
    repeat = report["by_class"]["car"]["visibility_gap_reappearance"]
    assert repeat["episodes_with_ambiguous_prior_id"] == 2
    assert "episodes_with_prior_id" not in repeat and "reappearance_wrong_id_observations" not in repeat
    assert report["detector_coverage"]["by_class"]["car"] == {
        "eligible_observations": 6, "matched_observations": 4, "unmatched_observations": 2,
        "equivalent_pairing_observations": 6,
    }


@pytest.mark.parametrize("protocol", [None, "bdd-mot-visible-events-v1", EVENT_PROTOCOL])
def test_final_event_replay_requires_current_sealed_protocol(tmp_path, protocol):
    evidence = {"event_protocol": protocol, "labels_sha256": "fixture"} if protocol else None
    scope = {"role": "final", "final_seal_sha256": "fixture", "core_evidence": evidence}
    args = event_fixture(tmp_path, [(["a"], frame())], scope)
    if protocol != EVENT_PROTOCOL:
        with pytest.raises(ValueError, match="sealed for bdd-mot-visible-events-v2"):
            evaluate_events(args)
        assert not args.output.exists()
    else:
        assert evaluate_events(args)["protocol"] == EVENT_PROTOCOL
        write_json(args.ground_truth / "road.json", [])
        with pytest.raises(ValueError, match="Annotation changed after sealing"):
            evaluate_events(args)


def test_core_execution_rejects_v1_seal_before_any_inference(tmp_path):
    val = tmp_path / "track" / "val"
    (val / "dev").mkdir(parents=True)
    (val / "final").mkdir()
    (val / "final" / "0.png").write_bytes(b"sealed fixture")
    gt = tmp_path / "labels"
    gt.mkdir()
    write_json(gt / "final.json", [])
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["train"], "development": ["dev"], "final": ["final"]})
    args = Namespace(
        command="run-experiments", matrix=Path("configs/experiments.core.json"),
        config=Path("configs/mot.core.example.json"), case=["paced-reference-full"], output=tmp_path / "run",
        source=val, source_kind="mot", ground_truth=gt, split_policy=policy, evaluation_role="final",
        final_seal=tmp_path / "v1-seal.json",
    )
    bound = core_evidence(args, load_policy(policy))
    assert bound["event_protocol"] == EVENT_PROTOCOL
    write_json(args.final_seal, {
        "version": 1, "policy_sha256": digest_file(policy)["sha256"],
        "core_evidence": bound | {"event_protocol": "bdd-mot-visible-events-v1"},
    })
    with pytest.raises(ValueError, match="event protocol changed after sealing"):
        execute(args)
    assert not (args.output / "results.json").exists()
