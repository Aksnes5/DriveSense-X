"""Causal continuation, provenance and same-row crop supervision tests."""

from argparse import Namespace
from dataclasses import replace
import json
import sys

import numpy as np
import pytest

from drivesense.datasets.common import digest_file, json_line, read_json, write_json
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import CounterfactualSample, CropCandidate, CropValueModel, MINING_PROTOCOL, value_label
from drivesense.v2.value_audit import evaluate_value_checkpoints, main as value_audit_cli
from drivesense.v2.value_mining import (
    ROLLOUT_WINDOW, ReplayObservation, ValueReplayMiner, _native_windows, read_crop_value_records, train_crop_value,
)


SIG = "a" * 64
TRAIN_CACHE = "b" * 64
DEV_CACHE = "c" * 64
IMAGE = np.zeros((32, 48, 3), np.uint8)


def _fixture(sequence, index):
    detections = (Detection((5, 5, 18, 22), .92, 0), Detection((25, 5, 39, 22), .89, 0))
    return ReplayObservation(sequence, index, index / 5, IMAGE, detections, ("alice", "bob"),
                             ("matched", "matched"))


def _ledger(path, policy, *, role):
    sequence = "fit" if role == "train" else "dev"
    options = V2Options(capture_training=True, trace=True)
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2), options=options)

    def encode(image, boxes):
        assert not image.flags.writeable
        return np.asarray([[1., 0.] if box[0] < 20 else [0., 1.] for box in boxes], dtype=np.float32)

    miner = ValueReplayMiner(tracker, encode, rollout_frames=2)
    observations = [_fixture(sequence, index) for index in range(6)]
    rows = [{"kind": "manifest", "protocol": MINING_PROTOCOL, "role": role,
             "evaluation_window": ROLLOUT_WINDOW, "rollout_frames": 2,
             "split_policy_sha256": digest_file(policy)["sha256"], "value_signature": SIG,
             "input_contract": {"fixture": 1}, "detection_cache_sha256": TRAIN_CACHE if role == "train" else DEV_CACHE}]
    for index, current in enumerate(observations):
        witness, samples = miner.step(sequence, current.frame_index, current.timestamp, current.rgb, current.detections,
                                      current.identities, current.statuses, continuation=observations[index + 1:index + 3])
        rows.append(witness)
        rows.extend({"kind": "sample", **item.to_dict()} for item in samples)
        assert tracker.metrics.frames == index + 1  # branch work cannot commit to reference
    assert miner.tracker._next_id == 3
    rows.append({"kind": "complete", "statistics": dict(miner.stat), "sequences": [sequence]})
    path.write_text("".join(json_line(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def test_rollout_ledger_tracks_exact_native_inputs_and_distinct_censoring(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["final"]})
    path = tmp_path / "development.jsonl"
    witness = _ledger(path, policy, role="development")
    rows, _, finish = read_crop_value_records(path, policy, role="development")
    full = [row for row in rows if row.future_delta is not None]
    assert full and all(row.future_delta == 0 and row.future_opportunities == 4 for row in full)
    assert {row.frame_index for row in rows if row.future_delta is None} == {4, 5}
    assert finish["statistics"]["rollout_right_censored_sequence_end"] == 4
    first = next(row for row in witness if row.get("frame_index") == 0 and row["kind"] == "frame")
    assert first["rollout"]["status"] == "no_trusted_future_observation"
    second = next(row for row in witness if row.get("frame_index") == 1 and row["kind"] == "frame")
    second["timestamp"] = .35
    path.write_text("".join(json_line(row) + "\n" for row in witness), encoding="utf-8")
    with pytest.raises(ValueError, match="native 5 Hz timestamps"):
        read_crop_value_records(path, policy, role="development")
    second["timestamp"] = .2
    first["rollout"]["frames"][0]["detector_input"] = "d" * 64
    path.write_text("".join(json_line(row) + "\n" for row in witness), encoding="utf-8")
    with pytest.raises(ValueError, match="native continuation"):
        read_crop_value_records(path, policy, role="development")


def test_invalid_native_continuation_does_not_advance_reference():
    options = V2Options(capture_training=True, trace=True)
    tracker = V2Tracker(TrackerConfig(scheduler="ambiguity", max_features=2), options=options)
    miner = ValueReplayMiner(tracker, lambda image, boxes: np.ones((len(boxes), 2)), rollout_frames=1)
    first, current, next_frame = [_fixture("clip", index) for index in range(3)]

    def step(row, future):
        return miner.step(row.sequence, row.frame_index, row.timestamp, row.rgb, row.detections, row.identities,
                          row.statuses, continuation=(future,))

    step(first, current)
    with pytest.raises(ValueError, match="contiguous native sequence"):
        step(current, replace(next_frame, timestamp=.6))
    first_detection = replace(next_frame.detections[0], embedding=np.ones(2))
    with pytest.raises(ValueError, match="requires raw detector boxes"):
        step(current, replace(next_frame, detections=(first_detection, next_frame.detections[1])))
    assert tracker.metrics.frames == 1 and miner.stat["frames"] == 1
    witness, samples = step(current, next_frame)
    assert witness["rollout"]["status"] == "complete" and samples
    assert tracker.metrics.frames == 2 and miner.stat["frames"] == 2


def test_causal_window_never_crosses_sequences_or_uses_future_feature_labels():
    inputs = [(row.sequence, row.frame_index, row.timestamp, row.rgb, row.detections,
               row.identities, row.statuses, {}) for row in
              [_fixture(sequence, index) for sequence in ("one", "two") for index in range(3)]]
    windows = list(_native_windows(iter(inputs), 2, motion_mode="none", road_provider=None))
    assert [len(future) for _, future in windows] == [2, 1, 0, 2, 1, 0]
    assert all(all(other.sequence == first.sequence for other in future) for first, future in windows)
    row = CounterfactualSample("one", 0, SIG, TRAIN_CACHE, 0, (CropCandidate(0, 0),), (), None, 1, 0, 1, -2, 4)
    assert row.feature_row() == replace(row, future_delta=2).feature_row()
    assert value_label(row, .5) == .75
    assert value_label(row, 0.) == 1.


def test_same_complete_training_rows_checkpoint_objectives_and_heldout_audit(tmp_path, monkeypatch):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["final"]})
    training = tmp_path / "train.jsonl"
    development = tmp_path / "dev.jsonl"
    _ledger(training, policy, role="train")
    _ledger(development, policy, role="development")
    checkpoints = {}
    for target, weight in (("immediate", 0.), ("rollout", 1.)):
        checkpoint = tmp_path / f"{target}.json"
        result = train_crop_value(Namespace(input=training, output=checkpoint, policy=policy, ridge=1.,
                                            future_weight=weight, complete_rollouts_only=True))
        assert result["value_target"] == target and result["training_rows"] == 6
        assert result["training_rows_basis"] == "complete_witnessed_rollouts"
        checkpoints[target] = checkpoint
    audit = evaluate_value_checkpoints(development, policy, checkpoints)
    assert audit["cohorts"]["immediate"]["rows"] == 10
    assert audit["cohorts"]["combined_on_complete_rollouts"]["rows"] == 6
    output = tmp_path / "heldout.json"
    monkeypatch.setattr(sys, "argv", ["value_audit", "--input", str(development), "--policy", str(policy),
                                      "--checkpoint", f"immediate={checkpoints['immediate']}",
                                      "--checkpoint", f"rollout={checkpoints['rollout']}", "--output", str(output)])
    value_audit_cli()
    saved = read_json(output)
    assert saved == audit
    assert saved["cohorts"]["immediate"]["models"]["immediate"]["single_increment_choice"]["matched_contexts"] > 0
    model = read_json(checkpoints["rollout"])
    model["provenance"]["training_sequences"] = ["dev"]
    write_json(checkpoints["rollout"], model)
    with pytest.raises(ValueError, match="overlaps development"):
        evaluate_value_checkpoints(development, policy, checkpoints)


def test_rollout_target_changes_fitted_objective_on_same_witnesses():
    rows = [CounterfactualSample("fit", index, SIG, TRAIN_CACHE, 0,
                                (CropCandidate(0, 0, ambiguity=value),), (), None, 0, 0, 1,
                                future, 1) for index, (value, future) in enumerate(((.1, -1), (.9, 1)))]
    baseline = CropValueModel.fit(rows, SIG)
    rollout = CropValueModel.fit(rows, SIG, future_weight=1.)
    assert baseline.predict(rows[1].feature_row()) == 0.
    assert rollout.predict(rows[1].feature_row()) > 0.
    assert rollout.predict(rows[0].feature_row()) < 0.
