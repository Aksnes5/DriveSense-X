from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.datasets.common import digest_file, write_json
from drivesense.tracking import Detection, Track
from drivesense.tracking.association import ASSOCIATION_FEATURE_NAMES
from drivesense.tracking.memory import AppearanceMemory, MemoryItem
from drivesense.tracking.motion import MotionState
from drivesense.tracking.temporal import TOKEN_METADATA
from drivesense.v2.mining import _visible_window
from drivesense.v2.motion import (
    MOTION_FEATURES, MOTION_PROTOCOL, CenterDistribution, ProbabilityMotion, auxiliary_candidates,
    calibrate_probability_motion, fit_probability_motion, motion_example, read_motion_replay, save_motion_replay,
    verify_auxiliary,
)
from drivesense.v2.temporal import (
    MISSING_REASONS, RELATION_FEATURES, TEMPORAL_PROTOCOL, WINDOW_TARGET, _window_groups, build_missing_temporal,
    pack_pair, read_temporal_replay, relation_features, save_temporal_replay, visibility_loss, window_outcome,
)


def item(timestamp, vector):
    return MemoryItem(np.asarray(vector, dtype=np.float32), .9, timestamp, .8, .7)


def test_absent_query_retains_independent_causal_history():
    history = [item(9., [0, 1]), item(11., [1, 0]), item(3., [1, 0])]
    past = [(8., (0, 0, 10, 10)), (9., (4, 1, 14, 11)), (12., (0, 0, 100, 100))]
    query, tokens, valid, present, reason = pack_pair(history, None, 10., 3, 2, past, missing_reason="budget")
    assert not present
    assert MISSING_REASONS[reason] == "budget"
    assert not query.any()
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_array_equal(tokens[0, :2], [0, 1])
    np.testing.assert_allclose(tokens[0, 2:], [.5, .9, .8, .7, .4, .1])
    queried, other, again, present, reason = pack_pair(history, [1, 0], 10., 3, 2, past)
    np.testing.assert_array_equal(queried, [1, 0])
    np.testing.assert_array_equal(other, tokens)
    np.testing.assert_array_equal(again, valid)
    assert present and reason == 0
    with pytest.raises(ValueError, match="requires a current"):
        pack_pair(history, None, 10., 3, 2, missing_reason="present")


def test_relations_use_asymmetric_overlap_and_only_causal_trajectory():
    detections = [
        Detection((0, 0, 8, 8), .7, 0),
        Detection((0, 0, 4, 4), .7, 1),
        Detection((200, 200, 210, 210), .7, 0),
    ]
    tracks = [
        Track(1, (0, 0, 8, 8), .9, 0, ((0., (0, 0, 8, 8)), (1., (2, 0, 10, 8)))),
        Track(2, (4, 0, 8, 4), .9, 1,
              ((0.5, (3, 0, 7, 4)), (1., (4, 0, 8, 4)), (2., (100, 0, 104, 4)))),
    ]
    original = relation_features(detections, 0, tracks, timestamp=1., max_neighbors=1, target_track=tracks[0])
    by_name = dict(zip(RELATION_FEATURES, original))
    assert by_name["target_covered_ioa"] == pytest.approx(.25)
    assert by_name["neighbor_covered_ioa"] == pytest.approx(1.)
    assert by_name["same_class_neighbor_fraction"] == 0
    assert by_name["mean_nearby_track_vx"] == pytest.approx(.25)
    assert by_name["target_relative_vx"] == pytest.approx(0)
    np.testing.assert_array_equal(
        original, relation_features(detections[:2], 0, list(reversed(tracks)), timestamp=1., max_neighbors=1,
                                    target_track=tracks[0]),
    )


def test_window_target_is_raw_visibility_and_censors_incomplete_evidence(tmp_path):
    assert window_outcome(["occluded", "visible"]) == 1
    assert window_outcome(["occluded", "occluded"]) == 0
    assert window_outcome(["visible", "sequence-end"]) == -1
    assert window_outcome(["visible", "out-of-view"]) == -1
    assert window_outcome(["visible", "visible"], trusted_identity=False) == -1
    raw = [(5, "5.jpg", True), (6, "6.jpg", True), (7, "7.jpg", True)]
    identity = ("clip", "target")
    samples = {(6, identity): SimpleNamespace(image=tmp_path / "6.jpg", occluded=True),
               (7, identity): SimpleNamespace(image=tmp_path / "7.jpg", occluded=False)}
    assert _visible_window(identity, 0, raw, samples, 2) == 1
    assert _visible_window(identity, 1, raw, samples, 2) == -1
    assert _visible_window(identity, 0, raw, {}, 2) == -1
    keys = np.array([[0, 1, 0, 1, 0], [0, 1, 0, 1, 1], [0, 1, 0, 2, 1], [0, 2, 0, 1, 0]])
    assert _window_groups(keys, np.array([0, 0, 1, -1])) == [([0, 1], 0), ([2], 1)]
    with pytest.raises(ValueError, match="Conflicting"):
        _window_groups(keys, np.array([0, 1, 1, -1]))


def test_temporal_loss_reads_historical_only_when_protocol_allows(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(11)
    n, slots, dim, size = 3, 2, 4, 11
    vectors = torch.zeros(n, size)
    query = torch.zeros(n, dim)
    reasons = torch.ones(n, dtype=torch.long)
    present = torch.zeros(n, dtype=torch.bool)
    relations = torch.zeros(n, len(RELATION_FEATURES))
    history = torch.randn(n, slots, dim + TOKEN_METADATA)
    valid = torch.tensor([[True, False], [True, True], [False, False]])
    changed = -history
    for mask_mode in ("legacy", "independent"):
        scorer = build_missing_temporal(torch, size, dim, hidden=8, heads=2, mask_mode=mask_mode)
        first, states = scorer(vectors, query, history, valid, present, reasons, relations, embedding=True)
        second = scorer(vectors, query, changed, valid, present, reasons, relations)
        if mask_mode == "legacy":
            torch.testing.assert_close(first, second)
        else:
            assert not torch.allclose(first[:2], second[:2])
            torch.testing.assert_close(first[2], second[2])
        loss = visibility_loss(torch, scorer, states, [([0, 1], 0), ([2], 1)])
        loss.backward()
        assert torch.isfinite(loss)
        assert any(parameter.grad is not None for parameter in scorer.parameters())


def test_temporal_artifact_validates_roles_and_window_group_consistency(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["test"]})
    artifact = tmp_path / "replay.npz"
    vectors = np.zeros((2, len(ASSOCIATION_FEATURE_NAMES)), dtype=np.float32)
    payload = {
        "vectors": vectors, "query": np.array([[0, 0], [1, 0]], dtype=np.float32),
        "history": np.zeros((2, 1, 2 + TOKEN_METADATA), dtype=np.float32),
        "valid": np.array([[True], [False]]), "present": np.array([False, True]), "reason": np.array([2, 0]),
        "relations": np.zeros((2, len(RELATION_FEATURES)), dtype=np.float32),
        "labels": np.array([1, 0]), "group_keys": np.array([[0, 2, 0, 1, 0], [0, 2, 0, 1, 1]]),
        "rank_trusted": np.array([True, True]), "component": np.array([0, 0]), "window_labels": np.array([1, 1]),
    }
    state = {
        "protocol": TEMPORAL_PROTOCOL, "window_target": WINDOW_TARGET, "split_policy_sha256": digest_file(policy)["sha256"],
        "window_horizon": 2, "slots": 1, "embedding_dimension": 2, "role": "train", "sequences": ["fit"],
        "observation_policy": "selective", "appearance_sha256": "a" * 64, "detection_cache_sha256": "b" * 64,
        "input_contract": {"version": 1},
    }
    save_temporal_replay(artifact, payload, state)
    inputs, labels, groups, metadata = read_temporal_replay(artifact, policy)
    assert len(inputs) == 7 and len(groups[2]) == 1 and list(labels) == [1, 0] and metadata["sequences"] == ["fit"]
    save_temporal_replay(artifact, payload, {**state, "sequences": ["test"]})
    with pytest.raises(ValueError, match="provenance"):
        read_temporal_replay(artifact, policy)


def test_causal_motion_fit_centers_and_checkpoint_binding(tmp_path):
    state = MotionState((20, 20, 40, 40))
    state.predict(.30)
    example = motion_example(state, [(0., (20, 20, 40, 40)), (1., (0, 0, 1, 1))], .30, last_observed=0., dt=.30)
    np.testing.assert_array_equal(example.features[6:9], [0., 0., 0.])
    examples = [example] * 8
    targets = np.tile(example.center + np.array([4., -2.]), (8, 1))
    fitted = fit_probability_motion(examples, targets)
    baseline = ProbabilityMotion(np.zeros((4, len(MOTION_FEATURES) + 1)))
    assert np.linalg.norm(fitted.predict(example).mean - targets[0]) < np.linalg.norm(baseline.predict(example).mean - targets[0])
    assert fitted.predict(example).distance((24, 18, 44, 38)) < 1.
    np.linalg.cholesky(fitted.predict(example).covariance)
    with pytest.raises(ValueError, match="covariance bound"):
        calibrate_probability_motion(fitted, examples, targets + 1000.)
    safe = calibrate_probability_motion(fitted, examples, targets)
    contract = {"version": 3}
    checkpoint = tmp_path / "motion.json"
    safe.save(checkpoint, contract=contract, data_sha256="a" * 64, training_sequences=["fit"],
              split_policy_sha256="b" * 64, calibration_sequences=["cal"], calibration_data_sha256="c" * 64)
    loaded = ProbabilityMotion.load(checkpoint, expected_contract=contract)
    assert loaded.provenance["training_sequences"] == ["fit"]
    assert loaded.predict(example).distance((24, 18, 44, 38)) == pytest.approx(safe.predict(example).distance((24, 18, 44, 38)))
    with pytest.raises(ValueError, match="contract"):
        ProbabilityMotion.load(checkpoint, expected_contract={"version": 4})


def test_motion_artifact_blocks_other_roles(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["dev"], "final": ["test"]})
    artifact = tmp_path / "motion.npz"
    example = motion_example(MotionState((20, 20, 40, 40)), (), .2, last_observed=0.)
    manifest = {
        "protocol": MOTION_PROTOCOL, "role": "train", "input_contract": {"version": 1},
        "detection_cache_sha256": "a" * 64, "split_policy_sha256": digest_file(policy)["sha256"],
        "feature_order": list(MOTION_FEATURES), "sequences": ["fit"],
    }
    save_motion_replay(artifact, [("fit", example, (32., 31.))], manifest)
    examples, targets, state = read_motion_replay(artifact, policy)
    assert len(examples) == len(targets) == 1 and state["sequences"] == ["fit"]
    save_motion_replay(artifact, [("test", example, (32., 31.))], {**manifest, "sequences": ["test"]})
    with pytest.raises(ValueError, match="partition"):
        read_motion_replay(artifact, policy)


def test_auxiliary_candidates_are_tentative_until_actual_crop():
    memory = AppearanceMemory()
    memory.admit([1, 0], 1., .7)
    lost = SimpleNamespace(track_id=1, observed_at=.7, hits=3, misses=1, class_id=0, memory=memory)
    same = Detection((0, 0, 10, 10), .9, 0)
    wrong = Detection((0, 0, 10, 10), .9, 1)
    detections = [same, same, wrong, Detection((100, 0, 110, 10), .9, 0)]
    prediction = CenterDistribution([5, 5], np.diag([25., 25.]), [10., 10.])
    candidates = auxiliary_candidates([lost], detections, {1: prediction}, set(), timestamp=1., top_k=1)
    assert candidates == {(1, 0): 0.}
    assert not verify_auxiliary(lost, same, None, 1.)
    assert not verify_auxiliary(lost, wrong, [1, 0], 1.)
    assert not verify_auxiliary(lost, same, [-1, 0], 1.)
    assert verify_auxiliary(lost, same, [1, 0], 1.)
    assert auxiliary_candidates([lost], [same], {1: prediction}, {(1, 0)}, timestamp=1.) == {}
    assert auxiliary_candidates([lost], [same], {1: prediction}, set(), timestamp=10.) == {}

def test_actual_selective_replay_builds_temporal_and_motion_artifacts(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from drivesense.tracking import TrackerConfig
    from drivesense.v2 import mining
    from drivesense.v2.config import V2Options
    from drivesense.v2.tracker import V2Tracker

    policy_path = tmp_path / "policy.json"
    write_json(policy_path, {"version": 1, "train": ["clip"], "development": ["dev"], "final": ["final"]})
    annotation = tmp_path / "clip.json"
    frames = [{"frameIndex": i, "name": f"{i}.jpg", "labels": []} for i in range(5)]
    write_json(annotation, frames)
    identities = [("clip", "one"), ("clip", "two")]
    boxes = [(1, 1, 33, 33), (7, 1, 39, 33)]
    detections = [Detection(box, .92, 2, quality=.9) for box in boxes]
    samples = [
        SimpleNamespace(sequence="clip", frame_index=i, key=identity, image=tmp_path / f"{i}.jpg",
                        occluded=identity[1] == "two", bbox=box)
        for i in range(len(frames))
        for identity, box in zip(identities, boxes)
    ]

    class Encoder:
        model = SimpleNamespace(dimension=2)

        def __call__(self, frame, crops):
            return np.asarray([[1., 0.] if bbox[0] < 4 else [0., 1.] for bbox in crops], dtype=np.float32)

    @contextmanager
    def fake(args, **_):
        tracker = V2Tracker(TrackerConfig(scheduler="budget", max_features=1),
                            options=V2Options(capture_training=True))
        records = (
            ("clip", i, i / 5, np.zeros((48, 48, 3), dtype=np.uint8), detections,
             identities, ["matched", "matched"], {})
            for i in range(len(frames))
        )
        manifest = {
            "input_contract": {"version": 2}, "role": "train", "observation_policy": "selective",
            "appearance_sha256": "a" * 64, "detection_cache_sha256": "b" * 64,
            "split_policy_sha256": digest_file(policy_path)["sha256"],
        }
        yield mining.FixedReplay(SimpleNamespace(camera_motion="none"), tracker, Encoder(), records,
                                 manifest["input_contract"], manifest, samples, {"clip": annotation})

    monkeypatch.setattr(mining, "fixed_replay", fake)
    temporal_path = tmp_path / "temporal.npz"
    temporal_report = mining.mine_temporal(SimpleNamespace(
        slots=2, window_horizon=2, output=temporal_path, edge_capacity=128, component_edge_limit=16, seed=7,
    ))
    arrays, labels, (_, _, _, outcomes), _ = read_temporal_replay(temporal_path, policy_path)
    assert set(labels) == {0., 1.}
    assert arrays[4].any() and (~arrays[4]).any()
    assert set(outcomes) == {-1, 0, 1}
    assert temporal_report["audit"]["frames"] == 5
    assert temporal_report["audit"]["missing_query_with_history_edges"] > 0

    motion_path = tmp_path / "motion.npz"
    motion_report = mining.mine_motion(SimpleNamespace(output=motion_path, row_capacity=3, seed=7))
    examples, centers, metadata = read_motion_replay(motion_path, policy_path)
    assert len(examples) == 3 and metadata["audit"]["motion_targets"] >= 3
    np.testing.assert_array_equal(centers, np.tile([17., 17.], (3, 1)))
    assert motion_report["audit"]["motion_target_censored"] > 0
