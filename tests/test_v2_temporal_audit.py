from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from drivesense.datasets.common import digest_file, write_json
from drivesense.tracking.association import ASSOCIATION_FEATURE_NAMES
from drivesense.tracking.temporal import TOKEN_METADATA
from drivesense.v2 import temporal_audit
from drivesense.v2.temporal import RELATION_FEATURES, TEMPORAL_PROTOCOL, WINDOW_TARGET, save_temporal_replay


@pytest.fixture
def replay(tmp_path):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["fit"], "development": ["street"], "final": ["sealed"]})
    size = 5
    reason = np.array([2, 0, 2, 0, 1])
    present = reason == 0
    arrays = {
        "vectors": np.zeros((size, len(ASSOCIATION_FEATURE_NAMES)), dtype=np.float32),
        "query": np.column_stack((present, np.zeros(size))).astype(np.float32),
        "history": np.zeros((size, 1, 2 + TOKEN_METADATA), dtype=np.float32),
        "valid": np.array([[True], [True], [False], [False], [False]]),
        "present": present,
        "reason": reason,
        "relations": np.zeros((size, len(RELATION_FEATURES)), dtype=np.float32),
        "labels": np.array([1, 0, 0, 1, 1]),
        "group_keys": np.array([[0, 2, 0, 1, 0], [0, 2, 0, 1, 1], [0, 2, 0, 2, 0],
                                [0, 2, 0, 2, 1], [0, 3, 0, 1, 0]]),
        "rank_trusted": np.ones(size, dtype=bool),
        "component": np.array([0, 0, 0, 0, 1]),
        "window_labels": np.array([1, 1, 0, 0, -1]),
    }
    arrays["vectors"][:, 5] = np.arange(size) / 10
    manifest = {
        "protocol": TEMPORAL_PROTOCOL, "window_target": WINDOW_TARGET, "window_horizon": 2,
        "slots": 1, "embedding_dimension": 2, "role": "development", "sequences": ["street"],
        "observation_policy": "selective", "split_policy_sha256": digest_file(policy)["sha256"],
        "appearance_sha256": "a" * 64, "detection_cache_sha256": "b" * 64,
        "input_contract": {"tracker": {"max_cost": .35}},
        "audit": {"oversize_edges_excluded": 3},
    }
    path = tmp_path / "street.npz"
    save_temporal_replay(path, arrays, manifest)
    return path, policy, manifest


def _virtual_scorer(path, manifest, calls, **overrides):
    legacy = Path(path).stem == "legacy"
    scores = np.array([.8, .4, .9, .9, .99])
    logits = np.array([4., -4., 2., 2., 20.])

    def predict(arrays, *, include_window):
        position = np.rint(arrays[0][:, 5] * 10).astype(np.int64)
        calls.append((Path(path).stem, len(position), include_window))
        return scores[position], logits[position] if include_window else None

    values = {
        "training_sequences": frozenset(("fit",)), "split_policy_sha256": manifest["split_policy_sha256"],
        "appearance_sha256": manifest["appearance_sha256"], "temporal_slots": 1, "embedding_dimension": 2,
        "training_data_sha256": "d" * 64, "training_cache_sha256": "e" * 64, "window_horizon": 2,
        "checkpoint_sha256": ("f" if legacy else "1") * 64, "window_weight": 0. if legacy else .2,
        "observation_policy": "full" if legacy else "selective", "mask_mode": "legacy" if legacy else "independent",
        "local_relations": not legacy, "audit_batch": predict,
    }
    return SimpleNamespace(**(values | overrides))


def test_paired_held_out_scoring_visibility_pooling_and_geometry_fallback(replay, monkeypatch):
    path, policy, manifest = replay
    calls = []

    def load(checkpoint, *, expected_contract, device):
        assert expected_contract == manifest["input_contract"] and device == "cpu"
        return _virtual_scorer(checkpoint, manifest, calls)

    monkeypatch.setattr(temporal_audit, "load_temporal_scorer", load)
    report = temporal_audit.evaluate_temporal_checkpoints(
        path, policy, {"Legacy": Path("legacy.pt"), "Independent": Path("independent.pt")}, batch_size=2,
    )
    assert report["scope"]["retained_edges"] == 5
    assert report["scope"]["mining_counts"] == {"oversize_edges_excluded": 3}
    assert report["input_identity"]["replay_sha256"] == digest_file(path)["sha256"]
    assert calls == [("legacy", 2, False), ("legacy", 2, False), ("legacy", 1, False),
                     ("independent", 2, True), ("independent", 2, True), ("independent", 1, True)]
    old, new = report["models"]["Legacy"], report["models"]["Independent"]
    assert old["identity"]["geometry_fallback_rows"] == 3 and new["identity"]["geometry_fallback_rows"] == 2
    assert new["identity"]["readable_history_rows"] == 2
    assert new["identity"]["raw_probability"]["missing_with_history"]["brier"] == pytest.approx(.04)
    assert new["identity"]["effective_decisions"]["missing_without_history"]["accepted"] == 0
    track_ranking = new["competition"]["groups_stratified_by_positive_edge"]["track_to_detection"]
    assert track_ranking["missing_with_history"]["top_1"] == 1.
    assert track_ranking["missing_with_history"]["negative_competitors"] == 1
    assert new["competition"]["retained_component_assignment"]["correct_edges"] == 2
    assert old["visibility_window"]["trained_head"] is False
    window = new["visibility_window"]
    assert (window["track_frames"], window["labeled_track_frames"], window["censored_track_frames"]) == (3, 2, 1)
    assert window["slices"]["all"]["rows"] == 2
    assert window["slices"]["all"]["brier"] == pytest.approx((.25 + (1 / (1 + np.exp(-2.))) ** 2) / 2)


@pytest.mark.parametrize("attribute,invalid,error", [
    ("training_sequences", frozenset(("street",)), "outside training"),
    ("training_cache_sha256", "b" * 64, "overlaps"),
    ("appearance_sha256", "9" * 64, "appearance"),
    ("window_horizon", 3, "visibility horizon"),
    ("window_weight", float("nan"), "visibility training metadata"),
])
def test_rejects_provenance_mismatch_before_model_forward(replay, monkeypatch, attribute, invalid, error):
    path, policy, manifest = replay
    calls = []
    monkeypatch.setattr(temporal_audit, "load_temporal_scorer",
                        lambda *_args, **_kwargs: _virtual_scorer("x.pt", manifest, calls, **{attribute: invalid}))
    with pytest.raises(ValueError, match=error):
        temporal_audit.evaluate_temporal_checkpoints(path, policy, {"model": Path("x.pt")})
    assert calls == []


def test_probability_metrics_report_empty_and_exact_bin_endpoints():
    metrics = temporal_audit.probability_metrics(np.array([0, 1]), np.array([0., 1.]))
    assert metrics["brier"] == metrics["ece"] == 0.
    assert metrics["bins"][-1]["upper"] == 1.
    assert metrics["nll"] < 1e-6
    assert temporal_audit.probability_metrics(np.array([]), np.array([]))["brier"] is None
    with pytest.raises(ValueError, match="finite probability"):
        temporal_audit.probability_metrics(np.array([1]), np.array([float("nan")]))
