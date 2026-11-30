from dataclasses import replace

import numpy as np
import pytest

from drivesense.learning.association import read_candidate_data
from drivesense.learning.competition import (
    ComponentReservoir, competition_groups, competition_metrics, component_batches, connected_components, validate_groups,
)
from drivesense.learning.training import require_resume_metadata
from drivesense.tracking import ASSOCIATION_FEATURE_NAMES, AdaptiveTracker, Detection, TrackerConfig
from drivesense.tracking.temporal import temporal_pair


BOX = (0, 0, 32, 32)
BLACK = np.zeros((64, 64, 3), dtype=np.uint8)


def encode(_frame, boxes):
    return np.tile([1, 0], (len(boxes), 1))


def test_black_crop_external_and_callback_observations_agree():
    detection = Detection(BOX, .8, 2)
    trackers = [AdaptiveTracker(TrackerConfig(scheduler="full")) for _ in range(2)]
    embedded = replace(detection, embedding=np.array([1, 0]))
    for tracker, item in zip(trackers, (embedded, detection)):
        tracker.capture_temporal = 2
        for time in (0., .2):
            tracker.update([item], time, BLACK, encode)
    left, right = trackers
    assert left.last_candidates[0].features == right.last_candidates[0].features
    assert left.last_candidates[0].features[7] == pytest.approx(.6)
    for tracker in trackers:
        assert tracker._tracks[1].memory.items[0].quality == pytest.approx(.6)
    def tokens(tracker):
        items, query, past = tracker.last_temporal[(1, 0)]
        return temporal_pair(items, query, .2, 2, 2, past)
    for one, other in zip(tokens(left), tokens(right)):
        np.testing.assert_array_equal(one, other)
    for tracker in trackers:
        tracker.update([detection], .4, BLACK, encode, feature_budget=0)
    assert left.last_candidates[0].features == right.last_candidates[0].features
    assert left.last_candidates[0].features[7] == .8
    assert left.last_candidates[0].features[-1] == 0


def test_low_lost_candidate_cannot_take_only_crop_from_new_track():
    tracker = AdaptiveTracker(TrackerConfig(scheduler="ambiguity", max_features=1))
    tracker.update([Detection(BOX, .8, 2)], 0., BLACK, encode)
    tracker.update([], .2, BLACK, encode)
    tracks = tracker.update([Detection(BOX, .3, 2), Detection((38, 38, 62, 62), .8, 2)], .4, BLACK, encode)
    assert len(tracks) == 1 and tracks[0].track_id == 2
    assert tracker.last_feature_plan.requested == (1,)
    assert len(tracker._tracks[2].memory.items) == 1
    assert tracker.last_crop_counts["budget_slots_released"] == tracker.last_crop_counts["budget_slots_reused"] == 1


def test_old_feature_schema_is_rejected_at_data_entry(tmp_path):
    path = tmp_path / "old.npz"
    np.savez(path, features=np.asarray(ASSOCIATION_FEATURE_NAMES), x=np.zeros((2, 11)),
             y=np.array([0, 1]), split="train", sequences=np.array(["road"]),
             appearance_sha256="a" * 64, index_sha256="b" * 64, feature_schema="old")
    with pytest.raises(ValueError, match="feature schema"):
        read_candidate_data(path, "train")


@pytest.mark.parametrize("refresh,budget", [(False, None), (True, 1), (False, 0), (True, 0)])
def test_low_only_stage_keeps_identity_and_bank_without_embedded_motion_effect(refresh, budget):
    tracker = AdaptiveTracker(TrackerConfig(scheduler="full"))
    tracker.update([Detection(BOX, .8, 2)], 0., BLACK, encode)
    old_memory = tracker._tracks[1].memory.items
    calls = []

    def never_needed(frame, boxes):
        calls.append(boxes)
        return encode(frame, boxes)

    tracks = tracker.update([Detection(BOX, .3, 2)], .2, BLACK, never_needed,
                            feature_budget=budget, refresh_features=refresh)
    assert [item.track_id for item in tracks] == [1]
    assert tracker._tracks[1].memory.items == old_memory
    assert not calls and tracker.last_crop_counts["encoded_crops"] == 0
    assert tracker.last_crop_counts["low_detections"] == tracker.last_crop_counts["low_redundant_crops_omitted"] == 1
    assert tracker.last_crop_counts["eligible_crops"] == 0


@pytest.mark.parametrize("refresh,budget,count", [(False, 1, 1), (False, 0, 0), (True, 1, 1), (True, 0, 0)])
def test_high_only_and_refresh_respect_effective_budget(refresh, budget, count):
    tracker = AdaptiveTracker(TrackerConfig(scheduler="full"))
    tracker.update([Detection(BOX, .8, 2)], .2, BLACK, encode,
                   feature_budget=budget, refresh_features=refresh)
    assert tracker.last_crop_counts["high_detections"] == tracker.last_crop_counts["eligible_crops"] == 1
    assert tracker.last_crop_counts["encoded_crops"] == count
    assert tracker.last_crop_counts["low_redundant_crops_omitted"] == 0


def group_fixture():
    keys = np.array([[0, 2, 0, 1, 0], [0, 2, 0, 1, 1], [0, 2, 0, 2, 0], [0, 3, 0, 1, 0]])
    return keys, np.array([0, 0, 0, 1]), np.ones(4, dtype=bool), np.array([1, 0, 0, 0])


def test_groups_only_use_trusted_competitors_and_forward_each_edge_once():
    keys, component, trusted, labels = group_fixture()
    groups = validate_groups(keys, component, trusted, labels, ["road"])
    assert groups == [[0, 1, 2], [3]]
    assert competition_groups(keys, trusted, labels) == [[(0, [1])], [(0, [2])]]
    assert competition_groups(keys, trusted, np.ones(4)) == [[], []]
    assert competition_groups(keys, trusted, np.zeros(4)) == [[], []]
    trusted[2] = False  # Known false detection can still enter BCE without defining an identity rival.
    assert competition_groups(keys, trusted, labels) == [[(0, [1])], []]
    assert competition_groups(keys, trusted, np.array([1, 1, 0, 0])) == [[], []]
    batches = component_batches(groups, 3, 8)
    assert batches == component_batches(groups, 3, 8)
    assert sorted(edge for batch in batches for edge in batch) == list(range(4))
    assert [0, 1, 2] in batches
    with pytest.raises(ValueError, match="complete"):
        component_batches(groups, 2, 8)
    report = competition_metrics(keys, trusted, labels, np.array([.9, .4, .5, .1]), groups, .65)
    assert report["row"]["top_1"] == 1 and report["column"]["groups"] == 0
    assert report["retained_assignment"]["correct_edges"] == 1


@pytest.mark.parametrize("mistake", ["duplicate", "stage", "wrong_frame", "split", "bad_sequence", "untrusted_positive"])
def test_component_contract_rejects_invalid_keys_and_partial_groups(mistake):
    keys, component, trusted, labels = group_fixture()
    if mistake == "duplicate":
        keys[1] = keys[0]
    elif mistake == "stage":
        keys[1, 2] = 1
    elif mistake == "wrong_frame":
        keys[1, 1] += 1
    elif mistake == "split":
        component[1] = 2
    elif mistake == "bad_sequence":
        keys[1, 0] = 1
    else:
        trusted[0] = False
    with pytest.raises(ValueError, match="competition"):
        validate_groups(keys, component, trusted, labels, ["road"])


def test_bounded_component_sampling_is_reproducible_and_counts_all_exclusions():
    assert connected_components([(1, 0), (2, 1), (1, 3), (2, 0), (3, 7)]) == [[0, 1, 2, 3], [4]]

    def run():
        reservoir = ComponentReservoir(8, 4, 19)
        for index, size in enumerate((1, 2, 5, 4, 1, 4, 3)):
            reservoir.add(size, lambda: [(index, edge) for edge in range(size)])
        return reservoir.retained(), reservoir.audit()

    retained, audit = run()
    assert (retained, audit) == run()
    assert audit["partial_components_retained"] == 0 and audit["edges_retained"] <= 8
    assert audit["oversize_components_excluded"] == 1 and audit["oversize_edges_excluded"] == 5
    assert sum(audit[k] for k in ("edges_retained", "oversize_edges_excluded", "capacity_edges_excluded")) == 20
    assert all(len({index for index, _ in component}) == 1 for component in retained)


def test_ranking_formula_and_decision_directions_on_cpu_numpy():
    # An independent scalar reference for the two genuine groups in group_fixture.
    keys, _, trusted, labels = group_fixture()
    groups = competition_groups(keys, trusted, labels)
    logits = np.array([0., 1., .5, 10000.])

    def loss(z, directions):
        means = []
        for direction in directions:
            terms = [np.logaddexp.reduce(np.r_[0., (z[neg] - z[pos] + .2)]) for pos, neg in direction]
            means.append(np.mean(terms) if terms else 0.)
        return np.mean(means)

    assert np.isfinite(loss(np.array([-10000., 10000., 5000., 0.]), groups))
    base = loss(logits, groups)
    assert loss(logits + np.array([.1, 0, 0, 0]), groups) < base
    assert loss(logits + np.array([0, .1, 0, 0]), groups) > base
    assert loss(logits + np.array([0, 0, .1, 0]), groups) > base
    assert loss(logits, [[], []]) == 0


def test_torch_rank_gradients_and_lambda_zero_if_installed():
    torch = pytest.importorskip("torch")
    from drivesense.learning.competition import ranking_loss
    from drivesense.learning.temporal import temporal_objective

    labels = torch.tensor([1., 0., 0., 0.])
    grouped = [[(0, [1])], [(0, [2])]]
    logits = torch.tensor([-1e4, 1e4, 5e3, 0.], requires_grad=True)
    rank = ranking_loss(torch, logits, grouped, .2, 1.)
    gradients = torch.autograd.grad(rank, logits)[0]
    assert rank.isfinite() and gradients[0] < 0 and torch.all(gradients[1:3] > 0) and gradients[3] == 0
    assert ranking_loss(torch, logits, [[], []], .2, 1.).item() == 0
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=logits.new_tensor(3.))
    actual = temporal_objective(torch, logits, labels, 3., grouped, 0., .2, 1.)
    assert torch.equal(actual, bce)
    assert torch.equal(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(bce, logits)[0])


def test_resume_guards_the_objective_seed_grouping_and_effective_batch():
    metadata = {"data_sha256": "x", "training_objective": "weighted-bce-v1",
                "training_protocol": {"batch_size": 128, "accumulate": 1, "seed": 19, "sampling": "components"}}
    saved = {"scaler": {}, **metadata}
    require_resume_metadata(saved, metadata, False)
    for field, value in (("batch_size", 64), ("accumulate", 2), ("seed", 7), ("sampling", "pair")):
        changed = metadata | {"training_protocol": metadata["training_protocol"] | {field: value}}
        with pytest.raises(ValueError, match="training_protocol"):
            require_resume_metadata(saved, changed, False)
    with pytest.raises(ValueError, match="training_objective"):
        require_resume_metadata(saved, metadata | {"training_objective": "rank"}, False)
    with pytest.raises(ValueError, match="precision"):
        require_resume_metadata(saved, metadata, True)


ANCHOR = np.array([1., 0., 0.])
NOVEL = np.array([.4, np.sqrt(.84), 0.])
CONFLICT = np.array([.4, 0., np.sqrt(.84)])


def observed(tracker, time, appearance, *, box=BOX):
    return tracker.update([Detection(box, .9, 2, embedding=appearance)], time, BLACK)


def test_guarded_memory_does_not_read_pending_until_different_frame_supports_it():
    tracker = AdaptiveTracker(TrackerConfig(memory_write="confirm", memory_capacity=5))
    observed(tracker, 0., ANCHOR)
    observed(tracker, .2, NOVEL)
    memory = tracker._tracks[1].memory
    assert memory.pending is not None and len(memory.items) == 1
    assert memory.compare(NOVEL, .2).similarity == pytest.approx(.70)
    assert [event["action"] for event in tracker.last_memory_events] == ["pending_staged"]
    observed(tracker, .2, NOVEL)
    assert memory.pending is not None and len(memory.items) == 1
    observed(tracker, .4, NOVEL)
    assert memory.pending is None and len(memory.items) == 2
    assert memory.compare(NOVEL, .4).similarity == pytest.approx(1.)
    assert [event["action"] for event in tracker.last_memory_events] == ["pending_committed"]
    assert tracker.memory_occupancy()["total_capacity_per_track"] == 6


@pytest.mark.parametrize("end", ["missed", "expired", "deleted", "swap", "reset", "conflict"])
def test_pending_lifecycle_is_bounded_and_clears_on_conflict_loss_and_space_change(end):
    tracker = AdaptiveTracker(TrackerConfig(memory_write="confirm", scheduler="full"))
    observed(tracker, 0., ANCHOR)
    observed(tracker, .2, NOVEL)
    memory = tracker._tracks[1].memory
    assert memory.pending is not None
    if end == "missed":
        tracker.update([], .4, BLACK)
    elif end == "expired":
        observed(tracker, .9, ANCHOR)
    elif end == "deleted":
        tracker.update([], 2., BLACK)
        assert not tracker._tracks
    elif end == "swap":
        tracker.select_appearance_space("refresh")
        assert not tracker._tracks[1].memory.items
        tracker.select_appearance_space("primary")
    elif end == "reset":
        tracker.reset()
        observed(tracker, 0., CONFLICT)
        assert len(tracker._tracks[1].memory.items) == 1
        assert tracker._tracks[1].memory.pending is None
        return
    else:
        observed(tracker, .4, CONFLICT)
    assert memory.pending is None
    assert len(memory.items) == 1
    if end in ("missed", "expired", "deleted", "conflict"):
        state = "track_deleted" if end == "deleted" else end
        assert any(event["action"] == f"pending_{state}" for event in tracker.last_memory_events)


def test_original_memory_still_commits_on_first_observation_and_cannot_overfill():
    original = AdaptiveTracker(TrackerConfig(memory_write="original", memory_capacity=2))
    guarded = AdaptiveTracker(TrackerConfig(memory_write="confirm", memory_capacity=2))
    for tracker in (original, guarded):
        observed(tracker, 0., ANCHOR)
        observed(tracker, .2, NOVEL)
    assert original._tracks[1].memory.pending is None and len(original._tracks[1].memory.items) == 2
    assert len(guarded._tracks[1].memory.items) == 1
    for time, appearance in ((.4, NOVEL), (.6, CONFLICT), (.8, CONFLICT)):
        observed(guarded, time, appearance)
        assert guarded.memory_occupancy()["formal_items"] <= 2
        assert guarded.memory_occupancy()["pending_items"] <= 1
