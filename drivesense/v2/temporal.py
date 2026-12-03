"""Missing-aware Cross-Attention and sequence-scoped temporal replay supervision."""

from collections import defaultdict
from math import isfinite
from pathlib import Path
import json

import numpy as np

from ..datasets.common import atomic_file, digest_file, json_line
from ..datasets.partitions import load_policy
from ..learning.competition import component_batches, competition_groups, ranking_loss, validate_groups
from ..learning.contract import sha256_string
from ..tracking.association import ASSOCIATION_FEATURE_NAMES, ASSOCIATION_FEATURE_SCHEMA
from ..tracking.temporal import TOKEN_FIELDS, TOKEN_METADATA, temporal_pair


TEMPORAL_PROTOCOL = "drivesense-v2-missing-temporal-v1"
WINDOW_TARGET = "raw-annotation-visible-within-full-native-window-v1"
MISSING_REASONS = ("present", "not-requested", "budget", "unavailable", "invalid", "cache-miss")
RELATION_FEATURES = (
    "neighbor_dx", "neighbor_dy", "nearest_distance", "mean_neighbor_log_area", "target_covered_ioa",
    "neighbor_covered_ioa", "same_class_neighbor_fraction", "neighbor_fraction", "nearby_track_fraction",
    "mean_nearby_track_vx", "mean_nearby_track_vy", "mean_track_observation_age", "same_class_track_fraction",
    "target_relative_vx", "target_relative_vy", "target_history_gap",
)


def pack_pair(items, embedding, timestamp, slots, dimension, observed=(), *,
              missing_reason="not-requested", max_age=4.):
    """Current appearance and past formal memory have independent masks."""
    if (
        not isfinite(timestamp) or not isfinite(max_age) or max_age <= 0
        or type(slots) is not int or not 1 <= slots <= 16
        or type(dimension) is not int or dimension < 1
        or missing_reason not in MISSING_REASONS
    ):
        raise ValueError("Invalid temporal dimensions, timestamp or missing reason")
    if embedding is None and missing_reason == "present":
        raise ValueError("A present current query requires a current embedding")
    history = [item for item in items if 0 <= timestamp - item.timestamp <= max_age]
    observed = tuple(sorted(((time, box) for time, box in observed if time <= timestamp), key=lambda row: row[0]))
    # The original tokenizer expects a query to enter its history branch. Supply
    # local scratch storage there, then expose actual query presence separately.
    scratch = np.zeros(dimension, dtype=np.float32) if embedding is None else np.asarray(embedding, dtype=np.float32)
    if scratch.shape != (dimension,) or not np.isfinite(scratch).all() or (embedding is not None and not scratch.any()):
        raise ValueError("Current appearance has the wrong shape or is not a finite nonzero vector")
    if any(np.asarray(item.embedding).shape != (dimension,) for item in history):
        raise ValueError("Historical and current appearance spaces differ")
    query, tokens, valid = temporal_pair(history, scratch, timestamp, slots, dimension, observed)
    if not np.isfinite(tokens).all():
        raise ValueError("Nonfinite historical appearance")
    present = embedding is not None
    return query, tokens, valid, np.bool_(present), np.int64(MISSING_REASONS.index("present" if present else missing_reason))


def _box_rows(boxes):
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    sizes = array[:, 2:] - array[:, :2]
    return array, array[:, :2] + .5 * sizes, sizes


def _velocities(tracks, timestamp, scale):
    result = []
    for track in tracks:
        observations = sorted(((time, box) for time, box in track.history if time <= timestamp),
                              key=lambda row: row[0])
        velocity, age = np.zeros(2), 5.
        if observations:
            now, box = observations[-1]
            age = min(5., timestamp - now)
            earlier = [(time, box) for time, box in observations if time < now]
            if earlier:
                previous, prior = earlier[-1]
                _, centers, _ = _box_rows((prior, box))
                velocity = np.clip((centers[1] - centers[0]) / scale / max(.01, now - previous), -5., 5.)
        result.append((velocity, age))
    return result


def relation_features(detections, index, tracks=(), *, timestamp, max_neighbors=4, target_track=None):
    """Bounded image-plane relations, using geometry rather than physical occlusion claims."""
    if not isfinite(timestamp) or type(max_neighbors) is not int or not 1 <= max_neighbors <= 16:
        raise ValueError("Relation extraction requires a finite timestamp and bounded top-k")
    target = detections[index]
    bbox, centers, sizes = _box_rows([detection.bbox for detection in detections])
    scale = np.maximum(sizes[index], 2.)
    delta = (centers - centers[index]) / scale
    distance = np.linalg.norm(delta, axis=1)
    neighbors = [i for i in sorted(range(len(detections)), key=lambda i: (distance[i], i))
                 if i != index and distance[i] <= 4.][:max_neighbors]
    features = np.zeros(len(RELATION_FEATURES), dtype=np.float32)
    if neighbors:
        neighbor_bboxes = bbox[neighbors]
        intersection = np.maximum(0., np.minimum(bbox[index, 2:], neighbor_bboxes[:, 2:])
                                  - np.maximum(bbox[index, :2], neighbor_bboxes[:, :2])).prod(axis=1)
        area = sizes.prod(axis=1)
        features[:8] = (
            *np.clip(delta[neighbors].mean(axis=0), -4., 4.), min(distance[neighbors]),
            np.clip(np.log(area[neighbors] / area[index]).mean(), -4., 4.),
            (intersection / area[index]).max(), (intersection / area[neighbors]).max(),
            np.mean([detections[i].class_id == target.class_id for i in neighbors]),
            len(neighbors) / max_neighbors,
        )
    tracks = [track for track in tracks if target_track is None or track.track_id != target_track.track_id]
    if tracks:
        _, track_centers, _ = _box_rows([track.bbox for track in tracks])
        distances = np.linalg.norm((track_centers - centers[index]) / scale, axis=1)
        related = [tracks[i] for i in sorted(range(len(tracks)), key=lambda i: (distances[i], tracks[i].track_id))
                   if distances[i] <= 4.][:max_neighbors]
    else:
        related = []
    neighbor_velocity = np.zeros(2)
    if related:
        states = _velocities(related, timestamp, scale)
        neighbor_velocity = np.mean([velocity for velocity, _ in states], axis=0)
        features[8:13] = (
            len(related) / max_neighbors, *neighbor_velocity, np.mean([age for _, age in states]),
            np.mean([track.class_id == target.class_id for track in related]),
        )
    if target_track is not None:
        (velocity, age), = _velocities([target_track], timestamp, scale)
        features[13:] = (*np.clip(velocity - neighbor_velocity, -5., 5.), age)
    return features


def window_outcome(future_annotations, *, horizon=2, trusted_identity=True):
    """Any raw-annotation visible frame in a complete uncensored native window.

    A resolved occluded annotation is a known negative for a frame. Unlabeled,
    out-of-view and sequence-end frames are censored rather than negative.
    """
    if type(horizon) is not int or not 1 <= horizon <= 5:
        raise ValueError("Visibility horizon must be 1–5 native annotation frames")
    allowed = {"visible", "occluded", "unknown", "out-of-view", "sequence-end"}
    values = tuple(future_annotations)[:horizon]
    if any(value not in allowed for value in values):
        raise ValueError("Unknown annotation outcome in window")
    if not trusted_identity or len(values) != horizon or any(value not in {"visible", "occluded"} for value in values):
        return -1
    return int("visible" in values)


def build_missing_temporal(torch, geometry, dimension, hidden, heads, *, mask_mode="independent",
                           local_relations=False):
    """The null key is always valid, including pairs without stored appearances."""
    if (
        min(geometry, dimension, heads) < 1 or hidden < 4 or hidden % heads
        or mask_mode not in ("legacy", "independent") or type(local_relations) is not bool
    ):
        raise ValueError("Invalid missing-aware temporal architecture")
    nn = torch.nn
    relation_width = len(RELATION_FEATURES) if local_relations else 0
    # Keep the distribution-only ablation aligned with the legacy scorer: its
    # zero-filled current vector is the only signal indicating query absence.
    reason_width = 0 if mask_mode == "legacy" else len(MISSING_REASONS)
    context_width = geometry + relation_width

    class MissingTemporal(nn.Module):
        def __init__(self):
            super().__init__()
            self.query = nn.Linear(dimension + context_width + reason_width, hidden)
            self.token = nn.Linear(dimension + TOKEN_METADATA, hidden)
            self.null = nn.Parameter(torch.zeros(1, 1, hidden))
            self.attention = nn.MultiheadAttention(hidden, heads, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(2 * hidden + context_width),
                                      nn.Linear(2 * hidden + context_width, hidden), nn.GELU())
            self.identity = nn.Linear(hidden, 1)
            self.window = nn.Linear(hidden, 1)

        def forward(self, vectors, query, history, valid, present, reason, relations, *, embedding=False):
            context = torch.cat((vectors, relations), dim=-1) if local_relations else vectors
            inputs = (query * present[:, None], context)
            if reason_width:
                indicators = torch.nn.functional.one_hot(reason, reason_width).to(query.dtype)
                inputs += (indicators,)
            q = self.query(torch.cat(inputs, dim=-1)).unsqueeze(1)
            if mask_mode == "legacy":
                valid = valid & present[:, None]
            memory = torch.cat((self.null.expand(len(query), -1, -1),
                                self.token(history.masked_fill(~valid[:, :, None], 0.))), dim=1)
            validity = torch.cat((torch.ones_like(present[:, None]), valid), dim=1)
            attended, _ = self.attention(q, memory, memory, key_padding_mask=~validity, need_weights=False)
            hidden_state = self.head(torch.cat((q[:, 0], attended[:, 0], context), dim=-1))
            logits = self.identity(hidden_state).squeeze(-1)
            return (logits, hidden_state) if embedding else logits

    return MissingTemporal()


def _window_groups(keys, outcomes):
    members = defaultdict(list)
    for i, row in enumerate(keys):
        members[tuple(row[:4].tolist())].append(i)
    groups = []
    for indices in members.values():
        observed = set(outcomes[indices].tolist())
        if len(observed) != 1:
            raise ValueError("Conflicting visibility targets for one track-frame")
        target, = observed
        if target in (0, 1):
            groups.append((indices, target))
    return groups


def visibility_loss(torch, model, states, groups):
    """Use each uncensored track-frame once, after pooling evidence across its edges."""
    if not groups:
        return states.float().sum() * 0.
    representations = torch.stack([states[indices].mean(0) for indices, _ in groups])
    logits = model.window(representations).squeeze(-1).float()
    targets = logits.new_tensor([target for _, target in groups])
    return torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)


_REPLAY_ARRAYS = (
    "vectors", "query", "history", "valid", "present", "reason", "relations",
    "labels", "group_keys", "rank_trusted", "component", "window_labels",
)


def save_temporal_replay(path, arrays, manifest):
    """Store deterministic, non-pickle tensors mined from actual scheduling decisions."""
    if set(arrays) != set(_REPLAY_ARRAYS):
        raise ValueError(f"Temporal replay arrays must be {_REPLAY_ARRAYS}")
    if manifest.get("protocol") != TEMPORAL_PROTOCOL or manifest.get("window_target") != WINDOW_TARGET:
        raise ValueError("Wrong temporal replay or visibility protocol")
    with atomic_file(Path(path), binary=True) as handle:
        np.savez_compressed(handle, **arrays, metadata=np.array(json_line(manifest)))


def _temporal_inputs(arrays, slots, dimension):
    vectors, query, history, valid, present, reason, relations = arrays
    n = len(vectors)
    if (
        vectors.shape != (n, len(ASSOCIATION_FEATURE_NAMES)) or query.shape != (n, dimension)
        or history.shape != (n, slots, dimension + TOKEN_METADATA)
        or valid.shape != (n, slots) or valid.dtype != np.bool_
        or present.shape != (n,) or present.dtype != np.bool_
        or reason.shape != (n,) or reason.dtype.kind not in "iu"
        or np.any(reason < 0) or np.any(reason >= len(MISSING_REASONS))
        or not np.array_equal(present, reason == 0)
        or np.any(query[~present]) or np.any(~np.any(query[present], axis=1))
        or relations.shape != (n, len(RELATION_FEATURES))
        or not all(np.isfinite(array).all() for array in (vectors, query, history, relations))
    ):
        raise ValueError("Invalid causal temporal replay tensors")
    return (vectors.astype(np.float32), query.astype(np.float32), history.astype(np.float32),
            valid, present, reason.astype(np.int64), relations.astype(np.float32))


def read_temporal_replay(path, policy_path, *, role="train"):
    if role not in ("train", "development"):
        raise ValueError("Temporal training artifacts may only use train or development roles")
    with np.load(path, allow_pickle=False) as bundle:
        manifest = json.loads(bundle["metadata"].item())
        arrays = [bundle[key] for key in _REPLAY_ARRAYS]
    policy = load_policy(Path(policy_path))
    digest = digest_file(Path(policy_path))["sha256"]
    sequences = manifest.get("sequences")
    contract = manifest.get("input_contract")
    if (
        manifest.get("protocol") != TEMPORAL_PROTOCOL or manifest.get("window_target") != WINDOW_TARGET
        or manifest.get("role") != role or manifest.get("split_policy_sha256") != digest
        or not isinstance(contract, dict) or not contract
        or not isinstance(sequences, list) or not sequences or len(set(sequences)) != len(sequences)
        or set(sequences) - policy[role]
        or manifest.get("observation_policy") not in ("full", "selective")
        or not all(sha256_string(manifest.get(key)) for key in ("appearance_sha256", "detection_cache_sha256"))
        or type(manifest.get("window_horizon")) is not int or not 1 <= manifest["window_horizon"] <= 5
    ):
        raise ValueError("Temporal replay contract, provenance, source policy or split differs")
    labels, keys, trusted, components, outcomes = arrays[7:]
    slots, dimension = manifest.get("slots"), manifest.get("embedding_dimension")
    if (
        type(slots) is not int or not 1 <= slots <= 16 or type(dimension) is not int or dimension < 1
        or labels.ndim != 1 or not len(labels) or not np.isin(labels, (0, 1)).all()
        or outcomes.shape != labels.shape or not np.isin(outcomes, (-1, 0, 1)).all()
        or len(arrays[0]) != len(labels)
    ):
        raise ValueError("Invalid temporal replay feature or target shape")
    grouping = validate_groups(keys, components, trusted, labels, sequences)
    _window_groups(keys, outcomes)
    model_inputs = _temporal_inputs(arrays[:7], slots, dimension)
    return model_inputs, labels.astype(np.float32), (keys, trusted, grouping, outcomes), manifest


def train_missing_temporal(args):
    """Train or resume the selected missingness, relationship and visibility ablation."""
    from ..learning.training import run_epochs, seed_training

    if not (
        all(map(isfinite, (args.ranking_weight, args.window_weight, args.ranking_margin, args.ranking_temperature)))
        and min(args.ranking_weight, args.window_weight, args.ranking_margin) >= 0 and args.ranking_temperature > 0
    ):
        raise ValueError("Invalid temporal objective weights, margin or temperature")
    inputs, labels, (keys, trusted, components, outcomes), manifest = read_temporal_replay(args.input, args.policy)
    component_batches(components, args.batch_size, args.seed)
    if not (np.any(labels == 0) and np.any(labels == 1)):
        raise ValueError("Identity training requires trusted positives and negatives")
    if args.ranking_weight and not any(competition_groups(keys, trusted, labels)):
        raise ValueError("Ranking requires at least one complete competition group")
    if args.window_weight and set(outcomes) & {0, 1} != {0, 1}:
        raise ValueError("Visibility learning requires a positive and a negative uncensored track-frame")
    torch = seed_training(args.seed, args.deterministic)
    slots, dimension = manifest["slots"], manifest["embedding_dimension"]
    positives = int(np.count_nonzero(labels == 1))
    negatives = int(np.count_nonzero(labels == 0))
    positive_weight = float(negatives / positives)
    data_sha = digest_file(Path(args.input))["sha256"]
    has_aux = bool(args.ranking_weight or args.window_weight)
    state = {
        "kind": "v2-temporal", "schema_version": 1, "protocol": TEMPORAL_PROTOCOL,
        "training_objective": "weighted-bce-d1-window-v1",
        "input_contract": manifest["input_contract"], "data_sha256": data_sha,
        "appearance_sha256": manifest["appearance_sha256"], "split_policy_sha256": manifest["split_policy_sha256"],
        "training_sequences": manifest["sequences"], "window_target": WINDOW_TARGET,
        "window_horizon": manifest["window_horizon"], "observation_policy": manifest["observation_policy"],
        "detection_cache_sha256": manifest["detection_cache_sha256"],
        "features": list(ASSOCIATION_FEATURE_NAMES), "feature_schema": ASSOCIATION_FEATURE_SCHEMA,
        "token_fields": list(TOKEN_FIELDS), "relation_fields": list(RELATION_FEATURES),
        "missing_reasons": list(MISSING_REASONS), "slots": slots, "embedding_dimension": dimension,
        "hidden": args.hidden, "heads": args.heads, "mask_mode": args.mask_mode, "local_relations": args.local_relations,
        "calibration_metadata": {
            "positive_weight": positive_weight,
            "positive_pairs": positives,
            "negative_pairs": negatives,
            "training_objective": "weighted-bce-d1-window-v1",
            "training_data_sha256": data_sha,
            "has_auxiliary_losses": has_aux,
            "exact_posterior_guarantee": not has_aux,
            "source": "checkpoint_metadata",
        },
        "training_protocol": {
            "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size, "accumulate": args.accumulate,
            "deterministic": args.deterministic, "rank_weight": args.ranking_weight, "window_weight": args.window_weight,
            "rank_margin": args.ranking_margin, "rank_temperature": args.ranking_temperature,
        },
    }
    model = build_missing_temporal(torch, len(ASSOCIATION_FEATURE_NAMES), dimension, args.hidden, args.heads,
                                   mask_mode=args.mask_mode, local_relations=args.local_relations)
    tensors = torch.utils.data.TensorDataset(torch.arange(len(keys)), *(torch.from_numpy(array) for array in (*inputs, labels)))

    def batches(epoch, device):
        return torch.utils.data.DataLoader(
            tensors, batch_sampler=component_batches(components, args.batch_size, args.seed + epoch),
            pin_memory=device.type == "cuda")

    def objective(net, batch, device):
        indices = batch[0].numpy()
        *model_inputs, target = (item.to(device, non_blocking=True) for item in batch[1:])
        logits, hidden_states = net(*model_inputs, embedding=True)
        logits = logits.float()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target,
                                                                    pos_weight=logits.new_tensor(positive_weight))
        if args.ranking_weight:
            groups = competition_groups(keys[indices], trusted[indices], labels[indices])
            loss = loss + args.ranking_weight * ranking_loss(
                torch, logits, groups, args.ranking_margin, args.ranking_temperature)
        if args.window_weight:
            loss = loss + args.window_weight * visibility_loss(
                torch, net, hidden_states, _window_groups(keys[indices], outcomes[indices]))
        return loss

    return run_epochs(torch, model, args, state, batches, objective)


def load_temporal_scorer(
    path, *, expected_contract, device="cpu",
    calibration_mode: str = "legacy_raw", calibration_sidecar: str | Path | None = None,
):
    from ..learning.appearance import load_checkpoint, torch_module
    from ..learning.calibration import resolve_calibration_spec

    checkpoint_path = Path(path)
    state = load_checkpoint(checkpoint_path, "v2-temporal")
    if (
        not isinstance(expected_contract, dict) or not expected_contract
        or state.get("input_contract") != expected_contract or state.get("protocol") != TEMPORAL_PROTOCOL
        or state.get("features") != list(ASSOCIATION_FEATURE_NAMES) or state.get("feature_schema") != ASSOCIATION_FEATURE_SCHEMA
        or state.get("token_fields") != list(TOKEN_FIELDS) or state.get("relation_fields") != list(RELATION_FEATURES)
        or state.get("missing_reasons") != list(MISSING_REASONS) or state.get("window_target") != WINDOW_TARGET
        or type(state.get("epoch")) is not int or state["epoch"] < 1
        or type(state.get("slots")) is not int or not 1 <= state["slots"] <= 16
        or not all(sha256_string(state.get(key)) for key in ("appearance_sha256", "split_policy_sha256",
                                                            "data_sha256", "detection_cache_sha256"))
        or not isinstance(state.get("training_sequences"), list) or not state["training_sequences"]
        or any(not isinstance(sequence, str) or not sequence for sequence in state["training_sequences"])
        or len(set(state["training_sequences"])) != len(state["training_sequences"])
    ):
        raise ValueError("Missing-aware temporal checkpoint has an incompatible protocol, contract or provenance")
    checkpoint_sha = digest_file(checkpoint_path)["sha256"]
    calibration = resolve_calibration_spec(
        mode=calibration_mode,
        checkpoint_path=checkpoint_path,
        checkpoint_state=state,
        sidecar_path=Path(calibration_sidecar) if calibration_sidecar else None,
        checkpoint_sha256=checkpoint_sha,
    )
    torch = torch_module()
    device = torch.device(device)
    dimension, slots = state["embedding_dimension"], state["slots"]
    model = build_missing_temporal(torch, len(ASSOCIATION_FEATURE_NAMES), dimension, state["hidden"], state["heads"],
                                   mask_mode=state["mask_mode"], local_relations=state["local_relations"])
    model.load_state_dict(state["model"])
    model.to(device).eval()

    def forward(inputs, *, include_window=False):
        arrays = _temporal_inputs(tuple(map(np.asarray, inputs)), slots, dimension)
        if not len(arrays[0]):
            empty = np.empty(0, dtype=np.float32)
            return empty, empty if include_window else None
        with torch.inference_mode():
            tensors = [torch.from_numpy(item).to(device) for item in arrays]
            window_logits = None
            if include_window:
                logits, states = model(*tensors, embedding=True)
                # The window head is affine, so averaging these logits produces the
                # same track-frame logit as applying it after mean state pooling.
                window_logits = model.window(states).squeeze(-1).float().cpu().numpy()
            else:
                logits = model(*tensors)
            probs = calibration.transform_probabilities_from_logits(logits.float().cpu().numpy())
            return probs, window_logits

    def score(vectors, query, history, valid, present, reason, relations):
        return forward((vectors, query, history, valid, present, reason, relations))[0]

    for key in ("input_contract", "appearance_sha256", "split_policy_sha256", "training_objective", "feature_schema",
                "observation_policy", "mask_mode", "local_relations"):
        setattr(score, key, state[key])
    score.temporal_slots = slots
    score.embedding_dimension = dimension
    score.completed_epochs = state["epoch"]
    score.training_sequences = frozenset(state["training_sequences"])
    score.architecture = "v2-missing-cross-attention"
    score.checkpoint_sha256 = checkpoint_sha
    score.audit_batch = forward
    score.training_data_sha256 = state["data_sha256"]
    score.training_cache_sha256 = state["detection_cache_sha256"]
    score.window_horizon = state.get("window_horizon")
    score.window_weight = state.get("training_protocol", {}).get("window_weight")
    score.calibration_spec = calibration
    score.calibration_mode = calibration.mode
    score._calibration_applied = True
    return score
