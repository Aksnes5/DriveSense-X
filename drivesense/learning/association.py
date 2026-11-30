"""MOT-supervised candidate mining and a lightweight association classifier."""

from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image

from ..datasets.bdd100k import TRACK_CLASSES, find_root
from ..datasets.common import atomic_file, digest_file, write_json
from ..tracking.association import ASSOCIATION_FEATURE_SCHEMA
from .appearance import load_appearance_encoder, load_checkpoint, torch_module
from .data import read_samples
from .training import run_epochs, seed_training


def build_scorer(torch, dimension, hidden):
    if hidden < 4:
        raise ValueError("Association hidden dimension must be at least four")
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(),
        nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1), nn.Flatten(0),
    )


def load_association_scorer(checkpoint, device="cpu"):
    from ..tracking import ASSOCIATION_FEATURE_NAMES

    torch = torch_module()
    state = load_checkpoint(Path(checkpoint), "association")
    names = tuple(state["features"])
    if names != tuple(ASSOCIATION_FEATURE_NAMES):
        raise ValueError(f"Association feature schema mismatch: {names}")
    device = torch.device(device)
    architecture = state.get("architecture", "mlp")
    if architecture in ("temporal-cross-attention", "temporal-transformer"):
        from .temporal import build_temporal

        if type(state["slots"]) is not int or not 1 <= state["slots"] <= 16:
            raise ValueError("Invalid temporal association memory slots")
        model = build_temporal(torch, len(names), state["embedding_dimension"], state["hidden"], state["heads"],
                               contextual=architecture == "temporal-transformer")
    elif architecture == "mlp":
        model = build_scorer(torch, len(names), state["hidden"])
    else:
        raise ValueError(f"Unknown association architecture: {architecture}")
    model.load_state_dict(state["model"])
    model.to(device).eval()

    def score(vectors, *tokens):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != len(names) or not np.isfinite(vectors).all():
            raise ValueError("Expected a finite association feature matrix using checkpoint feature order")
        with torch.inference_mode():
            inputs = (torch.from_numpy(item).to(device) for item in (vectors, *tokens))
            return model(*inputs).sigmoid().cpu().numpy()

    score.architecture = architecture
    score.feature_schema = state.get("feature_schema")
    score.temporal_slots = state.get("slots", 0)
    score.embedding_dimension = state.get("embedding_dimension")
    score.appearance_sha256 = state["appearance_sha256"]
    score.split_policy_sha256 = state.get("split_policy_sha256")
    score.training_sequences = frozenset(state.get("sequences", ()))
    score.completed_epochs = state.get("epoch", 0)
    return score


def appearance_observations(samples, frame, noise, rng):
    h, w = frame.shape[:2]
    boxes = np.asarray([sample.bbox for sample in samples], dtype=np.float32)
    if noise:
        sizes = np.tile(boxes[:, 2:] - boxes[:, :2], 2)
        boxes += sizes * rng.uniform(-noise, noise, size=boxes.shape)
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, w)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, h)
    scores = np.asarray([0.66 if sample.occluded else 0.92 for sample in samples], dtype=np.float32)
    scores += rng.uniform(-0.12, 0.06, size=len(samples))
    return boxes, scores


def jittered_frames(args, root, samples):
    from ..tracking import Detection

    rng = np.random.default_rng(args.seed)
    samples.sort(key=lambda sample: (sample.sequence, sample.frame_index))
    for (sequence, _), entries in groupby(samples, key=lambda row: (row.sequence, row.frame_index)):
        targets = list(entries)
        first = targets[0]
        frame_path = (root / first.image).resolve()
        if not frame_path.is_relative_to(root) or any(sample.image != first.image for sample in targets):
            raise ValueError(f"Inconsistent image for {first.image}")
        with Image.open(frame_path) as image:
            frame = np.asarray(image.convert("RGB"), dtype=np.uint8)
        boxes, scores = appearance_observations(targets, frame, args.observation_noise, rng)
        observations = [Detection(box, float(score), TRACK_CLASSES.index(sample.category))
                        for box, score, sample in zip(boxes, scores, targets, strict=True)]
        yield sequence, first.time_seconds, frame, observations, [sample.key for sample in targets], ["matched"] * len(targets), {}


def build_association_data(args):
    from dataclasses import replace
    from itertools import islice

    from ..datasets.partitions import load_policy, verified_membership
    from ..tracking import ASSOCIATION_FEATURE_NAMES, AdaptiveTracker, TrackerConfig
    from ..tracking.temporal import temporal_pair
    from .detector_supervision import detector_frames, update_identity_anchors

    if not 0 <= args.observation_noise <= 0.2 or args.negatives_per_positive < 1 or args.max_frames < 0:
        raise ValueError("Invalid observation noise, negative ratio or frame cap")
    if args.output.suffix != ".npz":
        raise ValueError("Association candidate output must use .npz")
    state = load_checkpoint(args.checkpoint, "appearance")
    root = find_root(args.root.resolve())
    samples = read_samples(args.index, args.split)
    sequences = {sample.sequence for sample in samples}
    appearance_train = set(state["train_sequences"])
    if args.split == "val" and sequences & appearance_train:
        raise ValueError("Sequence leakage between the appearance checkpoint and association validation")
    cache_path = getattr(args, "detection_cache", None)
    policy_path = getattr(args, "split_policy", None)
    if cache_path and (not policy_path or not getattr(args, "detector_config", None)):
        raise ValueError("Detector mining requires --split-policy and --detector-config")
    if cache_path and not (0 < args.minimum_iou <= 1 and 0 <= args.identity_margin < args.minimum_iou):
        raise ValueError("Require a positive IoU and a smaller nonnegative identity margin")
    if not cache_path and (getattr(args, "detector_config", None) or getattr(args, "cache_pin", None)):
        raise ValueError("Detector config and pin require --detection-cache")
    policy_sha = None
    if policy_path:
        policy = load_policy(policy_path)
        for split in ("train", "val"):
            verified_membership(root / "images" / "track" / split, policy, split)
        role = "train" if args.split == "train" else "development"
        if sequences - policy[role] or appearance_train - policy["train"]:
            raise ValueError("Sequence policy excludes evaluation identities from association mining and appearance training")
        policy_sha = digest_file(policy_path)["sha256"]
        sequences = policy[role]
    elif args.split == "val":
        raise ValueError("Association development mining requires --split-policy to exclude final sequences")
    encoder = load_appearance_encoder(args.checkpoint, args.device, args.precision, batch_size=args.batch_size)
    feature_names = list(ASSOCIATION_FEATURE_NAMES)
    appearance_index = feature_names.index("appearance_similarity")
    iou_index = feature_names.index("iou")
    statistics = Counter()
    result_features, result_labels = [], []
    slots = getattr(args, "temporal_slots", 0)
    limit = getattr(args, "temporal_limit", 40000)
    if slots and (not 1 <= slots <= 16 or limit < 2 or not policy_sha):
        raise ValueError("Temporal mining requires 1–16 tokens, a positive sample cap and a split policy")
    token_samples = []
    reservoir_rng = np.random.default_rng(args.seed)
    visual_pairs = 0
    observed_sequences = set()
    tracker = AdaptiveTracker(TrackerConfig(association="heuristic", scheduler="full", confirm_hits=1))
    tracker.capture_temporal = slots
    stream = detector_frames(args, root, samples, sequences) if cache_path else jittered_frames(args, root, samples)
    # A capped detector run still verifies every source/cache row. Capped bundles are rejected by training.
    if not cache_path and args.max_frames:
        stream = islice(stream, args.max_frames)
    for sequence, rows in groupby(stream, key=lambda row: row[0]):
        tracker.reset()
        previous_identities, quarantined = {}, set()
        for _, timestamp, frame, observations, identities, statuses, counts in rows:
            if args.max_frames and statistics["frames"] >= args.max_frames:
                continue
            if observations:
                embeddings = encoder(frame, np.asarray([item.bbox for item in observations], dtype=np.float32))
                observations = [replace(item, embedding=vector)
                                for item, vector in zip(observations, embeddings, strict=True)]
            tracker.update(observations, timestamp, frame=frame)
            statistics.update(counts)
            positives, negatives = [], []
            for pair in tracker.last_candidates:
                known_identity = previous_identities.get(pair.track_id)
                status = statuses[pair.detection_index]
                if known_identity is None or status in ("ignored", "uncertain"):
                    continue
                true_match = known_identity == identities[pair.detection_index]
                if pair.stage != "high":
                    continue
                if not pair.eligible and pair.reason != "cost_threshold":
                    statistics["gated_positives"] += int(true_match)
                    continue
                if true_match:
                    positives.append(pair)
                else:
                    negatives.append(pair)
            negatives.sort(key=lambda row: row.features[appearance_index] + row.features[iou_index], reverse=True)
            negatives = negatives[:max(2, len(positives) * args.negatives_per_positive)]
            if positives or negatives:
                groups = positives + negatives
                labels = [1] * len(positives) + [0] * len(negatives)
                if slots:
                    for pair, label in zip(groups, labels, strict=True):
                        token = tracker.last_temporal.get((pair.track_id, pair.detection_index))
                        if token is None:
                            continue
                        visual_pairs += 1
                        index = len(token_samples) if len(token_samples) < limit else int(reservoir_rng.integers(visual_pairs))
                        if index < limit:
                            items, embedding, historical_boxes = token
                            query, history, valid = temporal_pair(
                                items, embedding, timestamp, slots, len(embedding), historical_boxes,
                            )
                            sample = (pair.features, label, sequence, (query, history.astype(np.float16), valid))
                            if index == len(token_samples):
                                token_samples.append(sample)
                            else:
                                token_samples[index] = sample
                else:
                    result_features.append(np.asarray([pair.features for pair in groups], dtype=np.float32))
                    result_labels.append(np.asarray(labels, dtype=np.uint8))
                    observed_sequences.add(sequence)
            update_identity_anchors(previous_identities, quarantined, tracker.last_assignments, identities, statuses, statistics)
            statistics.update({"frames": 1, "positive_pairs": len(positives), "negative_pairs": len(negatives)})
    extra = {}
    if token_samples:
        vectors, labels, retained, tokens = zip(*token_samples)
        if set(labels) != {0, 1}:
            raise ValueError("The temporal reservoir needs both positive and negative identity labels")
        result_features = [np.asarray(vectors, dtype=np.float32)]
        result_labels = [np.asarray(labels, dtype=np.uint8)]
        observed_sequences = set(retained)
        queries, history, valid = zip(*tokens)
        extra = {"query": np.stack(queries), "history": np.stack(history), "valid": np.stack(valid)}
        statistics.update({"temporal_candidates": visual_pairs, "temporal_retained": len(tokens)})
    if not result_features or statistics["positive_pairs"] == 0 or statistics["negative_pairs"] == 0:
        raise ValueError(f"Need both positive and negative admissible pairs: {dict(statistics)}")
    metadata = {
        "split": args.split, "features": feature_names, "sequences": sorted(observed_sequences),
        "feature_schema": ASSOCIATION_FEATURE_SCHEMA,
        "appearance_sha256": digest_file(args.checkpoint)["sha256"],
        "index_sha256": digest_file(args.index)["sha256"],
        "seed": args.seed, "observation_source": "yolo-cache" if cache_path else "jittered-ground-truth",
        "observation_noise": None if cache_path else args.observation_noise,
        "split_policy_sha256": policy_sha, "capped": bool(args.max_frames),
        "detection_cache_sha256": digest_file(cache_path)["sha256"] if cache_path else None,
        "minimum_iou": args.minimum_iou if cache_path else None,
        "identity_margin": args.identity_margin if cache_path else None,
        **statistics,
    }
    with atomic_file(args.output, binary=True) as handle:
        np.savez_compressed(
            handle, x=np.concatenate(result_features), y=np.concatenate(result_labels),
            split=np.asarray(args.split), features=np.asarray(feature_names), sequences=np.asarray(sorted(observed_sequences)),
            feature_schema=np.asarray(ASSOCIATION_FEATURE_SCHEMA),
            appearance_sha256=np.asarray(metadata["appearance_sha256"]), index_sha256=np.asarray(metadata["index_sha256"]),
            split_policy_sha256=np.asarray(policy_sha or ""), capped=np.asarray(bool(args.max_frames)),
            observation_source=np.asarray(metadata["observation_source"]),
            detection_cache_sha256=np.asarray(metadata["detection_cache_sha256"] or ""),
            **extra,
        )
    write_json(args.output.with_suffix(".manifest.json"), metadata)
    return metadata


def read_candidate_data(path, split):
    from ..tracking import ASSOCIATION_FEATURE_NAMES

    with np.load(path, allow_pickle=False) as bundle:
        features = bundle["features"].tolist()
        x, y = bundle["x"], bundle["y"]
        if bundle["split"].item() != split:
            raise ValueError(f"Expected association {split} data")
        if "capped" in bundle and bundle["capped"].item():
            raise ValueError("A capped smoke-test bundle cannot train or evaluate an association model")
        if (
            features != list(ASSOCIATION_FEATURE_NAMES) or x.ndim != 2 or x.shape[1] != len(features)
            or y.shape != (len(x),) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
            or set(np.unique(y).tolist()) != {0, 1}
        ):
            raise ValueError("Invalid association feature schema, normalized values or binary labels")
        metadata = {
            "features": features, "sequences": bundle["sequences"].tolist(),
            "appearance_sha256": bundle["appearance_sha256"].item(),
            "index_sha256": bundle["index_sha256"].item(),
            **{key: bundle[key].item() or None for key in (
                "split_policy_sha256", "observation_source", "detection_cache_sha256", "feature_schema",
            ) if key in bundle},
        }
    return x.astype(np.float32, copy=False), y.astype(np.float32), metadata


def train_association(args):
    if args.batch_size < 2 or args.ranking_weight < 0:
        raise ValueError("Use batch size >=2 and a non-negative ranking weight")
    torch = seed_training(args.seed, args.deterministic)
    vectors, labels, metadata = read_candidate_data(args.input, "train")
    model = build_scorer(torch, len(metadata["features"]), args.hidden)
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(vectors), torch.from_numpy(labels))
    positive_weight = (len(labels) - labels.sum()) / labels.sum()

    def batches(epoch, device):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        return torch.utils.data.DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True, generator=generator, pin_memory=device.type == "cuda",
        )

    def objective(net, batch, device):
        x, targets = (value.to(device, non_blocking=True) for value in batch)
        logits = net(x).float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=logits.new_tensor(float(positive_weight)),
        )
        positive, negative = logits[targets == 1], logits[targets == 0]
        if len(positive) and len(negative):
            bce = bce + args.ranking_weight * (1.0 + negative.max() - positive.min()).clamp_min(0)
        return bce

    return run_epochs(torch, model, args, {
        "kind": "association", "schema_version": 1, "hidden": args.hidden,
        "data_sha256": digest_file(args.input)["sha256"], **metadata,
        "training_protocol": {
            "seed": args.seed, "ranking_weight": args.ranking_weight,
            "lr": args.lr, "deterministic": args.deterministic,
        },
    }, batches, objective)


def association_metrics(labels, probabilities) -> dict:
    if set(np.unique(labels).tolist()) != {0, 1} or labels.shape != probabilities.shape:
        raise ValueError("Association evaluation requires a score per label and both classes")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Association probabilities must be finite in [0,1]")
    order = np.argsort(-probabilities, kind="stable")
    sorted_probabilities = probabilities[order]
    boundaries = np.flatnonzero(np.r_[sorted_probabilities[1:] != sorted_probabilities[:-1], True])
    true_positives = np.cumsum(labels[order])[boundaries]
    false_positives = boundaries + 1 - true_positives
    positives = int(true_positives[-1])
    negatives = len(labels) - positives
    recall = true_positives / positives
    precision = true_positives / (boundaries + 1)
    fpr = np.r_[0, false_positives / negatives]
    tpr = np.r_[0, recall]
    predicted = probabilities >= 0.5
    tp = int(np.sum(predicted & (labels == 1)))
    fp = int(predicted.sum()) - tp
    fn = positives - tp
    return {
        "roc_auc": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5)),
        "average_precision": float(np.sum(np.diff(np.r_[0, recall]) * precision)),
        "f1_at_0_5": 2 * tp / max(1, 2 * tp + fp + fn),
        "brier": float(np.mean((probabilities - labels) ** 2)),
        "positive_pairs": positives, "negative_pairs": negatives,
    }


def evaluate_association(args):
    if args.batch_size < 1:
        raise ValueError("Use a positive evaluation batch size")
    state = load_checkpoint(args.checkpoint, "association")
    if state.get("slots"):
        from .temporal import dataset

        arrays, metadata = dataset(args.input, "val")
        *inputs, y = arrays
        if (inputs[1].shape[-1], inputs[2].shape[1]) != (state["embedding_dimension"], state["slots"]):
            raise ValueError("Temporal validation dimensions differ from the checkpoint")
    else:
        x, y, metadata = read_candidate_data(args.input, "val")
        inputs = [x]
    if set(metadata["sequences"]) & set(state["sequences"]):
        raise ValueError("Sequence leakage between association training and validation")
    if metadata.get("feature_schema") != state.get("feature_schema"):
        raise ValueError("Association validation candidates use a different feature schema")
    if metadata["appearance_sha256"] != state["appearance_sha256"]:
        raise ValueError("Association evaluation requires the appearance checkpoint used in training")
    if not metadata.get("split_policy_sha256") or metadata["split_policy_sha256"] != state.get("split_policy_sha256"):
        raise ValueError("Association validation requires the same sealed train/development/final policy as training")
    scorer = load_association_scorer(args.checkpoint, args.device)
    predictions = [scorer(*(array[start:start + args.batch_size] for array in inputs))
                   for start in range(0, len(y), args.batch_size)]
    metrics = association_metrics(y, np.concatenate(predictions))
    metrics.update({"model_sha256": digest_file(args.checkpoint)["sha256"], "data_sha256": digest_file(args.input)["sha256"]})
    write_json(args.output, metrics)
    return metrics
