"""MOT-supervised candidate mining and a lightweight association classifier."""

from collections import Counter
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..datasets.bdd100k import TRACK_CLASSES, find_root
from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..tracking.association import ASSOCIATION_FEATURE_SCHEMA
from .appearance import load_appearance_encoder, load_checkpoint, torch_module
from .data import read_samples
from .training import run_epochs, seed_training
from .contract import require_same_inputs, sha256_string, validate_checkpoint_contract, validate_contract


def build_scorer(torch, dimension, hidden):
    if hidden < 4:
        raise ValueError("Association hidden dimension must be at least four")
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(),
        nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1), nn.Flatten(0),
    )


def load_association_scorer(
    checkpoint, device="cpu", *, allow_legacy=False,
    calibration_mode: str = "legacy_raw", calibration_sidecar: str | Path | None = None,
):
    from ..tracking import ASSOCIATION_FEATURE_NAMES
    from .calibration import resolve_calibration_spec

    torch = torch_module()
    checkpoint_path = Path(checkpoint)
    state = load_checkpoint(checkpoint_path, "association")
    if state.get("input_contract") or not allow_legacy:
        validate_checkpoint_contract(state)
    names = tuple(state["features"])
    if names != tuple(ASSOCIATION_FEATURE_NAMES):
        raise ValueError(f"Association feature schema mismatch: {names}")
    calibration = resolve_calibration_spec(
        mode=calibration_mode,
        checkpoint_path=checkpoint_path,
        checkpoint_state=state,
        sidecar_path=Path(calibration_sidecar) if calibration_sidecar else None,
    )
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
            logits = model(*inputs).float().cpu().numpy()
            return calibration.transform_probabilities_from_logits(logits)

    score.architecture = architecture
    score.feature_schema = state.get("feature_schema")
    score.temporal_slots = state.get("slots", 0)
    score.embedding_dimension = state.get("embedding_dimension")
    score.appearance_sha256 = state["appearance_sha256"]
    score.split_policy_sha256 = state.get("split_policy_sha256")
    score.training_sequences = frozenset(state.get("sequences", ()))
    score.completed_epochs = state.get("epoch", 0)
    score.input_contract = state.get("input_contract")
    score.training_objective = state.get("training_objective")
    score.calibration_spec = calibration
    score.calibration_mode = calibration.mode
    score._calibration_applied = True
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
        yield (sequence, first.frame_index, first.time_seconds, frame, observations,
               [sample.key for sample in targets], ["matched"] * len(targets), {})


def build_association_data(args):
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
    from contextlib import ExitStack, closing
    from types import SimpleNamespace

    from ..core import ExperimentConfig, load_config
    from ..runtime import CacheReader, PhaseMotion
    from ..tracking.temporal import TOKEN_FIELDS
    from .competition import GROUP_FORMAT, ComponentReservoir, connected_components
    from .contract import CONTRACT_VERSION, detector_signature, operational_contract, validate_contract

    cfg = load_config(args.detector_config.resolve()) if cache_path else ExperimentConfig(precision=args.precision)
    if cache_path and (cfg.tracker_kind != "adaptive" or cfg.frame_stride != 1 or cfg.perturbation
                       or cfg.fps not in (5, None) or cfg.precision != args.precision
                       or cfg.routing or cfg.replay_fps or cfg.latency_budget_ms or cfg.gpu_memory_budget_mb
                       or cfg.refresh_interval or cfg.refresh_encoder_checkpoint
                       or cfg.detector.kind not in ("yolo", "rfdetr") or cfg.detector.strong_weights
                       or cfg.detector.adaptive_resolution):
        raise ValueError("Association mining needs fixed YOLO or RF-DETR, native MOT timing and matching precision")
    appearance_sha = digest_file(args.checkpoint)["sha256"]
    if cfg.encoder_checkpoint and digest_file(cfg.encoder_checkpoint)["sha256"] != appearance_sha:
        raise ValueError("Mining checkpoint differs from the configured appearance encoder")
    tracker_settings = cfg.tracker | {"association": "heuristic", "scheduler": "full",
                                      "max_features": None, "record_candidates": True}
    tracker = AdaptiveTracker(TrackerConfig(**tracker_settings))
    requested_batch = getattr(args, "batch_size", None)
    if cache_path and requested_batch is not None and requested_batch != tracker.config.feature_batch_size:
        raise ValueError("Mining crop batch size must match tracker.feature_batch_size in the detector config")
    feature_names = list(ASSOCIATION_FEATURE_NAMES)
    appearance_index = feature_names.index("appearance_similarity")
    iou_index = feature_names.index("iou")
    statistics = Counter()
    result_features, result_labels = [], []
    slots = getattr(args, "temporal_slots", 0)
    limit = getattr(args, "temporal_limit", 40000)
    component_limit = getattr(args, "component_edge_limit", 128)
    if slots and (not 1 <= slots <= 16 or limit < 2 or not policy_sha or not cache_path):
        raise ValueError("Grouped temporal mining requires 1–16 tokens, capacity, real detector cache and split policy")
    reservoir = ComponentReservoir(limit, component_limit, args.seed) if slots else None
    tracker.capture_temporal = slots
    observed_sequences = set()
    source_name = f"{cfg.detector.kind}-cache" if cache_path else "jittered-ground-truth"
    contract = {
        "version": CONTRACT_VERSION, "feature_schema": ASSOCIATION_FEATURE_SCHEMA, "features": feature_names,
        "token_fields": list(TOKEN_FIELDS), "slots": slots,
        "mining": {
            "source": source_name, "tracker_policy": "heuristic-full-v1",
            "minimum_iou": args.minimum_iou if cache_path else None,
            "identity_margin": args.identity_margin if cache_path else None,
            "sampling": GROUP_FORMAT if slots else "frame-hard-negatives-v1",
            "component_edge_limit": reservoir.edge_limit if reservoir else None,
            "edge_capacity": limit if slots else None, "seed": args.seed,
            "negatives_per_positive": None if slots else args.negatives_per_positive,
        },
    }
    with ExitStack() as resources:
        detector = None
        if cache_path:
            source = SimpleNamespace(source=str(root / "images" / "track" / args.split), source_kind="mot")
            cache = resources.enter_context(closing(CacheReader(cache_path, cfg, source, getattr(args, "cache_pin", None))))
            detector = detector_signature(cache.contract, cache.models)
            stream = resources.enter_context(closing(detector_frames(args, root, samples, sequences, cache, cfg)))
        else:
            stream = resources.enter_context(closing(jittered_frames(args, root, samples)))
        contract["inputs"] = operational_contract(cfg, detector, appearance_sha)
        validate_contract(contract, formal=bool(cache_path))
        encoder = load_appearance_encoder(args.checkpoint, args.device, args.precision, batch_size=(
            requested_batch if not cache_path and requested_batch is not None else tracker.config.feature_batch_size
        ))
        for sequence, rows in groupby(stream, key=lambda row: row[0]):
            tracker.reset()
            camera = PhaseMotion(cfg.camera_motion)
            previous_identities, quarantined = {}, set()
            for _, frame_index, timestamp, frame, observations, identities, statuses, counts in rows:
                if args.max_frames and statistics["frames"] >= args.max_frames:
                    if not cache_path:
                        break
                    continue  # For a smoke run still verify every cache row.
                tracker.update(observations, timestamp, frame, encoder, camera_shift=camera.step(frame))
                statistics.update(counts)
                positives, negatives = [], []
                for pair in tracker.last_candidates:
                    identity = previous_identities.get(pair.track_id)
                    status = statuses[pair.detection_index]
                    if pair.stage != "high" or identity is None or status in ("ignored", "uncertain"):
                        continue
                    true_match = identity == identities[pair.detection_index]
                    statistics["trusted_positive_pairs_before_gate"] += int(true_match)
                    if not pair.eligible and pair.reason != "cost_threshold":
                        statistics["gated_positives"] += int(true_match)
                        continue
                    (positives if true_match else negatives).append(pair)
                if not slots:
                    negatives.sort(key=lambda row: row.features[appearance_index] + row.features[iou_index], reverse=True)
                    negatives = negatives[:max(2, len(positives) * args.negatives_per_positive)]
                groups = positives + negatives
                labels = [1] * len(positives) + [0] * len(negatives)
                if slots:
                    edges = [(pair.track_id, pair.detection_index) for pair in groups]
                    for indices in connected_components(edges):
                        def materialize(indices=indices):
                            payload = []
                            for index in indices:
                                pair = groups[index]
                                items, embedding, historical_boxes = tracker.last_temporal[edges[index]]
                                tensors = temporal_pair(items, embedding, timestamp, slots, len(embedding), historical_boxes)
                                key = (sequence, frame_index, 0, *edges[index])  # 0 is high-stage association.
                                payload.append((pair.features, labels[index], key, statuses[pair.detection_index] == "matched",
                                                tensors))
                            return payload

                        reservoir.add(len(indices), materialize)
                elif groups:
                    result_features.append(np.asarray([pair.features for pair in groups], dtype=np.float32))
                    result_labels.append(np.asarray(labels, dtype=np.uint8))
                    observed_sequences.add(sequence)
                update_identity_anchors(previous_identities, quarantined, tracker.last_assignments,
                                        identities, statuses, statistics)
                statistics.update({"frames": 1, "positive_pairs": len(positives), "negative_pairs": len(negatives)})
            if args.max_frames and not cache_path and statistics["frames"] >= args.max_frames:
                break

    extra = {}
    if slots:
        audit = reservoir.audit()
        retained = reservoir.retained()
        if not retained:
            raise ValueError(f"No complete temporal competition components fit the capacity: {audit}")
        rows = [row for component in retained for row in component]
        vectors, labels, keys, trusted, tokens = zip(*rows)
        if set(labels) != {0, 1}:
            raise ValueError(f"Retained temporal components need both positive and negative labels: {audit}")
        result_features = [np.asarray(vectors, dtype=np.float32)]
        result_labels = [np.asarray(labels, dtype=np.uint8)]
        observed_sequences = {key[0] for key in keys}
        sequence_index = {sequence: index for index, sequence in enumerate(sorted(observed_sequences))}
        queries, history, valid = zip(*tokens)
        extra = {
            "query": np.stack(queries), "history": np.stack(history), "valid": np.stack(valid),
            "group_keys": np.asarray([(sequence_index[key[0]], *key[1:]) for key in keys], dtype=np.int64),
            "component": np.repeat(np.arange(len(retained)), [len(item) for item in retained]),
            "rank_trusted": np.asarray(trusted, dtype=bool),
        }
        statistics.update(audit)
        statistics.update({"temporal_candidates": audit["edges_seen"], "temporal_retained": len(rows)})
        statistics.update({"retained_positive_pairs": sum(labels), "retained_negative_pairs": len(labels) - sum(labels)})
    if not result_features or not statistics["positive_pairs"] or not statistics["negative_pairs"]:
        raise ValueError(f"Need both positive and negative admissible pairs: {dict(statistics)}")
    metadata = {
        "split": args.split, "data_role": "train" if args.split == "train" else "development",
        "features": feature_names, "sequences": sorted(observed_sequences),
        "feature_schema": ASSOCIATION_FEATURE_SCHEMA, "input_contract": contract,
        "appearance_sha256": appearance_sha, "index_sha256": digest_file(args.index)["sha256"],
        "seed": args.seed, "observation_source": source_name,
        "observation_noise": None if cache_path else args.observation_noise,
        "split_policy_sha256": policy_sha, "capped": bool(args.max_frames),
        "detection_cache_sha256": digest_file(cache_path)["sha256"] if cache_path else None,
        "cache_pin_sha256": digest_file(args.cache_pin)["sha256"] if getattr(args, "cache_pin", None) else None,
        "minimum_iou": args.minimum_iou if cache_path else None,
        "identity_margin": args.identity_margin if cache_path else None,
        **statistics,
    }
    metadata["audit"] = dict(statistics)
    with atomic_file(args.output, binary=True) as handle:
        np.savez_compressed(
            handle, x=np.concatenate(result_features), y=np.concatenate(result_labels),
            metadata=np.asarray(json_line(metadata)), **extra,
        )
    write_json(args.output.with_suffix(".manifest.json"), metadata)
    return metadata


def read_candidate_data(path, split, *, formal=False):
    from ..tracking import ASSOCIATION_FEATURE_NAMES

    with np.load(path, allow_pickle=False) as bundle:
        if "metadata" not in bundle:
            raise ValueError("Missing current association feature schema. Re-mine or use the historical revision.")
        metadata = json.loads(bundle["metadata"].item())
        if not isinstance(metadata, dict):
            raise ValueError("Invalid association candidate metadata")
        features = metadata.get("features")
        x, y = bundle["x"], bundle["y"]
        expected_role = "train" if split == "train" else "development"
        if metadata.get("split") != split or metadata.get("data_role") != expected_role:
            raise ValueError(f"Expected association {split} data")
        if metadata.get("capped") is not False:
            raise ValueError("A capped smoke-test bundle cannot train or evaluate an association model")
        if (
            features != list(ASSOCIATION_FEATURE_NAMES) or x.ndim != 2 or x.shape[1] != len(features)
            or y.shape != (len(x),) or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
            or set(np.unique(y).tolist()) != {0, 1}
        ):
            raise ValueError("Invalid association feature schema, normalized values or binary labels")
        contract = metadata.get("input_contract")
        validate_contract(contract, formal=formal)
        sequences = metadata.get("sequences")
        if (metadata.get("feature_schema") != ASSOCIATION_FEATURE_SCHEMA
                or not isinstance(sequences, list) or not sequences
                or any(not isinstance(name, str) or not name for name in sequences)
                or len(sequences) != len(set(sequences))
                or metadata.get("appearance_sha256") != contract["inputs"]["appearance_sha256"]
                or metadata.get("observation_source") != contract["mining"]["source"]
                or not sha256_string(metadata.get("index_sha256"))
                or formal and (not sha256_string(metadata.get("split_policy_sha256"))
                               or not sha256_string(metadata.get("detection_cache_sha256")))):
            raise ValueError("Incompatible association feature schema, role or data provenance")
    return x.astype(np.float32, copy=False), y.astype(np.float32), metadata


def train_association(args):
    if args.batch_size < 2 or args.ranking_weight < 0:
        raise ValueError("Use batch size >=2 and a non-negative ranking weight")
    vectors, labels, metadata = read_candidate_data(args.input, "train", formal=True)
    if metadata["input_contract"]["slots"] != 0:
        raise ValueError("Use train-temporal for candidates containing temporal slots")
    torch = seed_training(args.seed, args.deterministic)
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

    positives = int(np.count_nonzero(labels == 1))
    negatives = int(len(labels) - positives)
    data_sha = digest_file(args.input)["sha256"]
    has_aux = bool(args.ranking_weight)
    return run_epochs(torch, model, args, {
        "kind": "association", "schema_version": 1, "hidden": args.hidden,
        "training_objective": "weighted-bce-batch-margin-v1",
        "data_sha256": data_sha, **metadata,
        "calibration_metadata": {
            "positive_weight": float(positive_weight),
            "positive_pairs": positives,
            "negative_pairs": negatives,
            "training_objective": "weighted-bce-batch-margin-v1",
            "training_data_sha256": data_sha,
            "has_auxiliary_losses": has_aux,
            "exact_posterior_guarantee": not has_aux,
            "source": "checkpoint_metadata",
        },
        "training_protocol": {
            "seed": args.seed, "ranking_weight": args.ranking_weight,
            "lr": args.lr, "deterministic": args.deterministic,
            "batch_size": args.batch_size, "accumulate": args.accumulate,
            "nominal_effective_batch": args.batch_size * args.accumulate,
            "sampling": "shuffled-pairs-v1",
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
    validate_checkpoint_contract(state)
    if state.get("slots"):
        from .temporal import dataset

        arrays, metadata, grouping = dataset(args.input, "val")
        *inputs, y = arrays
        if (inputs[1].shape[-1], inputs[2].shape[1]) != (state["embedding_dimension"], state["slots"]):
            raise ValueError("Temporal validation dimensions differ from the checkpoint")
    else:
        x, y, metadata = read_candidate_data(args.input, "val", formal=True)
        inputs = [x]
        grouping = None
    if set(metadata["sequences"]) & set(state["sequences"]):
        raise ValueError("Sequence leakage between association training and validation")
    if metadata.get("feature_schema") != state.get("feature_schema"):
        raise ValueError("Association validation candidates use a different feature schema")
    if metadata["appearance_sha256"] != state["appearance_sha256"]:
        raise ValueError("Association evaluation requires the appearance checkpoint used in training")
    if not metadata.get("split_policy_sha256") or metadata["split_policy_sha256"] != state.get("split_policy_sha256"):
        raise ValueError("Association validation requires the same sealed train/development/final policy as training")
    require_same_inputs(state["input_contract"]["inputs"], metadata["input_contract"]["inputs"])
    expected_mining = state["input_contract"]["mining"]
    actual_mining = metadata["input_contract"]["mining"]
    for key in ("source", "tracker_policy", "minimum_iou", "identity_margin", "sampling"):
        if expected_mining[key] != actual_mining[key]:
            raise ValueError(f"Association validation mining contract mismatch: {key}")
    scorer = load_association_scorer(args.checkpoint, args.device)
    predictions = [scorer(*(array[start:start + args.batch_size] for array in inputs))
                   for start in range(0, len(y), args.batch_size)]
    scores = np.concatenate(predictions)
    metrics = association_metrics(y, scores)
    if grouping is not None:
        from .competition import competition_metrics

        keys, trusted, components = grouping
        metrics["competition"] = competition_metrics(
            keys, trusted, y, scores, components, metadata["input_contract"]["inputs"]["tracker"]["max_cost"],
        )
        audit = metadata["audit"]
        before_gate = audit.get("trusted_positive_pairs_before_gate", 0)
        metrics["mining_audit"] = audit
        metrics["gated_positive_fraction"] = audit.get("gated_positives", 0) / before_gate if before_gate else None
    metrics.update({"model_sha256": digest_file(args.checkpoint)["sha256"], "data_sha256": digest_file(args.input)["sha256"]})
    write_json(args.output, metrics)
    return metrics
