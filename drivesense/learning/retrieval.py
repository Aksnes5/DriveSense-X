"""Held-out ReID embedding evaluation with exact rank statistics."""

import numpy as np

from ..datasets.bdd100k import find_root
from ..datasets.common import atomic_file, digest_file, write_json
from .appearance import load_appearance_encoder, load_checkpoint, torch_module
from .data import CropDataset, read_samples
from .foundation import normalization


def reid_metrics(features, samples, *, max_queries=2000, seed=0):
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or len(features) != len(samples) or not samples or max_queries < 1:
        raise ValueError("Expected one embedding per sample and a positive query cap")
    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("ReID embeddings must be finite and nonzero")
    features = features / norms[:, None]
    sequence_ids = {key: index for index, key in enumerate(sorted({sample.key for sample in samples}))}
    identity = np.asarray([sequence_ids[sample.key] for sample in samples])
    frames = np.asarray([sample.frame_index for sample in samples])
    keys = np.asarray([sample.sequence for sample in samples])
    query_ids = np.arange(len(samples))
    if len(query_ids) > max_queries:
        query_ids = np.sort(np.random.default_rng(seed).choice(query_ids, max_queries, replace=False))
    results = {}
    for start in range(0, len(query_ids), 64):
        indices = query_ids[start:start + 64]
        similarities = features[indices] @ features.T
        for query, scores in zip(indices, similarities, strict=True):
            allowed = (keys != keys[query]) | (frames != frames[query])
            positive = (identity == identity[query]) & allowed
            if not positive.any():
                results[int(query)] = None
                continue
            rank = np.argsort(-scores[allowed], kind="stable")
            hits = np.flatnonzero(positive[allowed][rank])
            precision = (np.arange(len(hits)) + 1) / (hits + 1)
            results[int(query)] = (float(precision.mean()), hits[0] == 0, hits[0] < 5)

    def summarize(indices):
        usable = [results[index] for index in indices if results[index] is not None]
        means = np.asarray(usable).mean(axis=0).tolist() if usable else [None] * 3
        return {
            "queries": len(indices), "evaluated_queries": len(usable), "coverage": len(usable) / len(indices),
            "mAP": means[0], "rank_1": means[1], "rank_5": means[2],
        }

    groups = {}
    for attr in ("timeofday", "weather"):
        grouped = {}
        for index in results:
            grouped.setdefault(getattr(samples[index], attr), []).append(index)
        groups[attr] = {name: summarize(indices) for name, indices in grouped.items()}
    return {**summarize(list(results)), "gallery_observations": len(samples), "by_condition": groups}


def collect_embeddings(args, split):
    torch = torch_module()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Use a positive batch size and nonnegative worker count")
    state = load_checkpoint(args.checkpoint, "appearance")
    root = find_root(args.root.resolve())
    samples = read_samples(args.index, split)
    training_sequences = set(state["train_sequences"])
    del state
    overlap = {sample.sequence for sample in samples} & training_sequences if split == "val" else set()
    if overlap:
        raise ValueError(f"Sequence leakage into ReID validation: {sorted(overlap)[:5]}")
    encoder = load_appearance_encoder(args.checkpoint, args.device, "fp32")
    dataset = CropDataset(root, samples, encoder.spec.height, encoder.spec.width, augment=False,
                          normalization=normalization(encoder.spec))
    batches = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
    features = np.empty((len(samples), encoder.model.dimension), dtype=np.float32)
    offset = 0
    with torch.inference_mode():
        for images, _ in batches:
            n = len(images)
            features[offset:offset + n] = encoder.model(images.to(encoder.device)).cpu().numpy()
            offset += n
    return features, samples


def evaluate_reid(args):
    features, samples = collect_embeddings(args, "val")
    metrics = reid_metrics(features, samples, max_queries=args.max_queries, seed=args.seed)
    metrics.update({
        "model_sha256": digest_file(args.checkpoint)["sha256"],
        "index_sha256": digest_file(args.index)["sha256"], "seed": args.seed,
    })
    write_json(args.output, metrics)
    return metrics


def export_embeddings(args):
    if args.output.suffix != ".npz":
        raise ValueError("Embedding output must use .npz")
    features, samples = collect_embeddings(args, args.split)
    meta = {
        "image_count": len(samples),
        "embedding_dim": features.shape[1],
        "index_sha256": digest_file(args.index)["sha256"],
        "model_sha256": digest_file(args.checkpoint)["sha256"],
        "split": args.split,
    }
    with atomic_file(args.output, binary=True) as handle:
        # Row i corresponds exactly to row i of the identified source JSONL.
        np.savez_compressed(handle, embeddings=features, **{key: np.asarray(value) for key, value in meta.items()})
    return meta
