"""Audit V2 association checkpoints on the same held-out candidate graph."""

import argparse
from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import numpy as np

from ..datasets.common import digest_file, write_json
from ..datasets.partitions import load_policy
from ..learning.competition import competition_groups, competition_metrics
from ..learning.contract import sha256_string
from ..tracking.association import fusion_cost
from .temporal import MISSING_REASONS, WINDOW_TARGET, _window_groups, load_temporal_scorer, read_temporal_replay


TEMPORAL_AUDIT_PROTOCOL = "drivesense-v2-held-out-temporal-audit-v1"
CALIBRATION_BINS = 10


def _probabilities(value, size):
    score = np.asarray(value, dtype=np.float64)
    if score.shape != (size,) or not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ValueError("Temporal audit needs one finite probability per retained edge")
    return score


def probability_metrics(labels, scores):
    """Use equal-width probability bins and preserve denominator when a class is absent."""
    size = len(labels)
    if not size:
        return {"rows": 0, "positive": 0, "negative": 0, "brier": None, "nll": None, "ece": None, "bins": []}
    score = _probabilities(scores, size)
    labels = np.asarray(labels, dtype=np.float64)
    if labels.shape != (size,) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Probability metrics require binary, uncensored labels")
    clipped = np.clip(score, 1e-7, 1. - 1e-7)
    positive = int(labels.sum())
    bucket = np.minimum((score * CALIBRATION_BINS).astype(np.int64), CALIBRATION_BINS - 1)
    bins = []
    total_gap = 0.
    for index in range(CALIBRATION_BINS):
        member = bucket == index
        count = int(np.count_nonzero(member))
        if not count:
            continue
        probability, frequency = float(score[member].mean()), float(labels[member].mean())
        total_gap += count * abs(probability - frequency)
        bins.append({"lower": index / CALIBRATION_BINS, "upper": (index + 1) / CALIBRATION_BINS,
                     "rows": count, "mean_probability": probability, "positive_fraction": frequency})
    return {"rows": size, "positive": positive, "negative": size - positive,
            "brier": float(np.square(score - labels).mean()),
            "nll": float(-(labels * np.log(clipped) + (1. - labels) * np.log1p(-clipped)).mean()),
            "ece": total_gap / size, "bins": bins}


def _decision_metrics(labels, scores, max_cost):
    accepted = 1. - scores <= max_cost
    hits = int(np.count_nonzero(accepted & (labels == 1)))
    positives = int(np.count_nonzero(labels == 1))
    total = int(np.count_nonzero(accepted))
    return {"accepted": total, "correct_accepts": hits, "incorrect_accepts": total - hits,
            "missed_positives": positives - hits, "rows": len(labels),
            "precision": hits / total if total else None, "recall": hits / positives if positives else None}


def _cohorts(present, valid):
    has_history = valid.any(axis=1)
    return {"all": np.ones(len(present), dtype=bool), "current_with_history": present & has_history,
            "current_without_history": present & ~has_history, "missing_with_history": ~present & has_history,
            "missing_without_history": ~present & ~has_history}


def _sliced_competition(groups, scores, cohorts):
    result = {}
    for axis, competition in zip(("track_to_detection", "detection_to_track"), groups, strict=True):
        ranked = []
        for pos, negatives in competition:
            rivals = scores[negatives]
            best = rivals.max()
            ranked.append((pos, len(negatives), int(np.count_nonzero(rivals >= scores[pos])) + 1,
                           bool(best == scores[pos]), float(scores[pos] - best)))
        by_group = {}
        for label, include in cohorts.items():
            rows = [row for row in ranked if include[row[0]]]
            n = len(rows)
            by_group[label] = {"groups": n, "negative_competitors": sum(row[1] for row in rows),
                               "top_1": sum(row[2] == 1 for row in rows) / n if n else None,
                               "best_score_ties": sum(row[3] for row in rows),
                               "mean_rank": sum(row[2] for row in rows) / n if n else None,
                               "mean_score_margin": sum(row[4] for row in rows) / n if n else None}
        result[axis] = by_group
    return result


def _window_audit(keys, outcomes, edge_logits, present, valid, horizon):
    groups = _window_groups(keys, outcomes)
    count = len({tuple(key[:4].tolist()) for key in keys})
    base = {"target": WINDOW_TARGET, "horizon_native_frames": horizon, "track_frames": count,
            "labeled_track_frames": len(groups), "censored_track_frames": count - len(groups)}
    if edge_logits is None:
        return {**base, "trained_head": False, "slices": None}
    logits = np.asarray(edge_logits, dtype=np.float64)
    if logits.shape != outcomes.shape or not np.isfinite(logits).all():
        raise ValueError("Visibility audit needs one finite window logit per retained edge")
    targets = np.array([target for _, target in groups], dtype=np.float64)
    pooled = np.array([logits[indices].mean() for indices, _ in groups])
    scores = np.exp(-np.logaddexp(0., -pooled))
    has_current = np.array([present[indices].any() for indices, _ in groups], dtype=bool)
    has_history = np.array([valid[indices].any() for indices, _ in groups], dtype=bool)
    slices = {"all": np.ones(len(groups), dtype=bool), "any_current": has_current,
              "missing_current_with_history": ~has_current & has_history,
              "missing_current_without_history": ~has_current & ~has_history}
    return {**base, "trained_head": True,
            "slices": {name: probability_metrics(targets[mask], scores[mask]) for name, mask in slices.items()}}


def audit_predictions(inputs, labels, grouping, scores, *, mask_mode, max_cost, window_logits=None, window_horizon=None):
    """Score raw probabilities and reproduce the existing no-evidence fallback before assignment."""
    if mask_mode not in ("legacy", "independent") or type(max_cost) not in (int, float) or not 0 <= max_cost <= 1:
        raise ValueError("Temporal audit needs the checkpoint mask and unchanged tracker acceptance cost")
    vectors, _, _, valid, present, reason, _ = inputs
    keys, trusted, components, outcomes = grouping
    raw = _probabilities(scores, len(labels))
    cohorts = _cohorts(present, valid)
    readable = valid.any(axis=1) if mask_mode == "independent" else valid.any(axis=1) & present
    unavailable = ~(present | readable)
    # The tracker stores both learned probabilities and fallback scores as float32.
    operational = raw.astype(np.float32)
    for index in np.flatnonzero(unavailable):
        operational[index] = 1. - fusion_cost(vectors[index], None, "heuristic")
    groups = competition_groups(keys, trusted, labels)
    assignment = competition_metrics(keys, trusted, labels, operational, components, max_cost)["retained_assignment"]
    return {
        "identity": {
            "raw_probability": {name: probability_metrics(labels[mask], raw[mask]) for name, mask in cohorts.items()},
            "effective_decisions": {
                name: _decision_metrics(labels[mask], operational[mask], max_cost) for name, mask in cohorts.items()
            },
            "missing_reason_counts": {name: int(np.count_nonzero(reason == index))
                                      for index, name in enumerate(MISSING_REASONS)},
            "stored_history_rows": int(np.count_nonzero(valid.any(axis=1))),
            "readable_history_rows": int(np.count_nonzero(readable)),
            "geometry_fallback_rows": int(np.count_nonzero(unavailable)),
        },
        "competition": {
            "trusted_edges": int(np.count_nonzero(trusted)),
            "groups_stratified_by_positive_edge": _sliced_competition(groups, operational, cohorts),
            "retained_component_assignment": assignment,
        },
        "visibility_window": _window_audit(keys, outcomes, window_logits, present, valid, window_horizon),
    }


def _verify_checkpoint(scorer, manifest, policy, replay_sha):
    if (not scorer.training_sequences or not scorer.training_sequences <= policy["train"]
            or scorer.training_sequences.intersection(manifest["sequences"])
            or scorer.training_data_sha256 == replay_sha
            or scorer.training_cache_sha256 == manifest["detection_cache_sha256"]):
        raise ValueError("Temporal checkpoint fit data is outside training or overlaps the audit")
    if (scorer.split_policy_sha256 != manifest["split_policy_sha256"]
            or scorer.appearance_sha256 != manifest["appearance_sha256"]
            or scorer.temporal_slots != manifest["slots"] or scorer.embedding_dimension != manifest["embedding_dimension"]
            or scorer.window_horizon != manifest["window_horizon"]):
        raise ValueError("Temporal checkpoint appearance, partition, shape or visibility horizon differs")
    if (not sha256_string(scorer.checkpoint_sha256)
            or type(scorer.window_weight) not in (int, float) or not isfinite(scorer.window_weight)
            or scorer.window_weight < 0):
        raise ValueError("Temporal checkpoint lacks verifiable visibility training metadata")


def _score_batches(scorer, inputs, batch_size):
    probabilities, window_logits = [], []
    window = scorer.window_weight > 0
    for start in range(0, len(inputs[0]), batch_size):
        batch = tuple(array[start:start + batch_size] for array in inputs)
        scores, window_scores = scorer.audit_batch(batch, include_window=window)
        probabilities.append(_probabilities(scores, len(batch[0])))
        if window:
            window_part = np.asarray(window_scores, dtype=np.float64)
            if window_part.shape != (len(batch[0]),) or not np.isfinite(window_part).all():
                raise ValueError("Visibility head returned invalid pre-pooling logits")
            window_logits.append(window_part)
    return np.concatenate(probabilities), np.concatenate(window_logits) if window else None


def evaluate_temporal_checkpoints(input_path: Path, policy_path: Path, checkpoints: Mapping, *, device="cpu", batch_size=256):
    """Evaluate one or more completed V2 temporal checkpoints on identical development edges."""
    if not checkpoints or type(batch_size) is not int or not 1 <= batch_size <= 4096:
        raise ValueError("Provide one or more temporal checkpoints and a batch size between 1 and 4096")
    inputs, labels, grouping, manifest = read_temporal_replay(input_path, policy_path, role="development")
    policy = load_policy(policy_path)
    replay_sha = digest_file(input_path)["sha256"]
    contract = manifest["input_contract"]
    tracker = contract.get("tracker")
    max_cost = tracker.get("max_cost") if isinstance(tracker, dict) else None
    if type(max_cost) not in (int, float) or not 0 <= max_cost <= 1:
        raise ValueError("Development replay does not bind the original matcher cost limit")
    reports = {}
    for name, path in checkpoints.items():
        if not isinstance(name, str) or not name or name != name.strip():
            raise ValueError("Checkpoint names must be nonempty and unpadded")
        scorer = load_temporal_scorer(path, expected_contract=contract, device=device)
        _verify_checkpoint(scorer, manifest, policy, replay_sha)
        probabilities, window = _score_batches(scorer, inputs, batch_size)
        reports[name] = {
            "checkpoint": {
                "sha256": scorer.checkpoint_sha256, "fit_data_sha256": scorer.training_data_sha256,
                "fit_cache_sha256": scorer.training_cache_sha256, "fit_sequences": sorted(scorer.training_sequences),
                "training_observation_policy": scorer.observation_policy, "mask_mode": scorer.mask_mode,
                "local_relations": scorer.local_relations, "window_weight": scorer.window_weight,
            },
            **audit_predictions(inputs, labels, grouping, probabilities, mask_mode=scorer.mask_mode, max_cost=max_cost,
                                window_logits=window, window_horizon=manifest["window_horizon"]),
        }
    return {
        "protocol": TEMPORAL_AUDIT_PROTOCOL,
        "scope": {"role": "development", "sequences": manifest["sequences"],
                  "observation_policy": manifest["observation_policy"], "retained_edges": len(labels),
                  "retained_components": len(grouping[2]), "matcher_max_cost": max_cost,
                  "source_population": "mined_retained_candidate_components", "mining_counts": manifest.get("audit", {}),
                  "competition_population": "trusted_complete_retained_groups",
                  "assignment_scope": "retained_component_only_no_online_state_or_motion_feedback"},
        "input_identity": {"replay_sha256": replay_sha, "sequence_policy_sha256": manifest["split_policy_sha256"],
                           "appearance_sha256": manifest["appearance_sha256"],
                           "detection_cache_sha256": manifest["detection_cache_sha256"], "input_contract": contract},
        "models": reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Development NPZ produced by mine-temporal")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("choose a fresh output report")
    checkpoints = {}
    for reference in args.checkpoint:
        name, separator, value = reference.partition("=")
        if not separator or not name or name != name.strip() or not value or name in checkpoints:
            parser.error("provide unique checkpoint names in NAME=PATH form")
        checkpoints[name] = Path(value)
    try:
        result = evaluate_temporal_checkpoints(args.input, args.policy, checkpoints,
                                               device=args.device, batch_size=args.batch_size)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
