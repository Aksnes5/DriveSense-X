"""Held-out audit of estimated crop benefits on witnessed interventions."""

from argparse import ArgumentParser
from collections import defaultdict
from math import isfinite
from pathlib import Path

import numpy as np

from ..datasets.common import digest_file, file_name, json_line, read_json, write_json
from ..datasets.partitions import load_policy
from .value import CropValueModel, value_fit_rows, value_label
from .value_mining import _rollout_horizon, read_crop_value_records


PROTOCOL = "drivesense-v2-heldout-crop-value-v1"


def _risk_slices(rows):
    candidate = [next(item for item in row.candidates if item.index == row.candidate) for row in rows]
    return {
        "all": np.ones(len(rows), dtype=bool),
        "previous_track_miss": np.asarray([item.misses > 0 for item in candidate]),
        "competing_geometry": np.asarray([item.ambiguity >= .5 for item in candidate]),
        "weak_history": np.asarray([item.history_quality < .4 for item in candidate]),
    }


def _estimate(scores, actual):
    if not len(scores):
        return {"rows": 0, "metrics": None}
    error = scores - actual
    chosen = scores > 0
    return {"rows": len(scores), "metrics": {
        "mean_absolute_error": float(np.abs(error).mean()),
        "root_mean_squared_error": float(np.sqrt(np.square(error).mean())),
        "mean_signed_error": float(error.mean()),
        "true_gain_rows": int(np.count_nonzero(actual > 0)),
        "true_loss_rows": int(np.count_nonzero(actual < 0)),
        "positive_score_rows": int(chosen.sum()),
        "harmful_rows_given_positive_score": int(np.count_nonzero(chosen & (actual < 0))),
        "missed_positive_rows": int(np.count_nonzero(~chosen & (actual > 0))),
    }}


def _choice_regret(rows, score, actual):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        key = (row.sequence, row.frame_index, row.snapshot, row.detector_input,
               tuple(sorted(row.selected)), row.remaining_ms)
        groups[key].append(index)
    regret = []
    extracted = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        best = min(indices, key=lambda index: (-score[index], rows[index].candidate))
        taken = bool(score[best] > 0)
        extracted += taken
        regret.append(max(0., float(actual[indices].max())) - (float(actual[best]) if taken else 0.))
    return {"matched_contexts": len(regret), "contexts_with_choice": extracted,
            "mean_regret_vs_best_logged_intervention_or_skip": float(np.mean(regret)) if regret else None}


def evaluate_value_checkpoints(ledger, policy_path, checkpoints, *, future_weight=1.):
    """Test checkpoint point scores, keeping identical supervised rows across arms."""
    if type(future_weight) not in (float, int) or not isfinite(future_weight) or not 0 <= future_weight <= 5:
        raise ValueError("Future weight must be between 0 and 5")
    ledger, policy_path = Path(ledger), Path(policy_path)
    rows, manifest, complete = read_crop_value_records(ledger, policy_path, role="development")
    data_sha = digest_file(ledger)["sha256"]
    policy = load_policy(policy_path)
    replay_sequences = set(complete["sequences"])
    horizon = _rollout_horizon(manifest)
    if not checkpoints or "zero" in checkpoints:
        raise ValueError("Register named crop value checkpoints other than zero")
    models = {}
    provenance = {}
    for label, checkpoint in checkpoints.items():
        file_name(label, "crop value checkpoint name")
        artifact = Path(checkpoint)
        model = CropValueModel.from_dict(read_json(artifact))
        source = model.provenance or {}
        sequences = set(source.get("training_sequences", ()))
        if (model.signature != manifest["value_signature"]
                or not sequences or not sequences <= policy["train"] or sequences & replay_sequences
                or source.get("split_policy_sha256") != manifest["split_policy_sha256"]
                or source.get("dataset_sha256") == data_sha
                or source.get("detection_cache_sha256") == manifest["detection_cache_sha256"]
                or source.get("value_target") == "rollout" and source.get("rollout_frames") != horizon):
            raise ValueError(f"Crop value checkpoint {label!r} is incompatible or overlaps development")
        models[label] = model
        provenance[label] = {"sha256": digest_file(artifact)["sha256"], "fitting": source}

    cohorts = {"immediate": (value_fit_rows(rows, complete_rollouts_only=False), 0.)}
    if horizon:
        common = value_fit_rows(rows, complete_rollouts_only=True)
        cohorts.update({"immediate_on_complete_rollouts": (common, 0.),
                        "combined_on_complete_rollouts": (common, future_weight)})
    result = {}
    for name, (eligible, weight) in cohorts.items():
        if not eligible:
            result[name] = {"rows": 0, "models": {}}
            continue
        scores = {label: np.asarray([model.predict(row.feature_row()) for row in eligible])
                  for label, model in models.items()}
        if not all(np.isfinite(prediction).all() for prediction in scores.values()):
            raise ValueError("Crop value audit received a nonfinite estimated effect")
        scores["zero"] = np.zeros(len(eligible))
        target = np.asarray([value_label(row, weight) for row in eligible])
        slices = _risk_slices(eligible)
        result[name] = {"rows": len(eligible), "future_weight": weight, "models": {
            label: {"slices": {risk: _estimate(prediction[mask], target[mask]) for risk, mask in slices.items()},
                    "single_increment_choice": _choice_regret(eligible, prediction, target)}
            for label, prediction in scores.items()
        }}
    return {"protocol": PROTOCOL, "role": "development", "value_signature": manifest["value_signature"],
            "replay_sha256": data_sha, "policy_sha256": manifest["split_policy_sha256"],
            "detection_cache_sha256": manifest["detection_cache_sha256"],
            "sequences": sorted(replay_sequences), "rollout_frames": horizon,
            "mining_counts": complete.get("statistics", {}), "checkpoint_provenance": provenance,
            "cohorts": result}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("input", "policy", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--future-weight", type=float, default=1.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh audit path")
    checkpoints = {}
    for assignment in args.checkpoint:
        name, delimiter, path = assignment.partition("=")
        if not delimiter or not name or not path or name in checkpoints:
            parser.error("--checkpoint needs a distinct NAME=PATH")
        checkpoints[name] = Path(path)
    try:
        report = evaluate_value_checkpoints(args.input, args.policy, checkpoints, future_weight=args.future_weight)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    write_json(args.output, report)
    print(json_line({"output": str(args.output), "protocol": PROTOCOL}))


if __name__ == "__main__":
    main()
