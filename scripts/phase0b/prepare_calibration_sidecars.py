#!/usr/bin/env python3
"""Build SHA-256-bound weighted-BCE prior calibration sidecars for historical checkpoints (read-only on .pt)."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from drivesense.datasets.common import digest_file, read_json
from drivesense.learning.calibration import build_prior_sidecar


def _counts_from_manifest(manifest_path: Path) -> tuple[int | None, int | None, str | None]:
    data = read_json(manifest_path)
    audit = data.get("audit") or {}
    pos = audit.get("retained_positive_pairs", data.get("retained_positive_pairs"))
    neg = audit.get("retained_negative_pairs", data.get("retained_negative_pairs"))
    data_sha = data.get("data_sha256")
    return (
        int(pos) if isinstance(pos, int) and pos > 0 else None,
        int(neg) if isinstance(neg, int) and neg > 0 else None,
        data_sha if isinstance(data_sha, str) else None,
    )


def _counts_from_npz(npz_path: Path) -> tuple[int, int, str]:
    with np.load(npz_path, allow_pickle=False) as archive:
        key = "labels" if "labels" in archive else "label" if "label" in archive else None
        if key is None:
            raise ValueError(f"Training NPZ {npz_path} has neither 'labels' nor 'label' array")
        labels = np.asarray(archive[key]).reshape(-1)
    pos = int(np.sum(labels > 0.5))
    neg = int(np.sum(labels <= 0.5))
    if pos < 1 or neg < 1:
        raise ValueError(f"Invalid class counts in {npz_path}: pos={pos}, neg={neg}")
    return pos, neg, digest_file(npz_path)["sha256"]


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Historical .pt checkpoint (never modified)")
    parser.add_argument("--output", type=Path, required=True, help="Output .cal.json sidecar path")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Verified training manifest JSON")
    parser.add_argument("--train-npz", type=Path, default=None, help="Verified training NPZ (authoritative exact labels)")
    parser.add_argument("--training-objective", type=str, required=True, help="e.g. weighted_bce or weighted_bce_plus_ranking_window")
    parser.add_argument("--has-auxiliary-losses", action="store_true", help="Set whenever ranking/window auxiliary losses were active")
    args = parser.parse_args(argv)

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    pos = neg = data_sha = None
    if args.train_npz is not None:
        pos, neg, data_sha = _counts_from_npz(args.train_npz)
    elif args.train_manifest is not None:
        pos, neg, data_sha = _counts_from_manifest(args.train_manifest)
        if pos is None or neg is None:
            parser.error(
                f"Manifest {args.train_manifest} does not explicitly contain retained_positive_pairs/retained_negative_pairs; "
                "pass --train-npz to read exact counts from the training dataset without guessing."
            )
    else:
        parser.error("Provide --train-npz or --train-manifest; refusing to guess pos_weight")

    spec = build_prior_sidecar(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        positive_pairs=pos,
        negative_pairs=neg,
        training_objective=args.training_objective,
        has_auxiliary_losses=bool(args.has_auxiliary_losses),
        training_data_sha256=data_sha,
        source_manifest_path=args.train_manifest,
    )
    print(json.dumps({
        "output": str(args.output),
        "checkpoint_sha256": spec.checkpoint_sha256,
        "positive_pairs": spec.positive_pairs,
        "negative_pairs": spec.negative_pairs,
        "positive_weight": spec.positive_weight,
        "exact_posterior_guarantee": spec.exact_posterior_guarantee,
    }, indent=2))


if __name__ == "__main__":
    main()
