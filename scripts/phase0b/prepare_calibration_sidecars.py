#!/usr/bin/env python3
"""Build SHA-256-bound weighted-BCE prior calibration sidecars for ALL 3 historical models (read-only on .pt).

Supported model kinds:
  - d1-bce:             D1 weighted-BCE association checkpoint (pure BCE -> exact_posterior_guarantee=True)
  - d1-rank:            D1 competition-ranking + BCE checkpoint (ranking aux -> exact_posterior_guarantee=False)
  - v2-temporal-window: V2 missing-aware temporal + ranking + window checkpoint (aux -> exact_posterior_guarantee=False)

Reproduces the EXACT positive_weight calculation from training source (`train_association`,
`train_temporal`, `train_missing_temporal`) and verifies cryptographic `data_sha256` binding
between checkpoint metadata and the training NPZ (refusing arbitrary NPZ-to-checkpoint bindings).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from drivesense.datasets.common import digest_file, read_json
from drivesense.learning.calibration import build_prior_sidecar


MODEL_KINDS = ("d1-bce", "d1-rank", "v2-temporal-window")


def _load_checkpoint_metadata(checkpoint_path: Path, meta_json: Path | None) -> dict[str, Any]:
    if meta_json is not None:
        return read_json(meta_json)
    try:
        import torch
    except ImportError as exc:
        raise ValueError(
            "PyTorch is required to inspect .pt checkpoint metadata directly; "
            "pass --checkpoint-meta-json for CPU-only verification."
        ) from exc
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"Unexpected checkpoint format at {checkpoint_path}")
    return {k: v for k, v in state.items() if k != "model"}


def _exact_training_counts_from_npz(npz_path: Path, model_kind: str) -> tuple[int, int, str, dict[str, Any]]:
    """Replicate exact BCE sample range from drivesense/learning/temporal.py and drivesense/v2/temporal.py."""
    data_sha = digest_file(npz_path)["sha256"]
    with np.load(npz_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        if model_kind == "v2-temporal-window":
            if "labels" not in keys:
                raise ValueError(f"V2 temporal replay {npz_path} missing 'labels'")
            labels = np.asarray(archive["labels"]).reshape(-1)
            meta = json.loads(archive["metadata"].item()) if "metadata" in keys else {}
            if not np.isin(labels, (0, 1)).all():
                raise ValueError(f"V2 temporal replay {npz_path} contains non-binary labels")
            # Exact logic in drivesense/v2/temporal.py::train_missing_temporal:
            # positives = int(np.count_nonzero(labels == 1)), negatives = int(np.count_nonzero(labels == 0))
            pos = int(np.count_nonzero(labels == 1))
            neg = int(np.count_nonzero(labels == 0))
            extra = {
                "bce_sample_scope": "all_retained_edges_binary_labels_in_temporal_replay",
                "total_edges": int(len(labels)),
                "has_rank_trusted": "rank_trusted" in keys,
                "rank_trusted_edges": int(np.count_nonzero(archive["rank_trusted"])) if "rank_trusted" in keys else None,
                "uncensored_window_edges": int(np.count_nonzero(np.isin(archive["window_labels"], (0, 1)))) if "window_labels" in keys else None,
            }
        else:
            # Exact logic in drivesense/learning/association.py::train_association & temporal.py::train_temporal:
            # read_candidate_data loads `labels` (or `y`), verifies binary {0,1};
            # positives = int(np.count_nonzero(y == 1)), negatives = int(len(y) - positives)
            label_key = "labels" if "labels" in keys else "y" if "y" in keys else None
            if label_key is None:
                raise ValueError(f"D1 association dataset {npz_path} missing 'labels'/'y'")
            labels = np.asarray(archive[label_key]).reshape(-1)
            meta = json.loads(archive["metadata"].item()) if "metadata" in keys else {}
            if not np.isin(labels, (0, 1)).all():
                raise ValueError(f"D1 association dataset {npz_path} contains non-binary labels")
            pos = int(np.count_nonzero(labels == 1))
            neg = int(len(labels) - pos)
            extra = {
                "bce_sample_scope": "all_retained_candidate_pairs_in_association_dataset",
                "total_edges": int(len(labels)),
                "has_rank_trusted": "rank_trusted" in keys,
                "rank_trusted_edges": int(np.count_nonzero(archive["rank_trusted"])) if "rank_trusted" in keys else None,
            }
    if pos < 1 or neg < 1:
        raise ValueError(f"Invalid positive/negative counts in {npz_path}: pos={pos}, neg={neg}")
    return pos, neg, data_sha, extra


def generate_sidecar(
    *,
    model_kind: str,
    checkpoint_path: Path,
    output_path: Path,
    train_npz: Path | None = None,
    train_manifest: Path | None = None,
    checkpoint_meta_json: Path | None = None,
) -> dict[str, Any]:
    if model_kind not in MODEL_KINDS:
        raise ValueError(f"Unsupported model_kind {model_kind!r}; choose from {MODEL_KINDS}")
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")

    ckpt_meta = _load_checkpoint_metadata(checkpoint_path, checkpoint_meta_json)
    expected_data_sha = ckpt_meta.get("data_sha256")
    protocol = ckpt_meta.get("training_protocol") or {}
    ranking_weight = float(protocol.get("ranking_weight", 0.0) or 0.0)
    window_weight = float(protocol.get("window_weight", 0.0) or 0.0)

    # Infer auxiliary losses conservatively from BOTH model_kind and checkpoint protocol!
    if model_kind == "d1-bce":
        has_aux = bool(ranking_weight > 0.0 or window_weight > 0.0)
        objective = ckpt_meta.get("training_objective") or "weighted-bce-v1"
    elif model_kind == "d1-rank":
        has_aux = True
        objective = ckpt_meta.get("training_objective") or "bidirectional-competition-v1"
    else:
        has_aux = True
        objective = ckpt_meta.get("training_objective") or "weighted-bce-d1-window-v1"

    pos = neg = data_sha = None
    evidence_source = None
    sample_audit = {}

    if train_npz is not None:
        pos, neg, data_sha, sample_audit = _exact_training_counts_from_npz(train_npz, model_kind)
        if expected_data_sha and expected_data_sha != data_sha:
            raise ValueError(
                f"Refusing to bind {train_npz} to {checkpoint_path}: checkpoint data_sha256={expected_data_sha} "
                f"does not match NPZ sha256={data_sha}"
            )
        evidence_source = "verified_training_npz_bound_to_checkpoint"
    else:
        # Try checkpoint embedded counts first (historical D1 checkpoints embed retained_positive_pairs/retained_negative_pairs)
        audit = ckpt_meta.get("audit") or {}
        c_pos = ckpt_meta.get("retained_positive_pairs", audit.get("retained_positive_pairs"))
        c_neg = ckpt_meta.get("retained_negative_pairs", audit.get("retained_negative_pairs"))
        if isinstance(c_pos, int) and isinstance(c_neg, int) and c_pos > 0 and c_neg > 0:
            pos, neg, data_sha = c_pos, c_neg, expected_data_sha
            evidence_source = "checkpoint_embedded_retained_counts"
        elif train_manifest is not None:
            mdata = read_json(train_manifest)
            maudit = mdata.get("audit") or {}
            m_pos = maudit.get("retained_positive_pairs", mdata.get("retained_positive_pairs"))
            m_neg = maudit.get("retained_negative_pairs", mdata.get("retained_negative_pairs"))
            m_sha = mdata.get("data_sha256")
            if expected_data_sha and m_sha and expected_data_sha != m_sha:
                raise ValueError(
                    f"Refusing to bind {train_manifest} to {checkpoint_path}: manifest data_sha256={m_sha} "
                    f"!= checkpoint data_sha256={expected_data_sha}"
                )
            if isinstance(m_pos, int) and isinstance(m_neg, int) and m_pos > 0 and m_neg > 0:
                pos, neg, data_sha = m_pos, m_neg, m_sha or expected_data_sha
                evidence_source = "verified_training_manifest_retained_counts"
            else:
                raise ValueError(
                    f"Neither checkpoint nor manifest {train_manifest} contains explicit retained_positive_pairs/"
                    "retained_negative_pairs; pass --train-npz to read authoritative exact counts without guessing."
                )
        else:
            raise ValueError(
                f"Checkpoint {checkpoint_path} has no embedded positive/negative counts and no --train-npz/--train-manifest "
                "was supplied; refusing to guess positive_weight."
            )

    spec = build_prior_sidecar(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        positive_pairs=pos,
        negative_pairs=neg,
        training_objective=objective,
        has_auxiliary_losses=has_aux,
        training_data_sha256=data_sha,
        source_manifest_path=train_manifest,
    )
    return {
        "model_kind": model_kind,
        "output": str(output_path),
        "checkpoint_sha256": spec.checkpoint_sha256,
        "training_data_sha256": spec.training_data_sha256,
        "positive_pairs": spec.positive_pairs,
        "negative_pairs": spec.negative_pairs,
        "positive_weight": spec.positive_weight,
        "training_objective": spec.training_objective,
        "has_auxiliary_losses": spec.has_auxiliary_losses,
        "exact_posterior_guarantee": spec.exact_posterior_guarantee,
        "evidence_source": evidence_source,
        "sample_audit": sample_audit,
    }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-kind", choices=MODEL_KINDS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-npz", type=Path, default=None)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--checkpoint-meta-json", type=Path, default=None, help="Optional JSON metadata for CPU-only testing")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = generate_sidecar(
        model_kind=args.model_kind,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        train_npz=args.train_npz,
        train_manifest=args.train_manifest,
        checkpoint_meta_json=args.checkpoint_meta_json,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
