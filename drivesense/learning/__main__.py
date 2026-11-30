"""Offline-first appearance and learned association entry points."""

import argparse
import json
import sys
from pathlib import Path

from .appearance import BACKBONES, MODES
from .association import build_association_data, evaluate_association, train_association
from .data import index_validation
from .foundation import POOLING
from .retrieval import evaluate_reid, export_embeddings
from .training import initialize_appearance, train_appearance
from .temporal import train_temporal


def configure_appearance(parser):
    parser.add_argument("--backbone", choices=BACKBONES, default="qd-crop")
    parser.add_argument("--backbone-path", type=Path, help="Local state dictionary or DINO Transformers directory")
    parser.add_argument("--mode", choices=MODES, default="full")
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--pooling", choices=POOLING)
    parser.add_argument("--fusion-layer", type=int, action="append")
    parser.add_argument("--roi-fraction", type=float)


def configure_index(parser):
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--index", required=True, type=Path)


def configure_training(parser):
    parser.add_argument("--epochs", type=int, default=20, help="Total target epoch count including completed epochs")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true", help="Require deterministic Torch CUDA kernels")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--memory-fraction", type=float, help="Optional CUDA per-process allocator fraction")


def parser():
    root = argparse.ArgumentParser(description="DriveSense-X supervised appearance and association workloads")
    commands = root.add_subparsers(dest="command", required=True)

    def command(name, handler, help_text, *, device=False, seed=False):
        entry = commands.add_parser(name, help=help_text)
        entry.set_defaults(handler=handler)
        entry.add_argument("--output", type=Path, required=True)
        if device:
            entry.add_argument("--device", default="cpu")
        if seed:
            entry.add_argument("--seed", type=int, default=0)
        return entry

    index = command("index-val", lambda args: index_validation(
        args.root, args.output, subset=args.allow_subset, policy_path=args.split_policy, role=args.evaluation_role),
                    "Export a validation-only MOT retrieval index")
    index.add_argument("--root", type=Path, required=True)
    index.add_argument("--allow-subset", action="store_true")
    index.add_argument("--split-policy", type=Path)
    index.add_argument("--evaluation-role", choices=("development", "final"))
    initialize = command("init-appearance", initialize_appearance, "Create an offline backbone reference", seed=True)
    configure_appearance(initialize)
    appearance = command("train-appearance", train_appearance, "Train cross-frame crop embeddings", device=True, seed=True)
    configure_index(appearance)
    configure_appearance(appearance)
    configure_training(appearance)
    appearance.add_argument("--identities-per-batch", type=int, default=16)
    appearance.add_argument("--min-gap", type=int, default=1)
    appearance.add_argument("--max-gap", type=int, default=20)
    appearance.add_argument("--workers", type=int, default=4)
    appearance.add_argument("--temperature", type=float, default=0.07)
    appearance.add_argument("--margin", type=float, default=0.2)
    appearance.add_argument("--triplet-weight", type=float, default=1.0)
    retrieval = command("eval-reid", evaluate_reid, "Compute validation retrieval metrics", device=True, seed=True)
    configure_index(retrieval)
    retrieval.add_argument("--checkpoint", type=Path, required=True)
    retrieval.add_argument("--batch-size", type=int, default=64)
    retrieval.add_argument("--workers", type=int, default=4)
    retrieval.add_argument("--max-queries", type=int, default=2000)
    embeddings = command("export-embeddings", export_embeddings, "Batch export an index as normalized vectors", device=True)
    configure_index(embeddings)
    embeddings.add_argument("--checkpoint", type=Path, required=True)
    embeddings.add_argument("--split", choices=("train", "val"), default="val")
    embeddings.add_argument("--batch-size", type=int, default=64)
    embeddings.add_argument("--workers", type=int, default=4)
    pairs = command("build-association", build_association_data, "Mine real MOT identity targets", device=True, seed=True)
    configure_index(pairs)
    pairs.add_argument("--checkpoint", type=Path, required=True)
    pairs.add_argument("--split", choices=("train", "val"), default="train")
    pairs.add_argument("--batch-size", type=int, help="Crop batch size. With a cache it must match the tracker config.")
    pairs.add_argument("--precision", choices=("fp32", "fp16", "amp"), default="fp32")
    pairs.add_argument("--negatives-per-positive", type=int, default=3)
    pairs.add_argument("--observation-noise", type=float, default=0.03)
    pairs.add_argument("--detection-cache", type=Path, help="Use real fixed YOLO or RF-DETR proposals")
    pairs.add_argument("--detector-config", type=Path, help="Exact detector configuration used to produce the cache")
    pairs.add_argument("--cache-pin", type=Path, help="Trusted v2 cache identity without local detector weights")
    pairs.add_argument("--split-policy", type=Path)
    pairs.add_argument("--minimum-iou", type=float, default=0.5)
    pairs.add_argument("--identity-margin", type=float, default=0.08)
    pairs.add_argument("--max-frames", type=int, default=0, help="Optional smoke-test cap")
    pairs.add_argument("--temporal-slots", type=int, default=0)
    pairs.add_argument("--temporal-limit", type=int, default=40000)
    pairs.add_argument("--component-edge-limit", type=int, default=128)
    matching = command("train-association", train_association, "Train the candidate matching MLP", device=True, seed=True)
    configure_training(matching)
    matching.add_argument("--input", type=Path, required=True)
    matching.add_argument("--batch-size", type=int, default=1024)
    matching.add_argument("--hidden", type=int, default=64)
    matching.add_argument("--ranking-weight", type=float, default=0.25)
    temporal = command("train-temporal", train_temporal, "Train track-memory cross-attention", device=True, seed=True)
    configure_training(temporal)
    temporal.add_argument("--input", type=Path, required=True)
    temporal.add_argument("--batch-size", type=int, default=128)
    temporal.add_argument("--hidden", type=int, default=128)
    temporal.add_argument("--heads", type=int, default=4)
    temporal.add_argument("--ranking-weight", type=float, default=0.0)
    temporal.add_argument("--ranking-margin", type=float, default=0.2)
    temporal.add_argument("--ranking-temperature", type=float, default=1.0)
    temporal.add_argument("--contextual", action="store_true", help="Self-attend over history before cross-attention")
    assess = command("eval-association", evaluate_association, "Evaluate on held-out MOT candidates", device=True)
    assess.add_argument("--input", type=Path, required=True)
    assess.add_argument("--checkpoint", type=Path, required=True)
    assess.add_argument("--batch-size", type=int, default=8192)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        result = args.handler(args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"drivesense learning: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result if isinstance(result, dict) else {"output": str(result or args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
