"""Explicit research commands. Importing V2 never starts an experiment."""
from argparse import ArgumentParser
from pathlib import Path

from ..core import load_config
from ..datasets.common import digest_file, json_line, read_json, write_json
from .binding import cost_signature
from .value import CostMeasurement, CostProfile


def profile_cost(args):
    cfg = load_config(args.config)
    records = read_json(args.measurements)
    if not isinstance(records, dict) or records.get("kind") != args.kind:
        raise ValueError("Measurement source must explicitly declare measured or synthetic")
    signature = cost_signature(cfg)
    if records.get("signature") != signature:
        raise ValueError("Measurements do not identify this exact device/encoder configuration")
    if args.output.exists():
        raise ValueError("Choose a fresh crop-cost profile output")
    rows = [CostMeasurement(**row) for row in records["measurements"]]
    scope, capture = "declared_full_action", None
    if "protocol" in records or "scope" in records:
        from .cost_capture import CAPTURE_SCOPE, validate_capture_evidence

        validate_capture_evidence(records, rows)
        scope, capture = CAPTURE_SCOPE, digest_file(args.measurements)["sha256"]
    profile = CostProfile.calibrate(rows, signature, kind=args.kind, scope=scope, capture_sha256=capture)
    if capture and (records.get("sample_counts") != [list(row) for row in profile.sample_counts]
                    or records.get("p95_ms") != [list(row) for row in profile.p95_ms]):
        raise ValueError("Captured p95 or bin support differs from recalibration")
    write_json(args.output, profile.to_dict())
    return {"output": str(args.output), "kind": profile.kind}


def parser():
    from .cost_capture import add_arguments as add_cost_capture_arguments, capture_cost
    from .mining import add_commands
    from .value_mining import (add_value_mining_arguments, add_value_training_arguments,
                               mine_crop_value, train_crop_value)

    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    add_commands(commands)

    mine = commands.add_parser("mine-value", help="Construct tracker-isolated counterfactual labels")
    add_value_mining_arguments(mine)
    mine.set_defaults(handler=mine_crop_value)
    train = commands.add_parser("train-value", help="Fit crop value under an explicit training split")
    add_value_training_arguments(train)
    train.set_defaults(handler=train_crop_value)

    signature = commands.add_parser("cost-signature", help="Identify the allocated profiling environment")
    signature.add_argument("--config", type=Path, required=True)
    signature.set_defaults(handler=lambda arg: {"signature": cost_signature(load_config(arg.config))})

    capture = commands.add_parser("capture-cost", help="Measure scoped crop cost on a verified fixed detection cache")
    add_cost_capture_arguments(capture)
    capture.set_defaults(handler=capture_cost)

    profile = commands.add_parser("profile-cost", help="Calibrate a conservative batch-cost table")
    for option in ("config", "measurements", "output"):
        profile.add_argument(f"--{option}", type=Path, required=True)
    profile.add_argument("--kind", choices=("measured", "synthetic"), required=True)
    profile.set_defaults(handler=profile_cost)
    return cli


def printable(value):
    """Convert Path values (and containers of them) for JSON stdout."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): printable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [printable(item) for item in value]
    return value


def main():
    args = parser().parse_args()
    print(json_line(printable(args.handler(args))))


if __name__ == "__main__":
    main()
