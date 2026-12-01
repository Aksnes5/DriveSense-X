"""Explicit research commands. Importing V2 never starts an experiment."""
from argparse import ArgumentParser
from pathlib import Path

from ..core import load_config
from ..datasets.common import json_line, read_json, write_json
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
    profile = CostProfile.calibrate([CostMeasurement(**row) for row in records["measurements"]], signature,
                                    kind=args.kind)
    write_json(args.output, profile.to_dict())
    return {"output": str(args.output), "kind": profile.kind}


def parser():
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

    profile = commands.add_parser("profile-cost", help="Calibrate a conservative batch-cost table")
    for option in ("config", "measurements", "output"):
        profile.add_argument(f"--{option}", type=Path, required=True)
    profile.add_argument("--kind", choices=("measured", "synthetic"), required=True)
    profile.set_defaults(handler=profile_cost)
    return cli


def main():
    args = parser().parse_args()
    print(json_line(args.handler(args)))


if __name__ == "__main__":
    main()
