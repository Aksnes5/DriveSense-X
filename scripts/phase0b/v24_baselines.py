"""Prepare existing BoxMOT motion controls for the fixed MOT cache contract."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import detector_contract
from drivesense.core import load_config
from drivesense.datasets.common import write_json
from scripts.phase0b.v23_sequences import fixed_mot


def prepare(config, source, kind, output):
    if kind not in ("bytetrack", "ocsort"):
        raise ValueError("Use the existing explicit ReID protocol for BoT-SORT")
    if output.exists():
        raise ValueError("Choose a new baseline config")
    cfg = load_config(config)
    fixed_mot(cfg)
    c = asdict(cfg)
    c.update(tracker_kind=kind, device="cpu", run_profile="baseline", event_audit=False,
             tracker={}, baseline_config={}, baseline_weights=None, encoder_checkpoint=None,
             association_checkpoint=None, refresh_encoder_checkpoint=None, refresh_interval=0, v2={})
    c["detector"]["weights"] = None
    write_json(output, c)
    args = Namespace(source=source, source_kind="mot")
    if detector_contract(cfg, args) != detector_contract(load_config(output), args):
        raise ValueError("External control changed the fixed detector contract")


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("base", "source", "output"):
        cli.add_argument(f"--{key}", type=Path, required=True)
    cli.add_argument("--tracker", choices=("bytetrack", "ocsort"), required=True)
    args = cli.parse_args()
    prepare(args.base, args.source, args.tracker, args.output)


if __name__ == "__main__":
    main()
