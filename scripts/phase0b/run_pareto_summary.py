#!/usr/bin/env python3
"""Scan one or more Phase 0B run-experiments output directories and emit Pareto frontier CSV/JSON."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.v2.pareto import (
    DEFAULT_OBJECTIVES,
    analyze_pareto,
    load_arms_from_run_dir,
    write_pareto_report,
)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True,
                        help="One or more run-experiments output directories containing results.json / *.mot.json")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--objective", action="append", default=None, help="metric:max or metric:min")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    arms = []
    seen = set()
    for run_dir in args.run_dir:
        for arm in load_arms_from_run_dir(run_dir):
            if arm["arm_id"] not in seen:
                arms.append(arm)
                seen.add(arm["arm_id"])
    if not arms:
        raise ValueError(f"No passed experiment arms found in {args.run_dir}")
    objectives = DEFAULT_OBJECTIVES
    if args.objective:
        parsed = []
        for raw in args.objective:
            metric, _, direction = raw.partition(":")
            if direction not in ("max", "min"):
                raise ValueError(f"Invalid --objective '{raw}'")
            parsed.append((metric, direction))
        objectives = tuple(parsed)
    report = analyze_pareto(arms, objectives=objectives, tolerance=args.tolerance)
    write_pareto_report(report, json_path=args.output_json, csv_path=args.output_csv)
    print(json.dumps({
        "arm_count": report["arm_count"],
        "frontier_causal_online": report["frontier_causal_online"],
        "frontier_all": report["frontier_all"],
        "output_json": str(args.output_json),
        "output_csv": str(args.output_csv),
    }, indent=2))


if __name__ == "__main__":
    main()
