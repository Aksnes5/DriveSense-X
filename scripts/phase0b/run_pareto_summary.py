#!/usr/bin/env python3
"""Scan a Phase 0B matrix output directory and emit automated Pareto frontier CSV/JSON."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.v2.pareto import (
    CAUSAL_ONLINE,
    OFFLINE_DIAGNOSTIC,
    analyze_pareto,
    load_arm_record,
    write_pareto_report,
)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing <arm>.runtime.json and <arm>.mot.json")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    arms = []
    for runtime_file in sorted(run_dir.glob("*.runtime.json")):
        arm_id = runtime_file.name[:-len(".runtime.json")]
        mot_file = run_dir / f"{arm_id}.mot.json"
        road_file = run_dir / f"{arm_id}.road_service.json"
        category = OFFLINE_DIAGNOSTIC if ("random" in arm_id or "oracle" in arm_id) else CAUSAL_ONLINE
        arms.append(load_arm_record(
            arm_id,
            runtime_path=runtime_file,
            mot_path=mot_file if mot_file.is_file() else None,
            road_service_path=road_file if road_file.is_file() else None,
            arm_category=category,
        ))
    if not arms:
        parser.error(f"No *.runtime.json files found in {run_dir}")
    report = analyze_pareto(arms)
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
