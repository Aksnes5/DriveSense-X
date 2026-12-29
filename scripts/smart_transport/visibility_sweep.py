"""Vary the visible queue length independently of the control rule.

The 4-slot run doubles as an independent replay check against the main study.
Other sensor parameters, arrivals, observation draws and green limits are fixed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import QueueChannel
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.signal_study import SCENARIOS, generate_demand, run_arm

SLOTS = (2, 4, 5, 6, 8, 12)


def sweep_one(job):
    scenario, seed = job
    cfg = IntersectionConfig(seed=seed, dt_s=.5)
    demand = generate_demand(cfg, scenario)
    entries = {}
    for slots in SLOTS:
        row = run_arm(cfg, demand, "ego", QueueChannel(visible_slots=slots))
        if slots <= 5 and row["pressure_ends"]:
            raise AssertionError("Pressure switch below the six-slot threshold")
        entries[str(slots)] = {k: row[k] for k in (
            "phase_sha256", "mean_s", "p95_s", "queue_mae", "pressure_ends", "worst_approach_s",
        )}
    return dict(scenario=scenario, seed=seed, measurements=entries)


def run_sweep(path, seeds, scenarios, workers):
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique nonnegative seeds")
    if not scenarios or len(set(scenarios)) != len(scenarios) or not set(scenarios) <= set(SCENARIOS):
        raise ValueError("Invalid profiles")
    jobs = [(profile, seed) for profile in scenarios for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(sweep_one, jobs), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} seed-profile pairs", flush=True)
    write_json(path, dict(slots=list(SLOTS), seeds=list(seeds), scenarios=list(scenarios), results=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    args = parser.parse_args()
    run_sweep(args.output, range(args.first_seed, args.first_seed+args.count), args.profiles, args.workers)
