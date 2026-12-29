"""Paired SUMO sensitivity check with demand and control-arm validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from drivesense.datasets.common import atomic_file, write_json
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.report_signal_study import LABELS, paired_stats
from scripts.smart_transport.signal_study import SCENARIOS, generate_demand
from scripts.smart_transport.sumo_signal_check import MODES

METRICS = ("delay_s", "p95_s", "stopped_s", "insertion_s", "green_ends")


def _index(data):
    seeds, profiles = data["seeds"], data["profiles"]
    if (not seeds or not profiles or len(set(seeds)) != len(seeds)
            or len(set(profiles)) != len(profiles) or not set(profiles) <= set(SCENARIOS)):
        raise ValueError("Invalid SUMO protocol")
    table = {}
    for trial in data["trials"]:
        profile, seed, rows = trial["profile"], trial["seed"], trial["arms"]
        key = (profile, seed)
        if key in table or set(rows) != set(MODES):
            raise ValueError("Duplicate SUMO pair or missing arm")
        cfg = IntersectionConfig(seed=seed, dt_s=.5)
        demand = generate_demand(cfg, profile)
        expected = int(sum(demand["arrivals_ns"]) + sum(demand["arrivals_ew"]))
        for arm in rows.values():
            nums = np.asarray([arm[k] for k in METRICS])
            if (arm["vehicles"] != expected or expected <= 0
                    or not np.isfinite(nums).all() or np.min(nums) < 0):
                raise ValueError(f"Invalid trip data for {key}")
        table[key] = rows
    if set(table) != {(p, s) for p in profiles for s in seeds}:
        raise ValueError("Incomplete SUMO trial matrix")
    return table


def compare(slots, positions):
    if slots.get("positions", False) or positions.get("positions") is not True:
        raise ValueError("Expected fixed-slot and measured-position runs, in that order")
    if any(slots[k] != positions[k] for k in ("seeds", "version", "profiles")):
        raise ValueError("Mismatched SUMO experiments")
    seeds = slots["seeds"]
    base, measured = _index(slots), _index(positions)
    for key in base:
        for arm in ("fixed", "ego"):
            if base[key][arm] != measured[key][arm]:
                raise ValueError(f"Unchanged {arm} control drifted for {key}")
    results = {}
    for profile in slots["profiles"]:
        rng = np.random.default_rng([41428, SCENARIOS.index(profile)])
        indices = rng.integers(0, len(seeds), size=(4000, len(seeds)))
        groups = {}
        for label, matrix in (("slots", base), ("positions", measured)):
            rows = [matrix[profile, seed] for seed in seeds]
            means = {arm: {key: float(np.mean([r[arm][key] for r in rows])) for key in METRICS}
                     for arm in MODES}
            changes = {}
            for arm, ref in (("fused_clear", "fused"), ("fused_clear", "ego"), ("fused", "ego"), ("fused_clear", "fixed")):
                changes[arm+"-"+ref] = paired_stats(
                    [row[arm]["delay_s"] - row[ref]["delay_s"] for row in rows], indices)
            groups[label] = dict(arms=means, changes=changes)
        groups["position_shift"] = paired_stats(
            [measured[profile, seed]["fused_clear"]["delay_s"] - base[profile, seed]["fused_clear"]["delay_s"]
             for seed in seeds], indices)
        results[profile] = groups
    return dict(version=slots["version"], seeds=seeds, results=results,
                vehicles_per_arm=sum(row["ego"]["vehicles"] for row in base.values()))


def _interval(stat):
    return f"{stat['delta']:+.3f} [{stat['low']:+.3f}, {stat['high']:+.3f}]"


def markdown(summary):
    seeds = summary["seeds"]
    n = len(seeds)
    lines = [
        "# Microscopic signal timing cross-check", "",
        f"{summary['version']} · {n} paired seeds per profile · "
        f"{summary['vehicles_per_arm']:,} scheduled trips per arm across profiles.", "",
        "Seed identifiers " + (f"{seeds[0]}–{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1]+1))
                               else ", ".join(map(str, seeds))) + ".", "",
        "## Measurement", "",
        "The generated junction has two perpendicular straight movements, one inbound lane per "
        "direction, 600 m approaches and 150 m exits. Vehicles enter at the upstream edge and "
        "follow SUMO car-following dynamics. Entry times are requested arrivals, not stop-line "
        "arrivals. The controller samples stopped vehicles every 0.5 s. "
        "The original 4.2-vehicle switching margin is frozen, not fitted to SUMO capacity.", "",
        "The slot variant uses equally spaced stopped vehicles for the measurement model. "
        "The position variant uses each halted vehicle's simulated distance from the stop line. "
        "Simulator IDs are used only to read lane state and verify trip completion. "
        "Matching uses noisy metric observations without shared IDs. Both variants assume correct "
        "halt classification, a shared coordinate frame, 500 ms latency and 10% object loss.", "",
        "Delay below is trip timeLoss plus departDelay in seconds. Stopped time is a separate "
        "diagnostic and is not added again. This endpoint differs from abstract FIFO waiting. "
        "The same arrival schedules generate different queues in the two simulators.", "",
        "## Change in mean delay under bounded-exhaustive control", "",
        "Both arms use fusion. Negative values favor bounded-exhaustive timing. "
        "Intervals are pointwise 95% paired bootstrap intervals over 4,000 resamples. "
        "Counts of wins and ties use the position variant.", "",
        "| Profile | Fixed slots | SUMO positions | Wins | Ties |",
        "|---|---:|---:|---:|---:|",
    ]
    for profile, result in summary["results"].items():
        a, b = [result[k]["changes"]["fused_clear-fused"] for k in ("slots", "positions")]
        lines.append(f"| {LABELS[profile]} | {_interval(a)} | {_interval(b)} | {b['wins']} | {b['ties']} |")
    lines += ["", "## Per-arm means with SUMO positions", ""]
    for profile, result in summary["results"].items():
        lines += [f"### {LABELS[profile]}", "",
                  "| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name in MODES:
            a = result["positions"]["arms"][name]
            lines.append(f"| {name} | " + " | ".join(f"{a[m]:.2f}" for m in METRICS) + " |")
        lines += ["", "Fused bounded-exhaustive vs onboard cost-aware delay "
                  + _interval(result["positions"]["changes"]["fused_clear-ego"]) + " s.", "",
                  "Fused bounded-exhaustive vs fixed-time delay "
                  + _interval(result["positions"]["changes"]["fused_clear-fixed"]) + " s.", "",
                  "Change from replacing fixed slots by simulated positions under bounded-exhaustive timing "
                  + _interval(result["position_shift"]) + " s.", ""]
    lines += [
        "## Audit and limits", "",
        "All requested IDs must finish exactly once. Runs fail on incomplete trips, collisions, "
        "teleports, or mismatched traffic light links. Both variants must have identical fixed-time "
        "and onboard-only results. Green ends cover only the first 360 seconds. Trip metrics include "
        "the clearing period. P95 is computed per seed then averaged.", "",
        "Fixed uses 30 s greens. Ego observes up to four stopped vehicles per approach. "
        "Fused uses both sensors with the original pressure rule. Fused_clear removes only the "
        "pressure-difference trigger. This generated network has no turning, pedestrians or "
        "downstream blockage. Its demand labels refer to the abstract experiment, not calibrated "
        "SUMO capacity. No real-world safety claim follows from these runs.", "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.slots.read_text()), json.loads(args.positions.read_text()))
    write_json(args.output / "sumo_summary.json", result)
    with atomic_file(args.output / "SIGNAL_SUMO.md") as handle:
        handle.write(markdown(result))
