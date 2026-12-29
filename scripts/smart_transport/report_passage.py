"""Validate a complete passage experiment and render paired SUMO results offline."""
import argparse
import csv
from dataclasses import asdict
import json
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from drivesense.datasets.common import atomic_file, write_json
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import CONDITIONS, SETTINGS, SOURCES, digest, read_row
from scripts.smart_transport.report_signal_study import LABELS, paired_stats
from scripts.smart_transport.signal_study import SCENARIOS, generate_demand

METRICS = ("delay_s", "p95_s", "stopped_s", "insertion_s", "ns_s", "ew_s", "slow_side_s",
           "over60", "green_ends")
CONTRASTS = ("delay_s", "p95_s", "slow_side_s", "over60")
TITLES = {
    "nominal": "Nominal sensing",
    "loss": "50% roadside object loss",
    "miss": "50% missed local presence samples",
    "outage": "Complete local detector outage",
    "slow": "Vehicle speed cap of 10 m/s",
}


def validate_protocol(protocol):
    for key, choices in (("profiles", SCENARIOS), ("conditions", CONDITIONS)):
        labels = protocol[key]
        if not labels or len(labels) != len(set(labels)) or not set(labels) <= set(choices):
            raise ValueError(f"Invalid {key}")
    seeds, arms = protocol["seeds"], protocol["arms"]
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("Invalid seed list")
    if not {"fixed", "clear", "passage"} <= set(arms) <= set(SETTINGS):
        raise ValueError("Required passage study arms missing or unknown")
    for key, settings in arms.items():
        if settings != (asdict(SETTINGS[key]) if SETTINGS[key] else None):
            raise ValueError("Unexpected controller settings")
    if set(protocol["source"]) != set(SOURCES):
        raise ValueError("Missing experiment source hashes")


def validate_arm(row, ns, ew, *, duration_s=360.):
    if (min(ns, ew) < 1 or row["vehicles"] != ns + ew or type(row["green_ends"]) is not int
            or row["green_ends"] > int((duration_s+4)/14) or row["over60"] > 1
            or not all(isfinite(row[k]) and row[k] >= 0 for k in METRICS)):
        raise ValueError("Invalid trip count, metric or phase count")
    expected = (ns*row["ns_s"] + ew*row["ew_s"]) / (ns+ew)
    if (not isclose(row["delay_s"], expected, abs_tol=1e-8)
            or row["insertion_s"] > row["delay_s"] + 1e-8
            or row["slow_side_s"] != max(row["ns_s"], row["ew_s"])
            or abs(row["over60"]*(ns+ew) - round(row["over60"]*(ns+ew))) > 1e-7):
        raise ValueError("Directional means or trip fractions do not reconcile")


def validate_controls(group):
    if "outage" in group:
        rows = group["outage"]["arms"]
        for arm in rows:
            if SETTINGS[arm] and SETTINGS[arm].zone_m and rows[arm] != rows["clear"]:
                raise ValueError("Outage changed fallback timing")
    standard = [row for condition, row in group.items() if condition != "slow"]
    if standard:
        for row in standard[1:]:
            if (row["route_sha256"] != standard[0]["route_sha256"]
                    or row["arms"]["fixed"] != standard[0]["arms"]["fixed"]):
                raise ValueError("Route or fixed control drifted")
    unaffected = [row for k, row in group.items() if k in ("nominal", "miss", "outage")]
    for row in unaffected[1:]:
        for arm in ("clear", "debounce"):
            if arm in row["arms"] and row["arms"][arm] != unaffected[0]["arms"][arm]:
                raise ValueError("An unaffected control changed")


def collect(root, protocol):
    signature = digest(protocol)
    arms = protocol["arms"]
    for profile in protocol["profiles"]:
        for seed in protocol["seeds"]:
            demand = generate_demand(IntersectionConfig(dt_s=.5, seed=seed), profile)
            ns, ew = (int(sum(demand["arrivals_"+side])) for side in ("ns", "ew"))
            group = {}
            for condition in protocol["conditions"]:
                path = root / condition / profile / f"{seed}.json"
                row = read_row(path, signature, condition, profile, seed, arms)
                for metrics in row["arms"].values():
                    validate_arm(metrics, ns, ew)
                group[condition] = row
            validate_controls(group)
            yield profile, seed, group


def summarize(rows, profile):
    rng = np.random.default_rng([128357, SCENARIOS.index(profile)])
    indices = rng.integers(0, len(rows), size=(4000, len(rows)))
    samples = {arm: {m: np.array([r[arm][m] for r in rows]) for m in METRICS} for arm in rows[0]}
    means = {a: {m: float(v.mean()) for m, v in metrics.items()} for a, metrics in samples.items()}
    changes = {ref: {m: paired_stats(samples["passage"][m]-samples[ref][m], indices)
                     for m in CONTRASTS} for ref in samples if ref != "passage"}
    return dict(arms=means, changes=changes, vehicles=sum(r["fixed"]["vehicles"] for r in rows))


def interval(stat):
    return f'{stat["delta"]:+.2f} [{stat["low"]:+.2f}, {stat["high"]:+.2f}]'


def markdown(report):
    p = report["protocol"]
    seeds = p["seeds"]
    seed_label = (f"{seeds[0]}–{seeds[-1]}" if seeds == list(range(seeds[0], seeds[-1]+1))
                  else "see protocol.json")
    lines = ["# Local passage actuation", "",
             f'{p["engine"]} · {len(seeds)} paired seeds per profile ({seed_label}) · '
             f'{report["trips"]:,} scheduled trips per arm across conditions.', "",
             "See the [protocol](PASSAGE_PROTOCOL.md) for assumptions, controls and commands. "
             "Each entry compares the 25 m / 1 s detector with the named reference. "
             "Negative changes favor passage actuation. Intervals are pointwise paired "
             "95% bootstrap intervals over 4,000 seed resamples. Wins and ties compare with clear.", ""]
    for condition, profiles in report["results"].items():
        lines += ["## "+TITLES[condition], "",
                  "| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |",
                  "|---|---:|---:|---:|---:|"]
        for name, summary in profiles.items():
            c = summary["changes"]["clear"]["delay_s"]
            f = summary["changes"]["fixed"]["delay_s"]
            lines.append(f'| {LABELS[name]} | {interval(c)} | {interval(f)} | {c["wins"]} | {c["ties"]} |')
        lines += ["", "The table below reports mean trip loss, per-seed 95th percentile, "
                  "directional means, mean of the slower direction in each run, share over 60 s "
                  "and green endings in the first 360 s. Each seed has equal weight.", "",
                  "| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name, summary in profiles.items():
            for a, r in summary["arms"].items():
                lines.append(f'| {LABELS[name]} | {a} | {r["delay_s"]:.2f} | {r["p95_s"]:.2f} | '
                             f'{r["ns_s"]:.2f} | {r["ew_s"]:.2f} | {r["slow_side_s"]:.2f} | '
                             f'{r["over60"]:.2%} | {r["green_ends"]:.2f} |')
        lines.append("")
        if "debounce" in p["arms"]:
            lines += ["| Demand | Δ vs queue-only debounce (s) | Δ P95 vs clear (s) |",
                      "|---|---:|---:|"]
            for name, summary in profiles.items():
                ch = summary["changes"]
                lines.append(f'| {LABELS[name]} | {interval(ch["debounce"]["delay_s"])} | '
                             f'{interval(ch["clear"]["p95_s"])} |')
            lines.append("")
    lines += ["Clear denotes fused bounded-exhaustive timing without extension. Fixed uses "
              "30 s greens. Loss equals SUMO timeLoss plus departure delay and includes "
              "the full clearing period. These are simulated trips on a single generated junction."]
    return "\n".join(lines)+"\n"


def report(root, output):
    protocol = json.loads((root / "protocol.json").read_text())
    validate_protocol(protocol)
    arms = protocol["arms"]
    table = {c: {p: [] for p in protocol["profiles"]} for c in protocol["conditions"]}
    with atomic_file(output / "passage_runs.csv") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["profile", "seed", "condition", "arm", "vehicles", *METRICS])
        for profile, seed, group in collect(root, protocol):
            for condition, trial in group.items():
                table[condition][profile].append(trial["arms"])
                for arm in arms:
                    row = trial["arms"][arm]
                    writer.writerow([profile, seed, condition, arm, row["vehicles"], *[row[m] for m in METRICS]])
    results = {c: {p: summarize(rows, p) for p, rows in profiles.items()} for c, profiles in table.items()}
    trips = sum(r["vehicles"] for group in results.values() for r in group.values())
    summary = dict(protocol=protocol, results=results, trips=trips)
    write_json(output / "passage_summary.json", summary)
    with atomic_file(output / "PASSAGE.md") as handle:
        handle.write(markdown(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    report(options.study, options.output)
