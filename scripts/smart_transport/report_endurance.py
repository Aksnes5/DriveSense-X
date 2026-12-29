"""Audit long-run trips and separate maximum-green effects from presence sensing."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from drivesense.datasets.common import atomic_file, write_json
from scripts.smart_transport.passage_endurance import ARMS, BLOCKS, schedule
from scripts.smart_transport.passage_study import digest, read_row
from scripts.smart_transport.report_passage import METRICS, interval, validate_arm
from scripts.smart_transport.report_signal_study import LABELS, paired_stats
from scripts.smart_transport.signal_study import SCENARIOS

PAIRS = (("passage25", "passage"), ("clear25", "clear"), ("passage", "matched_gap"),
         ("passage", "clear"), ("passage25", "clear25"), ("passage", "fixed"), ("passage25", "fixed"))
OBSERVABLES = ("delay_s", "ns_s", "ew_s", "p95_s", "slow_side_s", "over60")


def validate(spec):
    seed, profiles = spec["seeds"], spec["profiles"]
    expected = {name: dict(mode=mode, max_green_s=limit,
                           detector=asdict(settings) if settings else None)
                for name, (mode, limit, settings) in ARMS.items()}
    if (spec["blocks"] != BLOCKS or spec["conditions"] != ["nominal"] or spec["arms"] != expected
            or not seed or len(set(seed)) != len(seed) or any(type(x) is not int or x < 0 for x in seed)
            or not profiles or len(set(profiles)) != len(profiles) or not set(profiles) <= set(SCENARIOS)):
        raise ValueError("Unexpected endurance study design")


def summarize(rows, profile):
    rng = np.random.default_rng([78901, SCENARIOS.index(profile)])
    indices = rng.integers(0, len(rows), size=(4000, len(rows)))
    data = {a: {m: np.array([r[a][m] for r in rows]) for m in METRICS} for a in ARMS}
    means = {a: {m: float(values.mean()) for m, values in metrics.items()} for a, metrics in data.items()}
    contrasts = {a+"-"+b: {m: paired_stats(data[a][m]-data[b][m], indices) for m in OBSERVABLES}
                 for a, b in PAIRS}
    return dict(arms=means, changes=contrasts, trips=sum(r["fixed"]["vehicles"] for r in rows))


def markdown(spec, results):
    trips = sum(r["trips"] for r in results.values())
    seeds = spec["seeds"]
    lines = ["# Continuous signal operation for 30 minutes", "",
             f'{spec["engine"]} · {len(seeds)} paired seeds per profile · {trips:,} scheduled trips per arm.', "",
             "See the [design](PASSAGE_ENDURANCE_PLAN.md). Each difference is the first arm minus "
             "the second. Negative values favor the first arm. Brackets show pointwise 95% intervals "
             "from 4,000 paired bootstrap draws over complete seeds. Delays are in seconds.", "",
             "Clear uses stopped observations without extension. Passage adds the moving presence bit. "
             "Both use a 45 s maximum unless their name ends in 25. Matched_gap applies a 1 s "
             "quiet timer to queue counts alone. Fixed uses 30 s greens.", ""]
    for name, group in results.items():
        lines.extend(["## "+LABELS[name], "",
                      "| Arm | Mean | NS | EW | P95 | Slower side | >60 s | Ends |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for arm, row in group["arms"].items():
            lines.append(f'| {arm} | {row["delay_s"]:.2f} | {row["ns_s"]:.2f} | {row["ew_s"]:.2f} | '
                         f'{row["p95_s"]:.2f} | {row["slow_side_s"]:.2f} | {row["over60"]:.2%} | '
                         f'{row["green_ends"]:.2f} |')
        lines.extend(["", "| Contrast | Δ mean | Δ NS | Δ EW | Δ P95 |",
                      "|---|---:|---:|---:|---:|"])
        for key, stats in group["changes"].items():
            values = " | ".join(interval(stats[m]) for m in ("delay_s", "ns_s", "ew_s", "p95_s"))
            lines.append(f'| {key.replace("-", " minus ")} | {values} |')
        lines.append("")
    lines += ["Means and within-run P95 values receive equal seed weight. Green ends count only "
              "the 1,800 s demand window. Trip losses include clearing and delayed entry. "
              "These are simulator-specific outcomes, with no measurement of field performance."]
    return "\n".join(lines)+"\n"


def report(root, output):
    spec = json.loads((root / "protocol.json").read_text())
    validate(spec)
    signature = digest(spec)
    results = {}
    with atomic_file(output / "endurance_runs.csv") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["profile", "seed", "arm", "vehicles", *METRICS])
        for profile in spec["profiles"]:
            rows = []
            for seed in spec["seeds"]:
                path = root / profile / f"{seed}.json"
                row = read_row(path, signature, "nominal", profile, seed, ARMS)
                cfg, demand = schedule(seed, profile)
                ns, ew = (int(sum(demand["arrivals_"+side])) for side in ("ns", "ew"))
                for arm, metrics in row["arms"].items():
                    validate_arm(metrics, ns, ew, duration_s=cfg.duration_s)
                    writer.writerow([profile, seed, arm, metrics["vehicles"], *[metrics[m] for m in METRICS]])
                rows.append(row["arms"])
            results[profile] = summarize(rows, profile)
    write_json(output / "endurance_summary.json", dict(protocol=spec, results=results))
    with atomic_file(output / "ENDURANCE.md") as handle:
        handle.write(markdown(spec, results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.study, args.output)
