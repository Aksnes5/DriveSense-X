"""Paired sensitivity and service trade-offs from completed passage runs.

This secondary analysis reads the validated shards. It does not refit a policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from drivesense.datasets.common import write_json
from scripts.smart_transport.passage_endurance import ARMS, PROFILES
from scripts.smart_transport.passage_study import digest, read_row
from scripts.smart_transport.report_passage import collect, interval, validate_protocol
from scripts.smart_transport.report_signal_study import LABELS, paired_stats
from scripts.smart_transport.signal_study import SCENARIOS


def bootstrap(n, profile):
    if n < 2:
        raise ValueError("At least two paired seeds required")
    rng = np.random.default_rng([69072, SCENARIOS.index(profile)])
    return rng.integers(0, n, (4000, n))


def sensitivity(groups, profile):
    """Compute total and relative changes on the same requested arrivals."""
    idx = bootstrap(len(groups), profile)
    results = {}
    for change in ("loss", "miss", "slow"):
        def values(condition, arm):
            return np.array([g[condition]["arms"][arm]["delay_s"] for g in groups])

        passage = values(change, "passage") - values("nominal", "passage")
        clear = values(change, "clear") - values("nominal", "clear")
        fixed = values(change, "fixed") - values("nominal", "fixed")
        if change != "slow" and np.any(fixed):
            raise ValueError("Fixed signal cannot depend on observation faults")
        if change == "miss" and np.any(clear):
            raise ValueError("Local detector cannot affect the no-extension baseline")
        results[change] = {
            "passage": paired_stats(passage, idx),
            "clear": paired_stats(clear, idx),
            "relative": paired_stats(passage-clear, idx),
            "fixed": paired_stats(fixed, idx),
        }
    return results


def directional(rows, profile):
    """Record joint outcomes instead of inferring joint wins from separate means."""
    idx = bootstrap(len(rows), profile)
    result = {}
    for a, b in (("passage", "clear"), ("passage25", "passage"), ("passage25", "clear25")):
        def change(metric):
            return np.array([r[a][metric] - r[b][metric] for r in rows])

        ns, ew, mean = change("ns_s"), change("ew_s"), change("delay_s")
        if not np.isfinite(np.r_[ns, ew, mean]).all():
            raise ValueError("Nonfinite directional data")
        both = (ns < -1e-9) & (ew < -1e-9)
        trade = (mean < -1e-9) & ((ns > 1e-9) | (ew > 1e-9))
        both_worse = (ns > 1e-9) & (ew > 1e-9)
        if np.any(both & (mean >= 0)) or np.any(both_worse & (mean <= 0)):
            raise ValueError("Aggregate improvement contradicts both directions")
        # The difference of the two within-seed contrasts keeps their covariance.
        interaction = None
        if a == "passage25" and b == "passage":
            interaction = paired_stats(mean-np.array([r["clear25"]["delay_s"]-r["clear"]["delay_s"]
                                                      for r in rows]), idx)
        result[a+"-"+b] = dict(both=int(both.sum()), trade=int(trade.sum()),
                               both_worse=int(both_worse.sum()), overall=paired_stats(mean, idx),
                               ns=paired_stats(ns, idx), ew=paired_stats(ew, idx),
                               limit_interaction=interaction)
    return result


def analyze(source):
    faults, service = {}, {}
    for p in SCENARIOS:
        root = source / ("robustness-"+p) / "stress"
        spec = json.loads((root / "protocol.json").read_text())
        validate_protocol(spec)
        if spec["profiles"] != [p] or spec["seeds"] != list(range(5000, 5256)):
            raise ValueError("Unexpected fault study seeds or profile")
        faults[p] = sensitivity([g for _, _, g in collect(root, spec)], p)
    for p in PROFILES:
        root = source / ("endurance-"+p) / "endurance"
        spec = json.loads((root / "protocol.json").read_text())
        if spec["profiles"] != [p] or spec["seeds"] != list(range(7000, 7256)):
            raise ValueError("Unexpected endurance seeds or profile")
        signature = digest(spec)
        rows = [read_row(root / p / f"{seed}.json", signature, "nominal", p, seed, ARMS)["arms"]
                for seed in spec["seeds"]]
        service[p] = directional(rows, p)
    return dict(faults=faults, service=service)


def markdown(data):
    lines = ["# Paired sensitivity and directional outcomes", "",
             "These are secondary analyses of the completed SUMO runs. All contrasts are computed "
             "within the same arrival seed first. Intervals are pointwise 95% percentile intervals "
             "from 4,000 resamples of the 256 paired seeds in each profile.", "",
             "## How much does degraded sensing change trip loss?", "",
             "Values are seconds. The first two columns subtract nominal performance for the same "
             "controller. Relative change subtracts the clear change from the passage change. "
             "Positive relative change means the additional sensor strategy lost ground. "
             "A speed cap changes traffic dynamics and is included as a separate sensitivity test.", ""]
    for key, title in [("loss", "Roadside object loss from 10% to 50%"),
                       ("miss", "Half of local positive observations missed in expectation"),
                       ("slow", "Vehicle speed limited to 10 m/s")]:
        lines += ["### "+title, "", "| Profile | Passage change | Clear change | Relative change |",
                  "|---|---:|---:|---:|"]
        for profile, stats in data["faults"].items():
            cells = " | ".join(interval(stats[key][m]) for m in ("passage", "clear", "relative"))
            lines.append(f"| {LABELS[profile]} | {cells} |")
        lines.append("")
    lines += ["## Who benefits over 30 minutes?", "",
              "Counts out of 256. Trade-off counts trials with lower mean trip loss but an increase "
              "for one direction. Both better counts strictly lower loss in each direction. "
              "These events are disjoint. Overall wins also include any improvement with a tie on one side.", ""]
    for key in ("passage-clear", "passage25-passage", "passage25-clear25"):
        lines += ["### "+key.replace("-", " minus "), "",
                  "| Profile | Overall wins | Both better | Trade-off | Both worse |",
                  "|---|---:|---:|---:|---:|"]
        for p, stats in data["service"].items():
            r = stats[key]
            lines.append(f'| {LABELS[p]} | {r["overall"]["wins"]} | {r["both"]} | {r["trade"]} | {r["both_worse"]} |')
        lines.append("")
    lines += ["## Interaction with the green limit", "",
              "Change in mean loss when reducing the cap from 45 to 25 s with passage sensing, "
              "minus the same change under clear. Negative values favor shortening the cap more "
              "with passage sensing than without it.", "", "| Profile | Interaction (s) |", "|---|---:|"]
    for p, stats in data["service"].items():
        lines.append(f'| {LABELS[p]} | {interval(stats["passage25-passage"]["limit_interaction"])} |')
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.input)
    write_json(args.output / "sensitivity.json", result)
    report = markdown(result)
    (args.output / "sensitivity.md").write_text(report, encoding="utf-8")
    print("BEGIN sensitivity")
    print(report)
    print("END sensitivity")
