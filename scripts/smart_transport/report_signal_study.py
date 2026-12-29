"""Validate paired evidence and render per-scenario summaries and uncertainty."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from drivesense.datasets.common import atomic_file, write_json
from scripts.smart_transport.signal_study import ARMS, SCENARIOS, read_trial
from scripts.smart_transport.visibility_sweep import SLOTS

METRICS = ("queue_mae", "accrued_s", "mean_s", "p95_s", "over_60_pct", "worst_approach_s",
           "clearance_s", "pressure_ends", "empty_ends", "limit_ends", "green_ends",
           "left_at_cut", "drain_s")
DELTAS = ("mean_s", "p95_s", "over_60_pct", "worst_approach_s")
PAIRS = (
    ("fused", "ego"),
    ("fused_clear", "fused"),
    ("fused_clear", "ego"),
    ("exact_clear", "exact"),
    ("ego", "cap4"),
)
LABELS = {
    "tidal": "Demand swaps direction",
    "light": "Light demand",
    "balanced": "Balanced demand",
    "uneven": "Uneven demand",
    "platoons": "Alternating platoons",
    "overload": "Oversaturated demand",
}


def paired_stats(delta, indices):
    """Resample whole paired runs, keeping all vehicles within a seed together."""
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 1 or len(delta) != indices.shape[1] or not np.isfinite(delta).all():
        raise ValueError("Require one finite paired difference per seed")
    means = delta[indices].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(delta=float(delta.mean()), low=float(lo), high=float(hi),
                wins=int((delta < -1e-9).sum()), ties=int((np.abs(delta) <= 1e-9).sum()))


def validate_row(row):
    arms = row["arms"]
    if set(arms) != set(ARMS) or len({a["arrivals"] for a in arms.values()}) != 1:
        raise ValueError("Paired arms must share demand")
    if arms["cap4"]["phase_sha256"] != arms["exact_clear"]["phase_sha256"]:
        raise ValueError("Capped-reference phase mismatch")
    for a in arms.values():
        if not a["cleared"] or a["arrivals"] <= 0 or not np.isfinite([a[m] for m in METRICS]).all():
            raise ValueError("Cannot pool censored, empty or nonfinite trials")
        approaches = a["approaches"].values()
        if sum(d["arrivals"] for d in approaches) != a["arrivals"] or any(d["unserved"] for d in approaches):
            raise ValueError("Per-approach demand accounting mismatch")
        total = sum(d["arrivals"] * (d["mean_s"] or 0) for d in approaches)
        if abs(total - a["mean_s"]*a["arrivals"]) > 1e-6:
            raise ValueError("Per-approach and pooled delay disagree")


def _visibility_index(data, protocol):
    if (data["slots"] != list(SLOTS) or data["seeds"] != protocol["seeds"]
            or data["scenarios"] != protocol["scenarios"] or protocol["channel"]["visible_slots"] != 4):
        raise ValueError("Incompatible visibility sweep or nonstandard baseline")
    index = {}
    fields = {"phase_sha256", "mean_s", "p95_s", "queue_mae", "pressure_ends", "worst_approach_s"}
    for row in data["results"]:
        key = (row["scenario"], row["seed"])
        if key in index or set(row["measurements"]) != {str(n) for n in SLOTS}:
            raise ValueError("Duplicate or incomplete visibility record")
        for slots, point in row["measurements"].items():
            if set(point) != fields or not np.isfinite([point[m] for m in fields - {"phase_sha256"}]).all():
                raise ValueError("Invalid visibility metrics")
            if int(slots) <= 5 and point["pressure_ends"]:
                raise ValueError("Unexpected pressure trigger at low visibility")
        index[key] = row["measurements"]
    expected = {(s, seed) for s in protocol["scenarios"] for seed in protocol["seeds"]}
    if set(index) != expected:
        raise ValueError("Incomplete visibility seed pairing")
    return index


def _aggregate(rows, profile, bootstrap_draws, visibility):
    n = len(rows)
    rng = np.random.default_rng([46811, SCENARIOS.index(profile)])
    indices = rng.integers(0, n, (bootstrap_draws, n))
    summary = {}
    for name in ARMS:
        arms = [r["arms"][name] for r in rows]
        stats = {m: float(np.mean([a[m] for a in arms])) for m in METRICS}
        for direction in ("NS", "EW"):
            waits = [a["approaches"][direction]["mean_s"] for a in arms]
            waits = [w for w in waits if w is not None]
            stats[direction] = float(np.mean(waits)) if waits else None
            stats[direction + "_runs"] = len(waits)
        summary[name] = stats
    comparisons = {}
    for candidate, reference in PAIRS:
        comparisons[candidate + "-" + reference] = {
            metric: paired_stats([r["arms"][candidate][metric] - r["arms"][reference][metric]
                                  for r in rows], indices)
            for metric in DELTAS
        }
    sweep = {}
    if visibility:
        measured = [visibility[(profile, r["seed"])] for r in rows]
        for r, data in zip(rows, measured):
            if any(r["arms"]["ego"][k] != value for k, value in data["4"].items()):
                raise ValueError("Independent four-slot replay disagrees")
        for slots in SLOTS:
            points = [data[str(slots)] for data in measured]
            stats = {m: float(np.mean([p[m] for p in points]))
                     for m in ("mean_s", "p95_s", "queue_mae", "pressure_ends", "worst_approach_s")}
            stats["vs_four"] = paired_stats([p["mean_s"] - r["arms"]["ego"]["mean_s"]
                                              for p, r in zip(points, rows)], indices)
            sweep[str(slots)] = stats
    return dict(arms=summary, contrasts=comparisons, visibility=sweep)


def build_report(root, *, sweep=None, bootstrap_draws=4000):
    protocol = json.loads((root / "protocol.json").read_text())
    seeds, profiles = protocol["seeds"], protocol["scenarios"]
    if (protocol["version"] != 1 or protocol["arms"] != list(ARMS) or not seeds or len(seeds) != len(set(seeds))
            or not profiles or len(set(profiles)) != len(profiles) or not set(profiles) <= set(SCENARIOS)
            or bootstrap_draws < 1):
        raise ValueError("Invalid experiment manifest or resampling count")
    visibility = _visibility_index(json.loads(sweep.read_text()), protocol) if sweep else None
    scenarios = {}
    records = []
    for profile in profiles:
        rows = [read_trial(root / profile / f"{seed}.json", protocol, profile, seed) for seed in seeds]
        for row in rows:
            validate_row(row)
            for name in ARMS:
                a = row["arms"][name]
                records.append(dict(scenario=profile, seed=row["seed"], arm=name,
                                    arrival_sha256=row["arrival_sha256"], phase_sha256=a["phase_sha256"],
                                    arrivals=a["arrivals"], **{m: a[m] for m in METRICS},
                                    ns_s=a["approaches"]["NS"]["mean_s"], ew_s=a["approaches"]["EW"]["mean_s"]))
        scenarios[profile] = _aggregate(rows, profile, bootstrap_draws, visibility)
    return dict(protocol=protocol, bootstrap_draws=bootstrap_draws, results=scenarios), records


def check_paired_channel_runs(primary, stress):
    """The channel contrast must reuse arrivals and unaffected control arms."""
    p, q = (json.loads((root / "protocol.json").read_text()) for root in (primary, stress))
    if {k: v for k, v in p.items() if k != "channel"} != {k: v for k, v in q.items() if k != "channel"}:
        raise ValueError("Mismatched experiment protocols")
    changed = [k for k in p["channel"] if p["channel"][k] != q["channel"][k]]
    if changed != ["loss"]:
        raise ValueError("Only per-object loss may vary")
    for profile in p["scenarios"]:
        for seed in p["seeds"]:
            a, b = (read_trial(root / profile / f"{seed}.json", protocol, profile, seed)
                    for root, protocol in ((primary, p), (stress, q)))
            if (a["arrival_sha256"] != b["arrival_sha256"]
                    or any(a["arms"][arm] != b["arms"][arm] for arm in ARMS if not arm.startswith("fused"))):
                raise ValueError(f"Control drift at {profile}/{seed}")


def _contrast(s):
    def signed(v):
        return "0.000" if abs(v) < .0005 else f"{v:+.3f}"
    return f"{signed(s['delta'])} [{signed(s['low'])}, {signed(s['high'])}]"


def markdown(report):
    p = report["protocol"]
    c = p["channel"]
    seeds = p["seeds"]
    n = len(seeds)
    lines = [
        "# Signal timing under limited visibility", "",
        f"Simulation · {len(p['scenarios'])} profiles · {n} paired seeds per profile · "
        f"{len(ARMS)} arms · {c['delay_s']*1000:g} ms delay · {c['loss']:.0%} loss · "
        f"{c['visible_slots']} onboard slots", "",
        "## What is being tested?", "",
        "With a nonempty green approach, the legacy cost-aware rule ends green early only if "
        "the opposing count exceeds the current count by more than 4.2 vehicles. "
        "With integer counts that requires at least six opposing vehicles. "
        "A four-slot sensor cannot activate this branch. It can still switch at 45 seconds, "
        "or after 10 seconds when the current count is zero and at least two are waiting opposite.", "",
        "The new bounded-exhaustive variant disables just that pressure trigger. "
        "The baseline using perfect counts capped at four and the new variant using full perfect "
        f"counts produced identical phase traces in all {len(p['scenarios'])*n:,} comparisons, "
        "including clearance of residual traffic. This equivalence applies to these thresholds "
        "and integer measurements. It does not equate noisy observations with perfect counts.", "",
        "## Main comparison", "",
        "Both arms use the same ID-free fusion pipeline. Each entry is the mean paired change "
        "(bounded-exhaustive minus cost-aware pressure) in seconds and its 95% bootstrap interval. "
        "Negative values indicate shorter waits. Wins count seeds with a lower mean delay.", "",
        "| Demand | Mean delay | P95 delay | Wins |",
        "|---|---:|---:|---:|",
    ]
    for profile, data in report["results"].items():
        pair = data["contrasts"]["fused_clear-fused"]
        lines.append(f"| {LABELS[profile]} | {_contrast(pair['mean_s'])} | "
                     f"{_contrast(pair['p95_s'])} | {pair['mean_s']['wins']}/{n} |")
    lines += [
        "", "## Reading the tables", "",
        "Fixed uses 30-second greens and exact counts for diagnostics only. Ego uses noisy onboard "
        "counts. Exact uses true counts. Cap4 clips true counts at four. Fused uses delayed onboard/roadside "
        "fusion. All adaptive arms retain the same minimum and maximum green times. "
        "Names ending in _clear use bounded-exhaustive timing. Other adaptive arms include the 4.2-vehicle margin.",
        "", "MAE counts vehicles per approach before discharge. Waits include every vehicle until service. "
        "P95 is computed within each run and averaged across seeds. NS and EW are directional mean waits. "
        "Slow side is the per-run maximum of the two directional means. Over 60 is the fraction waiting "
        "longer than a minute. Pressure ends and clearance seconds cover the 360-second demand window only.", "",
    ]
    for profile, data in report["results"].items():
        lines += [f"## {LABELS[profile]}", "",
                  "| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, a in data["arms"].items():
            lines.append(f"| {arm} | {a['queue_mae']:.2f} | {a['mean_s']:.2f} | {a['p95_s']:.2f} | "
                         f"{a['over_60_pct']:.2f}% | {a['worst_approach_s']:.2f} |")
        lines += ["", "| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |",
                  "|---|---:|---:|---:|---:|---:|"]
        for arm, a in data["arms"].items():
            ns, ew = ["n/a" if a[k] is None else f"{a[k]:.2f}" for k in ("NS", "EW")]
            lines.append(f"| {arm} | {ns} | {ew} | {a['pressure_ends']:.2f} | "
                         f"{a['clearance_s']:.2f} | {a['left_at_cut']:.2f} |")
        lines += ["", "Mean wait changes against the onboard-only cost-aware control", "",
                  f"- Fused with pressure {_contrast(data['contrasts']['fused-ego']['mean_s'])} s",
                  f"- Fused with bounded-exhaustive timing {_contrast(data['contrasts']['fused_clear-ego']['mean_s'])} s", ""]
        if data["visibility"]:
            lines += ["### Visibility sweep with original pressure rule", "",
                      "| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |",
                      "|---:|---:|---:|---:|---:|"]
            for slots, a in data["visibility"].items():
                lines.append(f"| {slots} | {a['queue_mae']:.2f} | {a['pressure_ends']:.2f} | "
                             f"{a['mean_s']:.2f} | {_contrast(a['vs_four'])} |")
            lines.append("")
    lines += [
        "## Scope and reproducibility", "",
        "Each direction uses independent Poisson arrivals in half-second ticks. The tidal profile "
        "uses the existing intersection simulator. The light, balanced, uneven and overload profiles "
        "use NS/EW rates of 0.10/0.10, 0.21/0.21, 0.36/0.06 and 0.30/0.30 vehicles per second. "
        "Platoons use alternating ten-second bursts at 0.84 vehicles per second per direction in a "
        "40-second cycle. Service during green is 0.55 vehicles per second. Each change includes "
        "three seconds of yellow and one second of all-red.", "",
        "After demand ends the controller keeps running with no new arrivals until both approaches empty. "
        f"The study rejects runs not cleared within {p['drain_limit_s']:g} extra seconds. "
        "FIFO waiting time must equal the integral of the post-service queue on every approach. "
        "The earlier pilot stopped at demand cutoff, so its numerical values are not directly comparable.", "",
        f"Each scenario uses equal seed weights and {report['bootstrap_draws']:,} paired seed resamples. "
        "Intervals are pointwise percentile intervals, not simultaneous guarantees. "
        "No independent vehicle sampling or pooling across scenarios is used. "
        "Queue errors are measured on each arm's own evolving state. They are not fixed-scene detector scores.", "",
        "The sensor model uses stationary queue slots, synchronized clocks, correct classes and independent "
        "per-object drops. Directional aggregate queues omit turns, lane changes, spillback and downstream "
        "capacity. Neither this study nor its phase-change rule evaluates pedestrian safety or real-world "
        "traffic lights. Results are simulations, not field measurements.", "",
    ]
    if report["results"][p["scenarios"][0]]["visibility"]:
        lines += ["Every four-slot visibility replay was checked against its original phase digest, "
                  "waits and sensor error before reporting.", ""]
    if list(seeds) == list(range(seeds[0], seeds[0] + n)):
        lines += [f"Seeds {seeds[0]}–{seeds[-1]}. NumPy {p['numpy']}, SciPy {p['scipy']}.", ""]
    return "\n".join(lines)


def export_report(output, report, records):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "signal_summary.json", report)
    with atomic_file(output / "signal_runs.csv") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with atomic_file(output / "SIGNAL_STUDY.md") as handle:
        handle.write(markdown(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--visibility", type=Path)
    parser.add_argument("--reference", type=Path, help="Check matching demand and controls against another loss level")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference:
        check_paired_channel_runs(args.reference, args.study)
    export_report(args.output, *build_report(args.study, sweep=args.visibility))
