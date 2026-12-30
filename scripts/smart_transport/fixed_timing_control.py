"""Fit symmetric fixed greens by profile, then test on disjoint SUMO arrivals."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import (
    LocalDetector, SETTINGS, digest, manifest, read_row, trip_details,
)
from scripts.smart_transport.report_passage import interval, validate_arm
from scripts.smart_transport.report_signal_study import LABELS, paired_stats
from scripts.smart_transport.signal_study import generate_demand, SCENARIOS
from scripts.smart_transport.sumo_signal_check import create_network, create_routes, run_sumo_arm


GREENS = tuple(range(10, 46, 5))
GRID = {str(g): g for g in GREENS}


def select_green(rows):
    """Minimize run-level mean loss, breaking exact ties toward shorter greens."""
    if not rows:
        raise ValueError("No calibration data")
    losses = {g: float(np.mean([r[str(g)]["delay_s"] for r in rows])) for g in GREENS}
    if not np.isfinite(list(losses.values())).all() or min(losses.values()) < 0:
        raise ValueError("Invalid calibration results")
    return min(GREENS, key=losses.get), losses


def _job(job):
    net, path, phase, profile, seed, timings, signature = job
    cfg = IntersectionConfig(dt_s=.5, seed=seed)
    demand = generate_demand(cfg, profile)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        routes = folder / "trips.rou.xml"
        expected = create_routes(routes, cfg, demand)
        rows = {}
        for arm, green in timings.items():
            tripfile = folder / (arm+".xml")
            if green is None:
                detector = LocalDetector(SETTINGS["passage"], cfg, "nominal")
                row = run_sumo_arm(net, routes, expected, cfg, "fused_clear", tripfile,
                                   positions=True, extension=detector)
            else:
                config = replace(cfg, fixed_green_s=green)
                row = run_sumo_arm(net, routes, expected, config, "fixed", tripfile)
            rows[arm] = dict(**row, **trip_details(tripfile))
        record = dict(profile=profile, seed=seed, condition=phase, arms=rows,
                      protocol=signature, route_sha256=sha256(routes.read_bytes()).hexdigest())
        write_json(path, dict(**record, checksum=digest(record)))
    return path


def stage(root, phase, seeds, plans, spec, workers):
    signature = digest(dict(spec=spec, phase=phase, plans=plans))
    # None means verify an existing archive. Never generate a missing
    # realization or refresh metadata while auditing saved evidence.
    if workers is not None:
        with TemporaryDirectory() as tmp:
            net = create_network(Path(tmp))
            jobs = []
            for seed in seeds:
                for profile, timings in plans.items():
                    path = root / phase / profile / f"{seed}.json"
                    if not path.exists():
                        jobs.append((net, path, phase, profile, seed, timings, signature))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for i, _ in enumerate(pool.map(_job, jobs), 1):
                    if i % 10 == 0 or i == len(jobs):
                        print(f"{phase} {i}/{len(jobs)}", flush=True)
    result = {}
    for profile, timings in plans.items():
        rows = []
        for seed in seeds:
            path = root / phase / profile / f"{seed}.json"
            row = read_row(path, signature, phase, profile, seed, timings)
            demand = generate_demand(IntersectionConfig(dt_s=.5, seed=seed), profile)
            ns, ew = (int(sum(demand["arrivals_"+side])) for side in ("ns", "ew"))
            for metrics in row["arms"].values():
                validate_arm(metrics, ns, ew)
            if phase == "test" and timings["selected"] == 30 and row["arms"]["selected"] != row["arms"]["fixed"]:
                raise ValueError("Identical fixed plans did not reproduce")
            rows.append(row["arms"])
        result[profile] = rows
    return result


def summarize(rows, profile):
    rng = np.random.default_rng([51516, SCENARIOS.index(profile)])
    idx = rng.integers(0, len(rows), size=(4000, len(rows)))
    losses = {a: np.array([r[a]["delay_s"] for r in rows]) for a in ("fixed", "selected", "passage")}
    means = {k: float(v.mean()) for k, v in losses.items()}
    return dict(means=means, passage_minus_selected=paired_stats(losses["passage"]-losses["selected"], idx),
                selected_minus_fixed=paired_stats(losses["selected"]-losses["fixed"], idx),
                vehicles=sum(row["fixed"]["vehicles"] for row in rows))


def benchmark(root, profiles, workers, fit, test):
    if (workers < 1 or not fit or not test or set(fit) & set(test)
            or len(set(fit)) != len(fit) or len(set(test)) != len(test) or min(*fit, *test) < 0
            or not profiles or not set(profiles) <= set(SCENARIOS) or len(set(profiles)) != len(profiles)):
        raise ValueError("Require disjoint seeds and distinct known profiles")
    spec = timing_protocol(profiles, fit, test)
    meta = root / "protocol.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Incompatible fixed timing experiment")
    write_json(meta, spec)
    return evaluate(root, spec, workers)


def timing_protocol(profiles, fit, test):
    spec = manifest(profiles, test, ["fixed", "passage"], ["nominal"])
    spec["fit_seeds"] = list(fit)
    spec["grid"] = list(GREENS)
    spec["source"]["scripts/smart_transport/fixed_timing_control.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return spec


def evaluate(root, spec, workers=None):
    """Recompute calibration and held-out metrics, read-only by default."""
    profiles, fit, test = spec["profiles"], spec["fit_seeds"], spec["seeds"]
    calibration = stage(root, "fit", fit, {p: GRID for p in profiles}, spec, workers)
    chosen = {}
    for p, rows in calibration.items():
        green, losses = select_green(rows)
        chosen[p] = dict(green=green, losses=losses)
    if workers is not None:
        write_json(root / "selection.json", chosen)
    plans = {p: dict(fixed=30, selected=chosen[p]["green"], passage=None) for p in profiles}
    evaluation = stage(root, "test", test, plans, spec, workers)
    results = {p: summarize(rows, p) for p, rows in evaluation.items()}
    if workers is not None:
        write_json(root / "timing_summary.json", dict(protocol=spec, calibration=chosen, results=results))
    return spec, chosen, results


def markdown(spec, chosen, results):
    fit, test = spec["fit_seeds"], spec["seeds"]
    lines = ["# Stronger fixed-time control", "",
             f'{spec["engine"]} · {len(fit)} calibration and {len(test)} fresh evaluation seeds per profile.', "",
             "This follow-up gives fixed timing the demand profile in advance. For each profile, "
             "select one symmetric green duration using mean calibration loss. Freeze the choice "
             "before testing on separate arrivals. The passage detector uses the same 25 m zone and "
             "1 s gap on every profile. No per-seed timing choice is allowed.", "",
             "## Calibration mean trip loss (s)", "",
             "| Profile | "+" | ".join(str(g)+" s" for g in GREENS)+" |", "|---|"+"---:|"*len(GREENS)]
    for p, fit_data in chosen.items():
        values = " | ".join(f'{fit_data["losses"][g]:.2f}' for g in GREENS)
        lines.append(f"| {LABELS[p]} | {values} |")
    lines.extend(["", "## Fresh arrivals", "",
                  "| Profile | Green s | Fixed 30 | Selected | Passage | Passage minus selected (s) | Wins |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for p, result in results.items():
        m, c = result["means"], result["passage_minus_selected"]
        lines.append(f'| {LABELS[p]} | {chosen[p]["green"]} | {m["fixed"]:.2f} | {m["selected"]:.2f} | '
                     f'{m["passage"]:.2f} | {interval(c)} | {c["wins"]} |')
    lines.extend(["", "A negative difference favors passage sensing. Intervals use 4,000 paired "
                  "bootstrap resamples of evaluation seeds and condition on the chosen timing. "
                  "Loss is SUMO timeLoss plus departure delay, averaged within each seed then across seeds. "
                  "The grid excludes asymmetric splits and offsets. This limitation particularly affects "
                  "uneven demand. The detector also assumes additional local hardware.", "",
                  "## Reproduce", "", "```bash",
                  "python -m scripts.smart_transport.fixed_timing_control --workers 4 --output runs/timing",
                  "```"])
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = benchmark(args.output, SCENARIOS, args.workers, range(8000, 8064), range(9000, 9128))
    (args.output / "TIMING.md").write_text(markdown(*values), encoding="utf-8")
