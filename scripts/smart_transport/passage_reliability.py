"""Held-out local detector sensitivity under high demand.

Keep the nominal queue channel fixed. A missed pulse reports False. A known
outage reports None and invokes the separate fallback. A uniform draw per
tick couples the local miss levels without accessing future vehicle states.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.passage import PassageMemory
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import (
    SETTINGS, digest, manifest, moving_in_zone, read_row, trip_details,
)
from scripts.smart_transport.report_passage import interval, validate_arm
from scripts.smart_transport.report_signal_study import paired_stats
from scripts.smart_transport.signal_study import generate_demand
from scripts.smart_transport.sumo_signal_check import create_network, create_routes, run_sumo_arm

LEVELS = (0, 10, 20, 30, 40, 50, 60, 75, 100)
CONTROLS = ["fixed", "clear", "outage"]
ARMS = CONTROLS + [str(x) for x in LEVELS]


class SampleGate:
    def __init__(self, cfg, missed_pct):
        if missed_pct not in LEVELS:
            raise ValueError("Unknown miss level")
        self.memory = PassageMemory(SETTINGS["passage"], cfg.dt_s)
        self.threshold = missed_pct / 100
        self.rng = np.random.default_rng([cfg.seed, 2633])

    def observe(self, sim, step, state, lane, count):
        draw = self.rng.random()
        if state != "GREEN":
            self.memory.reset()
            return False
        present = moving_in_zone(sim, lane, self.memory.settings.zone_m)
        return self.memory.hold(count, present and draw >= self.threshold)


def _job(job):
    from scripts.smart_transport.passage_study import LocalDetector

    path, signature, net, seed = job
    cfg = IntersectionConfig(dt_s=.5, seed=seed)
    demand = generate_demand(cfg, "overload")
    rows = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        routes = folder / "trips.rou.xml"
        expected = create_routes(routes, cfg, demand)
        for arm in ARMS:
            detector = None
            if arm == "outage":
                detector = LocalDetector(SETTINGS["passage"], cfg, "outage")
            elif arm not in CONTROLS:
                detector = SampleGate(cfg, int(arm))
            path_xml = folder / (arm+".xml")
            mode = "fixed" if arm == "fixed" else "fused_clear"
            row = run_sumo_arm(net, routes, expected, cfg, mode, path_xml, positions=True, extension=detector)
            rows[arm] = dict(**row, **trip_details(path_xml))
        record = dict(seed=seed, condition="local_miss", profile="overload", arms=rows,
                      protocol=signature, route_sha256=sha256(routes.read_bytes()).hexdigest())
    write_json(path, dict(**record, checksum=digest(record)))
    return path


def summarize(rows):
    if len(rows) < 2:
        raise ValueError("At least two seeds required")
    if any(row["clear"] != row["outage"] for row in rows):
        raise ValueError("Known outage failed to recover the no-extension baseline")
    rng = np.random.default_rng(75719)
    indices = rng.integers(0, len(rows), (4000, len(rows)))
    loss = {k: np.array([row[k]["delay_s"] for row in rows]) for k in ARMS}
    results = {}
    for arm in ARMS:
        results[arm] = dict(mean=float(loss[arm].mean()),
                            p95=float(np.mean([r[arm]["p95_s"] for r in rows])),
                            ends=float(np.mean([r[arm]["green_ends"] for r in rows])),
                            vs_fixed=paired_stats(loss[arm]-loss["fixed"], indices),
                            vs_ideal=paired_stats(loss[arm]-loss["0"], indices))
    return results


def run(output, seeds, workers):
    if len(seeds) < 2 or len(set(seeds)) != len(seeds) or min(seeds) < 0 or workers < 1:
        raise ValueError("Check seeds and workers")
    spec = manifest(["overload"], seeds, ["fixed", "clear", "passage"], ["nominal"])
    spec["source"]["scripts/smart_transport/passage_reliability.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    spec.update(miss_percent=list(LEVELS), controls=CONTROLS)
    meta = output / "protocol.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Use another output directory for this protocol")
    write_json(meta, spec)
    signature = digest(spec)
    with TemporaryDirectory() as tmp:
        net = create_network(Path(tmp))
        jobs = [(output / f"{s}.json", signature, net, s) for s in seeds if not (output / f"{s}.json").exists()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(_job, jobs), 1):
                if i % 8 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} local miss trials", flush=True)
    rows = []
    for seed in seeds:
        record = read_row(output / f"{seed}.json", signature, "local_miss", "overload", seed, ARMS)
        demand = generate_demand(IntersectionConfig(dt_s=.5, seed=seed), "overload")
        ns, ew = (int(sum(demand["arrivals_"+side])) for side in ("ns", "ew"))
        for arm in record["arms"].values():
            validate_arm(arm, ns, ew)
        rows.append(record["arms"])
    data = dict(protocol=spec, results=summarize(rows), vehicles=sum(r["fixed"]["vehicles"] for r in rows))
    write_json(output / "reliability.json", data)
    return data


def markdown(data):
    seeds = data["protocol"]["seeds"]
    lines = ["# When does a local detector stop helping?", "",
             f'High demand only · {len(seeds)} paired seeds ({seeds[0]}–{seeds[-1]}) · '
             f'{data["vehicles"]:,} requested trips per arm.', "",
             "This follow-up uses fresh arrivals after seeing the 50% stress test. "
             "A separate local sensor observes a moving vehicle within 25 m of the line. "
             "Each half-second tick has an independent chance of missing that presence. "
             "The roadside stopped-object channel stays at 10% loss and 500 ms latency.", "",
             "| Arm or miss chance | Mean s | P95 s | Ends | Change vs fixed 30 s | Change vs 0% | Wins vs fixed |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ARMS:
        row = data["results"][name]
        label = name if name in CONTROLS else name+"%"
        lines.append(f'| {label} | {row["mean"]:.2f} | {row["p95"]:.2f} | {row["ends"]:.2f} | '
                     f'{interval(row["vs_fixed"])} | {interval(row["vs_ideal"])} | {row["vs_fixed"]["wins"]} |')
    lines += ["", "Lower loss is better. A negative change favors the row over the reference. "
              "Means weight seeds equally. P95 is averaged across per-seed percentiles. Ends count "
              "green terminations during the 360 s demand window. Pointwise 95% paired percentile "
              "intervals use 4,000 resamples. No simultaneous inference or interpolation between tested "
              "levels is intended.", "",
              "Known outage passes a missing signal and immediately falls back to clear. "
              "Silent 100% misses repeatedly report no movement, so the one-second quiet timer still runs. "
              "Both are distinct from losing roadside object packets. The simulation omits correlated "
              "dropouts, false positives and field calibration. The comparator uses 30 s equal greens. "
              "The [separate timing study](PASSAGE_TIMING.md) fits a profile-specific comparator.", "",
              "```bash", "python -m scripts.smart_transport.passage_reliability --workers 4 --output runs/reliability", "```"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report = markdown(run(args.output, range(10000, 10128), args.workers))
    (args.output / "RELIABILITY.md").write_text(report, encoding="utf-8")
    print("BEGIN reliability")
    print(report)
    print("END reliability")
