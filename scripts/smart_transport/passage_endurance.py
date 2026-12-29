"""30-minute paired SUMO experiment on service trade-offs across approaches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.passage import PassageSettings
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import LocalDetector, SETTINGS, digest, manifest, read_row, trip_details
from scripts.smart_transport.signal_study import SCENARIOS, generate_demand
from scripts.smart_transport.sumo_signal_check import create_network, create_routes, run_sumo_arm

BLOCKS = 5
PROFILES = ("uneven", "overload", "light", "tidal")
# (SUMO arm, upper green bound, optional detector). Fixed has its own 30 s clock.
ARMS = {
    "fixed": ("fixed", 45., None),
    "clear": ("fused_clear", 45., None),
    "passage": ("fused_clear", 45., SETTINGS["passage"]),
    "matched_gap": ("fused_clear", 45., PassageSettings(0., 1.)),
    "clear25": ("fused_clear", 25., None),
    "passage25": ("fused_clear", 25., SETTINGS["passage"]),
}


def schedule(seed, profile):
    """Repeat the rate pattern with fresh draws for each six-minute block."""
    base = IntersectionConfig(seed=seed, dt_s=.5)
    streams = np.random.SeedSequence([seed, SCENARIOS.index(profile), 19391]).spawn(BLOCKS)
    blocks = [generate_demand(replace(base, seed=int(s.generate_state(1)[0])), profile) for s in streams]
    long = replace(base, duration_s=base.duration_s*BLOCKS)
    arrivals = {k: np.concatenate([b[k] for b in blocks]) for k in ("arrivals_ns", "arrivals_ew")}
    return long, dict(**arrivals, n_steps=round(long.duration_s/long.dt_s), vru_events=[])


def protocol(profiles, seeds):
    base = manifest(profiles, seeds, ["fixed", "clear", "passage"], ["nominal"])
    base["source"]["scripts/smart_transport/passage_endurance.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    base["blocks"] = BLOCKS
    base["arms"] = {a: dict(mode=mode, max_green_s=limit,
                            detector=vars(settings) if settings else None)
                    for a, (mode, limit, settings) in ARMS.items()}
    return base


def trial(net, folder, profile, seed):
    cfg, demand = schedule(seed, profile)
    routes = folder / "trips.rou.xml"
    expected = create_routes(routes, cfg, demand)
    rows = {}
    for name, (mode, limit, settings) in ARMS.items():
        config = replace(cfg, max_green_s=limit)
        tripfile = folder / (name+".xml")
        extension = LocalDetector(settings, config, "nominal") if settings else None
        row = run_sumo_arm(net, routes, expected, config, mode, tripfile, positions=True, extension=extension)
        rows[name] = dict(**row, **trip_details(tripfile))
    return dict(profile=profile, seed=seed, condition="nominal", arms=rows,
                route_sha256=sha256(routes.read_bytes()).hexdigest())


def _job(job):
    path, signature, net, profile, seed = job
    with TemporaryDirectory() as folder:
        row = trial(net, Path(folder), profile, seed)
    row["protocol"] = signature
    write_json(path, dict(**row, checksum=digest(row)))
    return path


def run(output, profiles, seeds, workers):
    if (workers < 1 or not seeds or min(seeds) < 0 or len(seeds) != len(set(seeds))
            or not profiles or len(profiles) != len(set(profiles)) or not set(profiles) <= set(SCENARIOS)):
        raise ValueError("Invalid worker count, seed set or demand profiles")
    spec = protocol(profiles, seeds)
    meta = output / "protocol.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Incompatible experiment directory")
    write_json(meta, spec)
    signature = digest(spec)
    with TemporaryDirectory() as folder:
        jobs = []
        net = create_network(Path(folder))
        for seed in seeds:
            for profile in profiles:
                path = output / profile / f"{seed}.json"
                if path.exists():
                    read_row(path, signature, "nominal", profile, seed, ARMS)
                else:
                    jobs.append((path, signature, net, profile, seed))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(_job, jobs), 1):
                if i % 4 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} new endurance trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--first-seed", type=int, default=7000)
    parser.add_argument("--profiles", nargs="+", choices=SCENARIOS, default=PROFILES)
    args = parser.parse_args()
    run(args.output, args.profiles, range(args.first_seed, args.first_seed+args.count), args.workers)
