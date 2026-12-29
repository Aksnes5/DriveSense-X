"""Paired, resumable microscopic tests of a local moving-vehicle detector."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import scipy

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import QueueChannel
from drivesense.smart_transport.passage import PassageMemory, PassageSettings
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.signal_study import SCENARIOS, generate_demand
from scripts.smart_transport.sumo_signal_check import create_network, create_routes, run_sumo_arm


# The original 30 s fixed timing and no-extension controller always run.
SETTINGS = {
    "fixed": None, "clear": None,
    "debounce": PassageSettings(0., 2.),
    "near": PassageSettings(12., 1.),
    "passage": PassageSettings(25., 1.),
    "far": PassageSettings(40., 1.),
    "long_gap": PassageSettings(25., 2.5),
}
CONDITIONS = ("nominal", "loss", "miss", "outage", "slow")
SOURCES = ("drivesense/smart_transport/passage.py", "drivesense/smart_transport/signal_control.py",
           "drivesense/smart_transport/cooperative_signal.py", "drivesense/smart_transport/cooperative_flow.py",
           "scripts/smart_transport/sumo_measurements.py", "scripts/smart_transport/sumo_signal_check.py",
           "scripts/smart_transport/signal_study.py", "scripts/smart_transport/passage_study.py")


def moving_in_zone(sim, lane, zone_m):
    """Simulator-side sensing only. Expose one binary observation for the lane."""
    length = sim.lane.getLength(lane)
    for vid in sim.lane.getLastStepVehicleIDs(lane):
        speed = sim.vehicle.getSpeed(vid)
        distance = length - sim.vehicle.getLanePosition(vid)
        if not isfinite(speed) or not isfinite(distance) or speed < 0:
            raise ValueError("Invalid vehicle state")
        if speed >= .1 and 0 <= distance <= zone_m:
            return True
    return False


class LocalDetector:
    def __init__(self, settings, cfg, condition):
        self.policy = PassageMemory(settings, cfg.dt_s)
        self.condition = condition
        self.rng = np.random.default_rng([cfg.seed, 2633])

    def observe(self, sim, step, state, lane, count):
        # One paired draw per simulation tick even if the signal has diverged.
        draw = self.rng.random()
        if state != "GREEN":
            self.policy.reset()
            return False
        bit = None
        if self.policy.settings.zone_m and self.condition != "outage":
            bit = moving_in_zone(sim, lane, self.policy.settings.zone_m)
            if self.condition == "miss" and draw < .5:
                bit = False
        return self.policy.hold(count, bit)


def trip_details(path):
    by_side = {"ns": [], "ew": []}
    for trip in ET.parse(path).findall("tripinfo"):
        a = trip.attrib
        loss = float(a["departDelay"]) + float(a["timeLoss"])
        by_side[a["id"].split("_")[0]].append(loss)
    if not all(by_side.values()):
        raise ValueError("Directional analysis requires vehicles on both approaches")
    means = {key: float(np.mean(values)) for key, values in by_side.items()}
    return dict(ns_s=means["ns"], ew_s=means["ew"], slow_side_s=max(means.values()),
                over60=float(np.mean(np.array(by_side["ns"] + by_side["ew"]) > 60)))


def run_one(net, profile, seed, condition, arms, folder):
    cfg = IntersectionConfig(dt_s=.5, seed=seed)
    demand = generate_demand(cfg, profile)
    routes = folder / "trips.rou.xml"
    expected = create_routes(routes, cfg, demand)
    if condition == "slow":
        tree = ET.parse(routes)
        tree.find("vType").set("maxSpeed", "10")
        tree.write(routes)
    channel = QueueChannel(loss=.5 if condition == "loss" else .1)
    rows = {}
    for name in arms:
        tripfile = folder / (name+".xml")
        settings = SETTINGS[name]
        extension = LocalDetector(settings, cfg, condition) if settings else None
        row = run_sumo_arm(net, routes, expected, cfg, "fixed" if name == "fixed" else "fused_clear",
                           tripfile, positions=True, extension=extension, channel=channel)
        rows[name] = dict(**row, **trip_details(tripfile))
    if condition == "outage":
        for name in arms:
            if SETTINGS[name] and SETTINGS[name].zone_m and rows[name] != rows["clear"]:
                raise ValueError("Missing detector must recover the no-extension result")
    return dict(profile=profile, seed=seed, condition=condition, arms=rows,
                route_sha256=sha256(routes.read_bytes()).hexdigest())


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def manifest(profiles, seeds, arms, conditions):
    import libsumo
    root = Path(__file__).resolve().parents[2]
    return dict(engine=libsumo.getVersion()[1], numpy=np.__version__, scipy=scipy.__version__,
                profiles=list(profiles), seeds=list(seeds), conditions=list(conditions),
                arms={a: asdict(SETTINGS[a]) if SETTINGS[a] else None for a in arms},
                source={name: sha256((root/name).read_bytes()).hexdigest() for name in SOURCES})


def read_row(path, signature, condition, profile, seed, arms):
    row = json.loads(path.read_text())
    checksum = row.pop("checksum")
    if (row["protocol"] != signature or digest(row) != checksum or set(row["arms"]) != set(arms)
            or (row["condition"], row["profile"], row["seed"]) != (condition, profile, seed)):
        raise ValueError(f"Trial mismatch at {path}")
    return row


def _job(job):
    path, net, signature, condition, profile, seed, arms = job
    with TemporaryDirectory() as folder:
        row = run_one(net, profile, seed, condition, arms, Path(folder))
    row["protocol"] = signature
    write_json(path, dict(**row, checksum=digest(row)))
    return path


def study(output, profiles, seeds, arms, conditions, workers):
    for selected, allowed in ((profiles, SCENARIOS), (arms, SETTINGS), (conditions, CONDITIONS)):
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(allowed):
            raise ValueError("Empty, duplicated or unknown experiment labels")
    if (workers < 1 or not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds)
            or not {"fixed", "clear"} <= set(arms)):
        raise ValueError("Check workers, seeds and the two required controls")
    protocol = manifest(profiles, seeds, arms, conditions)
    meta = output / "protocol.json"
    if meta.exists() and json.loads(meta.read_text()) != protocol:
        raise ValueError("Use a different directory after protocol changes")
    write_json(meta, protocol)
    signature = digest(protocol)
    with TemporaryDirectory() as folder:
        net = create_network(Path(folder))
        jobs = []
        for seed in seeds:
            for profile in profiles:
                for condition in conditions:
                    path = output / condition / profile / f"{seed}.json"
                    if path.exists():
                        read_row(path, signature, condition, profile, seed, arms)
                    else:
                        jobs.append((path, net, signature, condition, profile, seed, arms))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(_job, jobs), 1):
                if i % 10 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} new paired trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--first-seed", type=int, default=3000)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["nominal"])
    parser.add_argument("--profiles", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument("--arms", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    args = parser.parse_args()
    study(args.output, args.profiles, range(args.first_seed, args.first_seed+args.count),
          args.arms, args.conditions, args.workers)
