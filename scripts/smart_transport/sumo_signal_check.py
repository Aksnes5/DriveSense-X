"""Optional microscopic cross-check with a generated two-movement SUMO network.

This is a simulation benchmark. No connection to external signal infrastructure.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.signal_control import IntersectionConfig, _green_end_reason
from scripts.smart_transport.signal_study import ARMS, SCENARIOS, generate_demand
from scripts.smart_transport.sumo_measurements import StoppedPositionSensor, stopped_positions

MODES = ("fixed", "ego", "fused", "fused_clear")
INBOUND = ("south_in_0", "west_in_0")


def create_network(folder):
    """South to north and west to east. No turning, one lane per approach."""
    nodes = ET.Element("nodes")
    for name, x, y in (("south", 0, -600), ("west", -600, 0), ("north", 0, 150),
                       ("east", 150, 0), ("J", 0, 0)):
        ET.SubElement(nodes, "node", id=name, x=str(x), y=str(y),
                      type="traffic_light" if name == "J" else "priority")
    edges = ET.Element("edges")
    connections = ET.Element("connections")
    for source, dest in (("south", "north"), ("west", "east")):
        incoming, outgoing = source+"_in", dest+"_out"
        for name, a, b in ((incoming, source, "J"), (outgoing, "J", dest)):
            ET.SubElement(edges, "edge", {"id": name, "from": a, "to": b, "speed": "13.89",
                                           "numLanes": "1"})
        ET.SubElement(connections, "connection", {"from": incoming, "to": outgoing,
                                                  "fromLane": "0", "toLane": "0"})
    net = folder / "junction.net.xml"
    binary = shutil.which("netconvert")
    if not binary:
        raise RuntimeError("Install the optional eclipse-sumo package and put netconvert on PATH")
    cmd = [binary, "--output-file", str(net), "--no-turnarounds", "true"]
    for key, doc in (("node", nodes), ("edge", edges), ("connection", connections)):
        path = folder / (key + ".xml")
        ET.ElementTree(doc).write(path)
        cmd.extend([f"--{key}-files", str(path)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return net


def create_routes(path, cfg, demand):
    routes = ET.Element("routes")
    # Deterministic car following to isolate changes in the sensor/controller.
    ET.SubElement(routes, "vType", id="car", length="4.5", minGap="2", maxSpeed="13.89",
                  accel="2.6", decel="4.5", sigma="0", speedDev="0", tau="1.0")
    ET.SubElement(routes, "route", id="ns", edges="south_in north_out")
    ET.SubElement(routes, "route", id="ew", edges="west_in east_out")
    names = set()
    for i in range(demand["n_steps"]):
        for direction in ("ns", "ew"):
            for n in range(int(demand["arrivals_" + direction][i])):
                name = f"{direction}_{i}_{n}"
                names.add(name)
                ET.SubElement(routes, "vehicle", id=name, type="car", route=direction,
                              depart=str(i*cfg.dt_s), departSpeed="max")
    ET.ElementTree(routes).write(path)
    return names


@dataclass
class PhaseClock:
    cfg: IntersectionConfig
    controller: str
    active: str = "NS"
    state: str = "GREEN"
    elapsed: float = 0.
    ends: int = 0

    def colors(self, lanes):
        if len(lanes) != 2 or set(lanes) != set(INBOUND):
            raise ValueError("Unexpected traffic light links")
        active_lane = INBOUND[0 if self.active == "NS" else 1]
        indication = {"GREEN": "G", "YELLOW": "y", "ALL_RED": "r"}[self.state]
        return "".join(indication if lane == active_lane else "r" for lane in lanes)

    def advance(self, counts, *, hold_empty=False):
        self.elapsed += self.cfg.dt_s
        if self.state == "GREEN":
            current, opposite = counts if self.active == "NS" else counts[::-1]
            reason = _green_end_reason(self.controller, self.cfg, self.elapsed, current, opposite, True)
            if reason == "empty" and hold_empty:
                return
            if reason:
                self.state, self.elapsed = "YELLOW", 0.
                self.ends += 1
        elif self.state == "YELLOW" and self.elapsed >= self.cfg.yellow_s:
            self.state, self.elapsed = "ALL_RED", 0.
        elif self.state == "ALL_RED" and self.elapsed >= self.cfg.base_all_red_s:
            self.state, self.elapsed = "GREEN", 0.
            self.active = "EW" if self.active == "NS" else "NS"


def _read_trips(path, expected):
    trips = ET.parse(path).findall("tripinfo")
    if not trips or len(trips) != len(expected) or {t.attrib["id"] for t in trips} != expected:
        raise ValueError("Incomplete or duplicate trip records")
    delays = np.array([float(t.attrib["departDelay"]) for t in trips])
    waiting = np.array([float(t.attrib["waitingTime"]) for t in trips])
    loss = np.array([float(t.attrib["timeLoss"]) for t in trips])
    total = loss + delays
    if not np.isfinite(total).all() or not np.isfinite(waiting).all():
        raise ValueError("Nonfinite simulation result")
    return dict(vehicles=len(trips), delay_s=float(total.mean()), p95_s=float(np.percentile(total, 95)),
                stopped_s=float(waiting.mean()), insertion_s=float(delays.mean()))


def run_sumo_arm(net, routes, expected, cfg, mode, trip_file, positions=False, *,
                 extension=None, channel=None):
    """Run a fresh signal. An optional passage detector may defer empty gap-outs."""
    import libsumo as sim

    controller, sensor_mode = ARMS[mode]
    sensor_cls = StoppedPositionSensor if positions and mode.startswith("fused") else IntersectionSensor
    sensor = sensor_cls(sensor_mode, seed=cfg.seed, channel=channel or QueueChannel())
    if extension is not None and controller != "bounded_exhaustive":
        raise ValueError("Passage extension requires bounded-exhaustive timing")
    clock = PhaseClock(cfg, controller)
    args = ["sumo", "-n", str(net), "-r", str(routes), "--step-length", str(cfg.dt_s),
            "--seed", str(cfg.seed), "--time-to-teleport", "-1", "--no-step-log",
            "--duration-log.disable", "--tripinfo-output", str(trip_file)]
    sim.start(args)
    try:
        links = sim.trafficlight.getControlledLinks("J")
        if any(len(group) != 1 for group in links):
            raise ValueError("One movement per signal required")
        lanes = tuple(group[0][0] for group in links)
        previous = None
        switch_count = 0
        for step in range(round((cfg.duration_s+1200)/cfg.dt_s)):
            t = step*cfg.dt_s
            colors = clock.colors(lanes)
            if colors != previous:
                sim.trafficlight.setRedYellowGreenState("J", colors)
                previous = colors
            if sim.trafficlight.getRedYellowGreenState("J") != colors:
                raise RuntimeError("Traffic light state did not match request")
            counts = tuple(sim.lane.getLastStepHaltingNumber(lane) for lane in INBOUND)
            if positions and mode.startswith("fused"):
                stops = [stopped_positions(sim, lane) for lane in INBOUND]
                if tuple(map(len, stops)) != counts:
                    raise ValueError("Lane stop count differs from vehicle observations")
                measured = sensor.read(t, stops)
            else:
                measured = sensor(t, *counts)
            hold = False
            if extension is not None:
                index = 0 if clock.active == "NS" else 1
                hold = extension.observe(sim, step, clock.state, INBOUND[index], measured[index])
            sim.simulationStep()
            if sim.simulation.getCollidingVehiclesNumber() or sim.simulation.getStartingTeleportNumber():
                raise ValueError("Invalid run: collision or teleport")
            clock.advance(measured, hold_empty=hold)
            if t < cfg.duration_s:
                switch_count = clock.ends
            if sim.simulation.getMinExpectedNumber() == 0:
                break
        else:
            raise ValueError("SUMO did not clear all traffic")
    finally:
        sim.close()
    return dict(**_read_trips(trip_file, expected), green_ends=switch_count)


def _job(job):
    net, profile, seed, positions = job
    cfg = IntersectionConfig(dt_s=.5, seed=seed)
    demand = generate_demand(cfg, profile)
    with TemporaryDirectory() as folder:
        routes = Path(folder) / "trips.rou.xml"
        expected = create_routes(routes, cfg, demand)
        rows = {arm: run_sumo_arm(net, routes, expected, cfg, arm, Path(folder)/(arm+".xml"), positions)
                for arm in MODES}
    return dict(profile=profile, seed=seed, arms=rows)


def benchmark(profiles, seeds, workers, positions=False):
    import libsumo
    with TemporaryDirectory() as folder:
        net = create_network(Path(folder))
        jobs = [(net, profile, seed, positions) for profile in profiles for seed in seeds]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, result in enumerate(pool.map(_job, jobs), 1):
                rows.append(result)
                if i % 5 == 0 or i == len(jobs):
                    print(f"SUMO trials {i}/{len(jobs)}", flush=True)
    return dict(version=libsumo.getVersion()[1], positions=positions, profiles=list(profiles), seeds=list(seeds), trials=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    parser.add_argument("--positions", action="store_true", help="Match actual stopped positions instead of fixed queue slots")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.first_seed < 0:
        parser.error("Use a positive count and worker count, and nonnegative seed")
    write_json(args.output, benchmark(args.profiles, range(args.first_seed, args.first_seed+args.count),
                                      args.workers, args.positions))
