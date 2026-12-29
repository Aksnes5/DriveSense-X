"""Replay a recorded pair with ID-free approach snapshots and decision inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import QueueChannel
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import (
    LocalDetector, SETTINGS, digest, moving_in_zone, read_row, trip_details,
)
from scripts.smart_transport.report_passage import validate_protocol
from scripts.smart_transport.signal_study import generate_demand
from scripts.smart_transport.sumo_measurements import StoppedPositionSensor, stopped_positions
from scripts.smart_transport.sumo_signal_check import (
    INBOUND, PhaseClock, create_network, create_routes, run_sumo_arm,
)


def snapshot(sim, lane, extent=80.):
    """Record sorted [distance to stop line, speed] pairs, never vehicle IDs."""
    length = sim.lane.getLength(lane)
    points = []
    for vid in sim.lane.getLastStepVehicleIDs(lane):
        distance = length - sim.vehicle.getLanePosition(vid)
        if 0 <= distance <= extent:
            points.append([round(distance, 3), round(sim.vehicle.getSpeed(vid), 3)])
    return sorted(points)


class Recorder:
    """Shadow the queue sensor and clock, checking them against the live run."""

    def __init__(self, cfg, enabled):
        self.cfg = cfg
        self.enabled = enabled
        self.clock = PhaseClock(cfg, "bounded_exhaustive")
        self.sensor = StoppedPositionSensor("fused", cfg.seed, QueueChannel())
        self.local = LocalDetector(SETTINGS["passage"], cfg, "nominal")
        self.frames = []

    def observe(self, sim, step, state, lane, count):
        index = INBOUND.index(lane)
        if state != self.clock.state or self.clock.active != ("NS", "EW")[index]:
            raise ValueError("Replay clock disagrees with simulator")
        stops = [stopped_positions(sim, name) for name in INBOUND]
        measured = self.sensor.read(step*self.cfg.dt_s, stops)
        if measured[index] != count:
            raise ValueError("Shadow sensor disagrees with controller")
        presence = moving_in_zone(sim, lane, self.local.policy.settings.zone_m) if state == "GREEN" else None
        hold = self.local.observe(sim, step, state, lane, count) and self.enabled
        frame = dict(step=step, state=state, active=self.clock.active, elapsed=self.clock.elapsed,
                     measured=list(measured), stopped=list(map(len, stops)), presence=presence,
                     hold=hold, vehicles=[snapshot(sim, name) for name in INBOUND])
        self.clock.advance(measured, hold_empty=hold)
        frame["end"] = state == "GREEN" and self.clock.state == "YELLOW"
        self.frames.append(frame)
        return hold


def first_difference(clear, passage):
    for i, (left, right) in enumerate(zip(clear, passage)):
        for key in ("step", "state", "active", "elapsed", "measured", "stopped", "vehicles", "presence"):
            if left[key] != right[key]:
                raise ValueError("Inconsistent pre-decision state")
        if left["end"] != right["end"]:
            if not left["end"] or not right["hold"]:
                raise ValueError("Unexpected switch decision")
            return i
    if len(clear) != len(passage):
        raise ValueError("Inconsistent trace lengths")
    return None


def replay(study, profile, seed):
    spec = json.loads((study / "protocol.json").read_text())
    validate_protocol(spec)
    if profile not in spec["profiles"] or seed not in spec["seeds"] or "nominal" not in spec["conditions"]:
        raise ValueError("Requested trial not present in nominal experiment")
    record = read_row(study / "nominal" / profile / f"{seed}.json", digest(spec),
                      "nominal", profile, seed, spec["arms"])
    cfg = IntersectionConfig(seed=seed, dt_s=.5)
    demand = generate_demand(cfg, profile)
    traces = {}
    with TemporaryDirectory() as folder:
        root = Path(folder)
        net = create_network(root)
        routes = root / "trips.rou.xml"
        expected = create_routes(routes, cfg, demand)
        if sha256(routes.read_bytes()).hexdigest() != record["route_sha256"]:
            raise ValueError("Replay route mismatch")
        for arm in ("clear", "passage"):
            trip = root / (arm+".xml")
            recorder = Recorder(cfg, arm == "passage")
            metrics = run_sumo_arm(net, routes, expected, cfg, "fused_clear", trip, positions=True,
                                   extension=recorder)
            metrics.update(trip_details(trip))
            if metrics != record["arms"][arm]:
                raise ValueError("Replay trip metrics differ from recorded study")
            traces[arm] = dict(metrics=metrics, frames=recorder.frames)
    step = first_difference(traces["clear"]["frames"], traces["passage"]["frames"])
    return dict(profile=profile, seed=seed, dt_s=cfg.dt_s, extent_m=80, zone_m=SETTINGS["passage"].zone_m,
                first_difference=step, traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", default="overload")
    parser.add_argument("--seed", type=int, default=4000)
    args = parser.parse_args()
    result = replay(args.study, args.profile, args.seed)
    write_json(args.output, result)
    print("First different decision at tick", result["first_difference"])
