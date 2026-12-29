"""Paired signal study: isolate sensor clipping, switching rules and horizon bias.

Run from the repository root using python -m scripts.smart_transport.signal_study.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scipy import __version__ as scipy_version

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.queue_audit import audit_queues
from drivesense.smart_transport.signal_control import (
    IntersectionConfig, _generate_intersection_demand, simulate_signal_control,
)

SCENARIOS = ("tidal", "light", "balanced", "uneven", "platoons", "overload")
# For a nonempty active approach a four-slot measurement cannot show a
# difference above 2 + 0.55*(3+1) = 4.2. Test this against uncapped controls.
ARMS = {
    "fixed": ("fixed_time", "exact"),
    "ego": ("max_pressure", "ego"),
    "exact": ("max_pressure", "exact"),
    "cap4": ("max_pressure", "cap4"),
    "exact_clear": ("bounded_exhaustive", "exact"),
    "fused": ("max_pressure", "fused"),
    "fused_clear": ("bounded_exhaustive", "fused"),
}
DRAIN_LIMIT_S = 900.0


def generate_demand(cfg, scenario):
    """Create exogenous arrivals, independent of the signal and sensor."""
    if scenario == "tidal":
        return _generate_intersection_demand(cfg)
    rates = {"light": (.10, .10), "balanced": (.21, .21), "uneven": (.36, .06),
             "overload": (.30, .30)}
    steps = round(cfg.duration_s / cfg.dt_s)
    rng = np.random.default_rng([cfg.seed, 7709])
    if scenario == "platoons":
        # Two opposing 10 s bursts per 40 s period, averaging .21 veh/s each.
        t = np.arange(steps)*cfg.dt_s
        ns = np.where(t % 40 < 10, .84, 0)
        ew = np.where((t + 20) % 40 < 10, .84, 0)
    elif scenario in rates:
        ns, ew = rates[scenario]
    else:
        raise ValueError(f"Unknown demand profile {scenario}")
    return dict(n_steps=steps, arrivals_ns=rng.poisson(ns*cfg.dt_s, size=steps),
                arrivals_ew=rng.poisson(ew*cfg.dt_s, size=steps), vru_events=[])


def run_arm(cfg, demand, arm, channel):
    controller, mode = ARMS[arm]
    # Ground-truth queue length is visible to the measurement model and the
    # diagnostic controls only. The decision rule receives estimated counts.
    sensor = IntersectionSensor("exact" if mode == "cap4" else mode, seed=cfg.seed, channel=channel)
    errors = []

    def observe(t, ns, ew):
        a, b = sensor(t, ns, ew)
        if mode == "cap4":
            a, b = min(a, 4), min(b, 4)
        if len(errors) < demand["n_steps"]:
            errors.append((abs(a-ns) + abs(b-ew)) / 2)
        return a, b

    result = simulate_signal_control(controller, cfg=cfg, demand=demand, queue_sensor=observe,
                                     account_switch_loss=True, drain_limit_s=DRAIN_LIMIT_S)
    audit = audit_queues(demand, result, cfg.dt_s)
    if not audit["cleared"]:
        raise ValueError(f"Unfinished drain for {arm}, seed {cfg.seed}")
    if not audit["arrivals"]:
        raise ValueError("Cannot compare delays for empty demand")
    audit["queue_mae"] = float(np.mean(errors))
    audit["phase_sha256"] = sha256(",".join(result["phase_trace"]).encode()).hexdigest()
    return audit


def trial(scenario, seed, channel=QueueChannel()):
    cfg = IntersectionConfig(seed=seed, dt_s=.5)
    demand = generate_demand(cfg, scenario)
    digest = sha256(np.stack([demand["arrivals_ns"], demand["arrivals_ew"]]).astype("<i8").tobytes())
    rows = {arm: run_arm(cfg, demand, arm, channel) for arm in ARMS}
    if rows["cap4"]["phase_sha256"] != rows["exact_clear"]["phase_sha256"]:
        raise AssertionError("Capped and bounded-exhaustive reference traces diverged")
    if rows["cap4"]["pressure_ends"] or (channel.visible_slots <= 4 and rows["ego"]["pressure_ends"]):
        raise AssertionError("Impossible pressure trigger with four-slot sensor")
    return dict(scenario=scenario, seed=seed, arrival_sha256=digest.hexdigest(), arms=rows)


def _digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def read_trial(path, protocol, profile, seed):
    row = json.loads(path.read_text())
    checksum = row.pop("checksum")
    if (row["seed"] != seed or row["scenario"] != profile or set(row["arms"]) != set(ARMS)
            or row["protocol_sha256"] != _digest(protocol) or checksum != _digest(row)):
        raise ValueError(f"Invalid cached trial {path}")
    return row


def _run_job(args):
    return trial(*args)


def run_study(output, *, seeds, scenarios=SCENARIOS, channel=QueueChannel(), workers=1):
    """Write independent, atomic seed records. Refuse to mix experiment inputs."""
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Nonnegative distinct seeds required")
    if not scenarios or len(set(scenarios)) != len(scenarios) or not set(scenarios) <= set(SCENARIOS):
        raise ValueError("Expected a distinct subset of supported profiles")
    if workers < 1:
        raise ValueError("Expected at least one worker")
    output = Path(output)
    inputs = (Path(__file__), *(Path(__file__).resolve().parents[2] / "drivesense/smart_transport" / name
                                for name in ("queue_audit.py", "signal_control.py",
                                             "cooperative_signal.py", "cooperative_flow.py")))
    protocol = dict(version=1, numpy=np.__version__, scipy=scipy_version,
                    scenarios=list(scenarios), seeds=list(seeds), channel=asdict(channel),
                    arms=list(ARMS), drain_limit_s=DRAIN_LIMIT_S,
                    code={p.name: sha256(p.read_bytes()).hexdigest() for p in inputs})
    manifest = output / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Study settings changed. Choose a fresh output directory.")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Unverified study directory")
    else:
        write_json(manifest, protocol)

    pending = []
    for profile in scenarios:
        for seed in seeds:
            target = output / profile / f"{seed}.json"
            if target.exists():
                read_trial(target, protocol, profile, seed)
                continue
            pending.append((profile, seed, channel))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, row in enumerate(pool.map(_run_job, pending), 1):
            row["protocol_sha256"] = _digest(protocol)
            row["checksum"] = _digest(row)
            write_json(output / row["scenario"] / f"{row['seed']}.json", row)
            if idx % 10 == 0 or idx == len(pending):
                print(f"{idx}/{len(pending)} new trials", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-seed", type=int, default=1000)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    parser.add_argument("--delay", type=float, default=.5)
    parser.add_argument("--loss", type=float, default=.1)
    parser.add_argument("--slots", type=int, default=4)
    args = parser.parse_args()
    run_study(args.output, seeds=range(args.first_seed, args.first_seed+args.count),
              scenarios=args.profiles, workers=args.workers,
              channel=QueueChannel(delay_s=args.delay, loss=args.loss, visible_slots=args.slots))
