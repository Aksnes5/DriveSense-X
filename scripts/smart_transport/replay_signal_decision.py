"""Explain the first different green termination in a recorded signal trial."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.queue_audit import audit_queues
from drivesense.smart_transport.signal_control import IntersectionConfig, simulate_signal_control
from scripts.smart_transport.signal_study import ARMS, generate_demand, read_trial


def _replay(cfg, demand, channel, limit, name, expected):
    controller, mode = ARMS[name]
    sensor = IntersectionSensor(mode, seed=cfg.seed, channel=channel)
    truth, observed = [], []

    def observe(t, ns, ew):
        truth.append([ns, ew])
        counts = sensor(t, ns, ew)
        observed.append(list(counts))
        return counts

    result = simulate_signal_control(controller, cfg=cfg, demand=demand,
                                     queue_sensor=observe, account_switch_loss=True,
                                     drain_limit_s=limit)
    phases = result["phase_trace"]
    n = demand["n_steps"]
    error = float(np.abs(np.array(observed[:n])-np.array(truth[:n])).mean())
    metrics = audit_queues(demand, result, cfg.dt_s)
    metrics.update(queue_mae=error, phase_sha256=sha256(",".join(phases).encode()).hexdigest())
    if metrics != expected:
        raise ValueError(f"Replayed {name} result differs from recorded study")
    return dict(phase=phases, observed=observed, truth=truth, green_ends=result["green_ends"],
                queue_after=result["queue_total_trace"], mean_s=metrics["mean_s"])


def explain(traces):
    """Find a switch *decision*, one tick before a visible phase change."""
    a, b = traces["fused"], traces["fused_clear"]
    left, right = ({e["step"]: e for e in trace["green_ends"]} for trace in (a, b))
    mismatch = set(left).symmetric_difference(right)
    if not mismatch:
        if a["phase"] != b["phase"] or a["observed"] != b["observed"] or a["truth"] != b["truth"]:
            raise ValueError("Traces disagree without a distinct switch")
        return None
    i = min(mismatch)
    if any(a[k][:i+1] != b[k][:i+1] for k in ("phase", "observed", "truth", "queue_after")):
        raise ValueError("States differ before the first distinct decision")
    if i not in left or left[i]["reason"] != "pressure":
        raise ValueError("Unexpected first divergence")
    e = left[i]
    return dict(step=i, phase=e["phase"], current=e["current"], opposing=e["opposing"],
                difference=e["opposing"]-e["current"])


def replay(root, profile, seed):
    protocol = json.loads((root / "protocol.json").read_text())
    if profile not in protocol["scenarios"] or seed not in protocol["seeds"]:
        raise ValueError("Requested demand not present in this study")
    record = read_trial(root / profile / f"{seed}.json", protocol, profile, seed)
    cfg = IntersectionConfig(seed=seed, dt_s=.5)
    channel = QueueChannel(**protocol["channel"])
    demand = generate_demand(cfg, profile)
    arrivals = np.stack([demand["arrivals_ns"], demand["arrivals_ew"]]).astype("<i8")
    if sha256(arrivals.tobytes()).hexdigest() != record["arrival_sha256"]:
        raise ValueError("Replayed arrivals differ from original trial")
    traces = {name: _replay(cfg, demand, channel, protocol["drain_limit_s"], name, record["arms"][name])
              for name in ("fused", "fused_clear")}
    return dict(profile=profile, seed=seed, channel=asdict(channel), dt_s=cfg.dt_s,
                demand_steps=demand["n_steps"], first_difference=explain(traces), traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--profile", default="tidal")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.study, args.profile, args.seed)
    write_json(args.output, result)
    print(json.dumps(result["first_difference"], sort_keys=True))
