"""Paired two-phase queue sensing and signal control simulation."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.signal_control import (
    IntersectionConfig, _generate_intersection_demand, simulate_signal_control,
)

CHANNELS = (QueueChannel(0, .1), QueueChannel(.5, .1), QueueChannel(.5, .5), QueueChannel(1, .1))
PILOT = (19, 31, 47, 61, 73)
VALIDATION = (107, 131, 157, 181, 211)
MODES = ("fixed", "ego", "stacked", "fused", "exact", "ego_cost", "fused_cost")


def run_arm(cfg, demand, mode, channel):
    sensor = IntersectionSensor("ego" if mode == "fixed" else mode.removesuffix("_cost"), seed=cfg.seed, channel=channel)
    result = simulate_signal_control(
        "fixed_time" if mode == "fixed" else "max_pressure",
        account_switch_loss=mode.endswith("_cost"),
        perception_mode="ego_only", cfg=cfg, demand=demand, queue_sensor=sensor,
    )
    metrics = result["metrics"]
    return dict(seed=cfg.seed, mode=mode, queue_mae=result["queue_mae_veh"],
                delay=metrics["mean_delay_s_per_veh"], p95=metrics["p95_queue_veh"],
                peak=metrics["max_queue_veh"], served=metrics["total_vehicles_served"],
                arrivals=metrics["total_vehicles_arrived"], switches=metrics["phase_switches"],
                residual=result["queue_total_trace"][-1], expired_batches=sensor.expired_batches)


def benchmark(seeds=VALIDATION, channels=CHANNELS):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct seeds")
    if not channels or len(set(channels)) != len(channels):
        raise ValueError("Supply distinct channels")
    trials = []
    for seed in seeds:
        cfg = IntersectionConfig(seed=seed, dt_s=.5)
        demand = _generate_intersection_demand(cfg)
        baseline = {m: run_arm(cfg, demand, m, QueueChannel()) for m in ("fixed", "ego", "exact", "ego_cost")}
        for channel in channels:
            rows = {**baseline, **{m: run_arm(cfg, demand, m, channel) for m in ("stacked", "fused", "fused_cost")}}
            trials.append(dict(seed=seed, channel=asdict(channel), rows=rows))
    scenarios = []
    for channel in channels:
        grouped = [trial["rows"] for trial in trials if trial["channel"] == asdict(channel)]
        summary = {m: {key: mean(r[m][key] for r in grouped)
                       for key in ("queue_mae", "delay", "p95", "peak", "served", "residual", "switches")}
                   for m in MODES}
        deltas = [r["fused"]["delay"] - r["ego"]["delay"] for r in grouped]
        cost_delta = [r["fused_cost"]["delay"] - r["fused"]["delay"] for r in grouped]
        scenarios.append(dict(cost_delta_s=mean(cost_delta), cost_wins=sum(d < 0 for d in cost_delta),
                              channel=asdict(channel), summary=summary,
                              paired_delay_delta_s=mean(deltas), wins=sum(d < 0 for d in deltas),
                              ties=sum(d == 0 for d in deltas)))
    return dict(protocol="synthetic-queue-control-v1", seeds=list(seeds), scenarios=scenarios, trials=trials)


def markdown(result):
    lines = ["# From queue sensing to signal timing", "",
             "Synthetic two-phase intersection, 360 seconds per run, 0.5-second ticks. "
             "Identical arrival schedules within each seed. Seeds " +
             ", ".join(map(str, result["seeds"])) + ".", "",
             "Fixed uses 30-second greens. All other arms use the same queue-pressure rule "
             "with 10–45 second greens, 3 seconds of yellow and 1 second of all-red. "
             "Ego sees the nearest four slots with 94% detection probability. Stacked sums "
             "onboard and roadside counts. Fused matches observations without shared IDs. "
             "Exact supplies true counts as a diagnostic reference, not an optimal controller.", "",
             "The cost variants increase the switching margin from 2 to 4.2 vehicles when the "
             "active queue has work. The extra 2.2 is the 0.55 veh/s service rate times the "
             "4 s change interval. Minimum and maximum greens and clearance times are unchanged. "
             "Switches count completed phase changes.", "",
             "MAE is pre-discharge error per approach in vehicles. Delay is accrued waiting "
             "per arrival in seconds, including unfinished waits through the horizon. "
             "P95 is the within-run 95th percentile of total post-discharge queue length. "
             "Left counts vehicles still waiting. All columns are means over seeds.", ""]
    for s in result["scenarios"]:
        c = s["channel"]
        lines += [f"## {c['delay_s']*1000:.0f} ms · {c['loss']:.0%} packet loss", "",
                  "| Mode | MAE | Delay | P95 | Left | Switches |", "|---|---:|---:|---:|---:|---:|"]
        for mode in MODES:
            row = s["summary"][mode]
            lines.append(f"| {mode} | {row['queue_mae']:.2f} | {row['delay']:.2f} | "
                         f"{row['p95']:.1f} | {row['residual']:.1f} | {row['switches']:.1f} |")
        lines += ["", f"Fused minus ego delay {s['paired_delay_delta_s']:+.2f} s. "
                  f"Wins {s['wins']}, ties {s['ties']}.", "",
                  f"Cost-aware minus original fused delay {s['cost_delta_s']:+.2f} s. "
                  f"Wins {s['cost_wins']}.", ""]
    lines += ["## Paired waiting times by seed", "",
              "Seconds per arrival. Channel labels give delay in ms and per-object loss. "
              "Differences above are calculated before rounding displayed means.", "",
              "| Channel | Seed | Ego | Fused | Ego cost | Fused cost |",
              "|---|---:|---:|---:|---:|---:|"]
    for trial in result["trials"]:
        channel, rows = trial["channel"], trial["rows"]
        label = f"{channel['delay_s']*1000:.0f} / {channel['loss']:.0%}"
        values = " | ".join(f"{rows[m]['delay']:.3f}" for m in ("ego", "fused", "ego_cost", "fused_cost"))
        lines.append(f"| {label} | {trial['seed']} | {values} |")
    lines += ["", "## Interpretation limits", "",
              "Each queued vehicle occupies a stationary 6.5 m slot in an approach-specific coordinate "
              "system. Slot changes are instantaneous. A delayed packet may describe a vacated slot. "
              "Loss is independent per object. Packets older than 600 ms expire. "
              "This is a count-based simulation, not measured intersection traffic. "
              "It does not estimate crash risk, model turning movements or establish field performance.", "",
              "A more accurate count can change the switching instant and incur extra lost time. "
              "Compare paired delay and remaining queues as well as sensor error.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/cooperative_signal.json"))
    parser.add_argument("--pilot", action="store_true", help="Replay exploratory demand seeds")
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("--output must end in .json")
    result = benchmark(PILOT if args.pilot else VALIDATION)
    write_json(args.output, result)
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
