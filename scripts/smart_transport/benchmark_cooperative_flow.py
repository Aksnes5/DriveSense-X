"""Reproducible simulated corridor benchmark. Run as a module from the repo root."""

import argparse
from dataclasses import replace
from math import hypot
from pathlib import Path
from statistics import mean

import numpy as np

from drivesense.datasets.common import write_json
from drivesense.smart_transport.cooperative_flow import CooperativeFlowTracker, Observation
from drivesense.smart_transport.traffic_flow import VEHICLE_CLASS_IDS, TrajectorySample, edie_traffic_state
from drivesense.smart_transport.v2i_coop import CorridorSceneConfig, simulate_signalized_corridor


def _measure(frame, source, origin, rng):
    batch = []
    for agent in frame["agents"]:
        if agent.class_id not in VEHICLE_CLASS_IDS or not frame[source][agent.agent_id]:
            continue
        distance = hypot(agent.x-origin[0], agent.y-origin[1])
        sigma = .18 + .004*distance if source == "rsu_visible" else .20 + .008*distance
        x, y = rng.normal([agent.x, agent.y], sigma)
        vx, vy = rng.normal([agent.vx, agent.vy], .25)
        obs = Observation(frame["timestamp"], agent.class_id, x, y, vx, vy, sigma)
        batch.append((agent.agent_id, obs))
    rng.shuffle(batch)
    return batch


def trial(seed, *, delay_ticks=1, loss=.1):
    """Replay identical noisy measurements across controls; IDs only score matches."""
    if type(delay_ticks) is not int or delay_ticks < 0 or not 0 <= loss <= 1:
        raise ValueError("Invalid delay or packet loss")
    cfg = CorridorSceneConfig(seed=seed)
    frames = simulate_signalized_corridor(cfg)["timeline"]
    rng, link = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    trackers = {k: CooperativeFlowTracker(compensate=k != "stale")
                for k in ("ego", "remote", "stale", "fused")}
    history = []
    samples = {k: [] for k in (*trackers, "truth")}
    stats = {k: dict(correct=0, possible=0, matched=0, rejected=0) for k in ("stale", "fused")}
    for i, frame in enumerate(frames):
        now = frame["timestamp"]
        ego = frame["ego"]
        samples["truth"].extend(TrajectorySample(a.agent_id, a.class_id, now, a.x, a.y)
                                for a in frame["agents"] if a.class_id in VEHICLE_CLASS_IDS)
        onboard = _measure(frame, "ego_visible", (ego.x, ego.y), rng)
        sent = _measure(frame, "rsu_visible", cfg.rsu_pos_m, rng)
        history.append([pair for pair in sent if link.random() >= loss])
        received = history[i-delay_ticks] if i >= delay_ticks else []
        for key, tracker in trackers.items():
            out = tracker.update(now, [] if key == "remote" else [o for _, o in onboard],
                                 [] if key == "ego" else [o for _, o in received])
            samples[key].extend(out)
            if key in stats:
                s = stats[key]
                s["possible"] += len({k for k, _ in onboard} & {k for k, _ in received})
                s["matched"] += len(tracker.last_pairs)
                s["correct"] += sum(onboard[a][0] == received[b][0] for a, b in tracker.last_pairs)
                s["rejected"] = tracker.rejected

    samples["stacked"] = samples["ego"] + [replace(o, track_id=-o.track_id) for o in samples["remote"]]
    states = {}
    for key, points in samples.items():
        state = edie_traffic_state(points, x_min_m=20, x_max_m=140, t_min_s=0,
                                   t_max_s=frames[-1]["timestamp"], max_segment_dt_s=.600001)
        states[key] = dict(flow_vph=state.flow_vph, density_vpkm=state.density_vpkm,
                           speed_kmh=state.space_mean_speed_kmh, crossings=state.virtual_loop_counts)
    return dict(seed=seed, delay_ms=round(delay_ticks*cfg.dt_s*1000), loss=loss, states=states, matches=stats)


def summarize(runs):
    rows = []
    for mode in ("ego", "stacked", "stale", "fused"):
        row = {"mode": mode}
        for metric in ("flow_vph", "density_vpkm", "speed_kmh", "crossings"):
            row[metric + "_mae"] = mean(abs(r["states"][mode][metric] - r["states"]["truth"][metric])
                                        for r in runs)
        if mode in runs[0]["matches"]:
            counts = {k: sum(r["matches"][mode][k] for r in runs) for k in runs[0]["matches"][mode]}
            row.update(counts)
            for k, denom in (("precision", "matched"), ("recall", "possible")):
                row[k] = counts["correct"]/counts[denom] if counts[denom] else None
        rows.append(row)
    return rows


def benchmark(seeds=(19, 31, 47, 61, 73)):
    results = []
    for ticks, loss in ((0, .1), (1, .1), (2, .1), (2, .5), (4, .1)):
        runs = [trial(seed, delay_ticks=ticks, loss=loss) for seed in seeds]
        results.append(dict(delay_ms=runs[0]["delay_ms"], loss=loss, rows=summarize(runs), trials=runs))
    return dict(protocol="simulated-corridor-v1", seeds=list(seeds), scenarios=results)


def markdown(result):
    lines = ["# Cooperative traffic estimation · simulated corridor", "",
             "A 120 m road section (20–140 m), 5 Hz, 27.8 s between first and last observations. "
             "Errors are mean absolute differences from the lane-aggregated simulated state "
             "over seeds " + ", ".join(map(str, result["seeds"])) + ".", "",
             "Ego uses onboard measurements only. Stacked adds two independent track streams after "
             "latency compensation without deduplication. Stale matches at uncorrected packet positions. "
             "Fused propagates positions and uncertainty to the receiving tick before matching.", "",
             "Flow and density use Edie’s distance and time totals. Speed is the space mean. "
             "Pair recall pools correct matches over all same-vehicle overlaps between onboard "
             "and delivered roadside observations, including rejected packets. "
             "Ground-truth IDs are withheld from matching.", ""]
    for scenario in result["scenarios"]:
        lines += [f"## {scenario['delay_ms']} ms · {scenario['loss']:.0%} loss", "",
                  "| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |",
                  "|---|---:|---:|---:|---:|"]
        for row in scenario["rows"]:
            recall = "—" if row.get("recall") is None else f"{row['recall']:.1%}"
            lines.append(f"| {row['mode']} | {row['flow_vph_mae']:.2f} | {row['density_vpkm_mae']:.2f} "
                         f"| {row['speed_kmh_mae']:.2f} | {recall} |")
        lines.append("")
    lines += ["## Limits", "",
              "The 400 ms / 50% loss case shows why density alone can mislead. Missing observations "
              "reduce occupied time, while missed duplicate matches can inflate it. The stale control "
              "has lower density error here despite worse pair recall and flow error.", "",
              "At 800 ms the 600 ms age limit rejects all roadside observations. Both fusion variants "
              "fall back to onboard observations. The stacked control applies the same expiry rule.", "",
              "This experiment assumes synchronized clocks, shared road coordinates, correct vehicle "
              "classes, independent per-object loss and simulated visibility. It does not test real "
              "radios, camera calibration, pedestrians, bandwidth scheduling or vehicle control.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/cooperative_flow.json"))
    args = parser.parse_args()
    result = benchmark()
    write_json(args.output, result)
    args.output.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(args.output)
