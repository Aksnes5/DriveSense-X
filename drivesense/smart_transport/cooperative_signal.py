"""Synthetic stopped-vehicle observations for the two-phase intersection simulator."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from .cooperative_flow import CooperativeFlowTracker, Observation


@dataclass(frozen=True)
class QueueChannel:
    delay_s: float = .5
    loss: float = .1
    max_age_s: float = .6
    visible_slots: int = 4

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.delay_s, self.max_age_s)):
            raise ValueError("Invalid delay or packet age bound")
        if not 0 <= self.loss <= 1 or type(self.visible_slots) is not int or self.visible_slots < 0:
            raise ValueError("Invalid loss or visibility")


class IntersectionSensor:
    """Generate aligned observations, then estimate each approach independently.

    Queue slots are synthetic, 6.5 m apart. They encode no persistent vehicle
    identity. A delayed packet can describe a slot already vacated by discharge.
    """

    def __init__(self, mode, *, seed, channel=QueueChannel()):
        if mode not in ("ego", "stacked", "fused", "exact"):
            raise ValueError("Unknown intersection sensor")
        self.mode = mode
        self.seed = seed
        self.channel = channel
        self.pending = deque()
        self.trackers = [CooperativeFlowTracker(max_age_s=channel.max_age_s) for _ in range(2)]
        self.step = 0
        self.last = -1.
        self.expired_batches = 0

    def _sample(self, t, approach, size):
        # Per-tick, per-approach draws stay paired even after queues diverge.
        rng = np.random.default_rng([self.seed, self.step, approach, 7927])
        ego, roadside = [], []
        for slot, (visible, delivered, dx, dy, rx, ry) in enumerate(rng.random((size, 6))):
            x = 3 + 6.5 * slot
            if slot < self.channel.visible_slots and visible < .94:
                ego.append(Observation(t, 2, x + dx - .5, dy - .5, 0., 0., .30))
            if delivered >= self.channel.loss:
                roadside.append(Observation(t, 2, x + .7*(rx-.5), .7*(ry-.5), 0., 0., .21))
        rng.shuffle(roadside)
        return ego, roadside

    def __call__(self, t, ns, ew):
        if not isfinite(t) or t < 0 or t <= self.last:
            raise ValueError("Expected increasing, nonnegative simulation time")
        self.last = t
        if self.mode == "exact":
            return ns, ew
        samples = [self._sample(t, i, q) for i, q in enumerate((ns, ew))]
        self.step += 1
        if self.mode == "ego":
            return tuple(len(e) for e, _ in samples)

        self.pending.append((t, [r for _, r in samples]))
        remote = [[], []]
        # Use only the freshest received batch. Never replay held measurements.
        while self.pending and self.pending[0][0] + self.channel.delay_s <= t + 1e-9:
            sent, batch = self.pending.popleft()
            if t - sent > self.channel.max_age_s + 1e-9:
                self.expired_batches += 1
            else:
                remote = batch
        if self.mode == "stacked":
            return tuple(len(e) + len(r) for (e, _), r in zip(samples, remote))
        return tuple(len(tracker.update(t, e, r)) for tracker, (e, _), r
                     in zip(self.trackers, samples, remote))


def benchmark_cooperative_queue_sensing(
    *,
    seed: int = 107,
    delay_ms: float = 500.0,
    loss_rate: float = 0.10,
    visible_slots: int = 4,
    duration_s: float = 360.0,
    dt_s: float = 0.5,
    drain_limit_s: float = 180.0,
) -> dict[str, Any]:
    """Run paired ID-free cooperative queue sensing + FIFO queue audit across 6 signal arms."""
    from .queue_audit import audit_queues
    from .signal_control import (
        IntersectionConfig,
        _generate_intersection_demand,
        simulate_signal_control,
    )

    delay_s = max(0.0, float(delay_ms) / 1000.0)
    loss = min(1.0, max(0.0, float(loss_rate)))
    vis = max(0, min(12, int(visible_slots)))
    channel = QueueChannel(delay_s=delay_s, loss=loss, max_age_s=0.6, visible_slots=vis)
    cfg = IntersectionConfig(duration_s=duration_s, dt_s=dt_s, seed=int(seed))
    demand = _generate_intersection_demand(cfg)

    arm_specs = (
        ("fixed", "Fixed-Time 30s (Baseline)", "fixed_time", "ego", False),
        ("ego", "Ego-Only Max-Pressure (<=4 slots)", "max_pressure", "ego", False),
        ("stacked", "Naive Stacked (Ego + RSU Double-Count)", "max_pressure", "stacked", False),
        ("fused", "ID-Free Cooperative Fused (CI + Expiry)", "max_pressure", "fused", False),
        ("fused_cost", "ID-Free Fused + Switch-Loss Margin", "max_pressure", "fused", True),
        ("exact", "Exact Oracle Queue Reference", "max_pressure", "exact", False),
    )

    arms: dict[str, dict[str, Any]] = {}
    traces: dict[str, list[int]] = {}
    stride = max(1, int(round(2.0 / dt_s)))  # 2-second trace sampling for lightweight UI plotting
    max_trace_len = 0

    for key, label, ctrl, sensor_mode, switch_cost in arm_specs:
        sensor = IntersectionSensor(sensor_mode, seed=cfg.seed, channel=channel)
        res = simulate_signal_control(
            ctrl,
            perception_mode="ego_only",
            cfg=cfg,
            demand=demand,
            account_switch_loss=switch_cost,
            drain_limit_s=drain_limit_s,
            queue_sensor=sensor,
        )
        audit = audit_queues(demand, res, cfg.dt_s)
        q_trace = res["queue_total_trace"]
        sampled = [int(q_trace[i]) for i in range(0, len(q_trace), stride)]
        traces[key] = sampled
        max_trace_len = max(max_trace_len, len(sampled))
        arms[key] = {
            "mode": key,
            "label": label,
            "queue_mae_veh": round(float(res["queue_mae_veh"]), 3),
            "mean_delay_s": round(float(audit["mean_s"] or 0.0), 2),
            "accrued_delay_s": round(float(audit["accrued_s"] or 0.0), 2),
            "p95_wait_s": round(float(audit["p95_s"] or 0.0), 2),
            "over_60_pct": round(float(audit["over_60_pct"] or 0.0), 2),
            "left_at_cut": int(audit["left_at_cut"]),
            "cleared": bool(audit["cleared"]),
            "phase_switches": int(res["metrics"]["phase_switches"]),
            "expired_batches": int(sensor.expired_batches),
            "merged_pairs": int(sum(tr.merged for tr in sensor.trackers)),
            "rejected_packets": int(sum(tr.rejected for tr in sensor.trackers)),
        }

    # Independent 512-seed SUMO local PassageMemory summary (frozen protocol)
    passage_study_ref = {
        "protocol": "sumo-local-passage-512-seeds",
        "high_demand_no_ext_loss_s": 39.29,
        "high_demand_debounce_loss_s": 37.50,
        "high_demand_fixed_30s_loss_s": 30.85,
        "high_demand_passage_loss_s": 22.63,
        "high_demand_delta_vs_no_ext_s": -16.67,
        "high_demand_wins_512": 512,
        "caveat_light_demand_delta_s": 0.09,
        "caveat_uneven_ew_from_s": 13.45,
        "caveat_uneven_ew_to_s": 17.28,
        "offline_lab_path": "docs/passage_lab.html",
    }

    fused_arm = arms["fused"]
    stacked_arm = arms["stacked"]
    ego_arm = arms["ego"]
    fused_cost_arm = arms["fused_cost"]
    mae_red_vs_stacked = (
        round((1.0 - fused_arm["queue_mae_veh"] / max(1e-6, stacked_arm["queue_mae_veh"])) * 100.0, 1)
        if stacked_arm["queue_mae_veh"] > 0
        else 0.0
    )

    return {
        "protocol": "drivesense-cooperative-queue-passage-v1",
        "config": {
            "seed": int(seed),
            "delay_ms": round(delay_s * 1000.0, 1),
            "loss_rate": round(loss, 3),
            "max_age_ms": 600.0,
            "visible_slots": vis,
            "duration_s": float(duration_s),
            "drain_limit_s": float(drain_limit_s),
            "dt_s": float(dt_s),
            "trace_stride_s": round(stride * dt_s, 2),
        },
        "arms": arms,
        "summary": {
            "fused_queue_mae_veh": fused_arm["queue_mae_veh"],
            "stacked_queue_mae_veh": stacked_arm["queue_mae_veh"],
            "ego_queue_mae_veh": ego_arm["queue_mae_veh"],
            "mae_reduction_vs_stacked_pct": mae_red_vs_stacked,
            "fused_minus_ego_delay_s": round(fused_arm["mean_delay_s"] - ego_arm["mean_delay_s"], 2),
            "fused_cost_minus_fused_delay_s": round(fused_cost_arm["mean_delay_s"] - fused_arm["mean_delay_s"], 2),
            "expired_fallback_active": bool(delay_s > channel.max_age_s),
            "fused_expired_batches": fused_arm["expired_batches"],
            "fused_merged_pairs": fused_arm["merged_pairs"],
            "all_arms_cleared": all(a["cleared"] for a in arms.values()),
        },
        "traces": {
            "t_s": [round(i * stride * dt_s, 1) for i in range(max_trace_len)],
            "queue_total": traces,
        },
        "passage_study_ref": passage_study_ref,
    }

