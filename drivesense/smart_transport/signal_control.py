"""Perception-driven adaptive traffic signal control with VRU safety clearance extension.

Closes the full Intelligent Transportation Systems (ITS) loop from multi-sensor road
perception and virtual queue sensors to closed-loop intersection actuation:
  1. FixedTimeSignalController: classical fixed-cycle timing (30s NS / 30s EW + 4s change)
  2. MaxPressureSignalController: queue-balancing actuated control (Varaiya 2013) driven by
     virtual-loop approach queues, adapting automatically to asymmetric traffic surges
  3. SafetyAwareAdaptiveSignalController: couples Max-Pressure queue balancing with live
     VRU crosswalk occupancy / probabilistic collision risk P_coll, triggering bounded
     all-red clearance extensions whenever a crossing pedestrian remains in the conflict box

Evaluates vehicle delay, maximum queue length, discharge throughput, and VRU clearance
violations under paired Common Random Numbers (CRN) across both Ego-Only and Cooperative
V2I perception quality levels.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import ceil, isfinite
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class IntersectionConfig:
    """Two-phase signalized intersection simulation parameters."""

    duration_s: float = 360.0
    dt_s: float = 1.0
    saturation_flow_vps: float = 0.55       # ~1980 veh/h per approach during green
    yellow_s: float = 3.0
    base_all_red_s: float = 1.0
    max_all_red_extension_s: float = 6.0
    min_green_s: float = 10.0
    max_green_s: float = 45.0
    fixed_green_s: float = 30.0
    vru_arrival_rate_ps: float = 0.045      # average ~16 crossing VRUs over 6 min
    vru_crossing_time_s: float = 9.0
    vru_occlusion_fraction: float = 0.35    # fraction of VRUs occluded from onboard-only sensor
    seed: int = 19

    def __post_init__(self):
        positive = (self.duration_s, self.dt_s, self.saturation_flow_vps, self.yellow_s,
                    self.base_all_red_s, self.min_green_s, self.max_green_s, self.fixed_green_s,
                    self.vru_crossing_time_s)
        if not all(isfinite(x) and x > 0 for x in positive):
            raise ValueError("Signal durations and saturation rate must be finite and positive")
        first_allowed = ceil(self.min_green_s / self.dt_s - 1e-10) * self.dt_s
        if first_allowed > self.max_green_s + 1e-9:
            raise ValueError("No whole number of ticks meets both green bounds")
        if (self.max_green_s < self.min_green_s or self.dt_s > self.max_green_s
                or not all(isfinite(x) and x >= 0 for x in
                           (self.max_all_red_extension_s, self.vru_arrival_rate_ps))
                or not 0 <= self.vru_occlusion_fraction <= 1):
            raise ValueError("Invalid green limits, extension or VRU parameters")


@dataclass(frozen=True)
class SignalControlMetrics:
    """Quantitative efficiency and VRU safety metrics for one intersection control policy."""

    controller: str
    perception_mode: str
    total_vehicles_arrived: int
    total_vehicles_served: int
    mean_delay_s_per_veh: float
    p95_queue_veh: float
    max_queue_veh: int
    throughput_vph: float
    total_vru_crossings: int
    vru_clearance_violations: int
    vru_violation_rate: float
    safety_extensions_triggered: int
    total_extension_seconds: float
    phase_switches: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _generate_intersection_demand(cfg: IntersectionConfig) -> dict[str, Any]:
    """Generate paired non-stationary vehicle arrivals and crossing VRU events (CRN)."""
    rng = np.random.default_rng(cfg.seed)
    n_steps = int(round(cfg.duration_s / cfg.dt_s))
    arrivals_ns = np.zeros(n_steps, dtype=np.int32)
    arrivals_ew = np.zeros(n_steps, dtype=np.int32)
    vru_events: list[dict[str, Any]] = []

    for step in range(n_steps):
        t = step * cfg.dt_s
        # Asymmetric demand waves: NS tidal peak [40..170s], EW tidal peak [190..320s]
        if 40.0 <= t < 170.0:
            lam_ns, lam_ew = 0.36, 0.11
        elif 190.0 <= t < 320.0:
            lam_ns, lam_ew = 0.11, 0.36
        else:
            lam_ns, lam_ew = 0.20, 0.20
        arrivals_ns[step] = int(rng.poisson(lam_ns * cfg.dt_s))
        arrivals_ew[step] = int(rng.poisson(lam_ew * cfg.dt_s))

        # Stochastic crossing VRU arrivals (walking across either NS or EW conflict box)
        if rng.random() < cfg.vru_arrival_rate_ps * cfg.dt_s:
            cross_time = float(rng.uniform(cfg.vru_crossing_time_s * 0.75, cfg.vru_crossing_time_s * 1.45))
            vru_events.append({
                "vru_id": len(vru_events) + 1,
                "start_s": float(t),
                "end_s": float(t + cross_time),
                # Approach whose release into green would conflict with this crossing pedestrian
                "conflicting_phase": "NS" if rng.random() < 0.5 else "EW",
                "occluded_to_ego": bool(rng.random() < cfg.vru_occlusion_fraction),
                "rsu_detected": bool(rng.random() < 0.96),
            })

    return {
        "n_steps": n_steps,
        "arrivals_ns": arrivals_ns,
        "arrivals_ew": arrivals_ew,
        "vru_events": vru_events,
    }


def _green_end_reason(controller, cfg, elapsed, current, opposing, account_switch_loss):
    """Choose a reason at the end of a green tick, using only observed counts."""
    if controller == "fixed_time":
        return "fixed" if elapsed + 1e-9 >= cfg.fixed_green_s else None
    # A green cannot be extended by a partial simulation tick.
    if elapsed + cfg.dt_s > cfg.max_green_s + 1e-9:
        return "limit"
    if elapsed + 1e-9 < cfg.min_green_s:
        return None
    if current < 0.8 and opposing >= 2.0:
        return "empty"
    if controller == "bounded_exhaustive":
        return None
    margin = 2.0
    if account_switch_loss and current >= 0.8:
        margin += cfg.saturation_flow_vps * (cfg.yellow_s + cfg.base_all_red_s)
    return "pressure" if opposing > current + margin else None


def _validate_arrivals(values, n_steps):
    a = np.asarray(values)
    if a.shape != (n_steps,) or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected one finite arrival count per tick")
    if (a < 0).any() or (a != np.floor(a)).any():
        raise ValueError("Arrival counts must be nonnegative integers")
    return a


def simulate_signal_control(
    controller: str,
    *,
    perception_mode: str = "cooperative_v2i",
    cfg: IntersectionConfig = IntersectionConfig(),
    demand: dict[str, Any] | None = None,
    account_switch_loss: bool = False,
    drain_limit_s: float = 0.0,
    queue_sensor: Callable[[float, int, int], tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Simulate closed-loop traffic signal control coupled with road perception quality.

    Parameters
    ----------
    controller:
        One of ``fixed_time``, ``max_pressure``, ``safety_aware_max_pressure`` or
        ``bounded_exhaustive``. The latter retains minimum/maximum greens and
        the empty-approach trigger, disabling only the pressure-difference trigger.
    perception_mode:
        One of ``ego_only`` (misses bus-occluded VRUs + noisy queues) or
        ``cooperative_v2i`` (96% VRU perception recall + accurate queue counts).
    account_switch_loss:
        Add the saturation service lost during phase change to the switching
        margin when both directions have work. Does not change clearance times.
    drain_limit_s:
        Optional additional simulation time without new arrivals. Stops at the
        first empty tick boundary after demand ends. Metrics cover the entire
        simulated interval. The original boundary is returned as demand_steps.
    queue_sensor:
        Optional simulated sensor receiving time and pre-discharge queue sizes.
        Only its estimates reach pressure logic. VRU detection remains unchanged.
    """
    if controller not in ("fixed_time", "max_pressure", "safety_aware_max_pressure", "bounded_exhaustive"):
        raise ValueError(f"Unknown signal controller: {controller!r}")
    if perception_mode not in ("ego_only", "cooperative_v2i"):
        raise ValueError(f"Unknown perception_mode: {perception_mode!r}")

    if not isfinite(cfg.dt_s) or cfg.dt_s <= 0 or not isfinite(drain_limit_s) or drain_limit_s < 0:
        raise ValueError("Expected a positive time step and nonnegative drain limit")
    drain_steps = int(drain_limit_s / cfg.dt_s + 1e-9)
    dem = demand if demand is not None else _generate_intersection_demand(cfg)
    rng = np.random.default_rng(cfg.seed + 313)
    n_steps = dem["n_steps"]
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)) or n_steps <= 0:
        raise ValueError("Nonempty demand required")
    arr_ns = _validate_arrivals(dem["arrivals_ns"], n_steps)
    arr_ew = _validate_arrivals(dem["arrivals_ew"], n_steps)
    vrus = dem["vru_events"]
    for v in vrus:
        if (v["conflicting_phase"] not in ("NS", "EW") or not isfinite(v["start_s"])
                or not isfinite(v["end_s"]) or v["start_s"] >= v["end_s"]):
            raise ValueError("A crossing requires a valid phase and finite increasing times")

    # Track individual vehicle arrival times for exact delay accounting
    q_ns: deque[float] = deque()
    q_ew: deque[float] = deque()
    delays_served: list[float] = []
    queue_totals: list[int] = []
    ns_trace: list[int] = []
    ew_trace: list[int] = []
    queue_errors = []
    phase_trace = []
    green_ends = []

    active_phase = "NS"        # "NS" or "EW"
    state = "GREEN"            # "GREEN", "YELLOW", "ALL_RED"
    state_ticks = 0
    all_red_ext_used = 0.0
    next_phase = "EW"
    phase_switches = 0
    safety_extensions = 0
    total_ext_s = 0.0
    discharge_carry = 0.0

    # Track per-VRU violation flag (True if conflicting phase turns GREEN while VRU is still in box)
    vru_violated: set[int] = set()

    def _active_vrus_for_phase(t_now: float, phase: str) -> list[dict[str, Any]]:
        return [
            v for v in vrus
            if v["conflicting_phase"] == phase and v["start_s"] <= t_now < v["end_s"]
        ]

    def _perceived_vru_risk(t_now: float, phase: str) -> float:
        active = _active_vrus_for_phase(t_now, phase)
        if not active:
            return 0.0
        max_risk = 0.0
        for v in active:
            if perception_mode == "ego_only":
                detected = (not v["occluded_to_ego"]) and (rng.random() < 0.92)
            else:
                detected = (not v["occluded_to_ego"]) or v["rsu_detected"]
            if detected:
                # Risk peaks as remaining clearance time is small but nonzero
                rem = max(0.1, v["end_s"] - t_now)
                max_risk = max(max_risk, min(0.98, 0.45 + 0.50 * min(1.0, rem / 4.0)))
        return max_risk

    for step in range(n_steps + drain_steps):
        if step >= n_steps and not q_ns and not q_ew:
            break
        t = step * cfg.dt_s
        state_elapsed = state_ticks * cfg.dt_s
        if step < n_steps:
            q_ns.extend([t] * int(arr_ns[step]))
            q_ew.extend([t] * int(arr_ew[step]))

        # Perceived queue counts (ego_only suffers mild occlusion undercounting of distant queues)
        if queue_sensor is not None:
            obs_ns, obs_ew = queue_sensor(t, len(q_ns), len(q_ew))
            if not all(np.isfinite(q) and q >= 0 for q in (obs_ns, obs_ew)):
                raise ValueError("Expected two nonnegative finite queue estimates")
        elif perception_mode == "ego_only":
            obs_ns = max(0.0, len(q_ns) * 0.85 + float(rng.normal(0.0, 0.8)))
            obs_ew = max(0.0, len(q_ew) * 0.85 + float(rng.normal(0.0, 0.8)))
        else:
            obs_ns = max(0.0, len(q_ns) + float(rng.normal(0.0, 0.25)))
            obs_ew = max(0.0, len(q_ew) + float(rng.normal(0.0, 0.25)))

        queue_errors.extend((abs(obs_ns - len(q_ns)), abs(obs_ew - len(q_ew))))
        phase_trace.append(active_phase if state == "GREEN" else state)

        # Discharge queued vehicles during active GREEN
        if state == "GREEN":
            # Check real safety ground-truth: if conflicting VRU is inside box right after green release
            if state_ticks == 0:
                for v in _active_vrus_for_phase(t, active_phase):
                    # VRU entered before green turned on and was still clearing the crosswalk
                    if v["start_s"] < t:
                        vru_violated.add(v["vru_id"])

            discharge_carry += cfg.saturation_flow_vps * cfg.dt_s
            # Ten 0.1-vehicle increments can sum to 0.9999999999999999.
            n_discharge = int(discharge_carry + 1e-12)
            discharge_carry = max(0., discharge_carry - n_discharge)
            q_cur = q_ns if active_phase == "NS" else q_ew
            for _ in range(min(n_discharge, len(q_cur))):
                arr_t = q_cur.popleft()
                delays_served.append(t - arr_t)

            cur_q, opp_q = (obs_ns, obs_ew) if active_phase == "NS" else (obs_ew, obs_ns)
            reason = _green_end_reason(controller, cfg, (state_ticks + 1) * cfg.dt_s, cur_q, opp_q,
                                       account_switch_loss)
            if reason:
                green_ends.append({"step": step, "phase": active_phase, "reason": reason,
                                   "current": float(cur_q), "opposing": float(opp_q)})
                state = "YELLOW"
                state_ticks = 0
                next_phase = "EW" if active_phase == "NS" else "NS"
                discharge_carry = 0.0
            else:
                state_ticks += 1

        elif state == "YELLOW":
            state_ticks += 1
            if state_ticks * cfg.dt_s + 1e-9 >= cfg.yellow_s:
                state = "ALL_RED"
                state_ticks = 0
                all_red_ext_used = 0.0

        elif state == "ALL_RED":
            # Charge only extra all-red ticks actually simulated. A hold
            # requested at the horizon does not add unobserved waiting time.
            if state_elapsed + 1e-9 >= cfg.base_all_red_s:
                if all_red_ext_used == 0:
                    safety_extensions += 1
                all_red_ext_used += cfg.dt_s
                total_ext_s += cfg.dt_s
            state_ticks += 1
            if state_ticks * cfg.dt_s + 1e-9 >= cfg.base_all_red_s:
                # The next green would start at the END of this tick. Sample
                # the simulated crossing state at that boundary, not one tick early.
                hold_for_safety = (
                    controller == "safety_aware_max_pressure"
                    and all_red_ext_used + cfg.dt_s <= cfg.max_all_red_extension_s + 1e-9
                    and _perceived_vru_risk((step+1) * cfg.dt_s, next_phase) >= 0.25
                )
                if not hold_for_safety:
                    active_phase = next_phase
                    state = "GREEN"
                    state_ticks = 0
                    phase_switches += 1

        queue_totals.append(len(q_ns) + len(q_ew))
        ns_trace.append(len(q_ns))
        ew_trace.append(len(q_ew))

    # Account for residual waiting time of vehicles still in queue at horizon end
    t_end = len(queue_totals) * cfg.dt_s
    all_delays = list(delays_served) + [t_end - a for a in q_ns] + [t_end - a for a in q_ew]
    arrived = int(np.sum(arr_ns) + np.sum(arr_ew))
    served = len(delays_served)
    metrics = SignalControlMetrics(
        controller=controller,
        perception_mode=perception_mode,
        total_vehicles_arrived=arrived,
        total_vehicles_served=served,
        mean_delay_s_per_veh=round(float(np.mean(all_delays)) if all_delays else 0.0, 3),
        p95_queue_veh=round(float(np.percentile(queue_totals, 95)) if queue_totals else 0.0, 2),
        max_queue_veh=int(max(queue_totals)) if queue_totals else 0,
        throughput_vph=round(served * 3600.0 / t_end, 1),
        total_vru_crossings=len(vrus),
        vru_clearance_violations=len(vru_violated),
        vru_violation_rate=round(len(vru_violated) / max(1, len(vrus)), 4),
        safety_extensions_triggered=safety_extensions,
        total_extension_seconds=round(total_ext_s, 9),
        phase_switches=phase_switches,
    )
    return {
        "metrics": metrics.to_dict(),
        "queue_mae_veh": float(np.mean(queue_errors)) if queue_errors else 0.0,
        "phase_trace": phase_trace,
        "green_ends": green_ends,
        "demand_steps": int(n_steps),
        "drain_steps": len(queue_totals) - int(n_steps),
        "queues_cleared": not q_ns and not q_ew,
        "queue_ns_trace": ns_trace,
        "queue_ew_trace": ew_trace,
        "queue_total_trace": queue_totals,
    }


def benchmark_signal_control_suite(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 73, 101),
) -> dict[str, Any]:
    """Paired multi-seed benchmark linking perception quality to intersection delay & VRU safety."""
    arms = (
        ("fixed_time", "ego_only", "Fixed-Time (30s/30s)"),
        ("max_pressure", "cooperative_v2i", "Max-Pressure (Queue Only)"),
        ("safety_aware_max_pressure", "ego_only", "Safety-Aware MP (Ego-Only)"),
        ("safety_aware_max_pressure", "cooperative_v2i", "Safety-Aware MP (Coop V2I)"),
    )
    grouped: dict[str, list[dict[str, Any]]] = {label: [] for _, _, label in arms}
    rep_traces: dict[str, Any] = {}

    for idx, sd in enumerate(seeds):
        cfg = IntersectionConfig(seed=int(sd))
        dem = _generate_intersection_demand(cfg)
        for ctrl, pmode, label in arms:
            res = simulate_signal_control(ctrl, perception_mode=pmode, cfg=cfg, demand=dem)
            grouped[label].append(res["metrics"])
            if idx == 0:
                rep_traces[label] = {
                    "queue_total_trace": res["queue_total_trace"],
                    "metrics": res["metrics"],
                }

    summary = []
    for ctrl, pmode, label in arms:
        items = grouped[label]
        row: dict[str, Any] = {"label": label, "controller": ctrl, "perception_mode": pmode, "n_seeds": len(items)}
        for k in ("mean_delay_s_per_veh", "p95_queue_veh", "max_queue_veh", "throughput_vph", "vru_violation_rate", "vru_clearance_violations", "safety_extensions_triggered"):
            vals = np.array([float(it[k]) for it in items], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        summary.append(row)

    return {
        "protocol": "drivesense-perception-driven-signal-control-v1",
        "seeds": list(seeds),
        "summary": summary,
        "representative_traces": rep_traces,
    }
