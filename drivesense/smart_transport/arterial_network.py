"""Multi-intersection arterial network simulation with Robertson platoon dispersion.

Models a 4-intersection (1.2 km) signalized urban arterial corridor with:
  - Robertson's (1969) TRANSYT platoon dispersion model along inter-signal links
  - Finite link storage capacity (modeling upstream spillback / blocking)
  - One-way main-street progression and one cross approach per intersection
  - Time-varying cross-street tidal surge at intersection I2

Compares four network-level traffic signal coordination architectures under paired CRN:
  1. ``uncoordinated_fixed``: independent fixed-cycle timing with poor inter-signal offsets
  2. ``green_wave_coordinated``: fixed cycles synchronized via progression offsets
     phi_i = (i * L / v_prog) mod C (Morgan-Little green-band progression)
  3. ``distributed_max_pressure``: decentralized Varaiya (2013) Max-Pressure backpressure
     control weighting upstream queue minus downstream link occupancy (prevents spillback)
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from itertools import islice
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ArterialNetworkConfig:
    """Physical topology and signal timing (default: four intersections)."""

    num_intersections: int = 4
    link_length_m: float = 300.0
    cruise_speed_mps: float = 15.0          # nominal link travel time T_bar = 20.0 s
    max_link_storage_veh: float = 28.0      # finite link storage causing spillback if exceeded
    duration_s: float = 600.0               # 10-minute peak corridor evaluation
    dt_s: float = 1.0
    cycle_s: float = 60.0
    main_green_s: float = 32.0
    yellow_all_red_s: float = 4.0           # 3s yellow + 1s all-red per phase switch
    sat_flow_main_vps: float = 0.62         # ~2230 veh/h on arterial main street
    sat_flow_cross_vps: float = 0.45        # ~1620 veh/h on cross streets
    robertson_alpha: float = 0.35           # standard TRANSYT dispersion factor
    robertson_beta: float = 0.80            # minimum platoon travel time fraction
    seed: int = 19

    def __post_init__(self):
        if not isinstance(self.num_intersections, int) or self.num_intersections < 2:
            raise ValueError("At least two intersections required")
        positive = (self.duration_s, self.dt_s, self.link_length_m, self.cruise_speed_mps,
                    self.max_link_storage_veh, self.cycle_s, self.main_green_s,
                    self.yellow_all_red_s, self.sat_flow_main_vps, self.sat_flow_cross_vps)
        if any(not isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Lengths, durations, storage and rates must be finite and positive")
        if not isfinite(self.robertson_alpha) or self.robertson_alpha < 0 or not 0 < self.robertson_beta <= 1:
            raise ValueError("Invalid Robertson dispersion parameters")
        steps = self.duration_s / self.dt_s
        if steps < 1 or not isclose(steps, round(steps), rel_tol=0, abs_tol=1e-8):
            raise ValueError("Duration must contain a whole number of steps")
        if self.cycle_s <= 2.0 * self.yellow_all_red_s + max(10., self.main_green_s):
            raise ValueError("Cycle length too short for green phases and clearances")


def _generate_arterial_demands(cfg: ArterialNetworkConfig) -> dict[str, np.ndarray]:
    """Generate paired Poisson external arrivals at entry I0 and cross-streets C0..C3."""
    rng = np.random.default_rng(cfg.seed)
    n_steps = int(round(cfg.duration_s / cfg.dt_s))
    entry_main = np.zeros(n_steps, dtype=np.float64)
    cross_arr = np.zeros((cfg.num_intersections, n_steps), dtype=np.float64)

    for t in range(n_steps):
        # Main arterial arrival surge (platooned upstream entry)
        lam_main = 0.28 + 0.08 * np.sin(2.0 * np.pi * t * cfg.dt_s / 240.0)
        entry_main[t] = float(rng.poisson(lam_main * cfg.dt_s))
        for i in range(cfg.num_intersections):
            # Cross-street tidal demand surge at intersection I2 during [180..420s]
            if i == 2 and 180 <= t * cfg.dt_s < 420:
                lam_c = 0.24
            else:
                lam_c = 0.11
            cross_arr[i, t] = float(rng.poisson(lam_c * cfg.dt_s))

    return {"entry_main": entry_main, "cross_arr": cross_arr}


def simulate_arterial_coordination(
    strategy: str,
    *,
    cfg: ArterialNetworkConfig = ArterialNetworkConfig(),
    demands: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Simulate a 4-intersection signalized arterial corridor under a chosen coordination strategy."""
    if strategy not in (
        "uncoordinated_fixed",
        "green_wave_coordinated",
        "distributed_max_pressure",
        "v2i_platoon_max_pressure",
    ):
        raise ValueError(f"Unknown arterial coordination strategy: {strategy!r}")

    dem = demands if demands is not None else _generate_arterial_demands(cfg)
    n_int = cfg.num_intersections
    n_steps = int(round(cfg.duration_s / cfg.dt_s))
    for key, shape in (("entry_main", (n_steps,)), ("cross_arr", (n_int, n_steps))):
        values = np.asarray(dem.get(key), dtype=float)
        if values.shape != shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{key} must be finite nonnegative arrivals with shape {shape}")
    cross_green_s = cfg.cycle_s - cfg.main_green_s - 2.0 * cfg.yellow_all_red_s

    # Robertson (1969) platoon dispersion parameters between adjacent intersections
    t_bar = cfg.link_length_m / cfg.cruise_speed_mps
    t_min_steps = max(1, int(round(cfg.robertson_beta * t_bar / cfg.dt_s)))
    robertson_f = 1.0 / (1.0 + cfg.robertson_alpha * cfg.robertson_beta * t_bar / cfg.dt_s)

    # Link transit delay pipes (length t_min_steps) + dispersed flow state per internal link
    transit_pipes: list[deque[float]] = [deque([0.0] * t_min_steps, maxlen=t_min_steps) for _ in range(n_int - 1)]
    dispersed_rate = np.zeros(n_int - 1, dtype=np.float64)

    # This includes vehicles beyond the minimum travel time still held
    # in the geometric tail of the filter, not just the explicit pipes.
    in_transit = np.zeros(n_int - 1)
    peak_occupancy = np.zeros(n_int - 1)

    # Queues at each intersection: main approach and cross approach (continuous fluid/discrete vehs)
    q_main = np.zeros(n_int, dtype=np.float64)
    q_cross = np.zeros(n_int, dtype=np.float64)

    # Offsets for fixed-time strategies
    if strategy == "uncoordinated_fixed":
        # Deliberately poor / uncoordinated phase offsets (anti-progression)
        offsets = [(-i * cfg.cycle_s / 5) % cfg.cycle_s for i in range(n_int)]
    else:
        # Exact Morgan-Little green-wave offset: downstream green opens right as platoon arrives!
        offsets = [(i * t_bar) % cfg.cycle_s for i in range(n_int)]

    # Distributed Max-Pressure local controller state per intersection
    mp_phase = ["MAIN"] * n_int        # "MAIN" or "CROSS"
    mp_state = ["GREEN"] * n_int       # "GREEN" or "CHANGE"
    mp_elapsed = np.zeros(n_int, dtype=np.float64)
    mp_next = ["CROSS"] * n_int

    total_veh_time_main = 0.0
    total_veh_time_cross = 0.0
    total_stops_main = 0.0
    total_main_arrivals = 0.0
    total_main_exits = 0.0
    total_cross_exits = 0.0
    spillback_steps = 0

    green_log = np.zeros((n_int, n_steps), dtype=np.int8)   # 1=MAIN GREEN, 0=RED/CHANGE
    queue_trace = np.zeros(n_steps, dtype=np.float64)

    for step in range(n_steps):
        t = step * cfg.dt_s
        # 1. External arrivals at I0 main and all cross streets
        arr_i0 = float(dem["entry_main"][step])
        q_main[0] += arr_i0
        total_main_arrivals += arr_i0
        for i in range(n_int):
            q_cross[i] += float(dem["cross_arr"][i, step])

        # 2. Propagate internal arterial link arrivals via Robertson platoon dispersion
        for link_idx in range(n_int - 1):
            delayed_dep = transit_pipes[link_idx][0]
            dispersed_rate[link_idx] = robertson_f * delayed_dep + (1.0 - robertson_f) * dispersed_rate[link_idx]
            dispersed_rate[link_idx] = min(dispersed_rate[link_idx], in_transit[link_idx])
            in_transit[link_idx] -= dispersed_rate[link_idx]
            q_main[link_idx + 1] += dispersed_rate[link_idx]

        # 3. Determine active signal state at each intersection
        is_main_green = [False] * n_int
        is_cross_green = [False] * n_int

        for i in range(n_int):
            if strategy in ("uncoordinated_fixed", "green_wave_coordinated"):
                local_t = (t - offsets[i]) % cfg.cycle_s
                if local_t < cfg.main_green_s:
                    is_main_green[i] = True
                elif cfg.main_green_s + cfg.yellow_all_red_s <= local_t < cfg.main_green_s + cfg.yellow_all_red_s + cross_green_s:
                    is_cross_green[i] = True
            else:
                # Decentralized Varaiya Max-Pressure with downstream spillback pressure term!
                if mp_state[i] == "GREEN":
                    if mp_phase[i] == "MAIN":
                        is_main_green[i] = True
                    else:
                        is_cross_green[i] = True

                    # Backpressure on main: upstream queue minus weighted downstream congestion
                    down_q = q_main[i + 1] + in_transit[i] if i < n_int - 1 else 0.0
                    spill_penalty = 0.65 * down_q if down_q > 0.6 * cfg.max_link_storage_veh else 0.20 * down_q
                    # V2I upstream platoon lookahead: intersection i observes vehicles already discharged
                    # from upstream I_{i-1} approaching within the next ~8s to hold/open green waves!
                    platoon_lookahead = 0.0
                    if strategy == "v2i_platoon_max_pressure" and i > 0:
                        pipe = transit_pipes[i - 1]
                        # Index zero was already fed to the dispersion filter this tick.
                        look_n = int(8.0 / cfg.dt_s)
                        upcoming = sum(islice(pipe, 1, look_n + 1))
                        platoon_lookahead = 1.6 * upcoming + 2.5 * dispersed_rate[i - 1] / cfg.dt_s
                    p_main = max(0.0, q_main[i] + platoon_lookahead - spill_penalty) * cfg.sat_flow_main_vps
                    p_cross = q_cross[i] * cfg.sat_flow_cross_vps

                    want_switch = False
                    if mp_elapsed[i] + cfg.dt_s + 1e-9 >= 44.0:
                        want_switch = True
                    elif mp_elapsed[i] + cfg.dt_s + 1e-9 >= 10.0:
                        if mp_phase[i] == "MAIN" and (p_cross > p_main + 0.8 or (q_main[i] + platoon_lookahead < 0.6 and q_cross[i] >= 1.5)):
                            want_switch = True
                        elif mp_phase[i] == "CROSS" and (p_main > p_cross + 0.8 or (q_cross[i] < 0.6 and q_main[i] + platoon_lookahead >= 1.5)):
                            want_switch = True

                    if want_switch:
                        mp_state[i] = "CHANGE"
                        mp_next[i] = "CROSS" if mp_phase[i] == "MAIN" else "MAIN"
                        mp_elapsed[i] = 0.0
                    else:
                        mp_elapsed[i] += cfg.dt_s
                else:
                    mp_elapsed[i] += cfg.dt_s
                    if mp_elapsed[i] + 1e-9 >= cfg.yellow_all_red_s:
                        mp_phase[i] = mp_next[i]
                        mp_state[i] = "GREEN"
                        mp_elapsed[i] = 0.0

            green_log[i, step] = 1 if is_main_green[i] else 0

        # 4. Execute discharges respecting finite downstream link storage (spillback physics!)
        blocked = False
        for i in range(n_int):
            if is_main_green[i]:
                # Downstream remaining storage caps discharge if next link is jammed
                if i < n_int - 1:
                    occupied = q_main[i + 1] + in_transit[i]
                    available = max(0., cfg.max_link_storage_veh - occupied)
                    requested = min(q_main[i], cfg.sat_flow_main_vps * cfg.dt_s)
                    disch = min(requested, available)
                    blocked |= bool(requested - disch > 1e-9)
                    in_transit[i] += disch
                    peak_occupancy[i] = max(peak_occupancy[i], occupied + disch)
                    q_main[i] -= disch
                    transit_pipes[i].append(disch)
                else:
                    disch = min(q_main[i], cfg.sat_flow_main_vps * cfg.dt_s)
                    q_main[i] -= disch
                    total_main_exits += disch
            else:
                if i < n_int - 1:
                    transit_pipes[i].append(0.0)
                # Arrivals hitting red at intersection i incur a main-street stop
                arr_now = arr_i0 if i == 0 else dispersed_rate[i - 1]
                total_stops_main += arr_now

            if is_cross_green[i]:
                disch_c = min(q_cross[i], cfg.sat_flow_cross_vps * cfg.dt_s)
                q_cross[i] -= disch_c
                total_cross_exits += disch_c

        # Count a blocked second once, even with multiple saturated links.
        spillback_steps += int(blocked)
        # 5. Accumulate total queued vehicle-seconds (exact Little's Law network delay integral!)
        total_veh_time_main += float(np.sum(q_main)) * cfg.dt_s
        total_veh_time_cross += float(np.sum(q_cross)) * cfg.dt_s
        queue_trace[step] = float(np.sum(q_main) + np.sum(q_cross))

    total_cross_arrivals = float(np.sum(dem["cross_arr"]))
    total_arrivals = (total_main_arrivals + total_cross_arrivals) or 1.0
    mean_main_delay = total_veh_time_main / (total_main_arrivals or 1.0)
    mean_network_delay = (total_veh_time_main + total_veh_time_cross) / total_arrivals
    free_flow_corridor_tt = (n_int - 1) * t_bar
    mean_arterial_tt = free_flow_corridor_tt + mean_main_delay
    stops_per_main_veh = total_stops_main / (total_main_arrivals or 1.0)
    network_throughput_vph = (total_main_exits + total_cross_exits) * 3600.0 / cfg.duration_s

    return {
        "metrics": {
            "strategy": strategy,
            "mean_arterial_travel_time_s": round(mean_arterial_tt, 2),
            "mean_main_delay_s": round(mean_main_delay, 2),
            "mean_network_delay_s": round(mean_network_delay, 2),
            "stops_per_arterial_veh": round(stops_per_main_veh, 3),
            "network_throughput_vph": round(network_throughput_vph, 1),
            "max_total_network_queue_veh": round(float(np.max(queue_trace)), 1),
            "spillback_seconds": spillback_steps * cfg.dt_s,
        },
        "accounting": {
            "main_queued": float(q_main.sum()),
            "main_in_transit": float(in_transit.sum()),
            "main_exits": float(total_main_exits),
            "cross_queued": float(q_cross.sum()),
            "cross_exits": float(total_cross_exits),
            "peak_link_occupancy": peak_occupancy.tolist(),
        },
        "green_bands": green_log.tolist(),
        "total_queue_trace": [round(float(v), 2) for v in queue_trace],
    }


def benchmark_arterial_coordination(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 73, 101),
) -> dict[str, Any]:
    """5-seed paired CRN comparison across 4-intersection urban arterial control strategies."""
    if not seeds:
        raise ValueError("At least one seed required")
    strategies = (
        "uncoordinated_fixed",
        "green_wave_coordinated",
        "distributed_max_pressure",
        "v2i_platoon_max_pressure",
    )
    grouped: dict[str, list[dict[str, float]]] = {s: [] for s in strategies}
    rep_runs: dict[str, Any] = {}

    for idx, sd in enumerate(seeds):
        cfg = ArterialNetworkConfig(seed=int(sd))
        dem = _generate_arterial_demands(cfg)
        for strat in strategies:
            out = simulate_arterial_coordination(strat, cfg=cfg, demands=dem)
            grouped[strat].append(out["metrics"])
            if idx == 0:
                rep_runs[strat] = {
                    "metrics": out["metrics"],
                    "total_queue_trace": out["total_queue_trace"],
                    # First 180s green-band matrix (4 intersections x 180s) for clean space-time plot
                    "green_bands_180s": [row[:180] for row in out["green_bands"]],
                }

    summary = []
    for strat in strategies:
        items = grouped[strat]
        row: dict[str, Any] = {"strategy": strat, "n_seeds": len(items)}
        for k in (
            "mean_arterial_travel_time_s", "mean_main_delay_s", "mean_network_delay_s",
            "stops_per_arterial_veh", "network_throughput_vph", "max_total_network_queue_veh", "spillback_seconds",
        ):
            vals = np.array([float(it[k]) for it in items], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 3)
            row[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
        summary.append(row)

    return {
        "protocol": "drivesense-arterial-network-coordination-v2",
        "seeds": list(seeds),
        "config": asdict(ArterialNetworkConfig()),
        "summary": summary,
        "representative_runs": rep_runs,
    }
