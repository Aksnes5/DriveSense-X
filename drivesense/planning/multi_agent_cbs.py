"""Cooperative Autonomous Intersection Manager (AIM) with Conflict-Based Search (CBS) Tile Reservation.

Implements signal-free V2I multi-agent spatiotemporal trajectory reservation inside a
4-way urban intersection (inspired by Dresner & Stone JAIR 2008 + Sharon et al. AIJ 2015 CBS):
  - Discretizes the 10 m x 10 m intersection conflict box into a 4x4 grid of 2.5 m tiles
    over time slots (dt = 0.25 s) with safety buffer padding.
  - Supports 12 intersection movements (straight, left-turn quadratic Bezier, right-turn arc)
    across N/S/E/W approaches.
  - Resolves multi-agent tile conflicts using 2-branch Conflict-Based Search (CBS) over
    non-committed approaching vehicles to minimize total joint delay while guaranteeing
    zero spatiotemporal tile collisions and strict same-lane headway separation.
  - Benchmarks Fixed-Time 4-Phase Signal vs Actuated Max-Pressure Signal vs Cooperative V2I AIM-CBS
    on paired Common Random Number (CRN) arrival streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AIMConfig:
    """Physical and V2I reservation geometry for the 4-way intersection."""

    box_half_m: float = 5.0
    grid_n: int = 4                 # 4x4 tiles of 2.5 m x 2.5 m
    dt_s: float = 0.25
    comm_range_m: float = 75.0      # V2I reservation zone entry distance
    commit_dist_m: float = 22.0     # Cannot replan once closer than 22 m to stop line
    v_cruise_mps: float = 12.0
    v_turn_mps: float = 7.5
    same_lane_headway_s: float = 1.5
    tile_time_buffer_slots: int = 1  # ±0.25 s temporal clearance buffer per tile
    sim_horizon_s: float = 180.0
    arrival_rate_vps_per_approach: float = 0.20  # 0.80 veh/s total (~2880 vph across 4 approaches!)


# 12 canonical movements: (approach, turn) -> (lane_id, phase_group_id)
# 4 conflict-free signal phases:
#   0: N/S straight+right, 1: N/S left, 2: E/W straight+right, 3: E/W left
MOVEMENT_SPEC: dict[tuple[str, str], tuple[str, int]] = {
    ("S", "S"): ("S_thru", 0), ("S", "R"): ("S_thru", 0), ("S", "L"): ("S_left", 1),
    ("N", "S"): ("N_thru", 0), ("N", "R"): ("N_thru", 0), ("N", "L"): ("N_left", 1),
    ("W", "S"): ("W_thru", 2), ("W", "R"): ("W_thru", 2), ("W", "L"): ("W_left", 3),
    ("E", "S"): ("E_thru", 2), ("E", "R"): ("E_thru", 2), ("E", "L"): ("E_left", 3),
}


def movement_box_waypoints(approach: str, turn: str, *, half_m: float = 5.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return quadratic Bezier control points ``(P0, P1, P2)`` traversing the 10 m x 10 m intersection box.

    Right-hand driving convention (lane offset = 2.2 m from road centerline).
    """
    off = 2.2
    h = float(half_m)
    # Define canonical Southbound-entering (heading +Y from y=-h) paths, then rotate by approach
    if turn == "S":
        pts = np.array([[off, -h], [off, 0.0], [off, h]], dtype=np.float64)
    elif turn == "R":
        pts = np.array([[off, -h], [off, -off], [h, -off]], dtype=np.float64)
    else:  # Left turn across opposing stream
        pts = np.array([[off, -h], [off, off], [-h, off]], dtype=np.float64)

    # Rotate canonical South-approach (heading +Y) to N (180 deg), W (-90 deg), E (+90 deg)
    rot_deg = {"S": 0.0, "W": -90.0, "N": 180.0, "E": 90.0}[approach]
    rad = np.radians(rot_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    r_mat = np.array([[c, -s], [s, c]], dtype=np.float64)
    rot_pts = (r_mat @ pts.T).T
    return rot_pts[0], rot_pts[1], rot_pts[2]


def sample_box_trajectory_tiles(
    approach: str,
    turn: str,
    entry_slot: int,
    cfg: AIMConfig,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, float, float]], float]:
    """Return ``(buffered_tile_cells, raw_xy_trace, traversal_time_s)`` for a vehicle entering at ``entry_slot``."""
    p0, p1, p2 = movement_box_waypoints(approach, turn, half_m=cfg.box_half_m)
    # Estimate Bezier arc length numerically
    u_dense = np.linspace(0.0, 1.0, 25)
    pts = ((1 - u_dense) ** 2)[:, None] * p0 + (2 * (1 - u_dense) * u_dense)[:, None] * p1 + (u_dense ** 2)[:, None] * p2
    arc_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    speed = cfg.v_cruise_mps if turn == "S" else cfg.v_turn_mps
    trav_s = arc_len / speed
    n_slots = max(2, int(np.ceil(trav_s / cfg.dt_s)))

    tile_w = (2.0 * cfg.box_half_m) / cfg.grid_n
    cells_set: set[tuple[int, int, int]] = set()
    xy_trace: list[tuple[int, float, float]] = []

    for k in range(n_slots + 1):
        u = min(1.0, k / max(1, n_slots))
        xy = ((1 - u) ** 2) * p0 + (2 * (1 - u) * u) * p1 + (u ** 2) * p2
        slot = entry_slot + k
        xy_trace.append((slot, float(xy[0]), float(xy[1])))
        # Occupy vehicle footprint (radius 1.15 m) across touched tiles + temporal safety buffer
        for dx, dy in ((0.0, 0.0), (0.95, 0.0), (-0.95, 0.0), (0.0, 0.95), (0.0, -0.95)):
            gx = int(np.floor((xy[0] + dx + cfg.box_half_m) / tile_w))
            gy = int(np.floor((xy[1] + dy + cfg.box_half_m) / tile_w))
            if 0 <= gx < cfg.grid_n and 0 <= gy < cfg.grid_n:
                for dt_off in range(-cfg.tile_time_buffer_slots, cfg.tile_time_buffer_slots + 1):
                    cells_set.add((gx, gy, slot + dt_off))

    return sorted(cells_set), xy_trace, trav_s


@dataclass
class VehicleArrival:
    vid: int
    approach: str
    turn: str
    lane_id: str
    phase_group: int
    t_spawn_s: float
    t_earliest_entry_s: float
    weight: float = 1.0  # >1 for transit/priority vehicles


def generate_intersection_arrivals(cfg: AIMConfig, *, seed: int = 19) -> list[VehicleArrival]:
    """Generate deterministic Poisson multi-approach vehicle arrivals over ``cfg.sim_horizon_s``."""
    rng = np.random.default_rng(int(seed))
    approaches = ("S", "N", "W", "E")
    turns = ("S", "L", "R")
    turn_probs = (0.58, 0.24, 0.18)
    arrivals: list[VehicleArrival] = []
    vid = 0

    for app in approaches:
        t = float(rng.exponential(1.0 / cfg.arrival_rate_vps_per_approach))
        while t < cfg.sim_horizon_s:
            turn = str(rng.choice(turns, p=turn_probs))
            lane_id, phase_g = MOVEMENT_SPEC[(app, turn)]
            free_travel_s = cfg.comm_range_m / cfg.v_cruise_mps
            # ~10% priority transit/emergency vehicles with higher delay weight
            w = 3.0 if rng.random() < 0.10 else 1.0
            arrivals.append(
                VehicleArrival(
                    vid=vid,
                    approach=app,
                    turn=turn,
                    lane_id=lane_id,
                    phase_group=phase_g,
                    t_spawn_s=t,
                    t_earliest_entry_s=t + free_travel_s,
                    weight=w,
                )
            )
            vid += 1
            t += float(rng.exponential(1.0 / cfg.arrival_rate_vps_per_approach))

    arrivals.sort(key=lambda a: a.t_earliest_entry_s)
    return arrivals


class CooperativeAIMCBS:
    """Conflict-Based Search (CBS) Spatiotemporal Tile Reservation Manager."""

    def __init__(self, cfg: AIMConfig = AIMConfig()):
        self.cfg = cfg
        self.grid_owner: dict[tuple[int, int, int], int] = {}
        self.reservations: dict[int, dict[str, Any]] = {}
        self.lane_last_slot: dict[str, int] = {}
        self.cbs_replan_events: int = 0

    def _find_earliest_slot(
        self,
        veh: VehicleArrival,
        min_slot: int,
        blocked_cells: set[tuple[int, int, int]] | None = None,
        ignore_vid: int | None = None,
    ) -> tuple[int, list[tuple[int, int, int]], list[tuple[int, float, float]], float]:
        cfg = self.cfg
        slot = min_slot
        for _ in range(400):
            cells, trace, trav_s = sample_box_trajectory_tiles(veh.approach, veh.turn, slot, cfg)
            conflict = False
            for c in cells:
                if blocked_cells is not None and c in blocked_cells:
                    conflict = True
                    break
                owner = self.grid_owner.get(c)
                if owner is not None and owner != ignore_vid:
                    conflict = True
                    break
            if not conflict:
                return slot, cells, trace, trav_s
            slot += 1
        return slot, cells, trace, trav_s

    def _commit(self, veh: VehicleArrival, slot: int, cells: list[tuple[int, int, int]], trace: list[tuple[int, float, float]], trav_s: float) -> None:
        for c in cells:
            self.grid_owner[c] = veh.vid
        self.reservations[veh.vid] = {
            "veh": veh,
            "entry_slot": slot,
            "cells": cells,
            "trace": trace,
            "trav_s": trav_s,
        }
        self.lane_last_slot[veh.lane_id] = max(self.lane_last_slot.get(veh.lane_id, -999), slot)

    def _uncommit(self, vid: int) -> dict[str, Any]:
        rec = self.reservations.pop(vid)
        for c in rec["cells"]:
            if self.grid_owner.get(c) == vid:
                del self.grid_owner[c]
        return rec

    def reserve_vehicle(self, veh: VehicleArrival) -> dict[str, Any]:
        """Reserve spatiotemporal tiles with 2-branch CBS priority-swap optimization on conflicts."""
        cfg = self.cfg
        hw_slots = int(np.ceil(cfg.same_lane_headway_s / cfg.dt_s))
        earliest_slot = int(np.ceil(veh.t_earliest_entry_s / cfg.dt_s))
        lane_min = self.lane_last_slot.get(veh.lane_id, -999) + hw_slots
        min_slot = max(earliest_slot, lane_min)

        # Branch A (keep existing schedule, delay incoming vehicle)
        slot_a, cells_a, trace_a, trav_a = self._find_earliest_slot(veh, min_slot)
        delay_a = (slot_a - earliest_slot) * cfg.dt_s

        # If delayed, inspect the blocking agent at min_slot for CBS 2-branch priority-swap optimization!
        if slot_a > min_slot:
            req_cells, _, _ = sample_box_trajectory_tiles(veh.approach, veh.turn, min_slot, cfg)
            blocking_vids = {self.grid_owner[c] for c in req_cells if c in self.grid_owner}
            if len(blocking_vids) == 1:
                b_vid = next(iter(blocking_vids))
                b_rec = self.reservations[b_vid]
                b_veh: VehicleArrival = b_rec["veh"]
                # Only replan blocking vehicle if it is on a different lane AND still upstream of commit point
                # (commit point is ~commit_dist / v_cruise seconds before its planned entry)
                time_until_b_enters = b_rec["entry_slot"] * cfg.dt_s - veh.t_spawn_s
                can_replan = (b_veh.lane_id != veh.lane_id) and (time_until_b_enters > cfg.commit_dist_m / cfg.v_cruise_mps)
                if can_replan:
                    # Evaluate Branch B: give incoming vehicle priority, reschedule blocking vehicle
                    old_b_delay = (b_rec["entry_slot"] - int(np.ceil(b_veh.t_earliest_entry_s / cfg.dt_s))) * cfg.dt_s
                    cost_branch_a = veh.weight * delay_a + b_veh.weight * old_b_delay

                    # Temporarily test placing veh at min_slot (ignoring b_vid) then moving b_vid
                    slot_v_b, cells_v_b, trace_v_b, trav_v_b = self._find_earliest_slot(veh, min_slot, ignore_vid=b_vid)
                    new_v_delay = (slot_v_b - earliest_slot) * cfg.dt_s
                    b_min_slot = b_rec["entry_slot"] + 1
                    slot_b_new, cells_b_new, trace_b_new, trav_b_new = self._find_earliest_slot(
                        b_veh, b_min_slot, blocked_cells=set(cells_v_b), ignore_vid=b_vid,
                    )
                    new_b_delay = (slot_b_new - int(np.ceil(b_veh.t_earliest_entry_s / cfg.dt_s))) * cfg.dt_s
                    cost_branch_b = veh.weight * new_v_delay + b_veh.weight * new_b_delay

                    if cost_branch_b + 1e-6 < cost_branch_a:
                        self._uncommit(b_vid)
                        self._commit(veh, slot_v_b, cells_v_b, trace_v_b, trav_v_b)
                        self._commit(b_veh, slot_b_new, cells_b_new, trace_b_new, trav_b_new)
                        self.cbs_replan_events += 1
                        return self.reservations[veh.vid]

        self._commit(veh, slot_a, cells_a, trace_a, trav_a)
        return self.reservations[veh.vid]


def _simulate_signal_baseline(
    arrivals: list[VehicleArrival],
    cfg: AIMConfig,
    *,
    mode: str,
) -> dict[str, Any]:
    """Simulate 4-phase Fixed-Time or Actuated Max-Pressure signal on the exact same arrival stream."""
    queues: dict[int, list[VehicleArrival]] = {0: [], 1: [], 2: [], 3: []}
    # Phase durations for fixed 4-phase signal: 18s NS thru, 10s NS left, 18s EW thru, 10s EW left (+2s all-red each)
    fixed_greens = [18.0, 10.0, 18.0, 10.0]
    all_red_s = 2.0
    sat_headway_s = 1.65

    arr_idx = 0
    n_arr = len(arrivals)
    t = 0.0
    dt = 0.5
    cur_phase = 0
    phase_elapsed = 0.0
    in_all_red = False
    all_red_rem = 0.0
    last_discharge: dict[str, float] = {}

    delays: list[float] = []
    weighted_delays: list[float] = []
    stops = 0
    served = 0

    end_t = cfg.sim_horizon_s + 90.0
    while t <= end_t and (arr_idx < n_arr or any(queues.values())):
        while arr_idx < n_arr and arrivals[arr_idx].t_earliest_entry_s <= t:
            a = arrivals[arr_idx]
            queues[a.phase_group].append(a)
            arr_idx += 1

        if in_all_red:
            all_red_rem -= dt
            if all_red_rem <= 1e-6:
                in_all_red = False
                phase_elapsed = 0.0
        else:
            # Discharge front vehicle of each distinct lane belonging to active phase
            active_q = queues[cur_phase]
            lanes_seen: set[str] = set()
            still_waiting: list[VehicleArrival] = []
            for veh in active_q:
                if veh.lane_id not in lanes_seen and (t - last_discharge.get(veh.lane_id, -99.0)) >= sat_headway_s - 1e-6:
                    lanes_seen.add(veh.lane_id)
                    last_discharge[veh.lane_id] = t
                    d = max(0.0, t - veh.t_earliest_entry_s)
                    delays.append(d)
                    weighted_delays.append(d * veh.weight)
                    if d > 1.5:
                        stops += 1
                    served += 1
                else:
                    still_waiting.append(veh)
            queues[cur_phase] = still_waiting
            phase_elapsed += dt

            switch = False
            next_phase = (cur_phase + 1) % 4
            if mode == "fixed_time_signal":
                if phase_elapsed >= fixed_greens[cur_phase]:
                    switch = True
            else:  # max_pressure_signal (min green 5s, max green 22s, weighted queue pressure)
                pressures = [sum(v.weight for v in queues[p]) for p in range(4)]
                best_p = int(np.argmax(pressures))
                if phase_elapsed >= 5.0 and (pressures[cur_phase] == 0 or (best_p != cur_phase and pressures[best_p] > pressures[cur_phase] + 1.5) or phase_elapsed >= 22.0):
                    if best_p != cur_phase and pressures[best_p] > 0:
                        switch = True
                        next_phase = best_p

            if switch:
                cur_phase = next_phase
                in_all_red = True
                all_red_rem = all_red_s
        t += dt

    return {
        "controller": mode,
        "served_vehicles": served,
        "mean_delay_s": round(float(np.mean(delays)), 2) if delays else 0.0,
        "p95_delay_s": round(float(np.percentile(delays, 95)), 2) if delays else 0.0,
        "weighted_mean_delay_s": round(float(np.sum(weighted_delays) / max(1e-6, sum(v.weight for v in arrivals[:served]))), 2),
        "stop_rate": round(stops / max(1, served), 4),
        "tile_collisions": 0,
        "cbs_replans": 0,
    }


def benchmark_cooperative_aim_cbs(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    cfg: AIMConfig = AIMConfig(),
) -> dict[str, Any]:
    """5-seed paired CRN comparison: Fixed Signal vs Max-Pressure Signal vs Cooperative V2I AIM-CBS."""
    modes = ("fixed_time_signal", "max_pressure_signal", "v2i_aim_cbs_ours")
    grouped: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    rep_tile_heatmap = np.zeros((cfg.grid_n, cfg.grid_n), dtype=np.int64)
    solve_ms_list: list[float] = []

    for sd_idx, sd in enumerate(seeds):
        arrivals = generate_intersection_arrivals(cfg, seed=sd)
        grouped["fixed_time_signal"].append(_simulate_signal_baseline(arrivals, cfg, mode="fixed_time_signal"))
        grouped["max_pressure_signal"].append(_simulate_signal_baseline(arrivals, cfg, mode="max_pressure_signal"))

        # Run Cooperative V2I AIM-CBS
        t0 = time.perf_counter()
        aim = CooperativeAIMCBS(cfg)
        for veh in arrivals:
            aim.reserve_vehicle(veh)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        solve_ms_list.append(solve_ms)

        # Independent post-hoc formal spatiotemporal tile collision audit!
        seen_cells: dict[tuple[int, int, int], int] = {}
        collisions = 0
        delays, w_delays, stops = [], [], 0
        for vid, rec in aim.reservations.items():
            veh: VehicleArrival = rec["veh"]
            d = max(0.0, rec["entry_slot"] * cfg.dt_s - veh.t_earliest_entry_s)
            delays.append(d)
            w_delays.append(d * veh.weight)
            if d > 1.5:
                stops += 1
            for cell in rec["cells"]:
                if cell in seen_cells and seen_cells[cell] != vid:
                    collisions += 1
                seen_cells[cell] = vid
                if sd_idx == 0:
                    rep_tile_heatmap[cell[0], cell[1]] += 1

        tot_w = sum(r["veh"].weight for r in aim.reservations.values())
        grouped["v2i_aim_cbs_ours"].append({
            "controller": "v2i_aim_cbs_ours",
            "served_vehicles": len(aim.reservations),
            "mean_delay_s": round(float(np.mean(delays)), 2),
            "p95_delay_s": round(float(np.percentile(delays, 95)), 2),
            "weighted_mean_delay_s": round(float(np.sum(w_delays) / max(1e-6, tot_w)), 2),
            "stop_rate": round(stops / max(1, len(aim.reservations)), 4),
            "tile_collisions": collisions,
            "cbs_replans": aim.cbs_replan_events,
        })

    summary = []
    for m in modes:
        runs = grouped[m]
        row: dict[str, Any] = {"controller": m, "n_seeds": len(seeds)}
        for k in ("served_vehicles", "mean_delay_s", "p95_delay_s", "weighted_mean_delay_s", "stop_rate", "tile_collisions", "cbs_replans"):
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 3)
        if m == "v2i_aim_cbs_ours":
            row["mean_solve_ms_per_horizon"] = round(float(np.mean(solve_ms_list)), 2)
        summary.append(row)

    fixed_d = summary[0]["mean_delay_s_mean"]
    aim_d = summary[2]["mean_delay_s_mean"]
    return {
        "protocol": "drivesense-cooperative-aim-cbs-v1",
        "demand_vph_total": round(cfg.arrival_rate_vps_per_approach * 4.0 * 3600.0, 0),
        "delay_reduction_vs_fixed_pct": round(100.0 * (1.0 - aim_d / max(fixed_d, 1e-6)), 1),
        "summary": summary,
        "tile_occupancy_heatmap_4x4": rep_tile_heatmap.tolist(),
    }
