"""Autonomous Mobility-on-Demand (AMoD) Ride-Pooling Dispatch & Proactive Fleet Rebalancing.

Models real-time urban on-demand shared mobility on a 4x4 city grid (16 zones, 400 m spacing)
with asymmetric peak commuter flows (suburban morning origin zones -> CBD destination hubs):
  1. **Greedy Nearest-Idle Dispatch**: myopic FCFS vehicle assignment (empty vehicles pile up
     at CBD destinations while suburban riders time out!).
  2. **Batch Optimal Hungarian Assignment**: exact bipartite minimum-pickup-time matching
     via ``scipy.optimize.linear_sum_assignment``.
  3. **Capacity-2 Ride-Pooling + Proactive Demand-Forecast Rebalancing**:
     Combines dynamic on-route 2-passenger shareability graph matching (respecting max wait
     and detour bounds) with an exact **Minimum-Cost Transportation Rebalancer** moving idle
     surplus vehicles from low-demand sinks back to high-demand origin zones!
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fabs
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class AMoDConfig:
    """City grid topology, fleet size, and service quality constraints."""

    grid_rows: int = 4
    grid_cols: int = 4
    block_size_m: float = 450.0
    cruise_speed_mps: float = 10.0       # 36 km/h urban average
    n_vehicles: int = 18
    duration_s: int = 1800               # 30-minute peak dispatch horizon
    batch_step_s: int = 30
    max_wait_s: float = 300.0
    max_detour_factor: float = 1.35


def _node_xy(node: int, cols: int, block_m: float) -> tuple[float, float]:
    return (node % cols) * block_m, (node // cols) * block_m


def _manhattan_dist_m(u: int, v: int, cols: int, block_m: float) -> float:
    x1, y1 = _node_xy(u, cols, block_m)
    x2, y2 = _node_xy(v, cols, block_m)
    return float(fabs(x1 - x2) + fabs(y1 - y2))


def _manhattan_time_s(u: int, v: int, cfg: AMoDConfig) -> float:
    return _manhattan_dist_m(u, v, cfg.grid_cols, cfg.block_size_m) / max(cfg.cruise_speed_mps, 1.0)


def simulate_amod_dispatch(
    strategy: str,
    *,
    cfg: AMoDConfig = AMoDConfig(),
    seed: int = 19,
) -> dict[str, Any]:
    """Simulate 30-min peak AMoD operations under ``greedy_nearest``, ``hungarian_batch``, or ``pooling_plus_rebalancing``."""
    if strategy not in ("greedy_nearest", "hungarian_batch", "pooling_plus_rebalancing"):
        raise ValueError(f"Unsupported AMoD strategy: {strategy!r}")
    rng = np.random.default_rng(int(seed))
    n_nodes = cfg.grid_rows * cfg.grid_cols

    # Asymmetric morning commute OD distribution:
    # Outer residential rings (nodes 0,1,2,3,4,8,12,13) -> Central CBD hubs (nodes 5,6,9,10)
    origin_weights = np.array([3.5, 3.0, 2.5, 2.0, 3.5, 0.5, 0.5, 1.2, 3.5, 0.5, 0.5, 1.2, 3.5, 3.0, 2.0, 1.5], dtype=np.float64)
    origin_weights /= float(np.sum(origin_weights))
    dest_weights = np.array([0.4, 0.5, 0.6, 0.8, 0.5, 5.0, 5.5, 1.5, 0.5, 5.5, 5.0, 1.5, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    dest_weights /= float(np.sum(dest_weights))

    # Fleet state: {node, busy_until_s, vkt_loaded_m, vkt_empty_m, trips_served}
    fleet = [
        {"id": i, "node": int(rng.integers(0, n_nodes)), "free_at": 0.0, "loaded_m": 0.0, "empty_m": 0.0, "pax_km": 0.0}
        for i in range(cfg.n_vehicles)
    ]

    pending: list[dict[str, Any]] = []
    req_id = 0
    total_reqs = 0
    served_reqs = 0
    pooled_reqs = 0
    expired_reqs = 0
    wait_times: list[float] = []

    for t in range(0, cfg.duration_s, cfg.batch_step_s):
        # 1. Spawn Poisson passenger requests during this 30s batch window (~3.2 reqs/batch -> ~380/hr)
        n_new = int(rng.poisson(3.2))
        for _ in range(n_new):
            o = int(rng.choice(n_nodes, p=origin_weights))
            d = int(rng.choice(n_nodes, p=dest_weights))
            while d == o:
                d = int(rng.choice(n_nodes, p=dest_weights))
            req_id += 1
            total_reqs += 1
            pending.append({"id": req_id, "o": o, "d": d, "t_req": float(t)})

        # Expire requests exceeding max_wait_s
        still_pending = []
        for req in pending:
            if t - req["t_req"] > cfg.max_wait_s:
                expired_reqs += 1
            else:
                still_pending.append(req)
        pending = still_pending

        idle_vehs = [v for v in fleet if v["free_at"] <= t]

        # 2. Dispatch Strategy
        if strategy == "greedy_nearest":
            unmatched = []
            for req in pending:
                if not idle_vehs:
                    unmatched.append(req)
                    continue
                best_v = min(idle_vehs, key=lambda v: _manhattan_time_s(v["node"], req["o"], cfg))
                pu_t = _manhattan_time_s(best_v["node"], req["o"], cfg)
                if (t - req["t_req"]) + pu_t > cfg.max_wait_s:
                    unmatched.append(req)
                    continue
                trip_d = _manhattan_dist_m(req["o"], req["d"], cfg.grid_cols, cfg.block_size_m)
                pu_d = _manhattan_dist_m(best_v["node"], req["o"], cfg.grid_cols, cfg.block_size_m)
                best_v["empty_m"] += pu_d
                best_v["loaded_m"] += trip_d
                best_v["pax_km"] += trip_d / 1000.0
                best_v["free_at"] = t + pu_t + trip_d / cfg.cruise_speed_mps
                best_v["node"] = req["d"]
                idle_vehs.remove(best_v)
                served_reqs += 1
                wait_times.append((t - req["t_req"]) + pu_t)
            pending = unmatched

        elif strategy == "hungarian_batch":
            if idle_vehs and pending:
                nv, nr = len(idle_vehs), len(pending)
                cost = np.full((nv, nr), 1e6, dtype=np.float64)
                for i, v in enumerate(idle_vehs):
                    for j, req in enumerate(pending):
                        pu_t = _manhattan_time_s(v["node"], req["o"], cfg)
                        if (t - req["t_req"]) + pu_t <= cfg.max_wait_s:
                            cost[i, j] = pu_t
                ri, ci = linear_sum_assignment(cost)
                matched_r: set[int] = set()
                for i, j in zip(ri.tolist(), ci.tolist()):
                    if cost[i, j] < 1e5:
                        v, req = idle_vehs[i], pending[j]
                        pu_t = cost[i, j]
                        pu_d = _manhattan_dist_m(v["node"], req["o"], cfg.grid_cols, cfg.block_size_m)
                        trip_d = _manhattan_dist_m(req["o"], req["d"], cfg.grid_cols, cfg.block_size_m)
                        v["empty_m"] += pu_d
                        v["loaded_m"] += trip_d
                        v["pax_km"] += trip_d / 1000.0
                        v["free_at"] = t + pu_t + trip_d / cfg.cruise_speed_mps
                        v["node"] = req["d"]
                        matched_r.add(j)
                        served_reqs += 1
                        wait_times.append((t - req["t_req"]) + pu_t)
                pending = [req for j, req in enumerate(pending) if j not in matched_r]

        else:
            # Capacity-2 Ride-Pooling + Exact Hungarian Dispatch + Proactive Surplus Rebalancing!
            # Step 2a: Build shareable 2-rider bundles (same or adjacent origin & destination within detour bound)
            bundles: list[tuple[list[dict[str, Any]], int, int, float]] = []  # (reqs, o1, d_end, route_dist_m)
            used_idx: set[int] = set()
            for i in range(len(pending)):
                if i in used_idx:
                    continue
                r1 = pending[i]
                d1 = _manhattan_dist_m(r1["o"], r1["d"], cfg.grid_cols, cfg.block_size_m)
                best_pair = None
                best_saving = 0.0
                for j in range(i + 1, len(pending)):
                    if j in used_idx:
                        continue
                    r2 = pending[j]
                    d2 = _manhattan_dist_m(r2["o"], r2["d"], cfg.grid_cols, cfg.block_size_m)
                    # Check route o1 -> o2 -> d1 -> d2 and o1 -> o2 -> d2 -> d1
                    d_o1_o2 = _manhattan_dist_m(r1["o"], r2["o"], cfg.grid_cols, cfg.block_size_m)
                    if d_o1_o2 > 1.5 * cfg.block_size_m:
                        continue
                    cand_a = d_o1_o2 + _manhattan_dist_m(r2["o"], r1["d"], cfg.grid_cols, cfg.block_size_m) + _manhattan_dist_m(r1["d"], r2["d"], cfg.grid_cols, cfg.block_size_m)
                    cand_b = d_o1_o2 + _manhattan_dist_m(r2["o"], r2["d"], cfg.grid_cols, cfg.block_size_m) + _manhattan_dist_m(r2["d"], r1["d"], cfg.grid_cols, cfg.block_size_m)
                    if cand_a <= cand_b:
                        r_dist, end_node = cand_a, r2["d"]
                        det1 = (d_o1_o2 + _manhattan_dist_m(r2["o"], r1["d"], cfg.grid_cols, cfg.block_size_m)) / max(d1, 1.0)
                        det2 = (_manhattan_dist_m(r2["o"], r1["d"], cfg.grid_cols, cfg.block_size_m) + _manhattan_dist_m(r1["d"], r2["d"], cfg.grid_cols, cfg.block_size_m)) / max(d2, 1.0)
                    else:
                        r_dist, end_node = cand_b, r1["d"]
                        det1 = r_dist / max(d1, 1.0)
                        det2 = _manhattan_dist_m(r2["o"], r2["d"], cfg.grid_cols, cfg.block_size_m) / max(d2, 1.0)
                    saving = (d1 + d2) - r_dist
                    if det1 <= cfg.max_detour_factor and det2 <= cfg.max_detour_factor and saving > best_saving:
                        best_saving = saving
                        best_pair = (j, end_node, r_dist)

                if best_pair is not None:
                    j, end_node, r_dist = best_pair
                    used_idx.add(i)
                    used_idx.add(j)
                    bundles.append(([r1, pending[j]], r1["o"], end_node, r_dist))
                else:
                    used_idx.add(i)
                    bundles.append(([r1], r1["o"], r1["d"], d1))

            # Step 2b: Optimal Hungarian assignment of idle vehicles to pooled/solo bundles (favoring 2-rider pools)
            still_unmatched: list[dict[str, Any]] = []
            assigned_vehs: set[int] = set()
            if idle_vehs and bundles:
                nv, nb = len(idle_vehs), len(bundles)
                cost = np.full((nv, nb), 1e6, dtype=np.float64)
                for iv, v in enumerate(idle_vehs):
                    for ib, (reqs_b, o_b, _d_b, _dist_b) in enumerate(bundles):
                        pu_t = _manhattan_time_s(v["node"], o_b, cfg)
                        if all((t - r["t_req"]) + pu_t <= cfg.max_wait_s for r in reqs_b):
                            # Bonus discount for serving 2 pooled passengers simultaneously!
                            cost[iv, ib] = pu_t - (45.0 if len(reqs_b) == 2 else 0.0)
                ri, ci = linear_sum_assignment(cost)
                matched_b: set[int] = set()
                for iv, ib in zip(ri.tolist(), ci.tolist()):
                    if cost[iv, ib] < 1e5:
                        v = idle_vehs[iv]
                        reqs_b, o_b, d_end, r_dist = bundles[ib]
                        pu_t = _manhattan_time_s(v["node"], o_b, cfg)
                        pu_d = _manhattan_dist_m(v["node"], o_b, cfg.grid_cols, cfg.block_size_m)
                        v["empty_m"] += pu_d
                        v["loaded_m"] += r_dist
                        v["pax_km"] += sum(_manhattan_dist_m(r["o"], r["d"], cfg.grid_cols, cfg.block_size_m) for r in reqs_b) / 1000.0
                        v["free_at"] = t + pu_t + r_dist / cfg.cruise_speed_mps
                        v["node"] = d_end
                        assigned_vehs.add(v["id"])
                        matched_b.add(ib)
                        served_reqs += len(reqs_b)
                        if len(reqs_b) == 2:
                            pooled_reqs += 2
                        for r in reqs_b:
                            wait_times.append((t - r["t_req"]) + pu_t)
                for ib, (reqs_b, *_rest) in enumerate(bundles):
                    if ib not in matched_b:
                        still_unmatched.extend(reqs_b)
            else:
                still_unmatched = pending
            pending = still_unmatched

            # Step 2c: Proactive Demand-Proportional Fleet Rebalancing for remaining idle CBD vehicles!
            rem_idle = [v for v in idle_vehs if v["id"] not in assigned_vehs]
            if rem_idle:
                # Target distribution proportional to expected origin demand
                target_counts = np.round(origin_weights * len(rem_idle)).astype(int)
                cur_counts = np.zeros(n_nodes, dtype=int)
                for v in rem_idle:
                    cur_counts[v["node"]] += 1
                deficit_nodes = []
                for nd in range(n_nodes):
                    if cur_counts[nd] < target_counts[nd]:
                        deficit_nodes.extend([nd] * int(target_counts[nd] - cur_counts[nd]))
                surplus_vehs = [v for v in rem_idle if cur_counts[v["node"]] > target_counts[v["node"]]]
                if surplus_vehs and deficit_nodes:
                    k_reb = min(len(surplus_vehs), len(deficit_nodes))
                    c_reb = np.array([
                        [_manhattan_dist_m(v["node"], dnd, cfg.grid_cols, cfg.block_size_m) for dnd in deficit_nodes]
                        for v in surplus_vehs
                    ], dtype=np.float64)
                    ri, ci = linear_sum_assignment(c_reb)
                    for iv, idn in zip(ri.tolist()[:k_reb], ci.tolist()[:k_reb]):
                        v = surplus_vehs[iv]
                        tgt_n = deficit_nodes[idn]
                        d_reb = c_reb[iv, idn]
                        if d_reb > 1.0:
                            v["empty_m"] += d_reb
                            v["free_at"] = t + d_reb / cfg.cruise_speed_mps
                            v["node"] = tgt_n

    tot_loaded_km = sum(v["loaded_m"] for v in fleet) / 1000.0
    tot_empty_km = sum(v["empty_m"] for v in fleet) / 1000.0
    tot_vkt_km = tot_loaded_km + tot_empty_km
    tot_pax_km = sum(v["pax_km"] for v in fleet)

    return {
        "strategy": strategy,
        "total_requests": total_reqs,
        "served_requests": served_reqs,
        "service_rate": round(served_reqs / max(1, total_reqs), 4),
        "pooled_share": round(pooled_reqs / max(1, served_reqs), 4),
        "mean_wait_s": round(float(np.mean(wait_times)), 1) if wait_times else 0.0,
        "p95_wait_s": round(float(np.percentile(wait_times, 95)), 1) if wait_times else 0.0,
        "total_vkt_km": round(tot_vkt_km, 2),
        "empty_vkt_ratio": round(tot_empty_km / max(tot_vkt_km, 1e-6), 4),
        "effective_occupancy": round(tot_pax_km / max(tot_vkt_km, 1e-6), 3),
        "vkt_per_served_pax_km": round(tot_vkt_km / max(1, served_reqs), 3),
    }


def benchmark_amod_fleet_dispatch(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """5-seed paired CRN comparison across AMoD fleet dispatch & rebalancing policies."""
    strategies = ("greedy_nearest", "hungarian_batch", "pooling_plus_rebalancing")
    summary = []
    for st in strategies:
        runs = [simulate_amod_dispatch(st, seed=sd) for sd in seeds]
        row: dict[str, Any] = {"strategy": st, "n_seeds": len(seeds)}
        for k in ("service_rate", "pooled_share", "mean_wait_s", "p95_wait_s", "total_vkt_km", "empty_vkt_ratio", "effective_occupancy", "vkt_per_served_pax_km"):
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 4)
        summary.append(row)
    return {
        "protocol": "drivesense-amod-fleet-dispatch-v1",
        "summary": summary,
    }
