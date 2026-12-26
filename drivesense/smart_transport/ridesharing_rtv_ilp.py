"""High-Capacity Dynamic Ridesharing via RTV Shareability Graph & Exact MILP.

Implements the exact Request-Trip-Vehicle (RTV) shareability graph and integer
linear programming optimizer of Alonso-Mora et al. (PNAS 2017) for real-time
pooled mobility-on-demand fleets:
  1. Multi-hub urban Manhattan-distance mobility demand & fleet generator with
     strict passenger pickup-wait (Omega) and total-delay (Delta) SLA limits.
  2. Exact precedence-constrained pickup-and-dropoff routing solver for trips
     up to capacity C = 3 passengers/vehicle (verifying every pickup-before-
     dropoff ordering against both Omega and Delta time windows).
  3. Exact Shareability Network hierarchy:
     - RR-Graph (pairwise shareable requests),
     - RV-Graph (feasible vehicle-request edges),
     - RTV-Graph (exact feasible cliques of size 1, 2, 3 per vehicle).
  4. Global Exact Mixed-Integer Linear Program (`scipy.optimize.milp` / HiGHS)
     jointly maximizing service rate and minimizing fleet VKT / travel time.
  5. Independent route & SLA feasibility verifier benchmarking Single-Rider
     Taxi (C=1 optimal matching) vs Greedy Pooling (C=3) vs Exact RTV-ILP (C=3).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix


@dataclass(frozen=True)
class RideRequest:
    req_id: int
    ox: float  # origin x (m)
    oy: float  # origin y (m)
    dx: float  # destination x (m)
    dy: float  # destination y (m)
    direct_time_s: float


@dataclass(frozen=True)
class FleetVehicle:
    veh_id: int
    x: float
    y: float
    capacity: int = 3


def manhattan_dist_m(x1: float, y1: float, x2: float, y2: float) -> float:
    return abs(x1 - x2) + abs(y1 - y2)


def travel_time_s(x1: float, y1: float, x2: float, y2: float, speed_mps: float = 8.5) -> float:
    return manhattan_dist_m(x1, y1, x2, y2) / speed_mps


def _valid_pd_orders(k: int) -> List[Tuple[Tuple[int, int], ...]]:
    """Generate all precedence-valid pickup (0) / dropoff (1) stop orders for k requests."""
    results: List[Tuple[Tuple[int, int], ...]] = []

    def _backtrack(picked: int, dropped: int, cur: List[Tuple[int, int]]) -> None:
        if len(cur) == 2 * k:
            results.append(tuple(cur))
            return
        for i in range(k):
            if not (picked & (1 << i)):
                cur.append((i, 0))
                _backtrack(picked | (1 << i), dropped, cur)
                cur.pop()
            elif not (dropped & (1 << i)):
                cur.append((i, 1))
                _backtrack(picked, dropped | (1 << i), cur)
                cur.pop()

    _backtrack(0, 0, [])
    return results


_PD_ORDERS_CACHE: Dict[int, List[Tuple[Tuple[int, int], ...]]] = {
    1: _valid_pd_orders(1),
    2: _valid_pd_orders(2),
    3: _valid_pd_orders(3),
}


def solve_exact_trip_route(
    veh_xy: Tuple[float, float],
    reqs: Sequence[RideRequest],
    max_wait_s: float = 360.0,
    max_delay_s: float = 540.0,
    speed_mps: float = 8.5,
    dwell_s: float = 18.0,
) -> Optional[Dict[str, Any]]:
    """Exact optimal precedence-constrained routing for 1..3 pooled requests.

    Returns dict with route cost, vehicle distance (km), total passenger delay (s),
    and stop sequence if SLA-feasible, otherwise None.
    """
    k = len(reqs)
    if k == 0 or k > 3:
        return None
    orders = _PD_ORDERS_CACHE[k]
    best: Optional[Dict[str, Any]] = None

    for order in orders:
        cx, cy = veh_xy
        t_cur = 0.0
        dist_m = 0.0
        feasible = True
        pax_waits = [0.0] * k
        pax_delays = [0.0] * k

        for idx, kind in order:
            r = reqs[idx]
            tx, ty = (r.ox, r.oy) if kind == 0 else (r.dx, r.dy)
            seg_d = manhattan_dist_m(cx, cy, tx, ty)
            dist_m += seg_d
            t_cur += seg_d / speed_mps
            cx, cy = tx, ty
            if kind == 0:
                if t_cur > max_wait_s + 1e-9:
                    feasible = False
                    break
                pax_waits[idx] = t_cur
                t_cur += dwell_s
            else:
                delay = t_cur - r.direct_time_s
                if delay > max_delay_s + 1e-9:
                    feasible = False
                    break
                pax_delays[idx] = max(0.0, delay)
                t_cur += 0.5 * dwell_s

        if feasible:
            if best is None or t_cur < best["veh_travel_time_s"]:
                best = {
                    "veh_travel_time_s": float(t_cur),
                    "veh_dist_km": float(dist_m / 1000.0),
                    "total_pax_wait_s": float(sum(pax_waits)),
                    "total_pax_delay_s": float(sum(pax_delays)),
                    "max_pax_wait_s": float(max(pax_waits)),
                    "max_pax_delay_s": float(max(pax_delays)),
                    "stop_order": [(reqs[idx].req_id, "P" if kind == 0 else "D") for idx, kind in order],
                }
    return best


def generate_urban_ridesharing_instance(
    n_requests: int = 34,
    n_vehicles: int = 14,
    capacity: int = 3,
    speed_mps: float = 8.5,
    seed: int = 42,
) -> Tuple[List[RideRequest], List[FleetVehicle]]:
    """Generate a realistic multi-hub urban commuter pooling instance."""
    rng = np.random.default_rng(seed)
    # 4 major urban activity hubs (CBD, Rail Station, Tech Park, Residential North)
    hubs = np.array(
        [[2200.0, 2200.0], [7200.0, 2400.0], [7400.0, 7100.0], [2400.0, 7200.0]],
        dtype=np.float64,
    )

    reqs: List[RideRequest] = []
    for i in range(n_requests):
        h_o = int(rng.integers(0, len(hubs)))
        h_d = (h_o + int(rng.integers(1, len(hubs)))) % len(hubs)
        ox, oy = hubs[h_o] + rng.normal(0.0, 620.0, size=2)
        dx, dy = hubs[h_d] + rng.normal(0.0, 620.0, size=2)
        ox = float(np.clip(ox, 200.0, 9400.0))
        oy = float(np.clip(oy, 200.0, 9400.0))
        dx = float(np.clip(dx, 200.0, 9400.0))
        dy = float(np.clip(dy, 200.0, 9400.0))
        dt = travel_time_s(ox, oy, dx, dy, speed_mps=speed_mps)
        reqs.append(RideRequest(req_id=i, ox=ox, oy=oy, dx=dx, dy=dy, direct_time_s=float(dt)))

    vehs: List[FleetVehicle] = []
    for v in range(n_vehicles):
        hub = hubs[v % len(hubs)]
        vx, vy = hub + rng.normal(0.0, 700.0, size=2)
        vehs.append(
            FleetVehicle(
                veh_id=v,
                x=float(np.clip(vx, 200.0, 9400.0)),
                y=float(np.clip(vy, 200.0, 9400.0)),
                capacity=capacity,
            )
        )
    return reqs, vehs


def build_rtv_graph(
    reqs: Sequence[RideRequest],
    vehs: Sequence[FleetVehicle],
    max_capacity: int = 3,
    max_wait_s: float = 360.0,
    max_delay_s: float = 540.0,
    speed_mps: float = 8.5,
) -> Dict[str, Any]:
    """Construct exact RR-Graph, RV-Graph, and RTV-Graph (Alonso-Mora et al. PNAS 2017)."""
    n_r = len(reqs)
    # 1. RR-Graph: pairwise shareability check (virtual vehicle at either origin)
    rr_adj: Dict[int, set] = {i: set() for i in range(n_r)}
    rr_edges = 0
    for i in range(n_r):
        for j in range(i + 1, n_r):
            ri, rj = reqs[i], reqs[j]
            ok = (
                solve_exact_trip_route((ri.ox, ri.oy), [ri, rj], max_wait_s, max_delay_s, speed_mps) is not None
                or solve_exact_trip_route((rj.ox, rj.oy), [ri, rj], max_wait_s, max_delay_s, speed_mps) is not None
            )
            if ok:
                rr_adj[i].add(j)
                rr_adj[j].add(i)
                rr_edges += 1

    # 2. RV-Graph + 3. RTV-Graph candidate trips up to max_capacity
    rv_edges = 0
    rtv_edges: List[Dict[str, Any]] = []

    for v in vehs:
        cap = min(max_capacity, v.capacity)
        cand_r: List[int] = []
        for r in reqs:
            if travel_time_s(v.x, v.y, r.ox, r.oy, speed_mps) <= max_wait_s + 1e-9:
                cand_r.append(r.req_id)
                rv_edges += 1

        # Size-1 trips
        feasible_1: List[int] = []
        for rid in cand_r:
            sol = solve_exact_trip_route((v.x, v.y), [reqs[rid]], max_wait_s, max_delay_s, speed_mps)
            if sol is not None:
                feasible_1.append(rid)
                rtv_edges.append({"veh_id": v.veh_id, "trip": (rid,), **sol})

        if cap < 2:
            continue

        # Size-2 trips (only over RR-adjacent pairs in feasible_1)
        feasible_2_set: set = set()
        for r1, r2 in combinations(feasible_1, 2):
            if r2 not in rr_adj[r1]:
                continue
            sol = solve_exact_trip_route((v.x, v.y), [reqs[r1], reqs[r2]], max_wait_s, max_delay_s, speed_mps)
            if sol is not None:
                feasible_2_set.add((r1, r2))
                rtv_edges.append({"veh_id": v.veh_id, "trip": (r1, r2), **sol})

        if cap < 3:
            continue

        # Size-3 trips (triangles where all 3 sub-pairs are feasible in RV/RTV-2)
        for r1, r2, r3 in combinations(feasible_1, 3):
            if (r1, r2) in feasible_2_set and (r1, r3) in feasible_2_set and (r2, r3) in feasible_2_set:
                sol = solve_exact_trip_route(
                    (v.x, v.y), [reqs[r1], reqs[r2], reqs[r3]], max_wait_s, max_delay_s, speed_mps
                )
                if sol is not None:
                    rtv_edges.append({"veh_id": v.veh_id, "trip": (r1, r2, r3), **sol})

    return {
        "rr_edges": int(rr_edges),
        "rv_edges": int(rv_edges),
        "rtv_edges": rtv_edges,
    }


def solve_rtv_milp(
    reqs: Sequence[RideRequest],
    vehs: Sequence[FleetVehicle],
    max_capacity: int = 3,
    max_wait_s: float = 360.0,
    max_delay_s: float = 540.0,
    speed_mps: float = 8.5,
    unserved_penalty_s: float = 5000.0,
) -> Dict[str, Any]:
    """Solve exact Alonso-Mora RTV-Graph MILP via HiGHS (`scipy.optimize.milp`)."""
    t0 = time.perf_counter()
    graph = build_rtv_graph(
        reqs, vehs, max_capacity=max_capacity, max_wait_s=max_wait_s, max_delay_s=max_delay_s, speed_mps=speed_mps
    )
    edges = graph["rtv_edges"]
    n_e = len(edges)
    n_r = len(reqs)
    n_v = len(vehs)
    n_vars = n_e + n_r  # [e_0..e_{n_e-1}, x_0..x_{n_r-1}]

    # Objective: minimize fleet travel time + 0.15 * pax_delay + penalty * unserved
    c = np.zeros(n_vars, dtype=np.float64)
    for k, ed in enumerate(edges):
        c[k] = ed["veh_travel_time_s"] + 0.15 * ed["total_pax_delay_s"]
    c[n_e:] = unserved_penalty_s

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    lb = np.zeros(n_v + n_r, dtype=np.float64)
    ub = np.zeros(n_v + n_r, dtype=np.float64)

    # Constraint 1 (0..n_v-1): each vehicle assigned <= 1 trip
    for v_idx in range(n_v):
        lb[v_idx] = 0.0
        ub[v_idx] = 1.0
    for k, ed in enumerate(edges):
        rows.append(ed["veh_id"])
        cols.append(k)
        vals.append(1.0)

    # Constraint 2 (n_v..n_v+n_r-1): sum_{trips containing r} e + x_r == 1
    for r_idx in range(n_r):
        row_i = n_v + r_idx
        lb[row_i] = 1.0
        ub[row_i] = 1.0
        rows.append(row_i)
        cols.append(n_e + r_idx)
        vals.append(1.0)
    for k, ed in enumerate(edges):
        for rid in ed["trip"]:
            rows.append(n_v + rid)
            cols.append(k)
            vals.append(1.0)

    A = csc_matrix((vals, (rows, cols)), shape=(n_v + n_r, n_vars))
    res = milp(
        c=c,
        integrality=np.ones(n_vars, dtype=np.int8),
        bounds=Bounds(np.zeros(n_vars), np.ones(n_vars)),
        constraints=LinearConstraint(A, lb, ub),
    )
    if not res.success:
        raise RuntimeError(f"RTV MILP failed: {res.message}")

    sol_x = np.round(res.x).astype(int)
    chosen_edges = [edges[k] for k in range(n_e) if sol_x[k] == 1]

    # Independent audit of assignment validity and SLAs
    return _summarize_assignment(
        reqs=reqs,
        vehs=vehs,
        chosen_edges=chosen_edges,
        max_wait_s=max_wait_s,
        max_delay_s=max_delay_s,
        speed_mps=speed_mps,
        extra={
            "rr_edges": graph["rr_edges"],
            "rv_edges": graph["rv_edges"],
            "rtv_candidate_edges": n_e,
            "solver_runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
        },
    )


def solve_greedy_pooling(
    reqs: Sequence[RideRequest],
    vehs: Sequence[FleetVehicle],
    max_capacity: int = 3,
    max_wait_s: float = 360.0,
    max_delay_s: float = 540.0,
    speed_mps: float = 8.5,
) -> Dict[str, Any]:
    """Myopic greedy online pooling baseline (assigns each request sequentially)."""
    t0 = time.perf_counter()
    veh_trips: Dict[int, List[RideRequest]] = {v.veh_id: [] for v in vehs}
    veh_sols: Dict[int, Optional[Dict[str, Any]]] = {v.veh_id: None for v in vehs}

    for r in reqs:
        best_v: Optional[int] = None
        best_marginal = float("inf")
        best_sol: Optional[Dict[str, Any]] = None
        for v in vehs:
            cur_list = veh_trips[v.veh_id]
            if len(cur_list) >= min(max_capacity, v.capacity):
                continue
            cand = cur_list + [r]
            sol = solve_exact_trip_route((v.x, v.y), cand, max_wait_s, max_delay_s, speed_mps)
            if sol is None:
                continue
            prev_cost = veh_sols[v.veh_id]["veh_travel_time_s"] if veh_sols[v.veh_id] else 0.0
            marginal = sol["veh_travel_time_s"] - prev_cost
            if marginal < best_marginal:
                best_marginal = marginal
                best_v = v.veh_id
                best_sol = sol
        if best_v is not None and best_sol is not None:
            veh_trips[best_v].append(r)
            veh_sols[best_v] = best_sol

    chosen_edges: List[Dict[str, Any]] = []
    for v in vehs:
        sol = veh_sols[v.veh_id]
        if sol is not None:
            chosen_edges.append(
                {"veh_id": v.veh_id, "trip": tuple(r.req_id for r in veh_trips[v.veh_id]), **sol}
            )

    return _summarize_assignment(
        reqs=reqs,
        vehs=vehs,
        chosen_edges=chosen_edges,
        max_wait_s=max_wait_s,
        max_delay_s=max_delay_s,
        speed_mps=speed_mps,
        extra={"solver_runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2)},
    )


def _summarize_assignment(
    reqs: Sequence[RideRequest],
    vehs: Sequence[FleetVehicle],
    chosen_edges: Sequence[Dict[str, Any]],
    max_wait_s: float,
    max_delay_s: float,
    speed_mps: float,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Independently audit every assigned trip and compute fleet mobility KPIs."""
    seen_reqs: set = set()
    seen_vehs: set = set()
    sla_ok = True
    total_vkt_km = 0.0
    solo_direct_vkt_km = 0.0
    total_wait_s = 0.0
    total_delay_s = 0.0
    trip_sizes: List[int] = []

    veh_map = {v.veh_id: v for v in vehs}
    for ed in chosen_edges:
        vid = ed["veh_id"]
        trip = ed["trip"]
        if vid in seen_vehs:
            sla_ok = False
        seen_vehs.add(vid)
        for rid in trip:
            if rid in seen_reqs:
                sla_ok = False
            seen_reqs.add(rid)
            r = reqs[rid]
            solo_direct_vkt_km += manhattan_dist_m(r.ox, r.oy, r.dx, r.dy) / 1000.0
        # Independent re-verification from scratch
        re_sol = solve_exact_trip_route(
            (veh_map[vid].x, veh_map[vid].y),
            [reqs[rid] for rid in trip],
            max_wait_s=max_wait_s,
            max_delay_s=max_delay_s,
            speed_mps=speed_mps,
        )
        if re_sol is None:
            sla_ok = False
        else:
            total_vkt_km += re_sol["veh_dist_km"]
            total_wait_s += re_sol["total_pax_wait_s"]
            total_delay_s += re_sol["total_pax_delay_s"]
        trip_sizes.append(len(trip))

    served = len(seen_reqs)
    n_r = len(reqs)
    active_vehs = len(chosen_edges)
    vkt_per_pax = total_vkt_km / max(1, served)
    solo_per_pax = solo_direct_vkt_km / max(1, served)
    vkt_saving_vs_solo_pct = 100.0 * (solo_direct_vkt_km - total_vkt_km) / max(1e-6, solo_direct_vkt_km)

    return {
        "requests_served": int(served),
        "requests_total": int(n_r),
        "service_rate": round(served / float(max(1, n_r)), 4),
        "active_vehicles": int(active_vehs),
        "mean_occupancy_pax_per_veh": round(served / float(max(1, active_vehs)), 3),
        "total_fleet_vkt_km": round(total_vkt_km, 3),
        "vkt_per_served_pax_km": round(vkt_per_pax, 3),
        "direct_solo_vkt_per_pax_km": round(solo_per_pax, 3),
        "vkt_reduction_vs_solo_direct_pct": round(vkt_saving_vs_solo_pct, 2),
        "mean_pax_wait_s": round(total_wait_s / float(max(1, served)), 2),
        "mean_pax_delay_s": round(total_delay_s / float(max(1, served)), 2),
        "pooled_trips_ge2": int(sum(1 for sz in trip_sizes if sz >= 2)),
        "pooled_trips_eq3": int(sum(1 for sz in trip_sizes if sz == 3)),
        "sla_100pct_verified": bool(sla_ok),
        **extra,
    }


def run_ridesharing_rtv_ilp_benchmark(
    n_instances: int = 8,
    n_requests: int = 34,
    n_vehicles: int = 14,
    seed: int = 42,
) -> Dict[str, Any]:
    """Multi-instance benchmark: Single-Rider Taxi (C=1) vs Greedy Pool (C=3) vs Exact RTV-ILP (C=3)."""
    t0 = time.perf_counter()
    methods = ("single_rider_c1", "greedy_pool_c3", "rtv_ilp_c3")
    runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}

    for k in range(n_instances):
        reqs, vehs = generate_urban_ridesharing_instance(
            n_requests=n_requests, n_vehicles=n_vehicles, capacity=3, seed=seed + 19 * k
        )
        runs["single_rider_c1"].append(solve_rtv_milp(reqs, vehs, max_capacity=1))
        runs["greedy_pool_c3"].append(solve_greedy_pooling(reqs, vehs, max_capacity=3))
        runs["rtv_ilp_c3"].append(solve_rtv_milp(reqs, vehs, max_capacity=3))

    summary: Dict[str, Any] = {}
    for m in methods:
        rs = runs[m]
        summary[m] = {
            "mean_service_rate": round(float(np.mean([r["service_rate"] for r in rs])), 4),
            "mean_requests_served": round(float(np.mean([r["requests_served"] for r in rs])), 2),
            "mean_occupancy_pax_per_veh": round(
                float(np.mean([r["mean_occupancy_pax_per_veh"] for r in rs])), 3
            ),
            "mean_vkt_per_served_pax_km": round(
                float(np.mean([r["vkt_per_served_pax_km"] for r in rs])), 3
            ),
            "mean_pax_wait_s": round(float(np.mean([r["mean_pax_wait_s"] for r in rs])), 2),
            "mean_pax_delay_s": round(float(np.mean([r["mean_pax_delay_s"] for r in rs])), 2),
            "sla_verified_all_instances": all(r["sla_100pct_verified"] for r in rs),
            "mean_solver_ms": round(float(np.mean([r["solver_runtime_ms"] for r in rs])), 2),
            "per_instance_service_rates": [r["service_rate"] for r in rs],
            "per_instance_vkt_per_pax": [r["vkt_per_served_pax_km"] for r in rs],
        }
        if m == "rtv_ilp_c3":
            summary[m]["mean_rtv_candidate_edges"] = round(
                float(np.mean([r["rtv_candidate_edges"] for r in rs])), 1
            )

    c1_sr = max(1e-6, summary["single_rider_c1"]["mean_service_rate"])
    gr_sr = max(1e-6, summary["greedy_pool_c3"]["mean_service_rate"])
    ilp_sr = summary["rtv_ilp_c3"]["mean_service_rate"]

    c1_vkt = max(1e-6, summary["single_rider_c1"]["mean_vkt_per_served_pax_km"])
    gr_vkt = max(1e-6, summary["greedy_pool_c3"]["mean_vkt_per_served_pax_km"])
    ilp_vkt = summary["rtv_ilp_c3"]["mean_vkt_per_served_pax_km"]

    return {
        "n_instances": int(n_instances),
        "n_requests_per_instance": int(n_requests),
        "n_vehicles": int(n_vehicles),
        "max_capacity": 3,
        "methods": summary,
        "improvements": {
            "service_rate_gain_vs_single_rider_pct": round(100.0 * (ilp_sr - c1_sr) / c1_sr, 2),
            "service_rate_gain_vs_greedy_pct": round(100.0 * (ilp_sr - gr_sr) / gr_sr, 2),
            "vkt_per_pax_reduction_vs_single_rider_pct": round(100.0 * (c1_vkt - ilp_vkt) / c1_vkt, 2),
            "vkt_per_pax_reduction_vs_greedy_pct": round(100.0 * (gr_vkt - ilp_vkt) / gr_vkt, 2),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "RideRequest",
    "FleetVehicle",
    "manhattan_dist_m",
    "travel_time_s",
    "solve_exact_trip_route",
    "generate_urban_ridesharing_instance",
    "build_rtv_graph",
    "solve_rtv_milp",
    "solve_greedy_pooling",
    "run_ridesharing_rtv_ilp_benchmark",
]
