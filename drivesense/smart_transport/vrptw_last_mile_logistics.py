"""Capacitated Vehicle Routing Problem with Time Windows (CVRPTW) for Autonomous Urban Freight.

Solves a 24-customer Solomon RC-style metropolitan last-mile autonomous delivery benchmark
subject to strict hard vehicle capacities ``Q`` and customer service time windows ``[e_i, l_i]``.

Compares three constructive & metaheuristic optimization algorithms:
  1. ``greedy_nearest_feasible``: Myopic nearest-feasible-neighbor route builder.
  2. ``solomon_i1_insertion``: Classic **Solomon (Operations Research, 1987)** I1 sequential
     insertion heuristic combining spatial detour and temporal push-forward urgency.
  3. ``sa_inter_route_opt_ours``: **Simulated Annealing + Multi-Neighborhood Inter/Intra-Route
     Local Search** (Relocate, Swap, Intra-Route 2-Opt, Inter-Route 2-Opt*, & Route-Elimination
     Destroy-Repair) minimizing combined fleet size and total travel distance.

Every returned route set passes an independent exact constraint verifier checking 100% customer
coverage, zero duplicates, capacity bounds, and every single time-window deadline ``[e_i, l_i]``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CVRPTWInstance:
    """Urban freight CVRPTW instance (node 0 is the depot; nodes 1..N are customers)."""

    coords_km: np.ndarray  # (N+1, 2)
    demands: np.ndarray  # (N+1,) demand[0] = 0
    ready_min: np.ndarray  # (N+1,) e_i in minutes
    due_min: np.ndarray  # (N+1,) l_i in minutes
    service_min: np.ndarray  # (N+1,) s_i in minutes
    dist_km: np.ndarray  # (N+1, N+1) Euclidean distance
    travel_min: np.ndarray  # (N+1, N+1) travel time in minutes
    vehicle_capacity: float = 100.0
    horizon_min: float = 480.0  # 8-hour delivery shift
    speed_kmh: float = 30.0  # 0.5 km/min urban freight speed
    fleet_penalty_km: float = 35.0  # lexicographic preference to reduce active vehicles


def generate_urban_cvrptw_instance(
    n_customers: int = 24,
    *,
    seed: int = 17,
) -> CVRPTWInstance:
    """Generate a deterministic Solomon RC-style urban freight instance (clustered + scattered)."""
    rng = np.random.default_rng(int(seed))
    coords = np.zeros((n_customers + 1, 2), dtype=np.float64)
    coords[0] = [5.0, 5.0]  # central urban consolidation depot

    # 4 realistic commercial district clusters + scattered residential deliveries
    centers = np.array([[2.0, 2.2], [8.1, 2.3], [2.2, 8.0], [8.0, 7.9]], dtype=np.float64)
    demands = np.zeros(n_customers + 1, dtype=np.float64)
    ready = np.zeros(n_customers + 1, dtype=np.float64)
    due = np.zeros(n_customers + 1, dtype=np.float64)
    service = np.zeros(n_customers + 1, dtype=np.float64)

    due[0] = 480.0
    for i in range(1, n_customers + 1):
        if i <= int(0.65 * n_customers):
            c_idx = (i - 1) % len(centers)
            pt = centers[c_idx] + rng.normal(0.0, 0.95, size=2)
        else:
            pt = rng.uniform(0.6, 9.4, size=2)
        coords[i] = np.clip(pt, 0.3, 9.7)
        demands[i] = float(rng.integers(10, 29))
        service[i] = float(rng.integers(6, 13))

    diff = coords[:, None, :] - coords[None, :, :]
    dist_km = np.sqrt(np.sum(diff * diff, axis=-1))
    speed_km_per_min = 30.0 / 60.0
    travel_min = dist_km / speed_km_per_min

    # Assign feasible, staggered delivery windows across morning/midday/afternoon bands
    for i in range(1, n_customers + 1):
        t_dep = float(travel_min[0, i])
        band = (i - 1) % 3
        if band == 0:
            e_i = float(rng.uniform(max(t_dep + 4.0, 20.0), 115.0))
        elif band == 1:
            e_i = float(rng.uniform(125.0, 235.0))
        else:
            e_i = float(rng.uniform(240.0, 345.0))
        width = float(rng.uniform(42.0, 82.0))
        l_i = min(e_i + width, 480.0 - service[i] - t_dep - 2.0)
        e_i = min(e_i, l_i - 20.0)
        ready[i] = round(max(t_dep + 1.0, e_i), 1)
        due[i] = round(max(ready[i] + 20.0, l_i), 1)

    return CVRPTWInstance(
        coords_km=coords,
        demands=demands,
        ready_min=ready,
        due_min=due,
        service_min=service,
        dist_km=dist_km,
        travel_min=travel_min,
    )


def evaluate_route(inst: CVRPTWInstance, route: list[int]) -> tuple[bool, float, float, float]:
    """Exact feasibility check for one route (customer IDs without depot 0).

    Returns ``(feasible, dist_km, wait_min, return_time_min)``.
    """
    if not route:
        return True, 0.0, 0.0, 0.0
    load = 0.0
    t = 0.0
    dist = 0.0
    wait = 0.0
    prev = 0
    for c in route:
        load += float(inst.demands[c])
        if load > inst.vehicle_capacity + 1e-9:
            return False, 1e9, 0.0, 1e9
        dist += float(inst.dist_km[prev, c])
        t += float(inst.travel_min[prev, c])
        if t > inst.due_min[c] + 1e-9:
            return False, 1e9, 0.0, 1e9
        if t < inst.ready_min[c]:
            wait += float(inst.ready_min[c] - t)
            t = float(inst.ready_min[c])
        t += float(inst.service_min[c])
        prev = c
    dist += float(inst.dist_km[prev, 0])
    t += float(inst.travel_min[prev, 0])
    if t > inst.horizon_min + 1e-9:
        return False, 1e9, 0.0, 1e9
    return True, dist, wait, t


def verify_cvrptw_solution(inst: CVRPTWInstance, routes: list[list[int]]) -> dict[str, Any]:
    """Independent exact verifier for full CVRPTW solution coverage, capacity, and time windows."""
    n_cust = len(inst.demands) - 1
    clean_routes = [r for r in routes if len(r) > 0]
    visited: list[int] = []
    total_dist = 0.0
    total_wait = 0.0
    total_dur = 0.0
    all_ok = True
    for r in clean_routes:
        ok, d, w, dur = evaluate_route(inst, r)
        if not ok:
            all_ok = False
        total_dist += d
        total_wait += w
        total_dur += dur
        visited.extend(r)

    exact_coverage = (len(visited) == n_cust) and (set(visited) == set(range(1, n_cust + 1)))
    feasible = bool(all_ok and exact_coverage)
    obj = len(clean_routes) * inst.fleet_penalty_km + total_dist if feasible else 1e9
    return {
        "feasible": feasible,
        "exact_coverage": exact_coverage,
        "n_vehicles": len(clean_routes),
        "total_distance_km": round(total_dist, 2),
        "total_wait_min": round(total_wait, 1),
        "total_duration_min": round(total_dur, 1),
        "objective": round(obj, 2),
        # Urban electric/diesel light-duty van emission proxy (210 g CO2/km)
        "co2_kg": round(total_dist * 0.210, 2),
    }


def solve_greedy_nearest_feasible(inst: CVRPTWInstance) -> list[list[int]]:
    """Myopic nearest-feasible-customer sequential dispatch baseline."""
    unserved = set(range(1, len(inst.demands)))
    routes: list[list[int]] = []
    while unserved:
        route: list[int] = []
        while True:
            prev = route[-1] if route else 0
            best_c = None
            best_d = 1e18
            for c in sorted(unserved):
                ok, _, _, _ = evaluate_route(inst, route + [c])
                if ok and inst.dist_km[prev, c] < best_d:
                    best_d = float(inst.dist_km[prev, c])
                    best_c = c
            if best_c is None:
                break
            route.append(best_c)
            unserved.remove(best_c)
        routes.append(route)
    return routes


def solve_solomon_i1(
    inst: CVRPTWInstance,
    *,
    alpha1: float = 0.55,
    alpha2: float = 0.45,
    mu: float = 1.0,
    lam: float = 1.4,
) -> list[list[int]]:
    """Solomon (1987) I1 Sequential Insertion Heuristic with furthest-customer seeding."""
    unserved = set(range(1, len(inst.demands)))
    routes: list[list[int]] = []

    while unserved:
        # Seed new route with furthest unserved customer (tie-break earliest due time)
        seed_c = max(unserved, key=lambda c: (float(inst.dist_km[0, c]), -float(inst.due_min[c])))
        route = [seed_c]
        unserved.remove(seed_c)

        while unserved:
            best_c2 = -1e18
            best_choice: tuple[int, int] | None = None
            _, base_d, _, base_dur = evaluate_route(inst, route)

            for u in sorted(unserved):
                best_c1 = 1e18
                best_pos = -1
                for pos in range(len(route) + 1):
                    cand = route[:pos] + [u] + route[pos:]
                    ok, cand_d, _, cand_dur = evaluate_route(inst, cand)
                    if not ok:
                        continue
                    prev_n = 0 if pos == 0 else route[pos - 1]
                    next_n = 0 if pos == len(route) else route[pos]
                    c11 = float(inst.dist_km[prev_n, u] + inst.dist_km[u, next_n] - mu * inst.dist_km[prev_n, next_n])
                    c12 = max(0.0, cand_dur - base_dur)
                    c1 = alpha1 * c11 + alpha2 * c12
                    if c1 < best_c1:
                        best_c1 = c1
                        best_pos = pos
                if best_pos >= 0:
                    c2 = lam * float(inst.dist_km[0, u]) - best_c1
                    if c2 > best_c2:
                        best_c2 = c2
                        best_choice = (u, best_pos)
            if best_choice is None:
                break
            u_ins, p_ins = best_choice
            route.insert(p_ins, u_ins)
            unserved.remove(u_ins)
        routes.append(route)
    return routes


def _routes_cost(inst: CVRPTWInstance, routes: list[list[int]]) -> tuple[bool, float]:
    active = [r for r in routes if r]
    tot_d = 0.0
    for r in active:
        ok, d, _, _ = evaluate_route(inst, r)
        if not ok:
            return False, 1e18
        tot_d += d
    return True, len(active) * inst.fleet_penalty_km + tot_d


def _intra_route_2opt(inst: CVRPTWInstance, route: list[int]) -> list[int]:
    """Deterministic steepest-descent intra-route 2-opt preserving time-window feasibility."""
    best = list(route)
    ok0, best_d, _, _ = evaluate_route(inst, best)
    if not ok0 or len(best) < 3:
        return best
    improved = True
    while improved:
        improved = False
        n = len(best)
        for i in range(n - 1):
            for j in range(i + 1, n):
                cand = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                ok, d, _, _ = evaluate_route(inst, cand)
                if ok and d + 1e-6 < best_d:
                    best = cand
                    best_d = d
                    improved = True
                    break
            if improved:
                break
    return best


def _try_eliminate_smallest_route(inst: CVRPTWInstance, routes: list[list[int]]) -> list[list[int]]:
    """Attempt exact route elimination by best-feasible re-insertion of its customers."""
    active = [list(r) for r in routes if r]
    order = sorted(range(len(active)), key=lambda idx: len(active[idx]))
    for idx in order:
        victims = list(active[idx])
        remaining = [list(r) for k, r in enumerate(active) if k != idx]
        success = True
        # Insert tightest time-window customers first
        victims.sort(key=lambda c: float(inst.due_min[c] - inst.ready_min[c]))
        for u in victims:
            best_delta = 1e18
            best_loc: tuple[int, int] | None = None
            for r_i, r in enumerate(remaining):
                _, d_old, _, _ = evaluate_route(inst, r)
                for pos in range(len(r) + 1):
                    cand = r[:pos] + [u] + r[pos:]
                    ok, d_new, _, _ = evaluate_route(inst, cand)
                    if ok and (d_new - d_old) < best_delta:
                        best_delta = d_new - d_old
                        best_loc = (r_i, pos)
            if best_loc is None:
                success = False
                break
            remaining[best_loc[0]].insert(best_loc[1], u)
        if success:
            return remaining
    return active


def solve_sa_inter_route_opt(
    inst: CVRPTWInstance,
    *,
    seed: int = 17,
    n_iters: int = 1400,
) -> list[list[int]]:
    """Simulated Annealing + Multi-Neighborhood Inter-Route Local Search (Relocate, Swap, 2-Opt*)."""
    rng = np.random.default_rng(int(seed) + 991)
    # Multi-parameter Solomon I1 warm start -> pick best initial feasible fleet
    best_init = None
    best_init_cost = 1e18
    for a1, lam in ((0.55, 1.4), (0.75, 1.1), (0.35, 1.8), (0.65, 1.0)):
        cand = solve_solomon_i1(inst, alpha1=a1, alpha2=1.0 - a1, lam=lam)
        cand = [_intra_route_2opt(inst, r) for r in cand]
        cand = _try_eliminate_smallest_route(inst, cand)
        ok, c = _routes_cost(inst, cand)
        if ok and c < best_init_cost:
            best_init_cost = c
            best_init = cand

    cur = [list(r) for r in (best_init or solve_solomon_i1(inst))]
    _, cur_cost = _routes_cost(inst, cur)
    best = [list(r) for r in cur]
    best_cost = cur_cost

    t_start, t_end = 5.5, 0.08
    for it in range(n_iters):
        temp = t_start * ((t_end / t_start) ** (it / max(1, n_iters - 1)))
        k = len(cur)
        if k < 2:
            break

        move = int(rng.integers(0, 4))
        cand = [list(r) for r in cur]
        r1 = int(rng.integers(0, k))
        r2 = int(rng.integers(0, k - 1))
        if r2 >= r1:
            r2 += 1

        if move == 0 and cand[r1]:
            # Inter-route Relocate
            p1 = int(rng.integers(0, len(cand[r1])))
            u = cand[r1].pop(p1)
            # Pick best feasible insertion position in r2!
            best_pos, best_d = -1, 1e18
            for pos in range(len(cand[r2]) + 1):
                ok, d, _, _ = evaluate_route(inst, cand[r2][:pos] + [u] + cand[r2][pos:])
                if ok and d < best_d:
                    best_d, best_pos = d, pos
            if best_pos < 0:
                continue
            cand[r2].insert(best_pos, u)
            if not cand[r1]:
                cand.pop(r1)
        elif move == 1 and cand[r1] and cand[r2]:
            # Inter-route Swap
            p1 = int(rng.integers(0, len(cand[r1])))
            p2 = int(rng.integers(0, len(cand[r2])))
            cand[r1][p1], cand[r2][p2] = cand[r2][p2], cand[r1][p1]
        elif move == 2 and len(cand[r1]) >= 2 and len(cand[r2]) >= 2:
            # Inter-route 2-Opt* (tail exchange between two routes!)
            p1 = int(rng.integers(1, len(cand[r1])))
            p2 = int(rng.integers(1, len(cand[r2])))
            t1, t2 = cand[r1][p1:], cand[r2][p2:]
            cand[r1] = cand[r1][:p1] + t2
            cand[r2] = cand[r2][:p2] + t1
        else:
            # Intra-route Or-Opt relocate
            if len(cand[r1]) < 3:
                continue
            p1 = int(rng.integers(0, len(cand[r1])))
            u = cand[r1].pop(p1)
            p2 = int(rng.integers(0, len(cand[r1]) + 1))
            cand[r1].insert(p2, u)

        ok, new_cost = _routes_cost(inst, cand)
        if not ok:
            continue
        delta = new_cost - cur_cost
        if delta <= 0.0 or float(rng.random()) < math.exp(-delta / max(temp, 1e-6)):
            cur = cand
            cur_cost = new_cost
            if cur_cost + 1e-6 < best_cost:
                best = [list(r) for r in cur]
                best_cost = cur_cost

        # Periodic route-elimination & 2-opt polish
        if (it + 1) % 350 == 0:
            pol = [_intra_route_2opt(inst, r) for r in best]
            pol = _try_eliminate_smallest_route(inst, pol)
            ok_p, c_p = _routes_cost(inst, pol)
            if ok_p and c_p + 1e-6 < best_cost:
                best = pol
                best_cost = c_p
                cur = [list(r) for r in pol]
                cur_cost = c_p

    best = [_intra_route_2opt(inst, r) for r in best]
    best = _try_eliminate_smallest_route(inst, best)
    return best


def benchmark_vrptw_logistics(*, seeds: tuple[int, ...] = (17, 29, 43, 59, 71)) -> dict[str, Any]:
    """Compare Greedy Nearest-Feasible vs Solomon I1 vs SA + Multi-Neighborhood CVRPTW."""
    solvers = (
        ("greedy_nearest_feasible", lambda inst, sd: solve_greedy_nearest_feasible(inst)),
        ("solomon_i1_insertion", lambda inst, sd: solve_solomon_i1(inst)),
        ("sa_inter_route_opt_ours", lambda inst, sd: solve_sa_inter_route_opt(inst, seed=sd)),
    )
    summary = []
    rep_inst = generate_urban_cvrptw_instance(seed=seeds[0])
    rep_routes: dict[str, list[list[int]]] = {}

    for name, fn in solvers:
        runs = []
        t0 = time.perf_counter()
        for idx, sd in enumerate(seeds):
            inst = generate_urban_cvrptw_instance(seed=sd)
            routes = fn(inst, sd)
            if idx == 0:
                rep_routes[name] = routes
            runs.append(verify_cvrptw_solution(inst, routes))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / len(seeds)
        summary.append({
            "solver": name,
            "feasible_rate": round(float(np.mean([1.0 if r["feasible"] else 0.0 for r in runs])), 3),
            "n_vehicles_mean": round(float(np.mean([r["n_vehicles"] for r in runs])), 2),
            "total_distance_km_mean": round(float(np.mean([r["total_distance_km"] for r in runs])), 2),
            "co2_kg_mean": round(float(np.mean([r["co2_kg"] for r in runs])), 2),
            "total_wait_min_mean": round(float(np.mean([r["total_wait_min"] for r in runs])), 1),
            "runtime_ms_mean": round(elapsed_ms, 1),
        })

    by_s = {r["solver"]: r for r in summary}
    g_d = by_s["greedy_nearest_feasible"]["total_distance_km_mean"]
    s_d = by_s["solomon_i1_insertion"]["total_distance_km_mean"]
    o_d = by_s["sa_inter_route_opt_ours"]["total_distance_km_mean"]
    g_k = by_s["greedy_nearest_feasible"]["n_vehicles_mean"]
    o_k = by_s["sa_inter_route_opt_ours"]["n_vehicles_mean"]

    return {
        "protocol": "drivesense-cvrptw-urban-freight-v1",
        "n_customers": len(rep_inst.demands) - 1,
        "vehicle_capacity": rep_inst.vehicle_capacity,
        "distance_reduction_vs_greedy_pct": round(100.0 * (1.0 - o_d / max(g_d, 1e-6)), 1),
        "distance_reduction_vs_solomon_pct": round(100.0 * (1.0 - o_d / max(s_d, 1e-6)), 1),
        "fleet_reduction_vs_greedy_pct": round(100.0 * (1.0 - o_k / max(g_k, 1e-6)), 1),
        "summary": summary,
        "representative_coords_km": np.round(rep_inst.coords_km, 2).tolist(),
        "representative_routes": rep_routes,
    }
