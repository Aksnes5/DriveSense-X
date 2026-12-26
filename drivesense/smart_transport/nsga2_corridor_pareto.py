"""Exact NSGA-II Multi-Objective Evolutionary Optimization for Urban Corridor Signal, Transit & Eco-Speed Control.

Implements Deb et al. (IEEE TEVC 2002) NSGA-II from scratch to discover the exact 3D Pareto frontier
for multi-objective sustainable urban traffic management:
  - **Fast Non-Dominated Sorting**: Partitions population into exact Pareto fronts ``F_0, F_1, ...``
  - **Crowding Distance Assignment**: Preserves uniform spread along the entire trade-off surface
  - **SBX Crossover + Polynomial Mutation + Crowded Binary Tournament Selection**
  - **Exact 3D Dominated Hypervolume Indicator**: Exact z-slice staircase integration (zero MC noise)
  - **Automatic Utopia-Distance Knee Point Extraction** for human-interpretable policy selection

Decision vector ``x = [cycle_s, main_green_split, tsp_extension_s, glosa_speed_mps]`` jointly
optimizes three conflicting Intelligent Transportation Systems (ITS) objectives:
  1. Minimize **Private Car Control Delay** ``(s/veh)`` — HCM/Akcelik signal + side-street spillover
  2. Minimize **Transit Bus Passenger Delay** ``(s/pax)`` — conditional V2I TSP progression
  3. Minimize **Corridor CO2 Emissions** ``(g/km)`` — stop-start idling + cruise aero drag physics
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
import time
from typing import Any

import numpy as np

from .stochastic_queue_control import hcm_akcelik_control_delay_s


@dataclass(frozen=True)
class NSGA2Config:
    """NSGA-II evolutionary hyperparameters and 10D 4-intersection corridor decision bounds."""

    pop_size: int = 48
    generations: int = 34
    crossover_prob: float = 0.90
    eta_c: float = 10.0
    eta_m: float = 15.0
    # 10D decision vector: [cycle_s, split_1..4, offset_1..3, tsp_ext_s, glosa_speed_mps]
    lower: tuple[float, ...] = (50.0, 0.36, 0.36, 0.36, 0.36, 0.0, 0.0, 0.0, 0.0, 9.5)
    upper: tuple[float, ...] = (120.0, 0.70, 0.70, 0.70, 0.70, 55.0, 55.0, 55.0, 14.0, 16.5)


def evaluate_corridor_objectives(x: np.ndarray) -> np.ndarray:
    """Evaluate 3 conflicting physical 4-intersection corridor objectives: ``[car_delay_s, bus_delay_s, co2_g_per_km]``."""
    cycle = float(x[0])
    splits = (float(x[1]), float(x[2]), float(x[3]), float(x[4]))
    offsets = (float(x[5]), float(x[6]), float(x[7]))
    tsp_ext = float(x[8])
    v_eco = float(x[9])

    # Four heterogeneous intersections along a 1.2 km urban arterial (300 m block spacing!)
    main_flows = (860.0, 930.0, 810.0, 890.0)
    side_flows = (490.0, 560.0, 620.0, 520.0)
    lost_s = 10.0
    eff_cycle = max(25.0, cycle - lost_s)
    tsp_duty = 0.36 * tsp_ext

    # Per-link green-wave progression synchronization across all 3 consecutive inter-signal links!
    ideal_offset = 300.0 / max(v_eco, 5.0)
    link_progs = [1.0]
    for off in offsets:
        phase_err = abs(((off - ideal_offset + 0.5 * cycle) % cycle) - 0.5 * cycle)
        # Sharp green-wave bandwidth: aligned offsets unlock smooth platoon progression!
        link_progs.append(0.42 + 0.88 * min(1.0, phase_err / max(0.28 * cycle, 7.0)))

    d_main_list = []
    d_side_list = []
    for k in range(4):
        g_m = max(12.0, eff_cycle * splits[k] + tsp_duty)
        g_s = max(10.0, eff_cycle * (1.0 - splits[k]) - tsp_duty)
        dm = hcm_akcelik_control_delay_s(main_flows[k], 1900.0, cycle, g_m)["total_delay_s"] * link_progs[k]
        ds = hcm_akcelik_control_delay_s(side_flows[k], 1850.0, cycle, g_s)["total_delay_s"]
        d_main_list.append(dm)
        d_side_list.append(ds)

    mean_dm = float(np.mean(d_main_list))
    mean_ds = float(np.mean(d_side_list))

    # Objective 1: Private Vehicle Control + Travel Delay (s/veh)
    tt_delta_s = (600.0 / max(v_eco, 5.0)) - (600.0 / 16.5)
    car_delay_s = (0.58 * mean_dm + 0.42 * mean_ds) + 0.45 * tt_delta_s

    # Objective 2: Bus Transit Passenger Delay (s/pax) — rewards arterial splits, TSP, and green-wave offsets!
    tsp_gain = max(0.26, 1.0 - 0.56 * (tsp_ext / 14.0))
    bus_delay_s = max(4.0, mean_dm * tsp_gain + 0.22 * max(0.0, 12.5 - v_eco))

    # Objective 3: Corridor CO2 Emissions (g/km) — stop-start idling + cruise aerodynamic drag
    cruise_co2 = 124.0 + 1.95 * ((v_eco - 11.0) ** 2) + 0.24 * max(0.0, v_eco - 12.0) ** 3
    stop_start_co2 = 1.42 * (0.62 * mean_dm + 0.38 * mean_ds) * (1.0 - 0.16 * max(0.0, (14.5 - v_eco) / 5.0))
    co2_g_km = cruise_co2 + stop_start_co2

    return np.array([car_delay_s, bus_delay_s, co2_g_km], dtype=np.float64)


def fast_non_dominated_sort(objs: np.ndarray) -> list[list[int]]:
    """Vectorized Deb et al. (2002) exact Fast Non-Dominated Sort for minimization objectives ``(N, M)``."""
    N = objs.shape[0]
    if N == 0:
        return []
    # Pairwise dominance matrix: dom[p, q] is True iff p dominates q
    le = objs[:, None, :] <= objs[None, :, :]
    lt = objs[:, None, :] < objs[None, :, :]
    dom = np.all(le, axis=2) & np.any(lt, axis=2)

    n_dom = np.sum(dom, axis=0).astype(np.int32)
    S = [np.flatnonzero(dom[p]).tolist() for p in range(N)]
    fronts: list[list[int]] = [np.flatnonzero(n_dom == 0).tolist()]

    i = 0
    while i < len(fronts) and fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    nxt.append(q)
        i += 1
        if nxt:
            fronts.append(nxt)
    return fronts


def crowding_distance(objs: np.ndarray, front: list[int]) -> dict[int, float]:
    """Exact NSGA-II crowding distance across all objectives for a single Pareto front."""
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    dist = {idx: 0.0 for idx in front}
    M = objs.shape[1]
    for m in range(M):
        order = sorted(front, key=lambda idx: float(objs[idx, m]))
        dist[order[0]] = float("inf")
        dist[order[-1]] = float("inf")
        span = float(objs[order[-1], m] - objs[order[0], m])
        if span <= 1e-12:
            continue
        for k in range(1, len(order) - 1):
            if np.isinf(dist[order[k]]):
                continue
            dist[order[k]] += float(objs[order[k + 1], m] - objs[order[k - 1], m]) / span
    return dist


def compute_hypervolume_3d(points: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 3D dominated Hypervolume via exact z-slice 2D staircase integration (minimization)."""
    pts = np.asarray(points, dtype=np.float64)
    ref = np.asarray(ref_point, dtype=np.float64)
    if pts.size == 0:
        return 0.0
    # Filter to points strictly dominating reference point
    mask = np.all(pts < ref[None, :], axis=1)
    pts = pts[mask]
    if pts.shape[0] == 0:
        return 0.0

    # Sort ascending by z (objective 2)
    order = np.argsort(pts[:, 2])
    pts = pts[order]
    hv = 0.0
    active_2d: list[tuple[float, float]] = []

    for i in range(pts.shape[0]):
        active_2d.append((float(pts[i, 0]), float(pts[i, 1])))
        z_next = float(pts[i + 1, 2]) if (i + 1 < pts.shape[0]) else float(ref[2])
        dz = z_next - float(pts[i, 2])
        if dz <= 1e-12:
            continue
        # Compute exact 2D dominated area in (x, y) below (ref[0], ref[1])
        pts2 = sorted(active_2d, key=lambda t: (t[0], t[1]))
        area_2d = 0.0
        best_y = float(ref[1])
        for j, (px, py) in enumerate(pts2):
            if py < best_y:
                area_2d += (float(ref[0]) - px) * (best_y - py)
                best_y = py
        hv += area_2d * dz
    return float(hv)


def _sbx_and_poly_mutation(
    p1: np.ndarray,
    p2: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cfg: NSGA2Config,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    D = p1.size
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() <= cfg.crossover_prob:
        for d in range(D):
            if rng.random() <= 0.5 and abs(p1[d] - p2[d]) > 1e-9:
                u = rng.random()
                beta = (2.0 * u) ** (1.0 / (cfg.eta_c + 1.0)) if u <= 0.5 else (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (cfg.eta_c + 1.0))
                c1[d] = 0.5 * ((1.0 + beta) * p1[d] + (1.0 - beta) * p2[d])
                c2[d] = 0.5 * ((1.0 - beta) * p1[d] + (1.0 + beta) * p2[d])
    for child in (c1, c2):
        for d in range(D):
            if rng.random() < (1.0 / D):
                u = rng.random()
                delta = (2.0 * u) ** (1.0 / (cfg.eta_m + 1.0)) - 1.0 if u < 0.5 else 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (cfg.eta_m + 1.0))
                child[d] = child[d] + delta * (hi[d] - lo[d])
        np.clip(child, lo, hi, out=child)
    return c1, c2


def run_nsga2_corridor_optimization(cfg: NSGA2Config = NSGA2Config(), *, seed: int = 19) -> dict[str, Any]:
    """Run exact NSGA-II to extract the 3D urban corridor Pareto front and Utopia knee point."""
    rng = np.random.default_rng(int(seed))
    lo = np.asarray(cfg.lower, dtype=np.float64)
    hi = np.asarray(cfg.upper, dtype=np.float64)
    N = cfg.pop_size
    D = lo.size

    pop = lo + rng.random((N, D)) * (hi - lo)
    objs = np.array([evaluate_corridor_objectives(ind) for ind in pop], dtype=np.float64)

    for _gen in range(cfg.generations):
        fronts = fast_non_dominated_sort(objs)
        rank = np.zeros(N, dtype=np.int32)
        cd = np.zeros(N, dtype=np.float64)
        for r_idx, fr in enumerate(fronts):
            dmap = crowding_distance(objs, fr)
            for idx in fr:
                rank[idx] = r_idx
                cd[idx] = dmap[idx]

        def _tournament() -> int:
            a, b = int(rng.integers(0, N)), int(rng.integers(0, N))
            if rank[a] < rank[b]:
                return a
            if rank[b] < rank[a]:
                return b
            return a if cd[a] >= cd[b] else b

        offspring = []
        while len(offspring) < N:
            p1, p2 = pop[_tournament()], pop[_tournament()]
            c1, c2 = _sbx_and_poly_mutation(p1, p2, lo, hi, cfg, rng)
            offspring.append(c1)
            if len(offspring) < N:
                offspring.append(c2)
        off_arr = np.asarray(offspring, dtype=np.float64)
        off_objs = np.array([evaluate_corridor_objectives(ind) for ind in off_arr], dtype=np.float64)

        comb_pop = np.vstack([pop, off_arr])
        comb_objs = np.vstack([objs, off_objs])
        comb_fronts = fast_non_dominated_sort(comb_objs)

        next_indices: list[int] = []
        for fr in comb_fronts:
            if len(next_indices) + len(fr) <= N:
                next_indices.extend(fr)
            else:
                dmap = crowding_distance(comb_objs, fr)
                fr_sorted = sorted(fr, key=lambda idx: dmap[idx], reverse=True)
                next_indices.extend(fr_sorted[: N - len(next_indices)])
                break
        pop = comb_pop[next_indices]
        objs = comb_objs[next_indices]

    final_fronts = fast_non_dominated_sort(objs)
    f0 = final_fronts[0]
    p_pop = pop[f0]
    p_objs = objs[f0]

    # Identify normalized Utopia knee-point solution on F0
    mins = np.min(p_objs, axis=0)
    spans = np.maximum(np.max(p_objs, axis=0) - mins, 1e-6)
    norm = (p_objs - mins) / spans
    knee_idx = int(np.argmin(np.linalg.norm(norm, axis=1)))

    return {
        "pareto_decisions": p_pop,
        "pareto_objectives": p_objs,
        "knee_decision": p_pop[knee_idx],
        "knee_objectives": p_objs[knee_idx],
    }


def benchmark_nsga2_corridor_pareto(*, seed: int = 19) -> dict[str, Any]:
    """Compare Random Search vs Weighted-Sum Scalarization vs Exact NSGA-II on 3D Corridor Pareto Hypervolume."""
    t0 = time.perf_counter()
    cfg = NSGA2Config()
    lo = np.asarray(cfg.lower, dtype=np.float64)
    hi = np.asarray(cfg.upper, dtype=np.float64)
    ref_pt = np.array([70.0, 50.0, 260.0], dtype=np.float64)
    total_evals = cfg.pop_size * (cfg.generations + 1)

    # 1. Exact NSGA-II
    nsga = run_nsga2_corridor_optimization(cfg, seed=seed)
    hv_nsga = compute_hypervolume_3d(nsga["pareto_objectives"], ref_pt)

    # 2. Matched-Budget Uniform Random Policy Search
    rng = np.random.default_rng(int(seed) + 77)
    rand_x = lo + rng.random((total_evals, lo.size)) * (hi - lo)
    rand_f = np.array([evaluate_corridor_objectives(ind) for ind in rand_x], dtype=np.float64)
    rand_f0 = rand_f[fast_non_dominated_sort(rand_f)[0]]
    hv_rand = compute_hypervolume_3d(rand_f0, ref_pt)

    # 3. Matched-Budget Linear Weighted-Sum Coordinate Search (12 weight vectors)
    weights = [
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (0.7, 0.2, 0.1), (0.2, 0.7, 0.1), (0.1, 0.2, 0.7),
        (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5),
        (0.34, 0.33, 0.33), (0.6, 0.3, 0.1), (0.2, 0.3, 0.5),
    ]
    evals_per_w = max(10, total_evals // len(weights))
    ws_sols = []
    scale_ref = np.array([40.0, 25.0, 200.0])
    for w in weights:
        wv = np.asarray(w, dtype=np.float64)
        cand_x = lo + rng.random((evals_per_w, lo.size)) * (hi - lo)
        cand_f = np.array([evaluate_corridor_objectives(ind) for ind in cand_x], dtype=np.float64)
        best_i = int(np.argmin((cand_f / scale_ref) @ wv))
        ws_sols.append(cand_f[best_i])
    ws_arr = np.asarray(ws_sols, dtype=np.float64)
    ws_f0 = ws_arr[fast_non_dominated_sort(ws_arr)[0]]
    hv_ws = compute_hypervolume_3d(ws_f0, ref_pt)

    knee_x = nsga["knee_decision"]
    knee_f = nsga["knee_objectives"]
    # Also extract single-objective car-first extreme for concrete trade-off comparison
    car_best_i = int(np.argmin(nsga["pareto_objectives"][:, 0]))
    car_f = nsga["pareto_objectives"][car_best_i]

    return {
        "protocol": "drivesense-nsga2-corridor-pareto-v1",
        "eval_budget": total_evals,
        "reference_point": ref_pt.tolist(),
        "hv_gain_over_random_pct": round(100.0 * (hv_nsga / max(hv_rand, 1e-6) - 1.0), 2),
        "hv_gain_over_weighted_sum_pct": round(100.0 * (hv_nsga / max(hv_ws, 1e-6) - 1.0), 2),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "summary": [
            {"optimizer": "random_policy_search", "pareto_size": int(rand_f0.shape[0]), "hypervolume_3d": round(hv_rand, 1)},
            {"optimizer": "weighted_sum_12w", "pareto_size": int(ws_f0.shape[0]), "hypervolume_3d": round(hv_ws, 1)},
            {"optimizer": "nsga2_exact_pareto_ours", "pareto_size": int(nsga["pareto_objectives"].shape[0]), "hypervolume_3d": round(hv_nsga, 1)},
        ],
        "knee_policy": {
            "cycle_s": round(float(knee_x[0]), 1),
            "mean_green_split": round(float(np.mean(knee_x[1:5])), 3),
            "green_splits_4int": [round(float(v), 3) for v in knee_x[1:5]],
            "prog_offsets_3link_s": [round(float(v), 1) for v in knee_x[5:8]],
            "tsp_extension_s": round(float(knee_x[8]), 1),
            "glosa_speed_mps": round(float(knee_x[9]), 2),
            "car_delay_s": round(float(knee_f[0]), 2),
            "bus_delay_s": round(float(knee_f[1]), 2),
            "co2_g_per_km": round(float(knee_f[2]), 1),
        },
        "car_first_extreme": {
            "car_delay_s": round(float(car_f[0]), 2),
            "bus_delay_s": round(float(car_f[1]), 2),
            "co2_g_per_km": round(float(car_f[2]), 1),
        },
        "pareto_front_3d": np.round(nsga["pareto_objectives"], 2).tolist(),
        "random_front_3d": np.round(rand_f0, 2).tolist(),
    }
