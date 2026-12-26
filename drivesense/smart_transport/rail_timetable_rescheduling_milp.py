"""Urban Metro & Rapid-Rail Timetable Rescheduling via Exact Event-Activity MILP (HiGHS).

Implements real-time railway disruption management & delay-propagation control
(Corman & Meng, *Transp. Res. Part C* 2015; D'Ariano et al., *Transp. Res. Part B* 2007):
  1. Mixed Local/Express urban rail corridor (7 stations, 6 track blocks,
     passing-loop sidings at stations 1, 3, and 5 allowing safe overtaking).
  2. Primary disruption injection (crippled leading local train suffering a
     420 s traction/door breakdown + degraded speed on downstream blocks, plus
     secondary delay shock on mid-corridor service).
  3. Exact Big-M Event-Activity Mixed-Integer Linear Program solved globally via
     HiGHS (`scipy.optimize.milp`) jointly optimizing arrival/departure times
     and binary block-ordering variables y_{i,j,e} under strict minimum running,
     dwell, non-early-departure, and FIFO departure/arrival headway constraints!
  4. Independent physical safety verifier auditing zero track-overtake crossings
     and zero headway violations across all blocks, compared against FCFS Fixed
     Order (severe knock-on cascade) and Greedy Static Priority!
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class TrainService:
    train_id: int
    name: str
    is_express: bool
    pax_weight: float
    origin_dep_s: float
    run_time_s: float
    dwell_time_s: float


def _build_nominal_rail_corridor() -> Tuple[List[TrainService], int, Tuple[int, ...], float, np.ndarray, np.ndarray]:
    """Create conflict-free nominal 8-train timetable on a 7-station corridor (6 blocks)."""
    n_stations = 7
    siding_stations = (1, 3, 5)
    headway_s = 90.0

    # Mixed Local (slower, weight 1.0) and Express (faster, high commuter load weight 2.4)
    specs = [
        (0, "L1-Local", False, 1.0, 0.0, 140.0, 35.0),
        (1, "E1-Express", True, 2.4, 210.0, 100.0, 15.0),
        (2, "L2-Local", False, 1.0, 330.0, 140.0, 35.0),
        (3, "E2-Express", True, 2.4, 540.0, 100.0, 15.0),
        (4, "L3-Local", False, 1.0, 660.0, 140.0, 35.0),
        (5, "E3-Express", True, 2.4, 870.0, 100.0, 15.0),
        (6, "L4-Local", False, 1.0, 990.0, 140.0, 35.0),
        (7, "E4-Express", True, 2.4, 1200.0, 100.0, 15.0),
    ]
    trains = [TrainService(*s) for s in specs]
    n_trains = len(trains)

    sched_arr = np.zeros((n_trains, n_stations), dtype=np.float64)
    sched_dep = np.zeros((n_trains, n_stations), dtype=np.float64)
    for i, tr in enumerate(trains):
        sched_arr[i, 0] = tr.origin_dep_s
        sched_dep[i, 0] = tr.origin_dep_s
        for s in range(n_stations - 1):
            sched_arr[i, s + 1] = sched_dep[i, s] + tr.run_time_s
            sched_dep[i, s + 1] = sched_arr[i, s + 1] + (tr.dwell_time_s if s + 1 < n_stations - 1 else 0.0)

    # Ensure nominal timetable itself satisfies departure/arrival headway cleanly
    for e in range(n_stations - 1):
        for i in range(1, n_trains):
            if sched_dep[i, e] < sched_dep[i - 1, e] + headway_s:
                shift = (sched_dep[i - 1, e] + headway_s) - sched_dep[i, e]
                sched_dep[i, e:] += shift
                sched_arr[i, e + 1 :] += shift
            if sched_arr[i, e + 1] < sched_arr[i - 1, e + 1] + headway_s:
                shift = (sched_arr[i - 1, e + 1] + headway_s) - sched_arr[i, e + 1]
                sched_arr[i, e + 1 :] += shift
                sched_dep[i, e + 1 :] += shift

    return trains, n_stations, siding_stations, headway_s, sched_arr, sched_dep


def _verify_timetable_physics(
    trains: List[TrainService],
    arr: np.ndarray,
    dep: np.ndarray,
    sched_dep: np.ndarray,
    run_mat: np.ndarray,
    dwell_mat: np.ndarray,
    headway_s: float,
    siding_stations: Tuple[int, ...],
) -> Dict[str, Any]:
    """Independent physical audit of running, dwell, schedule, FIFO overtake, and headway safety."""
    n_trains, n_stations = arr.shape
    early_viol = 0
    run_viol = 0
    dwell_viol = 0
    headway_viol = 0
    crossing_viol = 0
    overtakes = 0
    tol = 1e-4

    for i in range(n_trains):
        for s in range(n_stations - 1):
            if dep[i, s] < sched_dep[i, s] - tol:
                early_viol += 1
            if arr[i, s + 1] - dep[i, s] < run_mat[i, s] - tol:
                run_viol += 1
            if s > 0 and dep[i, s] - arr[i, s] < dwell_mat[i, s] - tol:
                dwell_viol += 1

    for e in range(n_stations - 1):
        for i in range(n_trains):
            for j in range(i + 1, n_trains):
                d_diff = dep[j, e] - dep[i, e]
                a_diff = arr[j, e + 1] - arr[i, e + 1]
                # Must maintain identical order from block entry to block exit (no mid-block overtake)
                if d_diff * a_diff < -tol:
                    crossing_viol += 1
                if min(abs(d_diff), abs(a_diff)) < headway_s - tol:
                    headway_viol += 1
                if e > 0:
                    prev_order = dep[j, e - 1] - dep[i, e - 1]
                    if prev_order * d_diff < -tol:
                        overtakes += 1
                        if e not in siding_stations:
                            crossing_viol += 1

    ok = (early_viol == 0 and run_viol == 0 and dwell_viol == 0 and headway_viol == 0 and crossing_viol == 0)
    return {
        "physics_verified": bool(ok),
        "early_departure_violations": early_viol,
        "run_time_violations": run_viol,
        "dwell_time_violations": dwell_viol,
        "headway_violations": headway_viol,
        "illegal_overtake_crossings": crossing_viol,
        "legal_siding_overtakes": overtakes,
    }


def _solve_rail_milp(
    trains: List[TrainService],
    n_stations: int,
    siding_stations: Tuple[int, ...],
    headway_s: float,
    sched_arr: np.ndarray,
    sched_dep: np.ndarray,
    run_mat: np.ndarray,
    dwell_mat: np.ndarray,
    disrupted_dep_lb: Dict[Tuple[int, int], float],
    fixed_order: Optional[Dict[Tuple[int, int, int], int]] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Exact HiGHS MILP for railway timetable rescheduling with binary block-order variables."""
    n_trains = len(trains)
    n_blocks = n_stations - 1
    big_m = 6000.0

    # Variable layout:
    #   a[i, s]: 0 .. N*S - 1
    #   d[i, s]: N*S .. 2*N*S - 1
    #   y[i, j, e] (for i < j, e in 0..n_blocks-1): 2*N*S + pair_idx * n_blocks + e
    def a_idx(i: int, s: int) -> int:
        return i * n_stations + s

    def d_idx(i: int, s: int) -> int:
        return n_trains * n_stations + i * n_stations + s

    pairs = [(i, j) for i in range(n_trains) for j in range(i + 1, n_trains)]
    pair_map = {p: idx for idx, p in enumerate(pairs)}
    n_cont = 2 * n_trains * n_stations
    n_bin = len(pairs) * n_blocks
    n_vars = n_cont + n_bin

    def y_idx(i: int, j: int, e: int) -> int:
        return n_cont + pair_map[(i, j)] * n_blocks + e

    # Objective: minimize passenger-weighted arrival delay across all downstream stations + small departure tie-break
    c = np.zeros(n_vars, dtype=np.float64)
    for i, tr in enumerate(trains):
        for s in range(1, n_stations):
            w = tr.pax_weight * (2.0 if s == n_stations - 1 else 0.5)
            c[a_idx(i, s)] = w
        for s in range(n_stations - 1):
            c[d_idx(i, s)] = 0.02 * tr.pax_weight

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, 8000.0, dtype=np.float64)
    integrality = np.zeros(n_vars, dtype=np.int32)

    for i in range(n_trains):
        for s in range(n_stations):
            lb[a_idx(i, s)] = sched_arr[i, s]
            lb[d_idx(i, s)] = max(sched_dep[i, s], disrupted_dep_lb.get((i, s), 0.0))

    for (i, j) in pairs:
        for e in range(n_blocks):
            idx = y_idx(i, j, e)
            integrality[idx] = 1
            if fixed_order is not None and (i, j, e) in fixed_order:
                val = float(fixed_order[(i, j, e)])
                lb[idx] = val
                ub[idx] = val
            else:
                lb[idx] = 0.0
                ub[idx] = 1.0

    rows: List[np.ndarray] = []
    clb: List[float] = []
    cub: List[float] = []

    def add_row(entries: List[Tuple[int, float]], lo: float, hi: float) -> None:
        r = np.zeros(n_vars, dtype=np.float64)
        for col, val in entries:
            r[col] += val
        rows.append(r)
        clb.append(lo)
        cub.append(hi)

    # 1. Running time & Dwell time constraints
    for i in range(n_trains):
        # Origin arrival == origin departure
        add_row([(d_idx(i, 0), 1.0), (a_idx(i, 0), -1.0)], 0.0, np.inf)
        for s in range(n_blocks):
            # a[i, s+1] - d[i, s] >= run_time
            add_row([(a_idx(i, s + 1), 1.0), (d_idx(i, s), -1.0)], float(run_mat[i, s]), np.inf)
            if s > 0:
                # d[i, s] - a[i, s] >= dwell_time
                add_row([(d_idx(i, s), 1.0), (a_idx(i, s), -1.0)], float(dwell_mat[i, s]), np.inf)

    # 2. Block FIFO & Headway Big-M constraints + No-overtake at non-siding stations
    for (i, j) in pairs:
        for e in range(n_blocks):
            yi = y_idx(i, j, e)
            # If y=1 (i before j): d[j,e] - d[i,e] >= h  => d[j,e] - d[i,e] - M*y >= h - M
            add_row([(d_idx(j, e), 1.0), (d_idx(i, e), -1.0), (yi, -big_m)], headway_s - big_m, np.inf)
            add_row([(a_idx(j, e + 1), 1.0), (a_idx(i, e + 1), -1.0), (yi, -big_m)], headway_s - big_m, np.inf)
            # If y=0 (j before i): d[i,e] - d[j,e] >= h  => d[i,e] - d[j,e] + M*y >= h
            add_row([(d_idx(i, e), 1.0), (d_idx(j, e), -1.0), (yi, big_m)], headway_s, np.inf)
            add_row([(a_idx(i, e + 1), 1.0), (a_idx(j, e + 1), -1.0), (yi, big_m)], headway_s, np.inf)

            # At non-siding stations e > 0, train order CANNOT change from block e-1 to block e!
            if e > 0 and e not in siding_stations:
                add_row([(yi, 1.0), (y_idx(i, j, e - 1), -1.0)], 0.0, 0.0)

    A = np.vstack(rows)
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options={"time_limit": 8.0, "mip_rel_gap": 1e-4},
    )
    if res.x is None:
        raise RuntimeError(f"Rail timetable MILP failed: {res.message}")

    x = res.x
    arr = np.zeros((n_trains, n_stations), dtype=np.float64)
    dep = np.zeros((n_trains, n_stations), dtype=np.float64)
    for i in range(n_trains):
        for s in range(n_stations):
            arr[i, s] = float(x[a_idx(i, s)])
            dep[i, s] = float(x[d_idx(i, s)])
    return arr, dep, str(res.message)


def run_rail_timetable_rescheduling_benchmark(
    primary_breakdown_s: float = 420.0,
) -> Dict[str, Any]:
    """Benchmark FCFS Fixed-Order vs Greedy Express-Priority vs Exact HiGHS MILP Rescheduling."""
    t0 = time.perf_counter()
    trains, n_stations, siding_stations, headway_s, sched_arr, sched_dep = _build_nominal_rail_corridor()
    n_trains = len(trains)
    n_blocks = n_stations - 1

    run_mat = np.array([[tr.run_time_s] * n_blocks for tr in trains], dtype=np.float64)
    dwell_mat = np.array([[tr.dwell_time_s] * n_stations for tr in trains], dtype=np.float64)

    # Primary disruption:
    #   - Leading Local Train 0 suffers severe traction/door fault at Station 1 (+primary_breakdown_s)
    #     AND degraded traction (+55 s/block) on all downstream blocks 1..5!
    #   - Mid-corridor Local Train 2 suffers secondary dwell disruption (+240 s) at Station 3!
    run_mat[0, 1:] += 55.0
    disrupted_dep_lb = {
        (0, 1): float(sched_dep[0, 1] + primary_breakdown_s),
        (2, 3): float(sched_dep[2, 3] + 240.0),
    }

    # 1. Policy A: FCFS Fixed Nominal Order (y_{i,j,e} = 1 for all i < j)
    fcfs_fixed = {(i, j, e): 1 for i in range(n_trains) for j in range(i + 1, n_trains) for e in range(n_blocks)}
    arr_fcfs, dep_fcfs, _ = _solve_rail_milp(
        trains, n_stations, siding_stations, headway_s, sched_arr, sched_dep, run_mat, dwell_mat, disrupted_dep_lb,
        fixed_order=fcfs_fixed,
    )

    # 2. Policy B: Static Greedy Rule (at siding 1, let only E1 overtake crippled L1, keep rest nominal)
    greedy_fixed = dict(fcfs_fixed)
    for e in range(1, n_blocks):
        greedy_fixed[(0, 1, e)] = 0  # Only E1 overtakes L1 at siding 1; L2/E2/etc. stay behind L1
    arr_gr, dep_gr, _ = _solve_rail_milp(
        trains, n_stations, siding_stations, headway_s, sched_arr, sched_dep, run_mat, dwell_mat, disrupted_dep_lb,
        fixed_order=greedy_fixed,
    )

    # 3. Policy C: Exact Global HiGHS MILP Rescheduling (optimizing all siding overtakes jointly!)
    arr_milp, dep_milp, milp_msg = _solve_rail_milp(
        trains, n_stations, siding_stations, headway_s, sched_arr, sched_dep, run_mat, dwell_mat, disrupted_dep_lb,
        fixed_order=None,
    )

    def _summarize(arr: np.ndarray, dep: np.ndarray) -> Dict[str, Any]:
        term_delays = arr[:, -1] - sched_arr[:, -1]
        weighted_term_delay = float(sum(tr.pax_weight * term_delays[i] for i, tr in enumerate(trains)))
        express_mean_delay = float(np.mean([term_delays[i] for i, tr in enumerate(trains) if tr.is_express]))
        local_mean_delay = float(np.mean([term_delays[i] for i, tr in enumerate(trains) if not tr.is_express]))
        # Knock-on delay = terminal delay of all non-primary-fault trains (all except Train 0 & Train 2)
        knockon_s = float(sum(term_delays[i] for i in range(n_trains) if i not in (0, 2)))
        audit = _verify_timetable_physics(
            trains, arr, dep, sched_dep, run_mat, dwell_mat, headway_s, siding_stations
        )
        return {
            "total_pax_weighted_terminal_delay_s": round(weighted_term_delay, 2),
            "total_unweighted_terminal_delay_s": round(float(np.sum(term_delays)), 2),
            "secondary_knockon_delay_s": round(knockon_s, 2),
            "express_mean_delay_s": round(express_mean_delay, 2),
            "local_mean_delay_s": round(local_mean_delay, 2),
            "max_train_delay_s": round(float(np.max(term_delays)), 2),
            "per_train_terminal_delay_s": {trains[i].name: round(float(term_delays[i]), 1) for i in range(n_trains)},
            **audit,
        }

    s_fcfs = _summarize(arr_fcfs, dep_fcfs)
    s_gr = _summarize(arr_gr, dep_gr)
    s_milp = _summarize(arr_milp, dep_milp)

    fcfs_w = max(1e-6, s_fcfs["total_pax_weighted_terminal_delay_s"])
    gr_w = max(1e-6, s_gr["total_pax_weighted_terminal_delay_s"])
    milp_w = s_milp["total_pax_weighted_terminal_delay_s"]
    fcfs_ko = max(1e-6, s_fcfs["secondary_knockon_delay_s"])
    milp_ko = s_milp["secondary_knockon_delay_s"]

    # Export time-space diagram coordinates for visualization (station index 0..6 vs times in minutes)
    def _stringline(arr: np.ndarray, dep: np.ndarray) -> List[Dict[str, Any]]:
        out = []
        for i, tr in enumerate(trains):
            pts_t: List[float] = []
            pts_s: List[float] = []
            for s in range(n_stations):
                pts_t.append(round(float(arr[i, s]) / 60.0, 2))
                pts_s.append(float(s))
                if s < n_stations - 1:
                    pts_t.append(round(float(dep[i, s]) / 60.0, 2))
                    pts_s.append(float(s))
            out.append({"name": tr.name, "is_express": tr.is_express, "time_min": pts_t, "station_idx": pts_s})
        return out

    return {
        "n_trains": n_trains,
        "n_stations": n_stations,
        "siding_stations": list(siding_stations),
        "min_headway_s": headway_s,
        "primary_breakdown_s": float(primary_breakdown_s),
        "solver_status": milp_msg,
        "policies": {
            "fcfs_no_overtake": s_fcfs,
            "greedy_single_overtake": s_gr,
            "exact_highs_milp": s_milp,
        },
        "improvements": {
            "milp_pax_delay_reduction_vs_fcfs_pct": round(100.0 * (fcfs_w - milp_w) / fcfs_w, 2),
            "milp_pax_delay_reduction_vs_greedy_pct": round(100.0 * (gr_w - milp_w) / gr_w, 2),
            "milp_knockon_delay_reduction_vs_fcfs_pct": round(100.0 * (fcfs_ko - milp_ko) / fcfs_ko, 2),
        },
        "stringline_preview": {
            "nominal": _stringline(sched_arr, sched_dep),
            "fcfs_no_overtake": _stringline(arr_fcfs, dep_fcfs),
            "exact_highs_milp": _stringline(arr_milp, dep_milp),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "TrainService",
    "run_rail_timetable_rescheduling_benchmark",
]
