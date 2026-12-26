"""First/Last-Mile Shared Micro-Mobility Station Inventory Optimization & Exact LP Rebalancing.

Models a 12-station urban transit-feeder bike/e-scooter sharing system under strong asymmetric
morning commuter demand (6 residential origin stations -> 6 metro/CBD destination hubs):
  - **Stochastic Inventory Target Optimization**: Computes per-station morning target inventory
    ``s_i*`` balancing expected stockout risk (empty dock when rider arrives) against dock-overflow
    risk (full station when rider returns) given asymmetric Poisson arrival & return rates!
  - **Exact Linear Programming Minimum-Cost Transportation Rebalancing** (``scipy.optimize.linprog``,
    HiGHS simplex): Computes the globally minimum-distance earth-mover transfer matrix ``X_{ij}``
    moving surplus vehicles from overnight CBD docks back to residential feeder stations!

Compares ``no_rebalancing_status_quo`` vs ``heuristic_half_full_rebalance`` vs
``demand_aware_lp_rebalancing_ours`` across 120-minute morning commute simulations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class MicroMobilityStation:
    station_id: int
    zone: str  # "residential" | "cbd_metro"
    x_km: float
    y_km: float
    dock_capacity: int
    init_bikes: int
    # Expected morning 2-hour departures (pickups) and returns (dropoffs)
    lambda_pickup: float
    lambda_return: float


def build_feeder_micromobility_network(*, seed: int = 19) -> list[MicroMobilityStation]:
    """Build 12-station residential-to-CBD-metro micro-mobility network with strong overnight imbalance."""
    rng = np.random.default_rng(int(seed))
    stations: list[MicroMobilityStation] = []
    # 6 Residential feeder stations (depleted overnight: only 3-6 bikes left, heavy morning pickups!)
    res_xy = [(0.5, 0.8), (0.9, 2.4), (1.4, 4.1), (2.2, 0.6), (2.6, 4.4), (1.1, 1.6)]
    for i, (x, y) in enumerate(res_xy):
        cap = 26
        stations.append(MicroMobilityStation(
            station_id=i, zone="residential", x_km=x, y_km=y, dock_capacity=cap,
            init_bikes=int(rng.integers(3, 7)),
            lambda_pickup=round(float(rng.uniform(22.0, 30.0)), 1),
            lambda_return=round(float(rng.uniform(4.0, 8.0)), 1),
        ))
    # 6 CBD / Metro Hub stations (jammed overnight: 20-24 bikes left, heavy morning returns -> overflows!)
    cbd_xy = [(4.2, 2.0), (4.8, 2.6), (5.1, 1.8), (4.5, 3.1), (5.5, 2.4), (4.9, 1.3)]
    for j, (x, y) in enumerate(cbd_xy):
        cap = 26
        stations.append(MicroMobilityStation(
            station_id=6 + j, zone="cbd_metro", x_km=x, y_km=y, dock_capacity=cap,
            init_bikes=int(rng.integers(20, 25)),
            lambda_pickup=round(float(rng.uniform(5.0, 9.0)), 1),
            lambda_return=round(float(rng.uniform(21.0, 29.0)), 1),
        ))
    return stations


def compute_optimal_target_inventories(stations: list[MicroMobilityStation]) -> list[int]:
    """Compute demand-aware target inventory ``s_i*`` minimizing expected stockouts + overflows under fixed fleet size."""
    total_fleet = sum(s.init_bikes for s in stations)
    # Expected net morning outflow = lambda_pickup - lambda_return;
    # Residential stations need high starting stock (~22-24), CBD hubs need empty docks (~2-4) to absorb returns!
    raw_targets = []
    for s in stations:
        # Ideal unconstrained midpoint that equalizes end-of-window stockout & overflow margins:
        # s_ideal + (return - pickup) in [0, cap] -> s_ideal = 0.5 * cap + 0.62 * (pickup - return)
        ideal = 0.5 * s.dock_capacity + 0.62 * (s.lambda_pickup - s.lambda_return)
        raw_targets.append(float(np.clip(ideal, 1.0, s.dock_capacity - 1.0)))

    # Project onto exact fleet conservation sum(targets) == total_fleet while respecting [1, cap-1]
    targets = [int(round(t)) for t in raw_targets]
    diff = total_fleet - sum(targets)
    order = np.argsort([s.lambda_pickup - s.lambda_return for s in stations])[::-1].tolist()
    while diff > 0:
        for i in order:
            if diff == 0:
                break
            if targets[i] < stations[i].dock_capacity - 1:
                targets[i] += 1
                diff -= 1
    while diff < 0:
        for i in reversed(order):
            if diff == 0:
                break
            if targets[i] > 1:
                targets[i] -= 1
                diff += 1
    return targets


def solve_min_cost_rebalancing_lp(
    stations: list[MicroMobilityStation],
    target_bikes: list[int],
) -> dict[str, Any]:
    """Solve exact Linear Programming min-cost transportation flow ``X_{ij}`` moving bikes from surplus to deficit."""
    surplus_idx = [i for i, s in enumerate(stations) if s.init_bikes > target_bikes[i]]
    deficit_idx = [i for i, s in enumerate(stations) if s.init_bikes < target_bikes[i]]
    if not surplus_idx or not deficit_idx:
        return {"bikes_moved": 0, "total_bike_km": 0.0, "post_inventory": [s.init_bikes for s in stations]}

    sup = [stations[i].init_bikes - target_bikes[i] for i in surplus_idx]
    dem = [target_bikes[j] - stations[j].init_bikes for j in deficit_idx]
    nS, nD = len(surplus_idx), len(deficit_idx)

    # Cost vector: Manhattan road distance (1.28x Euclidean) between station i and station j
    c = np.zeros(nS * nD, dtype=np.float64)
    for a, si in enumerate(surplus_idx):
        for b, dj in enumerate(deficit_idx):
            dist_km = 1.28 * math.hypot(stations[si].x_km - stations[dj].x_km, stations[si].y_km - stations[dj].y_km)
            c[a * nD + b] = dist_km

    # Equality constraints: row sums = supply, col sums = demand (balanced since total fleet conserved!)
    A_eq = np.zeros((nS + nD, nS * nD), dtype=np.float64)
    b_eq = np.zeros(nS + nD, dtype=np.float64)
    for a in range(nS):
        A_eq[a, a * nD : (a + 1) * nD] = 1.0
        b_eq[a] = float(sup[a])
    for b in range(nD):
        for a in range(nS):
            A_eq[nS + b, a * nD + b] = 1.0
        b_eq[nS + b] = float(dem[b])

    # Drop one redundant conservation equation for clean full-rank HiGHS solve
    res = linprog(c, A_eq=A_eq[:-1], b_eq=b_eq[:-1], bounds=(0.0, None), method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Rebalancing LP failed: {res.message}")

    post_inv = [s.init_bikes for s in stations]
    for a, si in enumerate(surplus_idx):
        for b, dj in enumerate(deficit_idx):
            mv = float(res.x[a * nD + b])
            post_inv[si] -= int(round(mv))
            post_inv[dj] += int(round(mv))

    return {
        "bikes_moved": int(sum(sup)),
        "total_bike_km": round(float(res.fun), 2),
        "post_inventory": post_inv,
    }


def _simulate_morning_commute(
    stations: list[MicroMobilityStation],
    start_inv: list[int],
    *,
    seed: int = 19,
) -> dict[str, float]:
    """Discrete-event Poisson arrival/return simulation measuring stockouts & dock-overflow failures."""
    rng = np.random.default_rng(int(seed))
    inv = list(start_inv)
    total_pickups_req = 0
    stockout_fails = 0
    total_returns_req = 0
    overflow_fails = 0

    # Generate discrete minute-by-minute Poisson pickup & return events over 120-min rush hour
    for _minute in range(120):
        for i, s in enumerate(stations):
            n_pick = int(rng.poisson(s.lambda_pickup / 120.0))
            n_ret = int(rng.poisson(s.lambda_return / 120.0))
            total_pickups_req += n_pick
            total_returns_req += n_ret
            for _ in range(n_pick):
                if inv[i] > 0:
                    inv[i] -= 1
                else:
                    stockout_fails += 1
            for _ in range(n_ret):
                if inv[i] < s.dock_capacity:
                    inv[i] += 1
                else:
                    overflow_fails += 1

    tot_req = max(1, total_pickups_req + total_returns_req)
    tot_fail = stockout_fails + overflow_fails
    return {
        "total_events": float(tot_req),
        "stockout_fails": float(stockout_fails),
        "overflow_fails": float(overflow_fails),
        "unserved_rate": tot_fail / tot_req,
        "service_level": 1.0 - (tot_fail / tot_req),
    }


def benchmark_micromobility_lp_rebalancing(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Compare No Rebalancing vs Naive 50%-Fill Heuristic vs Demand-Aware Exact LP Rebalancing."""
    t0 = time.perf_counter()
    policies = ("no_rebalancing_status_quo", "heuristic_half_full_rebalance", "demand_aware_lp_rebalancing_ours")
    summary = []

    for pol in policies:
        unserved, stockouts, overflows, moved_list, bike_kms = [], [], [], [], []
        for sd in seeds:
            stations = build_feeder_micromobility_network(seed=sd)
            total_fleet = sum(s.init_bikes for s in stations)
            if pol == "no_rebalancing_status_quo":
                inv0 = [s.init_bikes for s in stations]
                moved, bkm = 0, 0.0
            elif pol == "heuristic_half_full_rebalance":
                # Naive uniform equalization (equal bikes at every station ignoring directional morning commute!)
                base = total_fleet // len(stations)
                tgt = [base] * len(stations)
                for idx in range(total_fleet - sum(tgt)):
                    tgt[idx] += 1
                lp = solve_min_cost_rebalancing_lp(stations, tgt)
                inv0, moved, bkm = lp["post_inventory"], lp["bikes_moved"], lp["total_bike_km"]
            else:
                tgt = compute_optimal_target_inventories(stations)
                lp = solve_min_cost_rebalancing_lp(stations, tgt)
                inv0, moved, bkm = lp["post_inventory"], lp["bikes_moved"], lp["total_bike_km"]

            sim = _simulate_morning_commute(stations, inv0, seed=sd + 500)
            unserved.append(sim["unserved_rate"])
            stockouts.append(sim["stockout_fails"])
            overflows.append(sim["overflow_fails"])
            moved_list.append(moved)
            bike_kms.append(bkm)

        summary.append({
            "policy": pol,
            "service_level_pct": round(100.0 * (1.0 - float(np.mean(unserved))), 2),
            "unserved_rate_pct": round(100.0 * float(np.mean(unserved)), 2),
            "mean_stockout_fails": round(float(np.mean(stockouts)), 1),
            "mean_overflow_fails": round(float(np.mean(overflows)), 1),
            "bikes_rebalanced": round(float(np.mean(moved_list)), 1),
            "lp_transport_bike_km": round(float(np.mean(bike_kms)), 1),
        })

    by_p = {r["policy"]: r for r in summary}
    sq = by_p["no_rebalancing_status_quo"]["unserved_rate_pct"]
    ours = by_p["demand_aware_lp_rebalancing_ours"]["unserved_rate_pct"]
    return {
        "protocol": "drivesense-micromobility-lp-rebalancing-v1",
        "n_stations": 12,
        "unserved_failure_reduction_pct": round(100.0 * (1.0 - ours / max(sq, 1e-6)), 1),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "summary": summary,
    }
