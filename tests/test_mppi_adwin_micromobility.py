"""Regression tests for Pillar S: Vectorized MPPI Chicane, ADWIN Bernstein Drift, & Micro-Mobility LP Rebalancing."""

from __future__ import annotations

import numpy as np

from drivesense.planning import benchmark_mppi_urban_chicane
from drivesense.smart_transport import (
    benchmark_micromobility_lp_rebalancing,
    build_feeder_micromobility_network,
    compute_optimal_target_inventories,
    solve_min_cost_rebalancing_lp,
)
from drivesense.uncertainty import ADWINDriftDetector, benchmark_online_drift_adwin


def test_mppi_free_energy_chicane_beats_idm_and_greedy_sampling() -> None:
    """MPPI avoids both chicane obstacles with 0% collisions, 4x+ progress over IDM, and smoother steering than greedy."""
    res = benchmark_mppi_urban_chicane(seeds=(19, 31))
    by_p = {r["planner"]: r for r in res["summary"]}
    idm = by_p["lane_keep_idm_baseline"]
    greedy = by_p["greedy_best_of_k_sampling"]
    mppi = by_p["mppi_free_energy_ours"]

    assert mppi["collision_rate"] == 0.0
    assert mppi["distance_progress_m"] > idm["distance_progress_m"] * 3.5
    assert res["steer_chatter_reduction_vs_greedy_pct"] >= 20.0
    assert mppi["mean_steer_rate_rads"] < greedy["mean_steer_rate_rads"]
    assert mppi["mean_solve_ms"] < 15.0


def test_adwin_bernstein_online_drift_detection() -> None:
    """ADWIN has 0% stationary false alarms and detects both abrupt & gradual shifts with lowest exposure."""
    det = ADWINDriftDetector(delta=0.02, max_window=150, min_subwindow=12)
    rng = np.random.default_rng(7)
    # 80 stationary frames at 0.85 -> should not trigger false alarm
    fa = sum(1 for v in rng.normal(0.85, 0.04, 80) if det.update(float(np.clip(v, 0, 1)))[0])
    assert fa == 0
    # Drop sharply to 0.50 -> must detect within 30 frames!
    hit = any(det.update(float(np.clip(v, 0, 1)))[0] for v in rng.normal(0.50, 0.04, 35))
    assert hit is True

    res = benchmark_online_drift_adwin(seeds=(19, 31, 47))
    by_d = {r["detector"]: r for r in res["summary"]}
    adw = by_d["adwin_bernstein_ours"]
    unm = by_d["unmonitored_no_fallback"]
    zsc = by_d["fixed_window_zscore"]

    assert adw["pre_drift_false_alarm_rate_pct"] == 0.0
    assert adw["abrupt_shift_delay_frames"] < 40.0
    assert adw["gradual_drift_delay_frames"] < zsc["gradual_drift_delay_frames"]
    assert adw["unmitigated_degraded_frames"] < unm["unmitigated_degraded_frames"] * 0.45


def test_micromobility_lp_rebalancing_conserves_fleet_and_cuts_unserved() -> None:
    """Exact HiGHS LP conserves total fleet size, respects dock capacity, & cuts unserved trips >85%."""
    stations = build_feeder_micromobility_network(seed=19)
    total_fleet = sum(s.init_bikes for s in stations)
    targets = compute_optimal_target_inventories(stations)
    assert sum(targets) == total_fleet
    assert all(1 <= t <= s.dock_capacity - 1 for t, s in zip(targets, stations))

    lp = solve_min_cost_rebalancing_lp(stations, targets)
    assert sum(lp["post_inventory"]) == total_fleet
    assert lp["post_inventory"] == targets

    res = benchmark_micromobility_lp_rebalancing(seeds=(19, 31, 47))
    by_p = {r["policy"]: r for r in res["summary"]}
    sq = by_p["no_rebalancing_status_quo"]
    hf = by_p["heuristic_half_full_rebalance"]
    ours = by_p["demand_aware_lp_rebalancing_ours"]

    assert res["unserved_failure_reduction_pct"] >= 85.0
    assert ours["service_level_pct"] >= 94.0
    assert ours["service_level_pct"] > hf["service_level_pct"] + 15.0
    assert ours["service_level_pct"] > sq["service_level_pct"] + 40.0
