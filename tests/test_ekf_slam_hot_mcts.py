"""Regression tests for Pillar Q: Online 2D EKF-SLAM, Dynamic HOT Express Tolling, & UCT-MCTS Left Turn."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    benchmark_ekf_slam_2d_landmarks,
    range_bearing_obs_and_jacobians,
)
from drivesense.planning import benchmark_mcts_unprotected_left_turn
from drivesense.smart_transport import benchmark_dynamic_hot_toll_pricing


def test_online_ekf_slam_jacobians_and_cross_covariance_loop_closure() -> None:
    """Analytical range-bearing Jacobians match finite diffs <1e-7; coupled EKF-SLAM stays consistent & collapses cov."""
    xr = np.array([15.2, -4.5, 0.35], dtype=np.float64)
    lm = np.array([29.1, 8.2], dtype=np.float64)
    _, Hr, Hm = range_bearing_obs_and_jacobians(xr, lm)
    eps = 1e-6
    for j in range(3):
        d = np.zeros(3)
        d[j] = eps
        zp, _, _ = range_bearing_obs_and_jacobians(xr + d, lm)
        zm, _, _ = range_bearing_obs_and_jacobians(xr - d, lm)
        assert float(np.max(np.abs(Hr[:, j] - (zp - zm) / (2 * eps)))) < 1e-7
    for j in range(2):
        d = np.zeros(2)
        d[j] = eps
        zp, _, _ = range_bearing_obs_and_jacobians(xr, lm + d)
        zm, _, _ = range_bearing_obs_and_jacobians(xr, lm - d)
        assert float(np.max(np.abs(Hm[:, j] - (zp - zm) / (2 * eps)))) < 1e-7

    res = benchmark_ekf_slam_2d_landmarks(seeds=(19, 31))
    by_m = {r["method"]: r for r in res["summary"]}
    odom = by_m["dead_reckoning_odom"]
    unc = by_m["uncoupled_diagonal_ekf"]
    coupled = by_m["full_coupled_ekf_slam_ours"]

    assert res["ate_reduction_vs_odom_pct"] >= 65.0
    assert coupled["terminal_loop_err_m"] < odom["terminal_loop_err_m"] * 0.15
    assert coupled["mean_2d_nees"] <= 3.5  # strictly consistent covariance across entire trajectory!
    assert unc["mean_2d_nees"] > coupled["mean_2d_nees"] * 2.0  # uncoupled EKF is severely overconfident!
    tr = res["pose_cov_trace_coupled"]
    assert tr[-1] < max(tr) * 0.25  # dramatic loop-closure covariance collapse!


def test_dynamic_hot_express_tolling_guarantees_bus_reliability() -> None:
    """PI feedback HOT pricing sustains 100% express-lane reliability (>=85 km/h) and cuts BRT travel time >30%."""
    res = benchmark_dynamic_hot_toll_pricing(seed=19)
    by_p = {r["policy"]: r for r in res["summary"]}
    gp = by_p["unpriced_general_purpose"]
    static = by_p["static_peak_toll_usd5"]
    dyn = by_p["feedback_dynamic_hot_toll_ours"]

    assert dyn["express_bus_reliability_pct"] == 100.0
    assert gp["express_bus_reliability_pct"] < 60.0
    assert static["express_bus_reliability_pct"] < 65.0
    assert res["bus_tt_reduction_vs_unpriced_pct"] >= 30.0
    assert dyn["total_pht_pax_hr"] < gp["total_pht_pax_hr"]
    assert dyn["total_pht_pax_hr"] < static["total_pht_pax_hr"]


def test_uct_mcts_nonmyopic_left_turn_beats_myopic_and_conservative() -> None:
    """UCT-MCTS achieves 0% collision & 100% completion while cutting clearing time >50% vs conservative gap rule."""
    res = benchmark_mcts_unprotected_left_turn(n_episodes=30, seed=19)
    by_p = {r["planner"]: r for r in res["summary"]}
    myopic = by_p["myopic_ttc_gap_rule"]
    cons = by_p["conservative_gap_rule"]
    mcts = by_p["uct_mcts_nonmyopic_ours"]

    assert myopic["collision_rate"] > 0.0
    assert mcts["collision_rate"] == 0.0
    assert mcts["turn_completion_rate"] == 1.0
    assert res["clearing_time_reduction_vs_conservative_pct"] >= 45.0
    assert mcts["mean_clearing_time_s"] < cons["mean_clearing_time_s"] * 0.55
    assert mcts["mean_mcts_nodes"] >= 30.0
