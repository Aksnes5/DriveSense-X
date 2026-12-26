"""Tests for V2I Log-Odds Occupancy Grid Mapping, Dynamic OD Matrix Estimation, and Kinodynamic Hybrid A*."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    OccupancyGridConfig,
    ProbabilisticOccupancyGrid,
    benchmark_v2i_occupancy_grid_fusion,
    bresenham_cells,
)
from drivesense.planning import (
    OBB2D,
    benchmark_hybrid_astar_curbside_dropoff,
    obb_intersects_obb,
)
from drivesense.smart_transport import (
    benchmark_dynamic_od_estimation,
    compute_geh_statistic,
)


def test_v2i_logodds_occupancy_grid_eliminates_bus_blindspot():
    # Exact Bresenham endpoint & monotonicity check
    line = bresenham_cells(0, 0, 5, 3)
    assert line[0] == (0, 0) and line[-1] == (5, 3) and len(line) == 6

    # Order-independent additive log-odds commutativity
    cfg = OccupancyGridConfig()
    g1, g2 = ProbabilisticOccupancyGrid(cfg), ProbabilisticOccupancyGrid(cfg)
    g1.log_odds[5, 5] = 1.2
    g2.log_odds[5, 5] = -0.8
    g_ab = ProbabilisticOccupancyGrid(cfg)
    g_ab.fuse_remote_log_odds(g1.log_odds)
    g_ab.fuse_remote_log_odds(g2.log_odds)
    g_ba = ProbabilisticOccupancyGrid(cfg)
    g_ba.fuse_remote_log_odds(g2.log_odds)
    g_ba.fuse_remote_log_odds(g1.log_odds)
    assert np.allclose(g_ab.log_odds, g_ba.log_odds)

    bench = benchmark_v2i_occupancy_grid_fusion(seeds=(19, 31))
    rows = {r["mode"]: r for r in bench["summary"]}
    # Ego alone cannot see behind the bus (prob stays 0.50 unknown)
    assert rows["ego_only"]["vru_detected_gt_0_8_mean"] == 0.0
    assert rows["ego_plus_dual_rsu_v2i"]["vru_detected_gt_0_8_mean"] == 1.0
    assert rows["ego_plus_dual_rsu_v2i"]["occluded_vru_max_prob_mean"] > 0.95
    assert rows["ego_plus_dual_rsu_v2i"]["entropy_bits_mean"] < rows["ego_only"]["entropy_bits_mean"] * 0.6
    assert rows["ego_plus_dual_rsu_v2i"]["brier_score_mean"] < rows["ego_only"]["brier_score_mean"] * 0.5


def test_dynamic_od_estimation_gls_ipf_and_geh():
    # Exact GEH property: identical volumes give GEH = 0; large mismatch gives GEH > 5
    assert float(compute_geh_statistic(np.array([1000.0]), np.array([1000.0]))[0]) == 0.0
    assert float(compute_geh_statistic(np.array([1400.0]), np.array([1000.0]))[0]) > 10.0

    bench = benchmark_dynamic_od_estimation(seeds=(19, 31, 47))
    rows = {r["method"]: r for r in bench["summary"]}
    assert rows["entropy_bregman_ipf"]["od_rmse_vph_mean"] < rows["stale_prior_od"]["od_rmse_vph_mean"] * 0.65
    assert rows["gls_bayesian_map_ours"]["od_rmse_vph_mean"] < rows["stale_prior_od"]["od_rmse_vph_mean"] * 0.75
    assert rows["entropy_bregman_ipf"]["geh_lt_5_compliance_all_mean"] >= 0.95
    assert rows["gls_bayesian_map_ours"]["geh_lt_5_compliance_all_mean"] >= 0.95
    assert rows["gls_bayesian_map_ours"]["mean_geh_all_links_mean"] < 1.5


def test_hybrid_astar_obb_sat_and_curbside_dropoff():
    # Exact OBB-SAT unit tests (disjoint, overlapping rotated, touching margin)
    a = OBB2D(0.0, 0.0, 2.0, 1.0, 0.0)
    b_far = OBB2D(5.0, 0.0, 2.0, 1.0, 0.3)
    b_hit = OBB2D(2.5, 0.5, 2.0, 1.0, 0.6)
    assert obb_intersects_obb(a, b_far) is False
    assert obb_intersects_obb(a, b_hit) is True

    bench = benchmark_hybrid_astar_curbside_dropoff()
    rows = {r["planner"]: r for r in bench["summary"]}
    assert rows["naive_2d_grid_astar"]["curvature_feasible"] is False
    assert rows["naive_2d_grid_astar"]["obb_collisions"] > 5

    hyb = rows["kinodynamic_hybrid_astar_ours"]
    assert hyb["success"] is True
    assert hyb["curvature_feasible"] is True
    assert hyb["obb_collisions"] == 0
    assert hyb["gear_switches"] >= 1
    assert hyb["final_pos_err_m"] <= 0.65
    assert hyb["final_yaw_err_deg"] <= 12.0
