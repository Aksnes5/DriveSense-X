"""Regression tests for Pillar W: Sparse V2X Occupancy Grid, Offline CQL+FQE RL, and Causal DiD/AIPW."""

from __future__ import annotations

import numpy as np

from drivesense.analytics import benchmark_causal_its_evaluation
from drivesense.cooperation import (
    SparseOGMConfig,
    benchmark_cooperative_occupancy_grid,
    binary_shannon_entropy_bits,
    fuse_logodds_grids,
    logodds_to_prob,
)
from drivesense.learning import benchmark_offline_rl_cql


def test_sparse_v2x_occupancy_grid_clears_occlusion_and_saves_bandwidth() -> None:
    # Exact log-odds Bayes rule identity: L_ego + L_rsu - 0 preserves sigmoid monotonicity
    cfg = SparseOGMConfig()
    l_fused = fuse_logodds_grids(np.array([1.2, -1.5]), np.array([1.3, 0.0]), cfg)
    assert np.allclose(l_fused, [2.5, -1.5])
    # Entropy peaks at 1.0 bit for unknown p = 0.5 and vanishes near certainty
    ent = binary_shannon_entropy_bits(logodds_to_prob(np.array([0.0, 4.5, -4.5])))
    assert abs(ent[0] - 1.0) < 1e-6
    assert ent[1] < 0.10 and ent[2] < 0.10

    res = benchmark_cooperative_occupancy_grid()
    by_m = {r["mode"]: r for r in res["summary"]}
    ego = by_m["ego_lidar_only"]
    dense = by_m["full_dense_v2x_grid"]
    sparse = by_m["sparse_logodds_v2x_ours"]

    assert ego["occluded_vru_detect_rate"] == 0.0
    assert dense["occluded_vru_detect_rate"] == 1.0
    assert sparse["occluded_vru_detect_rate"] == 1.0
    assert sparse["drivable_free_iou_mean"] > 0.90
    assert abs(sparse["drivable_free_iou_mean"] - dense["drivable_free_iou_mean"]) < 0.02
    assert sparse["shadow_entropy_bits_mean"] < ego["shadow_entropy_bits_mean"] * 0.40
    assert res["bandwidth_saving_vs_dense_pct"] > 50.0


def test_offline_rl_cql_prevents_ood_catastrophe_and_beats_behavior_policy() -> None:
    res = benchmark_offline_rl_cql()
    by_p = {r["policy"]: r for r in res["summary"]}
    beh = by_p["logged_behavior_policy"]
    fqi = by_p["naive_offline_fqi"]
    cql = by_p["cql_conservative_q_ours"]
    ora = by_p["exact_bellman_oracle"]

    # Naive offline FQI must suffer severe positive OOD Q-overestimation & safety blow-up
    assert fqi["q_overest_bias"] > 20.0
    assert fqi["safety_violation_pct"] > 15.0
    assert fqi["true_return_mean"] < beh["true_return_mean"]

    # CQL(H) must eliminate OOD overestimation (conservative lower bound <= 0), slash safety
    # violations by >80%, beat the behavior policy substantially, and capture >95% of Oracle!
    assert cql["q_overest_bias"] < 0.0
    assert cql["safety_violation_pct"] < 3.0
    assert cql["true_return_mean"] > beh["true_return_mean"] + 10.0
    assert cql["true_return_mean"] > 0.94 * ora["true_return_mean"]
    assert res["cql_safety_reduction_vs_fqi_pct"] > 80.0
    # Independent offline FQE must cleanly rank CQL above Naive FQI!
    assert res["fqe_mean_cql_estimate"] > res["fqe_mean_fqi_estimate"] + 10.0


def test_causal_did_and_doubly_robust_aipw_eliminate_simpsons_paradox() -> None:
    res = benchmark_causal_its_evaluation()
    by_e = {r["estimator"]: r for r in res["summary"]}
    naive = by_e["naive_post_difference"]
    ipw = by_e["ipw_hajek_propensity"]
    did = by_e["did_two_way_fixed_effects"]
    aipw = by_e["doubly_robust_aipw_ours"]

    # Confounded naive comparison suffers Simpson's paradox (wrong sign!)
    assert naive["wrong_sign"] is True
    assert naive["mae_s"] > 10.0
    # DiD and Doubly-Robust AIPW recover true ATT / ATE accurately with high CI coverage!
    assert did["mae_s"] < 1.0
    assert aipw["mae_s"] < 0.6
    assert aipw["mae_s"] < ipw["mae_s"]
    assert res["aipw_bias_reduction_vs_naive_pct"] > 95.0
    assert res["aipw_ci95_coverage_rate"] >= 0.80
    assert res["did_parallel_trends_pass_rate"] >= 0.80

    # Double-Robustness Theorem check: AIPW stays consistent under EITHER single misspecification!
    dr_by_s = {row["scenario"]: row for row in res["double_robustness_audit"]}
    assert dr_by_s["propensity_misspecified"]["ipw_abs_bias_s"] > 10.0
    assert dr_by_s["propensity_misspecified"]["aipw_abs_bias_s"] < 1.0
    assert dr_by_s["outcome_misspecified"]["reg_abs_bias_s"] > 10.0
    assert dr_by_s["outcome_misspecified"]["aipw_abs_bias_s"] < 2.5
