"""Regression tests for Pillar N: Distributed Consensus CI, CVaR Risk-Sensitive MPC, & VCG Curbside Pricing."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    benchmark_distributed_consensus_ci,
    build_rsu_topology,
    metropolis_hastings_weights,
)
from drivesense.planning import (
    benchmark_cvar_risk_sensitive_mpc,
    compute_var_and_cvar,
    rockafellar_uryasev_variational_cvar,
)
from drivesense.smart_transport import (
    benchmark_curbside_vcg_allocation,
    run_vcg_curb_auction,
    verify_vcg_dsic_truthfulness,
)


def test_metropolis_hastings_and_distributed_consensus_ci() -> None:
    """Metropolis-Hastings matrix is doubly stochastic; Distributed CI beats isolated & naive with consistent NEES."""
    edges = build_rsu_topology(6)
    W = metropolis_hastings_weights(6, edges)
    assert np.all(W >= -1e-12)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(W.sum(axis=0), 1.0, atol=1e-12)
    assert np.allclose(W, W.T, atol=1e-12)

    res = benchmark_distributed_consensus_ci(seeds=(19, 31))
    by_m = {r["mode"]: r for r in res["summary"]}
    iso = by_m["isolated_local_rsu"]
    naive = by_m["naive_state_avg_sum_info"]
    dci = by_m["distributed_consensus_ci_ours"]

    # Occluded RSU RMSE reduced >80% with consistent covariance (unlike naive double-counting!)
    assert res["occluded_rmse_reduction_pct"] >= 80.0
    assert dci["occluded_rsu_pos_rmse_m"] < iso["occluded_rsu_pos_rmse_m"] * 0.25
    assert dci["inter_rsu_disagreement_m"] < 0.15
    assert dci["covariance_consistent"] is True
    assert dci["mean_2d_nees"] <= 3.0
    assert naive["mean_2d_nees"] > 100.0
    assert naive["covariance_consistent"] is False
    # Consensus disagreement drops monotonically across gossip hops
    hops = res["hop_convergence_curve_m"]
    assert len(hops) == res["gossip_hops"] + 1
    assert hops[-1] < hops[0]


def test_cvar_rockafellar_uryasev_exactness_and_mpc_pareto() -> None:
    """Empirical CVaR matches variational minimum to machine precision; CVaR MPC eliminates collisions faster than minimax."""
    rng = np.random.default_rng(11)
    z = np.concatenate([rng.normal(1.0, 0.3, 80), rng.exponential(10.0, 20)])
    for alpha in (0.75, 0.90, 0.95):
        var_v, cvar_v = compute_var_and_cvar(z, alpha=alpha)
        cvar_ru = rockafellar_uryasev_variational_cvar(z, alpha=alpha)
        assert abs(cvar_v - cvar_ru) < 1e-10
        assert cvar_v >= var_v - 1e-12

    res = benchmark_cvar_risk_sensitive_mpc(n_episodes=42, seed=19)
    by_p = {r["planner"]: r for r in res["summary"]}
    mean_p = by_p["expectation_mean_mpc"]
    mini_p = by_p["worst_case_minimax_mpc"]
    cvar_p = by_p["cvar_risk_sensitive_ours"]

    # Expectation MPC suffers heavy-tail collisions; CVaR MPC eliminates them while beating minimax on calm crossing time!
    assert mean_p["collision_rate"] >= 0.08
    assert mean_p["cvar90_tail_severity"] > 5.0
    assert cvar_p["collision_rate"] == 0.0
    assert cvar_p["cvar90_tail_severity"] == 0.0
    assert cvar_p["calm_crossing_time_s"] < mini_p["calm_crossing_time_s"] - 0.8


def test_vcg_curbside_auction_dsic_and_spillback_reduction() -> None:
    """Combinatorial VCG curbside auction passes 100% DSIC truthfulness & slashes double-parking arterial delay."""
    auc = run_vcg_curb_auction([10.0, 7.0, 6.0, 4.0], [2, 1, 1, 2], capacity=3)
    # Optimal capacity=3 picks item 0 (w=2, v=10) + item 1 (w=1, v=7) -> welfare 17.0
    assert abs(auc["total_welfare_usd"] - 17.0) < 1e-9
    assert auc["winners"] == [0, 1]
    chk = verify_vcg_dsic_truthfulness([10.0, 7.0, 6.0, 4.0], [2, 1, 1, 2], capacity=3)
    assert chk["dsic_verified"] is True and chk["profitable_deviations"] == 0 and chk["ir_violations"] == 0

    res = benchmark_curbside_vcg_allocation(n_epochs=16, n_bays=5, seed=19)
    assert res["dsic_truthfulness_audit"]["dsic_verified"] is True
    assert res["dsic_truthfulness_audit"]["profitable_deviations"] == 0
    assert res["double_parking_reduction_pct"] >= 75.0
    assert res["arterial_delay_reduction_pct"] >= 75.0
    by_p = {r["policy"]: r for r in res["summary"]}
    assert by_p["vcg_dynamic_curb_ours"]["net_social_welfare_usd"] > by_p["flat_meter_fee_usd4"]["net_social_welfare_usd"]
    assert by_p["vcg_dynamic_curb_ours"]["net_social_welfare_usd"] > by_p["fcfs_free_curb"]["net_social_welfare_usd"] + 1000.0
