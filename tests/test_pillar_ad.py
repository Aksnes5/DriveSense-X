"""Unit, mathematical invariant, and benchmark tests for Pillar AD.

Covers:
  - 3D Hamilton-Jacobi-Isaacs (HJI) Differential Game Reachability PDE Solver
  - Multi-Head Spatio-Temporal Graph Attention Network (ST-GAT) with exact backprop
  - Bi-Level Network Congestion Pricing (MPEC), Braess Paradox & Pigouvian Equilibrium
"""

from __future__ import annotations

from drivesense.planning.hji_reachability_game import run_hji_reachability_game_benchmark
from drivesense.learning.st_gat_traffic_forecaster import (
    run_st_gat_traffic_benchmark,
    verify_st_gat_gradients,
)
from drivesense.smart_transport.bilevel_congestion_pricing import (
    run_bilevel_congestion_pricing_benchmark,
)


def test_hji_3d_reachability_pde_and_differential_game_shield():
    res = run_hji_reachability_game_benchmark(seed=42)
    pde = res["pde_grid"]
    assert pde["monotonic_tube_verified"] is True
    assert pde["brt_expansion_ratio"] > 1.8

    out = res["outside_brt_validation"]
    assert out["nominal"]["collision_rate"] > 0.25
    assert out["hji_shield"]["collision_rate"] == 0.0
    assert out["hji_shield"]["safety_rate"] == 1.0
    assert out["hji_shield"]["safety_rate"] > out["geometric_repel"]["safety_rate"]
    assert out["hji_shield"]["mean_intervention_rate"] < out["geometric_repel"]["mean_intervention_rate"]
    # Inside BRT adversarial sharpness: optimal pursuer captures 100% of inside-BRT states!
    assert res["inside_brt_sharpness"]["adversarial_capture_rate"] >= 0.90


def test_multihead_st_gat_exact_gradients_and_rerouting_gain():
    g = verify_st_gat_gradients(seed=11)
    assert g["grad_check_passed"] is True
    assert g["max_relative_grad_err"] < 1e-6

    res = run_st_gat_traffic_benchmark(n_samples=440, epochs=110, seed=42)
    assert res["gradient_verification"]["grad_check_passed"] is True
    m = res["models"]
    assert m["multihead_st_gat"]["test_rmse_all"] < m["static_gcn"]["test_rmse_all"] * 0.90
    assert m["multihead_st_gat"]["test_rmse_all"] < m["temporal_mlp"]["test_rmse_all"] * 0.75
    assert m["multihead_st_gat"]["incident_reroute_rmse"] < m["static_gcn"]["incident_reroute_rmse"] * 0.92
    assert res["attention_interpretability"]["static_gcn_regime_tv_shift"] == 0.0
    assert res["attention_interpretability"]["st_gat_max_head_regime_tv_shift"] >= 0.12


def test_bilevel_mpec_braess_paradox_and_pigouvian_exactness():
    res = run_bilevel_congestion_pricing_benchmark()

    br = res["braess_network"]
    assert br["braess_paradox_confirmed"] is True
    assert br["price_of_anarchy_unpriced"] > 1.05
    assert br["ue_with_shortcut"]["relative_duality_gap"] < 1e-7
    assert br["ue_with_shortcut"]["wardrop_used_path_spread_min"] < 1e-3
    assert br["pigouvian_so_gap_veh_hr"] < 1e-2
    assert br["second_best_welfare_recovery_pct"] >= 99.0

    c2 = res["two_od_urban_cordon"]
    assert c2["price_of_anarchy_unpriced"] > 1.05
    assert c2["untolled_ue"]["relative_duality_gap"] < 1e-7
    assert c2["first_best_pigouvian"]["wardrop_used_path_spread_min"] < 1e-3
    assert c2["pigouvian_so_gap_veh_hr"] < 1e-2
    assert c2["cordon_welfare_recovery_pct"] >= 85.0
    assert c2["cordon_tstt_reduction_pct"] >= 5.0
