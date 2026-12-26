"""Unit, mathematical invariant, and benchmark tests for Pillars AF, AG & AH.

Covers:
  - Sparse Robust SE(2) Pose-Graph SLAM with GNC Dynamic Covariance Scaling (DCS)
  - Matérn-5/2 Gaussian Process Bayesian Optimization (GP-EI & GP-UCB)
  - Consensus ADMM Distributed Corridor MPC with exact Centralized QP parity
  - Poisson Multi-Bernoulli Mixture (PMBM) RFS Tracker with Murty K-Best & GOSPA
  - Maximum Entropy Inverse Reinforcement Learning (MaxEnt IRL) & zero-shot transfer
  - Urban Road Network Percolation, Brandes Betweenness & MILP Emergency Retrofit
  - 4D Automotive mmWave Radar OS-CFAR Masking Immunity & RANSAC Doppler Ego-Velocity
  - Multi-Obstacle Control Lyapunov-Barrier Function (CLF-CBF-QP) Safe Navigation
  - Deterministic Seed Replay SHA-256 Audit & OpenAPI 3.0.3 Contract Validator
"""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    run_radar_cfar_doppler_benchmark,
    run_robust_dcs_slam_benchmark,
    verify_pose_graph_jacobians,
)
from drivesense.learning import (
    matern52_kernel,
    run_bayesian_opt_autotuner_benchmark,
    run_maxent_irl_driving_benchmark,
    verify_maxent_irl_gradients,
)
from drivesense.smart_transport import (
    run_admm_distributed_mpc_benchmark,
    run_network_resilience_percolation_benchmark,
)
from drivesense.tracking import (
    compute_gospa,
    murty_k_best_assignments,
    run_pmbm_rfs_tracker_benchmark,
)
from drivesense.planning import run_clf_cbf_qp_navigation_benchmark
from drivesense.analytics import run_reproducibility_and_contract_audit


def test_sparse_gnc_dcs_pose_graph_slam_rejects_25pct_false_loops():
    jac = verify_pose_graph_jacobians(seed=13)
    assert jac["jacobian_check_passed"] is True
    assert jac["max_relative_jacobian_err"] < 1e-6

    res = run_robust_dcs_slam_benchmark(n_seeds=4, false_loop_ratio=0.25, seed=42)
    assert res["hessian_sparsity_pct"] >= 90.0
    m = res["methods"]
    assert m["sparse_dcs_robust_slam"]["false_loop_rejection_rate"] >= 0.95
    assert m["sparse_dcs_robust_slam"]["true_loop_retention_rate"] >= 0.90
    assert m["sparse_dcs_robust_slam"]["mean_ate_rmse_m"] < m["odometry_only"]["mean_ate_rmse_m"] * 0.25
    assert m["sparse_dcs_robust_slam"]["mean_ate_rmse_m"] < m["l2_pose_graph_nonrobust"]["mean_ate_rmse_m"] * 0.10


def test_matern52_gp_bayesian_optimization_sample_efficiency():
    # Kernel PSD check
    rng = np.random.default_rng(17)
    X = rng.uniform(0.0, 1.0, size=(20, 4))
    K = matern52_kernel(X, X, np.full(4, 0.35), 1.0)
    eigvals = np.linalg.eigvalsh(K)
    assert float(np.min(eigvals)) >= -1e-10

    res = run_bayesian_opt_autotuner_benchmark(n_seeds=5, budget=34, seed=42)
    opt = res["optimizers"]
    assert res["gp_posterior_95ci_coverage"] >= 0.85
    assert opt["gp_ei"]["mean_simple_regret"] < opt["random_search"]["mean_simple_regret"] * 0.10
    assert opt["gp_ei"]["mean_simple_regret"] < opt["latin_hypercube"]["mean_simple_regret"] * 0.10
    assert opt["gp_ucb"]["mean_simple_regret"] < opt["random_search"]["mean_simple_regret"] * 0.20


def test_admm_distributed_mpc_matches_centralized_global_qp():
    res = run_admm_distributed_mpc_benchmark(n_seeds=4, seed=42)
    c = res["controllers"]
    assert c["admm_distributed_mpc"]["mean_optimality_gap_vs_central_pct"] < 0.05
    assert c["admm_distributed_mpc"]["mean_final_primal_residual"] < 1e-3
    assert c["admm_distributed_mpc"]["mean_total_cost"] < c["myopic_local_mpc"]["mean_total_cost"] * 0.88
    assert c["admm_distributed_mpc"]["mean_peak_cbd_queue"] < c["myopic_local_mpc"]["mean_peak_cbd_queue"]


def test_pmbm_rfs_murty_kbest_and_gospa_metric():
    # Exact Murty K-best ordering check on 3x3 cost matrix
    C = np.array([[1.0, 4.0, 7.0], [2.0, 3.0, 5.0], [6.0, 2.0, 1.0]])
    k_sols = murty_k_best_assignments(C, k_best=6)
    assert len(k_sols) == 6
    costs = [s[0] for s in k_sols]
    assert costs == sorted(costs) and len({s[1] for s in k_sols}) == 6

    # GOSPA metric axioms: identity = 0, symmetry
    a = [np.array([0.0, 0.0]), np.array([5.0, 1.0])]
    b = [np.array([0.3, 0.4]), np.array([5.1, 1.2])]
    assert compute_gospa(a, a)["gospa"] == 0.0
    assert abs(compute_gospa(a, b)["gospa"] - compute_gospa(b, a)["gospa"]) < 1e-12

    res = run_pmbm_rfs_tracker_benchmark(n_seeds=4, n_steps=40, seed=42)
    tr = res["trackers"]
    assert tr["pmbm_murty_rfs"]["mean_gospa"] < tr["gnn_naive"]["mean_gospa"] * 0.25
    assert tr["pmbm_murty_rfs"]["mean_gospa"] < tr["single_hyp_mb"]["mean_gospa"]
    assert tr["pmbm_murty_rfs"]["mean_false_per_frame"] < tr["gnn_naive"]["mean_false_per_frame"] * 0.05


def test_maxent_irl_exact_gradients_and_zero_shot_bridge_transfer():
    g = verify_maxent_irl_gradients(seed=11)
    assert g["grad_check_passed"] is True
    assert g["max_relative_grad_err"] < 1e-6

    res = run_maxent_irl_driving_benchmark(n_demos=220, seed=42)
    assert res["reward_cosine_similarity"] >= 0.90
    assert res["transfer_policy_mean_kl"] < 0.05
    tr = res["unseen_bridge_closure_transfer_eval"]
    assert tr["maxent_irl"]["utility_regret_vs_oracle"] < tr["behavioral_cloning"]["utility_regret_vs_oracle"] * 0.35
    assert tr["maxent_irl"]["utility_regret_vs_oracle"] < tr["shortest_time_gps"]["utility_regret_vs_oracle"]


def test_urban_network_percolation_and_milp_emergency_retrofit():
    res = run_network_resilience_percolation_benchmark(seed=42)
    assert res["brandes_bridges_in_top6"] >= 3
    # Targeted betweenness attack destroys efficiency much faster than random failure at 12%-18%
    p_rand_18 = res["percolation_curves"]["random_failure"][3]["global_efficiency"]
    p_targ_18 = res["percolation_curves"]["targeted_betweenness_attack"][3]["global_efficiency"]
    assert p_targ_18 < p_rand_18

    d = res["disaster_retrofit_comparison"]
    assert d["unretrofitted"]["hospital_connectivity_rate"] == 0.0
    assert d["exact_milp_retrofit"]["hospital_connectivity_rate"] == 1.0
    assert d["exact_milp_retrofit"]["budget_used"] <= d["budget_units"] + 1e-6
    assert d["exact_milp_retrofit"]["mean_emergency_travel_time_min"] < d["random_retrofit"]["mean_emergency_travel_time_min"] * 0.55


def test_radar_os_cfar_masking_immunity_and_ransac_doppler_ego_vel():
    res = run_radar_cfar_doppler_benchmark(n_trials=12, seed=42)
    cf = res["cfar_detection"]
    assert cf["os_cfar"]["masked_vru_recall"] >= 0.90
    assert cf["os_cfar"]["masked_vru_recall"] > cf["ca_cfar"]["masked_vru_recall"] + 0.50
    assert cf["os_cfar"]["empirical_false_alarm_rate"] <= 0.005

    dv = res["doppler_ego_velocity"]
    assert dv["ransac_mean_vel_err_mps"] < 0.08
    assert dv["ransac_mean_vel_err_mps"] < dv["ols_mean_vel_err_mps"] * 0.05
    assert dv["ransac_moving_outlier_rejection_rate"] >= 0.95


def test_clf_cbf_qp_multi_obstacle_forward_invariance():
    res = run_clf_cbf_qp_navigation_benchmark(n_seeds=6, seed=42)
    c = res["controllers"]
    assert c["pure_clf"]["collision_free_rate"] == 0.0
    assert c["clf_cbf_qp"]["collision_free_rate"] == 1.0
    assert c["clf_cbf_qp"]["goal_reach_rate"] == 1.0
    assert c["clf_cbf_qp"]["safe_success_rate"] == 1.0
    assert c["clf_cbf_qp"]["mean_min_clearance_m"] > 0.0
    assert c["clf_cbf_qp"]["safe_success_rate"] > c["apf_potential"]["safe_success_rate"]


def test_reproducibility_bit_exact_determinism_and_openapi_contract():
    res = run_reproducibility_and_contract_audit()
    assert res["overall_production_gate_passed"] is True
    assert res["determinism_audit"]["all_bit_exact_deterministic"] is True
    assert res["determinism_audit"]["all_finite_numeric_clean"] is True
    assert res["openapi_contract_audit"]["contract_clean"] is True
    assert res["openapi_contract_audit"]["duplicate_routes"] == []
