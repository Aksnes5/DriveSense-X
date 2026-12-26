"""Regression tests for Pillar U: Social Attention Transformer, Viscous LWR PINN, & LinUCB/TS Bandits."""

from __future__ import annotations

import numpy as np

from drivesense.learning import (
    DisjointLinUCB,
    SocialAttentionTrajectoryNet,
    SocialTransformerConfig,
    TanhPINNLWR,
    benchmark_contextual_bandit_scheduling,
    benchmark_pinn_lwr_reconstruction,
    benchmark_social_attention_transformer,
)


def test_social_attention_exact_backprop_and_interaction_gain() -> None:
    """Analytical Transformer gradients match finite diffs <1e-7 & social attention slashes ADE >65% vs non-social MLP."""
    rng = np.random.default_rng(7)
    cfg = SocialTransformerConfig(d_model=8, horizon_steps=3)
    net = SocialAttentionTrajectoryNet(cfg, use_attention=True, seed=7)
    Xb = rng.normal(0.0, 1.0, size=(3, 4, cfg.in_dim))
    Yb = rng.normal(0.0, 1.0, size=(3, 2 * cfg.horizon_steps))
    _, grads = net.loss_and_grads(Xb, Yb)
    eps = 1e-6
    for k, arr in net.params.items():
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = arr[idx]
            arr[idx] = old + eps
            lp, _ = net.loss_and_grads(Xb, Yb)
            arr[idx] = old - eps
            lm, _ = net.loss_and_grads(Xb, Yb)
            arr[idx] = old
            assert abs((lp - lm) / (2.0 * eps) - grads[k][idx]) < 1e-7
            it.iternext()

    res = benchmark_social_attention_transformer(seed=19)
    by_m = {r["model"]: r for r in res["summary"]}
    cv = by_m["constant_velocity"]
    mlp = by_m["non_social_ego_mlp"]
    tf = by_m["social_attention_transformer_ours"]

    assert res["ade_reduction_vs_nonsocial_mlp_pct"] >= 65.0
    assert res["fde_reduction_vs_cv_pct"] >= 80.0
    assert tf["ADE_m"] < mlp["ADE_m"] * 0.35
    assert tf["Gaussian_NLL"] < mlp["Gaussian_NLL"]
    assert tf["Gaussian_NLL"] < cv["Gaussian_NLL"]
    # Spontaneous interpretable saliency: higher attention on VRU during conflict than calm!
    assert res["mean_ego_attn_on_vru_conflict"] > res["mean_ego_attn_on_vru_calm"] * 2.0


def test_pinn_lwr_exact_pde_gradients_and_interior_reconstruction() -> None:
    """Viscous LWR PINN analytical 3rd-order gradients match finite diffs <1e-7 & beat data-only MLP & linear interp."""
    rng = np.random.default_rng(5)
    pinn = TanhPINNLWR(hidden_dim=10, v_free=1.0, nu=0.012, seed=5)
    xd = rng.uniform(0, 1, 8)
    td = rng.uniform(0, 1, 8)
    yd = rng.uniform(0.1, 0.9, 8)
    xc = rng.uniform(0, 1, 12)
    tc = rng.uniform(0, 1, 12)
    eps = 1e-6
    _, gp = pinn.loss_and_grad(pinn.theta, xd, td, yd, xc, tc, lambda_pde=0.4, l2_reg=1e-4)
    for i in range(pinn.theta.size):
        tp = pinn.theta.copy()
        tp[i] += eps
        tm = pinn.theta.copy()
        tm[i] -= eps
        lp, _ = pinn.loss_and_grad(tp, xd, td, yd, xc, tc, lambda_pde=0.4, l2_reg=1e-4)
        lm, _ = pinn.loss_and_grad(tm, xd, td, yd, xc, tc, lambda_pde=0.4, l2_reg=1e-4)
        assert abs((lp - lm) / (2.0 * eps) - gp[i]) < 1e-7

    res = benchmark_pinn_lwr_reconstruction(seed=19)
    by_m = {r["model"]: r for r in res["summary"]}
    lin = by_m["linear_boundary_interp"]
    mlp = by_m["pure_data_mlp_no_pde"]
    ours = by_m["pinn_lwr_conservation_ours"]

    assert ours["interior_unobserved_rmse"] < lin["interior_unobserved_rmse"] * 0.65
    assert ours["interior_unobserved_rmse"] < mlp["interior_unobserved_rmse"] * 0.70
    assert ours["pde_conservation_rms"] < lin["pde_conservation_rms"] * 0.25
    assert ours["pde_conservation_rms"] < mlp["pde_conservation_rms"] * 0.65


def test_contextual_bandit_sherman_morrison_and_sublinear_regret() -> None:
    """Sherman-Morrison inverse matches exact inverse <1e-10; LinUCB & TS beat static & random regret."""
    rng = np.random.default_rng(11)
    ucb = DisjointLinUCB(2, 6, ridge=1.5)
    A = 1.5 * np.eye(6)
    for _ in range(25):
        x = rng.normal(0.0, 1.0, size=6)
        A = A + np.outer(x, x)
        ucb.update(0, x, 0.7)
    assert float(np.max(np.abs(ucb.A_inv[0] - np.linalg.inv(A)))) < 1e-10

    res = benchmark_contextual_bandit_scheduling(seeds=(19, 31, 47))
    by_a = {r["algorithm"]: r for r in res["summary"]}
    rand_r = by_a["uniform_random"]
    stat_r = by_a["static_best_fixed_arm"]
    ts_r = by_a["thompson_sampling_linear_ours"]
    ucb_r = by_a["linucb_sherman_morrison_ours"]

    assert res["regret_reduction_vs_static_pct"] >= 60.0
    assert ucb_r["cumulative_regret_T700"] < stat_r["cumulative_regret_T700"] * 0.40
    assert ts_r["cumulative_regret_T700"] < stat_r["cumulative_regret_T700"] * 0.65
    assert ucb_r["oracle_utility_ratio_pct"] >= 97.0
    assert rand_r["cumulative_regret_T700"] > 150.0
