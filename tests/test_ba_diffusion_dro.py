"""Regression tests for Pillar Z: Schur-Complement SO(3) BA, Guided DDIM Diffusion, & Wasserstein DRO Signal."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    benchmark_schur_bundle_adjustment,
    so3_exp,
    verify_ba_jacobians_and_schur_parity,
)
from drivesense.learning import (
    benchmark_diffusion_trajectory_planner,
    verify_diffusion_score_gradients,
)
from drivesense.smart_transport import (
    SignalDROConfig,
    benchmark_wasserstein_dro_signal,
    solve_saa_signal_lp,
    solve_wasserstein_dro_signal_lp,
)


def test_schur_bundle_adjustment_exact_jacobians_parity_and_subpixel_accuracy() -> None:
    # Lie group SO(3) orthogonality & det=+1 check
    R = so3_exp(np.array([0.23, -0.41, 0.17]))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(R) - 1.0) < 1e-12

    # Analytical Jacobians & Schur-vs-Dense exact parity!
    parity = verify_ba_jacobians_and_schur_parity(seed=19)
    assert parity["max_jacobian_fd_err"] < 1e-6
    assert parity["schur_vs_dense_max_diff_m"] < 1e-10

    res = benchmark_schur_bundle_adjustment(seeds=(19, 31, 47))
    by_m = {r["method"]: r for r in res["summary"]}
    init = by_m["unoptimized_vo_init"]
    l2 = by_m["l2_nonrobust_ba"]
    ours = by_m["schur_huber_ba_ours"]

    # GNC redescending Schur BA achieves sub-pixel accuracy and crushes L2 under 10% outliers!
    assert ours["inlier_reproj_rmse_px"] < 1.25
    assert ours["inlier_reproj_rmse_px"] < l2["inlier_reproj_rmse_px"] * 0.30
    assert ours["map_3d_rmse_m"] < 0.15 < l2["map_3d_rmse_m"]
    assert ours["pose_trans_rmse_m"] < 0.06 < l2["pose_trans_rmse_m"] < init["pose_trans_rmse_m"]
    assert res["map_3d_rmse_reduction_pct"] > 85.0
    assert res["pose_rmse_reduction_pct"] > 90.0


def test_diffusion_guided_ddim_breaks_mode_collapse_with_zero_collisions() -> None:
    # Exact pure-NumPy score-network analytical backprop verification
    grad_err = verify_diffusion_score_gradients(seed=19)
    assert grad_err < 1e-8

    res = benchmark_diffusion_trajectory_planner(seed=19)
    by_p = {r["planner"]: r for r in res["summary"]}
    mse = by_p["unimodal_mse_regression"]
    ddpm = by_p["unconditional_ddpm_40step"]
    ddim = by_p["guided_ddim_10step_ours"]

    # Unimodal MSE suffers total mode-averaging collapse into the truck!
    assert mse["collision_rate_pct"] >= 90.0
    assert mse["both_modes_covered_pct"] == 0.0

    # Unconditional DDPM recovers both bypass modes; Guided DDIM achieves 0% collisions + >2.5x faster!
    assert ddpm["both_modes_covered_pct"] >= 90.0
    assert ddim["collision_rate_pct"] == 0.0
    assert ddim["both_modes_covered_pct"] >= 95.0
    assert ddim["bimodal_minADE_m"] < mse["bimodal_minADE_m"] * 0.25
    assert res["ddim_speedup_vs_ddpm_x"] > 2.2
    assert res["minade_reduction_vs_mse_pct"] > 80.0


def test_wasserstein_dro_signal_beats_saa_and_deterministic_under_shift() -> None:
    # Mathematical sanity: as Wasserstein radius eps -> 0, DRO reduces identically to SAA!
    cfg = SignalDROConfig()
    rng = np.random.default_rng(7)
    train_d = np.clip(rng.normal(cfg.nom_mean_vph, cfg.nom_std_vph, size=(15, 4)), 50.0, cfg.demand_upper_vph)
    g_saa = solve_saa_signal_lp(train_d, cfg)
    g_dro0 = solve_wasserstein_dro_signal_lp(train_d, cfg, eps=0.0)
    assert np.allclose(g_saa, g_dro0, atol=1e-4)
    assert abs(float(np.sum(g_dro0)) - (cfg.cycle_s - cfg.lost_time_s)) < 1e-6

    res = benchmark_wasserstein_dro_signal()
    by_o = {r["optimizer"]: r for r in res["summary"]}
    det = by_o["deterministic_mean_opt"]
    saa = by_o["sample_average_saa"]
    dro = by_o["wasserstein_dro_signal_ours"]

    assert dro["ood_cvar90_overflow"] < saa["ood_cvar90_overflow"] < det["ood_cvar90_overflow"]
    assert dro["ood_spillback_rate_pct"] < saa["ood_spillback_rate_pct"] < det["ood_spillback_rate_pct"]
    assert dro["ood_mean_delay_s"] < saa["ood_mean_delay_s"] < det["ood_mean_delay_s"]
    assert res["ood_cvar90_reduction_vs_det_pct"] > 50.0
    assert res["ood_cvar90_reduction_vs_saa_pct"] > 25.0
