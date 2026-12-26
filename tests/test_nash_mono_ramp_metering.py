"""Regression tests for Pillar P: Game-Theoretic Nash Merging, Monocular IPM Covariance, & ALINEA/HERO Ramp Metering."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    MonoCameraModel,
    benchmark_monocular_bev_depth_uncertainty,
    ipm_pixel_to_bev_and_jacobian,
    project_ground_to_pixel,
)
from drivesense.planning import benchmark_nash_ibr_highway_merge
from drivesense.smart_transport import benchmark_alinea_hero_ramp_metering


def test_nash_ibr_merge_game_achieves_zero_regret_and_beats_cv_mpc() -> None:
    """Coupled IBR Nash finds exact pure Nash equilibria with lower joint social cost than CV MPC & Stackelberg."""
    res = benchmark_nash_ibr_highway_merge(seed=19)
    by_p = {r["planner"]: r for r in res["summary"]}
    cv = by_p["non_interactive_cv_mpc"]
    st = by_p["stackelberg_leader_game"]
    nash = by_p["nash_ibr_coupled_game_ours"]

    assert res["social_cost_reduction_vs_cv_pct"] >= 15.0
    assert nash["collision_rate"] == 0.0
    assert nash["exact_nash_rate"] == 1.0
    assert nash["mean_nash_regret"] == 0.0
    assert nash["mean_joint_social_cost"] < cv["mean_joint_social_cost"]
    assert nash["mean_joint_social_cost"] < st["mean_joint_social_cost"]
    assert st["mean_ego_cost"] < cv["mean_ego_cost"]


def test_monocular_ipm_jacobian_and_rsu_heteroscedastic_fusion() -> None:
    """Exact pinhole IPM round-trips to 1e-12, analytical Jacobian matches finite diffs, & RSU slashes far-field RMSE."""
    cam = MonoCameraModel("ego", focal_px=920.0, height_m=1.45, pitch_rad=0.05)
    u0, v0 = project_ground_to_pixel(-2.2, 28.0, cam)
    p0, J, _ = ipm_pixel_to_bev_and_jacobian(u0, v0, cam)
    assert float(np.linalg.norm(p0 - np.array([-2.2, 28.0]))) < 1e-11

    eps_px, eps_th = 1e-4, 1e-6
    pu_p, _, _ = ipm_pixel_to_bev_and_jacobian(u0 + eps_px, v0, cam)
    pu_m, _, _ = ipm_pixel_to_bev_and_jacobian(u0 - eps_px, v0, cam)
    pv_p, _, _ = ipm_pixel_to_bev_and_jacobian(u0, v0 + eps_px, cam)
    pv_m, _, _ = ipm_pixel_to_bev_and_jacobian(u0, v0 - eps_px, cam)
    cam_p = MonoCameraModel("ego", focal_px=920.0, height_m=1.45, pitch_rad=0.05 + eps_th)
    cam_m = MonoCameraModel("ego", focal_px=920.0, height_m=1.45, pitch_rad=0.05 - eps_th)
    pt_p, _, _ = ipm_pixel_to_bev_and_jacobian(u0, v0, cam_p)
    pt_m, _, _ = ipm_pixel_to_bev_and_jacobian(u0, v0, cam_m)
    J_fd = np.column_stack([(pu_p - pu_m) / (2 * eps_px), (pv_p - pv_m) / (2 * eps_px), (pt_p - pt_m) / (2 * eps_th)])
    assert float(np.max(np.abs(J - J_fd))) < 1e-5

    res = benchmark_monocular_bev_depth_uncertainty(n_trials_per_range=80, seed=19)
    by_m = {r["method"]: r for r in res["summary"]}
    iso = by_m["ego_monocular_const_iso_cov"]
    het = by_m["ego_monocular_jacobian_het_cov"]
    fus = by_m["ego_plus_rsu_het_fusion_ours"]

    assert res["far_field_62m_rmse_reduction_pct"] >= 80.0
    assert iso["empirical_95pct_coverage"] < 0.75  # constant isotropic cov severely undercovers far targets
    assert 0.88 <= het["empirical_95pct_coverage"] <= 0.99
    assert 0.88 <= fus["empirical_95pct_coverage"] <= 0.99
    assert fus["bev_rmse_m"] < het["bev_rmse_m"] * 0.20


def test_alinea_and_hero_coordinated_freeway_ramp_metering() -> None:
    """HERO prevents bottleneck capacity-drop breakdown & cuts TTS >30% over No Metering & Local ALINEA."""
    res = benchmark_alinea_hero_ramp_metering()
    by_p = {r["policy"]: r for r in res["summary"]}
    nom = by_p["no_ramp_metering"]
    ali = by_p["local_alinea_metering"]
    hero = by_p["hero_coordinated_metering_ours"]

    assert ali["total_tts_veh_hr"] < nom["total_tts_veh_hr"]
    assert hero["total_tts_veh_hr"] < ali["total_tts_veh_hr"] * 0.72
    assert hero["bottleneck_breakdown_min"] == 0.0
    assert hero["queue_override_events"] == 0
    assert nom["bottleneck_breakdown_min"] >= 20.0
    assert hero["total_exited_vehicles"] > nom["total_exited_vehicles"] + 200.0
