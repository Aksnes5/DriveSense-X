"""Tests for UKF/SIR-PF, 3D multi-view triangulation, ISO 21448 SOTIF falsifier, VT-Micro/EV emissions, AMoD, and 3D scene bench."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from drivesense.cooperation import (
    CTRVUnscentedKalmanFilter,
    MultimodalRoadParticleFilter,
    benchmark_multiview_3d_on_sloped_corridor,
    benchmark_ukf_and_pf_nonlinear_multimodal,
    make_lookat_camera,
    triangulate_point_3d,
)
from drivesense.datasets import generate_multicamera_3d_benchmark_dataset
from drivesense.planning import run_sotif_stl_falsification
from drivesense.smart_transport import (
    EVPowertrainConfig,
    benchmark_amod_fleet_dispatch,
    benchmark_eco_planning_emissions_and_ev,
    evaluate_trajectory_emissions_and_ev,
)
from drivesense.storage import TelemetryStore


def test_ukf_ctrv_and_multimodal_sir_pf():
    res = benchmark_ukf_and_pf_nonlinear_multimodal(seeds=(19, 31))
    ukf_sec = res["ctrv_curved_turn"]
    assert ukf_sec["ctrv_sigma_point_ukf_rmse_m"] < ukf_sec["linear_cv_kf_rmse_m"]
    assert ukf_sec["ukf_rmse_reduction_pct"] > 15.0

    pf_sec = res["occluded_y_fork_multimodal"]
    assert pf_sec["sir_particle_filter_nll"] < pf_sec["unimodal_gaussian_nll"]
    assert (pf_sec["unimodal_gaussian_nll"] - pf_sec["sir_particle_filter_nll"]) > 0.5

    # Unit check on direct UKF predict/update stability
    ukf = CTRVUnscentedKalmanFilter(
        np.array([5.0, 2.0, 8.0, 0.2, 0.25]),
        np.diag([0.5, 0.5, 1.0, 0.1, 0.1]),
    )
    ukf.predict(0.1)
    assert np.all(np.isfinite(ukf.x))
    assert np.all(np.linalg.eigvalsh(ukf.P) > 0.0)

    pf = MultimodalRoadParticleFilter(n_particles=128, seed=7)
    pf.initialize(0.0, 0.0, 6.0, 0.0)
    pf.predict_y_fork(dt=0.2, fork_x_m=10.0)
    assert abs(float(np.sum(pf.weights)) - 1.0) < 1e-6


def test_multiview_3d_triangulation_exact_and_sloped_corridor():
    cams = [
        make_lookat_camera("c0", (-12.0, -10.0, 6.5), (15.0, 0.0, 1.0)),
        make_lookat_camera("c1", (15.0, 12.0, 7.0), (15.0, 0.0, 1.0)),
        make_lookat_camera("c2", (42.0, -9.0, 6.5), (15.0, 0.0, 1.0)),
    ]
    pt_true = np.array([18.4, -1.7, 2.35], dtype=np.float64)
    uvs = [c.project(pt_true)[0] for c in cams]
    tri = triangulate_point_3d(cams, uvs, pixel_sigma_px=0.8)
    assert np.linalg.norm(tri["xyz_m"] - pt_true) < 1e-5
    assert tri["reproj_rmse_px"] < 1e-5
    assert tri["cov_3d"].shape == (3, 3)
    assert np.all(np.linalg.eigvalsh(tri["cov_3d"]) > 0.0)

    bench = benchmark_multiview_3d_on_sloped_corridor(seeds=(19, 31))
    assert bench["monocular_flat_ground_xy_rmse_m"] > 20.0
    assert bench["two_view_triangulation_xy_rmse_m"] < 0.5
    assert bench["three_view_triangulation_3d_rmse_m"] < bench["two_view_triangulation_xy_rmse_m"]
    assert bench["three_view_elevation_z_rmse_m"] < 0.08


def test_sotif_stl_falsifier_and_odd_grid():
    res = run_sotif_stl_falsification(n_lhs_samples=24, n_evo_refine=8, seed=19)
    rows = {r["planner"]: r for r in res["summary"]}
    assert rows["naive_idm"]["falsified"] is True
    assert rows["point_cbf"]["falsified"] is True
    assert rows["conformal_imm_cbf"]["falsified"] is False
    assert rows["conformal_mpc"]["falsified"] is False
    assert rows["conformal_mpc"]["safe_pass_rate_3m"] == 1.0
    assert rows["conformal_mpc"]["worst_stl_rho_3m"] > 1.0
    assert len(res["odd_boundary_grid"]["conformal_mpc_rho_3m"]) == 4


def test_vt_micro_emissions_and_ev_regen_physics():
    # Hard accel vs smooth cruise over same distance
    v_smooth = np.full(100, 10.0)
    a_smooth = np.zeros(100)
    v_stopgo = np.concatenate([np.linspace(10.0, 0.0, 25), np.zeros(10), np.linspace(0.0, 12.0, 30), np.full(35, 12.0)])
    a_stopgo = np.gradient(v_stopgo, 0.2)
    em_smooth = evaluate_trajectory_emissions_and_ev(v_smooth, a_smooth, dt_s=0.2)
    em_stopgo = evaluate_trajectory_emissions_and_ev(v_stopgo, a_stopgo, dt_s=0.2)
    assert em_stopgo["co2_g_per_km"] > em_smooth["co2_g_per_km"]
    assert em_stopgo["ev_regen_wh"] > 5.0

    # Zero-regen EV must consume strictly more net energy on braking profile
    em_noregen = evaluate_trajectory_emissions_and_ev(
        v_stopgo, a_stopgo, dt_s=0.2, ev_cfg=EVPowertrainConfig(regen_efficiency=0.0)
    )
    assert em_noregen["ev_wh_per_km"] > em_stopgo["ev_wh_per_km"]

    bench = benchmark_eco_planning_emissions_and_ev(seed=19)
    rows = {r["planner"]: r for r in bench["rows"]}
    assert 10.0 < rows["naive_idm"]["fuel_l_per_100km"] < 20.0
    assert 120.0 < rows["naive_idm"]["ev_wh_per_km"] < 240.0
    # 12-Step Conformal MPC must beat reactive Conformal-CBF on both CO2 and EV energy
    assert rows["glosa_conformal_mpc"]["co2_g_per_km"] < rows["glosa_conformal_imm_cbf"]["co2_g_per_km"]
    assert rows["glosa_conformal_mpc"]["ev_wh_per_km"] < rows["glosa_conformal_imm_cbf"]["ev_wh_per_km"]
    eco = {r["planner"]: r for r in bench["signalized_eco_rows"]}
    assert eco["glosa_conformal_mpc"]["co2_g_per_km"] < eco["naive_idm"]["co2_g_per_km"]
    assert eco["glosa_conformal_mpc"]["ev_wh_per_km"] < eco["naive_idm"]["ev_wh_per_km"]


def test_amod_ride_pooling_and_rebalancing():
    res = benchmark_amod_fleet_dispatch(seeds=(19, 31))
    rows = {r["strategy"]: r for r in res["summary"]}
    assert rows["pooling_plus_rebalancing"]["service_rate_mean"] > rows["greedy_nearest"]["service_rate_mean"]
    assert rows["pooling_plus_rebalancing"]["mean_wait_s_mean"] < rows["greedy_nearest"]["mean_wait_s_mean"]
    assert rows["pooling_plus_rebalancing"]["vkt_per_served_pax_km_mean"] < rows["greedy_nearest"]["vkt_per_served_pax_km_mean"]


def test_synthetic_3d_multicam_bench_and_telemetry_store(tmp_path: Path):
    out_dir = tmp_path / "scene_3d"
    res = generate_multicamera_3d_benchmark_dataset(out_dir, n_frames=12, seed=11)
    assert res["n_frames"] == 12
    assert res["mean_3d_triangulation_err_m"] < 0.15
    assert Path(res["ego_tracks_jsonl"]).exists()

    # Verify generated tracks.jsonl ingests directly into SQLite TelemetryStore
    with TelemetryStore(tmp_path / "bench.db") as store:
        ing = store.ingest_tracks_jsonl(Path(res["ego_tracks_jsonl"]), run_label="multicam_3d_01")
        assert ing["track_points_inserted"] >= 20
