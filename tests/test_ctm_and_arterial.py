"""Tests for Godunov CTM PDE, Gaspari-Cohn Localized EnKF assimilation & Robertson arterial coordination."""

from __future__ import annotations

import numpy as np
import pytest

from drivesense.smart_transport.arterial_network import (
    ArterialNetworkConfig,
    benchmark_arterial_coordination,
    simulate_arterial_coordination,
)
from drivesense.smart_transport.ctm_network import (
    CTMConfig,
    CTMEnsembleKalmanAssimilator,
    benchmark_ctm_enkf_incident_assimilation,
    ctm_cell_speeds_mps,
    ctm_corridor_travel_time_s,
    ctm_step,
)


def test_ctm_cfl_condition_rejected_when_violated():
    with pytest.raises(ValueError, match="CFL"):
        # dx=50m, v_f=25 m/s, dt=5.0s -> v_f*dt/dx = 2.5 > 1.0
        CTMConfig(num_cells=10, cell_length_m=50.0, dt_s=5.0, free_flow_speed_mps=25.0)


def test_ctm_discrete_godunov_mass_conservation_exact():
    cfg = CTMConfig(num_cells=16, cell_length_m=100.0, dt_s=4.0, free_flow_speed_mps=22.5)
    assert cfg.cfl_number <= 1.0
    k_vpm = np.linspace(0.015, 0.095, cfg.num_cells)
    init_veh = float(np.sum(k_vpm) * cfg.cell_length_m)

    # Closed boundaries: zero upstream inflow and zero downstream exit capacity
    for _ in range(120):
        k_vpm, _ = ctm_step(k_vpm, cfg, inflow_vps=0.0, outflow_cap_vps=0.0)
        assert np.all(k_vpm >= -1e-12)
        assert np.all(k_vpm <= cfg.k_jam_vpm + 1e-12)

    final_veh = float(np.sum(k_vpm) * cfg.cell_length_m)
    assert abs(final_veh - init_veh) < 1e-11


def test_ctm_bottleneck_creates_backward_shockwave_and_slows_travel_time():
    cfg = CTMConfig(num_cells=12, cell_length_m=100.0, dt_s=4.0, free_flow_speed_mps=22.5)
    k_vpm = np.full(cfg.num_cells, 0.025, dtype=np.float64)
    tt_free = ctm_corridor_travel_time_s(k_vpm, cfg)

    cap_scale = np.ones(cfg.num_cells, dtype=np.float64)
    cap_scale[9] = 0.25  # severe downstream incident
    for _ in range(45):
        k_vpm, _ = ctm_step(k_vpm, cfg, inflow_vps=0.50, cell_capacity_scale=cap_scale)

    # Queue must propagate upstream of cell 9 (cells 6..8 denser than downstream cell 11)
    assert float(np.mean(k_vpm[6:9])) * 1000.0 > float(k_vpm[11]) * 1000.0 + 25.0
    speeds = ctm_cell_speeds_mps(k_vpm, cfg)
    assert float(speeds[8]) < float(speeds[11])
    assert ctm_corridor_travel_time_s(k_vpm, cfg) > tt_free * 1.5


def test_ctm_enkf_incident_assimilation_dominates_open_loop_and_biased_ego():
    res = benchmark_ctm_enkf_incident_assimilation(seeds=(19, 31))
    by_mode = {r["mode"]: r for r in res["summary"]}
    open_loop = by_mode["open_loop_ctm"]
    ego_biased = by_mode["ego_only_biased_enkf"]
    coop_v2i = by_mode["cooperative_v2i_enkf"]

    # Cooperative V2I EnKF dramatically cuts all-cell, unobserved-cell, and travel-time errors
    assert coop_v2i["corridor_density_rmse_vpkm_mean"] < open_loop["corridor_density_rmse_vpkm_mean"] * 0.45
    assert coop_v2i["corridor_density_rmse_vpkm_mean"] < ego_biased["corridor_density_rmse_vpkm_mean"] * 0.65
    assert coop_v2i["unobserved_cells_rmse_vpkm_mean"] < open_loop["unobserved_cells_rmse_vpkm_mean"] * 0.50
    assert coop_v2i["travel_time_mae_s_mean"] < open_loop["travel_time_mae_s_mean"] * 0.30
    assert coop_v2i["travel_time_mae_s_mean"] < ego_biased["travel_time_mae_s_mean"] * 0.35


def test_ctm_enkf_covariance_localization_keeps_densities_physical():
    cfg = CTMConfig(num_cells=12, cell_length_m=100.0, dt_s=4.0, free_flow_speed_mps=22.5)
    enkf = CTMEnsembleKalmanAssimilator(cfg, ensemble_size=24, localization_radius_cells=3.5, seed=7)
    enkf.predict(inflow_vps=0.45)
    obs = np.array([0.045, 0.090, 0.030])
    est = enkf.assimilate(observed_cells=[2, 6, 10], observed_density_vpm=obs, obs_std_vpm=0.005)
    assert est.shape == (cfg.num_cells,)
    assert np.all(est >= 0.0) and np.all(est <= cfg.k_jam_vpm)


def test_arterial_coordination_reduces_delay_and_stops_under_robertson_dispersion():
    cfg = ArterialNetworkConfig(num_intersections=4, duration_s=480.0, seed=19)
    r_uncoord = simulate_arterial_coordination("uncoordinated_fixed", cfg=cfg)["metrics"]
    r_mp = simulate_arterial_coordination("distributed_max_pressure", cfg=cfg)["metrics"]
    r_v2i = simulate_arterial_coordination("v2i_platoon_max_pressure", cfg=cfg)["metrics"]
    r_gw = simulate_arterial_coordination("green_wave_coordinated", cfg=cfg)["metrics"]

    assert r_v2i["mean_main_delay_s"] < r_mp["mean_main_delay_s"]
    assert r_v2i["stops_per_arterial_veh"] < r_mp["stops_per_arterial_veh"]
    assert r_gw["mean_arterial_travel_time_s"] < r_uncoord["mean_arterial_travel_time_s"]
    assert r_gw["stops_per_arterial_veh"] < r_uncoord["stops_per_arterial_veh"] * 0.55

    bench = benchmark_arterial_coordination(seeds=(19, 31))
    assert len(bench["summary"]) == 4
    assert "green_wave_coordinated" in bench["representative_runs"]
