"""Tests for 2nd-Order ARZ PDE, CACC String Stability, 3-Lane MOBIL, Wardrop UE/SO, Submodular RSU & V2I TSP."""

from __future__ import annotations

import numpy as np
import pytest

from drivesense.smart_transport import (
    ARZConfig,
    arz_equilibrium_speed,
    arz_step,
    benchmark_arz_vs_ctm_hysteresis,
    benchmark_cacc_string_stability,
    benchmark_multilane_mobil_bottleneck,
    benchmark_transit_signal_priority,
    benchmark_wardrop_network_assignment,
    build_braess_network,
    optimize_rsu_placement_submodular,
)


def test_arz_cfl_enforcement_mass_conservation_and_nonequilibrium_hysteresis():
    with pytest.raises(ValueError, match="CFL"):
        ARZConfig(num_cells=12, cell_length_m=30.0, dt_s=3.0, v_free_mps=22.0)

    res = benchmark_arz_vs_ctm_hysteresis()
    assert res["ring_mass_conservation_err_veh"] < 1e-11
    assert res["peak_density_arz_vpkm"] > 90.0
    assert res["arz_nonequilibrium_flow_rmse_vph"] > 100.0
    assert res["arz_hysteresis_loop_area"] > 2000.0

    # Verify non-negativity and upper bound on density and velocity under strong perturbation
    cfg = ARZConfig(num_cells=16, cell_length_m=50.0, dt_s=1.0)
    rho = np.linspace(0.01, 0.14, cfg.num_cells)
    v = arz_equilibrium_speed(rho, cfg)
    for _ in range(30):
        rho, v = arz_step(rho, v, cfg, inflow_rho_vpm=0.05, inflow_v_mps=15.0)
        assert np.all(rho >= 0.0) and np.all(rho <= cfg.rho_jam_vpm + 1e-9)
        assert np.all(v >= 0.0) and np.all(v <= cfg.v_free_mps + 1e-9)


def test_cacc_string_stability_and_multilane_mobil_bottleneck():
    cs = benchmark_cacc_string_stability(n_vehicles=12)
    by_c = {r["controller"]: r for r in cs["summary"]}
    hdv = by_c["human_idm_delayed"]
    acc = by_c["radar_acc_only"]
    cacc = by_c["v2v_cacc_feedforward"]

    assert hdv["string_stable"] is False
    assert hdv["tail_l2_gain"] > 2.0
    assert acc["tail_l2_gain"] > 1.0
    assert cacc["string_stable"] is True
    assert cacc["tail_l2_gain"] < 1.0
    assert cacc["platoon_capacity_vph"] > hdv["platoon_capacity_vph"] * 1.5

    mb = benchmark_multilane_mobil_bottleneck(cav_penetrations=(0.0, 0.8), seeds=(19, 31), duration_s=140.0)
    r0, r80 = mb["rows"][0], mb["rows"][1]
    assert r80["throughput_vph_mean"] > r0["throughput_vph_mean"]
    assert r80["mean_speed_kmh_mean"] > r0["mean_speed_kmh_mean"] + 8.0


def test_wardrop_braess_paradox_and_pigouvian_tolling_matches_system_optimum():
    # Exact Braess Paradox check
    b_no = build_braess_network(include_shortcut=False).solve_frank_wolfe(mode="user_equilibrium")
    b_yes = build_braess_network(include_shortcut=True).solve_frank_wolfe(mode="user_equilibrium")
    assert b_no["mean_travel_time_min"] == pytest.approx(65.01, abs=0.5)
    assert b_yes["mean_travel_time_min"] == pytest.approx(80.03, abs=0.5)
    assert b_yes["mean_travel_time_min"] > b_no["mean_travel_time_min"] + 12.0

    # 12-node Urban Grid: Price of Anarchy > 1 and Pigouvian Tolled UE equals System Optimum!
    wa = benchmark_wardrop_network_assignment()
    ug = wa["urban_grid_12node"]
    assert ug["price_of_anarchy"] > 1.04
    ue_tstt = ug["user_equilibrium"]["total_system_travel_time_veh_min"]
    so_tstt = ug["system_optimum"]["total_system_travel_time_veh_min"]
    tolled_tstt = ug["tolled_user_equilibrium"]["total_system_travel_time_veh_min"]
    assert so_tstt < ue_tstt
    assert abs(tolled_tstt - so_tstt) / so_tstt < 0.005
    assert ug["pigouvian_toll_tstt_saving_pct"] > 4.0


def test_submodular_rsu_placement_diminishing_returns_and_dominance():
    res = optimize_rsu_placement_submodular(budget_k=5, seed=19)
    gains = [pt["marginal_gain"] for pt in res["greedy_curve"]]
    # Strict submodular diminishing returns along greedy trajectory
    for i in range(1, len(gains)):
        assert gains[i] <= gains[i - 1] + 1e-6

    assert res["online_optimality_ratio_lower_bound"] >= res["theoretical_nwf_bound"]
    by_pol = {b["policy"]: b["coverage_pct"] for b in res["baselines"]}
    assert by_pol["submodular_greedy_ours"] > by_pol["top_k_individual_naive"]
    assert by_pol["submodular_greedy_ours"] > by_pol["random_mean_25"] + 15.0
    assert by_pol["submodular_greedy_ours"] > by_pol["spatial_uniform"] + 20.0


def test_multimodal_transit_signal_priority_cuts_person_and_bus_delay():
    res = benchmark_transit_signal_priority(seeds=(19, 31, 47))
    by_c = {r["controller"]: r for r in res["summary"]}
    ft = by_c["fixed_time"]
    mp = by_c["vehicle_max_pressure"]
    tsp = by_c["conditional_v2i_tsp"]

    assert mp["mean_car_delay_s_mean"] < ft["mean_car_delay_s_mean"]
    assert tsp["mean_bus_delay_s_mean"] < mp["mean_bus_delay_s_mean"] * 0.55
    assert tsp["mean_person_delay_s_mean"] < mp["mean_person_delay_s_mean"] * 0.85
    assert tsp["mean_person_delay_s_mean"] < ft["mean_person_delay_s_mean"] * 0.60
    assert tsp["max_cross_queue_veh_mean"] < 18.0
