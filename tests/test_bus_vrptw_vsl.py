"""Regression tests for Pillar V: Daganzo Bus Bunching, Urban CVRPTW Logistics, and SPECIALIST VSL."""

from __future__ import annotations

from drivesense.smart_transport import (
    benchmark_bus_bunching_control,
    benchmark_vrptw_logistics,
    benchmark_vsl_shockwave_control,
    generate_urban_cvrptw_instance,
    solve_sa_inter_route_opt,
    verify_cvrptw_solution,
)


def test_daganzo_bus_bunching_eliminates_bunching_and_beats_schedule() -> None:
    res = benchmark_bus_bunching_control()
    by_c = {r["controller"]: r for r in res["summary"]}
    unc = by_c["uncontrolled_bus_loop"]
    sched = by_c["schedule_slack_holding"]
    ours = by_c["daganzo_coop_headway_ours"]

    # Uncontrolled loop must exhibit genuine Newell-Potts bus bunching instability
    assert unc["headway_cv_mean"] > 1.0
    assert unc["bunching_events_mean"] > 200.0
    # Daganzo-Pilachowski cooperative headway control must crush CV, eliminate bunching,
    # beat static schedule wait time, AND maintain higher commercial speed with less holding!
    assert ours["headway_cv_mean"] < 0.15
    assert ours["bunching_events_mean"] <= 2.0
    assert ours["mean_pax_wait_s_mean"] < sched["mean_pax_wait_s_mean"] < unc["mean_pax_wait_s_mean"]
    assert ours["commercial_speed_kmh_mean"] >= sched["commercial_speed_kmh_mean"]
    assert res["pax_wait_reduction_pct"] > 70.0
    assert res["headway_cv_reduction_pct"] > 90.0


def test_cvrptw_logistics_exact_feasibility_and_multi_neighborhood_gain() -> None:
    # First check independent verifier catches tampered infeasible solutions
    inst = generate_urban_cvrptw_instance(seed=17)
    routes = solve_sa_inter_route_opt(inst, seed=17)
    v_ok = verify_cvrptw_solution(inst, routes)
    assert v_ok["feasible"] is True
    assert v_ok["exact_coverage"] is True

    # Dropping one customer must fail exact coverage
    tampered = [list(r) for r in routes]
    tampered[0] = tampered[0][:-1]
    assert verify_cvrptw_solution(inst, tampered)["feasible"] is False

    # Full 5-seed benchmark: SA + inter-route optimization strictly beats Greedy & Solomon I1
    res = benchmark_vrptw_logistics()
    by_s = {r["solver"]: r for r in res["summary"]}
    g = by_s["greedy_nearest_feasible"]
    s = by_s["solomon_i1_insertion"]
    o = by_s["sa_inter_route_opt_ours"]

    assert g["feasible_rate"] == 1.0
    assert s["feasible_rate"] == 1.0
    assert o["feasible_rate"] == 1.0
    assert o["total_distance_km_mean"] < s["total_distance_km_mean"] < g["total_distance_km_mean"]
    assert o["n_vehicles_mean"] <= s["n_vehicles_mean"] < g["n_vehicles_mean"]
    assert res["distance_reduction_vs_greedy_pct"] > 20.0
    assert res["distance_reduction_vs_solomon_pct"] > 15.0


def test_specialist_vsl_suppresses_shockwave_and_cuts_tts_and_crash_risk() -> None:
    res = benchmark_vsl_shockwave_control()
    by_c = {r["controller"]: r for r in res["summary"]}
    no_vsl = by_c["no_vsl_uncontrolled"]
    react = by_c["reactive_local_vsl"]
    ours = by_c["specialist_mpc_vsl_ours"]

    # Coordinated SPECIALIST + MTFC-VSL must strictly improve TTS, crash surrogate, jam duration,
    # max spatial speed cliff, AND post-incident recovery speed!
    assert ours["tts_veh_h_mean"] < no_vsl["tts_veh_h_mean"]
    assert ours["crash_surrogate_mean"] < react["crash_surrogate_mean"] < no_vsl["crash_surrogate_mean"]
    assert ours["jam_cell_minutes_mean"] < no_vsl["jam_cell_minutes_mean"] * 0.65
    assert ours["max_speed_drop_kmh_mean"] < no_vsl["max_speed_drop_kmh_mean"]
    assert ours["post_incident_speed_kmh_mean"] > no_vsl["post_incident_speed_kmh_mean"]
    assert res["crash_risk_reduction_pct"] > 50.0
    assert res["tts_reduction_pct"] > 3.0
