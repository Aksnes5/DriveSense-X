"""Tests for Online ACI/AgACI Conformal Shift, Quantitative STL Verifier, 2D Bicycle NMPC & Intersection Game."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from drivesense.analytics import run_multi_tracker_corridor_comparison
from drivesense.planning import (
    Always,
    And,
    BicycleNMPCConfig,
    DynamicObstacle2D,
    Eventually,
    Implies,
    KinematicBicycleNMPC,
    Or,
    Predicate,
    Until,
    benchmark_bicycle_nmpc_2d_avoidance,
    benchmark_cbf_glosa_planning,
    benchmark_unsignalized_intersection_game,
    verify_planner_traces_stl,
    verify_tracks_jsonl_stl,
)
from drivesense.uncertainty import (
    ACIConfig,
    AdaptiveConformalCalibrator,
    AggregatedAdaptiveConformal,
    benchmark_nonstationary_conformal_shift,
)


def test_online_aci_and_agaci_recover_coverage_under_distribution_shift():
    # Synthetic abrupt scale jump: scores jump 3x after step 40 -> ACI must inflate q_t and restore ~90% coverage
    rng = np.random.default_rng(7)
    aci = AdaptiveConformalCalibrator(ACIConfig(target_coverage=0.90, gamma=0.08, window_size=35))
    agaci = AggregatedAdaptiveConformal(target_coverage=0.90, window_size=35)
    seed_s = rng.exponential(1.0, size=35)
    aci.reset(seed_s)
    agaci.reset(seed_s)

    cov_aci, cov_ag = [], []
    for t in range(180):
        scale = 1.0 if t < 40 else (3.2 if t < 120 else 1.0)
        s = float(rng.exponential(scale))
        cov_aci.append(aci.update(s)["covered"])
        cov_ag.append(agaci.update(s)["covered"])
    assert 0.82 <= float(np.mean(cov_aci)) <= 0.96
    assert 0.83 <= float(np.mean(cov_ag)) <= 0.96

    # Real 4-regime IMM non-stationary road shift benchmark
    res = benchmark_nonstationary_conformal_shift(seeds=(19, 31))
    by_m = {r["method"]: r for r in res["summary"]}
    static_m = by_m["static_split_conformal"]
    aci_m = by_m["online_aci"]
    ag_m = by_m["online_agaci"]

    assert static_m["shock_regimes_coverage_mean"] < 0.55
    assert aci_m["shock_regimes_coverage_mean"] >= 0.84
    assert ag_m["shock_regimes_coverage_mean"] >= 0.84
    assert abs(ag_m["overall_coverage_mean"] - 0.90) <= 0.03
    assert ag_m["mean_pinball_loss_mean"] < static_m["mean_pinball_loss_mean"] * 0.55


def test_stl_quantitative_semantics_and_planner_tracks_verification(tmp_path: Path):
    # Exact analytical verification of Always, Eventually, Implies, Until
    sigs = {
        "x": np.array([1.0, 2.0, -0.5, 3.0, 4.0]),
        "y": np.array([-1.0, -0.2, 0.4, 1.5, 2.0]),
    }
    p_x = Predicate("x >= 0", lambda s: s["x"])
    p_y = Predicate("y >= 0", lambda s: s["y"])

    # Always[0, T](x >= 0) -> min is -0.5 at t=2*0.5 = 1.0s
    ev_g = Always(p_x, 0.0, None).evaluate(sigs, dt_s=0.5)
    assert ev_g["satisfied"] is False
    assert ev_g["robustness_t0"] == pytest.approx(-0.5)
    assert ev_g["worst_time_s"] == pytest.approx(1.0)

    # Eventually[0, 1.5](y >= 0) -> max over indices 0..3 is 1.5
    ev_f = Eventually(p_y, 0.0, 1.5).evaluate(sigs, dt_s=0.5)
    assert ev_f["satisfied"] is True and ev_f["robustness_t0"] == pytest.approx(1.5)

    # Until: (x >= 0) U[0, 2.0] (y >= 0) -> at tau=2, y=0.4 but x=-0.5; at tau=1, y=-0.2 -> max min is -0.2
    ev_u = Until(p_x, p_y, 0.0, 2.0).evaluate(sigs, dt_s=0.5)
    assert ev_u["satisfied"] is False and ev_u["robustness_t0"] == pytest.approx(-0.2)

    # Implies: Always(x < 0 => Eventually[0, 0.5](x >= 3.0)) is TRUE (at t=2, x=-0.5; at t=3, x=3.0)
    f_resp = Always(Implies(~p_x, Eventually(Predicate("x>=3", lambda s: s["x"] - 3.0), 0.0, 0.5)))
    assert f_resp.evaluate(sigs, dt_s=0.5)["satisfied"] is True

    # Verify across real CBF/GLOSA traces
    cbf = benchmark_cbf_glosa_planning(seeds=(19,))
    stl_res = verify_planner_traces_stl(cbf["representative_traces"])
    by_p = {r["planner"]: r for r in stl_res["rows"]}
    assert by_p["naive_idm"]["all_safety_passed"] is False
    assert by_p["glosa_conformal_imm_cbf"]["all_safety_passed"] is True
    assert (
        by_p["glosa_conformal_imm_cbf"]["details"]["phi_2_vru_near_miss_free"]["robustness_t0"]
        > by_p["glosa_point_cbf"]["details"]["phi_2_vru_near_miss_free"]["robustness_t0"]
    )

    # Verify directly on real DriveSense-X tracks.jsonl
    jsonl = tmp_path / "corridor.tracks.jsonl"
    run_multi_tracker_corridor_comparison(n_frames=30, fps=5.0, seed=19, export_tracks_jsonl=jsonl)
    tr_stl = verify_tracks_jsonl_stl(jsonl)
    assert tr_stl["n_frames"] == 30
    assert "phi_vru_clearance_3m" in tr_stl["specs"]


def test_bicycle_nmpc_2d_overtake_and_unsignalized_intersection_game():
    # Single-step NMPC swerves around centered obstacle cleanly
    nmpc = KinematicBicycleNMPC(BicycleNMPCConfig(horizon=12, dt_s=0.2))
    obs = [DynamicObstacle2D(1, x0=18.0, y0=0.0, vx=0.0, vy=0.0, rx_m=2.8, ry_m=1.1)]
    a0, d0, diag = nmpc.solve_step(np.array([4.0, 0.0, 0.0, 10.0]), obs)
    assert abs(d0) > 1e-3  # dual-homotopy escapes symmetric saddle point!
    assert len(diag["predicted_xy"]) == 13

    # Full closed-loop overtake + crossing VRU clearance
    bm = benchmark_bicycle_nmpc_2d_avoidance()
    assert bm["completed_overtake"] is True
    assert bm["min_stalled_clearance_m"] > 2.0
    assert bm["min_vru_clearance_m"] > 2.5
    assert bm["max_lateral_accel_mps2"] < 6.0
    assert abs(bm["final_y_m"]) < 0.6  # cleanly returns to lane center

    # 2-agent cooperative V2X SVO game eliminates deadlock & achieves fastest clearance
    gm = benchmark_unsignalized_intersection_game(seeds=(19, 31, 47))
    by_p = {r["negotiation_policy"]: r for r in gm["summary"]}
    coop = by_p["cooperative_v2x_svo_nash"]
    timid = by_p["timid_mutual_yield"]
    ego = by_p["egoistic_noncooperative"]
    assert coop["near_miss_rate"] == 0.0
    assert coop["deadlock_s_mean"] == 0.0
    assert coop["joint_clearance_time_s_mean"] < timid["joint_clearance_time_s_mean"] * 0.6
    assert coop["joint_clearance_time_s_mean"] < ego["joint_clearance_time_s_mean"] * 0.6
