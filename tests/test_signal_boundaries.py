"""Boundary regressions for signal timing and VRU conflict analytics."""
from math import inf

import pytest

from drivesense.smart_transport.safety_surrogates import (
    ConflictEvent, braking_stopping_distance, compute_drac, compute_ttc, evaluate_vru_conflicts,
)
from drivesense.smart_transport.signal_control import IntersectionConfig, simulate_signal_control


def safety_case(start, end, limit=6., steps=20):
    cfg = IntersectionConfig(max_all_red_extension_s=limit)
    event = dict(vru_id=7, start_s=start, end_s=end, conflicting_phase="EW",
                 occluded_to_ego=True, rsu_detected=True)
    demand = dict(n_steps=steps, arrivals_ns=[0]*steps, arrivals_ew=[0]*steps, vru_events=[event])
    return simulate_signal_control("safety_aware_max_pressure", cfg=cfg, demand=demand,
                                   queue_sensor=lambda *_: (0, 2))


def test_vru_entering_during_last_all_red_tick_is_visible_at_release():
    # NS green [0,10), yellow [10,13), all-red [13,14). The pedestrian
    # arrives halfway through all-red, after the previous sensor sample.
    result = safety_case(13.5, 15.)
    assert result["phase_trace"][14:16] == ["ALL_RED", "EW"]
    assert result["metrics"]["vru_clearance_violations"] == 0
    assert result["metrics"]["total_extension_seconds"] == 1


def test_vru_leaves_exactly_at_release_no_spurious_extension():
    result = safety_case(11., 14.)
    assert result["phase_trace"][14] == "EW"
    assert result["metrics"]["safety_extensions_triggered"] == 0


def test_extension_cannot_exceed_configured_ceiling():
    result = safety_case(12., 18., limit=1.25)
    assert result["metrics"]["total_extension_seconds"] == 1
    assert result["metrics"]["vru_clearance_violations"] == 1


def test_green_release_at_horizon_is_not_credited_for_unobserved_extension():
    result = safety_case(12., 18., steps=14)
    assert result["metrics"]["total_extension_seconds"] == 0


def test_fractional_tick_phase_lengths_and_throughput():
    cfg = IntersectionConfig(dt_s=.1, fixed_green_s=1., yellow_s=.3, base_all_red_s=.2)
    run = simulate_signal_control("fixed_time", cfg=cfg,
        demand=dict(n_steps=18, arrivals_ns=[0]*18, arrivals_ew=[0]*18, vru_events=[]))
    assert run["phase_trace"] == ["NS"]*10 + ["YELLOW"]*3 + ["ALL_RED"]*2 + ["EW"]*3
    one = simulate_signal_control("fixed_time", cfg=IntersectionConfig(dt_s=.5, saturation_flow_vps=2),
        demand=dict(n_steps=1, arrivals_ns=[1], arrivals_ew=[0], vru_events=[]))
    assert one["metrics"]["throughput_vph"] == 7200


@pytest.mark.parametrize("kwargs", [
    {"min_green_s": 20, "max_green_s": 10}, {"yellow_s": float("nan")},
    {"saturation_flow_vps": -1}, {"max_all_red_extension_s": -1},
    {"duration_s": 0}, {"vru_occlusion_fraction": 1.1},
])
def test_bad_signal_parameters(kwargs):
    with pytest.raises(ValueError):
        simulate_signal_control("max_pressure", cfg=IntersectionConfig(**kwargs))


def conflict(t, ego, v2i, ttc, kind="pedestrian"):
    return ConflictEvent(t, 1, kind, ttc, 1, 2, 0, ego, v2i)


def test_warning_gain_is_censored_at_peak_not_at_later_detection():
    data = [conflict(12, True, True, inf), conflict(1, False, True, 4), conflict(3, False, True, .5)]
    result = evaluate_vru_conflicts(data)
    assert result["mean_warning_lead_time_gain_s"] == 2
    assert result["per_agent"]["1"]["first_ego_detection_s"] is None


def test_non_vru_does_not_enter_critical_counts_and_empty_schema_is_stable():
    result = evaluate_vru_conflicts([conflict(0, False, True, 1, kind="car")])
    assert result["critical_conflict_steps"] == 0
    assert result["max_warning_lead_time_gain_s"] == 0


def test_late_v2i_detection_is_not_a_warning():
    result = evaluate_vru_conflicts([conflict(7, False, False, .1), conflict(9, False, True, 7)])
    assert result["per_agent"]["1"]["first_v2i_detection_s"] is None


def test_ttc_already_inside_still_returns_minimum_over_horizon():
    assert compute_ttc((0, 0), (1, 0), (1, 0), (0, 0)) == (0., 0.)


def test_slow_closure_and_zero_speed():
    assert compute_ttc((0, 0), (1e-5, 0), (2.00005, 0), (0, 0))[0] == pytest.approx(5.)
    assert compute_ttc((0, 0), (1, 0), (8, 0), (1, 0)) == (inf, 8.)


@pytest.mark.parametrize("f,args", [
    (compute_ttc, ((0, 0), (1, 0), (float("nan"), 0), (0, 0))),
    (compute_ttc, ((0,), (1, 0), (0, 0), (0, 0))),
    (braking_stopping_distance, (float("nan"),)),
    (compute_drac, (float("nan"), 0, 1)),
])
def test_bad_safety_inputs(f, args):
    with pytest.raises(ValueError):
        f(*args)


def test_fractional_saturation_does_not_lose_a_vehicle():
    run = simulate_signal_control("fixed_time", cfg=IntersectionConfig(dt_s=.1, saturation_flow_vps=1.),
        demand=dict(n_steps=10, arrivals_ns=[1]+[0]*9, arrivals_ew=[0]*10, vru_events=[]))
    assert run["metrics"]["total_vehicles_served"] == 1


def test_green_bounds_must_allow_a_whole_number_of_ticks():
    with pytest.raises(ValueError):
        IntersectionConfig(min_green_s=1.25, max_green_s=1.5, dt_s=1.)


@pytest.mark.parametrize("start,end", [(float("nan"), 14), (14, 14), (16, 15)])
def test_invalid_crossing_interval(start, end):
    with pytest.raises(ValueError):
        safety_case(start, end)


@pytest.mark.parametrize("pos,vel,radius,expected", [
    ((11, 23), (-3, -4), 5, 5.),
    ((3, 3), (-1, -1), 0, 3.),
    ((35, 70), (-5, -10), 0, 7.),
    ((12, 0), (-1, 0), 2, 10.),
])
def test_tangent_and_point_contact(pos, vel, radius, expected):
    ttc, distance = compute_ttc((0, 0), (0, 0), pos, vel, collision_radius_m=radius)
    assert ttc == pytest.approx(expected, rel=1e-12)
    assert distance == pytest.approx(radius, abs=1e-12)
