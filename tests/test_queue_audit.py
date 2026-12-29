"""Adversarial queue traces and deterministic signal-study regressions."""

from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from drivesense.smart_transport.queue_audit import audit_queues
from drivesense.smart_transport.signal_control import (
    IntersectionConfig, _green_end_reason, simulate_signal_control,
)
from scripts.smart_transport.signal_study import (
    SCENARIOS, generate_demand, run_study,
)


def _demand(ns, ew):
    return {"arrivals_ns": ns, "arrivals_ew": ew, "n_steps": len(ns), "vru_events": []}


def test_capped_sensor_equivalence_including_phase_boundaries():
    cfg = IntersectionConfig(dt_s=.5)
    endings = set()
    for a, b, elapsed in product(range(16), range(16), (9.5, 10., 44.5, 45.)):
        capped = _green_end_reason("max_pressure", cfg, elapsed, min(a, 4), min(b, 4), True)
        exhaustive = _green_end_reason("bounded_exhaustive", cfg, elapsed, a, b, False)
        assert capped == exhaustive
        endings.add(capped)
    assert endings == {None, "empty", "limit"}
    assert _green_end_reason("max_pressure", cfg, 10, 1, 6, True) == "pressure"
    assert _green_end_reason("max_pressure", cfg, 10, 1, 4, False) == "pressure"


def test_fifo_wait_and_horizon_exact_by_hand():
    cfg = IntersectionConfig(dt_s=1, saturation_flow_vps=1, fixed_green_s=2,
                             yellow_s=1, base_all_red_s=1)
    demand = _demand([2, 1], [1, 1])
    original = deepcopy(demand)
    def simulate(extra):
        return simulate_signal_control("fixed_time", cfg=cfg, demand=demand,
                                       drain_limit_s=extra, queue_sensor=lambda t, a, b: (a, b))
    short = simulate(0)
    assert short["queue_total_trace"] == [2, 3]
    partial = audit_queues(demand, short, 1)
    assert not partial["cleared"]
    assert partial["left_at_cut"] == 3
    assert partial["mean_s"] == 1.
    full = simulate(20)
    assert full["phase_trace"] == ["NS", "NS", "YELLOW", "ALL_RED", "EW", "EW", "YELLOW", "ALL_RED", "NS"]
    assert full["queue_total_trace"][:2] == short["queue_total_trace"]
    audit = audit_queues(demand, full, 1)
    assert audit["cleared"] and audit["drain_s"] == 7
    assert audit["accrued_s"] == partial["mean_s"]
    # NS waits 0, 1, 7 seconds. EW waits 4, 4 seconds.
    assert audit["approaches"]["NS"]["mean_s"] == pytest.approx(8/3)
    assert audit["approaches"]["EW"]["mean_s"] == 4
    assert audit["worst_approach_s"] == 4
    assert audit["mean_s"] == 16/5 == full["metrics"]["mean_delay_s_per_veh"]
    assert audit["p95_s"] == pytest.approx(6.4)
    assert audit["clearance_s"] == 0
    assert original == demand


def test_no_arrivals_does_not_create_zero_wait_samples():
    demand = _demand([0]*4, [0]*4)
    result = simulate_signal_control("max_pressure", demand=demand, drain_limit_s=90)
    audit = audit_queues(demand, result, 1)
    assert audit["drain_s"] == 0 and audit["cleared"]
    assert audit["mean_s"] is None and audit["worst_approach_s"] is None
    assert audit["approaches"]["EW"]["mean_s"] is None


def test_persistent_queue_is_right_censored():
    demand = _demand([0]*61, [1] + [0]*60)
    cfg = IntersectionConfig(fixed_green_s=120)
    result = simulate_signal_control("fixed_time", demand=demand, cfg=cfg, drain_limit_s=2)
    audit = audit_queues(demand, result, 1)
    assert not audit["cleared"]
    assert audit["over_60_pct"] == 100
    assert audit["approaches"]["NS"]["mean_s"] is None
    assert audit["approaches"]["EW"]["unserved"] == 1
    assert audit["mean_s"] == 63
    assert audit["accrued_s"] == 61


@pytest.mark.parametrize("bad", [[-1], [float("nan")], [1.1], [1, 2], [[1]]])
def test_reject_malformed_arrivals(bad):
    with pytest.raises(ValueError):
        simulate_signal_control("max_pressure", demand=_demand([0], bad))


@pytest.mark.parametrize("limit", [-.5, float("inf"), float("nan")])
def test_reject_invalid_drain(limit):
    with pytest.raises(ValueError):
        simulate_signal_control("max_pressure", drain_limit_s=limit)


@pytest.mark.parametrize("change", ["non_green", "loss", "total", "phase"])
def test_reject_inconsistent_accounting(change):
    demand = _demand([1, 0], [1, 0])
    result = simulate_signal_control("fixed_time", demand=demand)
    if change == "non_green":
        result["queue_ew_trace"][1] = 0
    elif change == "loss":
        result["queue_ns_trace"][1] = 2
    elif change == "total":
        result["queue_total_trace"][0] += 1
    else:
        result["phase_trace"][1] = "UNKNOWN"
    with pytest.raises(ValueError):
        audit_queues(demand, result, 1)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_conservation_under_distinct_demands(scenario):
    cfg = IntersectionConfig(seed=102, dt_s=.5)
    demand = generate_demand(cfg, scenario)
    for policy in ("fixed_time", "bounded_exhaustive", "max_pressure"):
        result = simulate_signal_control(policy, cfg=cfg, demand=demand, drain_limit_s=900)
        audit = audit_queues(demand, result, .5)
        assert audit["cleared"]
        assert audit["arrivals"] == result["metrics"]["total_vehicles_served"]
        assert audit["mean_s"] >= audit["accrued_s"]
        assert audit["mean_s"] == pytest.approx(result["metrics"]["mean_delay_s_per_veh"], abs=.00051)
        assert np.isclose(audit["mean_s"] * audit["arrivals"], sum(result["queue_total_trace"])*.5)


def test_study_resume_rejects_mismatched_or_modified_runs(tmp_path):
    args = dict(seeds=(1000,), scenarios=("light",))
    run_study(tmp_path, **args)
    path = tmp_path / "light/1000.json"
    modified = path.stat().st_mtime_ns
    run_study(tmp_path, **args)
    assert path.stat().st_mtime_ns == modified
    with pytest.raises(ValueError, match="settings changed"):
        run_study(tmp_path, seeds=(1001,), scenarios=("light",))
    path.write_text(path.read_text().replace('"cleared": true', '"cleared": false'))
    with pytest.raises(ValueError, match="Invalid cached trial"):
        run_study(tmp_path, **args)
