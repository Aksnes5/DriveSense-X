"""ID-free fusion, replay timing and traffic measurement regressions."""

from dataclasses import replace

import pytest

from drivesense.smart_transport.cooperative_flow import CooperativeFlowTracker, Observation
from drivesense.smart_transport.traffic_flow import TrajectorySample, edie_traffic_state
from scripts.smart_transport.benchmark_cooperative_flow import trial


def car(x, t=0, vx=10):
    return Observation(t, 2, x, 0, vx, 0, .25)


def test_one_to_one_duplicate_and_order():
    tracker = CooperativeFlowTracker()
    out = tracker.update(0, [car(10), car(25)], [car(25.1), car(9.9), car(10.5)])
    assert len(out) == 3 and set(tracker.last_pairs) == {(0, 1), (1, 0)}
    assert out[0].x_m == pytest.approx(9.95)
    assert len({s.track_id for s in out}) == 3


def test_occlusion_handoff_and_expiry():
    tracker = CooperativeFlowTracker()
    first = tracker.update(0, [car(0)], [])[0]
    second = tracker.update(.4, [], [car(0)])[0]
    assert first.track_id == second.track_id and second.x_m == 4
    assert tracker.update(.5, [], [car(0)]) == []  # replay
    assert tracker.update(.9, [], [car(1, .1)]) == []  # expired
    assert tracker.rejected == 2
    assert tracker.update(1.2, [car(12, 1.2)], [])[0].track_id != first.track_id


@pytest.mark.parametrize("remote", [car(10, vx=-10), replace(car(10), class_id=3),
                                     replace(car(10), y=3.5)])
def test_incompatible_tracks_stay_separate(remote):
    assert len(CooperativeFlowTracker().update(0, [car(10)], [remote])) == 2


def test_timing_validation_does_not_consume_tick():
    tracker = CooperativeFlowTracker()
    with pytest.raises(ValueError):
        tracker.update(.2, [], [car(1, .3)])
    with pytest.raises(ValueError):
        tracker.update(.2, [], [car(1), car(1, .1)])
    assert len(tracker.update(.2, [car(2, .2)], [car(0)])) == 1
    with pytest.raises(ValueError):
        tracker.update(.2, [], [])
    with pytest.raises(ValueError):
        car(float("nan"))


def test_virtual_loop_speed_is_independent_of_sampling_frequency():
    # Both cross at x=50. The fast vehicle has twice as many samples.
    pts = [TrajectorySample(1, 2, t, 40+10*t, 0) for t in (0, 1, 2)]
    pts += [TrajectorySample(2, 2, t, 30+20*t, 0) for t in (0, .5, 1, 1.5, 2)]
    pts += [TrajectorySample(3, 2, t, 1, 0) for t in (0, 1, 2)]
    state = edie_traffic_state(pts, x_min_m=0, x_max_m=100, t_min_s=0, t_max_s=2)
    assert state.virtual_loop_counts == 2
    assert state.time_mean_speed_kmh == pytest.approx(54)
    assert state.space_mean_speed_kmh == pytest.approx(36)
    assert state.flow_vph == pytest.approx(state.density_vpkm * state.space_mean_speed_kmh)


def test_paired_corridor_controls():
    run = trial(19, delay_ticks=2)
    counts = run["matches"]
    assert counts["fused"]["possible"] == counts["stale"]["possible"] > 0
    assert counts["fused"]["correct"] > counts["stale"]["correct"]
    states = run["states"]
    truth = states["truth"]["density_vpkm"]
    assert abs(states["fused"]["density_vpkm"] - truth) < abs(states["stacked"]["density_vpkm"] - truth)
    for ticks, loss in ((4, .1), (1, 1)):
        run = trial(19, delay_ticks=ticks, loss=loss)
        assert run["states"]["fused"] == run["states"]["ego"]
