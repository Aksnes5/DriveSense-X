"""Finite link storage includes in-transit vehicles and the dispersion tail."""
import numpy as np
import pytest

from drivesense.smart_transport.arterial_network import (
    ArterialNetworkConfig, _generate_arterial_demands,
    benchmark_arterial_coordination, simulate_arterial_coordination,
)

POLICIES = ("uncoordinated_fixed", "green_wave_coordinated",
            "distributed_max_pressure", "v2i_platoon_max_pressure")


@pytest.mark.parametrize("dt", [1., .5, .25])
def test_full_link_before_first_arrival(dt):
    # Five seconds, two vehicle spaces, one vehicle/s. The first vehicle
    # cannot reach the downstream stop line until t=16 s.
    cfg = ArterialNetworkConfig(num_intersections=2, dt_s=dt, duration_s=5,
                                max_link_storage_veh=2, sat_flow_main_vps=1)
    n = int(5/dt)
    demand = dict(entry_main=[10]+[0]*(n-1), cross_arr=np.zeros((2, n)))
    out = simulate_arterial_coordination(POLICIES[0], cfg=cfg, demands=demand)
    assert out["total_queue_trace"][-1] == 8
    assert out["metrics"]["spillback_seconds"] == 3
    assert out["accounting"]["main_in_transit"] == 2


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("dt", [.25, 1.])
def test_pressure_and_dispersion_never_create_vehicles(policy, dt):
    cfg = ArterialNetworkConfig(num_intersections=6, duration_s=120, dt_s=dt,
                                max_link_storage_veh=2, link_length_m=30)
    dem = _generate_arterial_demands(cfg)
    dem["entry_main"][0] += 120
    out = simulate_arterial_coordination(policy, cfg=cfg, demands=dem)
    acc = out["accounting"]
    assert len(out["green_bands"]) == 6
    assert len(acc["peak_link_occupancy"]) == 5
    assert max(acc["peak_link_occupancy"]) <= 2 + 1e-9
    assert acc["main_exits"] > 0
    assert acc["main_exits"] + acc["main_queued"] + acc["main_in_transit"] == pytest.approx(dem["entry_main"].sum())
    assert acc["cross_exits"] + acc["cross_queued"] == pytest.approx(dem["cross_arr"].sum())
    assert 0 <= out["metrics"]["spillback_seconds"] <= 120


def test_half_second_demand_uses_physical_time(monkeypatch):
    class Rates:
        def poisson(self, lam):
            return lam
    monkeypatch.setattr(np.random, "default_rng", lambda seed: Rates())
    dem = _generate_arterial_demands(ArterialNetworkConfig(dt_s=.5))
    assert dem["entry_main"][120] == pytest.approx(.36 * .5)
    assert dem["cross_arr"][2, [359, 360, 839, 840]].tolist() == [.055, .12, .12, .055]


@pytest.mark.parametrize("bad", [
    dict(duration_s=0), dict(dt_s=0), dict(duration_s=1, dt_s=.3),
    dict(max_link_storage_veh=0), dict(robertson_alpha=-1),
    dict(main_green_s=55), dict(sat_flow_main_vps=float("nan")), dict(num_intersections=2.5),
])
def test_invalid_configuration(bad):
    with pytest.raises(ValueError):
        ArterialNetworkConfig(**bad)


@pytest.mark.parametrize("bad", [[], [-1], [float("nan")], [1, 2]])
def test_invalid_demands(bad):
    with pytest.raises(ValueError):
        simulate_arterial_coordination(POLICIES[0], cfg=ArterialNetworkConfig(duration_s=1),
            demands=dict(entry_main=bad, cross_arr=np.zeros((4, 1))))


def test_empty_benchmark():
    with pytest.raises(ValueError):
        benchmark_arterial_coordination(seeds=())
