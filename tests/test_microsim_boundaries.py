import pytest

from drivesense.smart_transport import multilane_microsim as sim


@pytest.mark.parametrize("dt", [.025, .05, .1])
def test_no_disturbance_before_leader_brakes(dt):
    result = sim.benchmark_cacc_string_stability(dt_s=dt, duration_s=20)
    for tr in result["traces"].values():
        for key in ("v_mid_veh5", "v_tail_veh11"):
            assert all(v == 22 for t, v in zip(tr["t_s"], tr[key]) if t <= 4)
        assert tr["l2_gains"][0] == 1.
        assert min(tr["v_leader"]) < 16


@pytest.mark.parametrize("n", [2, 3, 5, 7, 14])
def test_vehicle_indices_match_platoon(n):
    result = sim.benchmark_cacc_string_stability(n_vehicles=n, duration_s=15)
    for tr in result["traces"].values():
        assert len(tr["l2_gains"]) == n
        assert len(tr[f"v_tail_veh{n-1}"]) == len(tr["t_s"])
        assert len(tr[f"v_mid_veh{(n-1)//2}"]) == len(tr["t_s"])


@pytest.mark.parametrize("kwargs", [dict(n_vehicles=1), dict(duration_s=4.05),
                                    dict(dt_s=0), dict(dt_s=.5)])
def test_unmeasurable_gain(kwargs):
    with pytest.raises(ValueError):
        sim.benchmark_cacc_string_stability(**kwargs)


@pytest.mark.parametrize("kwargs", [dict(duration_s=40), dict(seeds=()),
                                    dict(cav_penetrations=(1.1,))])
def test_empty_or_invalid_mobil_study(kwargs):
    with pytest.raises(ValueError):
        sim.benchmark_multilane_mobil_bottleneck(**kwargs)


def test_mobil_paired_demand_and_lane_occupancy():
    rows = sim.benchmark_multilane_mobil_bottleneck(
        cav_penetrations=(0., .5, 1.), seeds=(19,), duration_s=120)["rows"]
    assert len({row["attempted_entries_mean"] for row in rows}) == 1
    for row in rows:
        assert row["min_net_gap_m"] >= 0
        assert row["min_barrier_clearance_m"] >= 0
        assert row["throughput_vph_mean"] > 0
        assert row["lane_changes_mean"] > 0
