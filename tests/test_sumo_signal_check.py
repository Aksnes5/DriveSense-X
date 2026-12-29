"""SUMO bridge tests. Only the last one requires the optional native simulator."""

from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

import pytest

from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.sumo_measurements import StoppedPositionSensor, stopped_positions
from scripts.smart_transport.sumo_signal_check import (
    INBOUND, MODES, PhaseClock, _read_trips, create_network, create_routes, run_sumo_arm,
)


def test_fixed_clearance_and_link_order():
    clock = PhaseClock(IntersectionConfig(dt_s=.5), "fixed_time")
    colors = []
    for _ in range(69):
        colors.append(clock.colors(INBOUND))
        assert clock.colors(INBOUND[::-1]) == colors[-1][::-1]
        clock.advance((6, 9))
    assert colors == ["Gr"]*60 + ["yr"]*6 + ["rr"]*2 + ["rG"]
    with pytest.raises(ValueError):
        clock.colors(["x", "x"])


def test_shared_rules_diverge_only_on_pressure():
    cfg = IntersectionConfig(dt_s=.5)
    old = PhaseClock(cfg, "max_pressure")
    new = PhaseClock(cfg, "bounded_exhaustive")
    for _ in range(20):
        old.advance((2, 8))
        new.advance((2, 8))
    assert old.colors(INBOUND) == "yr"
    assert new.colors(INBOUND) == "Gr"


def test_requested_departures_keep_direction_and_multiplicity(tmp_path):
    path = tmp_path / "routes.xml"
    dem = dict(n_steps=2, arrivals_ns=[2, 0], arrivals_ew=[1, 1])
    names = create_routes(path, IntersectionConfig(dt_s=.5), dem)
    vehicles = ET.parse(path).findall("vehicle")
    assert len(names) == len(vehicles) == 4
    assert [v.attrib["depart"] for v in vehicles] == ["0.0", "0.0", "0.0", "0.5"]
    assert [v.attrib["route"] for v in vehicles] == ["ns", "ns", "ew", "ew"]


def test_insert_delay_is_counted_once_and_missing_trips_rejected(tmp_path):
    path = tmp_path / "trips.xml"
    path.write_text('<tripinfos><tripinfo id="a" waitingTime="2" timeLoss="7" departDelay="3"/></tripinfos>')
    metrics = _read_trips(path, {"a"})
    assert metrics["delay_s"] == 10
    assert metrics["stopped_s"] == 2
    with pytest.raises(ValueError):
        _read_trips(path, {"a", "b"})


def test_position_observations_are_sorted_and_id_free():
    class Lane:
        def getLength(self, lane):
            return 600.

        def getLastStepVehicleIDs(self, lane):
            return ["far", "moving", "near"]

    class Vehicles:
        def getSpeed(self, vid):
            return 1. if vid == "moving" else 0.

        def getLanePosition(self, vid):
            return 550 if vid == "far" else 590

    class Sim:
        lane = Lane()
        vehicle = Vehicles()

    assert stopped_positions(Sim(), "in") == [10., 50.]


def test_same_positions_reproduce_the_slot_model():
    c = QueueChannel()
    original = IntersectionSensor("fused", seed=17, channel=c)
    adapter = StoppedPositionSensor("fused", seed=17, channel=c)
    for i, counts in enumerate(((3, 0), (5, 1), (4, 4), (0, 0), (6, 15), (7, 2))):
        points = [[3 + 6.5*j for j in range(n)] for n in counts]
        assert original(.5*i, *counts) == adapter.read(.5*i, points)


@pytest.mark.skipif(not shutil.which("netconvert"), reason="optional SUMO network tools")
def test_native_network_completes_all_trips(tmp_path: Path):
    pytest.importorskip("libsumo")
    net = create_network(tmp_path)
    routes = tmp_path / "real.rou.xml"
    cfg = IntersectionConfig(dt_s=.5)
    demand = dict(n_steps=2, arrivals_ns=[2, 0], arrivals_ew=[1, 1])
    expected = create_routes(routes, cfg, demand)
    for name in MODES:
        row = run_sumo_arm(net, routes, expected, cfg, name, tmp_path / (name + ".xml"), positions=True)
        assert row["vehicles"] == 4 and row["delay_s"] >= 0


def test_report_checks_control_identity_and_direction():
    from copy import deepcopy
    from scripts.smart_transport.report_sumo_signal import compare, markdown
    from scripts.smart_transport.signal_study import generate_demand

    cfg = IntersectionConfig(dt_s=.5, seed=1000)
    demand = generate_demand(cfg, "light")
    count = int(sum(demand["arrivals_ns"]) + sum(demand["arrivals_ew"]))
    row = dict(vehicles=count, delay_s=9., stopped_s=3., insertion_s=.1, p95_s=12., green_ends=10)
    slots = dict(version="test", profiles=["light"], seeds=[1000], positions=False,
                 trials=[dict(profile="light", seed=1000, arms={k: row.copy() for k in MODES})])
    positions = deepcopy(slots)
    positions["positions"] = True
    arms = positions["trials"][0]["arms"]
    arms["fused_clear"]["delay_s"] = 7
    result = compare(slots, positions)
    assert result["results"]["light"]["position_shift"]["delta"] == -2
    assert "Light demand" in markdown(result)
    arms["ego"]["delay_s"] = 8
    with pytest.raises(ValueError, match="control drifted"):
        compare(slots, positions)
    arms["ego"]["vehicles"] -= 1
    with pytest.raises(ValueError, match="Invalid trip data"):
        compare(slots, positions)


@pytest.mark.parametrize("seed, expected", [(31, 2), (19, 1)])
def test_stale_slot_and_current_observation(seed, expected):
    c = QueueChannel(loss=0)
    sensor = StoppedPositionSensor("fused", seed=seed, channel=c)
    assert sensor.read(0, [[6.5], []]) == (1, 0)
    # The RSU sees both ticks. Ego sees the new position for seed 31,
    # but misses it for seed 19. If present, the 6.5 m shift is outside
    # the gate: the old report remains a distinct, potentially stale count.
    local, _ = sensor._sample(.5, 0, [13.0])
    assert len(local) == expected - 1
    assert sensor.read(.5, [[13.0], []]) == (expected, 0)
