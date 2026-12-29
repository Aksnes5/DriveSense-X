"""Boundary and integration tests for simulated passage actuation."""
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from drivesense.smart_transport.cooperative_signal import QueueChannel
from drivesense.smart_transport.passage import PassageMemory, PassageSettings
from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import (
    LocalDetector, SETTINGS, moving_in_zone, run_one,
)
from scripts.smart_transport.sumo_measurements import StoppedPositionSensor
from scripts.smart_transport.sumo_signal_check import (
    INBOUND, PhaseClock, create_network,
)


@pytest.mark.parametrize("z,g", [(-1, 1), (0, -1), (float("nan"), 0), (2, float("inf"))])
def test_reject_invalid_settings(z, g):
    with pytest.raises(ValueError):
        PassageSettings(z, g)


def test_detector_debounce_and_missing_data():
    p = PassageMemory(PassageSettings(), .5)
    assert p.hold(0, True)
    assert p.hold(0, False)
    assert not p.hold(0, False)
    assert p.hold(1, False)
    assert not p.hold(0, None)
    assert p.hold(0, False)
    with pytest.raises(ValueError):
        p.hold(-1, False)
    with pytest.raises(ValueError):
        p.hold(0, 1)
    with pytest.raises(ValueError):
        PassageMemory(PassageSettings(), 0)


def test_queue_only_debounce_ignores_local_detector():
    p = PassageMemory(PassageSettings(0, 2), .5)
    assert [p.hold(0, True) for _ in range(4)] == [True, True, True, False]
    assert p.hold(3, None)
    assert p.hold(0, None)


def test_local_zone_and_speed_threshold():
    positions = {"stopped": 599., "outside": 574., "edge": 575.}
    sim = SimpleNamespace(
        lane=SimpleNamespace(getLength=lambda lane: 600.,
                             getLastStepVehicleIDs=lambda lane: list(positions)),
        vehicle=SimpleNamespace(getSpeed=lambda name: .09 if name == "stopped" else .1,
                                getLanePosition=positions.get))
    assert moving_in_zone(sim, "lane", 25)
    assert not moving_in_zone(sim, "lane", 24.99)
    positions["outside"] = float("nan")
    with pytest.raises(ValueError):
        moving_in_zone(sim, "lane", 25)


def test_no_queries_with_outage_or_clearance():
    cfg = IntersectionConfig(dt_s=.5)
    outage = LocalDetector(SETTINGS["passage"], cfg, "outage")
    assert not outage.observe(None, 0, "GREEN", "lane", 0)
    detector = LocalDetector(SETTINGS["passage"], cfg, "nominal")
    assert not detector.observe(None, 0, "ALL_RED", "lane", 0)


def test_stuck_presence_cannot_bypass_maximum_or_clearance():
    clock = PhaseClock(IntersectionConfig(dt_s=.5), "bounded_exhaustive")
    colors = []
    for _ in range(196):
        colors.append(clock.colors(INBOUND))
        clock.advance((0, 9), hold_empty=True)
    assert colors == ["Gr"]*90 + ["yr"]*6 + ["rr"]*2 + ["rG"]*90 + ["ry"]*6 + ["rr"]*2
    assert clock.ends == 2


def test_freshness_gate_and_clock_order():
    sensor = StoppedPositionSensor("fused", 19, QueueChannel(delay_s=1, max_age_s=.6,
                                                            loss=0, visible_slots=0))
    for t in (0., .5, 1., 1.5):
        assert sensor.read(t, [[1., 9.], [2.]]) == (0, 0)
    with pytest.raises(ValueError):
        sensor.read(1.5, [[], []])


@pytest.mark.skipif(not shutil.which("netconvert"), reason="optional SUMO network tools")
def test_native_fault_fallback_and_paired_routes(tmp_path: Path):
    pytest.importorskip("libsumo")
    net = create_network(tmp_path)
    arms = ["fixed", "clear", "passage"]
    off = run_one(net, "overload", 22, "outage", arms, tmp_path)
    on = run_one(net, "overload", 22, "nominal", arms, tmp_path)
    assert on["route_sha256"] == off["route_sha256"]
    assert off["arms"]["passage"] == off["arms"]["clear"]
    for control in ("fixed", "clear"):
        assert on["arms"][control] == off["arms"][control]
    for row in on["arms"].values():
        assert row["slow_side_s"] >= row["delay_s"] - 1e-9
        assert 0 <= row["over60"] <= 1
