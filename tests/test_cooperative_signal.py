"""Closed-loop queue sensing and timing invariants."""

import pytest

from drivesense.smart_transport.cooperative_signal import IntersectionSensor, QueueChannel
from drivesense.smart_transport.signal_control import (
    IntersectionConfig, _generate_intersection_demand, simulate_signal_control,
)
from scripts.smart_transport.benchmark_cooperative_signal import benchmark, markdown


def test_sensor_pairing_and_deduplication():
    sensors = [IntersectionSensor(mode, seed=19, channel=QueueChannel(0, 0))
               for mode in ("ego", "stacked", "fused")]
    for t in (0, .5, 1):
        ego, stacked, fused = [s(t, 7, 8) for s in sensors]
        assert fused == (7, 8)
        assert stacked == (7 + ego[0], 8 + ego[1])
        assert max(ego) <= 4
        assert min(ego) > 0


def test_delayed_observation_is_causal_and_not_replayed():
    sensor = IntersectionSensor("fused", seed=7, channel=QueueChannel(.5, 0, visible_slots=0))
    assert sensor(0, 7, 2) == (0, 0)
    assert sensor(.5, 0, 0) == (7, 2)
    assert sensor(1, 0, 0) == (0, 0)
    with pytest.raises(ValueError):
        sensor(1, 1, 1)


@pytest.mark.parametrize("channel", [QueueChannel(1, 0), QueueChannel(.5, 1)])
def test_unusable_link_preserves_entire_ego_phase_trace(channel):
    cfg = IntersectionConfig(duration_s=120, dt_s=.5)
    demand = _generate_intersection_demand(cfg)
    def run(mode):
        sensor = IntersectionSensor(mode, seed=31, channel=channel)
        return simulate_signal_control("max_pressure", cfg=cfg, demand=demand, queue_sensor=sensor)
    assert run("ego") == run("fused")


def test_controller_only_uses_sensor_for_pressure():
    cfg = IntersectionConfig(duration_s=20, dt_s=1)
    demand = {"n_steps": 20, "arrivals_ns": [0]*20, "arrivals_ew": [1]*20, "vru_events": []}
    def run(sensor):
        return simulate_signal_control("max_pressure", cfg=cfg, demand=demand, queue_sensor=sensor)
    blind = run(lambda t, ns, ew: (0, 0))
    exact = run(lambda t, ns, ew: (ns, ew))
    assert blind["phase_trace"] == ["NS"]*20
    assert exact["phase_trace"] == ["NS"]*10 + ["YELLOW"]*3 + ["ALL_RED"] + ["EW"]*6
    assert exact["queue_mae_veh"] == 0
    assert blind["metrics"]["mean_delay_s_per_veh"] == 10.5
    with pytest.raises(ValueError):
        run(lambda *args: (0, float("nan")))


def test_paired_summary_conservation_and_fallback():
    result = benchmark(seeds=(19,), channels=(QueueChannel(1, .1),))
    rows = result["trials"][0]["rows"]
    assert len({r["arrivals"] for r in rows.values()}) == 1
    assert all(r["served"] + r["residual"] == r["arrivals"] for r in rows.values())
    assert rows["exact"]["queue_mae"] == 0
    assert rows["fused"]["expired_batches"] > 0
    assert result["scenarios"][0]["ties"] == 1
    assert "1000 ms" in markdown(result)


@pytest.mark.parametrize("delay,loss", [(-1, .1), (float("nan"), .1), (0, 1.1)])
def test_invalid_channel(delay, loss):
    with pytest.raises(ValueError):
        QueueChannel(delay, loss)


def test_lost_service_margin_and_max_green():
    cfg = IntersectionConfig(duration_s=20, dt_s=1, max_green_s=15)
    def phases(cost, observed):
        return simulate_signal_control("max_pressure", cfg=cfg, account_switch_loss=cost,
                                       queue_sensor=lambda *_: observed)["phase_trace"]
    assert phases(False, (2, 6))[10] == "YELLOW"
    assert phases(True, (2, 6)) == ["NS"]*15 + ["YELLOW"]*3 + ["ALL_RED", "EW"]
    assert phases(True, (2, 7))[10] == "YELLOW"
    assert phases(True, (0, 2))[10] == "YELLOW"


def test_cooperative_queue_sensing_benchmark_helper_and_exports():
    from drivesense.smart_transport import (
        CooperativeFlowTracker,
        IntersectionSensor as ExportedSensor,
        Observation,
        PassageMemory,
        PassageSettings,
        QueueChannel as ExportedChannel,
        audit_queues,
        benchmark_cooperative_queue_sensing,
    )

    assert ExportedSensor is IntersectionSensor
    assert ExportedChannel is QueueChannel
    assert CooperativeFlowTracker and Observation and PassageMemory and PassageSettings and audit_queues

    nom = benchmark_cooperative_queue_sensing(seed=107, delay_ms=500.0, loss_rate=0.10)
    assert nom["protocol"] == "drivesense-cooperative-queue-passage-v1"
    assert nom["summary"]["all_arms_cleared"] is True
    assert nom["summary"]["expired_fallback_active"] is False
    assert nom["summary"]["fused_queue_mae_veh"] < nom["summary"]["stacked_queue_mae_veh"]
    assert nom["summary"]["mae_reduction_vs_stacked_pct"] > 50.0
    assert nom["summary"]["fused_merged_pairs"] > 0

    stale = benchmark_cooperative_queue_sensing(seed=107, delay_ms=1000.0, loss_rate=0.10)
    assert stale["summary"]["expired_fallback_active"] is True
    assert stale["summary"]["fused_expired_batches"] > 0
    assert stale["summary"]["fused_minus_ego_delay_s"] == 0.0
    assert stale["arms"]["fused"]["queue_mae_veh"] == stale["arms"]["ego"]["queue_mae_veh"]

