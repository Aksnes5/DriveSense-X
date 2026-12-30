"""Reproducible channel and traffic-state boundary cases."""
import json

import numpy as np
import pytest

from drivesense.smart_transport import v2i_coop as v2i
from drivesense.smart_transport.traffic_flow import project_tracks_jsonl_to_traffic_state


def scene():
    return v2i.simulate_signalized_corridor(v2i.CorridorSceneConfig(duration_s=1.))


@pytest.mark.parametrize("kbps, expected", [(.238, 0), (.24, .24), (.479, .24)])
def test_budget_never_rounds_up_to_next_packet(kbps, expected):
    channel = v2i.ChannelProfile(bandwidth_kbps=kbps, latency_ms=0, packet_drop_rate=0)
    out = v2i.evaluate_v2i_policy(scene(), "random_rsu_subset", channel)
    assert out["summary"]["actual_bandwidth_kbps"] == pytest.approx(expected)


@pytest.mark.parametrize("bad", [dict(packet_drop_rate=1.1), dict(packet_drop_rate=-.1),
                                 dict(bandwidth_kbps=-1), dict(latency_ms=float("nan")),
                                 dict(latency_ms=-1)])
def test_invalid_link(bad):
    with pytest.raises(ValueError):
        v2i.evaluate_v2i_policy(scene(), "ego_only", v2i.ChannelProfile(**bad))


def test_selection_uses_rsu_measurements(monkeypatch):
    sim = scene()
    observed = []
    original = v2i.compute_ttc
    def capture(p, v, other, velocity):
        observed.append(tuple(other))
        return original(p, v, other, velocity)
    monkeypatch.setattr(v2i, "compute_ttc", capture)
    for frame in sim["timeline"]:
        frame["agents"] = [a for a in frame["agents"] if a.class_id not in (0, 1)]
    truth = {(a.x, a.y) for f in sim["timeline"] for a in f["agents"]}
    v2i.evaluate_v2i_policy(sim, "uncertainty_selective_v2i")
    assert observed and truth.isdisjoint(observed)


def test_same_delayed_frame_has_same_compensated_measurement():
    # Both latencies use the previous frame. Sender and receiver must
    # project with the same measured velocity over the same total interval.
    sim = scene()
    for frame in sim["timeline"]:
        frame["ego_visible"] = {a.agent_id: False for a in frame["agents"]}
    def error(latency):
        channel = v2i.ChannelProfile(bandwidth_kbps=100, latency_ms=latency, packet_drop_rate=0)
        return v2i.evaluate_v2i_policy(sim, "full_rsu_broadcast", channel)["summary"]["mean_pos_rmse_m"]
    assert error(50) == pytest.approx(error(150),abs=1e-12)


def test_nonmonotonic_clock_rejected():
    sim = scene()
    sim["timeline"][1]["timestamp"] = 0
    with pytest.raises(ValueError):
        v2i.evaluate_v2i_policy(sim, "full_rsu_broadcast")


@pytest.mark.parametrize("cov", [np.zeros((2, 2)), np.diag([-2., 1.]),
                                 np.array([[1., 1.], [0., 1.]]), np.eye(2)*float("nan")])
def test_fusion_rejects_invalid_covariance(cov):
    with pytest.raises(ValueError):
        v2i.covariance_intersection_2d(np.zeros(2), cov, np.ones(2), np.eye(2))


def test_traffic_average_counts_stopped_but_not_empty_scenes(tmp_path):
    rows = [{"type": "tracks"}]
    for name, speed in [("red", 0), ("green", 10), ("empty", None)]:
        for t in (0, 1):
            tracks = [] if speed is None else [dict(x_m=10+t*speed, y_m=0, track_id=1, class_id=2)]
            rows.append(dict(frame=dict(sequence=name, time_seconds=t), tracks=tracks))
    path = tmp_path / "tracks.jsonl"
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))
    out = project_tracks_jsonl_to_traffic_state(path)
    assert out["mean_space_speed_kmh"] == pytest.approx(18)


def test_recovery_trace_uses_delivered_packets_and_explicit_scene_seed():
    sim = scene()
    sim["config"]["seed"] = 71
    for frame in sim["timeline"]:
        frame["ego_visible"] = {a.agent_id: False for a in frame["agents"]}
    channel = v2i.ChannelProfile(packet_drop_rate=1)
    lost = v2i.evaluate_v2i_policy(sim, "uncertainty_selective_v2i", channel, record_recoveries=True)
    assert lost["recoveries"] == []
    channel = v2i.ChannelProfile(bandwidth_kbps=.24, packet_drop_rate=0)
    ok = v2i.evaluate_v2i_policy(sim, "uncertainty_selective_v2i", channel, record_recoveries=True)
    assert len(ok["recoveries"]) == 4
    assert [step for step, agent in ok["recoveries"]] == [1, 2, 3, 4]
    assert ok["summary"] == v2i.evaluate_v2i_policy(sim, "uncertainty_selective_v2i", channel, seed=71)["summary"]
    assert ok["summary"] != v2i.evaluate_v2i_policy(sim, "uncertainty_selective_v2i", channel, seed=19)["summary"]


def test_anisotropic_fusion_preserves_grid_optimum_and_input_arrays():
    a, b = np.array([2., 3.]), np.array([6., 1.])
    ca, cb = np.diag([1., 4.]), np.diag([4., 1.])
    mean, cov, weight = v2i.covariance_intersection_2d(a, ca, b, cb)
    assert weight == pytest.approx(.5)
    np.testing.assert_allclose(cov, np.diag([1.6, 1.6]))
    np.testing.assert_allclose(mean, [2.8, 1.4])
    best, sigma, weight = v2i.covariance_intersection_2d(a, np.eye(2), b, np.eye(2)*2)
    best[0] = 0.
    assert a[0] == 2. and weight == 1.
