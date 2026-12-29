from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.smart_transport.replay_passage import first_difference, snapshot


def test_compare_inputs_up_to_decision_then_allow_divergence():
    original = [dict(step=i, state="GREEN", active="EW", elapsed=i*.5, measured=[3, 0],
                     stopped=[3, 0], vehicles=[[], [[2., 6.]]], presence=True,
                     hold=False, end=i==2) for i in range(4)]
    delayed = deepcopy(original)
    delayed[2].update(hold=True, end=False)
    delayed[3]["vehicles"] = [[], []]
    assert first_difference(original, delayed) == 2
    assert first_difference(original, original) is None
    with pytest.raises(ValueError):
        first_difference(original, original[:1])
    delayed[2]["measured"] = [5, 0]
    with pytest.raises(ValueError):
        first_difference(original, delayed)


def test_snapshots_exclude_ids_and_distant_cars():
    points = {"west123": 10., "west9": 99., "west7": 66.}
    sim = SimpleNamespace(
        lane=SimpleNamespace(getLength=lambda lane: 100.,
                             getLastStepVehicleIDs=lambda lane: list(points)),
        vehicle=SimpleNamespace(getSpeed=lambda name: 2., getLanePosition=points.get))
    assert snapshot(sim, "test") == [[1., 2.], [34., 2.]]
