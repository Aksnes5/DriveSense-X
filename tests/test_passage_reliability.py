from copy import deepcopy

import pytest

from drivesense.smart_transport.signal_control import IntersectionConfig
from scripts.smart_transport.passage_study import LocalDetector, SETTINGS
from scripts.smart_transport import passage_reliability as r


def test_match_existing_zero_and_half_miss_paths(monkeypatch):
    cfg = IntersectionConfig(dt_s=.5, seed=10000)
    from scripts.smart_transport import passage_study
    for level, mode in [(0, "nominal"), (50, "miss")]:
        candidate = r.SampleGate(cfg, level)
        original = LocalDetector(SETTINGS["passage"], cfg, mode)
        for i in range(180):
            state = "YELLOW" if i % 25 < 3 else "GREEN"
            count = int(i % 9 == 1)
            for module in (r, passage_study):
                monkeypatch.setattr(module, "moving_in_zone", lambda *args: i % 5 != 0)
            inputs = (None, i, state, "lane", count)
            assert candidate.observe(*inputs) == original.observe(*inputs)


def test_undetected_failure_differs_from_known_outage(monkeypatch):
    cfg = IntersectionConfig(dt_s=.5)
    monkeypatch.setattr(r, "moving_in_zone", lambda *args: True)
    silent = r.SampleGate(cfg, 100)
    off = LocalDetector(SETTINGS["passage"], cfg, "outage")
    assert silent.observe(None, 0, "GREEN", "lane", 0)
    assert not silent.observe(None, 1, "GREEN", "lane", 0)
    assert not off.observe(None, 0, "GREEN", "lane", 0)


def test_paired_loss_and_outage_identity():
    rows = [{k: dict(delay_s=5., p95_s=8., green_ends=9) for k in r.ARMS} for _ in range(2)]
    rows[0]["50"]["delay_s"] = 9.
    assert r.summarize(rows)["50"]["vs_fixed"]["delta"] == 2.
    broken = deepcopy(rows)
    broken[1]["outage"]["green_ends"] = 8
    with pytest.raises(ValueError):
        r.summarize(broken)
