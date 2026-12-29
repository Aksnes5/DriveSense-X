from dataclasses import asdict

import numpy as np
import pytest

from scripts.smart_transport.passage_endurance import ARMS, BLOCKS, schedule
from scripts.smart_transport.report_endurance import markdown, summarize, validate
from scripts.smart_transport.report_passage import METRICS


def test_fresh_blocks_share_one_signal_horizon():
    cfg, demand = schedule(7000, "tidal")
    _, repeat = schedule(7000, "tidal")
    assert cfg.duration_s == 1800 and demand["n_steps"] == 3600
    for key in ("arrivals_ns", "arrivals_ew"):
        np.testing.assert_array_equal(demand[key], repeat[key])
        blocks = np.split(demand[key], BLOCKS)
        assert len(set(b.tobytes() for b in blocks)) == BLOCKS


def test_matched_gap_and_max_green_contrasts_are_distinct():
    arms = {a: dict(mode=m, max_green_s=g, detector=asdict(s) if s else None)
            for a, (m, g, s) in ARMS.items()}
    spec = dict(engine="fake", blocks=5, seeds=[7, 8], conditions=["nominal"],
                profiles=["uneven"], arms=arms)
    validate(spec)
    assert arms["matched_gap"]["detector"]["zone_m"] == 0
    assert arms["matched_gap"]["detector"]["gap_s"] == arms["passage"]["detector"]["gap_s"]
    assert arms["passage"]["detector"] == arms["passage25"]["detector"]
    rows = [{a: dict(vehicles=7, **dict.fromkeys(METRICS, 1.)) for a in arms} for _ in range(2)]
    for r in rows:
        r["passage25"]["ew_s"] = .5
        r["passage25"]["ns_s"] = 2.
    result = summarize(rows, "uneven")
    change = result["changes"]["passage25-passage"]
    assert change["ew_s"]["delta"] == -.5 and change["ns_s"]["delta"] == 1.
    assert "passage25 minus passage" in markdown(spec, {"uneven": result})
    spec["blocks"] = 4
    with pytest.raises(ValueError):
        validate(spec)
