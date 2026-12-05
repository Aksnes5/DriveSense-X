from math import nan

import pytest

from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.v2.synthetic_traffic import SCENES, VALIDATION_SEEDS, generate, score_scene


@pytest.mark.parametrize("case", SCENES)
def test_frozen_synthetic_stress(case):
    plain = TrackerConfig(association="iou")
    fixed = TrackerConfig(association="iou", geometry_recovery=True)
    for seed in VALIDATION_SEEDS:
        gt = list(generate(case, seed))
        result = score_scene(case, seed, plain)
        b1 = score_scene(case, seed, fixed)
        assert result == score_scene(case, seed, plain)
        assert result["truth_object_frames"] == b1["truth_object_frames"] == sum(len(frame.truth) for frame in gt)
        assert result["recoveries"] == 0
        assert b1["wrong_recovery"] <= b1["recoveries"]
        if case in ("constant", "duplicate_clock", "low_confidence"):
            assert result == b1 and result["id_switch"] == 0 and result["missed_object_frames"] == 0
        if case == "long_gap":
            assert b1["recoveries"] == 0 and b1["id_switch"] >= 1
        if case == "false_positive":
            assert b1["false_starts"] >= 1


def test_invalid_clock_rejected_and_equal_time_handled_as_zero_delta():
    tracker = AdaptiveTracker(TrackerConfig(association="iou"))
    detection = Detection((0, 0, 20, 20), .9, 0)
    assert tracker.update([detection], 1.)[0].track_id == 1
    for clock in (.5, nan, float("inf")):
        with pytest.raises(ValueError, match="timestamps"):
            tracker.update([detection], clock)
    assert tracker.update([detection], 1.)[0].track_id == 1
