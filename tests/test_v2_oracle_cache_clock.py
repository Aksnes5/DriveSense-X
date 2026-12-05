import numpy as np
import pytest

from drivesense.core import Frame
from drivesense.datasets.common import json_line, write_json
from drivesense.runtime import frame_signature
from drivesense.tracking.tracker import AdaptiveTracker, TrackerConfig
from drivesense.v2.oracle_diagnostic import load_paired_cache_and_gt, run_real_detections_with_real_tracker


def _oracle_inputs(tmp_path, *, bad_clock=None):
    gt = tmp_path / "labels"
    gt.mkdir()
    cache = tmp_path / "detections.jsonl"
    frames = [
        Frame("dev", index, f"f{index}.jpg", timestamp, np.zeros((64, 64, 3), dtype=np.uint8))
        for index, timestamp in enumerate((0.0, 2.0))
    ]
    records = [{"type": "detection_cache", "version": 2}]
    annotations = []
    for frame in frames:
        signature = frame_signature(frame)
        if frame.index == 1:
            if bad_clock == "missing":
                signature["timestamp"] = signature.pop("time_seconds")
            elif bad_clock is not None:
                signature["time_seconds"] = bad_clock
        records.append({
            "frame": signature,
            "detections": [{"class_id": 0, "confidence": 0.9, "bbox": [10, 10, 30, 40]}],
        })
        annotations.append({
            "name": frame.name,
            "frameIndex": frame.index,
            "labels": [{"id": 1, "category": "pedestrian", "box2d": {"x1": 10, "y1": 10, "x2": 29, "y2": 39}}],
        })
    cache.write_text("".join(json_line(record) + "\n" for record in records), encoding="utf-8")
    write_json(gt / "dev.json", annotations)
    return cache, gt


def test_oracle_real_tracker_uses_cache_clock_for_track_expiration(tmp_path):
    cache, gt = _oracle_inputs(tmp_path)
    paired = load_paired_cache_and_gt(cache, gt, sequences={"dev"})
    result = run_real_detections_with_real_tracker(
        paired, lambda: AdaptiveTracker(TrackerConfig(association="iou", max_features=0, max_lost_seconds=1.5)),
    )
    assert [row["timestamp"] for row in result["predictions"]] == [0.0, 2.0]
    assert [row["tracks"][0]["track_id"] for row in result["predictions"]] == [1, 2]


@pytest.mark.parametrize("bad_clock", ["missing", -0.1, True, "2.0"])
def test_oracle_rejects_missing_or_invalid_cache_clock(tmp_path, bad_clock):
    cache, gt = _oracle_inputs(tmp_path, bad_clock=bad_clock)
    with pytest.raises(ValueError, match="time_seconds"):
        load_paired_cache_and_gt(cache, gt, sequences={"dev"})
