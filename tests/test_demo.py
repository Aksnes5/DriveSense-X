"""Synthetic CPU checks for the baseline versus adaptive demo."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from drivesense import demo
from drivesense.runtime import infer
from drivesense.tracking import Detection


def demo_inputs(tmp_path):
    source = tmp_path / "clip"
    source.mkdir()
    for index in range(3):
        Image.new("RGB", (32, 22), (60 + index, 120, 80)).save(source / f"{index:02d}.png")
    configs = {}
    for name, policy in (("baseline", "iou"), ("adaptive", "heuristic")):
        file = tmp_path / f"{name}.json"
        file.write_text(json.dumps({"tracker": {"association": policy}}), encoding="utf-8")
        configs[name] = file
    return SimpleNamespace(
        baseline_config=configs["baseline"], adaptive_config=configs["adaptive"],
        source=str(source), source_kind="sequence", output=tmp_path / "demo-out",
        cache=None, debug=False, render=False,
    )


class FixtureDetector:
    def __init__(self, config, weights, device, precision):
        pass

    def predict(self, frames, resolution):
        return [[Detection((3 + frame.index, 2, 12 + frame.index, 10), 0.90, 2)] for frame in frames]


def run_with_fixture(args, config):
    return infer(args, config, detector_factory=FixtureDetector)


def test_demo_reuses_both_tracking_runs_and_publishes_consistent_paths(tmp_path):
    args = demo_inputs(tmp_path)
    report = demo.compare(args, run_infer=run_with_fixture)
    assert report["frames"] == 3 and report["sequence"] == "clip"
    assert report["runtime_execution"] == "sequential"
    assert report["detection_comparability"] == "matching_detector_configuration"
    for run in report["runs"].values():
        tracks = args.output / run["tracks"]
        metrics = json.loads((args.output / run["runtime"]).read_text(encoding="utf-8"))
        assert metrics["output"] == str(tracks) and tracks.is_file()
    with pytest.raises(ValueError, match="new comparison output"):
        demo.compare(args, run_infer=run_with_fixture)


def test_misaligned_times_abort_demo_without_publishing(tmp_path):
    args = demo_inputs(tmp_path)
    args.adaptive_config.write_text('{"fps": 7}', encoding="utf-8")
    with pytest.raises(ValueError, match="different frames after 1 matched frames"):
        demo.compare(args, run_infer=run_with_fixture)
    assert not args.output.exists()


def test_video_composition_checks_length_and_uses_a_side_by_side_canvas(tmp_path, monkeypatch):
    left = np.full((10, 20, 3), 35, dtype=np.uint8)
    right = np.full((10, 20, 3), 88, dtype=np.uint8)
    written = []

    class Capture:
        def __init__(self, path):
            self.frames = iter((left,) if path.endswith("left.mp4") else (right,))

        def isOpened(self):
            return True

        def get(self, _):
            return 30

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            pass

    class Writer:
        def __init__(self, path, _codec, fps, size):
            assert fps == 30 and size == (40, 42)
            self.path = Path(path)

        def isOpened(self):
            return True

        def write(self, rgb):
            written.append(rgb)

        def release(self):
            self.path.write_bytes(b"synthetic-only")

    cv2 = SimpleNamespace(
        CAP_PROP_FPS=0, VideoCapture=Capture, VideoWriter=Writer, VideoWriter_fourcc=lambda *_: 0,
        FONT_HERSHEY_SIMPLEX=0, LINE_AA=0, putText=lambda *_: None,
    )
    monkeypatch.setattr(demo, "opencv", lambda: cv2)
    output = tmp_path / "output.mp4"
    demo.render_comparison(tmp_path / "left.mp4", tmp_path / "right.mp4", output, 1)
    assert output.is_file() and len(written) == 1
    np.testing.assert_array_equal(written[0][32:, :20], left)
    np.testing.assert_array_equal(written[0][32:, 20:], right)
    with pytest.raises(ValueError, match="decoded 1 frames, expected 2"):
        demo.render_comparison(tmp_path / "left.mp4", tmp_path / "right.mp4", output, 2)
