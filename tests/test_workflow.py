"""CPU-only integration coverage with synthetic images, detections and MOT labels."""

import json
from argparse import Namespace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from PIL import Image

from drivesense.core import Frame, load_config
from drivesense.datasets.common import write_json
from drivesense.detectors import decode_detections
from drivesense.evaluation import coco_objects, evaluate_mot, format_mot
from drivesense.experiments import resolve
from drivesense.forecasting import ForecastSpec, evaluate_forecast, forecast_path
from drivesense.runtime import cache_detections, infer
from drivesense.sources import PerturbedSource, prefetch
from drivesense.tracking import Detection


class SyntheticDetector:
    def __init__(self, config, weights, device, precision):
        pass

    def predict(self, frames, resolution):
        return [[Detection((4 + frame.index, 4, 16 + frame.index, 16), 0.95, 2)] for frame in frames]


def fixture(tmp_path):
    root = tmp_path / "mot"
    directory = root / "synthetic-sequence"
    directory.mkdir(parents=True)
    gt = tmp_path / "ground-truth"
    gt.mkdir()
    annotations = []
    for index in range(4):
        path = directory / f"synthetic-sequence-{index:07}.jpg"
        Image.new("RGB", (24, 24), color=(4 * index, 30, 70)).save(path)
        annotations.append({
            "name": path.name, "frameIndex": index,
            "labels": [{"id": "synthetic-car", "category": "car",
                        "box2d": {"x1": 4 + index, "y1": 4, "x2": 15 + index, "y2": 15}}],
        })
    write_json(gt / "synthetic-sequence.json", annotations)
    settings = tmp_path / "experiment.json"
    (tmp_path / "synthetic-detector.pt").write_bytes(b"synthetic detector identity")
    write_json(settings, {"queue_size": 2, "forecast": {"method": "constant-velocity"},
                          "detector": {"weights": "synthetic-detector.pt"}})
    return root, gt, load_config(settings)


def run_synthetic(tmp_path):
    root, gt, config = fixture(tmp_path)
    cache = tmp_path / "detections.jsonl"
    output = tmp_path / "tracks.jsonl"
    opts = Namespace(source=str(root), source_kind="mot", output=cache)
    cache_detections(opts, config, detector_factory=SyntheticDetector)
    opts.output, opts.cache, opts.video, opts.debug = output, cache, None, True
    metrics = infer(opts, config, detector_factory=SyntheticDetector)
    return root, gt, config, opts, metrics


def test_cache_to_tracks_and_format(tmp_path):
    _, gt, _, opts, metrics = run_synthetic(tmp_path)
    raw = [json.loads(line) for line in opts.output.read_text().splitlines()]
    assert raw[0]["type"] == "tracks"
    assert {row["tracks"][0]["track_id"] for row in raw[1:]} == {1}
    assert all(row["frame"]["time_seconds"] == row["frame"]["index"] / 5 for row in raw[1:])
    assert len(raw[-1]["tracks"][0]["forecast_xy"]) == 5
    assert metrics["tracking_latency"]["count"] == 4
    stage = tmp_path / "trackeval-input"
    stage.mkdir()
    prepared_gt, predictions, counts = format_mot(gt, iter(raw[1:]), stage, 1)
    assert counts == {"synthetic-sequence": 4}
    assert (prepared_gt / "synthetic-sequence.json").is_file()
    assert (predictions / "drivesense" / "data" / "synthetic-sequence.json").is_file()


def test_cache_rejects_changed_pixels(tmp_path):
    root, _, config, opts, _ = run_synthetic(tmp_path)
    changed = next(root.rglob("*.jpg"))
    Image.new("RGB", (24, 24), color="white").save(changed)
    opts.output = tmp_path / "incomplete.jsonl"
    with pytest.raises(ValueError, match="does not match"):
        infer(opts, config, detector_factory=SyntheticDetector)
    assert not opts.output.exists()


@pytest.mark.skipif(find_spec("trackeval") is None, reason="Pinned TrackEval is optional for synthetic tests")
def test_pinned_trackeval_on_synthetic_sequence(tmp_path):
    _, gt, _, opts, _ = run_synthetic(tmp_path)
    report = evaluate_mot(Namespace(
        ground_truth=gt, predictions=opts.output, output=tmp_path / "metrics.json",
    ))
    assert 0.95 < report["metrics"]["car"]["HOTA"] <= 1
    assert report["metrics"]["car"]["IDF1"] == pytest.approx(1)


def test_grouped_detection_annotations(tmp_path):
    source = tmp_path / "det-val.json"
    write_json(source, [{
        "name": "synthetic.jpg", "attributes": {"Weather": "rainy", "timeofday": "night"},
        "labels": [{"category": "person", "box2d": {"x1": 1, "y1": 2, "x2": 4, "y2": 6}}],
    }])
    rows = iter([{"frame": {"name": "synthetic.jpg", "width": 10, "height": 10},
                  "detections": [{"class_id": 0, "confidence": 1, "bbox": [1, 2, 5, 7]}]}])
    truth, predictions, groups = coco_objects(source, rows, ("weather", "timeofday"))
    assert truth["annotations"][0]["bbox"] == predictions[0]["bbox"] == [1, 2, 4, 5]
    assert dict(groups) == {"weather:rainy": [1], "timeofday:night": [1]}


def test_coco_mapping_clips_and_excludes_unknown_classes():
    values = [[-2, 3, 14, 18, .8, 0], [3, 3, 5, 5, .9, 1], [1, 1, float("nan"), 4, .9, 0]]
    detections = decode_detections(values, {0: "car", 1: "airplane"}, "coco", 10, 10)
    assert len(detections) == 1
    assert detections[0].bbox == (0, 3, 10, 10)
    assert detections[0].class_id == 2


def test_async_queue_preserves_order_and_errors():
    assert list(prefetch(iter(range(12)), 2)) == list(range(12))

    def fails_after_yield():
        yield 7
        raise ValueError("bad decode")

    producer = prefetch(fails_after_yield(), 1)
    assert next(producer) == 7
    with pytest.raises(ValueError, match="bad decode"):
        next(producer)


def test_seeded_perturbations_are_frame_local():
    perturbation = PerturbedSource(noise_sigma=20)
    frame = Frame("seq", 1, "image.jpg", 0.2, np.full((12, 12, 3), 128, dtype=np.uint8))
    one = perturbation.apply(frame, 11)
    two = perturbation.apply(frame, 11)
    three = perturbation.apply(frame, 12)
    np.testing.assert_array_equal(one.image, two.image)
    assert not np.array_equal(two.image, three.image)


def test_constant_velocity_and_kalman_known_motion(tmp_path):
    past = [(step * 0.2, [step, 0, step + 2, 2]) for step in range(5)]
    for method in ("constant-velocity", "kalman"):
        prediction = forecast_path(ForecastSpec(method, 5, 2))(past)
        np.testing.assert_allclose(prediction, [[6, 1], [7, 1]], atol=1e-6)

    index = tmp_path / "forecast.jsonl"
    index.write_text("\n".join(json.dumps({
        "split": "val", "identity": ["seq", "0"], "time_seconds": step * 0.2,
        "bbox_xyxy": [step, 0, step + 2, 2],
    }) for step in range(7)), encoding="utf-8")
    report = evaluate_forecast(Namespace(
        index=index, output=tmp_path / "forecast-metrics.json", method="constant-velocity",
        history=5, horizon=2, interval=0.2, hidden=64, sample_stride=1, checkpoint=None,
    ))
    assert report["coverage"] == 1
    assert report["ADE"] == pytest.approx(0)


def test_experiment_config_paths_preserve_weights(tmp_path):
    base = tmp_path / "base.json"
    matrix = tmp_path / "matrix.json"
    write_json(base, {"device": "cpu", "detector": {"weights": "weights.pt"}})
    write_json(matrix, {"version": 1, "cases": {
        "iou": {"label": "geometry", "overrides": {"tracker": {"association": "iou"}}},
    }})
    cases = resolve(matrix, base, ["iou"])
    assert cases[0]["config"]["detector"]["weights"] == str(tmp_path / "weights.pt")
    assert cases[0]["config"]["tracker"]["association"] == "iou"
