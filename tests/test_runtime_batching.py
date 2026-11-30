"""Synthetic CPU tests for live detector batching and detection-cache replay."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from drivesense.core import ConfigurationError, DetectorConfig, ExperimentConfig, load_config
from drivesense.runtime import cache_detections, infer
from drivesense.tracking import Detection


class RuntimeBatchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "sequences"
        for sequence, length in (("a", 3), ("b", 2)):
            location = self.source / sequence
            location.mkdir(parents=True)
            for index in range(length):
                Image.new("RGB", (60, 50), (10 + index, 20, 30)).save(location / f"{index:02d}.png")
        self.calls = []
        self.options = SimpleNamespace(
            source=str(self.source), source_kind="mot", output=self.root / "predictions.jsonl",
            cache=None, debug=True, video=None,
        )

    def detector_factory(self, *_args):
        calls = self.calls

        class FakeDetector:
            def predict(self, frames, resolution):
                calls.append(([(frame.sequence, frame.index) for frame in frames], resolution))
                return [[Detection((10, 10, 30, 30), .98, 2)] for _ in frames]

        return FakeDetector()

    def records(self):
        return [json.loads(row) for row in self.options.output.read_text(encoding="utf-8").splitlines()]

    def test_batches_stay_within_sequence_and_preserve_tracking_order(self):
        config = ExperimentConfig(batch_size=2, queue_size=2)
        result = infer(self.options, config, detector_factory=self.detector_factory)
        self.assertEqual(self.calls, [([("a", 0), ("a", 1)], 640), ([("a", 2)], 640), ([("b", 0), ("b", 1)], 640)])
        self.assertAlmostEqual(result["average_detector_batch_size"], 5 / 3)
        self.assertEqual(result["detector_batch_latency"]["count"], 3)
        self.assertEqual(result["ready_to_result_latency"]["count"], 5)
        rows = self.records()[1:]
        self.assertEqual([row["tracks"][0]["track_id"] for row in rows], [1] * 5)
        self.assertEqual([row["detector"]["batch_size"] for row in rows], [2, 2, 1, 2, 2])

    def test_dynamic_detector_keeps_sequential_feedback(self):
        config = ExperimentConfig(
            detector=DetectorConfig(adaptive_resolution=960, small_object_area=1.0),
            batch_size=3,
        )
        result = infer(self.options, config, detector_factory=self.detector_factory)
        self.assertEqual(result["average_detector_batch_size"], 1)
        self.assertEqual([resolution for _, resolution in self.calls], [640, 960, 960, 640, 960])

    def test_replay_records_cache_digest_and_aggregates_encoder_metrics(self):
        weights = self.root / "detector.pt"
        weights.write_bytes(b"synthetic detector identity")
        config = ExperimentConfig(batch_size=2, detector=DetectorConfig(weights=str(weights)))
        tracks_output = self.options.output
        cache_path = self.root / "detections.jsonl"
        self.options.output = cache_path
        precached = cache_detections(self.options, config, detector_factory=self.detector_factory)
        self.assertAlmostEqual(precached["average_detector_batch_size"], 5 / 3)
        self.options.output = tracks_output
        self.options.cache = cache_path

        def must_not_create_detector(*_args):
            self.fail("Detector required during replay")

        def encoder(_frame, boxes):
            return np.ones((len(boxes), 4), dtype=np.float32)

        with patch("drivesense.runtime.create_encoder", return_value=encoder):
            result = infer(self.options, config, detector_factory=must_not_create_detector)
        self.assertEqual(result["feature_extraction_calls"], 2)
        self.assertEqual(result["feature_cache_hits"], 3)
        self.assertEqual(result["feature_cache_misses"], 2)
        self.assertAlmostEqual(result["feature_cache_hit_rate"], .6)
        self.assertTrue(result["replayed_detections"])
        self.assertIsNone(result["average_detector_batch_size"])
        self.assertEqual(
            self.records()[0]["manifest"]["detection_cache_sha256"],
            hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        )

    def test_batch_config_validation(self):
        config_path = self.root / "config.json"
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid):
                config_path.write_text(json.dumps({"batch_size": invalid}), encoding="utf-8")
                with self.assertRaisesRegex(ConfigurationError, "batch_size"):
                    load_config(config_path)


if __name__ == "__main__":
    unittest.main()
