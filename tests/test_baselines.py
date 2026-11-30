"""Synthetic and mock-only tests for third-party integration boundaries."""

import hashlib
import io
import json
import pickle
import sys
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

from drivesense.baselines import BoxMOTTracker
from drivesense.baselines._qdtrack_worker import reset_at_video_boundaries
from drivesense.baselines.qdtrack import _sequence_predictions, prepare_qdtrack, run_qdtrack
from drivesense.baselines.upstream import acquire
from drivesense.tracking import Detection


class Fixture(unittest.TestCase):
    def setUp(self):
        path = TemporaryDirectory()
        self.addCleanup(path.cleanup)
        self.root = Path(path.name)
        self.archives = self.root / "archives"
        self.archives.mkdir()
        self.output = self.root / "sources"
        self.lock = self.root / "lock.json"

    def write_lock(self, archive, **options):
        entry = {
            "repository": "https://github.com/example/fixture",
            "commit": "a" * 40,
            "license": "MIT",
            "license_file": "LICENSE",
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            **options,
        }
        self.lock.write_text(json.dumps({"schema_version": 1, "projects": {"fixture": entry}}))
        return entry


class ArchiveTests(Fixture):
    def test_zip_pinning_and_offline_reuse(self):
        archive = self.archives / "fixture.zip"
        with ZipFile(archive, "w") as out:
            out.writestr(f"fixture-{'a' * 40}/LICENSE", "fixture license")
        entry = self.write_lock(archive)
        report = acquire("fixture", self.output, lock=self.lock, archives=self.archives)
        self.assertEqual(report["archive_sha256"], entry["archive_sha256"])
        self.assertEqual((self.output / "fixture" / "LICENSE").read_text(), "fixture license")
        self.assertEqual(acquire("fixture", self.output, lock=self.lock), report)

    def test_zip_traversal_keeps_destination_unpublished(self):
        archive = self.archives / "fixture.zip"
        with ZipFile(archive, "w") as out:
            out.writestr(f"fixture-{'a' * 40}/../../escape", "fixture")
        self.write_lock(archive)
        with self.assertRaisesRegex(ValueError, "Unexpected source archive member"):
            acquire("fixture", self.output, lock=self.lock, archives=self.archives)
        self.assertFalse((self.root / "escape").exists())
        self.assertFalse((self.output / "fixture").exists())

    def test_sdist_and_digest_mismatch(self):
        archive = self.archives / "fixture-1.0.0.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            data = b"fixture license"
            member = tarfile.TarInfo("fixture-1.0.0/LICENSE")
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        self.write_lock(
            archive,
            source_distribution="https://files.pythonhosted.org/packages/aa/a1/fixture-1.0.0.tar.gz",
        )
        self.assertEqual(
            acquire("fixture", self.output, lock=self.lock, archives=self.archives)["license"], "MIT"
        )
        archive.write_bytes(b"invalid digest")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            acquire("fixture", self.root / "new", lock=self.lock, archives=self.archives)


class BoxMOTTests(unittest.TestCase):
    def test_packed_inputs_color_timestamp_history_and_reset(self):
        installed = ModuleType("boxmot")
        installed.__version__ = "25.0.0"
        installed_trackers = ModuleType("boxmot.trackers")
        recorded = {}

        class Native:
            capabilities = SimpleNamespace(accepts_embeddings=False)
            variable_dt = True

            def update(self, inputs, frame, timestamp_s):
                recorded["inputs"] = inputs
                recorded["frame"] = frame
                recorded["timestamp"] = timestamp_s
                if len(inputs):
                    return np.array([[0, 0, 2, 2, 14, .75, 2, 0]])
                return np.zeros((0, 8))

            def reset(self):
                recorded["reset"] = True

        installed_trackers.TrackerSpec = lambda **options: options

        def create(spec):
            recorded["spec"] = spec
            return Native()

        installed_trackers.create_tracker = create
        with patch.dict(sys.modules, {"boxmot": installed, "boxmot.trackers": installed_trackers}):
            tracker = BoxMOTTracker("bytetrack", parameters={"variable_dt": True})
        color = np.array([[[9, 7, 3]]], dtype=np.uint8)
        row = Detection((0, 0, 2, 2), 0.75, 2)
        outputs = tracker.update([row], 0.25, color)
        self.assertEqual(recorded["spec"]["options"], (("variable_dt", True),))
        self.assertEqual(recorded["frame"][0, 0].tolist(), [3, 7, 9])
        self.assertTrue(recorded["frame"].flags.c_contiguous)
        self.assertEqual(recorded["inputs"].shape, (1, 6))
        self.assertEqual(recorded["timestamp"], 0.25)
        self.assertEqual(outputs[0].track_id, 14)
        self.assertEqual(len(tracker.update([row], 0.50, color)[0].history), 2)
        self.assertEqual(tracker.update([], 0.75), [])
        self.assertEqual(recorded["inputs"].shape, (0, 6))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            tracker.update([], 0.75)
        tracker.reset()
        self.assertTrue(recorded["reset"])
        self.assertEqual(len(tracker.update([row], 0.25, color)[0].history), 1)


class QDTrackTests(Fixture):
    def test_preparation_and_predictions_preserve_original_frame_index(self):
        root = self.root / "bdd"
        images = root / "images" / "track" / "val" / "sequence-a"
        images.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(images / "frame.jpg")
        labels = root / "labels" / "box_track_20" / "val"
        labels.mkdir(parents=True)
        (labels / "sequence-a.json").write_text(json.dumps([
            {
                "name": "frame.jpg", "videoName": "sequence-a", "frameIndex": 7,
                "labels": [{"id": "123", "category": "car", "box2d": {"x1": 1, "y1": 1, "x2": 3, "y2": 3}}],
            },
        ]))
        coco = self.root / "coco.json"
        self.assertEqual(prepare_qdtrack(root, coco, subset=True)["images"], 1)
        images = json.loads(coco.read_text())["images"]
        self.assertEqual((images[0]["frame_id"], images[0]["source_index"]), (0, 7))
        results = self.root / "results.pkl"
        classes = [np.empty((0, 6)) for _ in range(8)]
        classes[2] = np.array([[42, 1, 2, 5, 7, 0.75]])
        results.write_bytes(pickle.dumps({"track_results": [classes]}))
        standalone = self.root / "predictions"
        self.assertEqual(_sequence_predictions(results, coco, standalone), 1)
        rows = json.loads((standalone / "sequence-a.json").read_text())
        self.assertEqual(rows, [{"name": "frame.jpg", "index": 7, "labels": [{
            "id": 42, "category": "car", "score": 0.75,
            "box2d": {"x1": 1.0, "y1": 2.0, "x2": 4.0, "y2": 6.0},
        }]}])

    def test_worker_resets_upstream_model_between_videos(self):
        events = []

        class Model:
            def simple_test(self, image, metadata, rescale=False):
                events.append(metadata[0]["frame_id"])

            def init_tracker(self):
                events.append("reset")

        reset_at_video_boundaries(Model)
        model = Model()
        for frame_id in (0, 1, 0):
            model.simple_test(None, [{"frame_id": frame_id}])
        self.assertEqual(events, ["reset", 0, 1, "reset", 0])

    def test_original_runner_builds_isolated_config_that_disables_remote_backbone(self):
        source = self.root / "qdtrack"
        isolated = self.root / "legacy" / "python"
        plan = run_qdtrack(
            python=isolated, source=source, images=self.root / "images", annotations=self.root / "annotations.json",
            checkpoint=self.root / "qdtrack.pth", output=self.root / "run", dry_run=True,
        )
        self.assertEqual(plan["commands"][0][0], str(isolated))
        self.assertIn("model.detector.backbone.init_cfg=None", plan["commands"][0])
        self.assertEqual(plan["predictions"], str(self.root / "run" / "predictions"))
        self.assertFalse((self.root / "run").exists())


if __name__ == "__main__":
    unittest.main()
