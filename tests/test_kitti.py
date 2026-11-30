"""Synthetic fixtures for KITTI offline conversion."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from drivesense.datasets.common import DatasetError
from drivesense.datasets.kitti import export_mot, read_partition, read_splits


CAR = "0 0 Car 0 0 0.1 0 1 4 6 1 2 3 4 5 6 0"
IGNORE = "0 -1 DontCare -1 -1 -10 0 2 4 7 -1 -1 -1 -1000 -1000 -1000 -10"
TRUNCATED = "1 0 Car 1 0 0.1 1 1 5 6 1 2 3 4 5 6 0"
PERSON = "1 1 Pedestrian 0 1 0 3 1 5 6 1 2 3 4 5 6 0"
REPO = Path(__file__).resolve().parents[1]


class KittiTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        self.root = self.work / "kitti"
        self.splits = self.work / "splits.json"
        self.splits.write_text(json.dumps({"train": ["0000"], "val": ["0001"]}), encoding="utf-8")
        self.sequence("training", "0000", (CAR, IGNORE, TRUNCATED, PERSON))
        self.sequence("training", "0001", (CAR,))
        self.sequence("testing", "0000")

    def sequence(self, partition, name, annotations=()):
        images = self.root / partition / "image_02" / name
        images.mkdir(parents=True)
        for index in range(2):
            Image.new("RGB", (20, 16)).save(images / f"{index:06d}.png")
        if partition == "training":
            labels = self.root / partition / "label_02"
            labels.mkdir(parents=True, exist_ok=True)
            (labels / f"{name}.txt").write_text("\n".join(annotations) + "\n", encoding="utf-8")

    def test_cli_verifies_both_partitions_and_hashes_source_labels(self):
        output = self.work / "manifests" / "verify.json"
        result = subprocess.run(
            [sys.executable, "-m", "drivesense.datasets.kitti", "verify", "--root", str(self.root),
             "--output", str(output), "--partition", "all", "--allow-subset", "--decode-images"],
            cwd=REPO, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = json.loads(output.read_text())
        training = manifest["partitions"]["training"]["0000"]
        annotation = self.root / "training" / "label_02" / "0000.txt"
        self.assertEqual(training["annotation_sha256"], hashlib.sha256(annotation.read_bytes()).hexdigest())
        self.assertEqual(training["labels_per_class"], {"car": 2, "dontcare": 1, "pedestrian": 1})
        self.assertIsNone(manifest["partitions"]["testing"]["0000"]["annotation_sha256"])

    def test_verify_rejects_incomplete_release_missing_frames_and_bad_labels(self):
        with self.assertRaisesRegex(DatasetError, "Incomplete"):
            read_partition(self.root, "training")
        labels = self.root / "training" / "label_02" / "0000.txt"
        labels.write_text(f"{CAR}\n{CAR}\n", encoding="utf-8")
        with self.assertRaisesRegex(DatasetError, "duplicate KITTI track"):
            read_partition(self.root, "training", subset=True)
        (self.root / "training" / "image_02" / "0000" / "000000.png").unlink()
        with self.assertRaisesRegex(DatasetError, "Expected frame"):
            read_partition(self.root, "training", subset=True)

    def test_split_rejects_leakage_and_unknown_sequence(self):
        sequences = read_partition(self.root, "training", subset=True)
        for content, expected in (
            ({"train": ["0000"], "val": ["0000"]}, "leakage"),
            ({"train": ["0000"], "val": ["0002"]}, "Unknown KITTI"),
        ):
            with self.subTest(content=content):
                self.splits.write_text(json.dumps(content), encoding="utf-8")
                with self.assertRaisesRegex(DatasetError, expected):
                    read_splits(self.splits, sequences, subset=True)

    def test_car_export_rebases_indices_and_preserves_ignored_rows_in_sidecar(self):
        output = self.work / "export"
        manifest = export_mot(self.root, output, "train", "car", "copy", self.splits, subset=True)
        sequence = output / "KITTI-training-0000"
        self.assertEqual((output / "seqmap.txt").read_text().splitlines(), ["name", sequence.name])
        self.assertEqual(manifest["split"], "train")
        self.assertTrue((sequence / "img1" / "000001.png").is_file())
        self.assertIn("seqLength=2", (sequence / "seqinfo.ini").read_text())
        self.assertEqual((sequence / "gt" / "gt.txt").read_text().strip(), "1,1,1,2,4,5,1,1,-1")
        rows = [json.loads(line) for line in (sequence / "gt" / "kitti_2d_metadata.jsonl").read_text().splitlines()]
        self.assertEqual({row["category"] for row in rows}, {"car", "dontcare", "pedestrian"})
        self.assertEqual(sum(row["exported_to_gt"] for row in rows), 1)

    def test_test_export_contains_only_images_and_metadata(self):
        output = self.work / "test"
        result = export_mot(self.root, output, "test", "pedestrian", "copy", None, subset=True)
        self.assertEqual(result["partition"], "testing")
        self.assertFalse((output / "KITTI-testing-0000" / "gt").exists())
        with self.assertRaisesRegex(DatasetError, "Provide --splits"):
            export_mot(self.root, self.work / "unknown", "train", "pedestrian", "copy", None, subset=True)


if __name__ == "__main__":
    unittest.main()
