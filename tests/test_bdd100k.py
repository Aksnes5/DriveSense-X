"""CPU-only tests using synthetic test fixtures."""

import hashlib
import json
import shutil
import subprocess
import sys
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from zipfile import ZipFile

from PIL import Image

from drivesense.datasets.acquisition import Archive, download, unpack, verify_archive
from drivesense.datasets.bdd100k import convert_yolo, export_reid, find_root, pixel_box, scan
from drivesense.datasets.common import DatasetError


REPO = Path(__file__).resolve().parents[1]
BOX = {"x1": 1, "y1": 2, "x2": 4, "y2": 5}


def image(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10)).save(path)


def labels(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def archive(path: Path, entries: dict[str, bytes]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as handle:
        for name, payload in entries.items():
            handle.writestr(name, payload)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        self.root = self.work / "bdd100k"

    def detection(self):
        for split, seq in (("train", "seq_a"), ("val", "seq_c")):
            path = self.root / "images" / "100k" / split / f"{seq}.jpg"
            image(path)
            image(path.with_stem(f"unannotated_{split}"))
            labels(self.root / "labels" / "det_20" / f"det_{split}.json", [
                {
                    "name": path.name,
                    "attributes": {"timeofday": "night", "weather": "rainy"},
                    "labels": [
                        {"category": "person", "box2d": BOX},
                        {"category": "car", "box2d": BOX, "attributes": {"Crowd": True}},
                        {"category": "bus", "box2d": {"x1": 99, "y1": 0, "x2": 100, "y2": 1}},
                    ],
                },
            ])

    def tracking(self):
        for split, sequence in (("train", "seq_a"), ("train", "seq_b"), ("val", "seq_c")):
            rows = []
            for idx in (2, 0):
                path = self.root / "images" / "track" / split / sequence / f"{sequence}-{idx:07}.jpg"
                image(path)
                rows.append({
                    "name": path.name,
                    "videoName": sequence,
                    "index": idx,
                    "labels": [{"id": 7, "category": "car", "box2d": BOX}],
                })
            labels(self.root / "labels-20" / "box-track" / split / f"{sequence}.json", {"frames": rows})

    def test_yolo_keeps_official_splits_conditions_and_only_annotated_images(self):
        self.detection()
        self.assertEqual(find_root(self.work), self.root)
        output = self.work / "yolo"
        report = convert_yolo(self.root, output, subset=True, mode="hardlink")
        value = (output / "labels" / "train" / "seq_a.txt").read_text().strip()
        self.assertEqual(value, "0 0.3 0.4 0.4 0.4")
        entry = json.loads((output / "metadata.jsonl").read_text().splitlines()[0])
        self.assertEqual((entry["split"], entry["timeofday"], entry["weather"]), ("train", "night", "rainy"))
        self.assertFalse((output / "images" / "train" / "unannotated_train.jpg").exists())
        self.assertEqual(report["tasks"]["det"]["train"]["skipped_boxes"], {"crowd_or_ignore": 1, "invalid_box": 1})
        self.assertTrue((output / "data.yaml").is_file())

    def test_reid_export_has_sequence_scoped_identity_order_and_train_only(self):
        self.tracking()
        output = self.work / "train.jsonl"
        export_reid(self.root, output, subset=True)
        rows = [json.loads(row) for row in output.read_text().splitlines()]
        self.assertEqual([row["identity"] for row in rows], [["seq_a", "7"]] * 2 + [["seq_b", "7"]] * 2)
        self.assertEqual([row["time_seconds"] for row in rows], [0.0, 0.4, 0.0, 0.4])
        self.assertTrue(all(row["split"] == "train" for row in rows))
        manifest = json.loads(output.with_suffix(".manifest.json").read_text())
        self.assertEqual(manifest["reid_index_sha256"], hashlib.sha256(output.read_bytes()).hexdigest())

    def test_manifest_detects_cross_task_leakage_to_test(self):
        self.detection()
        self.tracking()
        manifest = scan(self.root, ("det", "mot"), ("train", "val"), subset=True, decode=True)
        self.assertEqual(manifest["tasks"]["mot"]["train"]["annotated_frames"], 4)
        image(self.root / "images" / "100k" / "test" / "seq_b.jpg")
        with self.assertRaisesRegex(DatasetError, "Sequence leakage"):
            scan(self.root, ("mot",), ("train",), subset=True)

    def test_default_size_gate_and_missing_frame_detection(self):
        self.tracking()
        with self.assertRaisesRegex(DatasetError, "Incomplete mot train"):
            scan(self.root, ("mot",), ("train",), subset=False)
        (self.root / "images" / "track" / "train" / "seq_a" / "seq_a-0000002.jpg").unlink()
        output = self.work / "missing.jsonl"
        with self.assertRaisesRegex(DatasetError, "Missing train tracking image"):
            export_reid(self.root, output, subset=True)
        self.assertFalse(output.exists())

    def test_inclusive_scalabel_coordinates_and_invalid_values(self):
        self.assertEqual(pixel_box({"x1": 9, "x2": 9, "y1": -2, "y2": 0}, 10, 10), (9, 0, 10, 1))
        for value in (float("nan"), float("inf"), "1", 10**1000):
            with self.subTest(value=value):
                self.assertIsNone(pixel_box({**BOX, "x1": value}, 10, 10))

    def test_offline_cli_plan_does_not_create_directories(self):
        source = self.work / "archives"
        result = subprocess.run([
            sys.executable, "-m", "drivesense.datasets", "plan", "--profile", "mot-val", "--archives", str(source),
        ], cwd=REPO, capture_output=True, text=True, check=True)
        self.assertEqual([item["group"] for item in json.loads(result.stdout)], ["mot-val-images", "mot-labels"])
        self.assertFalse(source.exists())

    def test_offline_cli_import_verify_and_convert(self):
        self.detection()
        archive_dir = self.work / "archives"
        source_config = self.work / "sources.json"
        packages = {
            "det-images": ("images.zip", self.root / "images"),
            "det-labels": ("labels.zip", self.root / "labels"),
        }
        groups = {}
        for group, (filename, folder) in packages.items():
            archive(archive_dir / filename, {
                f"bdd100k/{path.relative_to(self.root).as_posix()}": path.read_bytes()
                for path in folder.rglob("*") if path.is_file()
            })
            groups[group] = [{"file": filename, "url": None}]
        labels(source_config, {"release": "BDD100K-2020", "archives": groups})
        installed = self.work / "installed"
        prepared = self.work / "prepared"
        report = self.work / "manifest.json"
        commands = [
            ["download", "--profile", "det", "--sources", str(source_config), "--archives", str(archive_dir)],
            ["unpack", "--profile", "det", "--sources", str(source_config), "--archives", str(archive_dir),
             "--root", str(installed)],
            ["verify", "--task", "det", "--root", str(installed), "--output", str(report), "--allow-subset"],
            ["convert-yolo", "--root", str(installed), "--output", str(prepared), "--allow-subset"],
        ]
        for command in commands:
            result = subprocess.run(
                [sys.executable, "-m", "drivesense.datasets", *command],
                cwd=REPO, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
        metadata = json.loads(report.read_text())
        self.assertEqual(metadata["tasks"]["det"]["val"]["annotated_frames"], 1)
        self.assertEqual(len(metadata["archives"]), 2)
        self.assertTrue((prepared / "data.yaml").is_file())


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()
        self.store = self.work / "archives"
        self.root = self.work / "bdd100k"
        self.item = Archive("det-labels", "synthetic.zip", None, {}, None)
        self.zipfile = self.store / self.item.filename
        self.entry = "bdd100k/labels-20/det/det_train.json"

    def test_unpack_receipts_and_idempotence_with_collision_refusal(self):
        archive(self.zipfile, {self.entry: b"[]"})
        for _ in range(2):
            result = unpack([self.item], self.store, self.root)[0]
            self.assertTrue(result["payload_crc_checked"])
        target = self.root / "labels" / "det_20" / "det_train.json"
        self.assertEqual(target.read_bytes(), b"[]")
        self.assertTrue((self.root / ".drivesense" / "archives" / "synthetic.zip.json").is_file())
        target.write_bytes(b"{}")
        with self.assertRaisesRegex(DatasetError, "Existing file differs"):
            unpack([self.item], self.store, self.root)
        self.assertEqual(target.read_bytes(), b"{}")

    def test_archive_rejects_traversal_and_bad_digest(self):
        archive(self.zipfile, {self.entry: b"[]", "../escape.json": b"{}"})
        with self.assertRaisesRegex(DatasetError, "Invalid ZIP path component"):
            unpack([self.item], self.store, self.root)
        self.assertFalse(self.root.exists())
        archive(self.zipfile, {self.entry: b"[]"})
        item = Archive(self.item.group, self.item.filename, None, {"sha256": "0" * 64}, None)
        with self.assertRaisesRegex(DatasetError, "sha256 mismatch"):
            verify_archive(self.zipfile, item, check_crc=True)

    def test_archive_rejects_corrupt_payload_by_crc(self):
        archive(self.zipfile, {self.entry: b"synthetic-payload"})
        payload = self.zipfile.read_bytes().replace(b"synthetic-payload", b"corrupted-payload")
        self.zipfile.write_bytes(payload)
        with self.assertRaisesRegex(DatasetError, "ZIP CRC check failed"):
            verify_archive(self.zipfile, self.item, check_crc=True)

    @unittest.skipUnless(shutil.which("curl"), "curl unavailable")
    def test_http_range_resume_of_synthetic_zip(self):
        archive(self.zipfile, {self.entry: b"[{}]"})
        payload = self.zipfile.read_bytes()
        self.zipfile.unlink()
        partial = self.zipfile.with_suffix(".zip.part")
        partial.write_bytes(payload[:50])
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requested = self.headers.get("Range")
                requests.append(requested)
                if requested != "bytes=50-":
                    self.send_error(400)
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes 50-{len(payload) - 1}/{len(payload)}")
                self.send_header("Content-Length", str(len(payload) - 50))
                self.end_headers()
                self.wfile.write(payload[50:])

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                item = Archive(
                    self.item.group, self.item.filename, f"http://127.0.0.1:{server.server_port}/synthetic.zip",
                    {"sha256": hashlib.sha256(payload).hexdigest()}, len(payload),
                )
                report = download([item], self.store, restart_partial=False)[0]
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(requests, ["bytes=50-"])
        self.assertTrue(report["zip_crc_checked"])
        self.assertEqual(self.zipfile.read_bytes(), payload)
        self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main()
