"""Exercise production CLIs and real evaluators with only the YOLO library replaced."""

import importlib.util
import os
from argparse import Namespace
from pathlib import Path
import sys
from textwrap import dedent

from PIL import Image
import pytest

from drivesense.datasets.common import read_json, write_json
from scripts.phase0b import prepare_v2_2_detector_first as v22
from scripts.phase0b.watchdog import WatchdogDAGRunner


YOLO_STUB = """
import os
from types import SimpleNamespace
import numpy as np
from drivesense.detectors import COCO_TO_BDD

settings = {}

class FakeArray:
    def __init__(self, value):
        self.value = np.asarray(value)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.value

class Backend:
    pt, fp16, device, stride = True, False, "cpu", 32
    names = dict(enumerate(COCO_TO_BDD))

    def register_forward_pre_hook(self, fn):
        self.hook = fn
        return SimpleNamespace(remove=lambda: setattr(self, "hook", None))

class YOLO:
    def __init__(self, weights, task=None):
        assert open(weights, "rb").read() == b"synthetic YOLO artifact"
        assert task == "detect"
        self.callbacks = {"on_predict_start": []}
        self.predictor = SimpleNamespace(model=Backend())

    def predict(self, *, source, imgsz, **kwargs):
        predictor = self.predictor
        predictor.args = SimpleNamespace(**kwargs)
        predictor.imgsz = [imgsz, imgsz]
        assert all(image.shape == (64, 96, 3) for image in source)
        assert kwargs["device"] == "cpu" and kwargs["rect"] is False
        assert kwargs["iou"] == .7 and kwargs["max_det"] == 300
        assert kwargs["conf"] in (.001, .1)
        for cb in self.callbacks["on_predict_start"]:
            cb(predictor)
        if hook := getattr(predictor.model, "hook", None):
            hook(predictor.model, (SimpleNamespace(shape=(len(source), 3, imgsz, imgsz),
                                                   dtype="torch.float32", device="cpu"),))
        boxes = [[36, 12, 64, 44], [76, 12, 90, 30]]
        names = list(COCO_TO_BDD)
        labels = [names.index("car"), names.index("person")]
        if imgsz == 960 and os.environ.get("V22_STUB_EQUAL") != "1":
            boxes.append([4, 8, 22, 32])
            labels.append(names.index("person"))
        return [SimpleNamespace(names=predictor.model.names, boxes=SimpleNamespace(
            xyxy=FakeArray(boxes), conf=FakeArray([.99, .6, .95][:len(boxes)]), cls=FakeArray(labels)
        )) for _ in source]

RTDETR = YOLO
"""


def object_label(category, ident, box):
    return {"category": category, "id": str(ident), "box2d": dict(zip(("x1", "y1", "x2", "y2"), box))}


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    if importlib.util.find_spec("trackeval") is None or importlib.util.find_spec("pycocotools") is None:
        pytest.skip("Real rehearsal requires pinned TrackEval and official pycocotools")
    archive = os.environ.get("DRIVESENSE_TEST_TRACKEVAL_ARCHIVE")
    trackeval_root = Path(importlib.util.find_spec("trackeval").origin).resolve().parents[1]
    archive = Path(archive).resolve() if archive else None
    plan = read_json(v22.PLAN)
    if archive is None and not (trackeval_root / ".git").exists():
        pytest.skip("Set DRIVESENSE_TEST_TRACKEVAL_ARCHIVE for an unpacked pinned TrackEval")
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "ultralytics.py").write_text(dedent(YOLO_STUB), encoding="utf-8")
    (stub / "sitecustomize.py").write_text(
        "import drivesense.detectors\ndrivesense.detectors.selected_device = lambda value: value\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(stub), str(v22.ROOT), os.environ.get("PYTHONPATH", "")]))
    monkeypatch.setattr(v22, "clean_checkout", lambda *_: None)
    args = Namespace(
        expected_code_sha="a" * 40, output_dir=tmp_path / "run", weights=tmp_path / "fixed.pt",
        split_policy=tmp_path / "policy.json", mot_images=tmp_path / "images/track/val",
        mot_gt=tmp_path / "gt", det_subset=tmp_path / "det", trackeval_root=trackeval_root,
        trackeval_archive=archive, device="cpu", check=False,
    )
    args.weights.write_bytes(b"synthetic YOLO artifact")
    dev = [f"dev{i}" for i in range(5)]
    args.mot_gt.mkdir()
    for index, seq in enumerate([*dev, "sealed"]):
        folder = args.mot_images / seq
        folder.mkdir(parents=True)
        records = []
        for frame in range(4):
            name = f"{frame:04}.jpg"
            Image.new("RGB", (96, 64), (10 + index * 10, 20 + frame * 25, 130)).save(folder / name)
            records.append({"name": name, "frameIndex": frame, "labels": [
                object_label("pedestrian", 1, (4, 8, 22, 32)), object_label("car", 2, (36, 12, 64, 44)),
            ]})
        if seq in dev:
            write_json(args.mot_gt / f"{seq}.json", records)
    write_json(args.split_policy, {"version": 1, "train": ["train"], "development": dev, "final": ["sealed"]})
    det_gt = args.det_subset / "det_val_dev_only.json"
    (args.det_subset / "images").mkdir(parents=True)
    det_names = ["dev0.jpg", "dev1.jpg"]
    for name in det_names:
        Image.new("RGB", (96, 64), "green").save(args.det_subset / "images" / name)
    write_json(det_gt, [{"name": name, "labels": [
        object_label("pedestrian", 1, (4, 8, 22, 32)), object_label("car", 2, (36, 12, 64, 44)),
        object_label("rider", 3, (68, 33, 79, 50)), object_label("traffic sign", 4, (24, 2, 30, 10)),
    ]} for name in det_names])
    plan["scope"].update(mot_sequences=5, mot_frames=20, det_keyframes=2)
    plan["pins"].update(detector_weights_sha256=v22.file_sha(args.weights),
                        split_policy_sha256=v22.file_sha(args.split_policy),
                        det_development_annotations_sha256=v22.file_sha(det_gt))
    return args, plan


def perform(args, plan):
    v22.bind(args, plan_override=plan, rehearsal=True)
    root = args.output_dir
    runner = WatchdogDAGRunner(root / "dag.json", root / "watchdog", device="cpu",
                               poll_sleep_seconds=.05, max_retries=0, python_executable=sys.executable)
    state = runner.execute()
    return root, state, read_json(root / "V2_2_DEVELOPMENT_SUMMARY.json")


@pytest.mark.parametrize("equal, verdict", [(False, "PROMISING_DEVELOPMENT_SIGNAL"), (True, "RETAIN_A0_ON_DEVELOPMENT")])
def test_real_watchdog_rehearsal_and_package(rehearsal, monkeypatch, equal, verdict):
    args, plan = rehearsal
    monkeypatch.setenv("V22_STUB_EQUAL", "1" if equal else "0")
    root, state, summary = perform(args, plan)
    assert summary["status"] == verdict, (state, summary)
    assert len(list((root / "watchdog/receipts").glob("*.receipt.json"))) == 9
    for arm, size in zip(v22.ARMS, (640, 960)):
        row = summary["arms"][arm]
        assert row["mot_input_sample"]["tensor_bchw"] == [1, 3, size, size]
        assert row["det_input_sample"]["confidence"] == .001
        assert row["mot_input_sample"]["confidence"] == .1
        assert row["det_per_class"]["rider"]["all"]["gt_count"] == 2
        assert {"rider", "traffic sign"} <= set(row["unsupported_classes"])
        assert row["resources"]["encoded_crops"] == 0
    assert summary["sequence_equal_bootstrap"]["sequences"] == 5
    assert summary["screen_condition_results"]["human_fp_within_limit"]
    assert v22.main(["package", "--output-dir", str(root), "--handoff-dir", str(root.parent / "handoff")]) is None
    assert (root.parent / "handoff/HANDOFF_MANIFEST.json").is_file()
    from scripts.phase0b.v22_server import verify_package

    portable = verify_package(root.parent / "handoff")
    assert portable["paired_screen_recomputed"] and portable["scientific_status"] == verdict
    if output := os.environ.get("DRIVESENSE_TEST_V22_RECEIPT_DIR"):
        dest = Path(output) / verdict
        write_json(dest / "summary.json", summary)
        write_json(dest / "watchdog.json", state)
        write_json(dest / "receipts.json", {
            p.stem: read_json(p) for p in sorted((root / "watchdog/receipts").glob("*.receipt.json"))
        })
    if equal:
        return
    receipt = root / f"watchdog/receipts/{v22.ARMS[1]}-mot.receipt.json"
    before = receipt.read_bytes()
    doc = read_json(receipt)
    doc["argv"][-1] += "-wrong"
    write_json(receipt, doc)
    assert v22.summarize(root)["status"] == "INCONCLUSIVE"
    receipt.write_bytes(before)
    doc = read_json(receipt)
    doc["task_fingerprint"] = "0" * 64
    write_json(receipt, doc)
    assert v22.summarize(root)["unavailable"][f"{v22.ARMS[1]}-mot"] == "task_fingerprint_changed_on_resume"
    receipt.write_bytes(before)
    cache = root / f"det/{v22.ARMS[1]}.jsonl"
    cache_before = cache.read_bytes()
    cache.write_bytes(cache_before + b"\n")
    assert v22.summarize(root)["status"] == "INCONCLUSIVE"
    cache.write_bytes(cache_before)
    ap0, ap1 = (root / f"det/{arm}.ap.json" for arm in v22.ARMS)
    ap0_before, ap1_before = ap0.read_bytes(), ap1.read_bytes()
    ap0.write_bytes(ap1_before)
    ap1.write_bytes(ap0_before)
    assert v22.summarize(root)["status"] == "INCONCLUSIVE"
    ap0.write_bytes(ap0_before)
    ap1.write_bytes(ap1_before)
    image = args.mot_images / "dev0/0000.jpg"
    image_before = image.read_bytes()
    Image.new("RGB", (96, 64), "red").save(image)
    assert "Bound input changed" in v22.summarize(root)["unavailable"]["binding"]
    image.write_bytes(image_before)
    config = root / f"configs/{v22.ARMS[0]}.mot.json"
    config_before = config.read_bytes()
    config.write_bytes(config_before + b"\n")
    assert "Generated binding files" in v22.summarize(root)["unavailable"]["binding"]
    config.write_bytes(config_before)
    receipt.unlink()
    missing = v22.summarize(root)
    assert missing["status"] == "INCONCLUSIVE" and v22.ARMS[0] in missing["arms"]


def test_real_mot_evaluator_failure_is_packaged_as_inconclusive(rehearsal):
    from scripts.phase0b.v22_server import finalize_worker, verify_package

    args, plan = rehearsal
    label = args.mot_gt / "dev0.json"
    rows = read_json(label)
    rows[0]["labels"].append(object_label("pedestrian", 1, (4, 40, 22, 56)))
    write_json(label, rows)
    root, state, result = perform(args, plan)
    assert state["tasks"][f"{v22.ARMS[0]}-mot"] == "FAILED", state
    assert result["status"] == "INCONCLUSIVE"
    assert state["tasks"][f"{v22.ARMS[0]}-det-pedestrian-ap"] == "SCIENTIFIC_PASS"
    handoff = root.parent / "failure"
    completion = {"experiment_status": "FAILED", "scientific_status": result["status"],
                  "watchdog_exit_code": 1, "handoff_status": "PENDING"}
    assert finalize_worker(root, handoff, completion, 1) == 1
    assert read_json(root / "V2_2_RUN_COMPLETION.json")["handoff_status"] == "PACKAGED"
    assert verify_package(handoff)["scientific_status"] == "INCONCLUSIVE"


def test_real_ap_without_pedestrian_gt_fails_formal_acceptance(rehearsal):
    args, plan = rehearsal
    label = args.det_subset / "det_val_dev_only.json"
    rows = read_json(label)
    for row in rows:
        row["labels"] = [obj for obj in row["labels"] if obj["category"] != "pedestrian"]
    write_json(label, rows)
    plan["pins"]["det_development_annotations_sha256"] = v22.file_sha(label)
    root, state, result = perform(args, plan)
    for arm in v22.ARMS:
        assert state["tasks"][f"{arm}-det-ap"] == "SCIENTIFIC_PASS"
        assert state["tasks"][f"{arm}-det-pedestrian-ap"] == "FAILED"
        assert state["tasks"][f"{arm}-mot"] == "SCIENTIFIC_PASS"
    assert result["status"] == "INCONCLUSIVE"
    assert list((root / "watchdog/failure_diagnostics").glob("*.json"))


def test_static_smoke_preparation_and_formal_worker_refuses_to_start_without_it(rehearsal):
    from scripts.phase0b.v22_server import prepare_smoke, run_worker, verify_package

    args, plan = rehearsal
    args.device = "cuda:0"
    v22.bind(args, plan_override=plan)
    root = args.output_dir
    smoke = root.parent / "smoke"
    prepared = prepare_smoke(root, smoke, args.expected_code_sha)
    assert prepared["prepared_only"]
    bound, smoke_plan, _ = v22.load_binding(smoke)
    assert bound["cohort"] == "smoke"
    assert bound["formal_binding_sha256"] == v22.file_sha(root / "resolved_assets.json")
    assert smoke_plan["scope"]["mot_frames"] == 8 and smoke_plan["scope"]["det_keyframes"] == 2
    assert bound["sequences"] == ["dev0", "dev1"]
    assert not (smoke / "watchdog").exists()
    handoff = root.parent / "blocked"
    assert run_worker(root, handoff, args.expected_code_sha) == 2
    receipt = read_json(root / "V2_2_RUN_COMPLETION.json")
    assert receipt["experiment_status"] == "PREFLIGHT_BLOCKED" and receipt["handoff_status"] == "PACKAGED"
    assert not (root / "watchdog").exists()
    assert verify_package(handoff)["scientific_status"] == "INCONCLUSIVE"
