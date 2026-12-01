"""CPU-only checks for the scoped crop timing pipeline and its replay contract."""

from argparse import Namespace
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from drivesense.core import Frame, load_config
from drivesense.datasets.common import read_json, write_json
from drivesense.learning import appearance
from drivesense.runtime import cache_detections
from drivesense.tracking import Detection
from drivesense.v2 import cost_capture
from drivesense.v2.value import CostMeasurement, CostProfile


BOXES = [(1, 1, 9, 12), (7, 4, 15, 16)]
RGB = np.zeros((24, 32, 3), dtype=np.uint8)


class StubEncoder:
    batch_size = 4
    device = SimpleNamespace(type="cpu")

    def encode_phases(self, rgb, boxes, phase):
        assert rgb.dtype == np.uint8 and boxes.dtype == np.float32
        normalized_pixels = phase("preprocess_ms", np.copy, boxes)
        transferred = phase("transfer_ms", np.copy, normalized_pixels)
        features = phase("forward_ms", lambda value: value[:, :2], transferred)
        return phase("output_ms", np.copy, features)


def _timed(crops):
    return cost_capture.TimedCropAction(CostMeasurement(crops, 1., 2., 3., 0., 0., 4.), 10., .5)


def test_timed_path_matches_uninstrumented_appearance_encoder(monkeypatch):
    monkeypatch.setattr(appearance, "torch_module", lambda: SimpleNamespace(inference_mode=nullcontext))
    encoder = object.__new__(appearance.AppearanceEncoder)
    encoder.batch_size, encoder.precision, encoder.forward_calls = 4, "fp32", 0
    encoder.crop_inputs = lambda _, boxes: np.asarray(boxes, dtype=np.float32)
    encoder._to_device = lambda _, arr: arr + 1
    encoder.model = lambda arr: arr[:, :2] / 2
    encoder._to_host = np.copy
    phases = []

    def instrument(name, function, *args):
        phases.append(name)
        return function(*args)

    original = encoder(RGB, BOXES)
    measured = encoder.encode_phases(RGB, BOXES, instrument)
    assert np.array_equal(original, measured)
    assert encoder.forward_calls == 2
    assert phases == ["preprocess_ms", "transfer_ms", "forward_ms", "output_ms", "output_ms"]


def test_cost_timing_syncs_each_device_phase_and_retains_scope():
    ticks = iter(np.arange(100, dtype=float) * .001)
    syncs = []
    result = cost_capture.measure_encoder_batch(
        StubEncoder(), RGB, BOXES, clock=lambda: next(ticks), synchronize=lambda: syncs.append("sync"),
    )
    sample = result.measurement
    assert len(syncs) == 3  # Before the batch, and after transfer and forward.
    assert sample.crops == 2
    assert sample.scheduler_ms == sample.queue_ms == 0
    assert sample.preprocess_ms == pytest.approx(2.)  # Box packing and encoder preprocessing.
    assert sample.transfer_ms == pytest.approx(1.)
    assert sample.forward_ms == pytest.approx(1.)
    assert result.wrapper_ms > 0
    assert sample.total_ms == pytest.approx(result.wall_ms)


def test_uninstrumented_encoder_cannot_emit_a_measured_sample():
    encoder = SimpleNamespace(batch_size=4, encode_phases=lambda _rgb, boxes, _phase: boxes[:, :2])
    with pytest.raises(ValueError, match="every measured cost phase"):
        cost_capture.measure_encoder_batch(encoder, RGB, BOXES)


def test_cold_frames_are_disjoint_from_each_cost_bin():
    frames = [(Frame("road", i, f"{i}.png", i / 5, RGB), BOXES[:count])
              for i, count in enumerate([2, 2, 1, 2, 1, 1])]
    measure = lambda _image, boxes: _timed(len(boxes))
    records, evidence, scan = cost_capture._capture_samples(
        iter(frames), bins=(1, 2), samples_per_bin=2, warmup_per_bin=1, seed=19, measure=measure,
    )
    assert [item.crops for item in records] == [2, 2, 1, 1]
    assert [item["frame"]["index"] for item in evidence] == [1, 3, 4, 5]
    assert scan["selected_role_frames_scanned"] == 6
    assert len(scan["warmup_source_sha256"]) == 64
    with pytest.raises(ValueError, match="Insufficient distinct"):
        cost_capture._capture_samples(
            iter(frames[:4]), bins=(1, 2), samples_per_bin=2, warmup_per_bin=1, seed=19, measure=measure,
        )


def test_certified_local_replay_emits_usable_crop_phase_ledger(tmp_path, monkeypatch):
    source = tmp_path / "sequence"
    source.mkdir()
    for index in range(23):
        Image.fromarray(RGB).save(source / f"{index:03d}.png")
    detector = tmp_path / "detector.pt"
    encoder = tmp_path / "appearance.pt"
    detector.write_bytes(b"fixture detector identity")
    encoder.write_bytes(b"fixture appearance identity")
    config = tmp_path / "config.json"
    write_json(config, {"detector": {"weights": detector.name}, "encoder_checkpoint": encoder.name,
                        "tracker": {"feature_batch_size": 4}})

    def fixed_detector(*_):
        return SimpleNamespace(predict=lambda frames, _resolution: [
            [Detection(BOXES[0], .9, 0), Detection(BOXES[1], .1, 0)] for _ in frames
        ])

    cache_file = tmp_path / "detections.jsonl"
    cache_detections(Namespace(source=source, source_kind="sequence", output=cache_file), load_config(config),
                     detector_factory=fixed_detector)
    monkeypatch.setattr(cost_capture, "create_encoder", lambda _config: StubEncoder())
    args = Namespace(config=config, source=source, source_kind="sequence", cache=cache_file,
                     cache_pin=cache_file.with_suffix(".jsonl.pin.json"), split_policy=None, role=None,
                     bins=[1], samples_per_bin=20, warmup_per_bin=3, output=tmp_path / "measurements.json")
    report = cost_capture.capture_cost(args)
    ledger = read_json(args.output)
    assert report["samples"] == 20 and ledger["scope"] == cost_capture.CAPTURE_SCOPE
    assert ledger["protocol"] == cost_capture.CAPTURE_PROTOCOL and ledger["kind"] == "measured"
    assert ledger["sample_counts"] == [[1, 20]]
    assert ledger["sample_evidence"][0]["frame"]["index"] == 3
    assert {row["eligible_crops"] for row in ledger["sample_evidence"]} == {1}
    assert all(sample["scheduler_ms"] == sample["queue_ms"] == 0 for sample in ledger["measurements"])
    assert ledger["metadata"]["unmeasured_fields"] == ["scheduler_ms", "queue_ms"]
    from drivesense.v2.__main__ import profile_cost

    calibrated = Namespace(config=config, measurements=args.output, kind="measured", output=tmp_path / "cost.json")
    profile_cost(calibrated)
    profile = CostProfile.from_dict(read_json(calibrated.output))
    assert profile.estimate(1) > 0 and profile.estimate(2) is None
    assert profile.scope == cost_capture.CAPTURE_SCOPE and len(profile.capture_sha256) == 64
    ledger["sample_evidence"][1]["frame"] = ledger["sample_evidence"][0]["frame"]
    broken = tmp_path / "duplicate.json"
    write_json(broken, ledger)
    with pytest.raises(ValueError, match="duplicate cost capture"):
        profile_cost(Namespace(config=config, measurements=broken, kind="measured", output=tmp_path / "wrong.json"))
    args.output = tmp_path / "insufficient.json"
    args.bins = [1, 2]
    with pytest.raises(ValueError, match="Insufficient distinct"):
        cost_capture.capture_cost(args)
    assert not args.output.exists()
