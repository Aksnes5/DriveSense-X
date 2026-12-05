from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from drivesense.cache_contract import detector_contract
from drivesense.core import load_config
from drivesense.datasets.common import read_json, write_json
from drivesense.v2.feature_assets import FeatureStore, identity
from scripts.phase0b.v24_baselines import prepare
from scripts.phase0b.v24_benchmark import verify_frozen_base


def feature_spec(**kwargs):
    authored = {"image_sha256": "a"*64, "bbox": (0, 0, 2, 2), "crop": np.zeros((2, 2, 3), dtype=np.uint8),
                "encoder": "synthetic", "weights_sha256": "b"*64, "projection_sha256": "c"*64,
                "preprocess": "fixed-letterbox", "precision": "fp32", "dimension": 2}
    return identity(**{**authored, **kwargs})


def test_feature_store_partial_hit_and_corruption_are_distinguished(tmp_path):
    store = FeatureStore(tmp_path)
    good, miss = feature_spec(), feature_spec(precision="fp16")
    path = store.put(good, [1, 0])
    assert path == store.put(good, [1, 0])
    results = store.lookup([good, miss])
    assert len(results["hits"]) == len(results["missing"]) == 1
    assert not results["corrupt"]
    assert np.array_equal(store.get(good), [1, 0])
    with pytest.raises(ValueError, match="already occupies"):
        store.put(good, [0, 1])
    bad = read_json(path)
    bad["vector_sha256"] = "0" * 64
    write_json(path, bad)
    assert len(store.lookup([good, miss])["corrupt"]) == 1
    with pytest.raises(ValueError, match="corrupt"):
        store.put(good, [1, 0])


def test_feature_identity_covers_crop_projection_and_normalization(tmp_path):
    store = FeatureStore(tmp_path)
    original = feature_spec()
    for changed in (feature_spec(crop=np.ones((2, 2, 3), dtype=np.uint8)),
                    feature_spec(bbox=(0, 1, 2, 3)), feature_spec(projection_sha256=None),
                    feature_spec(image_sha256="f"*64), feature_spec(normalization="none"),
                    feature_spec(weights_sha256="d"*64), feature_spec(preprocess="other"), feature_spec(dimension=3)):
        assert store.path(original) != store.path(changed)
    for vector in ([1, 1], [float("nan"), 0], [1]):
        with pytest.raises(ValueError):
            store.put(original, vector)


@pytest.mark.parametrize("baseline", ["bytetrack", "ocsort"])
def test_boxmot_baseline_preparation_reuses_detector_contract(tmp_path, baseline):
    base, out = tmp_path / "original.json", tmp_path / "baseline.json"
    source = tmp_path / "images/track/val"
    c = {"device": "cpu", "run_profile": "no-appearance", "event_audit": True,
         "tracker": {"association": "iou"}, "detector": {"resolution": 640, "confidence": .1, "class_space": "coco"}}
    write_json(base, c)
    prepare(base, source, baseline, out)
    args = Namespace(source=source, source_kind="mot")
    cfg = load_config(out)
    assert cfg.tracker_kind == baseline and cfg.run_profile == "baseline"
    assert not cfg.baseline_weights and not cfg.event_audit
    assert detector_contract(cfg, args) == detector_contract(load_config(base), args)


def test_production_b0_freezes_all_settings_except_device_and_local_weights(tmp_path):
    root = Path(__file__).resolve().parents[1]
    frozen = root / ("research_handoff/v2_1_phase0b_20261204/metrics/arms/e02-no-appearance-iou/"
                     "e02-no-appearance-iou.config.json")
    case = read_json(frozen)
    cfg = tmp_path / "base.json"
    case["device"] = "cpu"
    case["detector"]["weights"] = None
    write_json(cfg, case)
    verify_frozen_base(cfg)
    case["tracker"]["high_confidence"] = .65
    write_json(cfg, case)
    with pytest.raises(ValueError, match="frozen control"):
        verify_frozen_base(cfg)
