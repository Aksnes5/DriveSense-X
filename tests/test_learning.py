"""Synthetic CPU tests for appearance sampling and association scoring."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from drivesense.learning.association import appearance_observations, association_metrics
from drivesense.learning import association
from drivesense.learning.appearance import AppearanceSpec, make_backbone
from drivesense.learning.data import CropSample, CrossFrameBatches, crop_box, preprocess, read_samples
from drivesense.learning.retrieval import reid_metrics


def sample(sequence, identity, frame, *, occluded=False):
    return CropSample(
        f"images/track/val/{sequence}/{frame}.jpg", sequence, identity, frame, frame * 0.2,
        (0.5, 0.5, 6.0, 9.2), "car", occluded, "rainy", "night",
    )


def test_sequence_scoped_cross_frame_batches_are_reproducible():
    samples = [
        sample(sequence, "42", frame)
        for sequence in ("first", "second", "third")
        for frame in (0, 2, 8)
    ]
    batches = CrossFrameBatches(samples, 3, 2, 3, 42)
    first = list(batches)
    assert first == list(batches)
    assert len(first) == 1
    ids = set()
    for anchor, positive in zip(first[0][::2], first[0][1::2], strict=True):
        assert samples[anchor].key == samples[positive].key
        assert samples[positive].frame_index - samples[anchor].frame_index == 2
        ids.add(samples[anchor].key)
    assert len(ids) == 3


def test_reid_index_rejects_wrong_split_and_path_traversal(tmp_path: Path):
    manifest = tmp_path / "train.jsonl"
    row = {
        "split": "train", "image": "images/track/train/sequence/frame.jpg", "identity": ["sequence", "1"],
        "frame_index": 1, "time_seconds": 0.2, "bbox_xyxy": [0, 0, 1, 1], "category": "car",
    }
    manifest.write_text(json.dumps(row), encoding="utf-8")
    assert read_samples(manifest, "train")[0].key == ("sequence", "1")
    with pytest.raises(ValueError, match="Expected only val"):
        read_samples(manifest, "val")
    manifest.write_text(json.dumps({**row, "image": "images/track/train/sequence/../bad.jpg"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid relative image path"):
        read_samples(manifest, "train")


def test_crop_preprocessing_and_coordinate_clipping():
    assert crop_box((-5, 0.1, 3.9, 7.0), 10, 6) == (0, 0, 4, 6)
    with pytest.raises(ValueError, match="outside frame"):
        crop_box((12, 0, 14, 3), 10, 6)
    pixels = preprocess(Image.new("RGB", (4, 4), (255, 0, 0)), height=8, width=6)
    assert pixels.shape == (3, 8, 6)
    assert pixels.dtype == np.float32
    np.testing.assert_allclose(pixels[:, 0, 0], [2.2489083, -2.0357143, -1.8044444], rtol=1e-5)


def test_retrieval_metrics_report_coverage_and_condition_groups():
    samples = [sample("a", "7", 0), sample("a", "7", 2), sample("b", "7", 0)]
    features = np.array([[2, 0], [1, 0], [0, 1]])
    result = reid_metrics(features, samples)
    assert result["rank_1"] == result["mAP"] == 1.0
    assert result["coverage"] == 2 / 3
    assert result["by_condition"]["timeofday"]["night"]["evaluated_queries"] == 2


def test_association_metrics_ties_and_observation_noise():
    labels = np.array([0, 1, 0, 1])
    result = association_metrics(labels, np.array([0.1, 0.9, 0.2, 0.9]))
    assert result["roc_auc"] == result["average_precision"] == result["f1_at_0_5"] == 1.0
    tied = association_metrics(labels, np.array([0.5] * 4))
    assert tied["average_precision"] == tied["roc_auc"] == 0.5
    rows = [sample("a", "0", 0, occluded=False), sample("a", "1", 0, occluded=True)]
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    boxes, scores = appearance_observations(rows, frame, 0.1, np.random.default_rng(42))
    assert np.all((0 <= boxes) & (boxes <= 8))
    assert scores[0] > scores[1]


def test_mines_reproducible_tracker_pairs_using_synthetic_identity_labels(tmp_path, monkeypatch):
    from drivesense.tracking import ASSOCIATION_FEATURE_NAMES

    root = tmp_path / "raw"
    source = root / "images" / "track" / "train" / "sequence"
    source.mkdir(parents=True)
    rows = []
    for frame in range(3):
        image = source / f"{frame}.jpg"
        Image.new("RGB", (40, 25), (100, 120, 140)).save(image)
        for identity, offset in (("1", 0), ("2", 4)):
            rows.append({
                "split": "train", "image": image.relative_to(root).as_posix(),
                "identity": ["sequence", identity], "frame_index": frame, "time_seconds": frame / 5,
                "bbox_xyxy": [6 + offset, 5, 26 + offset, 20], "category": "car",
            })
    index = tmp_path / "index.jsonl"
    index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    checkpoint = tmp_path / "synthetic.pt"
    checkpoint.write_bytes(b"synthetic checkpoint identifier")
    monkeypatch.setattr(association, "load_checkpoint", lambda *_: {"train_sequences": []})
    monkeypatch.setattr(
        association, "load_appearance_encoder",
        lambda *_args, **_kwargs: lambda _frame, boxes: np.array([[1.0, 0.0]] * len(boxes)),
    )
    args = SimpleNamespace(
        root=root, index=index, split="train", checkpoint=checkpoint, output=tmp_path / "features.npz",
        device="cpu", precision="fp32", batch_size=8, observation_noise=0,
        negatives_per_positive=2, max_frames=0, seed=7,
    )
    metrics = association.build_association_data(args)
    assert metrics["positive_pairs"] > 0 and metrics["negative_pairs"] > 0
    features, labels, metadata = association.read_candidate_data(args.output, "train")
    assert features.shape == (len(labels), len(ASSOCIATION_FEATURE_NAMES))
    assert metadata["sequences"] == ["sequence"]
    association.build_association_data(args)
    second_features, second_labels, _ = association.read_candidate_data(args.output, "train")
    np.testing.assert_array_equal(features, second_features)
    np.testing.assert_array_equal(labels, second_labels)


def test_torch_metric_losses_and_association_shapes_when_installed():
    torch = pytest.importorskip("torch")
    from drivesense.learning.training import metric_losses

    features = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], requires_grad=True)
    contrastive, triplet = metric_losses(features, torch.tensor([0, 0, 1, 1]))
    assert torch.isfinite(contrastive)
    assert triplet.item() == 0
    (contrastive + triplet).backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert association.build_scorer(torch, 11, 16)(torch.zeros(3, 11)).shape == (3,)


def test_osnet_uses_the_public_model_namespace_without_downloading(monkeypatch):
    backbone = SimpleNamespace(feature_dim=512, conv4=object())
    classifier = object()

    def osnet(*, num_classes, pretrained):
        assert num_classes == 1 and not pretrained
        return backbone

    package = SimpleNamespace(models=SimpleNamespace(osnet_x1_0=osnet))
    monkeypatch.setitem(sys.modules, "torchreid", package)
    fake_torch = SimpleNamespace(nn=SimpleNamespace(Identity=lambda: classifier))
    actual, dimension, last_block, foundation = make_backbone(fake_torch, AppearanceSpec("osnet"), None)
    assert actual is backbone and actual.classifier is classifier
    assert dimension == 512 and last_block is backbone.conv4 and foundation is None
