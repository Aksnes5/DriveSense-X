"""Mocked feature export and native held-out road semantics on synthetic keyframes."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.v2 import road
from drivesense.v2.road_semantic_audit import AUDIT_PROTOCOL, _score_keyframe, audit_road_semantics


def sha(path):
    return digest_file(path)["sha256"]


def native_pair(root, split, name, mask, intensity):
    rgb_path = root / "images" / "100k" / split / f"{name}.jpg"
    target = root / "labels" / "drivable" / "masks" / split / f"{name}.png"
    rgb_path.parent.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((*mask.shape, 3), intensity, dtype=np.uint8)).save(rgb_path)
    indexed = Image.frombytes("P", (mask.shape[1], mask.shape[0]), mask.astype(np.uint8).tobytes())
    palette = [255 - i % 256 for i in range(256 * 3)]
    indexed.putpalette(palette)
    indexed.save(target)
    return rgb_path, target


@pytest.fixture
def frozen_keyframes(tmp_path, monkeypatch):
    root = tmp_path / "bdd"
    policy = tmp_path / "roles.json"
    write_json(policy, {"version": 1, "train": ["fit-a"], "development": ["dev-night", "DEV-VOID"], "final": ["final-a"]})
    patch_labels = np.array([[0, 1], [2, 0]])
    native_mask = patch_labels.repeat(2, axis=0).repeat(2, axis=1)
    native_mask[-1, -1] = 255
    train, _ = native_pair(root, "train", "fit-a", native_mask, 25)
    night, night_mask = native_pair(root, "val", "dev-night", native_mask, 60)
    native_pair(root, "val", "dev-void", np.full_like(native_mask, 255), 110)
    native_pair(root, "val", "final-a", native_mask, 210)
    det_labels = root / "labels" / "det_20" / "det_val.json"
    write_json(det_labels, [{"name": night.name, "attributes": {"timeofday": "Night", "weather": "rainy"}},
                            {"name": "final-a.jpg", "attributes": {"timeofday": "daytime"}}])
    index = tmp_path / "index.json"
    road.build_bdd_road_index(root, policy, index)

    model_dir = tmp_path / "backbone"
    model_dir.mkdir()
    (model_dir / "snapshot.safetensors").write_bytes(b"mock-backbone-identity")
    write_json(model_dir / "config.json", {"fixture": True})
    backbone = tmp_path / "backbone.json"
    definition = {"protocol": "drivesense-road-dino-adapter-v1", "backbone": "dinov2",
                  "width": 16, "height": 16, "license_reference": "Synthetic fixture only", "model_dir": "backbone",
                  "files": {file.name: sha(file) for file in model_dir.iterdir()}}
    write_json(backbone, definition)
    model_sha = road._dino_manifest(backbone)[3]
    source_scope = tmp_path / "fit-scope.json"
    write_json(source_scope, {"protocol": "drivesense-road-source-scope-v1", "model_sha256": model_sha,
                              "refinement_video_ids": ["external-fit"]})
    definition["source_scope"] = {"path": source_scope.name, "sha256": sha(source_scope)}
    write_json(backbone, definition)
    arrays = np.eye(3, dtype=np.float32)[patch_labels]
    calls = []
    loader_calls = []

    def load_mock(manifest, *, device, verified):
        loader_calls.append((Path(manifest), device))

        def features(rgb):
            calls.append(int(rgb[0, 0, 0]))
            return arrays

        return features, verified[3]

    monkeypatch.setattr(road, "load_dino_patches", load_mock)
    head = tmp_path / "head.json"
    road.RoadHead(4. * np.eye(3), np.zeros(3), model_sha, sha(index), ("fit-a",), sha(policy)).save(head)
    patch_manifest = tmp_path / "development-patches.json"
    return SimpleNamespace(root=root, policy=policy, index=index, backbone=backbone, head=head, patches=patch_manifest,
                           calls=calls, loader_calls=loader_calls, train=train, night=night, night_mask=night_mask,
                           det_labels=det_labels, source_scope=source_scope, model_sha=model_sha)


def export(fixture, output=None):
    return road.export_frozen_patches(fixture.index, fixture.root, fixture.backbone, output or fixture.patches,
                                      role="development", split_policy=fixture.policy)


def audit(fixture, output=None, **kwargs):
    return audit_road_semantics(fixture.root, fixture.index, fixture.policy, fixture.patches, fixture.head,
                                output, **kwargs)


def test_development_export_audit_keeps_native_mask_and_condition_denominators(frozen_keyframes, tmp_path, monkeypatch):
    f = frozen_keyframes
    assert export(f) == 2
    assert f.calls == [60, 110]
    assert len(f.loader_calls) == 1
    extracted = read_json(f.patches)
    assert extracted["frame_identity"] == road.KEYFRAME_IDENTITY
    assert set(extracted["videos"]) == {"dev-night", "dev-void"}
    assert sha(f.patches.parent / extracted["source_scope"]["path"]) == sha(f.source_scope)

    def banned(*_args, **_kwargs):
        pytest.fail("held-out audit must not load the frozen backbone")

    monkeypatch.setattr(road, "load_dino_patches", banned)
    output = tmp_path / "reports" / "road.json"
    result = audit(f, output, with_conditions=True, boundary_tolerance_px=0, confidence_thresholds=(.5, .99))
    assert result == read_json(output)
    assert result["protocol"] == AUDIT_PROTOCOL and result["frame_identity"] == road.KEYFRAME_IDENTITY
    assert result["provenance"]["head_sha256"] == sha(f.head)
    assert result["provenance"]["feature_backbone_sha256"] == f.model_sha
    assert result["provenance"]["backbone_training_scope_sha256"] == sha(f.source_scope)
    m = result["metrics"]
    assert m["keyframes"] == 2 and m["keyframes_with_valid_pixels"] == 1
    assert m["annotated_pixels"] == 15 and m["void_pixels"] == 17
    assert m["confusion_ground_truth_by_prediction"] == [[7, 0, 0], [0, 4, 0], [0, 0, 4]]
    assert m["pixel_accuracy"] == m["mean_drivable_class_iou"] == m["regions"]["drivable"]["iou"] == 1.
    assert m["regions"]["drivable"]["boundary"]["f1"] == 1.
    assert 0. < m["calibration"]["multiclass_brier"] < .01
    assert m["calibration"]["top_label"]["ece"] == pytest.approx(1 - np.exp(4) / (np.exp(4) + 2))
    assert [row["coverage"] for row in m["selective_confidence"]] == [1., 0.]
    assert [row["risk"] for row in m["selective_confidence"]] == [0., None]
    cond = result["conditions"]
    assert cond["annotation_sha256_by_native_split"]["val"] == sha(f.det_labels)
    assert cond["keyframes_with_attribute_row"] == 1
    assert cond["cohorts"]["timeofday:night"]["annotated_pixels"] == 15
    assert cond["cohorts"]["timeofday:unknown"]["annotated_pixels"] == 0
    assert cond["cohorts"]["scene:unknown"]["keyframes"] == 2
    assert "timeofday:daytime" not in cond["cohorts"]


def test_boundary_tolerance_measures_shift_and_cannot_create_edges_across_void():
    mask = np.where(np.indices((5, 8))[1] < 3, 0, 2)
    pred = np.where(np.indices((5, 8))[1] < 4, 0, 2)
    probabilities = np.eye(3)[pred]
    exact = _score_keyframe(mask, probabilities, tolerance=0, thresholds=(.5,)).report()["regions"]["drivable"]
    tolerant = _score_keyframe(mask, probabilities, tolerance=1, thresholds=(.5,)).report()["regions"]["drivable"]
    assert exact["iou"] == tolerant["iou"] == .75
    assert exact["boundary"]["f1"] == .5
    assert tolerant["boundary"]["f1"] == 1.
    mask[:, 3] = 255
    void = _score_keyframe(mask, probabilities, tolerance=1, thresholds=(.5,)).report()["regions"]["drivable"]
    assert void["boundary"]["annotation_pixels"] == 0
    assert void["boundary"]["predicted_pixels"] == 0
    assert void["boundary"]["f1"] is None


def test_void_only_and_unsupported_region_do_not_create_metrics():
    probabilities = np.array([[[0., 0., 1.]]])
    region = _score_keyframe(np.full((4, 9), 255), probabilities, tolerance=3, thresholds=(.0,)).report()
    assert region["keyframes"] == 1 and region["keyframes_with_valid_pixels"] == 0
    assert region["void_pixels"] == 36 and region["annotated_pixels"] == 0
    assert region["regions"]["drivable"]["iou"] is None and region["pixel_accuracy"] is None
    assert region["calibration"]["top_label"] == {"bins": [], "ece": None}
    only_background = _score_keyframe(np.full((2, 2), 2), probabilities, tolerance=0, thresholds=(.9,)).report()
    assert only_background["mean_drivable_class_iou"] is None
    assert only_background["mean_all_labeled_class_iou"] == 1.
    assert only_background["calibration"]["multiclass_brier"] == 0.


def test_development_sources_must_be_disjoint_before_loading_or_writing(frozen_keyframes):
    f = frozen_keyframes
    source = read_json(f.source_scope)
    source["refinement_video_ids"] = ["DEV-NIGHT"]
    write_json(f.source_scope, source)
    manifest = read_json(f.backbone)
    manifest["source_scope"]["sha256"] = sha(f.source_scope)
    write_json(f.backbone, manifest)
    with pytest.raises(ValueError, match="overlaps development"):
        export(f)
    assert not f.loader_calls and not f.patches.exists() and not f.patches.with_suffix(".arrays").exists()


def test_incomplete_or_modified_development_assets_are_rejected(frozen_keyframes, tmp_path):
    f = frozen_keyframes
    export(f)
    provenance = read_json(f.patches)
    omitted = read_json(f.patches)
    omitted["videos"].pop("dev-night")
    write_json(f.patches, omitted)
    report = tmp_path / "unwritten.json"
    with pytest.raises(ValueError, match="complete native road index"):
        audit(f, report)
    write_json(f.patches, provenance)
    np.save(f.patches.parent / provenance["videos"]["dev-night"]["patches"], np.ones((2, 2, 3)))
    with pytest.raises(ValueError, match="frozen patch digest"):
        audit(f, report)
    assert not report.exists()


def test_pinned_keyframe_cannot_be_replaced_or_role_forged(frozen_keyframes):
    f = frozen_keyframes
    export(f)
    Image.fromarray(np.full((4, 4, 3), 180, dtype=np.uint8)).save(f.night)
    with pytest.raises(ValueError, match="input image identity"):
        audit(f)
    manifest = read_json(f.index)
    manifest["samples"] = [row for row in manifest["samples"] if row["video"] != "dev-night"]
    write_json(f.index, manifest)
    with pytest.raises(ValueError, match="cover the native enrolled keyframes"):
        audit(f)


def test_different_video_ids_do_not_hide_identical_training_rgb(frozen_keyframes):
    f = frozen_keyframes
    f.night.write_bytes(f.train.read_bytes())
    road.build_bdd_road_index(f.root, f.policy, f.index)
    road.RoadHead(np.eye(3), np.zeros(3), f.model_sha, sha(f.index), ("fit-a",), sha(f.policy)).save(f.head)
    export(f)
    with pytest.raises(ValueError, match="duplicates an image used to fit"):
        audit(f)


def test_native_mask_size_and_indices_are_checked_before_resizing(tmp_path):
    mask = tmp_path / "mask.png"
    Image.fromarray(np.array([[0, 1], [2, 255]], dtype=np.uint8)).save(mask)
    with pytest.raises(ValueError, match="dimensions differ"):
        road.read_native_road_mask(mask, (5, 5))
    Image.fromarray(np.array([[0, 3], [2, 255]], dtype=np.uint8)).save(mask)
    with pytest.raises(ValueError, match="class ID"):
        road.read_native_road_mask(mask, (2, 2))


def test_development_features_cannot_be_fit_as_a_training_manifest(frozen_keyframes, tmp_path):
    f = frozen_keyframes
    export(f)
    with pytest.raises(ValueError, match="training-only"):
        road.fit_road_head(f.index, f.root, f.patches, output=tmp_path / "unwritten-model.json")
