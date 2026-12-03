"""Audit a fixed drivable-area head on pinned BDD100K development keyframes."""

from argparse import ArgumentParser
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ..datasets.bdd100k import attributes, det_annotation, frames
from ..datasets.common import file_name, json_line, read_json, write_json
from .road import (
    CLASSES, KEYFRAME_IDENTITY, PATCH_PROTOCOL, ROAD_SPATIAL_CONTRACT, SOURCE_LABEL_SCHEMAS, RoadHead,
    _backbone_training_scope, _digest, _path, _sha, read_native_road_mask, road_schema_contract, verified_road_index,
)


AUDIT_PROTOCOL = "drivesense-bdd-road-semantic-audit-v1"
REGIONS = (*CLASSES, "drivable")
CONDITIONS = ("timeofday", "weather", "scene")
DEFAULT_THRESHOLDS = (.50, .70, .90)
CALIBRATION_BINS = 10


def _region_boundary(member, valid):
    """Mark both sides of interior four-neighbor transitions between labeled pixels."""
    boundary = np.zeros_like(valid)
    vertical = (member[1:, :] != member[:-1, :]) & valid[1:, :] & valid[:-1, :]
    horizontal = (member[:, 1:] != member[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    return boundary


def _boundary_counts(truth_member, predicted_member, valid, reliable, tolerance):
    truth = _region_boundary(truth_member, valid) & reliable
    predicted = _region_boundary(predicted_member, valid) & reliable
    truth_count, predicted_count = np.count_nonzero(truth), np.count_nonzero(predicted)
    if not truth_count or not predicted_count:
        return truth_count, predicted_count, 0, 0
    if tolerance == 0:
        hits = np.count_nonzero(truth & predicted)
        return truth_count, predicted_count, hits, hits
    truth_matched = np.count_nonzero(truth & (distance_transform_edt(~predicted) <= tolerance))
    predicted_matched = np.count_nonzero(predicted & (distance_transform_edt(~truth) <= tolerance))
    return truth_count, predicted_count, truth_matched, predicted_matched


def _reliability(probabilities, events):
    groups = np.minimum((probabilities * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    return np.column_stack((
        np.bincount(groups, minlength=CALIBRATION_BINS),
        np.bincount(groups, weights=probabilities, minlength=CALIBRATION_BINS),
        np.bincount(groups, weights=events, minlength=CALIBRATION_BINS),
    ))


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _report_reliability(bins):
    evaluated = int(bins[:, 0].sum())
    error = float(np.abs(bins[:, 1] - bins[:, 2]).sum())
    return {
        "ece": _ratio(error, evaluated),
        "bins": [
            {"lower": index / CALIBRATION_BINS, "upper": (index + 1) / CALIBRATION_BINS, "pixels": int(count),
             "mean_probability": _ratio(probability, count), "observed_fraction": _ratio(event, count)}
            for index, (count, probability, event) in enumerate(bins) if count
        ],
    }


@dataclass
class _Totals:
    thresholds: tuple[float, ...]
    keyframes: int = 0
    labeled_keyframes: int = 0
    void_pixels: int = 0
    tied_predictions: int = 0
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64))
    boundaries: np.ndarray = field(default_factory=lambda: np.zeros((len(REGIONS), 4), dtype=np.int64))
    top_label_bins: np.ndarray = field(default_factory=lambda: np.zeros((CALIBRATION_BINS, 3)))
    drivable_bins: np.ndarray = field(default_factory=lambda: np.zeros((CALIBRATION_BINS, 3)))
    multiclass_nll_sum: float = 0.
    multiclass_brier_sum: float = 0.
    drivable_brier_sum: float = 0.
    retained: np.ndarray = field(init=False)

    def __post_init__(self):
        self.retained = np.zeros((len(self.thresholds), 2), dtype=np.int64)

    def add(self, other):
        self.keyframes += other.keyframes
        self.labeled_keyframes += other.labeled_keyframes
        self.void_pixels += other.void_pixels
        self.tied_predictions += other.tied_predictions
        self.confusion += other.confusion
        self.boundaries += other.boundaries
        self.top_label_bins += other.top_label_bins
        self.drivable_bins += other.drivable_bins
        self.multiclass_nll_sum += other.multiclass_nll_sum
        self.multiclass_brier_sum += other.multiclass_brier_sum
        self.drivable_brier_sum += other.drivable_brier_sum
        self.retained += other.retained

    def report(self):
        total = int(self.confusion.sum())
        regions = {}
        for region, name in enumerate(REGIONS):
            labels = [region] if region < len(CLASSES) else [0, 1]
            intersections = int(self.confusion[np.ix_(labels, labels)].sum())
            annotated = int(self.confusion[labels, :].sum())
            predicted = int(self.confusion[:, labels].sum())
            union = annotated + predicted - intersections
            gt_boundaries, result_boundaries, gt_matched, result_matched = map(int, self.boundaries[region])
            precision = _ratio(result_matched, result_boundaries)
            recall = _ratio(gt_matched, gt_boundaries)
            f1 = (2 * precision * recall / (precision + recall) if precision and recall else
                  0. if gt_boundaries or result_boundaries else None)
            regions[name] = {
                "annotation_pixels": annotated, "predicted_pixels": predicted,
                "intersection_pixels": intersections, "union_pixels": union, "iou": _ratio(intersections, union),
                "boundary": {"annotation_pixels": gt_boundaries, "predicted_pixels": result_boundaries,
                             "matched_annotation_pixels": gt_matched, "matched_predicted_pixels": result_matched,
                             "precision": precision, "recall": recall, "f1": f1},
            }
        class_ious = [regions[name]["iou"] for name in CLASSES if regions[name]["iou"] is not None]
        drivable_ious = [regions[name]["iou"] for name in CLASSES[:2] if regions[name]["iou"] is not None]
        return {
            "keyframes": self.keyframes, "keyframes_with_valid_pixels": self.labeled_keyframes,
            "annotated_pixels": total, "void_pixels": self.void_pixels, "tied_predictions": self.tied_predictions,
            "confusion_labels": list(CLASSES), "confusion_ground_truth_by_prediction": self.confusion.tolist(),
            "pixel_accuracy": _ratio(self.confusion.trace(), total),
            "mean_all_labeled_class_iou": _ratio(sum(class_ious), len(class_ious)),
            "mean_drivable_class_iou": _ratio(sum(drivable_ious), len(drivable_ious)),
            "regions": regions,
            "calibration": {
                "multiclass_brier": _ratio(self.multiclass_brier_sum, total),
                "multiclass_nll": _ratio(self.multiclass_nll_sum, total),
                "top_label": _report_reliability(self.top_label_bins),
                "drivable_probability": {**_report_reliability(self.drivable_bins),
                                         "brier": _ratio(self.drivable_brier_sum, total)},
            },
            "selective_confidence": [
                {"minimum_confidence": threshold, "retained_pixels": int(count), "correct_pixels": int(correct),
                 "coverage": _ratio(count, total), "risk": _ratio(count - correct, count)}
                for threshold, (count, correct) in zip(self.thresholds, self.retained, strict=True)
            ],
        }


def _score_keyframe(mask, probabilities, *, tolerance, thresholds):
    """Rasterize the same floor-mapped patch coordinates used by the runtime sampler."""
    valid = mask < len(CLASSES)
    has_annotations = bool(valid.any())
    result = _Totals(thresholds, keyframes=1, labeled_keyframes=int(has_annotations),
                     void_pixels=mask.size - int(valid.sum()))
    if not has_annotations:
        return result
    height, width = mask.shape
    patch_rows, patch_columns = probabilities.shape[:2]
    yy = np.arange(height) * patch_rows // height
    xx = np.arange(width) * patch_columns // width
    raster = probabilities[yy[:, None], xx[None, :], :]
    labels = mask[valid].astype(np.int64)
    predictions = raster.argmax(axis=-1)
    picks = predictions[valid]
    valid_prob = raster[valid].astype(np.float64)
    result.confusion = np.bincount(labels * len(CLASSES) + picks, minlength=len(CLASSES) ** 2).reshape(
        len(CLASSES), len(CLASSES),
    )
    reliable = valid if tolerance == 0 or valid.all() else distance_transform_edt(valid) > tolerance
    for index in range(len(REGIONS)):
        truth_member = mask == index if index < len(CLASSES) else mask < 2
        predicted_member = predictions == index if index < len(CLASSES) else predictions < 2
        result.boundaries[index] = _boundary_counts(truth_member, predicted_member, valid, reliable, tolerance)
    true_probability = valid_prob[np.arange(len(labels)), labels]
    confidence = valid_prob.max(axis=1)
    correct = labels == picks
    result.tied_predictions = int(np.count_nonzero((valid_prob == confidence[:, None]).sum(axis=1) > 1))
    result.multiclass_brier_sum = float(max(0., np.einsum("ij,ij->", valid_prob, valid_prob)
                                          - 2. * true_probability.sum() + len(labels)))
    result.multiclass_nll_sum = float(-np.log(np.maximum(true_probability, 1e-7)).sum())
    result.top_label_bins = _reliability(confidence, correct)
    drivable_probability = np.clip(valid_prob[:, :2].sum(axis=1), 0., 1.)
    drivable = labels < 2
    result.drivable_brier_sum = float(np.square(drivable_probability - drivable).sum())
    result.drivable_bins = _reliability(drivable_probability, drivable)
    for index, threshold in enumerate(thresholds):
        retained = confidence >= threshold
        result.retained[index] = np.count_nonzero(retained), np.count_nonzero(retained & correct)
    return result


def _registered_artifacts(index, root, policy, feature_path, head_path, video_map, extra_roles):
    index_data = verified_road_index(index, root, policy, video_map=video_map, extra_roles=extra_roles)
    index_sha = _digest(index)
    roles_sha = index_data["split_policy_sha256"]
    fit = {row["video"].casefold(): row for row in index_data["samples"] if row["role"] == "train"}
    development = [row for row in index_data["samples"] if row["role"] == "development"]
    if not development:
        raise ValueError("road semantic audit requires indexed development keyframes")
    artifacts = read_json(feature_path)
    if (not isinstance(artifacts, dict) or artifacts.get("protocol") != PATCH_PROTOCOL
            or artifacts.get("spatial_contract") != ROAD_SPATIAL_CONTRACT or artifacts.get("role") != "development"
            or artifacts.get("frame_identity") != KEYFRAME_IDENTITY or artifacts.get("index_sha256") != index_sha
            or artifacts.get("roles_sha256") != roles_sha or not isinstance(artifacts.get("videos"), dict)
            or artifacts["videos"].keys() != {row["video"] for row in development}):
        raise ValueError("development frozen patches do not cover the complete native road index and role")
    head = RoadHead.load(head_path)
    head_fit = {video.casefold() for video in head.fit_videos}
    if (head.feature_model_sha256 != _sha(artifacts["feature_model_sha256"]) or head.index_sha256 != index_sha
            or head.roles_sha256 != roles_sha or len(head_fit) != len(head.fit_videos) or not head_fit <= fit.keys()):
        raise ValueError("road head does not identify this fixed backbone, road index and training role")
    _, source_videos = _backbone_training_scope(
        feature_path.parent, artifacts.get("source_scope"), artifacts.get("license_reference"), head.feature_model_sha256,
    )
    source_fit = {video.casefold() for video in source_videos}
    development_ids = {row["video"].casefold() for row in development}
    if source_fit & development_ids:
        raise ValueError("road backbone training scope overlaps development video IDs")
    fit_images = {fit[video]["image_sha256"] for video in head_fit}
    if fit_images & {row["image_sha256"] for row in development}:
        raise ValueError("a road development keyframe duplicates an image used to fit the head")
    _sha(artifacts["backbone_manifest_sha256"])
    provenance = {
        "road_index_sha256": index_sha, "split_policy_sha256": roles_sha,
        "video_map_sha256": index_data.get("video_map_sha256"),
        "extra_roles_sha256": index_data.get("extra_roles_sha256"),
        "feature_manifest_sha256": _digest(feature_path), "head_sha256": head.checkpoint_sha256,
        "feature_backbone_sha256": head.feature_model_sha256,
        "backbone_manifest_sha256": artifacts["backbone_manifest_sha256"],
        "backbone_training_scope_sha256": artifacts["source_scope"]["sha256"],
        "head_fit_videos": len(head_fit), "declared_backbone_fit_videos": len(source_fit),
        "backbone_license_reference": artifacts["license_reference"],
    }
    return development, head, artifacts["videos"], provenance


def _read_keyframe(row, root, entry, feature_root, seen, *, source_label_schema="bdd100k-drivable-2020"):
    image_path = _path(root, row["image"])
    mask_path = _path(root, row["mask"])
    with Image.open(image_path) as image:
        size = image.size
    if (entry["image_sha256"] != row["image_sha256"] or _digest(image_path) != row["image_sha256"]
            or entry.get("image_shape") != [size[1], size[0]]):
        raise ValueError("development frozen patch input image identity differs")
    if _digest(mask_path) != row["mask_sha256"]:
        raise ValueError("development native road mask digest differs")
    feature_path = _path(feature_root, entry["patches"])
    if feature_path in seen or _digest(feature_path) != _sha(entry["sha256"]):
        raise ValueError("development frozen patch digest differs or artifact was reused across keyframes")
    seen.add(feature_path)
    feature = np.load(feature_path, allow_pickle=False)
    if not isinstance(feature, np.ndarray):
        feature.close()
        raise ValueError("road semantic audit expects one frozen patch array per keyframe")
    if feature.ndim != 3 or min(feature.shape) < 1 or not np.issubdtype(feature.dtype, np.floating):
        raise ValueError("road semantic audit expects nonempty floating-point frozen patches")
    return read_native_road_mask(mask_path, size, source_label_schema=source_label_schema), feature


def _official_conditions(root, rows):
    """Read attributes only from exact 100K native keyframe names in each original split."""
    selected = {(Path(row["image"]).parent.name, Path(row["image"]).name.casefold()): row["video"] for row in rows}
    matches = {}
    digests = {}
    for split in sorted({key[0] for key in selected}):
        path = det_annotation(root, split)
        digests[split] = _digest(path)
        for frame in frames(path):
            name = file_name(frame.get("name"), "road keyframe detection attribute name")
            key = split, name.casefold()
            if key not in selected:
                continue
            if key in matches:
                raise ValueError("duplicate official road keyframe attributes")
            raw_video = frame.get("videoName")
            if raw_video is not None and raw_video not in (selected[key], Path(name).stem):
                raise ValueError("official road keyframe attributes identify a different video")
            raw = attributes(frame)
            labels = {}
            for condition in CONDITIONS:
                value = raw.get(condition)
                normalized = value.strip().casefold() if isinstance(value, str) else ""
                labels[condition] = normalized if normalized not in ("", "unknown", "undefined") else "unknown"
            matches[key] = labels
    return matches, digests


def audit_road_semantics(dataset_root, index, policy, feature_manifest, head, output=None, *, video_map=None,
                         extra_roles=None, with_conditions=False, boundary_tolerance_px=3,
                         confidence_thresholds=DEFAULT_THRESHOLDS, source_label_schema="bdd100k-drivable-2020"):
    """Evaluate the known fixed head at original keyframe resolution without loading a backbone."""
    schema_contract = road_schema_contract(source_label_schema)
    if type(boundary_tolerance_px) is not int or boundary_tolerance_px < 0:
        raise ValueError("road boundary tolerance must be a nonnegative integer pixel radius")
    thresholds = tuple(confidence_thresholds)
    if (not thresholds or any(type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1
                              for value in thresholds)
            or tuple(sorted(set(thresholds))) != thresholds):
        raise ValueError("road confidence thresholds must be unique and increasing in [0, 1]")
    if output is not None and Path(output).exists():
        raise ValueError("road semantic audit needs a fresh report path")
    root = Path(dataset_root).resolve()
    feature_path = Path(feature_manifest).resolve()
    samples, road_head, patches, provenance = _registered_artifacts(
        Path(index), root, Path(policy), feature_path, Path(head), video_map, extra_roles,
    )
    condition_rows, condition_digests = _official_conditions(root, samples) if with_conditions else ({}, {})
    totals = _Totals(thresholds)
    groups = {}
    inventory = []
    seen_features = set()
    for sample in samples:
        key = sample["video"]
        artifact = patches[key]
        mask, features = _read_keyframe(
            sample, root, artifact, feature_path.parent, seen_features,
            source_label_schema=source_label_schema,
        )
        probabilities = road_head.predict(features)
        if not np.isfinite(probabilities).all():
            raise ValueError("fixed road head produced nonfinite probabilities")
        score = _score_keyframe(mask, probabilities, tolerance=boundary_tolerance_px, thresholds=thresholds)
        totals.add(score)
        image = Path(sample["image"])
        condition = condition_rows.get((image.parent.name, image.name.casefold()))
        if with_conditions:
            for name in CONDITIONS:
                group = name + ":" + (condition.get(name, "unknown") if condition is not None else "unknown")
                if group not in groups:
                    groups[group] = _Totals(thresholds)
                groups[group].add(score)
        inventory.append({"video": key, "image_sha256": sample["image_sha256"],
                          "mask_sha256": sample["mask_sha256"], "frozen_patch_sha256": artifact["sha256"],
                          "annotated_pixels": int(score.confusion.sum()), "condition_labels": condition})
    report = {
        "protocol": AUDIT_PROTOCOL, "role": "development", "frame_identity": KEYFRAME_IDENTITY,
        "statistical_unit": "native annotated keyframe pixels, pooled counts",
        "status": "scored" if totals.labeled_keyframes else "no_valid_annotations",
        "settings": {"road_spatial_contract": ROAD_SPATIAL_CONTRACT, "void_label": 255,
                     "label_schema": schema_contract,
                     "head_label_schema": road_head.label_schema,
                     "boundary_match_tolerance_native_px": boundary_tolerance_px,
                     "confidence_thresholds": list(thresholds), "calibration_bins": CALIBRATION_BINS},
        "provenance": provenance, "metrics": totals.report(),
        "conditions": {"enabled": with_conditions, "annotation_sha256_by_native_split": condition_digests,
                       "keyframes_with_attribute_row": len(condition_rows),
                       "cohorts": {key: value.report() for key, value in sorted(groups.items())}},
        "keyframes": inventory,
    }
    if output is not None:
        write_json(Path(output), report)
    return report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "index", "policy", "feature-manifest", "head", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-label-schema", required=True, choices=tuple(sorted(SOURCE_LABEL_SCHEMAS)))
    parser.add_argument("--video-map", type=Path)
    parser.add_argument("--extra-video-roles", type=Path)
    parser.add_argument("--with-conditions", action="store_true", help="Use exact native BDD detection keyframe attributes")
    parser.add_argument("--boundary-tolerance-px", type=int, default=3)
    parser.add_argument("--confidence-threshold", action="append", type=float)
    args = parser.parse_args(argv)
    try:
        report = audit_road_semantics(args.root, args.index, args.policy, args.feature_manifest, args.head, args.output,
                                      video_map=args.video_map, extra_roles=args.extra_video_roles,
                                      with_conditions=args.with_conditions, boundary_tolerance_px=args.boundary_tolerance_px,
                                      confidence_thresholds=args.confidence_threshold or DEFAULT_THRESHOLDS,
                                      source_label_schema=args.source_label_schema)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json_line({"protocol": report["protocol"], "status": report["status"],
                     "source_label_schema": args.source_label_schema,
                     "keyframes": report["metrics"]["keyframes"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
