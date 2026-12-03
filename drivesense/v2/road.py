"""Causal, optional drivable-area context and a small frozen-feature learning path."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from ..datasets.common import atomic_file, digest_file, file_name


ROAD_PROTOCOL = "drivesense-drivable-context-v1"
ROAD_SPATIAL_CONTRACT = "full-image-stretch-v1"
INDEX_PROTOCOL = "drivesense-bdd-drivable-index-v1"
HEAD_PROTOCOL = "drivesense-frozen-drivable-head-v1"
PATCH_PROTOCOL = "drivesense-road-frozen-patches-v1"
KEYFRAME_IDENTITY = "bdd100k-keyframe-10s"
CLASSES = ("direct", "alternative", "background")
CANONICAL_LABEL_SCHEMA = CLASSES
IGNORE_INDEX = 255
SOURCE_LABEL_SCHEMAS = {
    "bdd100k-drivable-2020": {
        "dataset_version": "bdd100k-2020",
        "source_labels": {0: "direct", 1: "alternative", 2: "background"},
        "label_remapping": {0: 0, 1: 1, 2: 2},
        "ignore_index": IGNORE_INDEX,
    },
    "bdd100k-drivable-2018": {
        "dataset_version": "bdd100k-2018",
        "source_labels": {0: "background", 1: "direct", 2: "alternative"},
        "label_remapping": {0: 2, 1: 0, 2: 1},
        "ignore_index": IGNORE_INDEX,
    },
}
ROLES = ("train", "development", "calibration", "final")


def road_schema_contract(source_label_schema: str) -> dict:
    """Return the explicit, auditable schema contract for a supported BDD drivable mask release."""
    if not isinstance(source_label_schema, str) or source_label_schema not in SOURCE_LABEL_SCHEMAS:
        supported = ", ".join(sorted(SOURCE_LABEL_SCHEMAS))
        raise ValueError(
            f"Unsupported or undeclared source_label_schema '{source_label_schema}'. "
            f"Explicitly specify one of: {supported}"
        )
    spec = SOURCE_LABEL_SCHEMAS[source_label_schema]
    return {
        "dataset_version": spec["dataset_version"],
        "source_label_schema": source_label_schema,
        "canonical_label_schema": list(CANONICAL_LABEL_SCHEMA),
        "source_labels": {str(k): v for k, v in spec["source_labels"].items()},
        "label_remapping": {str(k): int(v) for k, v in spec["label_remapping"].items()},
        "ignore_index": int(spec["ignore_index"]),
    }


def remap_road_mask(mask: np.ndarray, source_label_schema: str) -> np.ndarray:
    """Remap raw BDD drivable mask IDs into canonical (direct=0, alternative=1, background=2, ignore=255)."""
    road_schema_contract(source_label_schema)
    arr = np.asarray(mask)
    if arr.ndim != 2 or min(arr.shape) < 1:
        raise ValueError("Road mask must be a nonempty 2D integer array")
    if np.any(~np.isin(arr, (0, 1, 2, IGNORE_INDEX))):
        raise ValueError("unexpected BDD drivable mask class ID")
    mapping = SOURCE_LABEL_SCHEMAS[source_label_schema]["label_remapping"]
    if mapping == {0: 0, 1: 1, 2: 2}:
        return arr.astype(np.uint8, copy=True)
    remapped = np.full(arr.shape, IGNORE_INDEX, dtype=np.uint8)
    for src, dst in mapping.items():
        remapped[arr == src] = dst
    return remapped


def _digest(path):
    return digest_file(Path(path))["sha256"]


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _path(root, relative):
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()) or not candidate.is_file():
        raise ValueError(f"missing or out-of-root road artifact: {relative}")
    return candidate


def _write(path, row):
    with atomic_file(path) as handle:
        json.dump(row, handle, sort_keys=True, allow_nan=False, indent=2)
        handle.write("\n")


@dataclass(frozen=True)
class RoadFeatures:
    status: str
    reason: str | None = None
    direct: float = 0.0
    alternative: float = 0.0
    boundary: float = 0.0
    confidence: float = 0.0
    age: float | None = None

    def vector(self):
        """Missing context is distinct from a confident background observation."""
        return (float(self.status == "valid"), self.direct, self.alternative, self.boundary, self.confidence)


@dataclass(frozen=True)
class RoadAlignment:
    """Inverse map from target image pixels to source image pixels, externally verified."""

    target_frame: int
    target_shape: tuple[int, int]
    target_rgb_sha256: str
    source_rgb_sha256: str
    target_to_source: tuple[tuple[float, float, float], ...]
    evidence_sha256: str

    def __post_init__(self):
        _sha(self.evidence_sha256)
        _sha(self.target_rgb_sha256)
        _sha(self.source_rgb_sha256)
        matrix = np.array(self.target_to_source, dtype=float)
        if (self.target_frame < 0 or len(self.target_shape) != 2 or min(self.target_shape) < 1
                or matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or np.linalg.cond(matrix) > 1e8):
            raise ValueError("invalid target image or spatial alignment transform")
        object.__setattr__(self, "target_shape", tuple(self.target_shape))
        object.__setattr__(self, "target_to_source", tuple(map(tuple, matrix)))


@dataclass(frozen=True, eq=False)
class RoadContext:
    sequence: str
    frame_index: int
    timestamp: float  # Acquisition seconds on this sequence's clock.
    image_shape: tuple[int, int]
    probabilities: np.ndarray  # H x W x [direct, alternative, background].
    model_sha256: str
    source_rgb_sha256: str
    confidence: float = 1.0
    max_age: float = 0.0
    alignment: RoadAlignment | None = None

    def __post_init__(self):
        _sha(self.model_sha256)
        _sha(self.source_rgb_sha256)
        probs = np.asarray(self.probabilities, dtype=np.float32)
        if (not self.sequence or self.frame_index < 0 or len(self.image_shape) != 2 or min(self.image_shape) < 1
                or not all(isfinite(value) for value in (self.timestamp, self.confidence, self.max_age))
                or not 0 <= self.confidence <= 1 or self.max_age < 0
                or probs.ndim != 3 or probs.shape[-1] != len(CLASSES) or min(probs.shape[:2]) < 1
                or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1))
                or not np.allclose(probs.sum(axis=-1), 1, atol=1e-4)):
            raise ValueError("invalid road probability or evidence metadata")
        if self.alignment and (
            self.alignment.target_frame <= self.frame_index
            or self.alignment.source_rgb_sha256 != self.source_rgb_sha256
        ):
            raise ValueError("spatial alignment must identify this source and a succeeding target")
        # Backed by immutable bytes, including when a caller tries setflags(write=True).
        object.__setattr__(self, "probabilities", np.frombuffer(probs.tobytes(), dtype=np.float32).reshape(probs.shape))
        object.__setattr__(self, "image_shape", tuple(self.image_shape))

    def _target(self, sequence, frame_index, timestamp, image_shape, rgb_sha256):
        if sequence != self.sequence:
            return "different_sequence", None
        if not isfinite(timestamp) or timestamp < self.timestamp or frame_index < self.frame_index:
            return "future_or_invalid", None
        if timestamp - self.timestamp > self.max_age:
            return "expired", None
        if frame_index == self.frame_index:
            if image_shape == self.image_shape and timestamp == self.timestamp and rgb_sha256 == self.source_rgb_sha256:
                return None, np.eye(3)
            return "source_frame_mismatch", None
        transform = self.alignment
        if (transform is None or transform.target_frame != frame_index or transform.target_shape != image_shape
                or transform.target_rgb_sha256 != rgb_sha256):
            return "unverified_alignment", None
        return None, np.asarray(transform.target_to_source)

    def sample(self, box, *, sequence, frame_index, timestamp, image_shape, rgb_sha256=None):
        reason, inverse = self._target(sequence, frame_index, timestamp, tuple(image_shape[:2]), rgb_sha256)
        if reason:
            return RoadFeatures("unknown", reason)
        x1, y1, x2, y2 = (float(value) for value in box)
        if not all(isfinite(value) for value in (x1, y1, x2, y2)) or x1 >= x2 or y1 >= y2:
            return RoadFeatures("unknown", "invalid_box")
        # Sample a compact neighborhood around the projected bottom-center, inside the image.
        height, width = image_shape[:2]
        if x2 <= 0 or y2 <= 0 or x1 >= width or y1 >= height:
            return RoadFeatures("unknown", "outside_target")
        dx, dy = max(1, .08 * (x2 - x1)), max(1, .04 * (y2 - y1))
        bottom = min(y2, height - 1)
        samples = np.array([[(x1 + x2) / 2 + k * dx, bottom + j * dy, 1] for j in (0, -1) for k in (-1, 0, 1)])
        inside = (samples[:, 0] >= 0) & (samples[:, 0] < width) & (samples[:, 1] >= 0) & (samples[:, 1] < height)
        if not inside.any():
            return RoadFeatures("unknown", "outside_target")
        warped = samples[inside] @ inverse.T
        if np.any(np.abs(warped[:, 2]) < 1e-8):
            return RoadFeatures("unknown", "invalid_projection")
        coordinates = warped[:, :2] / warped[:, 2, None]
        source_h, source_w = self.image_shape
        x, y = coordinates.T
        inside = (x >= 0) & (x < source_w) & (y >= 0) & (y < source_h)
        if not inside.any():
            return RoadFeatures("unknown", "outside_source")
        ph, pw = self.probabilities.shape[:2]
        values = self.probabilities[(y[inside] * ph / source_h).astype(int), (x[inside] * pw / source_w).astype(int)]
        direct, alternative, _ = values.mean(axis=0)
        # Boundary proxy uses local drivable probability contrast, not a semantic boundary label.
        drivable = values[:, :2].sum(axis=1)
        age = timestamp - self.timestamp
        temporal_weight = exp(-age / self.max_age) if self.max_age else 1.0
        confidence = self.confidence * float(values.max(axis=1).mean()) * temporal_weight
        return RoadFeatures("valid", direct=float(direct), alternative=float(alternative),
                            boundary=float(np.ptp(drivable)), confidence=confidence, age=age)


SceneContext = RoadContext


class RoadReplay:
    """Read verified probability sidecars lazily. JSON paths are relative to the manifest."""

    def __init__(self, manifest):
        manifest = Path(manifest).resolve()
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("protocol") != ROAD_PROTOCOL or data.get("spatial_contract") != ROAD_SPATIAL_CONTRACT:
            raise ValueError("road context manifest protocol mismatch")
        self.root = manifest.parent
        self.sha256 = _digest(manifest)
        self.model_sha256 = _sha(data["model_sha256"])
        self.license_reference = data.get("license_reference", "")
        self.feature_model_sha256 = data.get("feature_model_sha256")
        if self.feature_model_sha256 is not None:
            _sha(self.feature_model_sha256)
        self.roles_sha256 = data.get("roles_sha256")
        if self.roles_sha256 is not None:
            _sha(self.roles_sha256)
        self.source_scope = data.get("source_scope")
        self.fit_videos = tuple(data.get("fit_videos", ()))
        if any(not isinstance(video, str) or not video for video in self.fit_videos):
            raise ValueError("road model fit video IDs must be nonempty strings")
        self.rows = {}
        for row in data["frames"]:
            source = row["frame_index"]
            alignment = RoadAlignment(**row["alignment"]) if "alignment" in row else None
            target = alignment.target_frame if alignment else source
            key = row["sequence"], target
            if key in self.rows:
                raise ValueError(f"duplicate target road frame: {key}")
            self.rows[key] = row, alignment

    @classmethod
    def load(cls, path):
        return cls(path)

    def require_confirmatory(self, evaluation_sequences, roles_sha256):
        _require_training_scope(self.root, self.source_scope, self.license_reference,
                                self.feature_model_sha256 or self.model_sha256,
                                self.fit_videos, self.roles_sha256, evaluation_sequences, roles_sha256)
    def at(self, sequence, frame_index, timestamp, image_shape, rgb_sha256=None):
        item = self.rows.get((sequence, frame_index))
        if item is None:
            return None
        row, alignment = item
        path = _path(self.root, row["probabilities"])
        if _digest(path) != _sha(row["probability_sha256"]):
            raise ValueError("road probability artifact digest mismatch")
        if alignment:
            evidence = _path(self.root, row["alignment_evidence"])
            if _digest(evidence) != alignment.evidence_sha256:
                raise ValueError("road alignment evidence digest mismatch")
        probabilities = np.load(path, allow_pickle=False)
        if not isinstance(probabilities, np.ndarray):
            probabilities.close()
            raise ValueError("road probabilities must be a single .npy array")
        result = RoadContext(sequence, row["frame_index"], row["timestamp"], tuple(row["image_shape"]),
                             probabilities, self.model_sha256, row["source_rgb_sha256"],
                             row.get("confidence", 1.0), row.get("max_age", 0.0), alignment)
        reason, _ = result._target(sequence, frame_index, timestamp, tuple(image_shape[:2]), rgb_sha256)
        return None if reason else result


@dataclass(frozen=True)
class FrozenPatchRoad:
    """Adapts a fixed RGB -> HxWxD patch provider to the deployable NumPy head."""

    head: "RoadHead"
    patch_features: Callable[[np.ndarray], np.ndarray]
    feature_model_sha256: str
    manifest: Path | None = None
    source_scope: dict | None = None
    license_reference: str = ""

    @property
    def model_sha256(self):
        return self.head.checkpoint_sha256

    def require_confirmatory(self, evaluation_sequences, roles_sha256):
        _require_training_scope(self.manifest.parent if self.manifest is not None else None, self.source_scope,
                                self.license_reference, self.feature_model_sha256, self.head.fit_videos,
                                self.head.roles_sha256, evaluation_sequences, roles_sha256)

    def __post_init__(self):
        if self.head.feature_model_sha256 != _sha(self.feature_model_sha256):
            raise ValueError("road head and frozen feature provider are incompatible")

    def __call__(self, rgb, *, sequence, frame_index, timestamp, rgb_sha256):
        probs = self.head.predict(self.patch_features(rgb))
        if self.head.checkpoint_sha256 is None:
            raise ValueError("publish the road head checkpoint before producing traceable context")
        return RoadContext(sequence, frame_index, timestamp, rgb.shape[:2], probs, self.head.checkpoint_sha256, rgb_sha256)


def _require_training_scope(root, source_scope, license_reference, source_hash, fit_videos,
                            fit_roles_sha256, evaluation_sequences, roles_sha256):
    if not fit_videos or fit_roles_sha256 != roles_sha256:
        raise ValueError("road context lacks permission or a verified disjoint training-video manifest")
    _, source_videos = _backbone_training_scope(root, source_scope, license_reference, source_hash)
    all_fit = (*fit_videos, *source_videos)
    if {v.casefold() for v in all_fit} & {v.casefold() for v in evaluation_sequences}:
        raise ValueError("road model training scope is not disjoint")


def _backbone_training_scope(root, source_scope, license_reference, source_hash):
    if (not isinstance(license_reference, str) or not license_reference.strip()
            or not isinstance(source_scope, dict) or root is None):
        raise ValueError("road context lacks permission or a verified disjoint training-video manifest")
    path = _path(root, source_scope["path"])
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != _sha(source_scope["sha256"]):
        raise ValueError("pretrained road model training membership changed")
    audited = json.loads(raw)
    if (audited.get("protocol") != "drivesense-road-source-scope-v1"
            or audited.get("model_sha256") != source_hash
            or not isinstance(audited.get("refinement_video_ids"), list) or not audited["refinement_video_ids"]
            or any(not isinstance(v, str) or not v for v in audited["refinement_video_ids"])):
        raise ValueError("pretrained road model has no audited fit scope")
    return raw, tuple(audited["refinement_video_ids"])


def _dino_manifest(backbone_manifest):
    root = Path(backbone_manifest).resolve()
    data = json.loads(root.read_text(encoding="utf-8"))
    if (data.get("protocol") != "drivesense-road-dino-adapter-v1"
            or data.get("backbone") not in ("dinov2", "dinov3")
            or type(data.get("width")) is not int or type(data.get("height")) is not int
            or min(data["width"], data["height"]) <= 0 or not data.get("license_reference")):
        raise ValueError("road DINO manifest needs model variant, positive size and applicable permission reference")
    model = (root.parent / data["model_dir"]).resolve()
    if not model.is_relative_to(root.parent) or not model.is_dir():
        raise ValueError("road model directory must be local to the manifest")
    artifact_files = {}
    for path in model.iterdir():
        if path.is_file() and (path.suffix in (".safetensors", ".bin") or path.name.endswith(".index.json")
                               or path.name in ("config.json", "preprocessor_config.json")):
            if not path.resolve().is_relative_to(model):
                raise ValueError("road model artifact leaves the registered snapshot")
            artifact_files[path.name] = _digest(path)
    if (not any(name.endswith(".safetensors") for name in artifact_files)
            or "config.json" not in artifact_files or any(name.endswith(".bin") for name in artifact_files)
            or artifact_files != data["files"]):
        raise ValueError("road model must present the pinned safetensors, index and config snapshots")
    contract = {"variant": data["backbone"], "width": data["width"], "height": data["height"],
                "spatial_contract": ROAD_SPATIAL_CONTRACT, "files": artifact_files, "precision": "fp32"}
    digest = sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return root, model, data, digest


def load_dino_patches(backbone_manifest, *, device="cpu", verified=None):
    """Load one explicitly authorized local backbone and preserve its full-image patch grid."""
    root, model_root, data, digest = _dino_manifest(backbone_manifest) if verified is None else verified
    from ..learning.foundation import load_foundation, normalization, token_layout
    from ..learning.appearance import torch_module

    torch = torch_module()
    spec = SimpleNamespace(backbone=data["backbone"], foundation_config=None, mode="frozen",
                           height=data["height"], width=data["width"])
    model, _, _, meta = load_foundation(spec, model_root)
    spec.foundation_config = meta
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)
    rows, columns, offset = token_layout(spec.height, spec.width, model.config)
    mean, std = (np.asarray(values, np.float32).reshape(1, 1, 3) for values in normalization(spec))

    def patch_features(rgb):
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("road frozen backbone expects an HxWx3 uint8 RGB image")
        image = Image.fromarray(rgb).resize((spec.width, spec.height), Image.Resampling.BILINEAR)
        normalized = (np.asarray(image, dtype=np.float32) / 255. - mean) / std
        tensor = torch.from_numpy(normalized.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.inference_mode():
            tokens = model(pixel_values=tensor).last_hidden_state
        if tokens.ndim != 3 or tokens.shape[:2] != (1, offset + rows * columns):
            raise ValueError("road DINO output does not match the registered patch geometry")
        return tokens[0, offset:].reshape(rows, columns, -1).float().cpu().numpy()

    return patch_features, digest


def load_live_road(head_path, backbone_manifest, *, device="cpu"):
    head = RoadHead.load(head_path)
    verified = _dino_manifest(backbone_manifest)
    root, _, data, digest = verified
    if digest != head.feature_model_sha256:
        raise ValueError("road head and backbone artifact identities differ")
    features, _ = load_dino_patches(backbone_manifest, device=device, verified=verified)
    return FrozenPatchRoad(head, features, digest, root, data.get("source_scope"), data["license_reference"])


def configured_road(options, device):
    if options.road_head:
        return load_live_road(options.road_head, options.road_backbone, device=device)
    return RoadReplay.load(options.road_replay) if options.road_replay else None


def frame_context(provider, rgb, sequence, frame_index, timestamp, *, rgb_sha256=None):
    """Return the exact-context record and its target-image sampling function."""
    from ..core import array_sha256

    if provider is None:
        return None, None
    identity = {"sequence": sequence, "frame_index": frame_index, "timestamp": timestamp,
                "rgb_sha256": rgb_sha256 or array_sha256(rgb)}
    if isinstance(provider, RoadReplay):
        context = provider.at(**identity, image_shape=rgb.shape[:2])
    else:
        context = provider(rgb, **identity)
    if context is None:
        return None, None
    return context, lambda box: context.sample(box, **identity, image_shape=rgb.shape[:2])


def _save_array(path, data):
    with atomic_file(path, binary=True) as handle:
        np.save(handle, data, allow_pickle=False)


def export_frozen_patches(index, dataset_root, backbone_manifest, output, *, device="cpu",
                          role="train", split_policy=None, video_map=None, extra_roles=None):
    """Export features for the chosen keyframe role with pixel and backbone identity."""
    path, root, output = Path(index), Path(dataset_root).resolve(), Path(output).resolve()
    if role not in ("train", "development") or (role == "development" and split_policy is None):
        raise ValueError("frozen road patches require train or an explicit development video policy")
    if split_policy is None and (video_map is not None or extra_roles is not None):
        raise ValueError("supplemental road roles need the primary video policy")
    data = (verified_road_index(path, root, split_policy, video_map=video_map, extra_roles=extra_roles)
            if split_policy is not None else json.loads(path.read_text(encoding="utf-8")))
    if output.exists() or data.get("protocol") != INDEX_PROTOCOL:
        raise ValueError("frozen patch extraction needs a versioned index and fresh output")
    features_root = output.with_suffix(".arrays")
    if features_root.exists():
        raise ValueError("road patch output directory already exists")
    samples = [sample for sample in data["samples"] if sample["role"] == role]
    if not samples:
        raise ValueError(f"road index has no {role} keyframes")
    verified = _dino_manifest(backbone_manifest)
    manifest_path, _, source, model_sha = verified
    manifest = {"protocol": PATCH_PROTOCOL, "spatial_contract": ROAD_SPATIAL_CONTRACT,
                "index_sha256": _digest(index), "feature_model_sha256": model_sha, "role": role, "videos": {}}
    source_scope_raw = None
    if role == "development":
        source_scope_raw, fit_videos = _backbone_training_scope(
            manifest_path.parent, source.get("source_scope"), source.get("license_reference"), model_sha,
        )
        if {row["video"].casefold() for row in samples} & {name.casefold() for name in fit_videos}:
            raise ValueError("road backbone training scope overlaps development video IDs")
        manifest.update(roles_sha256=data["split_policy_sha256"], frame_identity=KEYFRAME_IDENTITY,
                        backbone_manifest_sha256=_digest(manifest_path), license_reference=source["license_reference"])
    provider, actual_model = load_dino_patches(backbone_manifest, device=device, verified=verified)
    if model_sha != actual_model:
        raise ValueError("road frozen patch adapter differs from the verified backbone")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".road-patches-", dir=output.parent) as staging:
        arrays = Path(staging) / "arrays"
        for number, sample in enumerate(samples):
            image = _path(root, sample["image"])
            if _digest(image) != sample["image_sha256"]:
                raise ValueError("road keyframe changed after indexing")
            with Image.open(image) as handle:
                rgb = np.asarray(handle.convert("RGB"))
            features = provider(rgb)
            if features.ndim != 3 or min(features.shape) < 1 or not np.isfinite(features).all():
                raise ValueError("road backbone must produce nonempty finite frozen patches")
            file = arrays / f"{number:08d}.npy"
            _save_array(file, features)
            record = {"image_sha256": sample["image_sha256"], "sha256": _digest(file),
                      "patches": (features_root / file.name).relative_to(output.parent).as_posix()}
            if role == "development":
                record["image_shape"] = list(rgb.shape[:2])
            manifest["videos"][sample["video"]] = record
        if source_scope_raw is not None:
            scope = arrays / "source-scope.json"
            scope.write_bytes(source_scope_raw)
            manifest["source_scope"] = {
                "path": (features_root / scope.name).relative_to(output.parent).as_posix(), "sha256": _digest(scope),
            }
        if output.exists() or features_root.exists():
            raise ValueError("road patch output was created during feature export")
        arrays.rename(features_root)
        try:
            _write(output, manifest)
        except Exception:
            features_root.rename(arrays)
            raise
    return len(manifest["videos"])



def export_context(head, backbone_manifest, source, policy, output, *, role, device="cpu"):
    """Create an exact-image probability sidecar from an explicit non-final MOT role."""
    from ..core import array_sha256
    from ..datasets.partitions import load_policy, verified_membership
    from ..sources import source_frames

    source, policy, output = Path(source).resolve(), Path(policy), Path(output)
    if role not in ("train", "development") or output.exists():
        raise ValueError("Road context export requires a fresh train or development output")
    split = "train" if role == "train" else "val"
    if source.name != split or source.parent.name != "track":
        raise ValueError(f"Road context export uses original images/track/{split} frames")
    membership = load_policy(policy)
    verified_membership(source, membership, split)
    provider = load_live_road(head, backbone_manifest, device=device)
    policy_digest = _digest(policy)
    if role == "development":
        provider.require_confirmatory(membership[role], policy_digest)
    arrays = output.with_suffix(".arrays")
    if arrays.exists():
        raise ValueError("Road context output directory already exists")
    rows = []
    for frame in source_frames(str(source), "mot", fps=5, selected_sequences=membership[role]):
        rgb_sha = array_sha256(frame.image)
        context = provider(frame.image, sequence=frame.sequence, frame_index=frame.index,
                           timestamp=frame.timestamp, rgb_sha256=rgb_sha)
        prob = arrays / f"{len(rows):08d}.npy"
        _save_array(prob, context.probabilities)
        rows.append({"sequence": frame.sequence, "frame_index": frame.index, "timestamp": frame.timestamp,
                     "image_shape": list(frame.image.shape[:2]), "source_rgb_sha256": rgb_sha,
                     "probabilities": prob.relative_to(output.parent).as_posix(),
                     "probability_sha256": _digest(prob), "max_age": 0.})
    if not rows:
        raise ValueError("No images in the requested road export role")
    source_scope = None
    if provider.source_scope:
        original = _path(provider.manifest.parent, provider.source_scope["path"])
        check = _sha(provider.source_scope["sha256"])
        if _digest(original) != check:
            raise ValueError("Road model source scope digest mismatch")
        identity = arrays / "source-scope.json"
        with atomic_file(identity, binary=True) as handle:
            handle.write(original.read_bytes())
        source_scope = {"path": identity.relative_to(output.parent).as_posix(), "sha256": check}
    _write(output, {"protocol": ROAD_PROTOCOL, "spatial_contract": ROAD_SPATIAL_CONTRACT,
                    "model_sha256": provider.model_sha256, "feature_model_sha256": provider.feature_model_sha256,
                    "license_reference": provider.license_reference, "source_scope": source_scope,
                    "roles_sha256": provider.head.roles_sha256, "fit_videos": list(provider.head.fit_videos),
                    "frames": rows})
    return len(rows)


def _video_roles(split_policy):
    manifest = json.loads(Path(split_policy).read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("version") != 1
            or not {"train", "development", "final"} <= manifest.keys()):
        raise ValueError("video policy requires version 1 and train, development and final")
    role_by_video = {}
    for role in ROLES:
        values = manifest.get(role, [])
        if not isinstance(values, list):
            raise ValueError("road video policy roles need arrays of canonical video IDs")
        for value in values:
            if not isinstance(value, str) or value.strip() != value:
                raise ValueError("invalid canonical video ID")
            key = file_name(value, "canonical road video ID").casefold()
            if key in role_by_video:
                raise ValueError("road/track video roles overlap or contain duplicate IDs")
            role_by_video[key] = role
    return role_by_video


def _road_roles(split_policy, video_map, extra_roles):
    roles = _video_roles(split_policy)
    if extra_roles is not None:
        extras = _video_roles(extra_roles)
        if roles.keys() & extras.keys():
            raise ValueError("extra road roles must not reassign MOT videos")
        roles.update(extras)
    mapping = {} if video_map is None else json.loads(Path(video_map).read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise ValueError("road video map must pair keyframe stems with canonical video IDs")
    aliases = {file_name(key, "road keyframe stem").casefold(): file_name(value, "canonical road video ID")
               for key, value in mapping.items()}
    if len(aliases) != len(mapping):
        raise ValueError("road video map has duplicate keyframe stems")
    identity = {"split_policy_sha256": _digest(split_policy),
                "extra_roles_sha256": _digest(extra_roles) if extra_roles is not None else None,
                "video_map_sha256": _digest(video_map) if video_map is not None else None}
    return roles, aliases, identity


def _native_road_samples(root, roles, mapping):
    seen = set()
    for split in ("train", "val"):
        images = root / "images" / "100k" / split
        masks = root / "labels" / "drivable" / "masks" / split
        for label in sorted(masks.glob("*.png")):
            key = label.stem.casefold()
            video = mapping.get(key, label.stem)
            role = roles.get(video.casefold())
            if key in roles and role != roles[key]:
                raise ValueError("video alias cannot override an existing MOT split assignment")
            if role is None:
                continue  # Unresolved, never silently assigned to training.
            if split != "train" and role == "train":
                raise ValueError("predefined validation mask cannot enter a training role")
            image = images / (label.stem + ".jpg")
            if key in seen or video.casefold() in seen:
                raise ValueError(f"missing image or duplicate source video: {label.name}")
            seen.update((key, video.casefold()))
            native_image = image.relative_to(root).as_posix()
            native_mask = label.relative_to(root).as_posix()
            _path(root, native_image)
            _path(root, native_mask)
            yield {"video": video, "role": role, "frame_identity": KEYFRAME_IDENTITY,
                   "image": native_image, "mask": native_mask}


def verified_road_index(index, dataset_root, split_policy, *, video_map=None, extra_roles=None):
    """Verify completeness and identity of the indexed native keyframes without decoding them."""
    root = Path(dataset_root).resolve()
    roles, mapping, identity = _road_roles(split_policy, video_map, extra_roles)
    data = json.loads(Path(index).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("protocol") != INDEX_PROTOCOL
            or any(data.get(key) != value for key, value in identity.items())
            or not isinstance(data.get("samples"), list)):
        raise ValueError("road index policy, supplemental roles or video map digest differs")
    records = data["samples"]
    sample_rows = list(_native_road_samples(root, roles, mapping))
    if len(records) != len(sample_rows):
        raise ValueError("road index does not cover the native enrolled keyframes")
    for recorded, expected in zip(records, sample_rows):
        if (not isinstance(recorded, dict) or set(recorded) != {*expected, "image_sha256", "mask_sha256"}
                or {key: recorded[key] for key in expected} != expected):
            raise ValueError("road index row does not match the native keyframe and role")
        _sha(recorded["image_sha256"])
        _sha(recorded["mask_sha256"])
    if not any(row["role"] == "train" for row in records):
        raise ValueError("road index has no training keyframes")
    return data


def build_bdd_road_index(dataset_root, split_policy, output, *, video_map=None, extra_roles=None):
    """Index matched BDD100K keyframe/mask pairs. Only canonical video IDs may cross tasks.

    Explicit video maps document releases whose keyframe stem differs from the canonical video ID.
    Optional extra video roles may add IDs absent from MOT, but cannot reassign MOT videos.
    """
    root = Path(dataset_root).resolve()
    roles, mapping, identity = _road_roles(split_policy, video_map, extra_roles)
    rows = [{**row, "image_sha256": _digest(root / row["image"]), "mask_sha256": _digest(root / row["mask"])}
            for row in _native_road_samples(root, roles, mapping)]
    if not any(row["role"] == "train" for row in rows):
        raise ValueError("no training keyframes matched the video-level policy")
    data = {"protocol": INDEX_PROTOCOL, **identity, "samples": rows}
    _write(output, data)
    return data


def _softmax(logits):
    scores = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return scores / scores.sum(axis=-1, keepdims=True)


@dataclass(frozen=True, eq=False)
class RoadHead:
    weights: np.ndarray
    bias: np.ndarray
    feature_model_sha256: str
    index_sha256: str
    fit_videos: tuple[str, ...]
    roles_sha256: str
    checkpoint_sha256: str | None = None
    label_schema: dict | None = None

    def __post_init__(self):
        _sha(self.feature_model_sha256)
        _sha(self.index_sha256)
        _sha(self.roles_sha256)
        if self.checkpoint_sha256 is not None:
            _sha(self.checkpoint_sha256)
        object.__setattr__(self, "fit_videos", tuple(self.fit_videos))
        if not self.fit_videos or any(not isinstance(video, str) or not video for video in self.fit_videos):
            raise ValueError("road head needs training video provenance")
        weights, bias = np.asarray(self.weights, dtype=float), np.asarray(self.bias, dtype=float)
        if (weights.ndim != 2 or weights.shape[0] < 1 or weights.shape[1] != len(CLASSES) or bias.shape != (len(CLASSES),)
                or not np.isfinite(weights).all() or not np.isfinite(bias).all()):
            raise ValueError("invalid road head dimensions or coefficients")
        object.__setattr__(self, "weights", np.frombuffer(weights.tobytes(), dtype=float).reshape(weights.shape))
        object.__setattr__(self, "bias", np.frombuffer(bias.tobytes(), dtype=float))

    def predict(self, features):
        data = np.asarray(features, dtype=float)
        if data.ndim != 3 or data.shape[-1] != self.weights.shape[0] or not np.isfinite(data).all():
            raise ValueError("expected finite HxWxD frozen patch features compatible with the road head")
        return _softmax(data @ self.weights + self.bias).astype(np.float32)

    def save(self, output):
        payload = {
            "protocol": HEAD_PROTOCOL, "weights": self.weights.tolist(), "bias": self.bias.tolist(),
            "feature_model_sha256": self.feature_model_sha256, "index_sha256": self.index_sha256,
            "fit_videos": self.fit_videos, "roles_sha256": self.roles_sha256,
        }
        if self.label_schema is not None:
            payload["label_schema"] = self.label_schema
        _write(output, payload)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("protocol") != HEAD_PROTOCOL:
            raise ValueError("road head protocol mismatch")
        return cls(**data, checkpoint_sha256=_digest(path))


def permute_road_head(head: RoadHead, source_label_schema: str) -> RoadHead:
    """Permute output channels of a head fitted on raw source IDs into canonical channel order.

    Exact equivalence with retraining holds when the original fit used symmetric unweighted
    three-way cross-entropy with zero-mean/symmetric initialization and no runtime feedback.
    """
    contract = road_schema_contract(source_label_schema)
    mapping = SOURCE_LABEL_SCHEMAS[source_label_schema]["label_remapping"]
    # canonical index dst gets source channel src where mapping[src] == dst
    inverse = {dst: src for src, dst in mapping.items()}
    order = [inverse[dst] for dst in range(len(CLASSES))]
    weights = head.weights[:, order].copy()
    bias = head.bias[order].copy()
    provenance = {
        **contract,
        "channel_permutation_applied": True,
        "source_channel_order_for_canonical": order,
        "source_checkpoint_sha256": head.checkpoint_sha256,
    }
    return RoadHead(
        weights=weights,
        bias=bias,
        feature_model_sha256=head.feature_model_sha256,
        index_sha256=head.index_sha256,
        fit_videos=head.fit_videos,
        roles_sha256=head.roles_sha256,
        checkpoint_sha256=None,
        label_schema=provenance,
    )


def remap_confusion_matrix(confusion, source_label_schema: str) -> dict:
    """Re-index a 3x3 raw-ID confusion matrix C[gt, pred] into canonical (direct, alternative, background) order."""
    contract = road_schema_contract(source_label_schema)
    raw = np.asarray(confusion, dtype=np.int64)
    if raw.shape != (len(CLASSES), len(CLASSES)) or np.any(raw < 0):
        raise ValueError("Expected a nonnegative 3x3 confusion matrix")
    mapping = SOURCE_LABEL_SCHEMAS[source_label_schema]["label_remapping"]
    inverse = {dst: src for src, dst in mapping.items()}
    order = [inverse[dst] for dst in range(len(CLASSES))]
    canonical = raw[np.ix_(order, order)]
    total = int(canonical.sum())

    def _ratio(num, den):
        return float(num / den) if den else None

    regions = {}
    for index, name in enumerate((*CLASSES, "drivable")):
        labels = [index] if index < len(CLASSES) else [0, 1]
        inter = int(canonical[np.ix_(labels, labels)].sum())
        gt_px = int(canonical[labels, :].sum())
        pred_px = int(canonical[:, labels].sum())
        union = gt_px + pred_px - inter
        regions[name] = {
            "annotation_pixels": gt_px,
            "predicted_pixels": pred_px,
            "intersection_pixels": inter,
            "union_pixels": union,
            "iou": _ratio(inter, union),
        }
    class_ious = [regions[name]["iou"] for name in CLASSES if regions[name]["iou"] is not None]
    drivable_ious = [regions[name]["iou"] for name in CLASSES[:2] if regions[name]["iou"] is not None]
    return {
        "reinterpreted_from_source_schema": True,
        "schema_contract": contract,
        "source_channel_order_for_canonical": order,
        "confusion_labels": list(CLASSES),
        "confusion_ground_truth_by_prediction": canonical.tolist(),
        "annotated_pixels": total,
        "pixel_accuracy": _ratio(int(canonical.trace()), total),
        "mean_all_labeled_class_iou": _ratio(sum(class_ious), len(class_ious)),
        "mean_drivable_class_iou": _ratio(sum(drivable_ious), len(drivable_ious)),
        "merged_drivable_iou": regions["drivable"]["iou"],
        "regions": regions,
    }


def _road_training_samples(index, dataset_root, feature_manifest, *, source_label_schema="bdd100k-drivable-2020"):
    road_schema_contract(source_label_schema)
    index_path, feature_path = Path(index), Path(feature_manifest).resolve()
    data = json.loads(index_path.read_text(encoding="utf-8"))
    artifacts = json.loads(feature_path.read_text(encoding="utf-8"))
    if (data.get("protocol") != INDEX_PROTOCOL or artifacts.get("protocol") != PATCH_PROTOCOL
            or artifacts.get("spatial_contract") != ROAD_SPATIAL_CONTRACT):
        raise ValueError("road index or frozen patches protocol mismatch")
    if artifacts.get("role", "train") != "train":
        raise ValueError("road head fitting requires training-only frozen patches")
    if artifacts.get("index_sha256") != _digest(index_path):
        raise ValueError("frozen-patch data does not identify this road index")
    feature_model_sha = _sha(artifacts["feature_model_sha256"])
    root = Path(dataset_root).resolve()
    samples = tuple(sample for sample in data["samples"] if sample["role"] == "train")
    if not samples:
        raise ValueError("road index has no training keyframes")
    for sample in samples:
        video = sample["video"]
        pack = artifacts["videos"][video]
        image_path = _path(root, sample["image"])
        if pack["image_sha256"] != sample["image_sha256"] or _digest(image_path) != sample["image_sha256"]:
            raise ValueError("frozen patch input identity mismatch")
        mask_path = _path(root, sample["mask"])
        patch_path = _path(feature_path.parent, pack["patches"])
        if _digest(mask_path) != _sha(sample["mask_sha256"]) or _digest(patch_path) != _sha(pack["sha256"]):
            raise ValueError("road mask or frozen-patch digest mismatch")
        features = np.load(patch_path, allow_pickle=False)
        if not isinstance(features, np.ndarray):
            features.close()
            raise ValueError("frozen patches must be a single .npy array")
        if features.ndim != 3 or min(features.shape) < 1 or not np.isfinite(features).all():
            raise ValueError("expected nonempty, finite frozen HxWxD patches")
        with Image.open(image_path) as image:
            native = read_native_road_mask(mask_path, image.size, source_label_schema=source_label_schema)
        # Resize index values directly. Palette entries are semantic IDs, not RGB luminance.
        mask = np.asarray(Image.fromarray(native).resize((features.shape[1], features.shape[0]), Image.Resampling.NEAREST))
        yield video, feature_model_sha, _sha(data["split_policy_sha256"]), features, mask


def read_native_road_mask(mask_path, image_size, *, source_label_schema="bdd100k-drivable-2020"):
    """Load class IDs in registered image geometry and remap to canonical (direct, alternative, background)."""
    road_schema_contract(source_label_schema)
    with Image.open(mask_path) as image:
        if image.mode not in ("L", "P"):
            raise ValueError("use BDD indexed drivable masks, not colorized overlays")
        if image.size != image_size:
            raise ValueError("native BDD drivable mask dimensions differ from its image")
        mask = np.array(image)
    return remap_road_mask(mask, source_label_schema)


def fit_road_head(index, dataset_root, feature_manifest, *, output, epochs=4, rate=.03, seed=19,
                  source_label_schema="bdd100k-drivable-2020"):
    """Train a linear patch-area decoder with masked three-way cross entropy."""
    schema_contract = road_schema_contract(source_label_schema)
    if epochs < 1 or not isfinite(rate) or rate <= 0:
        raise ValueError("road head requires positive training epochs and learning rate")
    weights = bias = None
    rng = np.random.default_rng(seed)
    fit_videos = set()
    for _ in range(epochs):
        for video, model_sha, policy_sha, features, mask in _road_training_samples(
            index, dataset_root, feature_manifest, source_label_schema=source_label_schema,
        ):
            valid = mask < len(CLASSES)
            labels = mask[valid]
            if not len(labels):
                continue
            inputs = features[valid].astype(float)
            if weights is None:
                weights = rng.normal(0, .01, size=(inputs.shape[-1], len(CLASSES)))
                bias = np.zeros(len(CLASSES))
            if inputs.shape[-1] != weights.shape[0]:
                raise ValueError("inconsistent frozen road feature dimension")
            residual = _softmax(inputs @ weights + bias)
            residual[np.arange(len(labels)), labels] -= 1
            weights -= rate * inputs.T @ residual / len(labels)
            bias -= rate * residual.mean(axis=0)
            fit_videos.add(video)
    if weights is None:
        raise ValueError("road data has no unmasked pixels")
    head = RoadHead(weights, bias, model_sha, _digest(index), tuple(sorted(fit_videos)), policy_sha,
                    label_schema=schema_contract)
    head.save(output)
    return RoadHead.load(output)


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index")
    index.add_argument("--root", required=True, type=Path)
    index.add_argument("--video-policy", required=True, type=Path)
    index.add_argument("--video-map", type=Path)
    index.add_argument("--extra-video-roles", type=Path)
    index.add_argument("--output", required=True, type=Path)
    train = sub.add_parser("train-head")
    train.add_argument("--root", required=True, type=Path)
    train.add_argument("--index", required=True, type=Path)
    train.add_argument("--feature-manifest", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--source-label-schema", required=True, choices=tuple(sorted(SOURCE_LABEL_SCHEMAS)))
    train.add_argument("--epochs", default=4, type=int)
    train.add_argument("--rate", default=.03, type=float)
    train.add_argument("--seed", default=19, type=int)
    permute = sub.add_parser("permute-head")
    permute.add_argument("--head", required=True, type=Path)
    permute.add_argument("--source-label-schema", required=True, choices=tuple(sorted(SOURCE_LABEL_SCHEMAS)))
    permute.add_argument("--output", required=True, type=Path)
    patches = sub.add_parser("extract-patches")
    patches.add_argument("--root", required=True, type=Path)
    patches.add_argument("--index", required=True, type=Path)
    patches.add_argument("--backbone-manifest", required=True, type=Path)
    patches.add_argument("--output", required=True, type=Path)
    patches.add_argument("--device", default="cpu")
    patches.add_argument("--role", choices=("train", "development"), default="train")
    patches.add_argument("--video-policy", type=Path)
    patches.add_argument("--video-map", type=Path)
    patches.add_argument("--extra-video-roles", type=Path)
    context = sub.add_parser("export-context")
    for name in ("head", "backbone-manifest", "source", "policy", "output"):
        context.add_argument(f"--{name}", required=True, type=Path)
    context.add_argument("--role", choices=("train", "development"), required=True)
    context.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "index":
        result = build_bdd_road_index(args.root, args.video_policy, args.output,
                                      video_map=args.video_map, extra_roles=args.extra_video_roles)
        print(json.dumps({"samples": len(result["samples"]), "output": str(args.output)}))
    elif args.command == "extract-patches":
        videos = export_frozen_patches(args.index, args.root, args.backbone_manifest, args.output, device=args.device,
                                       role=args.role, split_policy=args.video_policy, video_map=args.video_map,
                                       extra_roles=args.extra_video_roles)
        print(json.dumps({"video_count": videos, "output": str(args.output)}))
    elif args.command == "export-context":
        count = export_context(args.head, args.backbone_manifest, args.source, args.policy, args.output,
                               role=args.role, device=args.device)
        print(json.dumps({"frames": count, "output": str(args.output)}))
    elif args.command == "permute-head":
        source_head = RoadHead.load(args.head)
        permuted = permute_road_head(source_head, args.source_label_schema)
        permuted.save(args.output)
        saved = RoadHead.load(args.output)
        print(json.dumps({"source_sha256": source_head.checkpoint_sha256,
                          "checkpoint_sha256": saved.checkpoint_sha256,
                          "source_label_schema": args.source_label_schema}))
    else:
        head = fit_road_head(args.index, args.root, args.feature_manifest, output=args.output,
                             epochs=args.epochs, rate=args.rate, seed=args.seed,
                             source_label_schema=args.source_label_schema)
        print(json.dumps({"fit_videos": len(head.fit_videos), "checkpoint_sha256": head.checkpoint_sha256,
                          "source_label_schema": args.source_label_schema}))


if __name__ == "__main__":
    main()
