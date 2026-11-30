"""Tracking data boundaries. Rectangles are half-open pixel xyxy and time is in seconds."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np


Box = tuple[float, float, float, float]


def validated_box(value: Sequence[float]) -> Box:
    if len(value) != 4:
        raise ValueError("A box must contain four xyxy coordinates")
    coordinates = tuple(float(component) for component in value)
    if not all(isfinite(component) for component in coordinates):
        raise ValueError("Box coordinates must be finite")
    x1, y1, x2, y2 = coordinates
    if x2 <= x1 or y2 <= y1:
        raise ValueError("A box must have positive width and height")
    return coordinates


def unit_embedding(value) -> np.ndarray:
    """Convert a nonzero finite vector to a read-only float32 unit vector."""
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError("An embedding must be a nonempty finite vector")
    norm = np.linalg.norm(array.astype(np.float64))
    if norm == 0:
        raise ValueError("An embedding must be nonzero")
    result = (array.astype(np.float64) / norm).astype(np.float32)
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class Detection:
    bbox: Box
    confidence: float
    class_id: int
    embedding: np.ndarray | None = None
    quality: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "bbox", validated_box(self.bbox))
        confidence = float(self.confidence)
        if not 0 <= confidence <= 1:
            raise ValueError("Detection confidence must be in [0, 1]")
        if type(self.class_id) is bool or not isinstance(self.class_id, (int, np.integer)) or self.class_id < 0:
            raise ValueError("Class ID must be a nonnegative integer")
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "class_id", int(self.class_id))
        if self.embedding is not None:
            object.__setattr__(self, "embedding", unit_embedding(self.embedding))
        if self.quality is not None:
            quality = float(self.quality)
            if not 0 <= quality <= 1:
                raise ValueError("Feature quality must be in [0, 1]")
            object.__setattr__(self, "quality", quality)


@dataclass(frozen=True)
class Track:
    track_id: int
    bbox: Box
    confidence: float
    class_id: int
    history: tuple[tuple[float, Box], ...] = ()


@dataclass(frozen=True)
class InferenceBudget:
    max_features: int | None = None
    batch_size: int = 32

    def __post_init__(self):
        if self.max_features is not None and (
            type(self.max_features) is not int or self.max_features < 0
        ):
            raise ValueError("Feature budget must be a nonnegative integer or None")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Feature batch size must be a positive integer")


@dataclass
class RuntimeMetrics:
    frames: int = 0
    detections: int = 0
    feature_calls: int = 0
    features_extracted: int = 0
    supplied_embeddings: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    @property
    def average_batch_size(self) -> float:
        return self.features_extracted / self.feature_calls if self.feature_calls else 0.0

    @property
    def cache_hit_rate(self) -> float:
        requests = self.cache_hits + self.cache_misses
        return self.cache_hits / requests if requests else 0.0
