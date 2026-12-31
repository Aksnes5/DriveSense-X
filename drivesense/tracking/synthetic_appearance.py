"""Synthetic appearance observations shared across tracker benchmark arms."""

from __future__ import annotations

import numpy as np

from .types import Detection, unit_embedding


def _key(box):
    # Both native and adaptive trackers send float32 crops to the encoder.
    return tuple(np.asarray(box, dtype=np.float32))


def appearance_bank(
    detections: list[Detection],
    source_ids: list[int | None],
    prototypes: dict[int, np.ndarray],
    *,
    seed: int,
    frame_index: int,
    dim: int,
    noise_std: float,
) -> dict[tuple, np.ndarray]:
    """Simulate each detection once, before running any tracker.

    The generator knows the actor that emitted each detection. Clutter receives
    independent noise even when overlapping an actor. The tracker only sees
    noisy unit vectors for the requested boxes, never IDs or prototypes.
    """
    rng = np.random.default_rng([seed, frame_index])
    bank = {}
    for det, source in zip(detections, source_ids, strict=True):
        base = prototypes.get(source)
        noise = rng.standard_normal(dim)
        vector = noise if base is None else base + noise_std * noise
        # Identical pixel crops must return identical features.
        bank.setdefault(_key(det.bbox), unit_embedding(vector))
    return bank


class SyntheticEncoder:
    """Count actual requests, independent of which other crops were selected."""

    def __init__(self, dim: int):
        self.dim = dim
        self.crops = 0
        self.bank = {}

    def __call__(self, _image, boxes):
        if not len(boxes):
            return np.empty((0, self.dim), dtype=np.float32)
        features = np.stack([self.bank[_key(b)] for b in boxes])
        self.crops += len(boxes)
        return features
