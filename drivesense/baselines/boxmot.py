"""DriveSense-X AABB adapter for the BoxMOT v25.0.0 tracker API."""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from drivesense.tracking import Detection, Track


TRACKERS = (
    "bytetrack", "botsort", "ocsort", "deepocsort", "strongsort",
    "boosttrack", "hybridsort", "occluboost", "sfsort",
)


def _immutable(value):
    if isinstance(value, (tuple, list)):
        return tuple(_immutable(item) for item in value)
    return value


class BoxMOTTracker:
    """Use an upstream tracker with the same inputs as DriveSense-X."""

    def __init__(
        self,
        name: str,
        *,
        reid_weights: str | Path | None = None,
        device: str = "cpu",
        half: bool = False,
        parameters: dict | None = None,
        backend: str = "python",
        per_class: bool = False,
        history_length: int = 30,
        history_max_gap: float = 30.0,
    ):
        if name not in TRACKERS:
            raise ValueError(f"Unknown BoxMOT tracker: {name!r}. Choose from {TRACKERS}.")
        if history_length < 1 or not math.isfinite(history_max_gap) or history_max_gap <= 0:
            raise ValueError("BoxMOT display history length and maximum gap must be positive.")
        if reid_weights is not None:
            reid_weights = Path(reid_weights).resolve()
            if not reid_weights.is_file():
                raise FileNotFoundError(f"Missing local BoxMOT ReID weights: {reid_weights}")
        try:
            import boxmot
            from boxmot.trackers import TrackerSpec, create_tracker
        except ImportError as exc:
            raise RuntimeError("Install pinned BoxMOT v25.0.0 to use this baseline.") from exc
        if boxmot.__version__ != "25.0.0":
            raise RuntimeError(f"Expected BoxMOT 25.0.0, found {boxmot.__version__}.")
        options = tuple(sorted((key, _immutable(value)) for key, value in (parameters or {}).items()))
        self._tracker = create_tracker(
            TrackerSpec(name=name, backend=backend, per_class=per_class, options=options)
        )
        self._reid_configured = reid_weights is not None
        if self._reid_configured:
            self._configure_reid(reid_weights, device, half)
        self._history: dict[int, deque] = {}
        self._history_length = history_length
        self._history_max_gap = history_max_gap
        self._timestamp: float | None = None
        self._frame_index = 0

    def _configure_reid(self, weights: Path, device: str, half: bool) -> None:
        from boxmot.reid.specs import ReIDEncoderSpec

        if not self._tracker.capabilities.accepts_embeddings:
            raise ValueError("This BoxMOT tracker does not consume ReID embeddings.")
        suffix_backends = {".pt": "pytorch", ".onnx": "onnx", ".engine": "tensorrt", ".torchscript": "torchscript"}
        backend = suffix_backends.get(weights.suffix.lower())
        if backend is None:
            raise ValueError(f"Unsupported BoxMOT ReID artifact format: {weights.suffix}")
        self._tracker.configure_reid(
            ReIDEncoderSpec(backend=backend, artifact=str(weights), device=device, precision="fp16" if half else "fp32")
        )

    def reset(self) -> None:
        self._tracker.reset()
        self._history.clear()
        self._timestamp = None
        self._frame_index = 0

    def _inputs(self, detections: list[Detection], frame, encoder):
        dets = np.asarray(
            [(*d.bbox, d.confidence, d.class_id) for d in detections], dtype=np.float64
        ).reshape(-1, 6)
        if not detections or not self._tracker.capabilities.accepts_embeddings:
            return dets
        embeddings = [d.embedding for d in detections]
        missing = [index for index, value in enumerate(embeddings) if value is None]
        if missing and encoder is not None:
            if frame is None:
                raise ValueError("A frame is required for external ReID extraction.")
            values = np.asarray(encoder(frame, dets[missing, :4]), dtype=np.float32)
            if values.ndim != 2 or values.shape[0] != len(missing):
                raise ValueError("The external encoder must return one row per requested detection.")
            for index, embedding in zip(missing, values, strict=True):
                embeddings[index] = embedding
            missing = []
        if missing:
            if any(value is not None for value in embeddings):
                raise ValueError("BoxMOT requires aligned embeddings for the entire detection batch.")
            if not self._reid_configured and (
                self._tracker.requirements.embeddings or self._tracker.generates_embeddings
            ):
                raise ValueError("Supply explicit local ReID weights or an external encoder for this BoxMOT configuration.")
            return dets

        import torch
        from boxmot.structures import Boxes, Detections

        return Detections(
            geometry=Boxes(torch.as_tensor(dets[:, :4], dtype=torch.float32)),
            scores=torch.as_tensor(dets[:, 4], dtype=torch.float32),
            class_ids=torch.as_tensor(dets[:, 5], dtype=torch.int64),
            sample_id=str(self._frame_index),
            embeddings=torch.as_tensor(np.asarray(embeddings), dtype=torch.float32),
        )

    def update(self, detections: list[Detection], timestamp: float, frame=None, encoder=None) -> list[Track]:
        from drivesense.tracking import Track

        if not math.isfinite(timestamp) or (self._timestamp is not None and timestamp <= self._timestamp):
            raise ValueError("BoxMOT input timestamps must be finite and strictly increasing.")
        if frame is not None and (
            not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) <= 0
        ):
            raise ValueError("BoxMOT adapter expects a nonempty HWC RGB uint8 image.")
        inputs = self._inputs(detections, frame, encoder)
        upstream_frame = None if frame is None else np.ascontiguousarray(frame[..., ::-1])
        timestamp_options = {"timestamp_s": timestamp} if self._tracker.variable_dt else {}
        raw = self._tracker.update(inputs, upstream_frame, **timestamp_options)
        if isinstance(raw, np.ndarray):
            rows = ((row[:4], int(row[4]), float(row[5]), int(row[6])) for row in raw)
        else:
            rows = zip(
                raw.geometry.values.detach().cpu().tolist(),
                raw.track_ids.detach().cpu().tolist(),
                raw.scores.detach().cpu().tolist(),
                raw.class_ids.detach().cpu().tolist(),
                strict=True,
            )
        self._timestamp = timestamp
        self._frame_index += 1
        self._history = {
            key: values for key, values in self._history.items()
            if timestamp - values[-1][0] <= self._history_max_gap
        }
        results = []
        for bbox, track_id, confidence, class_id in rows:
            bounds = tuple(map(float, bbox))
            history = self._history.setdefault(track_id, deque(maxlen=self._history_length))
            history.append((timestamp, bounds))
            results.append(Track(track_id, bounds, confidence, class_id, tuple(history)))
        return results
