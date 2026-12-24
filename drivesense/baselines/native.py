"""Self-contained, auditable implementations of ByteTrack, OC-SORT and BoT-SORT.

These native baselines remove any brittle external tracker-version dependency while
consuming the exact same DriveSense-X ``Detection`` stream, ``MotionState`` Kalman
filter, Hungarian solver, and (for BoT-SORT) external appearance encoder callback so
that crop counts, latency, and TrackEval accuracy are strictly apples-to-apples.

References
----------
- ByteTrack: Zhang et al., ECCV 2022.
- OC-SORT: Cao et al., CVPR 2023.
- BoT-SORT: Aharon et al., arXiv:2206.14651, 2022.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any

import numpy as np

from ..tracking.association import assign, pairwise_iou
from ..tracking.motion import MotionState
from ..tracking.types import Box, Detection, RuntimeMetrics, Track, unit_embedding


NATIVE_BASELINES = ("native_bytetrack", "native_ocsort", "native_botsort")


def _box_center(box: Box) -> np.ndarray:
    return np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])], dtype=np.float64)


def _unit_direction(origin: Box, target: Box) -> np.ndarray | None:
    diff = _box_center(target) - _box_center(origin)
    norm = float(np.linalg.norm(diff))
    if norm < 1e-6:
        return None
    return diff / norm


def _cost_matrix_same_class(
    track_boxes: list[Box],
    track_classes: list[int],
    det_boxes: list[Box],
    det_classes: list[int],
    det_scores: list[float] | None = None,
    *,
    fuse_score: bool = False,
) -> np.ndarray:
    if not track_boxes or not det_boxes:
        return np.empty((len(track_boxes), len(det_boxes)), dtype=np.float64)
    ious = pairwise_iou(track_boxes, det_boxes)
    if fuse_score and det_scores is not None:
        scores = np.asarray(det_scores, dtype=np.float64)[None, :]
        sim = ious * scores
    else:
        sim = ious
    cost = 1.0 - sim
    same = np.asarray(track_classes)[:, None] == np.asarray(det_classes)[None, :]
    cost = np.where(same, cost, np.inf)
    return cost


@dataclass
class _BaselineTrack:
    track_id: int
    class_id: int
    confidence: float
    motion: MotionState
    created_at: float
    observed_at: float
    hits: int
    misses: int
    confirmed: bool
    last_obs: Box
    last_obs_t: float
    obs_history: deque[tuple[float, Box]]
    history: deque[tuple[float, Box]]
    embedding: np.ndarray | None = None

    def snapshot(self) -> Track:
        return Track(
            track_id=self.track_id,
            bbox=self.motion.bbox,
            confidence=self.confidence,
            class_id=self.class_id,
            history=tuple(self.history),
        )

    def update_embedding(self, vector: np.ndarray | None, alpha: float) -> None:
        if vector is None:
            return
        unit = unit_embedding(vector)
        if self.embedding is None:
            self.embedding = unit
        else:
            blended = alpha * self.embedding.astype(np.float64) + (1.0 - alpha) * unit.astype(np.float64)
            self.embedding = unit_embedding(blended)


class _BaseNativeTracker:
    """Shared lifecycle & Hungarian utilities for native MOT baselines."""

    def __init__(
        self,
        *,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.10,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        second_match_thresh: float = 0.50,
        unconfirmed_match_thresh: float = 0.70,
        max_lost_seconds: float = 1.5,
        min_hits: int = 1,
        history_length: int = 32,
        fuse_score: bool = True,
    ):
        if not 0.0 <= track_low_thresh <= track_high_thresh <= 1.0:
            raise ValueError("Confidence thresholds must satisfy 0 <= low <= high <= 1")
        if not 0.0 <= new_track_thresh <= 1.0:
            raise ValueError("new_track_thresh must be in [0, 1]")
        if not isfinite(max_lost_seconds) or max_lost_seconds <= 0:
            raise ValueError("max_lost_seconds must be finite and positive")
        if min_hits < 1 or history_length < 1:
            raise ValueError("min_hits and history_length must be positive")
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.new_track_thresh = float(new_track_thresh)
        self.match_thresh = float(match_thresh)
        self.second_match_thresh = float(second_match_thresh)
        self.unconfirmed_match_thresh = float(unconfirmed_match_thresh)
        self.max_lost_seconds = float(max_lost_seconds)
        self.min_hits = int(min_hits)
        self.history_length = int(history_length)
        self.fuse_score = bool(fuse_score)
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _BaselineTrack] = {}
        self._next_id = 1
        self._last_timestamp: float | None = None
        self.metrics = RuntimeMetrics()

    def _validate_step(self, detections: list[Detection], timestamp: float) -> float:
        ts = float(timestamp)
        if not isfinite(ts) or (self._last_timestamp is not None and ts < self._last_timestamp):
            raise ValueError("Baseline tracker timestamps must be finite and monotonic")
        dt = ts - self._last_timestamp if self._last_timestamp is not None else 0.0
        self._last_timestamp = ts
        self.metrics.frames += 1
        self.metrics.detections += len(detections)
        return dt

    def _predict_all(self, timestamp: float, dt: float, shift: tuple[float, float] | None = None) -> None:
        expired = [
            tid for tid, tr in self._tracks.items()
            if timestamp - tr.observed_at > self.max_lost_seconds
        ]
        for tid in expired:
            del self._tracks[tid]
        for tr in self._tracks.values():
            if shift is not None:
                tr.motion.translate(*shift)
            tr.motion.predict(dt)

    def _spawn(self, det: Detection, timestamp: float, embedding: np.ndarray | None = None) -> _BaselineTrack:
        tid = self._next_id
        self._next_id += 1
        confirmed = self.min_hits <= 1
        tr = _BaselineTrack(
            track_id=tid,
            class_id=det.class_id,
            confidence=det.confidence,
            motion=MotionState(det.bbox),
            created_at=timestamp,
            observed_at=timestamp,
            hits=1,
            misses=0,
            confirmed=confirmed,
            last_obs=det.bbox,
            last_obs_t=timestamp,
            obs_history=deque([(timestamp, det.bbox)], maxlen=8),
            history=deque([(timestamp, det.bbox)], maxlen=self.history_length),
            embedding=unit_embedding(embedding) if embedding is not None else None,
        )
        self._tracks[tid] = tr
        return tr

    def _commit_match(
        self,
        tr: _BaselineTrack,
        det: Detection,
        timestamp: float,
        *,
        embedding: np.ndarray | None = None,
        emb_alpha: float = 0.90,
        oru: bool = False,
    ) -> None:
        if oru and tr.misses > 0 and timestamp > tr.last_obs_t:
            # OC-SORT Observation-Centric Online Re-Update (ORU):
            # Re-interpolate linear trajectory across the occlusion gap so KF velocity
            # reflects actual displacement rather than stale pre-occlusion velocity.
            steps = max(1, min(tr.misses, 10))
            t0, b0 = tr.last_obs_t, np.asarray(tr.last_obs, dtype=np.float64)
            b1 = np.asarray(det.bbox, dtype=np.float64)
            step_dt = (timestamp - t0) / (steps + 1)
            tr.motion = MotionState(tr.last_obs)
            for k in range(1, steps + 1):
                tr.motion.predict(step_dt)
                frac = k / (steps + 1)
                interp = tuple(float(v) for v in ((1.0 - frac) * b0 + frac * b1))
                tr.motion.update(interp)
            tr.motion.predict(step_dt)
        tr.motion.update(det.bbox)
        tr.confidence = det.confidence
        tr.observed_at = timestamp
        tr.hits += 1
        tr.misses = 0
        if tr.hits >= self.min_hits:
            tr.confirmed = True
        tr.last_obs = det.bbox
        tr.last_obs_t = timestamp
        tr.obs_history.append((timestamp, det.bbox))
        tr.history.append((timestamp, det.bbox))
        if embedding is not None:
            tr.update_embedding(embedding, emb_alpha)

    def _split_detections(self, detections: list[Detection]) -> tuple[list[int], list[int]]:
        high, low = [], []
        for idx, det in enumerate(detections):
            if det.confidence >= self.track_high_thresh:
                high.append(idx)
            elif det.confidence >= self.track_low_thresh:
                low.append(idx)
        return high, low

    def _visible_outputs(self, matched_ids: set[int]) -> list[Track]:
        # Emit confirmed tracks observed on the current frame (standard MOT evaluation protocol).
        return [
            self._tracks[tid].snapshot()
            for tid in sorted(matched_ids)
            if tid in self._tracks and self._tracks[tid].confirmed
        ]


class NativeByteTrack(_BaseNativeTracker):
    """Canonical two-stage ByteTrack (Zhang et al., ECCV 2022) — zero appearance."""

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame: Any = None,
        encoder: Any = None,
        *,
        camera_shift: tuple[float, float] | None = None,
    ) -> list[Track]:
        dt = self._validate_step(detections, timestamp)
        self._predict_all(timestamp, dt, shift=camera_shift)
        high, low = self._split_detections(detections)

        confirmed_ids = [tid for tid, tr in self._tracks.items() if tr.confirmed]
        unconfirmed_ids = [tid for tid, tr in self._tracks.items() if not tr.confirmed]

        # Stage 1: confirmed (active + lost) tracks vs high-confidence detections
        cost1 = _cost_matrix_same_class(
            [self._tracks[tid].motion.bbox for tid in confirmed_ids],
            [self._tracks[tid].class_id for tid in confirmed_ids],
            [detections[i].bbox for i in high],
            [detections[i].class_id for i in high],
            [detections[i].confidence for i in high],
            fuse_score=self.fuse_score,
        )
        pairs1 = assign(cost1, self.match_thresh)
        matched_tracks: set[int] = set()
        matched_high: set[int] = set()
        for r, c in pairs1:
            tid, det_idx = confirmed_ids[r], high[c]
            self._commit_match(self._tracks[tid], detections[det_idx], timestamp)
            matched_tracks.add(tid)
            matched_high.add(det_idx)

        # Stage 2: remaining *active* (misses == 0) confirmed tracks vs low-confidence detections
        rem_active = [tid for tid in confirmed_ids if tid not in matched_tracks and self._tracks[tid].misses == 0]
        if rem_active and low:
            cost2 = _cost_matrix_same_class(
                [self._tracks[tid].motion.bbox for tid in rem_active],
                [self._tracks[tid].class_id for tid in rem_active],
                [detections[i].bbox for i in low],
                [detections[i].class_id for i in low],
                fuse_score=False,
            )
            for r, c in assign(cost2, self.second_match_thresh):
                tid, det_idx = rem_active[r], low[c]
                self._commit_match(self._tracks[tid], detections[det_idx], timestamp)
                matched_tracks.add(tid)

        # Stage 3: unconfirmed tracks vs remaining high detections
        rem_high = [i for i in high if i not in matched_high]
        if unconfirmed_ids and rem_high:
            cost3 = _cost_matrix_same_class(
                [self._tracks[tid].motion.bbox for tid in unconfirmed_ids],
                [self._tracks[tid].class_id for tid in unconfirmed_ids],
                [detections[i].bbox for i in rem_high],
                [detections[i].class_id for i in rem_high],
                [detections[i].confidence for i in rem_high],
                fuse_score=self.fuse_score,
            )
            for r, c in assign(cost3, self.unconfirmed_match_thresh):
                tid, det_idx = unconfirmed_ids[r], rem_high[c]
                self._commit_match(self._tracks[tid], detections[det_idx], timestamp)
                matched_tracks.add(tid)
                matched_high.add(det_idx)

        # Mark unmatched tracks as missed; drop unmatched unconfirmed tracks
        for tid in list(self._tracks):
            if tid not in matched_tracks:
                if not self._tracks[tid].confirmed:
                    del self._tracks[tid]
                else:
                    self._tracks[tid].misses += 1

        # Initialize new tracks from unmatched high detections
        for det_idx in high:
            if det_idx not in matched_high and detections[det_idx].confidence >= self.new_track_thresh:
                tr = self._spawn(detections[det_idx], timestamp)
                matched_tracks.add(tr.track_id)

        return self._visible_outputs(matched_tracks)


class NativeOCSORT(_BaseNativeTracker):
    """Canonical OC-SORT (Cao et al., CVPR 2023): OCM + OCR + ORU — zero appearance."""

    def __init__(
        self,
        *,
        inertia: float = 0.20,
        delta_t: int = 3,
        ocr_match_thresh: float = 0.70,
        use_byte: bool = True,
        **kwargs,
    ):
        if not 0.0 <= inertia <= 1.0 or delta_t < 1:
            raise ValueError("OC-SORT requires inertia in [0, 1] and delta_t >= 1")
        self.inertia = float(inertia)
        self.delta_t = int(delta_t)
        self.ocr_match_thresh = float(ocr_match_thresh)
        self.use_byte = bool(use_byte)
        super().__init__(**kwargs)

    def _track_velocity_dir(self, tr: _BaselineTrack) -> np.ndarray | None:
        if len(tr.obs_history) < 2:
            return None
        anchor_idx = max(0, len(tr.obs_history) - 1 - self.delta_t)
        return _unit_direction(tr.obs_history[anchor_idx][1], tr.last_obs)

    def _ocm_cost_matrix(self, track_ids: list[int], det_indices: list[int], detections: list[Detection]) -> np.ndarray:
        if not track_ids or not det_indices:
            return np.empty((len(track_ids), len(det_indices)), dtype=np.float64)
        base_cost = _cost_matrix_same_class(
            [self._tracks[tid].motion.bbox for tid in track_ids],
            [self._tracks[tid].class_id for tid in track_ids],
            [detections[i].bbox for i in det_indices],
            [detections[i].class_id for i in det_indices],
            fuse_score=False,
        )
        if self.inertia <= 0.0:
            return base_cost
        adjusted = base_cost.copy()
        for r, tid in enumerate(track_ids):
            tr = self._tracks[tid]
            vel = self._track_velocity_dir(tr)
            if vel is None:
                continue
            for c, det_idx in enumerate(det_indices):
                if not isfinite(adjusted[r, c]):
                    continue
                obs_dir = _unit_direction(tr.last_obs, detections[det_idx].bbox)
                if obs_dir is None:
                    continue
                cos_val = float(np.clip(np.dot(vel, obs_dir), -1.0, 1.0))
                angle_bonus = self.inertia * cos_val * detections[det_idx].confidence
                adjusted[r, c] = max(0.0, adjusted[r, c] - angle_bonus)
        return adjusted

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame: Any = None,
        encoder: Any = None,
        *,
        camera_shift: tuple[float, float] | None = None,
    ) -> list[Track]:
        dt = self._validate_step(detections, timestamp)
        self._predict_all(timestamp, dt, shift=camera_shift)
        high, low = self._split_detections(detections)

        all_ids = list(self._tracks)
        matched_tracks: set[int] = set()
        matched_high: set[int] = set()

        # Stage 1: OCM (IoU + observation-centric momentum) against high detections
        if all_ids and high:
            cost1 = self._ocm_cost_matrix(all_ids, high, detections)
            for r, c in assign(cost1, self.match_thresh):
                tid, det_idx = all_ids[r], high[c]
                self._commit_match(self._tracks[tid], detections[det_idx], timestamp, oru=True)
                matched_tracks.add(tid)
                matched_high.add(det_idx)

        # Stage 2 (BYTE extension): unmatched active tracks vs low detections
        if self.use_byte and low:
            rem_active = [tid for tid in all_ids if tid not in matched_tracks and self._tracks[tid].misses == 0]
            if rem_active:
                cost_low = _cost_matrix_same_class(
                    [self._tracks[tid].motion.bbox for tid in rem_active],
                    [self._tracks[tid].class_id for tid in rem_active],
                    [detections[i].bbox for i in low],
                    [detections[i].class_id for i in low],
                    fuse_score=False,
                )
                for r, c in assign(cost_low, self.second_match_thresh):
                    tid, det_idx = rem_active[r], low[c]
                    self._commit_match(self._tracks[tid], detections[det_idx], timestamp, oru=True)
                    matched_tracks.add(tid)

        # Stage 3: OCR (Observation-Centric Recovery) using last actual observed box
        rem_tracks = [tid for tid in all_ids if tid not in matched_tracks]
        rem_high = [i for i in high if i not in matched_high]
        if rem_tracks and rem_high:
            cost_ocr = _cost_matrix_same_class(
                [self._tracks[tid].last_obs for tid in rem_tracks],
                [self._tracks[tid].class_id for tid in rem_tracks],
                [detections[i].bbox for i in rem_high],
                [detections[i].class_id for i in rem_high],
                fuse_score=False,
            )
            for r, c in assign(cost_ocr, self.ocr_match_thresh):
                tid, det_idx = rem_tracks[r], rem_high[c]
                self._commit_match(self._tracks[tid], detections[det_idx], timestamp, oru=True)
                matched_tracks.add(tid)
                matched_high.add(det_idx)

        for tid in list(self._tracks):
            if tid not in matched_tracks:
                if not self._tracks[tid].confirmed:
                    del self._tracks[tid]
                else:
                    self._tracks[tid].misses += 1

        for det_idx in high:
            if det_idx not in matched_high and detections[det_idx].confidence >= self.new_track_thresh:
                tr = self._spawn(detections[det_idx], timestamp)
                matched_tracks.add(tr.track_id)

        return self._visible_outputs(matched_tracks)


class NativeBoTSORT(_BaseNativeTracker):
    """Canonical BoT-SORT (Aharon et al., 2022): CMC + ByteTrack + identical external ReID encoder."""

    def __init__(
        self,
        *,
        proximity_thresh: float = 0.50,
        appearance_thresh: float = 0.25,
        embedding_alpha: float = 0.90,
        use_reid: bool = True,
        feature_batch_size: int = 32,
        **kwargs,
    ):
        if not 0.0 <= proximity_thresh <= 1.0 or not 0.0 <= appearance_thresh <= 1.0:
            raise ValueError("BoT-SORT proximity_thresh and appearance_thresh must be in [0, 1]")
        if not 0.0 <= embedding_alpha <= 1.0 or feature_batch_size < 1:
            raise ValueError("Invalid BoT-SORT embedding_alpha or feature_batch_size")
        self.proximity_thresh = float(proximity_thresh)
        self.appearance_thresh = float(appearance_thresh)
        self.embedding_alpha = float(embedding_alpha)
        self.use_reid = bool(use_reid)
        self.feature_batch_size = int(feature_batch_size)
        super().__init__(**kwargs)

    def _extract_high_embeddings(
        self,
        detections: list[Detection],
        high: list[int],
        frame: Any,
        encoder: Any,
    ) -> dict[int, np.ndarray]:
        embeddings: dict[int, np.ndarray] = {}
        if not self.use_reid or not high:
            return embeddings
        missing = []
        for idx in high:
            if detections[idx].embedding is not None:
                embeddings[idx] = unit_embedding(detections[idx].embedding)
                self.metrics.supplied_embeddings += 1
            else:
                missing.append(idx)
        if missing and encoder is not None and frame is not None:
            encode = getattr(encoder, "encode", encoder)
            for start in range(0, len(missing), self.feature_batch_size):
                batch_idx = missing[start : start + self.feature_batch_size]
                boxes = np.asarray([detections[i].bbox for i in batch_idx], dtype=np.float32)
                vectors = np.asarray(encode(frame, boxes), dtype=np.float32)
                if vectors.ndim != 2 or vectors.shape[0] != len(batch_idx):
                    raise ValueError("BoT-SORT external encoder must return (N, D) embeddings")
                self.metrics.feature_calls += 1
                self.metrics.features_extracted += len(batch_idx)
                for idx, vec in zip(batch_idx, vectors, strict=True):
                    embeddings[idx] = unit_embedding(vec)
        return embeddings

    def _botsort_fused_cost(
        self,
        track_ids: list[int],
        det_indices: list[int],
        detections: list[Detection],
        embeddings: dict[int, np.ndarray],
    ) -> np.ndarray:
        iou_cost = _cost_matrix_same_class(
            [self._tracks[tid].motion.bbox for tid in track_ids],
            [self._tracks[tid].class_id for tid in track_ids],
            [detections[i].bbox for i in det_indices],
            [detections[i].class_id for i in det_indices],
            fuse_score=False,
        )
        if not self.use_reid or not embeddings or not track_ids or not det_indices:
            return iou_cost
        # BoT-SORT Eq. (9)-(10): d_hat_emb = 0.5*(1 - cos) gated by proximity_thresh & appearance_thresh;
        # C = min(d_iou, d_hat_emb).
        fused = iou_cost.copy()
        for r, tid in enumerate(track_ids):
            t_emb = self._tracks[tid].embedding
            if t_emb is None:
                continue
            for c, det_idx in enumerate(det_indices):
                d_iou = iou_cost[r, c]
                if not isfinite(d_iou):
                    continue
                d_emb_vec = embeddings.get(det_idx)
                if d_emb_vec is None or d_iou > self.proximity_thresh:
                    continue
                cos_dist = 0.5 * (1.0 - float(np.clip(np.dot(t_emb, d_emb_vec), -1.0, 1.0)))
                if cos_dist <= self.appearance_thresh:
                    fused[r, c] = min(d_iou, cos_dist)
        return fused

    def update(
        self,
        detections: list[Detection],
        timestamp: float,
        frame: Any = None,
        encoder: Any = None,
        *,
        camera_shift: tuple[float, float] | None = None,
    ) -> list[Track]:
        dt = self._validate_step(detections, timestamp)
        self._predict_all(timestamp, dt, shift=camera_shift)
        high, low = self._split_detections(detections)
        embeddings = self._extract_high_embeddings(detections, high, frame, encoder)

        confirmed_ids = [tid for tid, tr in self._tracks.items() if tr.confirmed]
        unconfirmed_ids = [tid for tid, tr in self._tracks.items() if not tr.confirmed]

        # Stage 1: BoT-SORT fused IoU + ReID cost against high detections
        cost1 = self._botsort_fused_cost(confirmed_ids, high, detections, embeddings)
        matched_tracks: set[int] = set()
        matched_high: set[int] = set()
        for r, c in assign(cost1, self.match_thresh):
            tid, det_idx = confirmed_ids[r], high[c]
            self._commit_match(
                self._tracks[tid], detections[det_idx], timestamp,
                embedding=embeddings.get(det_idx), emb_alpha=self.embedding_alpha,
            )
            matched_tracks.add(tid)
            matched_high.add(det_idx)

        # Stage 2: pure IoU matching for remaining active tracks vs low detections
        rem_active = [tid for tid in confirmed_ids if tid not in matched_tracks and self._tracks[tid].misses == 0]
        if rem_active and low:
            cost2 = _cost_matrix_same_class(
                [self._tracks[tid].motion.bbox for tid in rem_active],
                [self._tracks[tid].class_id for tid in rem_active],
                [detections[i].bbox for i in low],
                [detections[i].class_id for i in low],
                fuse_score=False,
            )
            for r, c in assign(cost2, self.second_match_thresh):
                tid, det_idx = rem_active[r], low[c]
                self._commit_match(self._tracks[tid], detections[det_idx], timestamp)
                matched_tracks.add(tid)

        # Stage 3: unconfirmed tracks vs remaining high detections
        rem_high = [i for i in high if i not in matched_high]
        if unconfirmed_ids and rem_high:
            cost3 = _cost_matrix_same_class(
                [self._tracks[tid].motion.bbox for tid in unconfirmed_ids],
                [self._tracks[tid].class_id for tid in unconfirmed_ids],
                [detections[i].bbox for i in rem_high],
                [detections[i].class_id for i in rem_high],
                [detections[i].confidence for i in rem_high],
                fuse_score=self.fuse_score,
            )
            for r, c in assign(cost3, self.unconfirmed_match_thresh):
                tid, det_idx = unconfirmed_ids[r], rem_high[c]
                self._commit_match(
                    self._tracks[tid], detections[det_idx], timestamp,
                    embedding=embeddings.get(det_idx), emb_alpha=self.embedding_alpha,
                )
                matched_tracks.add(tid)
                matched_high.add(det_idx)

        for tid in list(self._tracks):
            if tid not in matched_tracks:
                if not self._tracks[tid].confirmed:
                    del self._tracks[tid]
                else:
                    self._tracks[tid].misses += 1

        for det_idx in high:
            if det_idx not in matched_high and detections[det_idx].confidence >= self.new_track_thresh:
                tr = self._spawn(detections[det_idx], timestamp, embedding=embeddings.get(det_idx))
                matched_tracks.add(tr.track_id)

        return self._visible_outputs(matched_tracks)


def create_native_baseline(name: str, parameters: dict | None = None) -> _BaseNativeTracker:
    params = dict(parameters or {})
    if name == "native_bytetrack":
        return NativeByteTrack(**params)
    if name == "native_ocsort":
        return NativeOCSORT(**params)
    if name == "native_botsort":
        return NativeBoTSORT(**params)
    raise ValueError(f"Unknown native baseline tracker: {name!r}. Choose from {NATIVE_BASELINES}.")
