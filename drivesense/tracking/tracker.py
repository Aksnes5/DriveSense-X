"""Stateful multi-object tracker with bounded memory and optional crop scheduling."""

from collections import deque
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from math import exp, isfinite

import numpy as np

from .association import (
    ASSOCIATION_FEATURE_NAMES,
    ASSOCIATION_MODES,
    AssociationCandidate,
    assign,
    feature_vector,
    fusion_cost,
    pairwise_iou,
)
from .memory import MEMORY_POLICIES, AppearanceMemory, MemoryItem
from .motion import MotionState
from .scheduling import SCHEDULER_POLICIES, FeaturePlan, Geometry, plan_features
from .temporal import temporal_pair
from .types import Detection, InferenceBudget, RuntimeMetrics, Track, unit_embedding


@dataclass(frozen=True)
class TrackerConfig:
    association: str = "heuristic"
    scheduler: str = "ambiguity"
    memory_policy: str = "diversity"
    high_confidence: float = .50
    low_confidence: float = .10
    min_iou: float = .06
    max_cost: float = .65
    low_max_cost: float = .52
    gate_threshold: float = 13.28
    ambiguity_margin: float = .18
    recovery_similarity: float = .82
    recovery_iou: float = .55
    max_lost_seconds: float = 1.5
    confirm_hits: int = 1
    history_size: int = 32
    memory_capacity: int = 6
    memory_half_life: float = 4.0
    memory_update_interval: float = 0.0
    min_feature_quality: float = .30
    memory_redundancy: float = .95
    memory_ema_alpha: float = .85
    memory_top_k: int = 3
    memory_write: str = "original"
    memory_pending_seconds: float = .6
    feature_interval: int = 3
    max_feature_age: float = 1.0
    max_features: int | None = None
    feature_batch_size: int = 32
    record_candidates: bool = True
    geometry_recovery: bool = False
    uncertainty_aware_geometry_recovery: bool = False
    random_crop_rate: float | None = None
    random_seed: int = 19

    def __post_init__(self):
        if self.association not in ASSOCIATION_MODES or self.scheduler not in SCHEDULER_POLICIES:
            raise ValueError("Unknown tracker association or scheduler policy")
        if self.memory_policy not in MEMORY_POLICIES:
            raise ValueError("Unknown tracker memory policy")
        if self.memory_write not in ("original", "confirm"):
            raise ValueError("Unknown memory write mode")
        if not 0 <= self.low_confidence <= self.high_confidence <= 1:
            raise ValueError("Confidence thresholds must be ordered in [0, 1]")
        probabilities = (
            self.min_iou, self.max_cost, self.low_max_cost, self.recovery_similarity, self.recovery_iou,
            self.min_feature_quality, self.memory_redundancy, self.memory_ema_alpha,
        )
        if not all(0 <= probability <= 1 for probability in probabilities):
            raise ValueError("Costs, quality and similarity thresholds must be in [0, 1]")
        positive = (
            self.gate_threshold, self.ambiguity_margin, self.max_lost_seconds,
            self.memory_half_life, self.max_feature_age, self.memory_pending_seconds,
        )
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError("Gating, age and ambiguity scales must be finite and positive")
        if not isfinite(self.memory_update_interval) or self.memory_update_interval < 0:
            raise ValueError("Memory update interval must be finite and nonnegative")
        counts = (self.confirm_hits, self.history_size, self.memory_capacity, self.memory_top_k, self.feature_interval)
        if not all(type(count) is int and count > 0 for count in counts):
            raise ValueError("History, memory, extraction interval and confirmation counts must be positive integers")
        InferenceBudget(self.max_features, self.feature_batch_size)
        if type(self.record_candidates) is not bool:
            raise ValueError("record_candidates must be a boolean")
        if type(self.geometry_recovery) is not bool or (self.geometry_recovery and self.association != "iou"):
            raise ValueError("Geometry recovery is a separate IoU-only control")
        if (type(self.uncertainty_aware_geometry_recovery) is not bool
                or (self.uncertainty_aware_geometry_recovery and not self.geometry_recovery)):
            raise ValueError("Uncertainty-aware recovery requires the B1 geometry control")
        if self.random_crop_rate is not None:
            if not isfinite(self.random_crop_rate) or not 0.0 <= self.random_crop_rate <= 1.0:
                raise ValueError("random_crop_rate must be finite in [0, 1]")
        if self.scheduler == "random_rate" and self.random_crop_rate is None:
            raise ValueError("scheduler='random_rate' requires an explicit random_crop_rate in [0, 1]")
        if type(self.random_seed) is not int or not 0 <= self.random_seed < 2**32:
            raise ValueError("random_seed must be a valid 32-bit unsigned integer")


class _TrackState:
    def __init__(self, track_id, detection, timestamp, config):
        self.track_id = track_id
        self.class_id = detection.class_id
        self.confidence = detection.confidence
        self.motion = MotionState(detection.bbox)
        self.memory = AppearanceMemory(
            policy=config.memory_policy, capacity=config.memory_capacity, half_life=config.memory_half_life,
            update_interval=config.memory_update_interval, min_quality=config.min_feature_quality,
            redundancy=config.memory_redundancy, ema_alpha=config.memory_ema_alpha, top_k=config.memory_top_k,
        )
        self.memory_banks = {}
        self.created_at = self.observed_at = timestamp
        self.hits = 1
        self.misses = 0
        self.history = deque([(timestamp, detection.bbox)], maxlen=config.history_size)

    def observe(self, detection, timestamp):
        self.motion.update(detection.bbox)
        self.confidence = detection.confidence
        self.observed_at = timestamp
        self.hits += 1
        self.misses = 0
        self.history.append((timestamp, detection.bbox))

    def snapshot(self):
        return Track(self.track_id, self.motion.bbox, self.confidence, self.class_id, tuple(self.history))


class AdaptiveTracker:
    """Associate RGB-frame detections with persistent tracks within one sequence.

    An encoder callable or its encode method receives an RGB HWC frame and a
    float32 (N,4) xyxy array and returns float embeddings of shape (N,D).
    A learned scorer callable receives float32 (N,F) features in the order
    ASSOCIATION_FEATURE_NAMES and returns same-identity probabilities (N,).
    """

    def __init__(self, config: TrackerConfig = TrackerConfig(), scorer=None, *, allow_heuristic_fallback=False):
        if config.association == "learned" and scorer is None and not allow_heuristic_fallback:
            raise ValueError("A learned association scorer is required")
        self.config = config
        self.scorer = scorer
        self.capture_temporal = 0
        self.reset()

    def reset(self):
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1
        self._last_timestamp: float | None = None
        self._embedding_dimension: int | None = None
        self._embedding_space = "primary"
        self._space_dimensions = {}
        self.metrics = RuntimeMetrics()
        self.last_debug: list[dict] = []
        self.last_candidates: list[AssociationCandidate] = []
        self.last_assignments: dict[int, int] = {}
        self.last_geometry_recovery = []
        self.last_detection_outcomes: dict[int, dict] = {}
        self.last_feature_candidates = 0
        self.last_feature_budget = None
        self.last_crop_counts = {}
        self.last_memory_events = []
        self.last_feature_plan = FeaturePlan((), {})
        self.learned_pairs = 0
        self.temporal_visual_pairs = 0
        self.last_temporal = {}
        self.online_stats = {
            "scored_pairs": 0, "accepted_pairs": 0, "rejected_pairs": 0, "new_tracks": 0,
            "missing_query_pairs": 0, "present_query_pairs": 0, "history_present_pairs": 0,
            "missing_with_history_pairs": 0, "missing_without_history_pairs": 0,
            "present_with_history_pairs": 0, "present_without_history_pairs": 0,
        }
        self._routing_ambiguity = 0.
        self._random_rng = np.random.default_rng(self.config.random_seed)
        self._random_rate_acc = [0.0]

    def routing_observation(self):
        """Prior-frame association statistics, independent of candidate logging."""
        active = tuple(self._tracks.values())
        return (
            self._routing_ambiguity,
            sum(track.misses > 0 for track in active) / max(1, len(active)),
            float(np.mean([track.motion.uncertainty for track in active])) if active else 0.,
        )

    def memory_occupancy(self):
        return {
            "space": self._embedding_space, "write_mode": self.config.memory_write,
            "formal_capacity_per_track": self.config.memory_capacity,
            "total_capacity_per_track": self.config.memory_capacity + int(self.config.memory_write == "confirm"),
            "formal_items": sum(len(track.memory.items) for track in self._tracks.values()),
            "pending_items": sum(track.memory.pending is not None for track in self._tracks.values()),
            "tracked_objects": len(self._tracks),
        }

    def invalidate_appearance(self):
        """Discard all prototypes after switching to an incompatible encoder."""
        for track in self._tracks.values():
            track.memory.clear()
            track.memory_banks.clear()
        self._embedding_dimension = None
        self._space_dimensions.clear()
        self.last_feature_plan = FeaturePlan((), {})

    def select_appearance_space(self, space):
        """Keep the same track state while switching to a disjoint encoder space."""
        if space not in ("primary", "refresh"):
            raise ValueError("Unknown appearance memory space")
        if space == self._embedding_space:
            return
        self._space_dimensions[self._embedding_space] = self._embedding_dimension
        self._embedding_dimension = self._space_dimensions.get(space)
        for track in self._tracks.values():
            track.memory.pending = None
            track.memory_banks[self._embedding_space] = track.memory
            bank = track.memory_banks.get(space)
            if bank is None:
                bank = copy(track.memory)
                bank._items = []
                bank.last_update = None
            bank.pending = None
            track.memory = bank
        self._embedding_space = space

    def update(
        self, detections: list[Detection], timestamp: float, frame=None, encoder=None,
        *, camera_shift: tuple[float, float] | None = None, feature_budget: int | None = None,
        refresh_features: bool = False,
    ) -> list[Track]:
        timestamp = float(timestamp)
        if not isfinite(timestamp) or (self._last_timestamp is not None and timestamp < self._last_timestamp):
            raise ValueError("Frame timestamps must be finite and monotonic within a video")
        if camera_shift is not None and (len(camera_shift) != 2 or not all(isfinite(value) for value in camera_shift)):
            raise ValueError("Camera shift must contain finite dx and dy in pixels")
        InferenceBudget(feature_budget, self.config.feature_batch_size)
        detections = list(detections)
        if not all(isinstance(detection, Detection) for detection in detections):
            raise ValueError("Tracker detections must be Detection instances")
        embeddings = {index: detection.embedding for index, detection in enumerate(detections) if detection.embedding is not None}
        if self.config.geometry_recovery and (encoder is not None or embeddings):
            raise ValueError("Geometry recovery requires zero appearance")
        self._check_dimensions(embeddings)
        random_state = None
        if self.config.scheduler == "random_rate":
            random_state = deepcopy(self._random_rng.bit_generator.state), self._random_rate_acc[0]
        previous_tracks = self._tracks
        previous_debug = self.last_debug
        previous_candidates = self.last_candidates
        previous_learned_pairs = self.learned_pairs
        previous_temporal = self.temporal_visual_pairs, self.last_temporal
        previous_online_stats = dict(self.online_stats)
        previous_recovery = self.last_geometry_recovery
        self.last_geometry_recovery = []
        self.last_temporal = {}
        self.last_debug = []
        self.last_candidates = []
        try:
            self._tracks = self._predict(timestamp, camera_shift)
            step = self._associate_frame(detections, embeddings, timestamp, frame, encoder, feature_budget, refresh_features)
        except Exception:
            if random_state is not None:
                self._random_rng.bit_generator.state, self._random_rate_acc[0] = random_state
            self._tracks = previous_tracks
            self.last_debug = previous_debug
            self.last_candidates = previous_candidates
            self.learned_pairs = previous_learned_pairs
            self.temporal_visual_pairs, self.last_temporal = previous_temporal
            self.online_stats = previous_online_stats
            self.last_geometry_recovery = previous_recovery
            raise

        (high, selected, geometry, ambiguity, planned, features, feature_calls, qualities, high_matches, low_matches,
         crop_counts, write_margins) = step
        self._routing_ambiguity = ambiguity
        config = self.config
        if features:
            self._embedding_dimension = len(next(iter(features.values())))
        track_ids = list(self._tracks)
        self.last_assignments = {}
        self.last_memory_events = []
        for track_id, track in previous_tracks.items():
            if track_id not in self._tracks:
                self._discard_pending(track, "pending_track_deleted")
            elif track.memory.pending is not None and (
                timestamp - track.memory.pending.timestamp > config.memory_pending_seconds
            ):
                self._discard_pending(track, "pending_expired")
        matches = dict(high_matches + low_matches)
        matched_high = {index for _, index in high_matches}
        for track_id, index in high_matches + low_matches:
            track = self._tracks[track_id]
            lost_gap = timestamp - track.observed_at if track.misses else 0.0
            track.observe(detections[index], timestamp)
            self.last_assignments[track_id] = index
            candidate_geometry = geometry[(track_id, index)]
            if index in matched_high and index in features:
                self._update_memory(track, index, detections[index], features[index], qualities[index], timestamp,
                                    candidate_geometry, write_margins.get(track_id, 0.0), lost_gap)
        for track_id in track_ids:
            if track_id not in self.last_assignments:
                track = self._tracks[track_id]
                track.misses += 1
                self._discard_pending(track, "pending_missed")
                if track.hits < config.confirm_hits:
                    del self._tracks[track_id]
        for index in high:
            if index not in matched_high:
                self._create_track(index, detections[index], timestamp, features.get(index), qualities[index])

        self.last_feature_plan = planned
        self.last_feature_candidates = crop_counts["eligible_crops"]
        self.last_feature_budget = self._feature_limit(feature_budget)
        self.last_crop_counts = crop_counts
        self._last_timestamp = timestamp
        self.metrics.frames += 1
        self.metrics.detections += len(detections)
        self.metrics.feature_calls += feature_calls
        self.metrics.features_extracted += len(planned.requested)
        self.metrics.supplied_embeddings += len(embeddings)
        if encoder is not None and frame is not None:
            cache_hits = sum(self.last_assignments.get(track_id) == index for index, track_id in planned.reused.items())
            self.metrics.cache_hits += cache_hits
            self.metrics.cache_misses += self.last_feature_candidates - cache_hits
        eligible = set(selected)
        self.last_detection_outcomes = {
            index: {"state": "unassigned" if index in eligible else "below_tracker_threshold"}
            for index in range(len(detections))
        }
        emitted = []
        for track_id, index in sorted(self.last_assignments.items()):
            track = self._tracks[track_id]
            confirmed = track.hits >= config.confirm_hits
            self.last_detection_outcomes[index] = {
                "state": "confirmed" if confirmed else "tentative",
                "track_id": track_id, "assignment": "matched" if track_id in matches else "new",
            }
            if confirmed:
                emitted.append(track.snapshot())
        return emitted

    def _associate_frame(self, detections, embeddings, timestamp, frame, encoder, feature_budget, refresh_features):
        config = self.config
        high = [index for index, detection in enumerate(detections) if detection.confidence >= config.high_confidence]
        low = [
            index for index, detection in enumerate(detections)
            if config.low_confidence <= detection.confidence < config.high_confidence
        ]
        selected = high + low
        geometry, ranked = self._geometry(detections, selected)
        best_pair_ambiguity = [pairs[0][1].ambiguity for pairs in ranked.values() if pairs]
        ambiguity = float(np.mean(best_pair_ambiguity)) if best_pair_ambiguity else 0.
        planned, features, feature_calls, crop_counts = self._appearance(
            detections, high, low, embeddings, ranked, timestamp, frame, encoder, feature_budget, refresh_features,
        )
        self._check_dimensions(features)
        qualities = {
            index: self._quality(detections[index], frame if index in features else None)
            for index in selected
        }
        track_ids = list(self._tracks)
        write_margins = {} if config.memory_write == "confirm" else None
        high_matches = self._associate(
            track_ids, high, detections, geometry, features, qualities, timestamp, "high", embeddings, write_margins,
        )
        assigned = {track_id for track_id, _ in high_matches}
        low_matches = self._associate(
            [track_id for track_id in track_ids if track_id not in assigned],
            low, detections, geometry, features, qualities, timestamp, "low", embeddings,
        )
        if config.geometry_recovery:
            from .geometry_recovery import recover

            extra, statistics, self.last_geometry_recovery = recover(
                self._tracks, detections, high, high_matches, low_matches, geometry, timestamp, config.confirm_hits,
                uncertainty_aware=config.uncertainty_aware_geometry_recovery,
            )
            high_matches += extra
            for key, count in statistics.items():
                self.online_stats[key] = self.online_stats.get(key, 0) + count
        return (
            high, selected, geometry, ambiguity, planned, features, feature_calls, qualities, high_matches, low_matches,
            crop_counts, write_margins or {},
        )

    def _check_dimensions(self, embeddings):
        dimensions = {len(vector) for vector in embeddings.values()}
        if self._embedding_dimension is not None:
            dimensions.add(self._embedding_dimension)
        if len(dimensions) > 1:
            raise ValueError("Embedding dimension changed within a video. Reset the tracker between encoders.")

    def _predict(self, timestamp, shift):
        dt = timestamp - self._last_timestamp if self._last_timestamp is not None else 0.0
        predicted = {}
        for track_id, previous in self._tracks.items():
            if timestamp - previous.observed_at > self.config.max_lost_seconds:
                continue
            track = copy(previous)
            track.motion = copy(previous.motion)
            track.motion.mean = previous.motion.mean.copy()
            if shift is not None:
                track.motion.translate(*shift)
            track.motion.predict(dt)
            predicted[track_id] = track
        return predicted

    def _geometry(self, detections, selected):
        config = self.config
        lookup = {}
        ranked = {index: [] for index in selected}
        if not selected or not self._tracks:
            return lookup, ranked
        states = list(self._tracks.values())
        overlaps = pairwise_iou([track.motion.bbox for track in states], [detections[index].bbox for index in selected])
        rows = {track.track_id: [] for track in states}
        columns = {index: [] for index in selected}
        columns_by_class = {}
        for col, index in enumerate(selected):
            columns_by_class.setdefault(detections[index].class_id, []).append(col)
        for row, track in enumerate(states):
            same_class_columns = columns_by_class.get(track.class_id, [])
            distances = np.full(len(selected), config.gate_threshold * 5)
            if same_class_columns:
                boxes = [detections[selected[col]].bbox for col in same_class_columns]
                distances[same_class_columns] = track.motion.distances(boxes)
            for col, index in enumerate(selected):
                distance = float(distances[col])
                iou = float(overlaps[row, col])
                same_class = track.class_id == detections[index].class_id
                lookup[(track.track_id, index)] = Geometry(iou, distance)
                if same_class and (iou >= config.min_iou or distance <= config.gate_threshold):
                    rank = .60 * iou + .40 * exp(-.5 * distance / config.gate_threshold)
                    rows[track.track_id].append((rank, index))
                    columns[index].append((rank, track.track_id))
        for ranked_row in rows.values():
            ranked_row.sort(reverse=True)
        for index, column in columns.items():
            column.sort(reverse=True)
            for score, track_id in column:
                ambiguity = max(
                    self._ambiguity(column, score, config.ambiguity_margin),
                    self._ambiguity(rows[track_id], score, config.ambiguity_margin),
                )
                original = lookup[(track_id, index)]
                updated = Geometry(original.iou, original.distance, ambiguity)
                lookup[(track_id, index)] = updated
                ranked[index].append((track_id, updated))
        return lookup, ranked

    @staticmethod
    def _ambiguity(scores, score, margin):
        if len(scores) < 2:
            return 0.
        best, runner_up = scores[0][0], scores[1][0]
        # A distant alternative cannot make either the best pair or the scene ambiguous.
        return max(0., 1 - max(best - runner_up, best - score) / margin)

    def _feature_limit(self, override):
        limit = self.config.max_features
        if override is not None:
            limit = min(limit, override) if limit is not None else override
        if self.config.scheduler == "budget" and limit is None:
            limit = 16
        return limit

    def _appearance(self, detections, high, low, supplied, ranked, timestamp, frame, encoder, override, refresh):
        features = {index: supplied[index] for index in high if index in supplied}
        candidates = [index for index in high if index not in supplied]
        low_crops = [index for index in low if index not in supplied]
        crop_counts = {
            "detections": len(detections), "high_detections": len(high), "low_detections": len(low),
            "eligible_crops": 0, "encoded_crops": 0, "low_redundant_crops_omitted": 0,
            "budget_slots_released": 0, "budget_slots_reused": 0,
            "external_high_embeddings": len(features),
        }
        if encoder is None or frame is None:
            return FeaturePlan((), {}), features, 0, crop_counts
        limit = self._feature_limit(override)
        policy = "full" if refresh else self.config.scheduler
        controls = (ranked, self._tracks, detections, timestamp, self.metrics.frames, self.config.feature_interval,
                    self.config.max_feature_age)
        planned = self._plan_crops(policy, candidates, controls, limit, low_crops)
        crop_counts["eligible_crops"] = len(candidates)
        crop_counts["encoded_crops"] = len(planned.requested)
        crop_counts["low_redundant_crops_omitted"] = planned.low_redundant_crops_omitted
        crop_counts["budget_slots_released"] = planned.budget_slots_released
        crop_counts["budget_slots_reused"] = planned.budget_slots_reused
        calls = 0
        batch_size = self.config.feature_batch_size
        encode = getattr(encoder, "encode", encoder)
        for start in range(0, len(planned.requested), batch_size):
            indices = planned.requested[start : start + batch_size]
            boxes = np.asarray([detections[index].bbox for index in indices], dtype=np.float32)
            array = np.asarray(encode(frame, boxes), dtype=np.float32)
            if array.ndim != 2 or len(array) != len(indices) or array.shape[1] < 1:
                raise ValueError("Crop encoder must return an (N,D) matrix")
            for index, vector in zip(indices, array):
                features[index] = unit_embedding(vector)
            calls += 1
        return planned, features, calls, crop_counts

    def _plan_crops(self, policy, candidates, controls, limit, low_crops):
        return plan_features(
            policy, candidates, *controls, limit, unused=low_crops,
            random_rate=self.config.random_crop_rate,
            rng=self._random_rng,
            rate_accumulator=self._random_rate_acc,
        )

    @staticmethod
    def _quality(detection, frame):
        if detection.quality is not None:
            return detection.quality
        if frame is None:
            return detection.confidence
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = detection.bbox
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if right <= left or bottom <= top:
            return 0.0
        step = max(1, (bottom - top) // 24, (right - left) // 24)
        crop = frame[top:bottom:step, left:right:step].astype(np.float32)
        gray = crop.mean(axis=2) if crop.ndim == 3 else crop
        visible = float(((gray > 5) & (gray < 250)).mean())
        texture = float(np.clip(gray.std() / 30, 0, 1))
        scale = float(np.clip(min(right - left, bottom - top) / 32, 0, 1))
        return float(detection.confidence * (.70 + .15 * visible + .10 * texture + .05 * scale))

    def _gate(self, track, detection, geometry, evidence, features, stage, mode):
        cfg = self.config
        if track.class_id != detection.class_id:
            return "class_mismatch"
        if track.misses and stage == "low":
            return "weak_detection_for_lost_track"
        if mode == "iou":
            return "low_iou" if geometry.iou < cfg.min_iou else None
        if geometry.distance > cfg.gate_threshold:
            return "motion_gate"
        if track.misses and geometry.iou < cfg.recovery_iou and (
            evidence is None or evidence.similarity < cfg.recovery_similarity
        ):
            return "insufficient_recovery_evidence"
        if evidence is not None and evidence.similarity < .40 and (geometry.ambiguity > .5 or track.misses):
            return "appearance_conflict"
        if geometry.iou < cfg.min_iou and evidence is None and features[2] < .88:
            return "no_overlap_or_appearance"
        return None

    def _associate(self, track_ids, indices, detections, geometry, embeddings, qualities, timestamp, stage, supplied,
                   write_margins=None):
        if not track_ids or not indices:
            return []
        requested = self.config.association if stage == "high" else "iou"
        mode = "heuristic" if requested == "learned" and self.scorer is None else requested
        costs = np.full((len(track_ids), len(indices)), np.inf)
        pairs = {}
        eligible = []
        temporal_slots = getattr(self.scorer, "temporal_slots", 0) if mode == "learned" else 0
        dimension = getattr(self.scorer, "embedding_dimension", None)
        for row, track_id in enumerate(track_ids):
            track = self._tracks[track_id]
            age = timestamp - track.created_at
            lost = timestamp - track.observed_at if track.misses else 0.0
            recovery_choice = False
            if lost and mode == "heuristic" and stage == "high" and len(embeddings) > 1:
                # Distinguish multiple plausible crops for one lost track from
                # several tracks competing for a single visible detection.
                recovery_choice = sum(
                    index in embeddings and detections[index].class_id == track.class_id
                    and geometry[track_id, index].distance <= self.config.gate_threshold
                    for index in indices
                ) > 1
            for col, index in enumerate(indices):
                detection = detections[index]
                geom = geometry[(track_id, index)]
                evidence = None
                if stage == "high" and track.class_id == detection.class_id and index in embeddings:
                    evidence = track.memory.compare(embeddings[index], timestamp)
                features = feature_vector(
                    geom.iou, geom.distance, self.config.gate_threshold, track.motion.uncertainty,
                    detection.confidence, age, lost, qualities[index], evidence, geom.ambiguity,
                )
                reason = self._pair_gate(track, detection, index, geom, evidence, features, stage, mode)
                if self.config.record_candidates or mode == "learned" and reason is None:
                    pairs[(row, col)] = (track_id, index, features, reason, evidence.source if evidence else None)
                if stage == "high" and self.capture_temporal and reason is None and index in embeddings:
                    self.last_temporal[(track_id, index)] = (track.memory.items, embeddings[index], tuple(track.history))
                if reason is None:
                    if mode == "learned":
                        eligible.append((row, col))
                    else:
                        costs[row, col] = self._pair_cost(
                            fusion_cost(features, evidence, mode, recovery_choice=recovery_choice),
                            track_id, index, detection, stage,
                        )
        if eligible:
            matrix = np.asarray([pairs[key][2] for key in eligible], dtype=np.float32)
            if temporal_slots:
                scores = []
                for start in range(0, len(eligible), 256):
                    keys = [pairs[key][:2] for key in eligible[start:start + 256]]
                    scores.extend(self._score_temporal(
                        matrix[start:start + len(keys)], keys, embeddings, timestamp, temporal_slots, dimension,
                    ))
                probabilities = np.asarray(scores, dtype=np.float32)
            else:
                probabilities = np.asarray(self.scorer(matrix), dtype=np.float32)
            self.learned_pairs += len(matrix)
            if probabilities.shape != (len(eligible),) or not np.isfinite(probabilities).all() or (
                (probabilities < 0) | (probabilities > 1)
            ).any():
                raise ValueError("Matcher must output one finite same-identity probability in [0,1] per pair")
            for key, probability in zip(eligible, probabilities):
                track_id, index = pairs[key][:2]
                costs[key] = self._pair_cost(1 - probability, track_id, index, detections[index], stage)
        limit = self.config.max_cost if stage == "high" else self.config.low_max_cost
        matched = assign(costs, limit)
        if stage == "high":
            matched_keys = set(matched)
            for row, col in eligible if mode == "learned" else (
                (r, c) for r in range(len(track_ids)) for c in range(len(indices)) if isfinite(costs[r, c])
            ):
                track_id, det_idx = track_ids[row], indices[col]
                has_q = det_idx in embeddings
                has_h = bool(self._tracks[track_id].memory.items)
                self.online_stats["scored_pairs"] += 1
                self.online_stats["accepted_pairs"] += int((row, col) in matched_keys)
                self.online_stats["rejected_pairs"] += int((row, col) not in matched_keys)
                self.online_stats["present_query_pairs" if has_q else "missing_query_pairs"] += 1
                self.online_stats["history_present_pairs"] += int(has_h)
                if has_q and has_h:
                    self.online_stats["present_with_history_pairs"] += 1
                elif has_q:
                    self.online_stats["present_without_history_pairs"] += 1
                elif has_h:
                    self.online_stats["missing_with_history_pairs"] += 1
                else:
                    self.online_stats["missing_without_history_pairs"] += 1
        if write_margins is not None:
            for row, col in matched:
                if indices[col] not in embeddings:
                    continue
                next_row = np.min(np.delete(costs[row], col), initial=limit)
                next_col = np.min(np.delete(costs[:, col], row), initial=limit)
                write_margins[track_ids[row]] = float(min(next_row, next_col) - costs[row, col])
        if not self.config.record_candidates:
            return [(track_ids[row], indices[col]) for row, col in matched]
        matched_pairs = set(matched)
        for key, (track_id, index, features, reason, source) in pairs.items():
            cost = float(costs[key]) if isfinite(costs[key]) else None
            if reason is None and cost > limit:
                reason = "cost_threshold"
            current = "external" if index in supplied else ("encoded" if index in embeddings else "missing")
            record = AssociationCandidate(
                track_id, index, features, reason is None, reason, cost, source, stage, mode,
                current, bool(self._tracks[track_id].memory.items),
            )
            self.last_candidates.append(record)
            debug = asdict(record)
            debug["features"] = dict(zip(ASSOCIATION_FEATURE_NAMES, features))
            debug["matched"] = key in matched_pairs
            debug["recovery"] = (
                ("appearance_and_motion" if source else "geometry")
                if key in matched_pairs and self._tracks[track_id].misses else None
            )
            self.last_debug.append(debug)
        return [(track_ids[row], indices[col]) for row, col in matched]

    def _pair_gate(self, track, detection, index, geometry, evidence, features, stage, mode):
        return self._gate(track, detection, geometry, evidence, features, stage, mode)

    def _pair_cost(self, cost, track_id, index, detection, stage):
        return cost

    def _score_temporal(self, matrix, keys, embeddings, timestamp, slots, dimension):
        payload = []
        for track_id, index in keys:
            track = self._tracks[track_id]
            payload.append(temporal_pair(
                track.memory.items, embeddings.get(index), timestamp, slots, dimension, track.history,
            ))
        query, history, valid = (np.stack(items) for items in zip(*payload))
        self.temporal_visual_pairs += int(valid.any(axis=1).sum())
        return self.scorer(matrix, query, history, valid)

    def _memory_event(self, track, action, index=None):
        self.last_memory_events.append({"track_id": track.track_id, "detection_index": index, "action": action})

    def _discard_pending(self, track, action, index=None):
        if track.memory.pending is not None:
            track.memory.pending = None
            self._memory_event(track, action, index)

    def _update_memory(self, track, index, detection, embedding, quality, timestamp, geometry, margin, lost_gap):
        evidence = track.memory.compare(embedding, timestamp)
        reliability = 1 - .55 * geometry.ambiguity
        if self.config.memory_write == "confirm":
            self._confirm_memory(track, index, detection, embedding, quality, timestamp,
                                 geometry, margin, lost_gap, evidence, reliability)
            return
        if geometry.ambiguity > .45 and (evidence is None or evidence.similarity < .78):
            return
        if evidence is not None and evidence.similarity < .58:
            return
        if track.memory.admit(embedding, quality, timestamp, detection.confidence, reliability):
            self._memory_event(track, "direct_write", index)

    def _confirm_memory(self, track, index, detection, embedding, quality, timestamp,
                        geometry, margin, lost_gap, evidence, reliability):
        memory = track.memory
        if (quality < max(.5, memory.min_quality) or lost_gap > self.config.memory_pending_seconds
                or evidence is not None and evidence.similarity < .55):
            self._discard_pending(track, "pending_conflict", index)
            self._memory_event(track, "write_rejected", index)
            return
        reliable_match = margin >= .04 and geometry.distance <= .5 * self.config.gate_threshold
        if reliable_match and geometry.ambiguity <= .45 and (evidence is None or evidence.similarity >= .78):
            self._discard_pending(track, "pending_superseded", index)
            if memory.admit(embedding, quality, timestamp, detection.confidence, reliability):
                self._memory_event(track, "direct_write", index)
            return
        if not reliable_match or evidence is None:
            self._discard_pending(track, "pending_conflict", index)
            self._memory_event(track, "write_rejected", index)
            return
        pending = memory.pending
        if pending is None:
            memory.pending = MemoryItem(unit_embedding(embedding), quality, timestamp, detection.confidence, reliability)
            self._memory_event(track, "pending_staged", index)
        elif timestamp > pending.timestamp:
            cosine = pending.embedding @ embedding
            if cosine < .90:
                self._discard_pending(track, "pending_conflict", index)
            else:
                memory.pending = None
                if memory.admit(embedding, quality, timestamp, detection.confidence, min(pending.reliability, reliability)):
                    self._memory_event(track, "pending_committed", index)
                else:
                    self._memory_event(track, "pending_admission_rejected", index)

    def _create_track(self, index, detection, timestamp, embedding, quality):
        track_id = self._next_id
        self._next_id += 1
        self.online_stats["new_tracks"] += 1
        track = _TrackState(track_id, detection, timestamp, self.config)
        if embedding is not None and track.memory.admit(embedding, quality, timestamp, detection.confidence):
            self._memory_event(track, "initial_write", index)
        self._tracks[track_id] = track
        self.last_assignments[track_id] = index
