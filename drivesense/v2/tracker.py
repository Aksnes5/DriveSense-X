"""Opt-in causal wrapper around the existing online assignment and memory writer."""
from copy import deepcopy
from dataclasses import replace
from time import perf_counter

import numpy as np

from ..datasets.bdd100k import TRACK_CLASSES
from ..tracking import AdaptiveTracker, TrackerConfig
from ..tracking.association import fusion_cost
from ..tracking.scheduling import FeaturePlan
from .evidence import ActionTrace, CropReplayBudget, TrackEvidence, TrackerSnapshot
from .road_reserve import RoadReserveWait, unique_road_predecessors
from .value import CROP_LIMIT_STATUSES


VULNERABLE_CLASSES = frozenset(TRACK_CLASSES.index(name) for name in ("pedestrian", "rider"))


class V2Tracker(AdaptiveTracker):
    def __init__(self, config=TrackerConfig(), scorer=None, *, options, motion=None, value=None, cost=None,
                 allow_heuristic_fallback=False, capture_static_wait=False):
        if capture_static_wait and not (options.capture_training and options.vru_reserve and options.crop_policy == "value"):
            raise ValueError("Passive road waiting requires an explicit offline value replay with road reservation")
        self._capture_static_wait = capture_static_wait
        self.v2_options = options
        self.motion_model, self.value_model, self.cost_profile = motion, value, cost
        super().__init__(config, scorer, allow_heuristic_fallback=allow_heuristic_fallback)

    def reset(self):
        super().reset()
        self.rng = np.random.default_rng(self.v2_options.seed)
        self.last_action = None
        self.last_evidence = ()
        self.last_motion = {}
        self.last_mining_pairs = {}
        self.last_crop_inputs = ()
        self.last_motion_examples = {}
        self.last_mining_embeddings = {}
        self.last_missing_reasons = {}
        self.motion_recovery_stats = {
            "motion_predicted_tracks": 0,
            "aux_candidates_generated": 0,
            "aux_entered_graph": 0,
            "aux_extra_crops_requested": 0,
            "aux_verified_appearance": 0,
            "aux_unverified_appearance": 0,
            "aux_matched_committed": 0,
        }
        options = self.v2_options
        self._road_wait = (RoadReserveWait(options.vru_wait_cap, options.vru_wait_max_gap_seconds)
                           if options.vru_reserve_policy == "bounded-wait" or self._capture_static_wait else None)

    def snapshot_state(self):
        return TrackerSnapshot(self)

    def update(self, detections, timestamp, frame=None, encoder=None, *, scene=None, deadline=None,
               forced_crops=None, forced_budget_omissions=None, source_frame_index=None, replay_crop_budget=None, **kwargs):
        if forced_crops is not None and not self.v2_options.capture_training:
            raise ValueError("Forced crop interventions are restricted to explicit offline mining")
        if forced_budget_omissions is not None and forced_crops is None:
            raise ValueError("Budget omission evidence requires an offline crop intervention")
        if replay_crop_budget is not None and (
            not isinstance(replay_crop_budget, CropReplayBudget) or not self.v2_options.capture_training
            or self.v2_options.crop_policy == "baseline" or deadline is not None or forced_crops is not None
        ):
            raise ValueError("Declared crop time budgets require an offline planner replay without a wall deadline or forced crops")
        if source_frame_index is not None and (type(source_frame_index) is not int or source_frame_index < 0):
            raise ValueError("Road reserve expects a nonnegative native frame index")
        self._scene = scene
        self._deadline = deadline
        self._replay_crop_budget = replay_crop_budget
        self._forced_crops = forced_crops
        self._forced_budget_omissions = forced_budget_omissions
        self._before_gate, self._after_geometry = (), ()
        self._after_identity = []
        self._aux, self._aux_verified = {}, {}
        self._frozen_boxes, self._relations = (), {}
        self._crop_reason, self._crop_decisions = "baseline", ()
        self._crop_reasons = {}
        self._remaining, self._estimated, self._budget = None, None, None
        self._capped_candidates = set()
        self.last_temporal_pairs_v2 = []
        self._crop_decision = None
        self.last_motion, self.last_motion_examples, self.last_mining_pairs = {}, {}, {}
        self.last_crop_inputs = ()
        self.last_mining_embeddings, self.last_missing_reasons = {}, {}
        self._actual_crops = ()
        self._frame_detections = tuple(detections)
        self._input_embeddings = {index for index, det in enumerate(self._frame_detections) if det.embedding is not None}
        self._has_visual = frame is not None and encoder is not None
        self._step_dt = timestamp - self._last_timestamp if self._last_timestamp is not None else 0.
        self._road_wait_links = {}
        self._road_wait_contiguous = (self._road_wait is not None
                                      and self._road_wait.contiguous(source_frame_index, self._step_dt))
        rng_state = deepcopy(self.rng.bit_generator.state)
        prev_motion_stats = dict(self.motion_recovery_stats)
        try:
            output = super().update(
                self._frame_detections, timestamp, frame, encoder, **kwargs,
            )
            self.motion_recovery_stats["motion_predicted_tracks"] += len(self.last_motion)
            if self._aux:
                self.motion_recovery_stats["aux_candidates_generated"] += len(self._aux)
                aux_dets = {det_idx for _, det_idx in self._aux}
                self.motion_recovery_stats["aux_extra_crops_requested"] += sum(
                    1 for idx in self._actual_crops if idx in aux_dets
                )
                for key in self._aux_verified:
                    if self.last_assignments.get(key[0]) == key[1]:
                        self.motion_recovery_stats["aux_matched_committed"] += 1
            road_wait = None
            if self._road_wait is not None:
                road_wait = self._road_wait.commit(
                    source_frame_index, contiguous=self._road_wait_contiguous, anchors=self._road_wait_links,
                    opportunities=(item for item in self.last_crop_inputs if item.road_priority),
                    assignments=self.last_assignments, encoded=self._actual_crops,
                    advanced=self._crop_decision.road_wait_promotions if self._crop_decision else (),
                )
            self.last_action = ActionTrace(
                float(timestamp), self._before_gate, self._after_geometry, tuple(sorted(self._aux)),
                tuple(self._after_identity), self.last_feature_plan.requested, self._actual_crops,
                tuple(sorted(self._input_embeddings)), self._crop_reason, self._budget, self._remaining, self._estimated,
                decisions=self._crop_decisions,
                crop_steps=self._crop_decision.trace if self._crop_decision else (),
                dispatch_remaining_ms=self._crop_decision.dispatch_remaining_ms if self._crop_decision else None,
                crop_search=self._crop_decision.search if self._crop_decision else None,
                road_wait=road_wait,
            )
            by_track = self.last_assignments
            visible_ids = {item.track_id for item in output}
            self.last_evidence = tuple(
                TrackEvidence(
                    state.track_id, state.class_id, state.motion.bbox, state.observed_at, timestamp,
                    ("observed" if state.track_id in visible_ids else "tentative")
                    if state.track_id in by_track else "prediction" if state.track_id in self.last_motion else "historical",
                    state.hits, state.misses, tuple(item.timestamp for item in state.memory.items),
                    tuple(item.reliability for item in state.memory.items), tuple(item.quality for item in state.memory.items),
                    valid_until=state.observed_at + self.config.max_lost_seconds,
                    appearance=(
                        "external" if by_track.get(state.track_id) in self._input_embeddings
                        else "encoded" if by_track.get(state.track_id) in self._actual_crops
                        else "missing"
                    ),
                )
                for state in self._tracks.values()
            ) if self.v2_options.trace or self.v2_options.events else ()
            return output
        except Exception:
            self.rng.bit_generator.state = rng_state
            self.motion_recovery_stats = prev_motion_stats
            raise
        finally:
            # No frame buffer, cost deadline, or spatial sidecar persists in a state snapshot.
            self._scene = self._deadline = self._forced_crops = None
            self._replay_crop_budget = None
            self._forced_budget_omissions = None
            self._frame_detections = self._frozen_boxes = ()

    def _geometry(self, detections, selected):
        geometry, ranked = super()._geometry(detections, selected)
        options = self.v2_options
        if options.trace or options.capture_training:
            self._before_gate = tuple(key for key in geometry if self._tracks[key[0]].class_id == detections[key[1]].class_id)
            self._after_geometry = tuple(sorted(
                (track_id, index) for index, pairs in ranked.items() for track_id, pair in pairs
                if pair.distance <= self.config.gate_threshold
            ))
        if options.relations or options.capture_training:
            self._frozen_boxes = tuple(track.snapshot() for track in self._tracks.values())
        if options.motion != "off" or options.capture_training:
            from .motion import auxiliary_candidates, motion_example

            obscured = occlusion_proxy(self._tracks.values())
            for track_id, track in self._tracks.items():
                road = self._scene(track.motion.bbox) if self._scene and options.road_feedback else None
                example = motion_example(
                    track.motion, track.history, self._geometry_timestamp, last_observed=track.observed_at,
                    dt=self._step_dt, occlusion=obscured[track_id],
                    road_probability=(road.direct + road.alternative) * road.confidence
                    if road is not None and road.status == "valid" else None,
                )
                if options.capture_training:
                    self.last_motion_examples[track_id] = example
                if self.motion_model is not None and options.motion != "off":
                    self.last_motion[track_id] = self.motion_model.predict(example)
                elif options.motion == "shadow":
                    from .motion import CenterDistribution

                    self.last_motion[track_id] = CenterDistribution(example.center, example.covariance, example.scale)
            if options.motion == "recovery":
                base = {key for key, value in geometry.items() if value.distance <= self.config.gate_threshold}
                self._aux = auxiliary_candidates(
                    tuple(self._tracks.values()), detections, self.last_motion, base,
                    timestamp=self._geometry_timestamp, min_confidence=self.config.high_confidence,
                    max_age=min(.8, self.config.max_lost_seconds),
                )
                for (track_id, index), _ in self._aux.items():
                    if index in ranked and all(entry[0] != track_id for entry in ranked[index]):
                        # A tentative edge provides scheduling evidence without becoming a committed match.
                        ranked[index].append((track_id, geometry[track_id, index]))
                        self.motion_recovery_stats["aux_entered_graph"] += 1
        return geometry, ranked

    def _associate_frame(self, detections, embeddings, timestamp, frame, encoder, feature_budget, refresh_features):
        self._geometry_timestamp = timestamp
        return super()._associate_frame(
            detections, embeddings, timestamp, frame, encoder, feature_budget, refresh_features,
        )

    def _relation(self, index, enabled, track_id=None):
        from .temporal import RELATION_FEATURES, relation_features

        if not enabled:
            return np.zeros(len(RELATION_FEATURES), dtype=np.float32)
        key = index, track_id
        if key not in self._relations:
            target = next((track for track in self._frozen_boxes if track.track_id == track_id), None)
            self._relations[key] = relation_features(
                self._frame_detections, index, self._frozen_boxes, timestamp=self._geometry_timestamp,
                target_track=target,
            )
        return self._relations[key]

    def _appearance(self, detections, high, low, supplied, ranked, timestamp, frame, encoder, override, refresh):
        result = super()._appearance(detections, high, low, supplied, ranked, timestamp, frame, encoder, override, refresh)
        if self.v2_options.capture_training:
            self.last_mining_embeddings = result[1]
            self.last_missing_reasons = {
                index: self.missing_reason(index, result[1]) for index in high
            }
        return result

    def _plan_crops(self, policy, candidates, controls, limit, low_crops):
        baseline = super()._plan_crops(policy, candidates, controls, limit, low_crops)
        self._budget = limit
        if baseline.budget_skipped and (self.v2_options.temporal != "off" or self.v2_options.capture_training):
            without_cap = super()._plan_crops(policy, candidates, controls, None, low_crops)
            self._capped_candidates = set(without_cap.requested) - set(baseline.requested)
        self._remaining = None if self._deadline is None else 1000 * (self._deadline - perf_counter())
        options = self.v2_options
        if self._forced_crops is not None:
            requested = tuple(sorted(set(self._forced_crops)))
            if (len(requested) != len(self._forced_crops) or set(requested) - set(candidates)
                    or limit is not None and len(requested) > limit):
                raise ValueError("Invalid forced crop set for this frame or hard cap")
            if self._forced_budget_omissions is not None:
                omitted = set(self._forced_budget_omissions)
                if omitted.intersection(requested) or omitted.difference(candidates):
                    raise ValueError("Forced budget omissions need unselected current crop candidates")
                self._crop_reasons = dict.fromkeys(omitted, "budget")
            self._crop_reason, self._actual_crops = "offline_intervention", requested
            return FeaturePlan(requested, {}, len(candidates) - len(requested))
        if options.crop_policy == "baseline" and not options.capture_training:
            self._actual_crops = baseline.requested
            return baseline

        from .value import CropCandidate, plan_crops

        ranked, tracks, detections, timestamp, _, _, _ = controls
        components = competition_components(candidates, ranked)
        data = []
        for index in candidates:
            pairs = ranked[index]
            track = tracks[pairs[0][0]] if pairs else None
            memory = track.memory.items if track else ()
            motion = self.last_motion.get(track.track_id) if track else None
            road = self._scene(detections[index].bbox) if self._scene and options.road_feedback else None
            uncertainty = motion.uncertainty if motion and options.motion in ("soft", "recovery") else (
                track.motion.uncertainty if track else 1.
            )
            ambiguity = max((pair.ambiguity for _, pair in pairs), default=0.)
            road_priority = None
            if options.vru_reserve and detections[index].class_id in VULNERABLE_CLASSES:
                if track and track.misses:
                    road_priority = "reobservation_candidate"
                elif not pairs or not memory:
                    road_priority = "new_or_uninitialized"
                elif ambiguity >= .5:
                    road_priority = "ambiguous_identity"
            data.append(CropCandidate(
                index=index, component=components[index],
                ambiguity=ambiguity,
                motion_uncertainty=uncertainty,
                history_age=timestamp - max(item.timestamp for item in memory) if memory else 0.,
                history_quality=max((item.quality * item.reliability for item in memory), default=0.),
                misses=track.misses if track else 0,
                overlap=max((pair.iou for _, pair in pairs), default=0.),
                confidence=detections[index].confidence,
                protected=not pairs or all((track_id, index) in self._aux for track_id, _ in pairs)
                or (road is not None and road.status == "valid" and road.boundary * road.confidence >= .25),
                road_priority=road_priority,
            ))
        if self._road_wait is not None:
            eligible = [item.index for item in data if item.road_priority]
            if eligible:
                high_road = [index for index in ranked if detections[index].confidence >= self.config.high_confidence
                             and detections[index].class_id in VULNERABLE_CLASSES]
                self._road_wait_links = unique_road_predecessors(
                    high_road, ranked, tracks, eligible=eligible, gate=self.config.gate_threshold,
                    min_iou=self.config.min_iou, confirm_hits=self.config.confirm_hits,
                    iou_only=self.config.association == "iou", auxiliary=self._aux,
                )
                if options.vru_reserve_policy == "bounded-wait":
                    revised = []
                    for item in data:
                        prior = self._road_wait.previous(self._road_wait_links.get(item.index),
                                                         contiguous=self._road_wait_contiguous)
                        revised.append(replace(item, road_wait_denials=prior.denied, road_wait_since_frame=prior.first_denied_frame)
                                       if prior else item)
                    data = revised
        self.last_crop_inputs = tuple(data)
        if options.crop_policy == "baseline":
            self._actual_crops = baseline.requested
            return baseline
        baseline_planner = super()._plan_crops

        def fallback(cap):
            return baseline_planner(policy, candidates, controls, cap, low_crops).requested

        deadline = self._deadline
        clock = None
        search_clock = None
        if deadline is not None:
            def clock():
                return 1000 * (deadline - perf_counter())

            self._remaining = clock()
        elif (replay_budget := self._replay_crop_budget) is not None:
            def clock():
                return replay_budget.dispatch_ms

            def search_clock():
                return replay_budget.planning_ms

            self._remaining = replay_budget.planning_ms
        decision = plan_crops(
            data, policy=options.crop_policy, hard_limit=limit, remaining_ms=self._remaining,
            fallback=fallback, model=self.value_model, cost=self.cost_profile,
            reserve_ms=options.reserve_ms, seed=int(self.rng.integers(0, 2**32)),
            expected_model_signature=getattr(self, "expected_value_signature", None),
            expected_cost_signature=getattr(self, "expected_cost_signature", None),
            allow_synthetic=options.allow_synthetic_cost,
            random_count=options.crop_random_count,
            vru_reserve=options.vru_reserve, dispatch_clock=clock, search_clock=search_clock,
            optimizer=options.crop_optimizer, beam_width=options.crop_beam_width,
            expansion_limit=options.crop_expansion_limit,
        )
        self._crop_reason = decision.reason
        self._estimated = decision.estimated_ms
        self._actual_crops = tuple(decision.requested)
        self._crop_decisions = tuple((step.index, step.status) for step in decision.trace)
        self._crop_reasons = dict(self._crop_decisions)
        self._crop_decision = decision
        return replace(baseline, requested=self._actual_crops,
                       reused={index: track for index, track in baseline.reused.items() if index not in self._actual_crops},
                       budget_skipped=sum(reason in CROP_LIMIT_STATUSES for reason in self._crop_reasons.values()))

    def _pair_gate(self, track, detection, index, geometry, evidence, features, stage, mode):
        reason = super()._pair_gate(track, detection, index, geometry, evidence, features, stage, mode)
        key = track.track_id, index
        if reason == "motion_gate" and stage == "high" and mode != "iou" and key in self._aux:
            # The current embedding does not exist until _appearance has returned.
            if (evidence and evidence.similarity >= self.config.recovery_similarity
                    and evidence.reliability >= .40):
                self._aux_verified[key] = evidence.similarity
                self.motion_recovery_stats["aux_verified_appearance"] += 1
                reason = None
            else:
                self.motion_recovery_stats["aux_unverified_appearance"] += 1
                reason = "auxiliary_current_appearance_unverified"
        if stage == "high" and reason is None:
            if self.v2_options.trace or self.v2_options.capture_training:
                self._after_identity.append(key)
            if self.v2_options.capture_training:
                self.last_mining_pairs[key] = (
                    tuple(features), tuple(track.memory.items), tuple(track.history), self._relation(index, True, track.track_id),
                )
        return reason

    def _pair_cost(self, cost, track_id, index, detection, stage):
        if stage != "high" or self.v2_options.motion not in ("soft", "recovery") or track_id not in self.last_motion:
            return cost
        motion_cost = self.last_motion[track_id].soft_cost(detection.bbox)
        similarity = self._aux_verified.get((track_id, index))
        if similarity is not None:
            recovery_cost = .20 + .50 * (1 - similarity) + .25 * motion_cost + .05 * (1 - detection.confidence)
            if self.config.association != "learned":
                return recovery_cost
            return max(float(cost), recovery_cost)
        return .90 * cost + .10 * motion_cost

    def _score_temporal(self, matrix, keys, embeddings, timestamp, slots, dimension):
        if self.v2_options.temporal == "off":
            return super()._score_temporal(matrix, keys, embeddings, timestamp, slots, dimension)
        from .temporal import pack_pair

        payload = []
        relations = []
        for track_id, index in keys:
            track = self._tracks[track_id]
            payload.append(pack_pair(
                track.memory.items, embeddings.get(index), timestamp, slots, dimension, track.history,
                missing_reason=self.missing_reason(index, embeddings),
            ))
            relations.append(self._relation(index, self.v2_options.relations, track_id))
        query, history, valid, present, reason = (np.stack(items) for items in zip(*payload))
        readable = valid.any(axis=1)
        if self.v2_options.temporal == "legacy-mask":
            readable &= present.reshape(-1)
        self.temporal_visual_pairs += int(readable.sum())
        if self.v2_options.trace:
            self.last_temporal_pairs_v2.extend(
                (track_id, index, bool(present[ordinal]), int(valid[ordinal].sum()),
                 bool(readable[ordinal]), self.missing_reason(index, embeddings))
                for ordinal, (track_id, index) in enumerate(keys)
            )
        scores = np.asarray(self.scorer(matrix, query, history, valid, present, reason, np.stack(relations)), dtype=np.float32)
        if scores.shape != (len(keys),):
            raise ValueError("V2 scorer must return one probability per candidate")
        for index in np.flatnonzero(~(readable | present.reshape(-1))):
            scores[index] = 1 - fusion_cost(matrix[index], None, "heuristic")
        return scores

    def missing_reason(self, index, embeddings):
        if index in embeddings:
            return "present"
        if not self._has_visual:
            return "unavailable"
        if self._crop_reasons.get(index) in CROP_LIMIT_STATUSES or (
            self._budget == 0 or index in self._capped_candidates
        ):
            return "budget"
        return "not-requested"


def occlusion_proxy(states):
    """Use only predicted boxes of already committed tracks for a local image-plane proxy."""
    tracks = tuple(states)
    if not tracks:
        return {}
    boxes = np.asarray([track.motion.bbox for track in tracks], dtype=np.float64)
    intersection = np.maximum(0., np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
                              - np.maximum(boxes[:, None, :2], boxes[None, :, :2])).prod(axis=2)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    covered = np.where(boxes[None, :, 3] >= boxes[:, None, 3], intersection / area[:, None], 0.)
    np.fill_diagonal(covered, 0.)
    return {track.track_id: float(covered[index].max()) for index, track in enumerate(tracks)}


def competition_components(indices, ranked):
    """Component keys merge detections that compete for any shared track."""
    roots = {index: index for index in indices}
    first = {}

    def root(index):
        while roots[index] != index:
            roots[index] = roots[roots[index]]
            index = roots[index]
        return index

    for index in indices:
        for track, _ in ranked[index]:
            previous = first.setdefault(track, index)
            one, two = sorted((root(previous), root(index)))
            roots[two] = one
    return {index: root(index) for index in indices}
