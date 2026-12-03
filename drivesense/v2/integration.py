"""Bridge the versioned V2 state, frame clock and audit into the normal runtime."""
from collections import Counter
from dataclasses import asdict

from ..tracking.association import ASSOCIATION_FEATURE_SCHEMA
from . import EVIDENCE_PROTOCOL, PROTOCOL
from .binding import verify_scope
from .road_reserve import PROTOCOL as ROAD_WAIT_PROTOCOL
from .tracker import V2Tracker


class RuntimeV2:
    def __init__(self, cfg, tracker, scope):
        if not isinstance(tracker, V2Tracker):
            raise ValueError("An opted-in V2 run needs a V2Tracker")
        self.tracker, self.options = tracker, tracker.v2_options
        self.road = self.observer = None
        self.crop_plans = Counter()
        self.crop_actions = Counter()
        self.crop_search = Counter()
        self.factorized_audit = Counter()
        self.road_wait_audit = Counter()
        self.motion_recovery_audit = Counter()
        self._last_motion_stats = {}
        self._last_sequence = None
        self.motion_records = self.road_records = 0
        self.deadline_ms = self.options.crop_budget_ms or cfg.latency_budget_ms
        self.road_confirmation = None
        self.road_current = {}
        self.formal = cfg.run_profile != "demo"
        self.paced = cfg.replay_fps is not None
        verify_scope(tracker, scope, formal=self.formal)
        if self.options.events:
            from .observability import RoadObservability

            self.observer = RoadObservability()
        if self.options.road_replay or self.options.road_head:
            from .road import configured_road

            if cfg.replay_fps is not None and self.options.road_replay:
                raise ValueError("Paced road timing requires live semantics rather than precomputed probabilities")
            self.road = configured_road(self.options, cfg.device)
            self.road_confirmation = False
            if scope:
                try:
                    self.road.require_confirmatory(scope["sequences"], scope["policy_sha256"])
                    self.road_confirmation = True
                except ValueError:
                    if scope["role"] == "final":
                        raise

    def verify_encoder(self, encoder):
        scorer = self.tracker.scorer
        if scorer.feature_schema != ASSOCIATION_FEATURE_SCHEMA:
            raise ValueError("Incompatible temporal feature schema")
        dimension = getattr(getattr(encoder, "model", encoder), "dimension", None)
        if encoder is None or dimension is not None and dimension != scorer.embedding_dimension:
            raise ValueError("V2 temporal checkpoint requires its compatible appearance encoder")

    def modules(self):
        options = self.options
        return {
            "v2_protocol": PROTOCOL, "v2_temporal": options.temporal, "v2_relations": options.relations,
            "v2_temporal_calibration": options.temporal_calibration,
            "v2_motion": options.motion, "v2_crops": options.crop_policy, "v2_events": options.events,
            "v2_road_feedback": options.road_feedback, "v2_vru_reserve": options.vru_reserve,
            "v2_vru_reserve_policy": options.vru_reserve_policy,
            "v2_crop_optimizer": options.crop_optimizer,
            "v2_value_target": options.value_target,
        }

    def provenance(self):
        from .observability import ROAD_EVENT_PROTOCOL

        return {
            **self.modules(), "evidence_protocol": EVIDENCE_PROTOCOL,
            "event_protocol": ROAD_EVENT_PROTOCOL if self.observer else None,
            "road_context": ({"manifest_sha256": getattr(self.road, "sha256", None),
                              "model_sha256": self.road.model_sha256,
                              "mode": "live" if self.options.road_head else "aligned_replay",
                              "confirmatory": self.road_confirmation} if self.road else None),
            "motion_model": getattr(self.tracker.motion_model, "provenance", None),
            "cost_model_kind": getattr(self.tracker.cost_profile, "kind", None),
            "cost_model_scope": getattr(self.tracker.cost_profile, "scope", None),
            "cost_capture_sha256": getattr(self.tracker.cost_profile, "capture_sha256", None),
            "value_model_signature": getattr(self.tracker.value_model, "signature", None),
            "clock": "arrival_monotonic_seconds" if self.deadline_ms is None else "per_frame_monotonic_seconds",
            "late_update_policy": "late_processed_frame_updates_future_track_state",
            "deadline_trace_protocol": "drivesense-v2-paced-cutoff-v1" if self.paced else None,
            **({"road_wait_protocol": ROAD_WAIT_PROTOCOL} if self.options.vru_reserve_policy == "bounded-wait" else {}),
        }

    def frame_options(self, frame, arrival, started, replay):
        scene = None
        self.road_current = {"status": "unknown", "reason": "no_aligned_prediction"}
        if self.road:
            from .road import frame_context

            context, scene = frame_context(self.road, frame.image, frame.sequence, frame.index, frame.timestamp)
            if context is not None:
                self.road_current = {
                    "status": "valid", "source_frame": context.frame_index, "source_time": context.timestamp,
                    "valid_until": context.timestamp + context.max_age,
                    "confidence": context.confidence, "model_sha256": context.model_sha256,
                    "source_rgb_sha256": context.source_rgb_sha256,
                    "alignment_sha256": context.alignment.evidence_sha256 if context.alignment else None,
                }
                self.road_records += 1
        deadline = arrival.scheduled + replay.deadline if replay is not None else (
            started + self.deadline_ms / 1000 if self.deadline_ms is not None else None
        )
        options = {"scene": scene, "deadline": deadline}
        if self.options.vru_reserve_policy == "bounded-wait":
            options["source_frame_index"] = frame.index
        return options

    def record(self, frame, row, *, dropped=False):
        action = self.tracker.last_action if not dropped else None
        evidence = self.tracker.last_evidence if not dropped else ()
        if action:
            self.crop_plans[action.reason] += 1
            self.crop_actions.update(step.status for step in action.crop_steps)
            if action.crop_search is not None:
                self.crop_search[action.crop_search.status] += 1
            if self.options.crop_optimizer == "factorized":
                search = action.crop_search
                if search is None:
                    self.factorized_audit["without_optional_search"] += 1
                else:
                    self.factorized_audit["attempted"] += 1
                    self.factorized_audit["certified_for_model" if search.optimal_for_model else "not_certified"] += 1
                    if search.optimal_for_model and any(step.status == "factorized_value" for step in action.crop_steps):
                        self.factorized_audit["certified_and_dispatched"] += 1
            if action.road_wait is not None:
                candidates = action.road_wait.candidates
                self.road_wait_audit["processed_frames"] += 1
                self.road_wait_audit["contiguous_frames"] += action.road_wait.contiguous
                self.road_wait_audit["advanced_dispatches"] += sum(item.advanced_by_wait for item in candidates)
                self.road_wait_audit["candidates_with_carried_wait"] += sum(item.preceding_denials > 0 for item in candidates)
                self.road_wait_audit.update("opportunity:" + item.status for item in candidates)
        if self.options.trace:
            row["v2_evidence"] = {
                "protocol": EVIDENCE_PROTOCOL, "source_time": frame.timestamp,
                "tracks": [asdict(item) for item in evidence],
                "action": action.to_dict() if action else None,
                "temporal_pairs": [
                    {"track_id": track_id, "detection_index": index, "q_present": present,
                     "valid_history": valid, "history_read": readable, "missing_reason": reason}
                    for track_id, index, present, valid, readable, reason in (
                        self.tracker.last_temporal_pairs_v2 if not dropped else ()
                    )
                ],
            }
        predictions = self.tracker.last_motion if not dropped else {}
        if predictions:
            self.motion_records += len(predictions)
        if not dropped:
            current_stats = getattr(self.tracker, "motion_recovery_stats", {})
            if self._last_sequence != frame.sequence:
                self._last_motion_stats = {}
                self._last_sequence = frame.sequence
            for key, value in current_stats.items():
                delta = int(value) - int(self._last_motion_stats.get(key, 0))
                if delta > 0:
                    self.motion_recovery_audit[key] += delta
            self._last_motion_stats = dict(current_stats)
        if self.options.motion != "off":
            row["v2_motion"] = {
                "source": "trained_residual" if self.tracker.motion_model else "kalman_reference",
                "scope": "image_center_pixels", "time": frame.timestamp,
                "distributions": [{"track_id": track_id, "mean": pred.mean.tolist(),
                                   "covariance": pred.covariance.tolist()} for track_id, pred in predictions.items()],
            }
        if self.road:
            row["v2_context"] = self.road_current if not dropped else {"status": "unknown", "reason": "frame_dropped"}
        if self.observer:
            from .observability import TrackFrameEvidence

            if action and action.reason not in ("baseline", "value", "random"):
                row.setdefault("appearance_work", {}).setdefault("limit_reasons", []).append(action.reason)
            states = tuple(
                TrackFrameEvidence(item.track_id, item.label, item.source_time, len(item.history_timestamps),
                                   item.image_box if item.observation == "prediction" else None)
                for item in evidence
            )
            row["v2_road_events"] = self.observer.observe(
                row, sequence=frame.sequence, frame_index=frame.index, timestamp=frame.timestamp,
                image_shape=frame.image.shape[:2], states=states,
            )

    def summary(self):
        return {"v2_protocol": PROTOCOL, "v2_crop_plans": dict(self.crop_plans),
                "v2_crop_actions": dict(self.crop_actions), "v2_crop_search": dict(self.crop_search),
                **({"v2_factorized_search": dict(self.factorized_audit)} if self.options.crop_optimizer == "factorized" else {}),
                **({"v2_road_wait": dict(self.road_wait_audit)} if self.options.vru_reserve_policy == "bounded-wait" else {}),
                **({"v2_motion_recovery": {
                    **dict(self.motion_recovery_audit),
                    "mechanism_status": (
                        "ACTIVE" if self.motion_recovery_audit.get("aux_candidates_generated", 0) > 0
                        else "NO_AUXILIARY_RECOVERY_CANDIDATES"
                    ),
                }} if self.options.motion == "recovery" else {}),
                "v2_motion_distributions": self.motion_records, "v2_aligned_context_frames": self.road_records}
