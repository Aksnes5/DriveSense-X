"""Replay one road-reservation decision from identical state on held-out inputs."""

from argparse import ArgumentParser, ArgumentTypeError
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..datasets.partitions import load_policy
from ..learning.contract import sha256_string
from ..learning.detector_supervision import update_identity_anchors
from .binding import cost_signature, value_signature, verify_scope
from .crop_plan_audit import _file_record
from .evidence import CropReplayBudget
from .mining import add_replay_arguments, fixed_replay
from .tracker import V2Tracker
from .value import ENCODER_COST_SCOPE, MINING_PROTOCOL, CostProfile, CropValueModel
from .value_mining import MAX_ROLLOUT_FRAMES, _digest, _native_windows, _visible_snapshot


PROTOCOL = "drivesense-road-wait-identity-intervention-v1"
POLICIES = ("static", "bounded-wait")


def _state_digest(tracker):
    wait = tracker._road_wait
    return _digest({"tracker": _visible_snapshot(tracker), "wait_frame": wait.frame_index,
                    "wait_ledger": [(key, asdict(value)) for key, value in sorted(wait.waiting.items())]})


@dataclass(frozen=True)
class Action:
    encoded: tuple
    reasons: tuple
    detection_outcomes: dict
    promotions: tuple
    dispatch_revocations: tuple
    planner_reason: str
    memory_events: tuple
    scorer_missing_reasons: tuple = ()

    @property
    def effective_input(self):
        return self.encoded, self.scorer_missing_reasons

    def receipt(self):
        return {"encoded_crops": self.encoded, "budget_omissions": [i for i, reason in self.reasons if reason == "budget"],
                "wait_promotions": self.promotions, "revoked_at_dispatch": self.dispatch_revocations,
                "planner_reason": self.planner_reason, "memory_events": self.memory_events,
                "scorer_missing_reasons": self.scorer_missing_reasons}


def _known_observations(observation):
    known = {i: identity for i, identity in observation.identity_truth({}).detections.items() if identity is not None}
    repeated = {identity for identity, count in Counter(known.values()).items() if count > 1}
    return {i: identity for i, identity in known.items() if identity not in repeated}, len(repeated)


def _identity_receipts(observation, anchors, prior_gaps, static, aged, *, preceding_input_gaps=()):
    known, repeated = _known_observations(observation)

    def endpoint(action, index, predecessor):
        outcome = action.detection_outcomes[index]
        if outcome["state"] != "confirmed":
            return outcome["state"]
        return "same_id" if outcome["track_id"] == predecessor else "different_id"

    receipts = []
    for index, identity in sorted(known.items()):
        if identity not in anchors:
            continue
        predecessor = anchors[identity]
        label = TRACK_CLASSES[observation.detections[index].class_id]
        receipts.append({"detection_index": index, "predecessor": predecessor, "class": label,
                         "prior_tracker_gap": predecessor in prior_gaps,
                         "previous_shared_input_without_trusted_detection": predecessor in preceding_input_gaps,
                         "static": endpoint(static, index, predecessor), "bounded-wait": endpoint(aged, index, predecessor),
                         "tracker_outcomes": {"static": static.detection_outcomes[index],
                                              "bounded-wait": aged.detection_outcomes[index]}})
    coverage = {"detector_rows": len(observation.detections), "trusted_unique_detector_rows": len(known),
                "duplicate_trusted_identities": repeated, "common_anchored_opportunities": len(receipts),
                "trusted_detector_rows_without_anchor": len(known) - len(receipts),
                "predecessors_without_trusted_detection": len(anchors) - len(receipts),
                **{f"proposal_{status}": count for status, count in Counter(observation.statuses).items()}}
    return receipts, coverage


class RoadWaitIntervention:
    """Commit a single reference history, forking only inside a native frame window."""

    def __init__(self, tracker, encoder, *, budgets, horizon=2, reference="static"):
        budgets = tuple(budgets)
        if (not tracker._capture_static_wait or not tracker.v2_options.capture_training or not tracker.v2_options.trace
                or tracker.v2_options.vru_reserve_policy != reference or reference not in POLICIES):
            raise ValueError("Intervention requires a reference tracker with passive offline waiting enabled")
        if (type(horizon) is not int or not 0 <= horizon <= MAX_ROLLOUT_FRAMES
                or not budgets or not all(isinstance(budget, CropReplayBudget) for budget in budgets)):
            raise ValueError("Declare a bounded continuation and at least one crop budget")
        self.tracker, self.encoder = tracker, encoder
        self.reference, self.budgets, self.horizon = reference, budgets, horizon
        self.options = {policy: replace(tracker.v2_options, vru_reserve_policy=policy) for policy in POLICIES}
        self.sequence, self.prior_index, self.prior_time = None, None, None
        self.completed_sequences = set()
        self.anchors, self.quarantined, self.reference_audit = {}, set(), Counter()
        self.frames = {}

    def _run(self, branch, observation, policy):
        index = observation.frame_index
        if index not in self.frames:
            image, encoder = observation.frozen_appearance(self.encoder)
            self.frames[index] = observation, image, encoder, observation.detector_identity()
        cached, image, encoder, _ = self.frames[index]
        if cached is not observation:
            raise ValueError("Overlapping windows must reuse the same verified native frame")
        budget = self.budgets[index % len(self.budgets)]
        branch.v2_options = self.options[policy]
        branch.update(observation.detections, observation.timestamp, image, encoder,
                      camera_shift=observation.camera_shift, scene=observation.scene,
                      source_frame_index=index, replay_crop_budget=budget)
        trace = branch.last_action
        if (trace.reason.startswith("fallback_") or trace.externally_supplied
                or trace.encoded_crops != trace.requested_crops
                or branch.last_crop_counts["encoded_crops"] != len(trace.encoded_crops)
                or not branch.last_mining_embeddings.keys() >= set(trace.encoded_crops)):
            raise ValueError(f"Unverified road crop action at {observation.sequence}/{index}: {trace.reason}")
        return Action(trace.encoded_crops, tuple(sorted(branch.last_missing_reasons.items())),
                      branch.last_detection_outcomes,
                      tuple(row.detection_index for row in trace.road_wait.candidates if row.advanced_by_wait),
                      tuple(index for index, reason in trace.decisions if reason == "deadline_after_planning"), trace.reason,
                      tuple(branch.last_memory_events),
                      tuple(sorted((track, index, reason) for track, index, present, _, _, reason
                                   in branch.last_temporal_pairs_v2 if not present)))

    def _anchors(self, timestamp):
        active = {track_id: self.anchors[track_id] for track_id, track in self.tracker._tracks.items()
                  if track_id in self.anchors and track.hits >= self.tracker.config.confirm_hits
                  and timestamp - track.observed_at <= self.tracker.config.max_lost_seconds}
        counts = Counter(active.values())
        return {identity: track for track, identity in active.items() if counts[identity] == 1}, sum(
            count > 1 for count in counts.values()
        )

    def _window(self, current, following):
        if len(following) > self.horizon:
            raise ValueError("Native continuation exceeds the declared horizon")
        prior = current
        for offset, future in enumerate(following):
            if (future.sequence != current.sequence or type(future.frame_index) is not int or future.frame_index <= prior.frame_index
                    or not isfinite(future.timestamp) or future.timestamp <= prior.timestamp):
                raise ValueError("Continuation must stay inside one ordered native sequence")
            if (future.frame_index != prior.frame_index + 1
                    or future.timestamp - prior.timestamp > self.tracker.v2_options.vru_wait_max_gap_seconds + 1e-9):
                return following[:offset], "native_gap"
            prior = future
        return following, "complete" if len(following) == self.horizon else "sequence_tail"

    def step(self, current, following=()):
        if (type(current.frame_index) is not int or current.frame_index < 0 or not isfinite(current.timestamp)
                or not current.sequence):
            raise ValueError("Native observations require a sequence, nonnegative frame and finite timestamp")
        future, boundary = self._window(current, tuple(following))
        if self.sequence != current.sequence:
            if current.sequence in self.completed_sequences:
                raise ValueError("Replay returned to a completed sequence")
            if self.sequence is not None:
                self.completed_sequences.add(self.sequence)
            self.tracker.reset()
            self.sequence, self.prior_index, self.prior_time = current.sequence, None, None
            self.anchors.clear()
            self.quarantined.clear()
            self.frames.clear()
        if self.prior_index is not None and (current.frame_index <= self.prior_index or current.timestamp <= self.prior_time):
            raise ValueError("Replay observations must follow native frame and timestamp order")

        anchor_ids, ambiguous_anchors = self._anchors(current.timestamp)
        prior_gaps = {track for track in anchor_ids.values() if self.tracker._tracks[track].misses}
        origin_sha = _state_digest(self.tracker)
        alternate = next(policy for policy in POLICIES if policy != self.reference)
        branches = {self.reference: self.tracker, alternate: self.tracker.snapshot_state().fork()}
        actions = {policy: self._run(branches[policy], current, policy) for policy in POLICIES}
        effective_change = actions["static"].effective_input != actions["bounded-wait"].effective_input
        current_state = {policy: _state_digest(branches[policy]) for policy in POLICIES}
        if not effective_change and (len(set(current_state.values())) != 1 or
                                     actions["static"].detection_outcomes != actions["bounded-wait"].detection_outcomes):
            raise ValueError("Identical crop inputs diverged before the common-policy continuation")

        # Commit offline labels only to the diagnostic index of the reference history.
        # Neither arm or waiting ledger receives them.
        known, _ = _known_observations(current)
        identities = [known.get(index) for index in range(len(current.detections))]
        statuses = ["matched" if index in known else "unknown" for index in range(len(current.detections))]
        update_identity_anchors(self.anchors, self.quarantined, self.tracker.last_assignments,
                                identities, statuses, self.reference_audit)
        for track in tuple(self.anchors):
            if track not in self.tracker._tracks:
                del self.anchors[track]
        self.prior_index, self.prior_time = current.frame_index, current.timestamp
        steps = [self._receipt(current, 0, actions, anchor_ids, prior_gaps, True)]
        if effective_change and future:
            branches[self.reference] = self.tracker.snapshot_state().fork()
            for offset, observation in enumerate(future, 1):
                later = {policy: self._run(branches[policy], observation, self.reference) for policy in POLICIES}
                previous = steps[-1]
                preceding_input_gaps = set(anchor_ids.values()).difference(row["predecessor"] for row in previous["identity_pairs"])
                steps.append(self._receipt(observation, offset, later, anchor_ids, prior_gaps,
                                           previous["equal_work_so_far"], preceding_input_gaps=preceding_input_gaps))
        self.frames.pop(current.frame_index)
        return {"kind": "origin", "sequence": current.sequence, "frame_index": current.frame_index,
                "pre_intervention_state_sha256": origin_sha, "current_branch_state_sha256": current_state,
                "identity_supervision_sha256": _digest([sorted(anchor_ids.items()), current.identities, current.statuses]),
                "confirmed_unique_predecessors": len(anchor_ids), "ambiguous_predecessor_identities": ambiguous_anchors,
                "current_crop_set_changed": actions["static"].encoded != actions["bounded-wait"].encoded,
                "current_missing_reason_changed": actions["static"].reasons != actions["bounded-wait"].reasons,
                "current_effective_input_changed": effective_change, "native_window_boundary": boundary,
                "requested_future_frames": self.horizon, "available_future_frames": len(future), "steps": steps}

    def _receipt(self, observation, offset, actions, anchors, gaps, prior_equal, *, preceding_input_gaps=()):
        static, aged = (actions[policy] for policy in POLICIES)
        identities, denominator = _identity_receipts(observation, anchors, gaps, static, aged,
                                                     preceding_input_gaps=preceding_input_gaps)
        equal = len(static.encoded) == len(aged.encoded)
        row = {"offset": offset, "frame_index": observation.frame_index, "timestamp": observation.timestamp,
               "detector_input_sha256": self.frames[observation.frame_index][3],
               "identity_supervision_sha256": _digest([observation.identities, observation.statuses]),
               "crop_budget": asdict(self.budgets[observation.frame_index % len(self.budgets)]),
               "equal_work_this_frame": equal, "equal_work_so_far": prior_equal and equal,
               "arms": {policy: action.receipt() for policy, action in actions.items()},
               "identity_coverage": denominator, "identity_pairs": identities}
        if observation.annotation_context is not None:
            from .road_wait_context import identity_token

            supervision = [[identity_token(identity) if status == "matched" else None, status]
                           for identity, status in zip(observation.identities, observation.statuses, strict=True)]
            frequencies = Counter(token for token, status in supervision if status == "matched")
            for pair in identities:
                pair["annotation_identity_sha256"] = supervision[pair["detection_index"]][0]
            row.update(annotation_context=observation.annotation_context, annotation_supervision=supervision,
                       cache_frame_sha256=observation.cache_frame_sha256,
                       trusted_annotation_identities=sorted(token for token, count in frequencies.items() if count == 1),
                       identity_supervision_sha256=_digest(supervision))
        return row


class InterventionTotals:
    def __init__(self):
        self.origins = Counter()
        self.followup = defaultdict(Counter)
        self.steps = defaultdict(Counter)
        self.identities = defaultdict(Counter)

    def add(self, record):
        self.origins["all"] += 1
        self.origins["with_unique_predecessor"] += record["confirmed_unique_predecessors"] > 0
        self.origins["ambiguous_predecessor_identities"] += record["ambiguous_predecessor_identities"]
        self.origins["crop_set_changed"] += record["current_crop_set_changed"]
        self.origins["missing_reason_changed"] += record["current_missing_reason_changed"]
        changed = record["current_effective_input_changed"]
        self.origins["effective_input_changed"] += changed
        immediate = record["steps"][0]
        self.origins["effective_change_equal_immediate_work"] += changed and immediate["equal_work_this_frame"]
        self.origins["promotion_without_effective_change"] += (
            bool(immediate["arms"]["bounded-wait"]["wait_promotions"]) and not changed
        )
        if changed:
            self.origins[f'changed_window_{record["native_window_boundary"]}'] += 1
            for offset in range(1, record["requested_future_frames"] + 1):
                counts = self.followup[offset]
                counts["expected"] += 1
                if offset < len(record["steps"]):
                    counts["observed"] += 1
                    counts["observed_without_trusted_identity"] += (
                        record["steps"][offset]["identity_coverage"]["common_anchored_opportunities"] == 0
                    )
                else:
                    counts[record["native_window_boundary"]] += 1
        for row in record["steps"]:
            work = "equal_crop_counts_so_far" if row["equal_work_so_far"] else "different_crop_counts_so_far"
            exposure = "effective_change" if changed else "same_effective_input"
            group = (row["offset"], exposure, work)
            counts = self.steps[group]
            counts["frames"] += 1
            counts.update(row["identity_coverage"])
            for policy in POLICIES:
                counts[f"{policy}_crops"] += len(row["arms"][policy]["encoded_crops"])
                counts[f"{policy}_revoked_at_dispatch"] += len(row["arms"][policy]["revoked_at_dispatch"])
            for item in row["identity_pairs"]:
                strata = ["all", "class:" + item["class"],
                          "prior_tracker_gap" if item["prior_tracker_gap"] else "no_prior_tracker_gap"]
                if item["previous_shared_input_without_trusted_detection"]:
                    strata.append("redetected_after_shared_input_gap")
                for stratum in strata:
                    group_counts = self.identities[group + (stratum,)]
                    static, aged = (item[policy] for policy in POLICIES)
                    group_counts["opportunities"] += 1
                    group_counts[f"{static}->{aged}"] += 1
                    group_counts["improved_same_id"] += static != "same_id" and aged == "same_id"
                    group_counts["lost_same_id"] += static == "same_id" and aged != "same_id"
                    for policy in POLICIES:
                        if item[policy] == "different_id":
                            action = item["tracker_outcomes"][policy]["assignment"]
                            group_counts[f"{policy}_different_id_{action}"] += 1

    def report(self):
        return {"origins": dict(self.origins),
                "changed_origin_followup_denominators": [{"offset": offset, **counts} for offset, counts in sorted(self.followup.items())],
                "frame_denominators": [{"offset": offset, "exposure": exposure, "work": work, **counts}
                                       for (offset, exposure, work), counts in sorted(self.steps.items())],
                "identity_transitions": [{"offset": offset, "exposure": exposure, "work": work, "stratum": stratum,
                                          **counts, "net_same_id": counts["improved_same_id"] - counts["lost_same_id"]}
                                         for (offset, exposure, work, stratum), counts in sorted(self.identities.items())]}


def audit_wait_intervention(args):
    if args.role != "development" or args.observation_policy != "selective":
        raise ValueError("Road wait intervention requires held-out development with a selective reference")
    if (not 0 <= args.rollout_frames <= MAX_ROLLOUT_FRAMES or not 1 <= args.max_crops <= 32
            or not 1 <= args.vru_reserve <= min(4, args.max_crops) or not 1 <= args.vru_wait_cap <= 16
            or not isfinite(args.vru_wait_max_gap_seconds) or not 0 < args.vru_wait_max_gap_seconds <= 2.
            or not isfinite(args.reserve_ms) or args.reserve_ms < 0 or not 1 <= args.expansion_limit <= 65_536
            or args.reference not in POLICIES or not args.budget
            or not all(isinstance(budget, CropReplayBudget) for budget in args.budget)):
        raise ValueError("Invalid budget, road wait or rollout controls")
    outputs = [Path(path).resolve() for path in (args.output, args.frame_witness) if path is not None]
    if len(set(outputs)) != len(outputs) or any(path.exists() for path in outputs):
        raise ValueError("Choose distinct fresh road wait intervention outputs")
    effect_plan_path = getattr(args, "effect_plan", None)
    effect_plan_sha256 = getattr(args, "effect_plan_sha256", None)
    annotation_enabled = getattr(args, "annotation_context", False)
    if annotation_enabled and args.frame_witness is None:
        raise ValueError("Road annotation context requires a frame witness output")
    if (effect_plan_path is None) != (effect_plan_sha256 is None) or (effect_plan_path is not None and args.frame_witness is None):
        raise ValueError("A bound road wait effect plan requires its recorded SHA-256 and a frame witness output")
    effect_plan = None
    if effect_plan_path is not None:
        from .road_wait_effect import read_effect_plan

        effect_plan, _ = read_effect_plan(effect_plan_path, effect_plan_sha256)
        if ("annotation_context_sha256" in effect_plan["comparison"]) != annotation_enabled:
            raise ValueError("Road wait annotation context differs from the registered effect plan")
        provided = {"reference_policy": args.reference, "rollout_frames": args.rollout_frames,
                    "budgets": [asdict(budget) for budget in args.budget], "max_features": args.max_crops,
                    "vru_reserve": args.vru_reserve, "vru_wait_cap": args.vru_wait_cap,
                    "vru_wait_max_gap_seconds": args.vru_wait_max_gap_seconds, "reserve_ms": args.reserve_ms,
                    "expansion_limit": args.expansion_limit, "minimum_iou": args.minimum_iou, "identity_margin": args.identity_margin}
        differing = [name for name, value in provided.items() if effect_plan["comparison"][name] != value]
        if differing:
            raise ValueError(f"Road wait replay controls differ from the registered effect plan: {', '.join(differing)}")
    model, model_sha = _file_record(args.checkpoint, CropValueModel)
    cost, cost_sha = _file_record(args.cost_profile, CostProfile)
    policy = load_policy(args.policy)
    policy_sha = digest_file(args.policy)["sha256"]
    scope = {"role": args.role, "sequences": sorted(set(args.sequence or policy[args.role])), "policy_sha256": policy_sha}
    if effect_plan is not None and scope != effect_plan["scope"]:
        raise ValueError("Road wait replay scope differs from the registered effect plan")
    annotation_context = None
    if annotation_enabled:
        from ..datasets.bdd100k import find_root, track_annotations
        from .road_wait_context import AnnotationContext

        selected = set(scope["sequences"])
        if not selected <= policy["development"]:
            raise ValueError("Road annotation context is limited to registered development sequences")
        paths = track_annotations(find_root(Path(args.root).resolve()), "val")
        if not selected <= paths.keys():
            raise ValueError("Raw BDD road annotations must cover the complete selected development scope")
        annotation_context = AnnotationContext({name: paths[name] for name in selected})
        if effect_plan is not None and _digest(annotation_context.manifest) != effect_plan["comparison"]["annotation_context_sha256"]:
            raise ValueError("Raw BDD road annotations differ from the registered effect plan")
    fit = model.provenance or {}
    train = fit.get("training_sequences")
    if (fit.get("role") != "train" or fit.get("mining_protocol") != MINING_PROTOCOL or fit.get("split_policy_sha256") != policy_sha
            or not isinstance(train, list) or not train or not set(train) <= policy["train"]
            or fit.get("reference_observation_policy") != "selective"
            or not all(sha256_string(fit.get(field)) for field in ("dataset_sha256", "detection_cache_sha256"))):
        raise ValueError("Road wait value checkpoint lacks disjoint selective fitting provenance")
    if cost.kind != "measured" or (cost.scope == ENCODER_COST_SCOPE and args.reserve_ms <= 0):
        raise ValueError("Road wait intervention requires measured costs and a positive reserve for encoder-only capture")

    total = InterventionTotals()
    sequences = defaultdict(InterventionTotals)
    with fixed_replay(args, allow_integrated=True, allow_road=True, include_source_receipts=annotation_enabled) as replay:
        cfg, original, manifest = replay.cfg, replay.tracker, replay.manifest
        expected_value, expected_cost = value_signature(cfg, replay.contract), cost_signature(cfg)
        fit_tracker = fit.get("reference_tracker_policy")
        if (manifest["split_policy_sha256"] != policy_sha or fit["detection_cache_sha256"] == manifest["detection_cache_sha256"]
                or (fit_tracker is not None and fit_tracker != manifest.get("tracker_policy"))):
            raise ValueError("Road wait replay reused fitting inputs or changed the selective reference policy")
        if model.signature != expected_value or cost.signature != expected_cost:
            raise ValueError("Road wait value and cost artifacts must match the active detector, matcher, encoder and device")
        options = replace(original.v2_options, crop_policy="value", crop_optimizer="factorized",
                          crop_expansion_limit=args.expansion_limit, value_checkpoint=str(args.checkpoint),
                          value_target=fit.get("value_target", "immediate"), cost_profile=str(args.cost_profile),
                          reserve_ms=args.reserve_ms, crop_budget_ms=None, vru_reserve=args.vru_reserve,
                          vru_reserve_policy=args.reference, vru_wait_cap=args.vru_wait_cap,
                          vru_wait_max_gap_seconds=args.vru_wait_max_gap_seconds, allow_synthetic_cost=False)
        tracker = V2Tracker(replace(original.config, max_features=args.max_crops), original.scorer,
                            options=options, motion=original.motion_model, value=model, cost=cost,
                            capture_static_wait=True)
        tracker.expected_value_signature, tracker.expected_cost_signature = expected_value, expected_cost
        tracker.value_provenance = fit
        verify_scope(tracker, scope, formal=True)
        intervention = RoadWaitIntervention(tracker, replay.encoder, budgets=args.budget,
                                            horizon=args.rollout_frames, reference=args.reference)
        road_artifacts = {key: digest_file(Path(cfg.v2[key]))["sha256"]
                          for key in ("road_head", "road_backbone", "road_replay") if cfg.v2.get(key)}
        study = {"protocol": PROTOCOL, "scope": scope, "control": "same_preintervention_tracker_state",
                 "budget_mode": "declared_remaining_ms_by_native_index_modulo_schedule",
                 "appearance_mode": "memoized_fixed_rgb_single_crop_no_latency_measurement",
                 "reference_policy": args.reference, "common_continuation_policy": args.reference,
                 "checkpoint": {"sha256": model_sha, "signature": model.signature, "fitting": fit},
                 "cost_profile": {"sha256": cost_sha, "signature": cost.signature, "scope": cost.scope,
                                  "capture_sha256": cost.capture_sha256},
                 "controls": {"budgets": [asdict(budget) for budget in args.budget], "rollout_frames": args.rollout_frames,
                              "tracker": asdict(tracker.config), "reserve_ms": options.reserve_ms,
                              "vru_reserve": options.vru_reserve, "vru_wait_cap": options.vru_wait_cap,
                              "vru_wait_max_gap_seconds": options.vru_wait_max_gap_seconds, "seed": options.seed,
                              "optimizer": options.crop_optimizer, "expansion_limit": options.crop_expansion_limit,
                              "association_mode": options.temporal, "motion_mode": options.motion,
                              "relations": options.relations, "road_feedback": options.road_feedback},
                 "road_context": {"manifest_sha256": getattr(replay.road, "sha256", None),
                                  "model_sha256": replay.road.model_sha256,
                                  "artifacts": road_artifacts} if replay.road else None,
                 "replay": manifest}
        if annotation_context is not None:
            study["annotation_context"] = annotation_context.manifest
        if effect_plan is not None:
            from .road_wait_witness import comparison_contract

            if comparison_contract(study) != effect_plan["comparison"]:
                raise ValueError("Road wait replay inputs or controls differ from the registered effect plan")
            study["effect_plan_sha256"] = effect_plan_sha256
        windows = _native_windows(replay.frames, args.rollout_frames, motion_mode=cfg.camera_motion,
                                  road_provider=replay.road, annotation_context=annotation_context)
        with (atomic_file(args.frame_witness) if args.frame_witness else nullcontext()) as handle:
            if handle is not None:
                handle.write(json_line({"kind": "manifest", **study}) + "\n")
            for current, following in windows:
                record = intervention.step(current, following)
                total.add(record)
                sequences[current.sequence].add(record)
                if handle is not None:
                    handle.write(json_line(record) + "\n")
            if set(sequences) != set(scope["sequences"]):
                raise ValueError("Road wait replay did not process the declared development sequences")
            if annotation_context is not None:
                annotation_context.require_complete()
            if handle is not None:
                handle.write(json_line({"kind": "complete", **total.report()}) + "\n")
        study.update(summary=total.report(), by_sequence={name: result.report() for name, result in sorted(sequences.items())},
                     reference_anchor_audit=dict(intervention.reference_audit),
                     frame_witness_sha256=digest_file(args.frame_witness)["sha256"] if args.frame_witness else None)
    write_json(args.output, study)
    return study


def _budget_pair(value):
    try:
        return CropReplayBudget(*(float(part) for part in value.split(":")))
    except (TypeError, ValueError) as error:
        raise ArgumentTypeError("Use PLANNING_MS:DISPATCH_MS with finite 0 <= dispatch <= planning") from error


def main():
    parser = ArgumentParser(description=__doc__)
    add_replay_arguments(parser)
    parser.set_defaults(role="development")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cost-profile", type=Path, required=True)
    parser.add_argument("--frame-witness", type=Path)
    parser.add_argument("--annotation-context", action="store_true", help="Record independent raw BDD annotation strata")
    parser.add_argument("--effect-plan", type=Path, help="Bind a registered sequence effect plan before replay")
    parser.add_argument("--effect-plan-sha256", help="Previously recorded SHA-256 of --effect-plan")
    parser.add_argument("--budget", type=_budget_pair, action="append", required=True,
                        help="PLANNING_MS:DISPATCH_MS; repeat to cycle by native frame index")
    parser.add_argument("--reserve-ms", type=float, required=True)
    parser.add_argument("--max-crops", type=int, required=True)
    parser.add_argument("--vru-reserve", type=int, default=1)
    parser.add_argument("--vru-wait-cap", type=int, default=3)
    parser.add_argument("--vru-wait-max-gap-seconds", type=float, default=.25)
    parser.add_argument("--rollout-frames", type=int, choices=range(MAX_ROLLOUT_FRAMES + 1), default=2)
    parser.add_argument("--reference", choices=POLICIES, default="static")
    parser.add_argument("--expansion-limit", type=int, default=4096)
    args = parser.parse_args()
    try:
        study = audit_wait_intervention(args)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json_line({"protocol": PROTOCOL, "output": str(args.output), "origins": study["summary"]["origins"]}))


if __name__ == "__main__":
    main()
