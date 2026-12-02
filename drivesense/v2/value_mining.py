"""Mine appearance interventions from versioned fixed-detector BDD MOT replay."""

import json
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import groupby
from math import isfinite
from pathlib import Path
from random import Random

import numpy as np

from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..datasets.partitions import load_policy
from ..learning.contract import sha256_string
from ..learning.detector_supervision import update_identity_anchors
from .evidence import TrackerSnapshot
from .value import (
    MINING_PROTOCOL, BranchOutcome, CounterfactualSample, CropCandidate, CropValueModel, IdentityTruth, counterfactual_label,
    value_fit_rows,
)


ROLLOUT_WINDOW = "fixed_origin_identity_branch_policy_rollout_v1"
IMMEDIATE_WINDOW = "one_frame_trusted_existing_identity"
MAX_ROLLOUT_FRAMES = 5


@dataclass(frozen=True)
class ReplayObservation:
    sequence: str
    frame_index: int
    timestamp: float
    rgb: np.ndarray
    detections: tuple
    identities: tuple
    statuses: tuple
    camera_shift: tuple | None = None
    scene: object | None = None
    scene_identity: str | None = None
    annotation_context: dict | None = None
    cache_frame_sha256: str | None = None

    def detector_identity(self):
        inputs = {
            "sequence": self.sequence, "frame_index": self.frame_index, "timestamp": self.timestamp,
            "rgb": _array_digest(self.rgb), "camera_shift": self.camera_shift,
            "boxes": [[item.bbox, item.class_id, item.confidence, item.quality] for item in self.detections],
        }
        if self.scene_identity is not None:
            inputs["road_context_sha256"] = self.scene_identity
        return _digest(inputs)

    def identity_truth(self, anchors):
        if len(self.identities) != len(self.detections) or len(self.statuses) != len(self.detections):
            raise ValueError("Identity supervision does not align with frozen detections")
        known = {index: identity for index, (identity, status) in enumerate(zip(self.identities, self.statuses, strict=True))
                 if status == "matched"}
        return IdentityTruth(known, anchors)

    def frozen_appearance(self, encoder):
        if any(detection.embedding is not None for detection in self.detections):
            raise ValueError("Value mining requires raw boxes from the detector, without current appearance")
        frozen = np.array(self.rgb, copy=True, order="C")
        frozen.flags.writeable = False
        return frozen, FrozenFrameEncoder(frozen, encoder)


def _digest(value):
    return sha256(json_line(value).encode("utf-8")).hexdigest()


def _array_digest(value):
    array = np.asarray(value)
    result = sha256(json_line((array.shape, array.dtype.str)).encode("utf-8"))
    result.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return result.hexdigest()


def _memory_record(bank):
    def item(entry):
        return [entry.timestamp, entry.quality, entry.reliability, entry.confidence, _array_digest(entry.embedding)]

    return {
        "formal": [item(entry) for entry in bank.items],
        "pending": None if bank.pending is None else item(bank.pending),
        "last_update": bank.last_update,
    }


def _visible_snapshot(tracker):
    """Stable state witness with embedding digests instead of the feature vectors."""
    records = []
    for track_id, track in sorted(tracker._tracks.items()):
        records.append({
            "id": track_id, "class": track.class_id, "box": track.motion.bbox, "last": track.observed_at,
            "created": track.created_at, "hits": track.hits, "misses": track.misses,
            "history": list(track.history), "mean": _array_digest(track.motion.mean),
            "covariance": _array_digest(track.motion.covariance), "memory": _memory_record(track.memory),
            "other_banks": {key: _memory_record(bank) for key, bank in track.memory_banks.items()},
        })
    return {
        "tracks": records, "next_id": tracker._next_id, "previous_time": tracker._last_timestamp,
        "previous_frames": tracker.metrics.frames, "space": tracker._embedding_space,
        "dimensions": tracker._space_dimensions, "rng": tracker.rng.bit_generator.state,
    }


class FrozenFrameEncoder:
    """Reuse a fixed per-crop encoder result across interventions on one RGB frame."""

    def __init__(self, image, encoder):
        self.image = image
        self.encode_one = getattr(encoder, "encode", encoder)
        self.memo = {}

    def __call__(self, image, boxes):
        if image is not self.image:
            raise ValueError("This counterfactual encoder can only encode the frozen RGB frame")
        result = []
        for box in np.asarray(boxes, dtype=np.float32):
            key = tuple(float(value) for value in box)
            if key not in self.memo:
                values = np.asarray(self.encode_one(image, box[None, :]), dtype=np.float32)
                if values.ndim != 2 or values.shape[0] != 1 or not values.shape[1] or not np.isfinite(values).all():
                    raise ValueError("Frozen appearance encoder must produce a finite vector per crop")
                self.memo[key] = values[0].copy()
                self.memo[key].flags.writeable = False
            result.append(self.memo[key])
        return np.stack(result)


@dataclass(frozen=True)
class FrozenIntervention:
    current: ReplayObservation
    image: np.ndarray
    encoder: FrozenFrameEncoder
    snapshot: TrackerSnapshot
    candidates: tuple[CropCandidate, ...]
    bound: int
    truth: IdentityTruth
    future_truth: tuple[IdentityTruth, ...]
    future_inputs: tuple[tuple[ReplayObservation, np.ndarray, FrozenFrameEncoder], ...]

    def apply(self, tracker, detections, crops, *, crop_budget=None, budget_omissions=None):
        tracker.update(detections, self.current.timestamp, self.image, self.encoder,
                       camera_shift=self.current.camera_shift, forced_crops=crops, scene=self.current.scene,
                       feature_budget=crop_budget, forced_budget_omissions=budget_omissions)
        applied = tracker.last_action.encoded_crops
        current_matches = {index: track_id for track_id, index in tracker.last_assignments.items()}
        later = []
        for observation, image, appearance in self.future_inputs:
            tracker.update(observation.detections, observation.timestamp, image, appearance,
                           camera_shift=observation.camera_shift, scene=observation.scene)
            later.append({index: track_id for track_id, index in tracker.last_assignments.items()})
        return BranchOutcome(applied, current_matches, tuple(later))


class ValueReplayMiner:
    """Keep one reference trajectory and fork isolated appearance interventions."""

    def __init__(self, tracker, encoder, *, interventions_per_frame=4, seed=19, rollout_frames=0, unique_anchors=False):
        if not tracker.v2_options.capture_training or not callable(getattr(encoder, "encode", encoder)):
            raise ValueError("Value mining requires a training tracker and a deterministic appearance encoder")
        if type(interventions_per_frame) is not int or interventions_per_frame < 1:
            raise ValueError("interventions_per_frame must be positive")
        if type(rollout_frames) is not int or not 0 <= rollout_frames <= MAX_ROLLOUT_FRAMES:
            raise ValueError("Invalid finite crop intervention rollout horizon")
        if rollout_frames and tracker.v2_options.crop_policy != "baseline":
            raise ValueError("Counterfactual continuation requires a fixed baseline crop policy")
        self.tracker, self.encoder = tracker, encoder
        self.interventions_per_frame, self.seed = interventions_per_frame, seed
        self.rollout_frames = rollout_frames
        self.unique_anchors = unique_anchors or bool(rollout_frames)
        self.sequence = None
        self.anchors, self.quarantined, self.stat = {}, set(), Counter()

    def _continuation(self, current, future, anchors):
        """Use the same post-intervention policy and fixed origin identities in both arms."""
        if len(future) > self.rollout_frames:
            raise ValueError("Unregistered counterfactual continuation exceeds its declared horizon")
        witness = {"status": "right_censored_sequence_end", "frames": [], "opportunities": 0}
        for offset, row in enumerate(future, start=1):
            if (row.sequence != current.sequence or row.frame_index != current.frame_index + offset
                    or not isfinite(row.timestamp) or row.timestamp <= current.timestamp
                    or abs(row.timestamp - current.timestamp - offset / 5) > 1e-6):
                raise ValueError("Counterfactual continuation must be a contiguous native sequence")
            if any(item.embedding is not None for item in row.detections):
                raise ValueError("Counterfactual continuation requires raw detector boxes")
            witness["frames"].append({"index": row.frame_index, "detector_input": row.detector_identity()})
        if len(future) != self.rollout_frames:
            return (), (), witness
        truth = tuple(row.identity_truth(anchors) for row in future)
        witness["opportunities"] = sum(row.loss({})[1] for row in truth)
        if not witness["opportunities"]:
            witness["status"] = "no_trusted_future_observation"
            return (), (), witness
        witness["status"] = "complete"
        return tuple(future), truth, witness

    def step(self, sequence, frame_index, timestamp, rgb, detections, identities, statuses, *,
             camera_shift=None, scene=None, scene_identity=None, continuation=()):
        current = ReplayObservation(sequence, frame_index, timestamp, rgb, tuple(detections),
                                    tuple(identities), tuple(statuses), camera_shift, scene, scene_identity)
        witness, prepared = self.prepare(current, continuation)
        if prepared is None:
            return witness, ()
        pool = prepared.candidates
        indices = sorted(candidate.index for candidate in pool)
        trials = self.rng.sample(indices, min(len(indices), self.interventions_per_frame))
        reference = set(witness["action"]["encoded_crops"])
        rows = []
        for index in trials:
            others = sorted(reference - {index})
            if len(others) >= prepared.bound:
                # Both arms use the same reduced support when the reference saturated its hard cap.
                others.pop(self.rng.randrange(len(others)))
            rows.append(counterfactual_label(
                sequence=sequence, frame_index=frame_index, snapshot=witness["snapshot"],
                detector_input=witness["detector_input"], detections=current.detections, candidates=pool,
                selected=others, candidate=index, remaining_ms=witness["action"]["remaining_ms"],
                fork_state=prepared.snapshot.fork, run_branch=prepared.apply, truth=prepared.truth,
                future_truth=prepared.future_truth,
            ))
        self.stat["interventions"] += len(rows)
        self.stat["benefited"] += sum(row.delta > 0 for row in rows)
        self.stat["harmed"] += sum(row.delta < 0 for row in rows)
        self.stat["unchanged"] += sum(row.delta == 0 for row in rows)
        if self.rollout_frames:
            self.stat["rollout_" + witness["rollout"]["status"]] += len(rows)
            self.stat["future_identity_opportunities"] += sum(row.future_opportunities for row in rows)
        return witness, tuple(rows)

    def prepare(self, current, continuation=()):
        """Advance the reference once and prepare an isolated common intervention frame."""
        if not self.rollout_frames and continuation:
            raise ValueError("A one-frame intervention cannot consume continuation inputs")
        sequence, frame_index, timestamp = current.sequence, current.frame_index, current.timestamp
        if self.sequence != sequence:
            self.tracker.reset()
            self.rng = Random(f"{self.seed}:{sequence}")
            self.anchors.clear()
            self.quarantined.clear()
            self.sequence = sequence
        detections, identities, statuses = current.detections, current.identities, current.statuses
        frozen, encoder = current.frozen_appearance(self.encoder)
        prefix = _visible_snapshot(self.tracker)
        snapshot_id = _digest(prefix)
        snapshot = self.tracker.snapshot_state()
        detector_input = current.detector_identity()
        valid_anchors = {
            track_id: anchor for track_id, anchor in self.anchors.items()
            if track_id in self.tracker._tracks
            and timestamp - self.tracker._tracks[track_id].observed_at <= self.tracker.config.max_lost_seconds
        }
        ambiguous_anchors = 0
        if self.unique_anchors:
            repeated = Counter(valid_anchors.values())
            ambiguous_anchors = sum(quantity > 1 for quantity in repeated.values())
            valid_anchors = {track_id: identity for track_id, identity in valid_anchors.items() if repeated[identity] == 1}
        truth = current.identity_truth(valid_anchors)
        future, future_truth, rollout = ((), (), None)
        if self.rollout_frames:
            future, future_truth, rollout = self._continuation(current, continuation, valid_anchors)
            rollout["ambiguous_origin_identities"] = ambiguous_anchors

        self.tracker.update(detections, timestamp, frozen, encoder, camera_shift=current.camera_shift, scene=current.scene)
        update_identity_anchors(self.anchors, self.quarantined, self.tracker.last_assignments, identities,
                                statuses, self.stat)
        self.anchors = {track_id: identity for track_id, identity in self.anchors.items()
                        if track_id in self.tracker._tracks}
        self.quarantined.intersection_update(self.tracker._tracks)
        action = self.tracker.last_action
        pool = self.tracker.last_crop_inputs
        witness = {
            "kind": "frame", "sequence": sequence, "frame_index": frame_index, "timestamp": timestamp,
            "snapshot": snapshot_id, "prestate": prefix, "detector_input": detector_input,
            "action": action.to_dict(), "crop_candidates": [asdict(candidate) for candidate in pool],
            "camera_shift": current.camera_shift,
        }
        self.stat["frames"] += 1
        if rollout is not None:
            witness["rollout"] = rollout
        if self.unique_anchors:
            self.stat["ambiguous_origin_identities"] += ambiguous_anchors
        bound = action.budget if action.budget is not None else len(pool)
        if not bound or not pool or not truth.loss({})[1]:
            self.stat["frames_without_intervention_support"] += 1
            return witness, None
        future_inputs = tuple((row, *row.frozen_appearance(self.encoder)) for row in future)
        return witness, FrozenIntervention(current, frozen, encoder, snapshot, pool, bound, truth, future_truth, future_inputs)


def add_value_mining_arguments(parser):
    from .mining import add_replay_arguments

    add_replay_arguments(parser)
    parser.add_argument("--interventions-per-frame", type=int, default=4)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--rollout-frames", type=int, choices=range(MAX_ROLLOUT_FRAMES + 1), default=0,
                        help="Score a bounded same-policy continuation after each appearance intervention")


def _native_windows(frames, horizon, *, motion_mode, road_provider, annotation_context=None):
    """Bound storage to a single native sequence and at most horizon + 1 decoded frames."""
    from ..runtime import PhaseMotion
    from .road import frame_context

    expected_fields = 9 if annotation_context is not None else 8
    for sequence, group in groupby(frames, key=lambda row: row[0]):
        camera = PhaseMotion(motion_mode)
        pending = deque()
        for row in group:
            if len(row) != expected_fields:
                raise ValueError("Native window input does not match the registered annotation mode")
            _, frame_index, timestamp, rgb, detections, identities, statuses, _ = row[:8]
            context, scene = frame_context(road_provider, rgb, sequence, frame_index, timestamp)
            scene_identity = None if context is None else _digest({
                "model_sha256": context.model_sha256, "source_rgb_sha256": context.source_rgb_sha256,
                "frame_index": context.frame_index, "timestamp": context.timestamp, "shape": context.image_shape,
                "confidence": context.confidence, "max_age": context.max_age,
                "alignment": None if context.alignment is None else asdict(context.alignment),
                "probabilities": _array_digest(context.probabilities),
            })
            annotation, cache_identity = None, None
            if annotation_context is not None:
                height, width = rgb.shape[:2]
                source = row[8]
                annotation = annotation_context.frame(sequence, frame_index, width, height, frame_name=source["name"])
                cache_identity = source["cache_frame_sha256"]
            pending.append(ReplayObservation(sequence, frame_index, timestamp, rgb, tuple(detections),
                                             tuple(identities), tuple(statuses), camera.step(rgb), scene, scene_identity,
                                             annotation, cache_identity))
            if len(pending) > horizon:
                current = pending.popleft()
                yield current, tuple(pending)
        while pending:
            current = pending.popleft()
            yield current, tuple(pending)


def mine_crop_value(args):
    from .binding import value_signature
    from .mining import fixed_replay
    horizon = getattr(args, "rollout_frames", 0)
    if type(horizon) is not int or not 0 <= horizon <= MAX_ROLLOUT_FRAMES:
        raise ValueError("Invalid finite crop intervention rollout horizon")
    if Path(args.output).exists():
        raise ValueError("Crop intervention mining needs a fresh output file")
    observed = set()
    with fixed_replay(args, allow_integrated=True) as replay, atomic_file(args.output) as handle:
        manifest = {
            **replay.manifest, "protocol": MINING_PROTOCOL, "kind": "manifest",
            "input_contract": replay.contract, "value_signature": value_signature(replay.cfg, replay.contract),
            "observation_policy": args.observation_policy, "interventions_per_frame": args.interventions_per_frame,
            "seed": args.seed, "evaluation_window": ROLLOUT_WINDOW if horizon else IMMEDIATE_WINDOW,
            "encoding": "fixed_individual_crops",
        }
        if horizon:
            manifest["rollout_frames"] = horizon
        handle.write(json_line(manifest) + "\n")
        miner = ValueReplayMiner(replay.tracker, replay.encoder, interventions_per_frame=args.interventions_per_frame,
                                 seed=args.seed, rollout_frames=horizon)
        for row, future in _native_windows(replay.frames, horizon, motion_mode=replay.cfg.camera_motion,
                                           road_provider=replay.road):
            observed.add(row.sequence)
            witness, records = miner.step(row.sequence, row.frame_index, row.timestamp, row.rgb, row.detections,
                                          row.identities, row.statuses, camera_shift=row.camera_shift, scene=row.scene,
                                          scene_identity=row.scene_identity, continuation=future)
            handle.write(json_line(witness) + "\n")
            for sample in records:
                handle.write(json_line({"kind": "sample", **sample.to_dict()}) + "\n")
        if not miner.stat["interventions"]:
            raise ValueError("No trustworthy target identities with crop intervention support")
        counts = dict(miner.stat)
        handle.write(json_line({"kind": "complete", "statistics": counts, "sequences": sorted(observed)}) + "\n")
    return {"output": str(args.output), "statistics": counts, "role": args.role, "sequences": sorted(observed)}


def _rollout_horizon(manifest):
    window = manifest.get("evaluation_window", IMMEDIATE_WINDOW)
    horizon = manifest.get("rollout_frames", 0)
    if (type(horizon) is not int or not 0 <= horizon <= MAX_ROLLOUT_FRAMES
            or window != (ROLLOUT_WINDOW if horizon else IMMEDIATE_WINDOW)):
        raise ValueError("Crop intervention window and rollout declaration differ")
    return horizon


def _verify_rollout_witnesses(frames, witnesses, horizon):
    ends = {}
    counts = Counter()
    for sequence, index in frames:
        if type(index) is not int or index < 0:
            raise ValueError("Invalid native crop rollout frame number")
        ends[sequence] = max(index, ends.get(sequence, 0))
        counts[sequence] += 1
    if any(counts[sequence] != end + 1 for sequence, end in ends.items()):
        raise ValueError("Crop rollout witness stream has a native frame gap")
    for (sequence, index), window in witnesses.items():
        timestamp = frames[sequence, index][1]
        start = frames[sequence, 0][1]
        if abs(timestamp - start - index / 5) > 1e-6:
            raise ValueError("Crop rollout witness stream does not follow native 5 Hz timestamps")
        expected = [{"index": future, "detector_input": frames[sequence, future][0]}
                    for future in range(index + 1, min(index + horizon, ends[sequence]) + 1)]
        count = window.get("opportunities")
        ambiguous = window.get("ambiguous_origin_identities")
        if type(count) is not int or count < 0 or type(ambiguous) is not int or ambiguous < 0:
            raise ValueError("Invalid future identity support count")
        status = ("right_censored_sequence_end" if len(expected) < horizon else
                  "complete" if count else "no_trusted_future_observation")
        if (window.get("frames") != expected or window.get("status") != status
                or any(not item["detector_input"] for item in expected)
                or status == "right_censored_sequence_end" and count != 0):
            raise ValueError("Crop rollout witnesses disagree with the native continuation")


def read_crop_value_records(path, policy_path, *, role="train"):
    if role not in ("train", "development"):
        raise ValueError("Value mining supports only train and development")
    policy = load_policy(Path(policy_path))
    policy_sha = digest_file(Path(policy_path))["sha256"]
    with Path(path).open(encoding="utf-8") as handle:
        manifest = json.loads(next(handle, "{}"))
        if (manifest.get("protocol") != MINING_PROTOCOL or manifest.get("kind") != "manifest"
                or manifest.get("role") != role or manifest.get("split_policy_sha256") != policy_sha
                or not sha256_string(manifest.get("detection_cache_sha256"))
                or not sha256_string(manifest.get("value_signature"))
                or not isinstance(manifest.get("input_contract"), dict) or not manifest["input_contract"]):
            raise ValueError("Crop value data provenance or policy differs")
        horizon = _rollout_horizon(manifest)
        sequences, seen_frames, rows = set(), {}, []
        continuations = {}
        witness, complete = None, None
        witnessed_samples = set()
        for line in handle:
            record = json.loads(line)
            kind = record.pop("kind")
            if complete is not None:
                raise ValueError("Unexpected row after crop data footer")
            if kind == "frame":
                sequence, frame_index = record["sequence"], record["frame_index"]
                key = sequence, frame_index
                if (sequence not in policy[role] or key in seen_frames
                        or not sha256_string(record.get("detector_input"))
                        or record["snapshot"] != _digest(record["prestate"])):
                    raise ValueError("Invalid or out-of-role crop witness")
                sequences.add(sequence)
                seen_frames[key] = (record["detector_input"], record.get("timestamp"))
                if horizon:
                    timestamp = record.get("timestamp")
                    if (not isinstance(record.get("rollout"), dict) or type(timestamp) not in (int, float)
                            or not isfinite(timestamp)):
                        raise ValueError("Crop rollout frame has no declared continuation")
                    continuations[key] = record["rollout"]
                witness = record
                witnessed_samples.clear()
            elif kind == "sample":
                row = CounterfactualSample.from_dict(record)
                if (witness is None or row.sequence != witness["sequence"] or row.frame_index != witness["frame_index"]
                        or row.snapshot != witness["snapshot"] or row.detector_input != witness["detector_input"]
                        or row.candidates != tuple(CropCandidate(**item) for item in witness["crop_candidates"])):
                    raise ValueError("Crop sample and frame witness differ")
                support_key = row.candidate, tuple(sorted(row.selected))
                if support_key in witnessed_samples:
                    raise ValueError("Duplicate crop intervention in the frame witness")
                witnessed_samples.add(support_key)
                window = witness.get("rollout") if horizon else None
                if (row.future_opportunities != (window.get("opportunities", 0) if window else 0)
                        or (row.future_delta is not None) != bool(window and window.get("status") == "complete")):
                    raise ValueError("Crop rollout sample does not match witnessed future opportunities")
                rows.append(row)
            elif kind == "complete":
                complete = record
            else:
                raise ValueError("Unknown crop mining record")
    if (not rows or complete is None or sorted(sequences) != complete.get("sequences")
            or len(seen_frames) != complete["statistics"].get("frames")
            or len(rows) != complete["statistics"].get("interventions")):
        raise ValueError("Crop mining data are missing or incomplete")
    if horizon:
        _verify_rollout_witnesses(seen_frames, continuations, horizon)
    return rows, manifest, complete


def add_value_training_arguments(parser):
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--future-weight", type=float, default=0.,
                        help="Weight on normalized signed future identity benefit (0 uses the immediate target)")
    parser.add_argument("--complete-rollouts-only", action="store_true",
                        help="Use the same complete rollout rows for the immediate control")


def train_crop_value(args):
    if Path(args.output).exists():
        raise ValueError("Crop value model needs a fresh output artifact")
    records, manifest, _ = read_crop_value_records(args.input, args.policy)
    weight = getattr(args, "future_weight", 0.)
    if type(weight) not in (int, float) or not isfinite(weight) or not 0 <= weight <= 5:
        raise ValueError("Crop value future weight must be between 0 and 5")
    complete = bool(weight) or getattr(args, "complete_rollouts_only", False)
    horizon = _rollout_horizon(manifest)
    if complete and not horizon:
        raise ValueError("Aligned rollout controls require a witnessed multi-frame mining artifact")
    model = CropValueModel.fit(records, manifest["value_signature"], ridge=args.ridge, future_weight=weight,
                              complete_rollouts_only=complete)
    used = value_fit_rows(records, complete_rollouts_only=complete)
    provenance = {
        "dataset_sha256": digest_file(args.input)["sha256"], "split_policy_sha256": manifest["split_policy_sha256"],
        "training_sequences": sorted({record.sequence for record in used}),
        "detection_cache_sha256": manifest["detection_cache_sha256"], "role": "train",
        "mining_protocol": MINING_PROTOCOL,
        "value_target": "rollout" if weight else "immediate",
        "training_rows_basis": "complete_witnessed_rollouts" if complete else "immediate_opportunities",
        "future_weight": weight, "rollout_frames": horizon,
        "reference_observation_policy": manifest.get("observation_policy"),
        "reference_tracker_policy": manifest.get("tracker_policy"),
    }
    model = replace(model, provenance=provenance)
    write_json(args.output, model.to_dict())
    return {"checkpoint": str(args.output), "training_rows": model.samples, **provenance}
