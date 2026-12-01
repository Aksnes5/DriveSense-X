"""Mine appearance interventions from versioned fixed-detector BDD MOT replay."""

import json
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..datasets.partitions import load_policy
from ..learning.contract import sha256_string
from ..learning.detector_supervision import update_identity_anchors
from .value import MINING_PROTOCOL, BranchOutcome, CounterfactualSample, CropValueModel, IdentityTruth, counterfactual_label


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


class ValueReplayMiner:
    """Keep one reference trajectory and run isolated one-frame interventions on it."""

    def __init__(self, tracker, encoder, *, interventions_per_frame=4, seed=19):
        if not tracker.v2_options.capture_training or not callable(getattr(encoder, "encode", encoder)):
            raise ValueError("Value mining requires a training tracker and a deterministic appearance encoder")
        if type(interventions_per_frame) is not int or interventions_per_frame < 1:
            raise ValueError("interventions_per_frame must be positive")
        self.tracker, self.encoder = tracker, encoder
        self.interventions_per_frame, self.seed = interventions_per_frame, seed
        self.sequence = None
        self.anchors, self.quarantined, self.stat = {}, set(), Counter()

    def step(self, sequence, frame_index, timestamp, rgb, detections, identities, statuses, *, camera_shift=None, scene=None):
        if self.sequence != sequence:
            self.tracker.reset()
            self.rng = Random(f"{self.seed}:{sequence}")
            self.anchors.clear()
            self.quarantined.clear()
            self.sequence = sequence
        if len(identities) != len(detections) or len(statuses) != len(detections):
            raise ValueError("Identity supervision does not align with frozen detections")
        if any(detection.embedding is not None for detection in detections):
            raise ValueError("Value mining requires raw boxes from the detector, without current appearance")
        frozen = np.array(rgb, copy=True, order="C")
        frozen.flags.writeable = False
        encoder = FrozenFrameEncoder(frozen, self.encoder)
        prefix = _visible_snapshot(self.tracker)
        snapshot_id = _digest(prefix)
        snapshot = self.tracker.snapshot_state()
        detector_input = _digest({
            "sequence": sequence, "frame_index": frame_index, "timestamp": timestamp, "rgb": _array_digest(frozen),
            "camera_shift": camera_shift,
            "boxes": [[item.bbox, item.class_id, item.confidence, item.quality] for item in detections],
        })
        valid_anchors = {
            track_id: anchor for track_id, anchor in self.anchors.items()
            if track_id in self.tracker._tracks
            and timestamp - self.tracker._tracks[track_id].observed_at <= self.tracker.config.max_lost_seconds
        }
        known = {index: identity for index, (identity, status) in enumerate(zip(identities, statuses, strict=True))
                 if status == "matched"}
        truth = IdentityTruth(known, valid_anchors)

        self.tracker.update(detections, timestamp, frozen, encoder, camera_shift=camera_shift, scene=scene)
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
            "action": asdict(action), "crop_candidates": [asdict(candidate) for candidate in pool],
            "camera_shift": camera_shift,
        }
        self.stat["frames"] += 1
        bound = action.budget if action.budget is not None else len(pool)
        if not bound or not pool or not truth.loss({})[1]:
            self.stat["frames_without_intervention_support"] += 1
            return witness, ()

        def branch(tracker, inputs, crops):
            tracker.update(inputs, timestamp, frozen, encoder, camera_shift=camera_shift, forced_crops=crops, scene=scene)
            return BranchOutcome(
                tracker.last_action.encoded_crops, {index: track_id for track_id, index in tracker.last_assignments.items()},
            )

        indices = sorted(candidate.index for candidate in pool)
        trials = self.rng.sample(indices, min(len(indices), self.interventions_per_frame))
        reference = set(action.encoded_crops)
        remaining = action.remaining_ms
        rows = []
        for index in trials:
            others = sorted(reference - {index})
            if len(others) >= bound:
                # Both arms use the same reduced support when the reference saturated its hard cap.
                others.pop(self.rng.randrange(len(others)))
            rows.append(counterfactual_label(
                sequence=sequence, frame_index=frame_index, snapshot=snapshot_id, detector_input=detector_input,
                detections=detections, candidates=pool, selected=others, candidate=index,
                remaining_ms=remaining, fork_state=snapshot.fork, run_branch=branch, truth=truth,
            ))
        self.stat["interventions"] += len(rows)
        self.stat["benefited"] += sum(row.delta > 0 for row in rows)
        self.stat["harmed"] += sum(row.delta < 0 for row in rows)
        self.stat["unchanged"] += sum(row.delta == 0 for row in rows)
        return witness, tuple(rows)


def add_value_mining_arguments(parser):
    from .mining import add_replay_arguments

    add_replay_arguments(parser)
    parser.add_argument("--interventions-per-frame", type=int, default=4)
    parser.add_argument("--seed", type=int, default=19)


def mine_crop_value(args):
    from ..runtime import PhaseMotion
    from .binding import value_signature
    from .mining import fixed_replay
    from .road import frame_context

    observed = set()
    with fixed_replay(args, allow_integrated=True) as replay, atomic_file(args.output) as handle:
        manifest = {
            **replay.manifest, "protocol": MINING_PROTOCOL, "kind": "manifest",
            "input_contract": replay.contract, "value_signature": value_signature(replay.cfg, replay.contract),
            "observation_policy": args.observation_policy, "interventions_per_frame": args.interventions_per_frame,
            "seed": args.seed, "evaluation_window": "one_frame_trusted_existing_identity",
            "encoding": "fixed_individual_crops",
        }
        handle.write(json_line(manifest) + "\n")
        miner = ValueReplayMiner(replay.tracker, replay.encoder, interventions_per_frame=args.interventions_per_frame,
                                 seed=args.seed)
        sequence = None
        for current, frame_index, timestamp, rgb, detections, identities, statuses, _ in replay.frames:
            if current != sequence:
                motion = PhaseMotion(replay.cfg.camera_motion)
                sequence = current
            observed.add(current)
            _, scene = frame_context(replay.road, rgb, current, frame_index, timestamp)
            witness, records = miner.step(current, frame_index, timestamp, rgb, detections, identities, statuses,
                                          camera_shift=motion.step(rgb), scene=scene)
            handle.write(json_line(witness) + "\n")
            for sample in records:
                handle.write(json_line({"kind": "sample", **sample.to_dict()}) + "\n")
        if not miner.stat["interventions"]:
            raise ValueError("No trustworthy target identities with crop intervention support")
        counts = dict(miner.stat)
        handle.write(json_line({"kind": "complete", "statistics": counts, "sequences": sorted(observed)}) + "\n")
    return {"output": str(args.output), "statistics": counts, "role": args.role, "sequences": sorted(observed)}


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
        sequences, seen_frames, rows = set(), set(), []
        witness, complete = None, None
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
                seen_frames.add(key)
                witness = record
            elif kind == "sample":
                row = CounterfactualSample.from_dict(record)
                if (witness is None or row.sequence != witness["sequence"] or row.frame_index != witness["frame_index"]
                        or row.snapshot != witness["snapshot"] or row.detector_input != witness["detector_input"]
                        or [asdict(candidate) for candidate in row.candidates] != witness["crop_candidates"]):
                    raise ValueError("Crop sample and frame witness differ")
                rows.append(row)
            elif kind == "complete":
                complete = record
            else:
                raise ValueError("Unknown crop mining record")
    if (not rows or complete is None or sorted(sequences) != complete.get("sequences")
            or len(seen_frames) != complete["statistics"].get("frames")
            or len(rows) != complete["statistics"].get("interventions")):
        raise ValueError("Crop mining data are missing or incomplete")
    return rows, manifest, complete


def add_value_training_arguments(parser):
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1.0)


def train_crop_value(args):
    records, manifest, _ = read_crop_value_records(args.input, args.policy)
    model = CropValueModel.fit(records, manifest["value_signature"], ridge=args.ridge)
    provenance = {
        "dataset_sha256": digest_file(args.input)["sha256"], "split_policy_sha256": manifest["split_policy_sha256"],
        "training_sequences": sorted({record.sequence for record in records if record.opportunities}),
        "detection_cache_sha256": manifest["detection_cache_sha256"], "role": "train",
        "mining_protocol": MINING_PROTOCOL,
    }
    model = replace(model, provenance=provenance)
    write_json(args.output, model.to_dict())
    return {"checkpoint": str(args.output), "training_rows": model.samples, **provenance}
