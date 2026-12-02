"""Mine temporal and motion supervision from verified, causally replayed BDD100K inputs."""

from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..core import load_config
from ..datasets.bdd100k import find_root, frame_index, frames, track_annotations
from ..datasets.common import digest_file, write_json
from ..datasets.partitions import load_policy, verified_membership
from ..learning.appearance import load_appearance_encoder, load_checkpoint
from ..learning.competition import ComponentReservoir, connected_components
from ..learning.data import read_samples
from ..learning.detector_supervision import detector_frames, update_identity_anchors
from ..runtime import CacheReader, PhaseMotion
from ..sources import natural_key
from .config import V2Options, parse_options
from .motion import MOTION_FEATURES, MOTION_PROTOCOL, save_motion_replay, train_motion_replay
from .temporal import (
    TEMPORAL_PROTOCOL, WINDOW_TARGET, pack_pair, save_temporal_replay, train_missing_temporal, window_outcome,
)


@dataclass(frozen=True)
class FixedReplay:
    cfg: object
    tracker: object
    encoder: object
    frames: object
    contract: dict
    manifest: dict
    samples: list
    annotations: dict
    road: object | None = None


@contextmanager
def fixed_replay(args, *, allow_integrated=False, allow_road=False, include_source_receipts=False):
    """Only the explicitly approved training/development sequence subset can produce rows."""
    from .binding import appearance_identity, make_tracker, operational_inputs, verify_scope
    from .road import configured_road

    if args.role not in ("train", "development") or args.observation_policy not in ("full", "selective"):
        raise ValueError("Replay requires train/development and full/selective appearance")
    if not 0 < args.minimum_iou <= 1 or not 0 <= args.identity_margin < args.minimum_iou:
        raise ValueError("Require a positive proposal IoU and a lower nonnegative identity margin")
    root = find_root(Path(args.root).resolve())
    policy_path = Path(args.policy)
    policy = load_policy(policy_path)
    for split in ("train", "val"):
        verified_membership(root / "images" / "track" / split, policy, split)
    split = "train" if args.role == "train" else "val"
    subset = set(args.sequence or policy[args.role])
    if not subset <= policy[args.role]:
        raise ValueError("Replay cannot access final/evaluation sequences or other split roles")
    samples = read_samples(Path(args.index), split)
    if {sample.sequence for sample in samples} - policy[args.role]:
        raise ValueError("Role-specific appearance index contains sequences from another split")
    samples = [sample for sample in samples if sample.sequence in subset]
    if not samples:
        raise ValueError("No indexed appearance observations in selected replay sequences")

    template = load_config(Path(args.detector_config).resolve())
    if (
        template.tracker_kind != "adaptive" or template.frame_stride != 1 or template.perturbation
        or template.fps not in (5, None) or template.routing or template.replay_fps or template.replay_deadline_ms
        or template.latency_budget_ms or template.gpu_memory_budget_mb
        or template.refresh_interval or template.refresh_encoder_checkpoint
        or template.detector.kind not in ("yolo", "rfdetr") or template.detector.strong_weights
        or template.detector.adaptive_resolution or not template.encoder_checkpoint
    ):
        raise ValueError("Mining needs fixed YOLO/RF-DETR, native MOT timeline and one appearance encoder")
    template_options = parse_options(template.v2) or V2Options()
    if template_options.crop_policy != "baseline":
        raise ValueError("Mining starts from a fixed full or selective reference policy")
    if (template_options.road_replay or template_options.road_head) and not (allow_road or allow_integrated):
        raise ValueError("This mining control does not enable road semantics")
    if not allow_integrated and (template_options.temporal != "off" or template_options.motion != "off"):
        raise ValueError("Temporal and motion reference mining expects independently controlled baseline mechanisms")
    tracker_settings = {
        **template.tracker, "association": "learned" if template_options.temporal != "off" else "heuristic",
        "record_candidates": True,
    }
    if args.observation_policy == "full":
        tracker_settings.update(scheduler="full", max_features=None)
    elif tracker_settings.get("scheduler") not in ("ambiguity", "budget"):
        raise ValueError("Selective mining requires ambiguity/budget scheduler in the config")
    options = replace(template_options, capture_training=True, trace=True)
    cfg = replace(template, run_profile="demo", tracker=tracker_settings, association_checkpoint=None, v2=asdict(options))

    checkpoint = Path(cfg.encoder_checkpoint)
    appearance_sha = appearance_identity(cfg)
    if checkpoint.suffix.lower() != ".pt":
        raise ValueError("Replay training requires the local PyTorch appearance checkpoint")
    source = SimpleNamespace(source=str(root / "images" / "track" / split), source_kind="mot")
    paths = {key: Path(getattr(args, key)) for key in ("index", "detection_cache", "cache_pin")}
    with closing(CacheReader(paths["detection_cache"], cfg, source, paths["cache_pin"])) as cache:
        contract = operational_inputs(cfg, cache.contract, cache.models, appearance_sha)
        encoder_state = load_checkpoint(checkpoint, "appearance")
        if set(encoder_state["train_sequences"]) - policy["train"]:
            raise ValueError("Appearance checkpoint includes non-training sequences")
        tracker = make_tracker(cfg, inputs=contract)
        road = configured_road(options, cfg.device)
        if args.role == "development":
            policy_sha = digest_file(policy_path)["sha256"]
            verify_scope(tracker, {"role": args.role, "sequences": subset, "policy_sha256": policy_sha}, formal=False)
            if road:
                road.require_confirmatory(subset, policy_sha)
        encoder = load_appearance_encoder(checkpoint, cfg.device, cfg.precision,
                                          batch_size=tracker.config.feature_batch_size)
        options_for_stream = SimpleNamespace(split=split, minimum_iou=args.minimum_iou, identity_margin=args.identity_margin)
        annotations = {key: value for key, value in track_annotations(root, split).items() if key in subset}
        manifest = {
            "input_contract": contract, "role": args.role, "observation_policy": args.observation_policy,
            "appearance_sha256": appearance_sha, "split_policy_sha256": digest_file(policy_path)["sha256"],
            "index_sha256": digest_file(paths["index"])["sha256"],
            "detection_cache_sha256": digest_file(paths["detection_cache"])["sha256"],
            "cache_pin_sha256": digest_file(paths["cache_pin"])["sha256"],
            "minimum_iou": args.minimum_iou, "identity_margin": args.identity_margin,
            "tracker_policy": {
                "association": tracker.config.association, "scheduler": tracker.config.scheduler,
                "max_features": tracker.config.max_features,
            },
        }
        with closing(detector_frames(options_for_stream, root, samples, subset, cache, cfg,
                                     include_source_receipts=include_source_receipts)) as stream:
            yield FixedReplay(cfg, tracker, encoder, stream, contract, manifest, samples, annotations, road)


def _raw_order(path):
    records = sorted(frames(path), key=lambda item: natural_key(Path(item["name"])))
    return [(frame_index(row), row["name"], isinstance(row.get("labels"), list)) for row in records]


def _indexed_samples(samples):
    output = defaultdict(dict)
    for item in samples:
        key = (item.frame_index, item.key)
        if key in output[item.sequence]:
            raise ValueError("Duplicate raw frame/identity in replay index")
        output[item.sequence][key] = item
    return output


def _visible_window(identity, index, order, samples, horizon):
    current = order[index][0]
    outcomes = []
    for offset in range(1, horizon + 1):
        if index + offset >= len(order):
            outcomes.append("sequence-end")
            continue
        native, name, has_labels = order[index + offset]
        item = samples.get((native, identity))
        if not has_labels or native != current + offset or item is None or Path(item.image).name != name:
            outcomes.append("unknown")
        else:
            outcomes.append("occluded" if item.occluded else "visible")
    return window_outcome(outcomes, horizon=horizon)


def _capture(replay, consumer):
    from .road import frame_context

    tracker = replay.tracker
    annotations = _indexed_samples(replay.samples)
    audit = Counter()
    for sequence, source in groupby(replay.frames, key=lambda row: row[0]):
        tracker.reset()
        camera = PhaseMotion(replay.cfg.camera_motion)
        order = _raw_order(replay.annotations[sequence])
        anchors, quarantined = {}, set()
        for _, index, time, frame, detections, identities, statuses, counts in source:
            if not 0 <= index < len(order):
                raise ValueError("Frame ordinal exceeds verified annotation sequence")
            _, scene = frame_context(replay.road, frame, sequence, index, time)
            tracker.update(detections, time, frame, replay.encoder, camera_shift=camera.step(frame), scene=scene)
            audit.update(counts)
            audit["frames"] += 1
            consumer(sequence, index, time, identities, statuses, order, annotations[sequence], anchors, audit)
            update_identity_anchors(anchors, quarantined, tracker.last_assignments, identities, statuses, audit)
    return audit


def mine_temporal(args):
    if not 1 <= args.slots <= 16 or not 1 <= args.window_horizon <= 5 or args.output.suffix != ".npz":
        raise ValueError("Invalid replay slots, window horizon or output extension")
    reservoir = ComponentReservoir(args.edge_capacity, args.component_edge_limit, args.seed)
    with fixed_replay(args) as replay:
        tracker = replay.tracker
        dimension = replay.encoder.model.dimension

        def collect(sequence, frame, time, identities, statuses, order, samples, anchors, audit):
            candidate_payloads = []
            for key, (vector, items, history, relations) in tracker.last_mining_pairs.items():
                track, index = key
                identity = anchors.get(track)
                status = statuses[index]
                if identity is None or status in ("ignored", "uncertain"):
                    continue
                label = int(identity == identities[index])
                embedding = tracker.last_mining_embeddings.get(index)
                tensors = pack_pair(items, embedding, time, args.slots, dimension, history,
                                    missing_reason=tracker.last_missing_reasons.get(index, "not-requested"))
                outcome = _visible_window(identity, frame, order, samples, args.window_horizon)
                audit["missing_query_edges"] += int(not tensors[3])
                audit["missing_query_with_history_edges"] += int(not tensors[3] and tensors[2].any())
                candidate_payloads.append((key, vector, label, status == "matched", tensors, relations, outcome))
            for indices in connected_components([row[0] for row in candidate_payloads]):
                reservoir.add(len(indices), lambda indices=indices: (
                    sequence, frame, [candidate_payloads[index] for index in indices]))

        audit = _capture(replay, collect)
        retained = reservoir.retained()
        if not retained:
            raise ValueError(f"No complete replay components retained: {reservoir.audit()}")
        sequences = sorted({sequence for sequence, _, _ in retained})
        sequence_index = {sequence: index for index, sequence in enumerate(sequences)}
        result = {key: [] for key in (
            "vectors", "query", "history", "valid", "present", "reason", "relations",
            "labels", "group_keys", "rank_trusted", "component", "window_labels",
        )}
        for component, (sequence, frame, members) in enumerate(retained):
            for (track, det), vector, label, trusted, tensors, relations, outcome in members:
                for key, value in zip(("query", "history", "valid", "present", "reason"), tensors):
                    result[key].append(value)
                for key, value in (
                    ("vectors", vector), ("relations", relations), ("labels", label),
                    ("group_keys", (sequence_index[sequence], frame, 0, track, det)),
                    ("rank_trusted", trusted), ("component", component), ("window_labels", outcome),
                ):
                    result[key].append(value)
        arrays = {key: np.asarray(rows) for key, rows in result.items()}
        if set(arrays["labels"]) != {0, 1}:
            raise ValueError("Retained temporal components lack a trusted positive or a negative")
        manifest = {
            **replay.manifest, "protocol": TEMPORAL_PROTOCOL, "sequences": sequences, "slots": args.slots,
            "embedding_dimension": dimension, "window_target": WINDOW_TARGET, "window_horizon": args.window_horizon,
            "audit": {**audit, **reservoir.audit()}, "seed": args.seed,
        }
        save_temporal_replay(args.output, arrays, manifest)
        write_json(args.output.with_suffix(".manifest.json"), manifest)
        return manifest


def mine_motion(args):
    if args.output.suffix != ".npz" or args.row_capacity < 1:
        raise ValueError("Motion replay requires a .npz output and positive row capacity")
    from .binding import motion_inputs

    with fixed_replay(args, allow_integrated=True, allow_road=True) as replay:
        rows = []
        rng = np.random.default_rng(args.seed)

        def collect(sequence, frame, time, identities, statuses, order, samples, anchors, audit):
            native, name, has_labels = order[frame]
            for track_id, example in replay.tracker.last_motion_examples.items():
                identity = anchors.get(track_id)
                marker = samples.get((native, identity))
                if not has_labels or marker is None or marker.occluded or Path(marker.image).name != name:
                    audit["motion_target_censored"] += 1
                    continue
                x1, y1, x2, y2 = marker.bbox
                row = (sequence, example, ((x1 + x2) * .5, (y1 + y2) * .5))
                audit["motion_targets"] += 1
                if len(rows) < args.row_capacity:
                    rows.append(row)
                else:
                    replacement = int(rng.integers(audit["motion_targets"]))
                    if replacement < args.row_capacity:
                        rows[replacement] = row

        audit = _capture(replay, collect)
        manifest = {
            **replay.manifest, "protocol": MOTION_PROTOCOL, "feature_order": list(MOTION_FEATURES),
            "input_contract": motion_inputs(replay.cfg, replay.contract),
            "sequences": sorted({row[0] for row in rows}), "seed": args.seed,
            "row_capacity": args.row_capacity, "audit": {**audit, "motion_targets_retained": len(rows)},
        }
        save_motion_replay(args.output, rows, manifest)
        write_json(args.output.with_suffix(".manifest.json"), manifest)
        return manifest


def add_replay_arguments(parser):
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True, help="Role-specific BDD100K appearance index")
    parser.add_argument("--policy", type=Path, required=True, help="Verified sequence split policy JSON")
    parser.add_argument("--detector-config", type=Path, required=True)
    parser.add_argument("--detection-cache", type=Path, required=True)
    parser.add_argument("--cache-pin", type=Path, required=True)
    parser.add_argument("--role", choices=("train", "development"), default="train")
    parser.add_argument("--observation-policy", choices=("full", "selective"), default="selective")
    parser.add_argument("--sequence", action="append", help="Select explicitly enumerated sequences within the role")
    parser.add_argument("--minimum-iou", type=float, default=.5)
    parser.add_argument("--identity-margin", type=float, default=.1)
    parser.add_argument("--output", type=Path, required=True)


def add_commands(commands):
    temporal = commands.add_parser("mine-temporal", help="Replay actual fixed detections and on-demand crops")
    add_replay_arguments(temporal)
    temporal.add_argument("--slots", type=int, default=6)
    temporal.add_argument("--window-horizon", type=int, default=2)
    temporal.add_argument("--edge-capacity", type=int, default=40000)
    temporal.add_argument("--component-edge-limit", type=int, default=128)
    temporal.add_argument("--seed", type=int, default=19)
    temporal.set_defaults(handler=mine_temporal)

    motion = commands.add_parser("mine-motion", help="Record pre-association Kalman state with offline position labels")
    add_replay_arguments(motion)
    motion.add_argument("--row-capacity", type=int, default=100000)
    motion.add_argument("--seed", type=int, default=19)
    motion.set_defaults(handler=mine_motion)

    temporal_train = commands.add_parser("train-temporal", help="Train V2 missing-aware Cross-Attention")
    temporal_train.add_argument("--input", type=Path, required=True)
    temporal_train.add_argument("--policy", type=Path, required=True)
    temporal_train.add_argument("--output", type=Path, required=True)
    temporal_train.add_argument("--device", default="cpu")
    temporal_train.add_argument("--hidden", type=int, default=64)
    temporal_train.add_argument("--heads", type=int, default=4)
    temporal_train.add_argument("--epochs", type=int, default=10)
    temporal_train.add_argument("--lr", type=float, default=1e-3)
    temporal_train.add_argument("--batch-size", type=int, default=128)
    temporal_train.add_argument("--accumulate", type=int, default=1)
    temporal_train.add_argument("--seed", type=int, default=19)
    temporal_train.add_argument("--deterministic", action="store_true")
    temporal_train.add_argument("--amp", action="store_true")
    temporal_train.add_argument("--resume", type=Path)
    temporal_train.add_argument("--memory-fraction", type=float)
    temporal_train.add_argument("--mask-mode", choices=("legacy", "independent"), default="independent")
    temporal_train.add_argument("--local-relations", action="store_true")
    temporal_train.add_argument("--ranking-weight", type=float, default=.25)
    temporal_train.add_argument("--ranking-temperature", type=float, default=.10)
    temporal_train.add_argument("--ranking-margin", type=float, default=.10)
    temporal_train.add_argument("--window-weight", type=float, default=0.)
    temporal_train.set_defaults(handler=train_missing_temporal)

    motion_train = commands.add_parser("train-motion", help="Fit bounded center residual and optionally calibrate")
    motion_train.add_argument("--input", type=Path, required=True)
    motion_train.add_argument("--policy", type=Path, required=True)
    motion_train.add_argument("--output", type=Path, required=True)
    motion_train.add_argument("--calibration", type=Path, help="Separate held-out sequence artifact")
    motion_train.add_argument("--calibration-role", choices=("train", "development"), default="train")
    motion_train.add_argument("--coverage", type=float, default=.90)
    motion_train.add_argument("--regularization", type=float, default=.01)
    motion_train.add_argument("--max-iterations", type=int, default=150)
    motion_train.set_defaults(handler=train_motion_replay)
