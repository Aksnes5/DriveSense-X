"""Capture synchronized appearance costs from fixed local detection replay."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from platform import machine, processor
from random import Random
from time import perf_counter

import numpy as np

from ..core import array_sha256, load_config, local_file
from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import digest_file, json_line, write_json
from ..datasets.partitions import load_policy, verified_membership
from ..learning.contract import sha256_string
from ..runtime import CacheReader, create_encoder, frame_signature, ready_frames
from ..tracking import TrackerConfig
from ..tracking.types import unit_embedding
from .binding import cost_signature
from .value import ENCODER_COST_SCOPE, CostMeasurement, CostProfile


CAPTURE_PROTOCOL = "drivesense-v2-crop-cost-capture-v1"
CAPTURE_SCOPE = ENCODER_COST_SCOPE
ENCODER_FIELDS = ("preprocess_ms", "transfer_ms", "forward_ms", "output_ms")
UNMEASURED_FIELDS = ("scheduler_ms", "queue_ms")


def validate_capture_evidence(record, measurements):
    """Check the scoped acquisition ledger before turning it into a cost envelope."""
    rows = record.get("sample_evidence")
    meta = record.get("metadata", {})
    if (record.get("protocol") != CAPTURE_PROTOCOL or record.get("scope") != CAPTURE_SCOPE
            or record.get("kind") != "measured" or not isinstance(rows, list) or len(rows) != len(measurements)
            or set(meta.get("unmeasured_fields", ())) != set(UNMEASURED_FIELDS)
            or set(meta.get("measured_fields", ())) != set(ENCODER_FIELDS)):
        raise ValueError("Encoder-only cost capture lacks consistent scope or sample evidence")
    seen = set()
    for timing, evidence in zip(measurements, rows, strict=True):
        frame = evidence.get("frame", {})
        key = frame.get("sequence"), frame.get("index")
        wall, wrapper = evidence.get("wall_ms"), evidence.get("wrapper_ms")
        if (not isinstance(key[0], str) or not key[0] or type(key[1]) is not int or key[1] < 0 or key in seen
                or not all(sha256_string(evidence.get(name)) for name in ("rgb_sha256", "boxes_sha256"))
                or timing.crops != evidence.get("crops") or type(evidence.get("eligible_crops")) is not int
                or evidence["eligible_crops"] < timing.crops
                or not all(type(item) in (float, int) and isfinite(item) and item >= 0 for item in (wall, wrapper))
                or any(getattr(timing, field) != 0 for field in UNMEASURED_FIELDS)):
            raise ValueError("Invalid or duplicate cost capture frame evidence")
        seen.add(key)


@dataclass(frozen=True)
class TimedCropAction:
    measurement: CostMeasurement
    wall_ms: float
    wrapper_ms: float


def measure_encoder_batch(encoder, rgb, boxes, *, clock=perf_counter, synchronize=None):
    """Include the encoder stages, RGB box packing and the tracker's unit normalization."""
    if not 1 <= len(boxes) <= encoder.batch_size:
        raise ValueError("Cost capture requires a single nonempty runtime batch")
    durations = Counter()

    def elapsed(start):
        value = 1000. * (clock() - start)
        if not isfinite(value) or value < 0:
            raise ValueError("The cost capture clock must be finite and monotonic")
        return value

    def phase(name, function, *args):
        if name not in ENCODER_FIELDS:
            raise ValueError(f"Unexpected encoder cost phase {name!r}")
        start = clock()
        result = function(*args)
        if synchronize is not None and name in ("transfer_ms", "forward_ms"):
            synchronize()
        durations[name] += elapsed(start)
        return result

    def pack():
        return np.asarray(boxes, dtype=np.float32)

    def normalize(result):
        array = np.asarray(result, dtype=np.float32)
        if array.ndim != 2 or len(array) != len(boxes) or array.shape[1] < 1:
            raise ValueError("Cost capture received an invalid embedding batch")
        # Keep the normalized vectors alive through the measurement as the tracker does.
        return [unit_embedding(vector) for vector in array]

    if synchronize is not None:
        synchronize()  # Exclude work queued before this isolated crop action.
    start = clock()
    packed = phase("preprocess_ms", pack)
    encoded = encoder.encode_phases(rgb, packed, phase)
    normalized = phase("output_ms", normalize, encoded)
    if set(durations) != set(ENCODER_FIELDS):
        raise ValueError("The encoder did not record every measured cost phase")
    wall = elapsed(start)
    wrapper = max(0., wall - sum(durations.values()))
    durations["output_ms"] += wrapper
    measurement = CostMeasurement(len(normalized), **durations, scheduler_ms=0., queue_ms=0.)
    return TimedCropAction(measurement, wall, wrapper)


def _capture_samples(frame_stream, *, bins, samples_per_bin, warmup_per_bin, seed, measure):
    """Consume at most one batch per source frame and stop when every bin is supported."""
    rng = Random(seed)
    measured, warmed = Counter(), Counter()
    samples, evidence = [], []
    warmup_identity = sha256()
    seen = set()
    scanned = 0
    for frame, boxes in frame_stream:
        scanned += 1
        # The largest outstanding bin has the fewest eligible source frames.
        size = next((size for size in reversed(bins) if measured[size] < samples_per_bin and len(boxes) >= size), None)
        if size is None:
            continue
        identity = frame.sequence, frame.index
        if identity in seen:
            raise ValueError("A source frame was reused in crop cost calibration")
        seen.add(identity)
        selected = [boxes[index] for index in sorted(rng.sample(range(len(boxes)), size))]
        action = measure(frame.image, selected)
        if action.measurement.crops != size:
            raise ValueError("Captured batch size does not match the planned sample bin")
        witness = {"frame": frame_signature(frame), "rgb_sha256": array_sha256(frame.image),
                   "boxes_sha256": sha256(json_line(selected).encode("utf-8")).hexdigest(),
                   "eligible_crops": len(boxes), "crops": size}
        if warmed[size] < warmup_per_bin:
            warmed[size] += 1
            warmup_identity.update((json_line(witness) + "\n").encode("utf-8"))
            continue
        samples.append(action.measurement)
        evidence.append({**witness, "wall_ms": action.wall_ms, "wrapper_ms": action.wrapper_ms})
        measured[size] += 1
        if all(measured[size] == samples_per_bin for size in bins):
            return samples, evidence, {
                "selected_role_frames_scanned": scanned,
                "warmup_source_sha256": warmup_identity.hexdigest(),
            }
    missing = ", ".join(f"{size}: {measured[size]}/{samples_per_bin}" for size in bins if measured[size] < samples_per_bin)
    raise ValueError(f"Insufficient distinct eligible cache frames for measured crop bins ({missing})")


def _selected_sequences(args):
    if args.source_kind == "sequence":
        if args.split_policy or args.role:
            raise ValueError("Split policy and role apply only to native MOT data")
        return None
    if not args.split_policy or args.role not in ("train", "development"):
        raise ValueError("Native MOT cost capture requires a split policy and train or development role")
    split = "train" if args.role == "train" else "val"
    if args.source.name != split or args.source.parent.name != "track":
        raise ValueError(f"Use the original images/track/{split} source for this cost capture role")
    policy = load_policy(args.split_policy)
    verified_membership(args.source, policy, split)
    return policy[args.role]


def _cache_frames(frame_stream, cache, *, config, source_kind, selected):
    for ready in frame_stream:
        frame = ready.frame
        detections, _ = cache.take(frame)
        if selected is not None and frame.sequence not in selected:
            continue
        boxes = [det.bbox for det in detections if det.confidence >= config.high_confidence
                 and (source_kind != "mot" or det.class_id < len(TRACK_CLASSES))]
        yield frame, boxes
    cache.finish()


def capture_cost(args):
    """Emit an auditable measured-only phase ledger consumable by V2 profile-cost."""
    if args.output.exists():
        raise ValueError("Choose a new crop cost capture output path")
    cfg = load_config(args.config)
    artifact = local_file(cfg.encoder_checkpoint, "appearance checkpoint")
    if (artifact.suffix.lower() != ".pt" or cfg.tracker_kind != "adaptive" or cfg.routing
            or cfg.detector.strong_weights or cfg.detector.adaptive_resolution or cfg.refresh_interval
            or cfg.refresh_encoder_checkpoint or cfg.frame_stride != 1 or cfg.perturbation):
        raise ValueError("Capture requires one fixed detector cache and a single native PyTorch appearance space")
    if args.source_kind == "mot" and cfg.fps not in (None, 5):
        raise ValueError("MOT crop cost capture requires the native 5 Hz source clock")
    tracker_config = TrackerConfig(**cfg.tracker)
    bins = tuple(sorted(set(args.bins)))
    if (not bins or len(bins) != len(args.bins) or bins[0] < 1 or bins[-1] > tracker_config.feature_batch_size
            or args.samples_per_bin < 20 or args.warmup_per_bin < 1):
        raise ValueError("Supply unique positive single-batch bins, at least 20 measured frames and one warm-up per bin")
    selected = _selected_sequences(args)
    with closing(CacheReader(args.cache, cfg, args, args.cache_pin)) as cache:
        encoder = create_encoder(cfg)
        if encoder is None or not callable(getattr(encoder, "encode_phases", None)):
            raise ValueError("This encoder backend does not expose measured phase boundaries")
        synchronize = None
        hardware = processor() or machine()
        if encoder.device.type == "cuda":
            from ..learning.appearance import torch_module

            torch = torch_module()
            hardware = {"name": torch.cuda.get_device_name(encoder.device), "cuda": torch.version.cuda}
            synchronize = lambda: torch.cuda.synchronize(encoder.device)
        signature = cost_signature(cfg, hardware=hardware)
        with closing(ready_frames(args, cfg)) as stream:
            samples, evidence, scan = _capture_samples(
                _cache_frames(stream, cache, config=tracker_config, source_kind=args.source_kind, selected=selected),
                bins=bins, samples_per_bin=args.samples_per_bin, warmup_per_bin=args.warmup_per_bin,
                seed=cfg.seed, measure=lambda frame, boxes: measure_encoder_batch(
                    encoder, frame, boxes, synchronize=synchronize,
                ),
            )
        cache_identity = dict(cache.models)
    profile = CostProfile.calibrate(samples, signature, kind="measured", minimum_samples=args.samples_per_bin)
    capture = {
        "protocol": CAPTURE_PROTOCOL, "kind": "measured", "scope": CAPTURE_SCOPE, "signature": signature,
        "metadata": {
            "measured_fields": list(ENCODER_FIELDS), "unmeasured_fields": list(UNMEASURED_FIELDS),
            "excluded_work": ["frame_acquisition", "detector", "scheduler", "queue", "association", "tracking_output"],
            "wall_time": "perf_counter_seconds", "gpu_synchronization": "before_batch_after_transfer_and_forward" if synchronize else None,
            "transfer_scope": "tensor_host_to_encoder_device", "output_scope": "host_copy_unit_normalization_and_wrapper",
            "sampling": "one crop batch per distinct source frame on a prefix, largest outstanding bin first",
            "full_source_replayed": False, "source_kind": args.source_kind, "source_name": args.source.name,
            "encoder_sha256": digest_file(artifact)["sha256"], "detector_models": cache_identity,
            "detector_cache_sha256": digest_file(args.cache)["sha256"],
            "cache_pin_sha256": digest_file(args.cache_pin)["sha256"],
            "split_policy_sha256": digest_file(args.split_policy)["sha256"] if args.split_policy else None,
            "role": args.role, "seed": cfg.seed, "device": cfg.device, "hardware": hardware,
            "precision": cfg.precision,
            "feature_batch_size": tracker_config.feature_batch_size, "eligibility_threshold": tracker_config.high_confidence,
            "warmup_per_bin": args.warmup_per_bin, "required_samples_per_bin": args.samples_per_bin, **scan,
        },
        "measurements": [asdict(sample) for sample in samples], "sample_evidence": evidence,
        "sample_counts": [list(item) for item in profile.sample_counts], "p95_ms": [list(item) for item in profile.p95_ms],
    }
    write_json(args.output, capture)
    return {"output": str(args.output), "scope": CAPTURE_SCOPE, "samples": len(samples), "p95_ms": capture["p95_ms"]}


def add_arguments(parser):
    for name in ("config", "source", "cache", "cache-pin", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-kind", choices=("mot", "sequence"), required=True)
    parser.add_argument("--split-policy", type=Path)
    parser.add_argument("--role", choices=("train", "development"))
    parser.add_argument("--bins", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--samples-per-bin", type=int, default=20)
    parser.add_argument("--warmup-per-bin", type=int, default=3)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_arguments(parser)
    print(json_line(capture_cost(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
