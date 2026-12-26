"""Run a detector and tracker on an ordered local frame stream."""

import gc
import math
from hashlib import sha256
from collections import Counter
from dataclasses import asdict, dataclass, is_dataclass, replace
from itertools import groupby, islice
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from .core import CudaMeasurements, ExperimentConfig, Frame, array_sha256, read_lines, runtime_manifest, validate_replay
from .core import summarize_latencies
from .datasets.bdd100k import DET_CLASSES, TRACK_CLASSES
from .datasets.common import atomic_file, digest_file, json_line, write_json
from .detectors import create_detector
from .sources import PerturbedSource, opencv, prefetch, source_frames
from .tracking import AdaptiveTracker, Detection, TrackerConfig


def milliseconds(start: float) -> float:
    return (perf_counter() - start) * 1000


def frame_signature(frame: Frame) -> dict:
    return {
        "sequence": frame.sequence, "index": frame.index, "name": frame.name,
        "time_seconds": frame.timestamp, "width": frame.image.shape[1], "height": frame.image.shape[0],
    }


class DetectorPolicy:
    """Select model and resolution from the previous frame's uncertainty proxies."""

    def __init__(self, config: ExperimentConfig, timing: CudaMeasurements, factory=create_detector,
                 *, capture_detector_input=False):
        self.config = config
        self.timing = timing
        self.factory = factory
        self.capture_detector_input = capture_detector_input
        self.models = {}
        self.fixed_identities = {}
        if config.routing:
            from .routing import CrossArchitectureRouter

            self.router = CrossArchitectureRouter(config)
        else:
            self.router = None
        self.model_calls = Counter()
        self.model_frames = Counter()
        self.route_overhead = []
        self.switches = 0
        self.load_times = []
        self.eviction_times = []
        self.cache_backend_loads = Counter()
        self.reset()

    def reset(self):
        self.count = 0
        self.small_fraction = 0.0
        self.previous_ms = 0.0
        if self.router is not None:
            self.router.reset()

    def observe(self, boxes, image_area: int, elapsed_ms: float, tracking=None) -> None:
        self.count = len(boxes)
        cutoff = self.config.detector.small_object_area * image_area
        areas = ((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) for d in boxes)
        self.small_fraction = sum(area < cutoff for area in areas) / self.count if self.count else 0
        self.previous_ms = elapsed_ms
        if self.router is not None:
            self.router.observe(boxes, image_area, elapsed_ms, tracking)

    def memory_pressure(self) -> bool:
        budget = self.config.gpu_memory_budget_mb
        free = self.timing.free_bytes() if budget else None
        return free is not None and free < budget * 2**20

    def batch_limit(self, source_kind: str) -> int:
        cfg = self.config
        if (
            source_kind == "camera" or self.router is not None or cfg.detector.adaptive_resolution or cfg.detector.strong_weights
            or cfg.latency_budget_ms is not None or cfg.gpu_memory_budget_mb is not None
        ):
            return 1
        return cfg.batch_size

    def predict_batch(self, frames: list[Frame]):
        if not frames:
            raise ValueError("Detector batch must contain a frame")
        cfg = self.config.detector
        route = None
        latency = self.config.latency_budget_ms
        available = not (latency and self.previous_ms > latency) and not self.memory_pressure()
        resolution = cfg.resolution
        if available and cfg.adaptive_resolution and self.small_fraction >= cfg.small_object_fraction:
            resolution = cfg.adaptive_resolution
        name = "base"
        if available and cfg.strong_weights and self.count >= cfg.strong_at_detections:
            name = "strong"
        if self.router is not None:
            if len(frames) != 1:
                raise ValueError("Causal routing requires one undecided frame per call")
            routing_started = perf_counter()
            name, route = self.router.choose(frames[0].image, pressure=self.memory_pressure(), elapsed_ms=self.previous_ms)
            route["overhead_ms"] = milliseconds(routing_started)
            self.route_overhead.append(route["overhead_ms"])
            cfg = self.router.heavy if name == "heavy" else cfg
            resolution = cfg.resolution
            self.switches += int(route["switched"])
            if self.router.spec.residency == "one" and any(slot != name for slot in self.models):
                eviction_started = perf_counter()
                self.models.clear()
                gc.collect()
                if self.timing.torch is not None:
                    self.timing.torch.cuda.empty_cache()
                self.timing.sync()
                self.eviction_times.append(milliseconds(eviction_started))
                route["eviction_ms"] = self.eviction_times[-1]
        model_load_started = perf_counter()
        loaded = name not in self.models
        if loaded:
            weights = cfg.strong_weights if name == "strong" else cfg.weights
            self.models[name] = self.factory(cfg, weights, self.config.device, self.config.precision)
            self.timing.sync()
        load_ms = milliseconds(model_load_started) if loaded else 0.0
        if loaded:
            self.load_times.append(load_ms)
            self.cache_backend_loads[name] += 1
        model = self.models[name]
        input_sample = None
        if self.capture_detector_input and loaded:
            detections, input_sample = model.predict_with_input_sample(frames, resolution)
        else:
            detections = model.predict(frames, resolution)
        if len(detections) != len(frames):
            raise ValueError("Detector returned a different number of results than provided frames")
        self.timing.sync()
        self.model_calls[cfg.kind] += 1
        self.model_frames[cfg.kind] += len(frames)
        result = {"name": name, "resolution": resolution, "cold_load_ms": load_ms, "kind": cfg.kind}
        if input_sample is not None:
            result["input_sample"] = input_sample
        if route is not None:
            result.update({
                "routing": route,
                "model_sha256": self.router.identities[name]["sha256"],
            })
            detections = [self.router.normalize(name, row) for row in detections]
        elif self.fixed_identities.get(name):
            result["model_sha256"] = self.fixed_identities[name]
        return detections, result


class PhaseMotion:
    """Estimate camera translation by phase correlation; skip unreliable shifts."""

    def __init__(self, mode: str):
        self.mode = mode
        self.previous = None
        self.window = None

    def step(self, image: np.ndarray) -> tuple[float, float] | None:
        if self.mode == "none":
            return None
        cv2 = opencv()
        width, height = image.shape[1], image.shape[0]
        reduced = min(width, 320), min(height, 180)
        gray = cv2.cvtColor(cv2.resize(image, reduced), cv2.COLOR_RGB2GRAY).astype(np.float32)
        previous, self.previous = self.previous, gray
        if previous is None or previous.shape != gray.shape:
            self.window = cv2.createHanningWindow(reduced, cv2.CV_32F)
            return None
        (dx, dy), response = cv2.phaseCorrelate(previous, gray, self.window)
        if not np.isfinite([dx, dy, response]).all() or response < 0.2 or math.hypot(dx, dy) > min(reduced) / 4:
            return None
        return dx * width / reduced[0], dy * height / reduced[1]


class CacheReader:
    def __init__(self, path: Path, config: ExperimentConfig, args, pin_path=None):
        from .cache_contract import configured_identities, detector_contract, read_cache_pin, validate_header

        self.records = read_lines(path)
        try:
            pin = read_cache_pin(pin_path, path) if pin_path else None
            self.header = next(self.records, None)
            self.contract, self.models = validate_header(self.header, pin)
            expected = detector_contract(config, args)
            if self.contract != expected:
                differing = sorted(key for key in self.contract.keys() | expected.keys()
                                   if self.contract.get(key) != expected.get(key))
                raise ValueError(f"Detection cache contract mismatch: {', '.join(differing)}")
            local = configured_identities(config)
            if any(self.models.get(slot) != model for slot, model in local.items()):
                raise ValueError("Detection cache model SHA-256 or backend differs from configured weights")
            if pin is None and local != self.models:
                raise ValueError("Replay requires matching local weights or an explicitly trusted --cache-pin")
        except Exception:
            self.close()
            raise

    def take(self, frame: Frame):
        row = next(self.records, None)
        if not isinstance(row, dict) or row.get("frame") != frame_signature(frame) or (
            row.get("rgb_sha256") != array_sha256(frame.image)
        ):
            raise ValueError(f"Detection cache does not match {frame.sequence}/{frame.name}")
        choice = row.get("detector")
        slots = {"base": "detector", "strong": "strong_detector"}
        if (
            not isinstance(choice, dict) or slots.get(choice.get("name")) not in self.models
            or type(choice.get("resolution")) is not int
            or choice.get("resolution") not in (self.contract["detector"]["resolution"],
                                                 self.contract["detector"]["adaptive_resolution"])
            or type(choice.get("batch_size")) is not int or choice["batch_size"] < 1
        ):
            raise ValueError(f"Invalid detector selection in cache row {frame.sequence}/{frame.name}")
        try:
            detections = [Detection(tuple(item["bbox"]), item["confidence"], item["class_id"]) for item in row["detections"]]
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"Invalid detections in cache row {frame.sequence}/{frame.name}") from exc
        return detections, choice

    def finish(self):
        if next(self.records, None) is not None:
            raise ValueError("Detection cache contains frames after the selected source")

    def close(self):
        self.records.close()


class ReplaySchedule:
    """Clock a fixed offered workload even when decoding or inference falls behind."""

    def __init__(self, fps, deadline_ms):
        self.fps = fps
        self.deadline = deadline_ms / 1000
        self.origin = None
        self.scheduled = None
        self.frames = 0

    def next_arrival(self):
        now = perf_counter()
        if self.origin is None:
            self.origin = now
        self.scheduled = self.origin + self.frames / self.fps
        self.frames += 1
        if now < self.scheduled:
            sleep(self.scheduled - now)

    def milliseconds_from_origin(self, stamp):
        return (stamp - self.origin) * 1000 if stamp is not None else None


@dataclass(frozen=True)
class ReadyFrame:
    frame: Frame
    ready: float
    scheduled: float | None


def ready_frames(args, cfg: ExperimentConfig, selected_sequences=None, replay=None):
    """Timestamp each decoded and perturbed frame before placing it in prefetch."""
    source = source_frames(args.source, args.source_kind, fps=cfg.fps, stride=cfg.frame_stride,
                           selected_sequences=selected_sequences, before_decode=replay.next_arrival if replay else None)
    perturb = PerturbedSource(**cfg.perturbation)

    def stamped():
        try:
            for frame in source:
                if selected_sequences is not None and frame.sequence not in selected_sequences:
                    continue
                frame = perturb.apply(frame, cfg.seed)
                yield ReadyFrame(frame, perf_counter(), replay.scheduled if replay else None)
        finally:
            source.close()

    return prefetch(stamped(), cfg.queue_size)


def ordered_batches(frames, size: int):
    """Yield bounded detector batches without mixing video sequences."""
    for _, sequence in groupby(frames, key=lambda item: item.frame.sequence):
        while batch := list(islice(sequence, size)):
            yield batch


def detection_batches(frames, policy, source_kind, cache=None, replay=None):
    """Emit sequential rows with amortized detector time and batch-level timings."""
    size = 1 if cache is not None or replay is not None else policy.batch_limit(source_kind)
    sequence = None
    for batch in ordered_batches(frames, size):
        if batch[0].frame.sequence != sequence:
            sequence = batch[0].frame.sequence
            policy.reset()
        started = perf_counter()
        if replay is not None and started >= batch[0].scheduled + replay.deadline:
            yield batch[0], None, [], None, None, None
            continue
        if cache is not None:
            detections, choice = cache.take(batch[0].frame)
            yield batch[0], started, detections, choice, milliseconds(started), None
            continue
        outputs, choice = policy.predict_batch([item.frame for item in batch])
        batch_ms = milliseconds(started)
        for index, (arrival, detections) in enumerate(zip(batch, outputs, strict=True)):
            yield arrival, started, detections, {
                **choice, "batch_size": len(batch), "cold_load_ms": choice["cold_load_ms"] if index == 0 else 0.0,
            }, batch_ms / len(batch), batch_ms if index == 0 else None


def cache_detections(args, cfg: ExperimentConfig, detector_factory=create_detector) -> dict:
    from .cache_contract import CACHE_VERSION, configured_identities, detector_contract

    if cfg.replay_fps is not None or cfg.replay_deadline_ms is not None:
        raise ValueError("Generate detection caches with unpaced, complete inputs")
    contract = detector_contract(cfg, args)
    models = configured_identities(cfg)
    if "detector" not in models:
        raise ValueError("Cache creation requires a local detector artifact")
    timing = CudaMeasurements(cfg.device)
    policy = DetectorPolicy(cfg, timing, detector_factory,
                            capture_detector_input=getattr(args, "capture_detector_input", False))
    if policy.capture_detector_input:
        policy.fixed_identities = {"base": models["detector"]["sha256"]}
    manifest = runtime_manifest(cfg, include_models=False, include_tracking_models=False)
    manifest["models"] = models
    output = args.output.resolve()
    pin_path = output.with_suffix(output.suffix + ".pin.json")
    if output.exists() or pin_path.exists():
        raise ValueError(f"Cache output already exists: {output}")
    timing.start()
    latencies, batches_ms, ready_latency = [], [], []
    wall_start = perf_counter()
    with atomic_file(output) as handle:
        handle.write(json_line({
            "type": "detection_cache", "version": CACHE_VERSION, "manifest": manifest,
            "contract": contract, "detector_models": models,
        }) + "\n")
        frames = ready_frames(args, cfg, getattr(args, "selected_sequences", None))
        try:
            for arrival, _, detections, choice, elapsed, batch_ms in detection_batches(frames, policy, args.source_kind):
                frame = arrival.frame
                policy.observe(detections, frame.image.shape[0] * frame.image.shape[1], elapsed)
                latencies.append(elapsed)
                if batch_ms is not None:
                    batches_ms.append(batch_ms)
                handle.write(json_line({
                    "frame": frame_signature(frame), "rgb_sha256": array_sha256(frame.image),
                    "detector": choice,
                    "detections": [{"bbox": detection.bbox, "confidence": detection.confidence,
                                    "class_id": detection.class_id} for detection in detections],
                }) + "\n")
                ready_latency.append(milliseconds(arrival.ready))
            if not latencies:
                raise ValueError("Source produced no frames")
        finally:
            frames.close()
    sha256 = digest_file(output)["sha256"]
    write_json(pin_path, {"version": CACHE_VERSION, "sha256": sha256, "contract": contract, "detector_models": models})
    return {
        "output": str(output), "pin": str(pin_path), "sha256": sha256,
        "detect_latency": summarize_latencies(latencies),
        "detector_batch_latency": summarize_latencies(batches_ms),
        "ready_to_cache_write_latency": summarize_latencies(ready_latency),
        "average_detector_batch_size": len(latencies) / len(batches_ms),
        "fps_with_decode_and_cache": len(latencies) / (perf_counter() - wall_start),
        "peak_torch_vram_mb": timing.peak_mb(),
    }


def create_tracker(cfg: ExperimentConfig, *, args=None):
    if cfg.tracker_kind == "adaptive":
        if cfg.association_checkpoint:
            from .learning import load_association_scorer

            cal_cfg = cfg.association_calibration or {}
            scorer = load_association_scorer(
                cfg.association_checkpoint, device=cfg.device,
                allow_legacy=cfg.run_profile == "demo",
                calibration_mode=cal_cfg.get("mode", "legacy_raw"),
                calibration_sidecar=cal_cfg.get("sidecar"),
            )
            expected = getattr(scorer, "appearance_sha256", None)
            if cfg.run_profile != "demo" and cfg.tracker.get("association") == "learned" and (
                not expected or getattr(scorer, "completed_epochs", 0) < 1
            ):
                raise ValueError("Association checkpoint must declare its appearance SHA-256 and a completed training epoch")
            if expected and cfg.encoder_checkpoint:
                artifact = Path(cfg.encoder_checkpoint)
                if artifact.suffix.lower() == ".onnx":
                    from .datasets.common import read_json

                    actual = read_json(artifact.with_suffix(".onnx.json"))["checkpoint_sha256"]
                else:
                    actual = digest_file(artifact)["sha256"]
                if actual != expected:
                    raise ValueError("Association checkpoint and appearance encoder were trained against different digests")
        else:
            scorer = None
        if cfg.v2:
            from .v2.binding import make_tracker

            return make_tracker(cfg, args=args, legacy_scorer=scorer)
        return AdaptiveTracker(TrackerConfig(**cfg.tracker), scorer=scorer,
                               allow_heuristic_fallback=cfg.run_profile == "demo")
    from .baselines import BoxMOTTracker, NATIVE_BASELINES, create_native_baseline

    if cfg.tracker_kind in NATIVE_BASELINES:
        return create_native_baseline(cfg.tracker_kind, cfg.baseline_config)
    return BoxMOTTracker(
        cfg.tracker_kind, reid_weights=cfg.baseline_weights, device=cfg.device,
        half=cfg.precision == "fp16", parameters=cfg.baseline_config,
    )


def create_encoder(cfg: ExperimentConfig):
    if cfg.encoder_checkpoint is None:
        return None
    if Path(cfg.encoder_checkpoint).suffix.lower() == ".onnx":
        from .deployment import ONNXAppearance

        return ONNXAppearance(cfg.encoder_checkpoint, device=cfg.device, precision=cfg.precision)
    from .learning import load_appearance_encoder

    batch_size = TrackerConfig(**cfg.tracker).feature_batch_size if cfg.tracker_kind == "adaptive" else 64
    return load_appearance_encoder(cfg.encoder_checkpoint, device=cfg.device, precision=cfg.precision,
                                   batch_size=batch_size)


def printable(value):
    if is_dataclass(value) and not isinstance(value, type):
        return printable(asdict(value))
    if isinstance(value, np.ndarray):
        return printable(value.tolist())
    if isinstance(value, np.generic):
        return printable(value.item())
    if isinstance(value, (list, tuple)):
        return [printable(entry) for entry in value]
    if isinstance(value, dict):
        return {str(key): printable(entry) for key, entry in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def track_record(track, forecast) -> dict:
    return {
        "track_id": int(track.track_id), "class_id": int(track.class_id), "bbox": list(map(float, track.bbox)),
        "confidence": float(track.confidence), "forecast_xy": forecast(track.history) if forecast else [],
    }


class VideoWriter:
    def __init__(self, path: Path):
        if path.exists() or path.suffix != ".mp4":
            raise ValueError("Choose a new .mp4 path for the visualization")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.cv2 = opencv()
        self.path = path
        self.writer = None
        self.sequence = None
        self.size = None

    def write(self, frame: Frame, tracks, records, *, fps: float, elapsed: float, detector: dict, label: str):
        cv2 = self.cv2
        image = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
        size = image.shape[1], image.shape[0]
        if self.writer is None:
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            self.sequence, self.size = frame.sequence, size
            if not self.writer.isOpened():
                raise ValueError(f"Cannot start video writer for {self.path}")
        if frame.sequence != self.sequence or size != self.size:
            raise ValueError("Video output requires a single sequence with consistent dimensions")
        for track, row in zip(tracks, records, strict=True):
            x1, y1, x2, y2 = (round(x) for x in row["bbox"])
            color = tuple(64 + (row["track_id"] * value) % 192 for value in (17, 73, 113))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            category = DET_CLASSES[row["class_id"]]
            caption = f"{category} #{row['track_id']} {row['confidence']:.2f}"
            cv2.putText(image, caption, (x1, max(y1 - 5, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            trail = [(round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2))
                     for _, box in track.history]
            for point, next_point in zip(trail, trail[1:]):
                cv2.line(image, point, next_point, color, 1, cv2.LINE_AA)
            for x, y in row["forecast_xy"]:
                cv2.circle(image, (round(x), round(y)), 3, (0, 210, 255), -1)
        detail = f"{label} | {detector['name']} {detector['resolution']} | {elapsed:.1f} ms | {1000 / max(elapsed, 0.01):.1f} FPS"
        cv2.putText(image, detail, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
        self.writer.write(image)

    def close(self):
        if self.writer is not None:
            self.writer.release()


def video_rate(args, cfg: ExperimentConfig) -> float:
    if cfg.fps:
        return cfg.fps / cfg.frame_stride
    if args.source_kind in ("video", "camera"):
        cv2 = opencv()
        source = int(args.source) if args.source_kind == "camera" else str(Path(args.source).expanduser().resolve())
        cap = cv2.VideoCapture(source)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps <= 0 or not math.isfinite(fps):
            raise ValueError("Provide fps in the experiment configuration to render video")
        return fps / cfg.frame_stride
    return (5.0 if args.source_kind == "mot" else 30.0) / cfg.frame_stride


def infer(args, cfg: ExperimentConfig, *, detector_factory=create_detector, tracker=None) -> dict:
    from .forecasting import build_forecaster
    from .gates import require_tracking_inputs, tracking_modules, validate_modules

    setup_started = perf_counter()
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    required_appearance, learned = require_tracking_inputs(cfg)
    validate_replay(cfg)
    replay = None
    if cfg.replay_fps is not None:
        if args.cache or args.video or args.source_kind not in ("mot", "sequence"):
            raise ValueError("Paced replay requires a live model on an image sequence, without cache or video rendering")
        replay = ReplaySchedule(cfg.replay_fps, cfg.replay_deadline_ms)
    if cfg.run_profile not in ("demo", "geometry-smoke") and args.video:
        raise ValueError("Render videos through the demo workflow, outside the formal measurement")
    if getattr(args, "cache_pin", None) and not args.cache:
        raise ValueError("--cache-pin requires --cache")
    if cfg.routing and args.cache:
        raise ValueError("Cross-architecture routing requires live inference")
    if cfg.run_profile != "demo" and not args.cache:
        from .cache_contract import configured_identities

        if "detector" not in configured_identities(cfg):
            raise ValueError("Live formal inference requires a local detector artifact")
    timing = CudaMeasurements(cfg.device)
    cache_path = args.cache.resolve() if args.cache else None
    if tracker is None:
        tracker = create_tracker(cfg, args=args) if cfg.v2 else create_tracker(cfg)
    v2 = None
    if cfg.v2:
        from .v2.integration import RuntimeV2

        v2 = RuntimeV2(cfg, tracker, getattr(args, "evaluation_scope", None))
    deadline_ctrl = None
    if cfg.deadline_controller and cfg.tracker_kind == "adaptive":
        from .tracking.deadline_controller import AdaptiveDeadlineController, DeadlineControllerConfig

        deadline_ctrl = AdaptiveDeadlineController(DeadlineControllerConfig(**cfg.deadline_controller))
    encoder = create_encoder(cfg)
    if required_appearance and encoder is None:
        raise ValueError("Required appearance encoder did not load")
    encoder_meta = getattr(encoder, "provenance", {})
    refresh_encoder = create_encoder(replace(cfg, encoder_checkpoint=cfg.refresh_encoder_checkpoint)) if cfg.refresh_encoder_checkpoint else None
    refresh_meta = getattr(refresh_encoder, "provenance", {})
    if required_appearance and not (
        encoder_meta.get("epoch", 0) > 0 and encoder_meta.get("train_sequences")
        or encoder_meta.get("frozen_pretrained") is True
    ):
        raise ValueError("Formal visual runs require a trained encoder or an explicit frozen pretrained reference")
    if cfg.run_profile != "demo" and refresh_encoder is not None and not (
        refresh_meta.get("epoch", 0) > 0 and refresh_meta.get("train_sequences")
        or refresh_meta.get("frozen_pretrained") is True
    ):
        raise ValueError("Formal refresh requires trained or explicitly frozen pretrained weights")
    if learned and cfg.run_profile != "demo" and getattr(tracker, "scorer", None) is None:
        raise ValueError("Required learned association scorer did not load")
    if learned and cfg.event_audit and cfg.run_profile != "demo":
        from .tracking.association import ASSOCIATION_FEATURE_SCHEMA

        if getattr(tracker.scorer, "feature_schema", None) != ASSOCIATION_FEATURE_SCHEMA:
            raise ValueError("Formal event attribution requires an association checkpoint built from the current feature schema")
    forecast = build_forecaster(cfg.forecast, cfg.device)
    policy = DetectorPolicy(cfg, timing, detector_factory,
                            capture_detector_input=getattr(args, "capture_detector_input", False))
    manifest = runtime_manifest(cfg, include_models=cache_path is None)
    if policy.router is None and cache_path is None:
        policy.fixed_identities = {slot: manifest["models"].get(key, {}).get("sha256")
                                   for slot, key in (("base", "detector"), ("strong", "strong_detector"))}
    if cache_path is not None:
        manifest["detection_cache_sha256"] = digest_file(cache_path)["sha256"]
    manifest["source"] = {"path": args.source, "kind": args.source_kind}
    scope = getattr(args, "evaluation_scope", None)
    if learned and cfg.run_profile != "demo" and (not scope or scope.get("role") not in ("development", "final")):
        raise ValueError("Formal learned association requires a development or final sequence scope")
    if cfg.association_memory_probe and (not learned or not scope or scope.get("role") != "development"):
        raise ValueError("An association memory probe is development-only and requires a learned checkpoint")
    if scope is not None:
        manifest["evaluation_scope"] = scope
        if (set(encoder_meta.get("train_sequences", ())) | set(refresh_meta.get("train_sequences", ()))) & set(scope["sequences"]):
            raise ValueError("Appearance checkpoint includes evaluation sequences")
        if learned:
            if getattr(tracker.scorer, "split_policy_sha256", None) != scope["policy_sha256"]:
                raise ValueError("Learned checkpoint was not trained with this sealed sequence policy")
            if getattr(tracker.scorer, "training_sequences", set()) & set(scope["sequences"]):
                raise ValueError("Learned checkpoint includes evaluation sequences")
    selected = set(scope["sequences"]) if scope is not None else None
    modules = tracking_modules(cfg, tracker, encoder, forecast)
    modules["appearance_provenance"] = encoder_meta if encoder is not None else None
    modules["refresh_appearance_provenance"] = refresh_meta if refresh_encoder is not None else None
    if v2:
        manifest["v2"] = v2.provenance()
        modules.update(v2.modules())
    if policy.router is not None:
        from .routing import ROUTER_FORMAT

        manifest["routing_signal_schema"] = ROUTER_FORMAT
        modules["routing"] = policy.router.spec.strategy
        manifest["routing_detectors"] = policy.router.identities
        if policy.router.training is not None and scope is not None:
            training = policy.router.training
            if training.get("policy_sha256") != scope["policy_sha256"] or set(training["sequences"]) & set(scope["sequences"]):
                raise ValueError("Router checkpoint violates the sealed sequence policy")
    manifest.update({"run_profile": cfg.run_profile, "effective_modules": modules})
    mode = "paced_replay" if replay is not None else "cache_replay" if cache_path is not None else "offline"
    manifest["measurement_mode"] = mode
    if replay is not None and scope and scope.get("role") in ("development", "final"):
        manifest["paced_hardware"] = timing.paced_hardware()
    if cfg.event_audit:
        manifest["detection_attribution"] = 1
    expected_modules = getattr(args, "expected_modules", {})
    validate_modules(expected_modules, {"effective_modules": modules}, metadata_only=True)
    sequence, time_previous = None, 0.0
    timing.start()
    detector_ms, tracker_ms, per_frame_ms = [], [], []
    detect_batches_ms, ready_latency = [], []
    arrival_latency, queue_latency = [], []
    frame_statuses, feature_limits = Counter(), Counter()
    crop_candidates = Counter()
    memory_write_totals = Counter()
    eligible_crops = skipped_by_cap = 0
    encoder_calls, encoder_crops, throttled_frames = 0, 0, 0
    cache_hits, cache_misses = 0, 0
    learned_pairs = temporal_visual_pairs = 0
    online_stats = Counter()
    refresh_frames = refresh_crops = 0
    active_encoder = encoder
    source_identity = sha256()

    def encode(rgb, boxes):
        nonlocal encoder_calls, encoder_crops
        result = active_encoder(rgb, boxes)
        encoder_calls += 1
        encoder_crops += len(boxes)
        return result

    writer = VideoWriter(args.video.resolve()) if args.video else None
    cache = None
    scoped_cache = getattr(args, "prevalidated_scoped_cache", False)
    if scoped_cache and (not cache_path or not getattr(args, "cache_pin", None) or not selected
                         or scope.get("role") != "development"):
        raise ValueError("Scoped cache replay requires a pinned development shard")
    frames = ready_frames(args, cfg, selected if cache_path is None or scoped_cache else None, replay=replay)
    try:
        fps = video_rate(args, cfg) if writer else None
        if cache_path is not None:
            cache = CacheReader(cache_path, cfg, args, getattr(args, "cache_pin", None))
            manifest["detection_cache"] = cache.header
        if v2 and v2.options.temporal != "off":
            v2.verify_encoder(encoder)
            manifest["association_input_contract"] = tracker.scorer.input_contract
            manifest["association_training_objective"] = tracker.scorer.training_objective
        elif learned and cfg.run_profile != "demo":
            from .cache_contract import configured_identities, detector_contract
            from .learning.contract import detector_signature, operational_contract, require_same_inputs, validate_contract

            contract = getattr(tracker.scorer, "input_contract", None)
            validate_contract(contract)
            detector = detector_signature(cache.contract, cache.models) if cache else detector_signature(
                detector_contract(cfg, args), configured_identities(cfg),
            )
            appearance_sha = tracker.scorer.appearance_sha256  # create_tracker has verified the actual artifact digest.
            actual = operational_contract(cfg, detector, appearance_sha)
            if getattr(tracker.scorer, "temporal_slots", 0):
                encoder_dimension = getattr(getattr(encoder, "model", encoder), "dimension", None)
                if encoder_dimension is not None and encoder_dimension != tracker.scorer.embedding_dimension:
                    raise ValueError("Temporal checkpoint and encoder embedding dimensions differ")
            require_same_inputs(contract["inputs"], actual, compare_memory_write=cfg.association_memory_probe)
            manifest["association_input_contract"] = contract
            manifest["association_training_objective"] = tracker.scorer.training_objective
            manifest["association_memory_probe"] = cfg.association_memory_probe
        setup_ms = milliseconds(setup_started)
        start = perf_counter()
        with atomic_file(output) as handle:
            handle.write(json_line({"type": "tracks", "version": 1, "manifest": manifest}) + "\n")
            for arrival, started, detections, choice, detect_ms, batch_ms in detection_batches(
                frames, policy, args.source_kind, cache, replay,
            ):
                frame, ready_at = arrival.frame, arrival.ready
                if selected is not None and frame.sequence not in selected:
                    continue
                signature = frame_signature(frame)
                row = {"frame": signature}
                if cfg.routing or replay is not None or getattr(args, "measure_source_identity", False):
                    row["rgb_sha256"] = array_sha256(frame.image)
                    source_identity.update(json_line([signature, row["rgb_sha256"]]).encode())
                if replay is not None:
                    row["replay"] = {
                        "scheduled_ms": replay.milliseconds_from_origin(arrival.scheduled),
                        "ready_ms": replay.milliseconds_from_origin(ready_at),
                        "started_ms": replay.milliseconds_from_origin(started),
                    }
                if choice is None:
                    frame_statuses["dropped"] += 1
                    row["replay"].update(status="dropped", reason="deadline_before_detection", finished_ms=None)
                    row.update(detector=None, tracks=[], detections=[])
                    if v2:
                        v2.record(frame, row, dropped=True)
                    handle.write(json_line(row) + "\n")
                    continue
                frame_started = perf_counter()
                if frame.sequence != sequence:
                    if sequence is not None:
                        metrics = getattr(tracker, "metrics", None)
                        cache_hits += getattr(metrics, "cache_hits", 0)
                        cache_misses += getattr(metrics, "cache_misses", 0)
                        learned_pairs += getattr(tracker, "learned_pairs", 0)
                        temporal_visual_pairs += getattr(tracker, "temporal_visual_pairs", 0)
                        online_stats.update(getattr(tracker, "online_stats", {}))
                    tracker.reset()
                    last_refresh = -1
                    camera = PhaseMotion(cfg.camera_motion)
                    sequence, time_previous = frame.sequence, 0.0
                detected = detections
                if args.source_kind == "mot":
                    detections = [item for item in detections if item.class_id < len(TRACK_CLASSES)]
                tracking_started = perf_counter()
                current_encoder = encode if encoder is not None else None
                active_encoder = encoder
                refresh = False
                before = encoder_crops
                throttle_reasons = []
                if cfg.tracker_kind == "adaptive":
                    if policy.memory_pressure():
                        throttle_reasons.append("gpu_memory_floor")
                    if deadline_ctrl is None and cfg.latency_budget_ms and time_previous > cfg.latency_budget_ms:
                        throttle_reasons.append("previous_frame_latency")
                    filtered = bool(throttle_reasons)
                    throttled_frames += int(filtered)
                    if cfg.refresh_interval:
                        stats = tracker.routing_observation()
                        refresh = not filtered and bool(detections) and (
                            last_refresh < 0 or frame.index - last_refresh >= cfg.refresh_interval
                            or frame.index - last_refresh >= max(1, cfg.refresh_interval // 3)
                            and max(stats) >= cfg.refresh_uncertainty
                        )
                        if refresh and refresh_encoder is not None:
                            active_encoder = refresh_encoder
                        tracker.select_appearance_space("refresh" if active_encoder is refresh_encoder and refresh else "primary")
                    if filtered:
                        feature_options = {"feature_budget": 0}
                    elif deadline_ctrl is not None:
                        ctrl_cap = deadline_ctrl.recommend_crop_cap()
                        if refresh:
                            feature_options = {"feature_budget": min(ctrl_cap, cfg.refresh_budget), "refresh_features": True}
                        else:
                            feature_options = {"feature_budget": ctrl_cap}
                    elif refresh:
                        feature_options = {"feature_budget": cfg.refresh_budget, "refresh_features": True}
                    else:
                        feature_options = {}
                    if v2:
                        feature_options.update(v2.frame_options(frame, arrival, started, replay))
                    tracks = tracker.update(
                        detections, frame.timestamp, frame.image, current_encoder,
                        camera_shift=camera.step(frame.image), **feature_options,
                    )
                else:
                    from .baselines import NATIVE_BASELINES

                    if cfg.tracker_kind in NATIVE_BASELINES:
                        tracks = tracker.update(
                            detections, frame.timestamp, frame.image, current_encoder,
                            camera_shift=camera.step(frame.image),
                        )
                    else:
                        tracks = tracker.update(detections, frame.timestamp, frame.image, current_encoder)
                if refresh and encoder_crops > before:
                    last_refresh = frame.index
                    refresh_frames += 1
                    refresh_crops += encoder_crops - before
                timing.sync()
                track_ms = milliseconds(tracking_started)
                rows = [track_record(track, forecast) for track in tracks]
                if forecast is not None:
                    timing.sync()
                current_ms = detect_ms + milliseconds(frame_started)
                if writer:
                    writer.write(frame, tracks, rows, fps=fps, elapsed=current_ms, detector=choice, label=cfg.tracker_kind)
                row.update({
                    "detector": choice, "tracks": rows,
                    "track_ms": track_ms, "detect_ms": detect_ms, "compute_ms": current_ms,
                    "frame_ready_to_result_ms": milliseconds(ready_at),
                    "metrics": printable(getattr(tracker, "metrics", {})),
                })
                if cfg.event_audit or v2 and v2.options.events:
                    row["detections"] = [
                        {"class_id": item.class_id, "bbox": item.bbox, "confidence": item.confidence,
                         **tracker.last_detection_outcomes[index]}
                        for index, item in enumerate(detections)
                    ]
                if getattr(args, "capture_mot_detections", False):
                    row["detector_input_to_tracking"] = [
                        {"class_id": item.class_id, "bbox": item.bbox, "confidence": item.confidence}
                        for item in detected
                    ]
                if cfg.tracker_kind == "adaptive" and getattr(getattr(tracker, "config", None), "geometry_recovery", False):
                    row["geometry_recovery"] = tracker.last_geometry_recovery
                if encoder is not None and cfg.tracker_kind == "adaptive":
                    extracted = encoder_crops - before
                    eligible = tracker.last_feature_candidates
                    capped = tracker.last_feature_plan.budget_skipped
                    eligible_crops += eligible
                    skipped_by_cap += capped
                    if capped and not throttle_reasons:
                        throttle_reasons.append("refresh_or_tracker_crop_cap" if refresh else "tracker_crop_cap")
                    feature_limits.update(throttle_reasons)
                    row["appearance_work"] = {
                        "eligible_crops": eligible, "encoded_crops": extracted, "skipped_by_cap": capped,
                        "effective_crop_cap": tracker.last_feature_budget, "limit_reasons": throttle_reasons,
                    }
                if cfg.tracker_kind == "adaptive":
                    row["crop_candidates"] = {"detector_boxes": len(detected), **tracker.last_crop_counts}
                    crop_candidates.update(row["crop_candidates"])
                    if encoder is not None:
                        events = tracker.last_memory_events
                        memory_write_totals.update(event["action"] for event in events)
                        row["memory_work"] = tracker.memory_occupancy()
                        if cfg.event_audit or args.debug:
                            row["memory_work"]["events"] = events
                if cfg.refresh_interval:
                    row["appearance_refresh"] = {"requested": refresh, "new_crops": encoder_crops - before,
                                                 "space": "refresh" if refresh and refresh_encoder is active_encoder else "primary"}
                if args.debug:
                    row["association_debug"] = printable(getattr(tracker, "last_debug", []))
                if replay is not None:
                    finished = perf_counter()
                    status = "timely" if finished <= arrival.scheduled + replay.deadline else "late"
                    frame_statuses[status] += 1
                    row["replay"].update(status=status, finished_ms=replay.milliseconds_from_origin(finished))
                    arrival_latency.append((finished - arrival.scheduled) * 1000)
                    queue_latency.append((started - ready_at) * 1000)
                if v2:
                    v2.record(frame, row)
                if deadline_ctrl is not None:
                    row["deadline_control"] = deadline_ctrl.observe(
                        executed_crops=encoder_crops - before,
                        total_frame_ms=current_ms,
                        detect_ms=detect_ms,
                    )
                handle.write(json_line(row) + "\n")
                time_previous = detect_ms + milliseconds(frame_started)
                signal = tracker.routing_observation() if policy.router is not None and hasattr(tracker, "routing_observation") else None
                policy.observe(detected, frame.image.shape[0] * frame.image.shape[1], time_previous, signal)
                detector_ms.append(detect_ms)
                tracker_ms.append(track_ms)
                per_frame_ms.append(time_previous)
                ready_latency.append(milliseconds(ready_at))
                if batch_ms is not None:
                    detect_batches_ms.append(batch_ms)
            if not per_frame_ms and not frame_statuses["dropped"]:
                raise ValueError("Source produced no frames")
            if replay is not None and replay.frames != sum(frame_statuses.values()):
                raise RuntimeError("Paced replay accounting lost a scheduled input frame")
            if cache is not None:
                cache.finish()
            learned_pairs += getattr(tracker, "learned_pairs", 0)
            temporal_visual_pairs += getattr(tracker, "temporal_visual_pairs", 0)
            online_stats.update(getattr(tracker, "online_stats", {}))
            if cfg.run_profile == "no-appearance" and (encoder_crops != 0 or encoder_calls != 0):
                raise ValueError("no-appearance run executed nonzero appearance work")
            if required_appearance and encoder_crops == 0:
                raise ValueError(f"Formal visual run produced no embeddings; check detections and feature budget "
                                 f"(processed={len(per_frame_ms)}, dropped={frame_statuses['dropped']})")
            if learned and cfg.run_profile != "demo" and learned_pairs == 0:
                raise ValueError("Formal learned run scored no association candidates")
            if cfg.run_profile != "demo" and getattr(getattr(tracker, "scorer", None), "temporal_slots", 0) and not temporal_visual_pairs:
                raise ValueError("Formal temporal run attended to no real visual history")
            if cfg.run_profile != "demo" and cfg.refresh_interval and not refresh_crops:
                raise ValueError("Formal active refresh produced no new embeddings")
            if getattr(args, "expected_switches", False) and (not policy.router or not policy.switches or len(policy.model_calls) < 2):
                raise ValueError("Formal routing case did not execute both detector architectures and switch models")
            scored = online_stats["scored_pairs"]
            slices = {
                "missing_with_history": online_stats["missing_with_history_pairs"],
                "missing_without_history": online_stats["missing_without_history_pairs"],
                "present_with_history": online_stats["present_with_history_pairs"],
                "present_without_history": online_stats["present_without_history_pairs"],
            }
            low_support = sorted(name for name, count in slices.items() if 0 < count < 30)
            missing_mode = bool(v2 and v2.options.temporal != "off")
            temporal_diagnostics = {
                "scored_pairs": scored,
                "accepted_pairs": online_stats["accepted_pairs"],
                "rejected_pairs": online_stats["rejected_pairs"],
                "accept_rate": online_stats["accepted_pairs"] / scored if scored else None,
                "reject_rate": online_stats["rejected_pairs"] / scored if scored else None,
                "new_tracks": online_stats["new_tracks"],
                "new_track_rate_per_frame": online_stats["new_tracks"] / len(per_frame_ms) if per_frame_ms else None,
                "missing_query_pairs": online_stats["missing_query_pairs"],
                "present_query_pairs": online_stats["present_query_pairs"],
                "history_present_pairs": online_stats["history_present_pairs"],
                "missing_query_fraction": online_stats["missing_query_pairs"] / scored if scored else None,
                "history_present_fraction": online_stats["history_present_pairs"] / scored if scored else None,
                "slice_counts": slices,
                "low_support_slices": low_support,
                "low_support_threshold": 30,
                "mechanism_status": (
                    "MECHANISM_NOT_ACTIVATED" if missing_mode and online_stats["missing_query_pairs"] == 0
                    else "ACTIVATED" if missing_mode else "NOT_APPLICABLE"
                ),
            }
            validate_modules(expected_modules, {
                "effective_modules": modules, "model_switches": policy.switches,
                "foundation_detector_calls": policy.model_calls["rfdetr"], "appearance_refresh_crops": refresh_crops,
                "encoded_crops": encoder_crops, "feature_extraction_calls": encoder_calls,
                "temporal_diagnostics": temporal_diagnostics,
                **(v2.summary() if v2 else {}),
            })
    finally:
        frames.close()
        if cache is not None:
            cache.close()
        if writer:
            writer.close()

    metrics = getattr(tracker, "metrics", None)
    cache_hits += getattr(metrics, "cache_hits", 0)
    cache_misses += getattr(metrics, "cache_misses", 0)
    adaptive = cfg.tracker_kind == "adaptive"
    throughput = len(per_frame_ms) / (perf_counter() - start)
    processed = len(per_frame_ms)
    dropped, timely, late = (frame_statuses[key] for key in ("dropped", "timely", "late"))
    result = {
        "output": str(output), "measurement_mode": mode,
        "wall_fps": throughput if mode == "offline" else None,
        "offline_throughput_fps": throughput if mode == "offline" else None,
        "cache_replay_fps": throughput if cache is not None else None, "setup_ms": setup_ms,
        "paced_replay": ({
            "offered_fps": replay.fps, "deadline_ms": cfg.replay_deadline_ms,
            "scheduled_to_result_latency": summarize_latencies(arrival_latency),
            "ready_to_start_latency": summarize_latencies(queue_latency),
        } if replay is not None else None),
        "frame_counts": {"planned": processed + dropped, "processed": processed, "dropped": dropped,
                         "timely": timely if replay else None, "late": late if replay else None,
                         "timeouts": late + dropped if replay else None},
        "run_profile": cfg.run_profile, "effective_modules": modules, "learned_pairs": learned_pairs,
        "temporal_visual_pairs": temporal_visual_pairs,
        "temporal_diagnostics": temporal_diagnostics if adaptive else None,
        "association_calibration": (
            getattr(getattr(tracker, "scorer", None), "calibration_spec", None).to_dict()
            if getattr(getattr(tracker, "scorer", None), "calibration_spec", None) is not None else None
        ),
        "appearance_refresh_frames": refresh_frames, "appearance_refresh_crops": refresh_crops,
        "evaluation_scope": scope,
        "source_contract": ({"frames_sha256": source_identity.hexdigest(), "frame_stride": cfg.frame_stride,
                             "configured_fps": cfg.fps, "source_kind": args.source_kind, "device": cfg.device,
                             "precision": cfg.precision, "queue_size": cfg.queue_size,
                             "replay_fps": cfg.replay_fps, "replay_deadline_ms": cfg.replay_deadline_ms}
                            if cfg.routing or replay is not None or getattr(args, "measure_source_identity", False) else None),
        "detector_calls": dict(policy.model_calls) if cache is None else None,
        "detector_frames": dict(policy.model_frames) if cache is None else None,
        "foundation_detector_calls": policy.model_calls["rfdetr"] if cache is None else None,
        "model_switches": policy.switches if policy.router is not None else None,
        "routing_overhead": summarize_latencies(policy.route_overhead),
        "detector_model_loads": dict(policy.cache_backend_loads),
        "detector_cold_load_latency": summarize_latencies(policy.load_times),
        "detector_eviction_latency": summarize_latencies(policy.eviction_times),
        "detect_or_cache_latency": summarize_latencies(detector_ms),
        "detector_batch_latency": summarize_latencies(detect_batches_ms),
        "average_detector_batch_size": len(per_frame_ms) / len(detect_batches_ms) if detect_batches_ms else None,
        "tracking_latency": summarize_latencies(tracker_ms),
        "per_frame_excluding_acquisition_latency": summarize_latencies(per_frame_ms),
        "ready_to_result_latency": summarize_latencies(ready_latency),
        "peak_torch_vram_mb": timing.peak_mb(), "feature_extraction_calls": encoder_calls,
        "peak_torch_reserved_vram_mb": timing.peak_reserved_mb(),
        "feature_call_scope": "external_crop_encoder_callbacks",
        "encoded_crops": encoder_crops, "average_embedding_batch": encoder_crops / encoder_calls if encoder_calls else None,
        "appearance_coverage": ({
            "eligible_crops": eligible_crops, "encoded_crops": encoder_crops, "skipped_by_cap": skipped_by_cap,
            "coverage": encoder_crops / eligible_crops if eligible_crops else None,
            "limited_frames_by_reason": dict(feature_limits),
        } if encoder is not None and adaptive else None),
        "crop_candidates": ({**crop_candidates, "coverage": encoder_crops / eligible_crops if eligible_crops else None}
                            if adaptive else None),
        "memory_write_events": dict(memory_write_totals) if adaptive and encoder is not None else None,
        "appearance_backbone_forwards": getattr(encoder, "forward_calls", None),
        "refresh_appearance_backbone_forwards": getattr(refresh_encoder, "forward_calls", None),
        "feature_cache_hits": cache_hits if adaptive else None,
        "feature_cache_misses": cache_misses if adaptive else None,
        "feature_cache_hit_rate": cache_hits / (cache_hits + cache_misses) if adaptive and cache_hits + cache_misses else None,
        "throttled_frames": throttled_frames, "replayed_detections": cache is not None,
    }
    if v2:
        result.update(v2.summary())
    if deadline_ctrl is not None:
        result["deadline_controller"] = deadline_ctrl.summary()
    if adaptive and getattr(getattr(tracker, "config", None), "geometry_recovery", False):
        result["geometry_recovery"] = {key: online_stats.get(f"geometry_recovery_{key}", 0)
                                       for key in ("candidates", "committed")}
    write_json(output.with_suffix(".runtime.json"), result)
    return result
