"""Causal, single-detector-per-frame routing and learned policy fitting."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from .cache_contract import detector_identity
from .core import DetectorConfig, config_values, local_file, validate_detector_config
from .datasets.bdd100k import DET_CLASSES
from .datasets.common import read_json


SIGNALS = (
    "count", "small_fraction", "low_confidence", "ambiguity", "lost_fraction", "motion_uncertainty",
    "darkness", "softness", "scene_change", "previous_latency", "empty_observation",
)
ROUTER_FORMAT = "drivesense-logistic-router-v2"
STRATEGIES = ("fixed-light", "fixed-heavy", "periodic", "confidence", "scene", "uncertainty", "budget", "learned")
MODEL_SLOTS = ("light", "heavy")


@dataclass(frozen=True)
class RoutingSpec:
    heavy: dict
    strategy: str = "budget"
    checkpoint: str | None = None
    enter_heavy: float = .58
    leave_heavy: float = .42
    switch_penalty: float = .03
    dwell_frames: int = 3
    refresh_interval: int = 15
    residency: str = "both"
    shared_classes: list | None = None
    calibration: dict | None = None


def load_routing(cfg):
    values = config_values(RoutingSpec, cfg.routing)
    if "heavy" not in values:
        raise ValueError("Cross-architecture routing requires a heavy detector")
    spec = RoutingSpec(**values)
    heavy = DetectorConfig(**config_values(DetectorConfig, spec.heavy))
    validate_detector_config(heavy)
    if cfg.detector.kind == heavy.kind:
        raise ValueError("Cross-architecture routing requires distinct detector architectures")
    if cfg.detector.strong_weights or cfg.detector.adaptive_resolution or heavy.strong_weights or heavy.adaptive_resolution:
        raise ValueError("Cross-architecture jobs use one fixed size and artifact per slot")
    if spec.strategy not in STRATEGIES or spec.residency not in ("both", "one"):
        raise ValueError("Unknown router strategy or residency")
    if not all(math.isfinite(x) for x in (spec.leave_heavy, spec.enter_heavy, spec.switch_penalty)):
        raise ValueError("Router thresholds must be finite")
    if not 0 <= spec.leave_heavy <= spec.enter_heavy <= 1 or not 0 <= spec.switch_penalty < .5:
        raise ValueError("Invalid router hysteresis or penalty")
    if any(type(x) is not int or x < 1 for x in (spec.dwell_frames, spec.refresh_interval)):
        raise ValueError("Router dwell and refresh intervals must be positive integers")
    if (spec.strategy == "learned") != bool(spec.checkpoint):
        raise ValueError("Only learned routing requires a router checkpoint")
    if not spec.shared_classes and cfg.detector.class_space != heavy.class_space:
        raise ValueError("Different native label spaces require an explicit shared class population")
    if spec.shared_classes is not None and (
        not isinstance(spec.shared_classes, list) or not spec.shared_classes
        or len(set(spec.shared_classes)) != len(spec.shared_classes)
        or set(spec.shared_classes) - set(DET_CLASSES)
    ):
        raise ValueError("Invalid shared detector classes")
    calibration = spec.calibration or {}
    if set(calibration) - set(MODEL_SLOTS):
        raise ValueError("Calibration can only specify light/heavy")
    for values in calibration.values():
        if (not isinstance(values, list) or len(values) != 2 or not all(math.isfinite(x) for x in values)
                or values[0] <= 0):
            raise ValueError("Confidence calibration requires a positive slope and finite intercept")
    return spec, heavy


def identity(spec, identity_fn=detector_identity):
    return {
        "kind": spec.kind, "variant": spec.rf_variant, "class_space": spec.class_space,
        "resolution": spec.resolution, "confidence": spec.confidence, "iou": spec.iou,
        "max_detections": spec.max_detections, **identity_fn(spec.weights),
    }


def image_signal(image):
    pixels = image[::max(1, image.shape[0] // 32), ::max(1, image.shape[1] // 32)][:32, :32]
    luminance = pixels.mean(axis=2, dtype=np.float32) / 255.0
    return luminance


class CrossArchitectureRouter:
    def __init__(self, cfg):
        self.cfg = cfg
        self.spec, self.heavy = load_routing(cfg)
        self.identities = {slot: identity(detector) for slot, detector in
                           zip(MODEL_SLOTS, (cfg.detector, self.heavy), strict=True)}
        self.classes = {DET_CLASSES.index(name) for name in self.spec.shared_classes} if self.spec.shared_classes else None
        self.weights = None
        self.training = None
        if self.spec.checkpoint:
            self.training = read_json(local_file(self.spec.checkpoint, "learned router"))
            if (
                self.training.get("format") != ROUTER_FORMAT
                or self.training.get("feature_names") != list(SIGNALS)
                or self.training.get("detectors") != self.identities
                or self.training.get("precision") != cfg.precision
                or self.training.get("shared_classes") != self.spec.shared_classes
                or self.training.get("calibration") != self.spec.calibration
                or self.training.get("role") not in ("train", "development")
                or not self.training.get("sequences")
            ):
                raise ValueError("Router checkpoint is incompatible with the current signal schema or detector contract")
            self.weights = np.asarray(self.training["weights"], dtype=np.float64)
            if self.weights.shape != (len(SIGNALS) + 1,) or not np.isfinite(self.weights).all():
                raise ValueError("Invalid router coefficients")
        self.reset()

    def reset(self):
        self.current = None
        self.frame_count = 0
        self.dwell = 0
        self.last_heavy = -1
        self.previous_image = None
        self.past = np.zeros(7, dtype=np.float64)
        self.empty_observation = None

    def observe(self, boxes, area, elapsed, tracking=None):
        small = sum((d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])
                    < self.cfg.detector.small_object_area * area for d in boxes)
        tracking = tracking or (0., 0., 0.)
        self.empty_observation = not boxes
        latency_reference = self.cfg.latency_budget_ms or 33.33
        self.past[:] = (
            min(1., len(boxes) / 40.), small / max(1, len(boxes)),
            1 - float(np.mean([d.confidence for d in boxes])) if boxes else 0.,
            *tracking, min(1., elapsed / latency_reference),
        )

    def features(self, image):
        current = image_signal(image)
        previous, self.previous_image = self.previous_image, current
        change = float(np.abs(current - previous).mean()) if previous is not None and current.shape == previous.shape else 0.
        gradient = (np.abs(np.diff(current, axis=0)).mean() + np.abs(np.diff(current, axis=1)).mean()) / 2
        return np.asarray([*self.past[:6], 1 - current.mean(), 1 - min(1., 8 * gradient),
                           min(1., 3 * change), self.past[6], float(self.empty_observation is True)], dtype=np.float64)

    def choose(self, image, *, pressure=False, elapsed_ms=0.):
        features = self.features(image)
        mode = self.spec.strategy
        typed_score = None
        if mode in ("fixed-light", "fixed-heavy"):
            target, reason = mode.removeprefix("fixed-"), mode
            if target == "heavy" and pressure:
                raise ValueError("Fixed-heavy cannot run under the configured memory floor")
        elif pressure:
            target, reason = "light", "memory_pressure"
        elif self.cfg.latency_budget_ms and elapsed_ms > self.cfg.latency_budget_ms and self.current == "heavy":
            target, reason = "light", "latency_budget"
        elif self.current is None:
            target, reason = "light", "no_prior_detector_observation"
        elif self.dwell < self.spec.dwell_frames:
            target, reason = self.current, "minimum_dwell"
        elif mode == "periodic":
            target = "heavy" if self.frame_count - self.last_heavy >= self.spec.refresh_interval else "light"
            reason = "periodic_refresh" if target == "heavy" else "between_refreshes"
        else:
            count, small, low, ambiguity, lost, uncertainty, dark, soft, change, latency, empty = features
            if mode == "confidence":
                typed_score = .45 if empty else .8 * low + .2 * small
            elif mode == "scene":
                typed_score = .3 * count + .3 * small + .15 * dark + .1 * soft + .15 * change
            elif mode == "uncertainty":
                typed_score = .30 * ambiguity + .25 * lost + .25 * uncertainty + .20 * small
            elif mode == "budget":
                typed_score = .18 * count + .22 * small + .16 * low + .28 * max(ambiguity, uncertainty, lost) + .16 * change
                typed_score = max(0., typed_score + .10 * empty - .15 * latency)
            else:
                typed_score = float(expit(features @ self.weights[:-1] + self.weights[-1]))
            if self.current == "heavy":
                target = "light" if typed_score < self.spec.leave_heavy - self.spec.switch_penalty else "heavy"
            else:
                target = "heavy" if typed_score >= self.spec.enter_heavy + self.spec.switch_penalty else "light"
            reason = f"{mode}_{'switch' if target != self.current else 'hold'}"
        switched = self.current is not None and target != self.current
        self.dwell = self.dwell + 1 if self.current == target else 1
        self.current = target
        if target == "heavy":
            self.last_heavy = self.frame_count
        self.frame_count += 1
        return target, {"reason": reason, "switched": switched, "score": typed_score, "features": features.tolist(),
                        "prior_detection_empty": self.empty_observation}

    def normalize(self, slot, detections):
        calibration = (self.spec.calibration or {}).get(slot)
        result = []
        threshold = self.cfg.detector.confidence if slot == "light" else self.heavy.confidence
        for item in detections:
            if self.classes is not None and item.class_id not in self.classes:
                continue
            if calibration:
                slope, intercept = calibration
                p = float(np.clip(item.confidence, 1e-6, 1 - 1e-6))
                item = replace(item, confidence=float(expit(slope * math.log(p / (1 - p)) + intercept)))
            if item.confidence >= threshold:
                result.append(item)
        return result
