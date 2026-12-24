"""Configuration and portable model input binding for the V2 research profile."""
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

from . import PROTOCOL

ARTIFACT_FIELDS = (
    "temporal_checkpoint", "temporal_calibration_sidecar", "motion_checkpoint", "conditional_motion_checkpoint",
    "value_checkpoint", "cost_profile", "road_replay", "road_head", "road_backbone",
)


@dataclass(frozen=True)
class V2Options:
    protocol: str = PROTOCOL
    trace: bool = False
    temporal: str = "off"
    relations: bool = False
    temporal_checkpoint: str | None = None
    temporal_calibration: str = "legacy_raw"
    temporal_calibration_sidecar: str | None = None
    motion: str = "off"
    motion_checkpoint: str | None = None
    conditional_motion_checkpoint: str | None = None
    crop_policy: str = "baseline"
    crop_random_count: int | None = None
    crop_optimizer: str = "greedy"
    crop_beam_width: int = 8
    crop_expansion_limit: int = 4096
    value_checkpoint: str | None = None
    value_target: str = "immediate"
    cost_profile: str | None = None
    reserve_ms: float = 0.0
    crop_budget_ms: float | None = None
    vru_reserve: int = 0
    vru_reserve_policy: str = "static"
    vru_wait_cap: int = 3
    vru_wait_max_gap_seconds: float = .25
    events: bool = False
    road_replay: str | None = None
    road_head: str | None = None
    road_backbone: str | None = None
    road_feedback: bool = False
    allow_synthetic_cost: bool = False
    capture_training: bool = False
    seed: int = 19

    def __post_init__(self):
        from ..learning.calibration import CALIBRATION_MODES

        if self.protocol != PROTOCOL:
            raise ValueError("Unsupported V2 protocol")
        if self.temporal not in ("off", "legacy-mask", "independent-mask"):
            raise ValueError("Invalid V2 temporal mask")
        if self.temporal_calibration not in CALIBRATION_MODES:
            raise ValueError("Invalid V2 temporal calibration mode")
        if self.temporal == "off" and (self.temporal_calibration != "legacy_raw" or self.temporal_calibration_sidecar):
            raise ValueError("V2 temporal calibration requires an active V2 temporal head")
        if self.temporal_calibration == "legacy_raw" and self.temporal_calibration_sidecar:
            raise ValueError("V2 temporal calibration sidecar would be unused under legacy_raw")
        if self.motion not in ("off", "shadow", "soft", "recovery"):
            raise ValueError("Invalid V2 motion mode")
        if self.crop_policy not in ("baseline", "value", "random"):
            raise ValueError("Invalid V2 crop policy")
        if self.crop_random_count is not None:
            if type(self.crop_random_count) is not int or self.crop_random_count < 0:
                raise ValueError("v2.crop_random_count must be a nonnegative integer")
            if self.crop_policy != "random":
                raise ValueError("v2.crop_random_count is only valid for crop_policy='random'")
        if (self.crop_optimizer not in ("greedy", "beam", "factorized")
                or self.crop_optimizer != "greedy" and self.crop_policy != "value"):
            raise ValueError("V2 crop optimization requires the value policy")
        if (type(self.crop_beam_width) is not int or not 1 <= self.crop_beam_width <= 32
                or type(self.crop_expansion_limit) is not int or not 1 <= self.crop_expansion_limit <= 65_536):
            raise ValueError("Invalid bounded crop lookahead controls")
        if type(self.vru_reserve) is not int or not 0 <= self.vru_reserve <= 4:
            raise ValueError("V2 road crop reservation must be between 0 and 4")
        if self.vru_reserve and self.crop_policy == "baseline":
            raise ValueError("Road crop reservation requires a budgeted value or random policy")
        if self.vru_reserve_policy not in ("static", "bounded-wait") or (
            self.vru_reserve_policy == "bounded-wait" and not self.vru_reserve
        ):
            raise ValueError("V2 wait ordering requires an active road crop reservation")
        if (type(self.vru_wait_cap) is not int or not 1 <= self.vru_wait_cap <= 16
                or type(self.vru_wait_max_gap_seconds) not in (int, float)
                or not isfinite(self.vru_wait_max_gap_seconds) or not 0 < self.vru_wait_max_gap_seconds <= 2):
            raise ValueError("Invalid V2 road wait count or continuity gap")
        for key in ("trace", "relations", "events", "road_feedback", "allow_synthetic_cost", "capture_training"):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f"v2.{key} must be boolean")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid V2 seed")
        if not isfinite(self.reserve_ms) or self.reserve_ms < 0:
            raise ValueError("Invalid V2 time reserve")
        if self.crop_budget_ms is not None and (not isfinite(self.crop_budget_ms) or self.crop_budget_ms <= 0):
            raise ValueError("V2 crop budget must be a positive finite time")
        for key in ARTIFACT_FIELDS:
            value = getattr(self, key)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"v2.{key} must be a path")
        if self.relations and self.temporal == "off" and not self.capture_training:
            raise ValueError("Temporal relations require an active V2 association head")
        if self.temporal != "off" and not self.temporal_checkpoint:
            raise ValueError("V2 temporal scoring requires a checkpoint")
        if self.temporal == "off" and self.temporal_checkpoint:
            raise ValueError("V2 temporal checkpoint would be unused")
        if self.motion == "off" and self.motion_checkpoint:
            raise ValueError("V2 motion checkpoint would be unused")
        if self.conditional_motion_checkpoint and not self.motion_checkpoint:
            raise ValueError("V2 conditional_motion_checkpoint requires motion_checkpoint")
        if self.crop_policy == "value" and (not self.value_checkpoint or not self.cost_profile):
            raise ValueError("Value scheduling requires value and profiled cost artifacts")
        if self.crop_policy != "value" and self.value_checkpoint:
            raise ValueError("V2 value checkpoint would be unused")
        if self.value_target not in ("immediate", "rollout") or self.value_target == "rollout" and self.crop_policy != "value":
            raise ValueError("Rollout supervision can only be selected for a value scheduler")
        if bool(self.road_head) != bool(self.road_backbone) or self.road_head and self.road_replay:
            raise ValueError("Select either aligned road replay or a matched live road head and backbone")
        if self.road_feedback and not (self.road_replay or self.road_head):
            raise ValueError("V2 spatial road feedback requires a gated road source")

def parse_options(raw, base: Path | None = None):
    if not isinstance(raw, dict):
        raise ValueError("v2 must be an object")
    if not raw:
        return None
    if set(raw) - {item.name for item in fields(V2Options)}:
        raise ValueError(f"Unknown V2 options: {sorted(set(raw) - {item.name for item in fields(V2Options)})}")
    options = V2Options(**raw)
    if base is None:
        return options
    return V2Options(**{**raw, **{key: str((base / getattr(options, key)).resolve())
                                  for key in ARTIFACT_FIELDS if getattr(options, key)}})


def check_profile(cfg, options):
    if options is None:
        return
    if (cfg.tracker_kind != "adaptive" or cfg.routing or cfg.refresh_interval or cfg.detector.strong_weights
            or cfg.detector.adaptive_resolution or cfg.frame_stride != 1):
        raise ValueError("V2 requires a fixed detector, a single appearance space and adaptive tracking")
    if options.temporal != "off" and (cfg.tracker.get("association") != "learned" or cfg.association_checkpoint):
        raise ValueError("V2 temporal scoring needs learned mode and its own versioned checkpoint")
    if options.crop_policy != "baseline" and (not cfg.encoder_checkpoint
                                             or cfg.tracker.get("scheduler") not in ("ambiguity", "budget")):
        raise ValueError("V2 crop policies require an appearance encoder and selective fallback")
    if options.capture_training and cfg.run_profile != "demo":
        raise ValueError("V2 mining diagnostics cannot run as a formal evaluation case")
    if options.allow_synthetic_cost and cfg.run_profile != "demo":
        raise ValueError("Synthetic cost tables cannot be used in an official V2 experiment")
