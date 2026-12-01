"""Immutable public observations and branch-isolated tracker snapshots."""
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real
from typing import TYPE_CHECKING

from ..tracking.types import Box, validated_box

if TYPE_CHECKING:
    from .crop_search import CropSearchEvidence
    from .road_reserve import RoadWaitFrame
    from .value import CropStep


@dataclass(frozen=True)
class TrackEvidence:
    track_id: int
    label: int
    image_box: Box
    source_time: float
    decision_time: float
    observation: str
    hits: int
    misses: int
    history_timestamps: tuple[float, ...]
    history_reliability: tuple[float, ...]
    history_quality: tuple[float, ...]
    scope: str = "image_xyxy"
    source: str = "adaptive_tracker"
    valid_until: float | None = None
    appearance: str = "unknown"

    def __post_init__(self):
        validated_box(self.image_box)
        if (not all(isfinite(t) for t in (self.source_time, self.decision_time, *self.history_timestamps))
                or self.source_time > self.decision_time
                or any(t > self.decision_time for t in self.history_timestamps)):
            raise ValueError("Evidence is not causal")


@dataclass(frozen=True)
class ActionTrace:
    timestamp: float
    before_gate: tuple[tuple[int, int], ...]
    after_geometry: tuple[tuple[int, int], ...]
    auxiliary_pending: tuple[tuple[int, int], ...]
    after_identity: tuple[tuple[int, int], ...]
    requested_crops: tuple[int, ...]
    encoded_crops: tuple[int, ...]
    externally_supplied: tuple[int, ...]
    reason: str
    budget: int | None
    remaining_ms: float | None
    estimated_ms: float | None = None
    source: str = "adaptive_tracker"
    evidence_scope: str = "detections_and_image_space_tracks"
    decisions: tuple[tuple[int, str], ...] = ()
    crop_steps: tuple["CropStep", ...] = ()
    dispatch_remaining_ms: float | None = None
    crop_search: "CropSearchEvidence | None" = None
    road_wait: "RoadWaitFrame | None" = None

    def to_dict(self):
        row = asdict(self)
        if self.road_wait is None:
            row.pop("road_wait")
        return row


@dataclass(frozen=True)
class CropReplayBudget:
    """Declared remaining time for a fixed-input replay, in milliseconds."""

    planning_ms: float
    dispatch_ms: float

    def __post_init__(self):
        if (any(isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
                for value in (self.planning_ms, self.dispatch_ms))
                or not 0 <= self.dispatch_ms <= self.planning_ms):
            raise ValueError("Require finite 0 <= dispatch_ms <= planning_ms")


class TrackerSnapshot:
    """Own a deep copy of mutable state, with read-only model code shared across branches.

    RNG belongs to the tracker and is copied. External encoders for counterfactual
    mining must deliver immutable, deterministic embeddings for the recorded frame.
    """
    _dependencies = frozenset({"config", "scorer", "v2_options", "motion_model", "value_model", "cost_profile"})

    def __init__(self, tracker):
        self._shell = copy(tracker)
        self._dependencies_state = {key: value for key, value in vars(tracker).items() if key in self._dependencies}
        self._state = deepcopy({key: value for key, value in vars(tracker).items() if key not in self._dependencies})
        self._shell.__dict__ = {}

    def fork(self):
        branch = copy(self._shell)
        branch.__dict__ = {**self._dependencies_state, **deepcopy(self._state)}
        return branch
