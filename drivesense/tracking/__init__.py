"""Adaptive multi-object tracking, motion estimation, appearance memory, and deadline scheduling."""

from .association import ASSOCIATION_FEATURE_NAMES, AssociationCandidate, assign, pairwise_iou
from .deadline_controller import AdaptiveDeadlineController, DeadlineControllerConfig
from .memory import AppearanceMemory
from .motion import MotionState
from .tracker import AdaptiveTracker, TrackerConfig
from .tracker_ablation_bench import run_tracker_stress_ablation
from .types import Detection, InferenceBudget, RuntimeMetrics, Track

__all__ = [
    "ASSOCIATION_FEATURE_NAMES",
    "AdaptiveDeadlineController",
    "AdaptiveTracker",
    "AppearanceMemory",
    "AssociationCandidate",
    "DeadlineControllerConfig",
    "Detection",
    "InferenceBudget",
    "MotionState",
    "RuntimeMetrics",
    "Track",
    "TrackerConfig",
    "assign",
    "pairwise_iou",
    "run_tracker_stress_ablation",
]
