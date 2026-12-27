"""Adaptive multi-object tracking, motion estimation, appearance memory, and deadline scheduling."""

from .association import ASSOCIATION_FEATURE_NAMES, AssociationCandidate, assign, pairwise_iou
from .ctra_ekf_tracker import (
    CTRAEKFConfig,
    CTRAExtendedKalmanFilter,
    CTRAUnscentedKalmanFilter,
    ctra_predict_state_and_jacobian,
    radar_measurement_and_jacobian,
    run_ctra_ekf_sensor_fusion_benchmark,
)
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
    "CTRAEKFConfig",
    "CTRAExtendedKalmanFilter",
    "CTRAUnscentedKalmanFilter",
    "DeadlineControllerConfig",
    "Detection",
    "InferenceBudget",
    "MotionState",
    "RuntimeMetrics",
    "Track",
    "TrackerConfig",
    "assign",
    "ctra_predict_state_and_jacobian",
    "pairwise_iou",
    "radar_measurement_and_jacobian",
    "run_ctra_ekf_sensor_fusion_benchmark",
    "run_tracker_stress_ablation",
]
