"""Association candidate scoring with optional unmatched assignments."""

from dataclasses import dataclass
from math import exp, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .memory import AppearanceEvidence


ASSOCIATION_FEATURE_SCHEMA = "causal-appearance-quality-v3"
ASSOCIATION_FEATURE_NAMES = (
    "iou", "appearance_similarity", "motion_consistency", "uncertainty", "detection_confidence",
    "track_age", "lost_duration", "feature_quality", "memory_consistency", "ambiguity", "has_appearance",
)
ASSOCIATION_MODES = ("iou", "fixed", "heuristic", "learned")


@dataclass(frozen=True)
class AssociationCandidate:
    track_id: int
    detection_index: int
    features: tuple[float, ...]
    eligible: bool
    reason: str | None
    cost: float | None
    appearance_source: str | None
    stage: str
    matcher: str
    current_appearance: str
    history_appearance: bool


def pairwise_iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Compute IoU for finite positive-area half-open xyxy rectangles of shape (N,4) and (M,4)."""
    left = np.asarray(left, dtype=np.float64).reshape(-1, 4)
    right = np.asarray(right, dtype=np.float64).reshape(-1, 4)
    # Work on (N,M) planes instead of allocating (N,M,2) corners and
    # reducing over thousands of two-element vectors.
    x1, y1, x2, y2 = left.T
    u1, v1, u2, v2 = right.T
    width = np.minimum(x2[:, None], u2) - np.maximum(x1[:, None], u1)
    height = np.minimum(y2[:, None], v2) - np.maximum(y1[:, None], v1)
    np.maximum(width, 0.0, out=width)
    np.maximum(height, 0.0, out=height)
    intersection = width * height
    union = ((x2 - x1) * (y2 - y1))[:, None] + (u2 - u1) * (v2 - v1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def assign(costs: np.ndarray, limit: float) -> list[tuple[int, int]]:
    """Solve a thresholded assignment with a dedicated refusal column per track."""
    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or not isfinite(limit) or limit < 0:
        raise ValueError("Assignment requires a cost matrix and a finite nonnegative limit")
    rows, cols = costs.shape
    if not rows or not cols:
        return []
    valid = np.isfinite(costs) & (costs <= limit)
    refused = np.full((rows, rows), np.inf, dtype=np.float64)
    np.fill_diagonal(refused, np.nextafter(limit, np.inf))
    combined = np.column_stack((np.where(valid, costs, np.inf), refused))
    row_ids, col_ids = linear_sum_assignment(combined)
    return [(int(row), int(col)) for row, col in zip(row_ids, col_ids) if col < cols]


def feature_vector(
    iou: float, distance_squared: float, gate_threshold: float, uncertainty: float,
    confidence: float, age: float, lost_duration: float, feature_quality: float,
    evidence: AppearanceEvidence | None, ambiguity: float,
) -> tuple[float, ...]:
    return (
        iou, evidence.similarity if evidence else .5,
        exp(-.5 * distance_squared / gate_threshold), uncertainty, confidence,
        min(age / 3, 1.0), min(lost_duration / 3, 1.0), feature_quality,
        evidence.consistency if evidence else .5, ambiguity, float(evidence is not None),
    )


def fusion_cost(
    features: tuple[float, ...], evidence: AppearanceEvidence | None, mode: str,
    *, recovery_choice: bool = False,
) -> float:
    iou, similarity, motion, uncertainty, confidence, _, lost, quality, consistency, ambiguity, _ = features
    if mode == "iou":
        return 1 - iou
    if mode == "fixed":
        return (0.45 * (1 - iou) + .20 * (1 - motion) + .35 * (1 - similarity)) if evidence else (
            (0.45 * (1 - iou) + .20 * (1 - motion)) / .65
        )
    # When choosing between plausible reappearances, reduce reliance on
    # extrapolated boxes as the gap grows. A lone crop should not give a
    # stale track a bonus against the active track on that same object.
    if recovery_choice and evidence is not None and lost > 0:
        ambiguity += (1.0 - ambiguity) * lost
    iou_weight = .60 - .30 * ambiguity
    motion_weight = .35 * (1 - uncertainty)
    appearance_weight = 0.0 if evidence is None else (
        (.45 + .35 * ambiguity + .20 * uncertainty) * (.30 + .70 * quality)
        * (.50 + .50 * evidence.reliability)
    )
    base = (
        iou_weight * (1 - iou) + motion_weight * (1 - motion)
        + appearance_weight * (1 - (.80 * similarity + .20 * consistency))
    ) / (iou_weight + motion_weight + appearance_weight)
    return float(np.clip(base + .06 * (1 - confidence), 0, 1))
