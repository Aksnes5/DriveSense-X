"""Prioritize fresh crop features using geometry, age and a configurable batch budget."""

from dataclasses import dataclass


SCHEDULER_POLICIES = ("full", "interval", "reuse", "ambiguity", "budget")


@dataclass(frozen=True)
class Geometry:
    iou: float
    distance: float
    ambiguity: float = 0.0


@dataclass(frozen=True)
class FeaturePlan:
    requested: tuple[int, ...]
    reused: dict[int, int]
    budget_skipped: int = 0


def plan_features(
    policy: str, available: list[int], ranked: dict[int, list[tuple[int, Geometry]]],
    tracks, detections, timestamp: float, frame_index: int, interval: int,
    max_feature_age: float, budget: int | None,
) -> FeaturePlan:
    priorities = {}
    reused = {}
    for index in available:
        candidates = ranked[index]
        best_id, geometry = candidates[0] if candidates else (None, None)
        track = tracks.get(best_id)
        has_memory = track is not None and bool(track.memory.items)
        if policy == "full":
            priority = 1.0
        elif not candidates:
            priority = 1.0
        elif not has_memory:
            priority = 1.70
        elif policy == "interval" and frame_index % interval == 0:
            priority = 1.30
        elif policy == "interval":
            priority = 0.0
        elif track.misses:
            priority = 2.10 + geometry.ambiguity
        elif policy in ("ambiguity", "budget") and geometry.ambiguity > 0:
            priority = 1.70 + geometry.ambiguity
        elif policy in ("ambiguity", "budget") and track.motion.uncertainty > .22:
            priority = 1.60
        elif timestamp - track.memory.last_update >= max_feature_age or geometry.iou < .45:
            priority = 1.20
        else:
            priority = 0.0
        if priority:
            priorities[index] = priority + .10 * detections[index].confidence
        elif has_memory:
            reused[index] = best_id
    ordered = sorted(priorities, key=lambda index: (-priorities[index], index))
    if budget is not None:
        ordered = ordered[:budget]
    return FeaturePlan(tuple(sorted(ordered)), reused, len(priorities) - len(ordered))
