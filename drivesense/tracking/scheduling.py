"""Prioritize fresh crop features using geometry, age and a configurable batch budget."""

from dataclasses import dataclass
from math import floor, isfinite


SCHEDULER_POLICIES = ("full", "interval", "reuse", "ambiguity", "budget", "uncertainty", "random_rate")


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
    low_redundant_crops_omitted: int = 0
    budget_slots_released: int = 0
    budget_slots_reused: int = 0


def plan_features(
    policy: str, available: list[int], ranked: dict[int, list[tuple[int, Geometry]]],
    tracks, detections, timestamp: float, frame_index: int, interval: int,
    max_feature_age: float, budget: int | None,
    *, unused=(), random_rate: float | None = None, rng=None, rate_accumulator: list[float] | None = None,
) -> FeaturePlan:
    if policy == "random_rate":
        if random_rate is None or not isfinite(random_rate) or not 0.0 <= random_rate <= 1.0:
            raise ValueError("random_rate scheduler requires random_rate in [0, 1]")
        pool = list(available)
        reused: dict[int, int] = {}
        acc = rate_accumulator[0] if rate_accumulator is not None else 0.0
        target_float = len(pool) * float(random_rate) + acc
        desired = min(len(pool), max(0, int(floor(target_float + 1e-12))))
        if rate_accumulator is not None:
            rate_accumulator[0] = max(0.0, target_float - desired)
        effective_k = desired if budget is None else min(desired, budget)
        budget_skipped = max(0, desired - effective_k)
        if effective_k <= 0 or not pool:
            chosen: tuple[int, ...] = ()
        elif effective_k >= len(pool):
            chosen = tuple(sorted(pool))
        else:
            if rng is None:
                import numpy as np
                rng = np.random.default_rng(19)
            picked = rng.choice(len(pool), size=effective_k, replace=False)
            chosen = tuple(sorted(pool[int(i)] for i in picked))
        chosen_set = set(chosen)
        for index in pool:
            if index in chosen_set:
                continue
            candidates = ranked[index]
            best_id = candidates[0][0] if candidates else None
            track = tracks.get(best_id)
            if track is not None and bool(track.memory.items):
                reused[index] = best_id
        return FeaturePlan(chosen, reused, budget_skipped, 0, 0, 0)
    priorities = {}
    reused = {}
    unused_set = set(unused)
    for index in (*available, *unused):
        candidates = ranked[index]
        best_id, geometry = candidates[0] if candidates else (None, None)
        track = tracks.get(best_id)
        has_memory = track is not None and bool(track.memory.items)
        if policy == "full":
            priority = 1.0
        elif policy == "uncertainty":
            if not candidates:
                priority = 1.20
            elif not has_memory:
                priority = 1.70
            elif track.misses:
                priority = 2.50 + geometry.ambiguity + track.motion.uncertainty
            else:
                # Simple causal risk score combining geometric ambiguity, motion uncertainty and low overlap.
                risk = 1.20 * geometry.ambiguity + 1.00 * track.motion.uncertainty + 0.60 * max(0.0, 1.0 - geometry.iou)
                priority = risk if risk > 0.25 else 0.0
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
        elif has_memory and index not in unused_set:
            reused[index] = best_id
    ordered = sorted(priorities, key=lambda index: (-priorities[index], index))
    considered = [index for index in ordered if index not in unused_set]
    omitted = len(ordered) - len(considered)
    released = reused_slots = 0
    if budget is not None:
        previous = ordered[:budget]
        released = sum(index in unused_set for index in previous)
        reused_slots = min(len(considered), budget) - len(previous) + released
    requested = considered[:budget]
    return FeaturePlan(tuple(sorted(requested)), reused, len(considered) - len(requested), omitted, released, reused_slots)
