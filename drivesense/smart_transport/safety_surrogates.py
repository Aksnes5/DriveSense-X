"""Surrogate safety measures for urban road and VRU conflict analytics.

Implements standard traffic safety metrics:
- Time-to-Collision (TTC) under 2D constant-velocity closest-approach geometry
- Deceleration Rate to Avoid a Crash (DRAC)
- Kinematic emergency braking stopping distance (reaction + deceleration)
- VRU conflict lead-time gain comparing ego-only vs. V2I cooperative sensing
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite, sqrt
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ConflictEvent:
    """Instantaneous safety conflict snapshot between ego vehicle and a road user."""

    timestamp: float
    agent_id: int
    agent_kind: str
    ttc_s: float
    drac_mps2: float
    distance_m: float
    min_separation_m: float
    perceived_by_ego: bool
    perceived_by_v2i: bool


def braking_stopping_distance(
    speed_mps: float,
    *,
    reaction_time_s: float = 0.6,
    max_decel_mps2: float = 6.0,
) -> float:
    """Minimum stopping distance d_stop = v * t_react + v^2 / (2 * a_max) [meters]."""
    if not all(isfinite(x) for x in (speed_mps, reaction_time_s, max_decel_mps2)):
        raise ValueError("Nonfinite stopping-distance input")
    v = max(0.0, float(speed_mps))
    if reaction_time_s < 0 or max_decel_mps2 <= 0:
        raise ValueError("Reaction time must be nonnegative and deceleration strictly positive")
    return v * float(reaction_time_s) + (v * v) / (2.0 * float(max_decel_mps2))


def compute_ttc(
    pos_a: tuple[float, float],
    vel_a: tuple[float, float],
    pos_b: tuple[float, float],
    vel_b: tuple[float, float],
    *,
    collision_radius_m: float = 2.0,
    horizon_s: float = 10.0,
) -> tuple[float, float]:
    """Compute 2D Time-to-Collision (seconds) and closest-approach separation (meters).

    Returns ``(ttc_s, min_separation_m)``. If paths do not approach within ``collision_radius_m``
    over ``[0, horizon_s]``, ``ttc_s`` is ``float('inf')``.
    """
    if not all(isfinite(x) and x >= 0 for x in (collision_radius_m, horizon_s)):
        raise ValueError("Expected a nonnegative finite radius and horizon")
    vectors = np.asarray((pos_a, vel_a, pos_b, vel_b), dtype=np.float64)
    if vectors.shape != (4, 2) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite planar position and velocity pairs")
    rx, ry = map(float, vectors[2] - vectors[0])
    vx, vy = map(float, vectors[3] - vectors[1])
    dist0 = hypot(rx, ry)
    speed = hypot(vx, vy)
    if speed == 0:
        return (0. if dist0 <= collision_radius_m else float("inf")), dist0

    # Take the dot and cross products before normalizing. Normalizing
    # individual velocity components can turn exact point contacts into
    # tiny misses, or shift the first contact on a tangent trajectory.
    approach = -(rx * vx + ry * vy) / speed
    lateral = abs(rx * vy - ry * vx) / speed
    if approach <= 0:
        d_min = dist0
    elif approach <= speed * horizon_s:
        d_min = lateral
    else:
        d_min = hypot(rx + vx * horizon_s, ry + vy * horizon_s)
    if dist0 <= collision_radius_m:
        # Contact is immediate, but minimum separation may occur later.
        return 0., d_min
    if approach <= 0 or d_min > collision_radius_m:
        return float("inf"), d_min

    # Rationalized entry root avoids cancellation near the contact boundary.
    half_chord = sqrt(max(0., (collision_radius_m-lateral)*(collision_radius_m+lateral)))
    entry = (dist0-collision_radius_m)*(dist0+collision_radius_m) / (approach+half_chord)
    return min(horizon_s, entry/speed), d_min


def compute_drac(
    ego_speed_mps: float,
    target_longitudinal_speed_mps: float,
    longitudinal_gap_m: float,
) -> float:
    """Deceleration Rate to Avoid a Crash: DRAC = (v_ego - v_target)^2 / (2 * gap) [m/s^2]."""
    if not all(isfinite(x) for x in (ego_speed_mps, target_longitudinal_speed_mps, longitudinal_gap_m)):
        raise ValueError("Nonfinite DRAC input")
    dv = float(ego_speed_mps) - float(target_longitudinal_speed_mps)
    if dv <= 0.0 or longitudinal_gap_m <= 0.0:
        return 0.0 if dv <= 0.0 else float("inf")
    return (dv * dv) / (2.0 * float(longitudinal_gap_m))


def evaluate_vru_conflicts(
    events: list[ConflictEvent],
    *,
    critical_ttc_s: float = 3.0,
) -> dict[str, Any]:
    """Summarize critical VRU safety conflicts and V2I early-warning lead time over ego-only."""
    if not isfinite(critical_ttc_s) or critical_ttc_s < 0:
        raise ValueError("Invalid TTC threshold")
    events = [e for e in events if e.agent_kind in ("pedestrian", "rider")]
    if any(not isfinite(e.timestamp) or not e.ttc_s >= 0 for e in events):
        raise ValueError("Invalid VRU timestamp or TTC")
    critical = [e for e in events if isfinite(e.ttc_s) and e.ttc_s <= critical_ttc_s]
    if not critical:
        return {
            "critical_conflict_steps": 0,
            "ego_detected_fraction": 1.0,
            "v2i_detected_fraction": 1.0,
            "mean_warning_lead_time_gain_s": 0.0,
            "max_warning_lead_time_gain_s": 0.0,
            "per_agent": {},
        }

    ego_hits = sum(1 for e in critical if e.perceived_by_ego)
    v2i_hits = sum(1 for e in critical if e.perceived_by_v2i)

    # First warning timestamp per critical VRU agent across the full timeline
    by_agent: dict[int, list[ConflictEvent]] = {}
    for e in events:
        by_agent.setdefault(e.agent_id, []).append(e)

    lead_gains = []
    per_agent = {}
    for aid, rows in sorted(by_agent.items()):
        rows.sort(key=lambda r: r.timestamp)
        crit_rows = [r for r in rows if isfinite(r.ttc_s) and r.ttc_s <= critical_ttc_s]
        if not crit_rows:
            continue
        t_min_ttc = min(crit_rows, key=lambda r: r.ttc_s)
        # Observations after the earliest minimum TTC cannot warn about it.
        available = [r for r in rows if r.timestamp <= t_min_ttc.timestamp]
        first_ego = next((r.timestamp for r in available if r.perceived_by_ego), None)
        first_v2i = next((r.timestamp for r in available if r.perceived_by_v2i), None)
        gain = None
        if first_v2i is not None and first_ego is not None:
            gain = max(0.0, first_ego - first_v2i)
            lead_gains.append(gain)
        elif first_v2i is not None and first_ego is None:
            # Ego never saw the VRU before minimum TTC; credit full horizon from first_v2i to peak conflict
            gain = max(0.0, t_min_ttc.timestamp - first_v2i)
            lead_gains.append(gain)
        per_agent[str(aid)] = {
            "first_ego_detection_s": first_ego,
            "first_v2i_detection_s": first_v2i,
            "warning_lead_gain_s": gain,
            "min_ttc_s": t_min_ttc.ttc_s,
            "max_drac_mps2": max(r.drac_mps2 for r in crit_rows),
        }

    return {
        "critical_conflict_steps": len(critical),
        "ego_detected_fraction": ego_hits / len(critical),
        "v2i_detected_fraction": v2i_hits / len(critical),
        "mean_warning_lead_time_gain_s": float(np.mean(lead_gains)) if lead_gains else 0.0,
        "max_warning_lead_time_gain_s": float(np.max(lead_gains)) if lead_gains else 0.0,
        "per_agent": per_agent,
    }
