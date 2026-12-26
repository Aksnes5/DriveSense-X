"""Surrogate safety measures for urban road and VRU conflict analytics.

Implements standard traffic safety metrics:
- Time-to-Collision (TTC) under 2D constant-velocity closest-approach geometry
- Deceleration Rate to Avoid a Crash (DRAC)
- Kinematic emergency braking stopping distance (reaction + deceleration)
- VRU conflict lead-time gain comparing ego-only vs. V2I cooperative sensing
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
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
    r = np.asarray(pos_b, dtype=np.float64) - np.asarray(pos_a, dtype=np.float64)
    v = np.asarray(vel_b, dtype=np.float64) - np.asarray(vel_a, dtype=np.float64)
    dist0 = float(np.linalg.norm(r))
    if dist0 <= collision_radius_m:
        return 0.0, dist0

    v2 = float(np.dot(v, v))
    if v2 < 1e-8:
        return float("inf"), dist0

    t_cpa = -float(np.dot(r, v)) / v2
    if t_cpa <= 0.0:
        return float("inf"), dist0

    t_clamped = min(t_cpa, float(horizon_s))
    d_min = float(np.linalg.norm(r + v * t_clamped))
    if d_min > collision_radius_m:
        return float("inf"), d_min

    # Solve exact entry time ||r + v*t||^2 = R^2 -> v2*t^2 + 2*(r.v)*t + (r^2 - R^2) = 0
    b = 2.0 * float(np.dot(r, v))
    c = float(np.dot(r, r)) - collision_radius_m * collision_radius_m
    disc = max(0.0, b * b - 4.0 * v2 * c)
    t_hit = (-b - float(np.sqrt(disc))) / (2.0 * v2)
    if 0.0 <= t_hit <= horizon_s:
        return float(t_hit), d_min
    return float("inf"), d_min


def compute_drac(
    ego_speed_mps: float,
    target_longitudinal_speed_mps: float,
    longitudinal_gap_m: float,
) -> float:
    """Deceleration Rate to Avoid a Crash: DRAC = (v_ego - v_target)^2 / (2 * gap) [m/s^2]."""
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
    critical = [e for e in events if isfinite(e.ttc_s) and e.ttc_s <= critical_ttc_s]
    if not critical:
        return {
            "critical_conflict_steps": 0,
            "ego_detected_fraction": 1.0,
            "v2i_detected_fraction": 1.0,
            "mean_warning_lead_time_gain_s": 0.0,
            "per_agent": {},
        }

    ego_hits = sum(1 for e in critical if e.perceived_by_ego)
    v2i_hits = sum(1 for e in critical if e.perceived_by_v2i)

    # First warning timestamp per critical VRU agent across the full timeline
    by_agent: dict[int, list[ConflictEvent]] = {}
    for e in events:
        if e.agent_kind in ("pedestrian", "rider"):
            by_agent.setdefault(e.agent_id, []).append(e)

    lead_gains = []
    per_agent = {}
    for aid, rows in sorted(by_agent.items()):
        rows.sort(key=lambda r: r.timestamp)
        crit_rows = [r for r in rows if isfinite(r.ttc_s) and r.ttc_s <= critical_ttc_s]
        if not crit_rows:
            continue
        first_ego = next((r.timestamp for r in rows if r.perceived_by_ego), None)
        first_v2i = next((r.timestamp for r in rows if r.perceived_by_v2i), None)
        t_min_ttc = min(crit_rows, key=lambda r: r.ttc_s)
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
