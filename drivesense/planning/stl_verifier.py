"""Quantitative Signal Temporal Logic (STL) Safety Specification & Robustness Verifier.

Implements Donze & Maler (2010) quantitative STL semantics over discrete-time vehicle
and road-traffic telemetry signals ``s[0..T-1]`` sampled at interval ``dt_s``:
  - Atomic predicate:  rho(mu(s) >= 0, s, t) = mu(s[t])
  - Negation:          rho(!phi, s, t)       = -rho(phi, s, t)
  - Conjunction:       rho(phi1 & phi2, t)   = min(rho(phi1, t), rho(phi2, t))
  - Disjunction:       rho(phi1 | phi2, t)   = max(rho(phi1, t), rho(phi2, t))
  - Always G_[a,b]:    rho(G_[a,b] phi, t)   = min_{tau in [t+a, t+b]} rho(phi, tau)
  - Eventually F_[a,b]:rho(F_[a,b] phi, t)   = max_{tau in [t+a, t+b]} rho(phi, tau)
  - Until U_[a,b]:     rho(p U_[a,b] q, t)   = max_{tau in [t+a, t+b]} min(rho(q, tau), min_{u in [t, tau]} rho(p, u))

Produces mathematically verifiable safety certificates (``rho >= 0`` => satisfied with
quantitative safety margin ``rho``; ``rho < 0`` => violated with worst-case margin ``|rho|``
and exact violation timestamp) across motion planners and real ``tracks.jsonl`` files.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from typing import Any, Callable

import numpy as np


class STLFormula:
    """Base AST node for Signal Temporal Logic formulas."""

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        raise NotImplementedError

    def evaluate(self, signals: dict[str, np.ndarray], dt_s: float) -> dict[str, Any]:
        trace = self.robustness_trace(signals, dt_s)
        rho0 = float(trace[0]) if len(trace) else 0.0
        # For top-level Always(child), locate exact worst offending timestamp inside child's trace
        diag_trace = self.child.robustness_trace(signals, dt_s) if isinstance(self, Always) else trace
        min_idx = int(np.argmin(diag_trace)) if len(diag_trace) else 0
        min_rho = float(diag_trace[min_idx]) if len(diag_trace) else 0.0
        return {
            "formula": str(self),
            "satisfied": bool(rho0 >= 0.0),
            "robustness_t0": round(rho0, 4),
            "min_robustness": round(min_rho, 4),
            "worst_time_s": round(min_idx * float(dt_s), 3),
            "violation_steps": int(np.sum(diag_trace < 0.0)),
        }

    def __invert__(self) -> STLFormula:
        return Neg(self)

    def __and__(self, other: STLFormula) -> STLFormula:
        return And(self, other)

    def __or__(self, other: STLFormula) -> STLFormula:
        return Or(self, other)


@dataclass(frozen=True)
class Predicate(STLFormula):
    """Atomic predicate satisfied iff ``fn(signals) >= 0`` at each step."""

    name: str
    fn: Callable[[dict[str, np.ndarray]], np.ndarray]

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        return np.asarray(self.fn(signals), dtype=np.float64)

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Neg(STLFormula):
    child: STLFormula

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        return -self.child.robustness_trace(signals, dt_s)

    def __str__(self) -> str:
        return f"NOT({self.child})"


@dataclass(frozen=True)
class And(STLFormula):
    left: STLFormula
    right: STLFormula

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        return np.minimum(self.left.robustness_trace(signals, dt_s), self.right.robustness_trace(signals, dt_s))

    def __str__(self) -> str:
        return f"({self.left} AND {self.right})"


@dataclass(frozen=True)
class Or(STLFormula):
    left: STLFormula
    right: STLFormula

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        return np.maximum(self.left.robustness_trace(signals, dt_s), self.right.robustness_trace(signals, dt_s))

    def __str__(self) -> str:
        return f"({self.left} OR {self.right})"


def Implies(premise: STLFormula, conclusion: STLFormula) -> STLFormula:
    """Logical implication ``premise => conclusion`` defined as ``NOT(premise) OR conclusion``."""
    return Or(Neg(premise), conclusion)


@dataclass(frozen=True)
class Always(STLFormula):
    """Bounded Globally / Always operator ``G_[t_start, t_end] child``."""

    child: STLFormula
    t_start_s: float = 0.0
    t_end_s: float | None = None

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        r = self.child.robustness_trace(signals, dt_s)
        n = len(r)
        if n == 0:
            return r
        a = max(0, int(round(self.t_start_s / max(dt_s, 1e-6))))
        b = (n - 1) if self.t_end_s is None else max(a, int(round(self.t_end_s / max(dt_s, 1e-6))))
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            lo = min(n - 1, t + a)
            hi = min(n - 1, t + b)
            out[t] = float(np.min(r[lo : hi + 1]))
        return out

    def __str__(self) -> str:
        end_lbl = "T" if self.t_end_s is None else f"{self.t_end_s:.1f}"
        return f"G[{self.t_start_s:.1f},{end_lbl}]({self.child})"


@dataclass(frozen=True)
class Eventually(STLFormula):
    """Bounded Finally / Eventually operator ``F_[t_start, t_end] child``."""

    child: STLFormula
    t_start_s: float = 0.0
    t_end_s: float | None = None

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        r = self.child.robustness_trace(signals, dt_s)
        n = len(r)
        if n == 0:
            return r
        a = max(0, int(round(self.t_start_s / max(dt_s, 1e-6))))
        b = (n - 1) if self.t_end_s is None else max(a, int(round(self.t_end_s / max(dt_s, 1e-6))))
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            lo = min(n - 1, t + a)
            hi = min(n - 1, t + b)
            out[t] = float(np.max(r[lo : hi + 1]))
        return out

    def __str__(self) -> str:
        end_lbl = "T" if self.t_end_s is None else f"{self.t_end_s:.1f}"
        return f"F[{self.t_start_s:.1f},{end_lbl}]({self.child})"


@dataclass(frozen=True)
class Until(STLFormula):
    """Bounded Until operator ``left U_[t_start, t_end] right``."""

    left: STLFormula
    right: STLFormula
    t_start_s: float = 0.0
    t_end_s: float | None = None

    def robustness_trace(self, signals: dict[str, np.ndarray], dt_s: float) -> np.ndarray:
        rl = self.left.robustness_trace(signals, dt_s)
        rr = self.right.robustness_trace(signals, dt_s)
        n = len(rl)
        if n == 0:
            return rl
        a = max(0, int(round(self.t_start_s / max(dt_s, 1e-6))))
        b = (n - 1) if self.t_end_s is None else max(a, int(round(self.t_end_s / max(dt_s, 1e-6))))
        out = np.empty(n, dtype=np.float64)
        for t in range(n):
            lo = min(n - 1, t + a)
            hi = min(n - 1, t + b)
            best = -1e18
            for tau in range(lo, hi + 1):
                hold_min = float(np.min(rl[t : tau + 1]))
                best = max(best, min(float(rr[tau]), hold_min))
            out[t] = best
        return out

    def __str__(self) -> str:
        end_lbl = "T" if self.t_end_s is None else f"{self.t_end_s:.1f}"
        return f"({self.left} U[{self.t_start_s:.1f},{end_lbl}] {self.right})"


# ==================== STANDARD AUTONOMOUS ROAD SAFETY STL SPECS ====================

def build_corridor_safety_specs(
    *,
    vru_clearance_m: float = 3.0,
    collision_radius_m: float = 1.8,
    max_abs_accel_mps2: float = 6.0,
    max_abs_jerk_mps3: float = 12.0,
    goal_x_m: float = 185.0,
) -> dict[str, STLFormula]:
    """Return formal STL safety, comfort, response, and liveness specifications."""
    p_vru_safe = Predicate(f"d_VRU >= {vru_clearance_m:.1f}m", lambda s: s["vru_sep_m"] - vru_clearance_m)
    p_no_coll = Predicate(f"d_VRU >= {collision_radius_m:.1f}m", lambda s: s["vru_sep_m"] - collision_radius_m)
    p_accel_ok = Predicate(f"|a| <= {max_abs_accel_mps2:.1f}", lambda s: max_abs_accel_mps2 - np.abs(s["accel_mps2"]))
    p_jerk_ok = Predicate(f"|jerk| <= {max_abs_jerk_mps3:.1f}", lambda s: max_abs_jerk_mps3 - np.abs(s["jerk_mps3"]))
    p_close_hazard = Predicate("d_VRU < 7.0m", lambda s: 7.0 - s["vru_sep_m"])
    p_slow_or_clear = Or(
        Predicate("v <= 4.5m/s", lambda s: 4.5 - s["v_mps"]),
        Predicate("d_VRU >= 6.0m", lambda s: s["vru_sep_m"] - 6.0),
    )
    p_goal = Predicate(f"x >= {goal_x_m:.0f}m", lambda s: s["x_m"] - goal_x_m)

    return {
        "phi_1_collision_free": Always(p_no_coll, 0.0, None),
        "phi_2_vru_near_miss_free": Always(p_vru_safe, 0.0, None),
        "phi_3_bounded_hazard_response": Always(Implies(p_close_hazard, Eventually(p_slow_or_clear, 0.0, 2.0)), 0.0, None),
        "phi_4_iso_ride_comfort": Always(And(p_accel_ok, p_jerk_ok), 0.0, None),
        "phi_5_corridor_liveness": Eventually(p_goal, 0.0, None),
    }


def verify_planner_traces_stl(
    traces_by_planner: dict[str, dict[str, list[float]]],
    *,
    dt_s: float = 0.2,
    goal_x_m: float = 185.0,
) -> dict[str, Any]:
    """Run formal quantitative STL verification across multiple planner trajectory traces."""
    specs = build_corridor_safety_specs(goal_x_m=goal_x_m)
    rows: list[dict[str, Any]] = []
    for planner_name, tr in traces_by_planner.items():
        v = np.asarray(tr["v_mps"], dtype=np.float64)
        x = np.asarray(tr.get("x_m") or np.cumsum(v * dt_s), dtype=np.float64)
        sep = np.asarray(tr["vru_sep_m"], dtype=np.float64)
        acc = np.asarray(tr["a_mps2"], dtype=np.float64) if "a_mps2" in tr else np.gradient(v, dt_s)
        jerk = np.zeros_like(acc)
        if len(acc) > 1:
            jerk[1:] = np.diff(acc) / dt_s

        sigs = {"x_m": x, "v_mps": v, "vru_sep_m": sep, "accel_mps2": acc, "jerk_mps3": jerk}
        spec_results = {}
        passed_count = 0
        for s_name, formula in specs.items():
            ev = formula.evaluate(sigs, dt_s)
            spec_results[s_name] = ev
            if ev["satisfied"]:
                passed_count += 1
        rows.append({
            "planner": planner_name,
            "specs_passed": passed_count,
            "specs_total": len(specs),
            "all_safety_passed": bool(
                spec_results["phi_1_collision_free"]["satisfied"]
                and spec_results["phi_2_vru_near_miss_free"]["satisfied"]
                and spec_results["phi_3_bounded_hazard_response"]["satisfied"]
            ),
            "details": spec_results,
        })
    return {
        "protocol": "drivesense-stl-formal-verification-v1",
        "dt_s": dt_s,
        "spec_formulas": {k: str(v) for k, v in specs.items()},
        "rows": rows,
    }


def verify_tracks_jsonl_stl(tracks_jsonl: str | Path, *, dt_s: float = 0.2) -> dict[str, Any]:
    """Evaluate formal STL road-safety specifications directly on any DriveSense-X ``tracks.jsonl``."""
    from ..analytics.streaming import stream_tracks_jsonl_events

    rss_margins: list[float] = []
    min_vru_dists: list[float] = []
    mean_speeds: list[float] = []

    for ev in stream_tracks_jsonl_events(tracks_jsonl):
        m = ev["rss_safety"]["min_rss_margin_m"]
        rss_margins.append(float(m) if (m is not None and isfinite(m)) else 25.0)
        objs = ev["objects"]
        vehs = [o for o in objs if not o["is_vru"]]
        vrus = [o for o in objs if o["is_vru"]]
        min_d = 30.0
        for v in vehs:
            for u in vrus:
                min_d = min(min_d, hypot(v["x_m"] - u["x_m"], v["y_m"] - u["y_m"]))
        min_vru_dists.append(min_d)
        mean_speeds.append(float(ev["rolling_edie"]["space_mean_speed_kmh"]))

    if not rss_margins:
        return {"protocol": "drivesense-stl-tracks-v1", "n_frames": 0, "specs": {}}

    sigs = {
        "rss_margin_m": np.asarray(rss_margins, dtype=np.float64),
        "vru_sep_m": np.asarray(min_vru_dists, dtype=np.float64),
        "corridor_speed_kmh": np.asarray(mean_speeds, dtype=np.float64),
    }
    specs = {
        "phi_vru_clearance_3m": Always(Predicate("d_VRU >= 3.0m", lambda s: s["vru_sep_m"] - 3.0)),
        "phi_rss_envelope": Always(Predicate("rss_margin >= 0.0m", lambda s: s["rss_margin_m"])),
        "phi_no_gridlock": Always(
            Implies(
                Predicate("speed < 8km/h", lambda s: 8.0 - s["corridor_speed_kmh"]),
                Eventually(Predicate("speed >= 8km/h", lambda s: s["corridor_speed_kmh"] - 8.0), 0.0, 6.0),
            )
        ),
    }
    return {
        "protocol": "drivesense-stl-tracks-v1",
        "source": str(Path(tracks_jsonl).resolve()),
        "n_frames": len(rss_margins),
        "specs": {k: f.evaluate(sigs, dt_s) for k, f in specs.items()},
    }
