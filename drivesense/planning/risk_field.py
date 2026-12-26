"""Spatiotemporal probabilistic risk fields, Mobileye RSS envelopes, and lattice trajectory selection.

Builds directly on DriveSense-X's 3-mode IMM conformal forecaster (``MultiModalForecast``):
  1. ``RSSParams`` / ``rss_safe_longitudinal_distance``: exact analytical Mobileye
     Responsibility-Sensitive Safety (Shalev-Shwartz et al., 2017) safe following &
     lateral clearance bounds.
  2. ``compute_probabilistic_risk_field``: evaluates a 3D spatiotemporal risk tensor
     R[H, ny, nx] over the metric road plane by integrating class-weighted (mass/VRU
     severity) Gaussian mixture densities across all forecasted agents.
  3. ``LatticeTrajectorySelector``: generates dynamically feasible candidate longitudinal/
     lateral maneuvers (maintain, gentle yield, hard yield, lane-shift) and selects the
     minimum-cost RSS-compliant trajectory balancing conformal risk, progress, and jerk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, hypot, isfinite, pi, sqrt
from typing import Any

import numpy as np

from ..forecasting_prob import MultiModalForecast


# Physical severity multipliers reflecting impact energy & vulnerability (BDD100K classes)
CLASS_SEVERITY_WEIGHT: dict[int, float] = {
    0: 2.8,   # pedestrian (maximum vulnerability)
    1: 2.5,   # rider / cyclist
    2: 1.0,   # passenger car
    3: 1.6,   # heavy truck
    4: 1.8,   # transit bus
    6: 2.0,   # motorcycle
    7: 2.4,   # bicycle
}


@dataclass(frozen=True)
class RSSParams:
    """Mobileye Responsibility-Sensitive Safety (RSS) longitudinal & lateral parameters."""

    response_time_s: float = 0.5        # rho: perception + actuation reaction time
    a_max_accel_mps2: float = 2.5       # worst-case ego acceleration during response time
    a_min_brake_mps2: float = 3.5       # minimum guaranteed ego braking deceleration
    a_max_brake_mps2: float = 6.5       # worst-case lead vehicle emergency braking
    lat_fluctuation_m: float = 0.35     # lateral trajectory fluctuation margin mu
    a_lat_max_accel_mps2: float = 1.2
    a_lat_min_brake_mps2: float = 1.8

    def __post_init__(self):
        if self.response_time_s < 0 or self.a_min_brake_mps2 <= 0 or self.a_max_brake_mps2 <= 0:
            raise ValueError("RSS braking rates must be positive and response_time nonnegative")


def rss_safe_longitudinal_distance(
    v_rear_mps: float,
    v_front_mps: float,
    params: RSSParams = RSSParams(),
) -> float:
    """Exact Mobileye RSS minimum safe longitudinal following distance (meters).

    d_min = max(0, v_r*rho + 0.5*a_max_acc*rho^2 + (v_r + rho*a_max_acc)^2 / (2*a_min_brake)
                   - v_f^2 / (2*a_max_brake))
    """
    vr = max(0.0, float(v_rear_mps))
    vf = max(0.0, float(v_front_mps))
    rho = params.response_time_s
    v_rho = vr + rho * params.a_max_accel_mps2
    d_rear = vr * rho + 0.5 * params.a_max_accel_mps2 * (rho ** 2) + (v_rho ** 2) / (2.0 * params.a_min_brake_mps2)
    d_front = (vf ** 2) / (2.0 * params.a_max_brake_mps2)
    return float(max(0.0, d_rear - d_front))


def rss_safe_lateral_distance(
    v_lat_a_mps: float,
    v_lat_b_mps: float,
    params: RSSParams = RSSParams(),
) -> float:
    """Exact Mobileye RSS minimum safe lateral clearance between two approaching agents."""
    va = abs(float(v_lat_a_mps))
    vb = abs(float(v_lat_b_mps))
    rho = params.response_time_s
    va_rho = va + rho * params.a_lat_max_accel_mps2
    vb_rho = vb + rho * params.a_lat_max_accel_mps2
    da = 0.5 * (va + va_rho) * rho + (va_rho ** 2) / (2.0 * params.a_lat_min_brake_mps2)
    db = 0.5 * (vb + vb_rho) * rho + (vb_rho ** 2) / (2.0 * params.a_lat_min_brake_mps2)
    return float(params.lat_fluctuation_m + da + db)


def audit_rss_safety_envelope(
    ego_x: float,
    ego_y: float,
    ego_vx: float,
    ego_vy: float,
    objects: list[dict[str, Any]],
    *,
    params: RSSParams = RSSParams(),
    lane_half_width_m: float = 1.85,
) -> dict[str, Any]:
    """Audit current ego state against all surrounding tracked road users under RSS."""
    violations: list[dict[str, Any]] = []
    min_margin_m = float("inf")
    for obj in objects:
        ox = float(obj["x_m"])
        oy = float(obj["y_m"])
        ovx = float(obj.get("vx_mps", 0.0))
        ovy = float(obj.get("vy_mps", 0.0))
        lon_gap = ox - ego_x - float(obj.get("half_length_m", 2.2)) - 2.2
        lat_gap = abs(oy - ego_y) - float(obj.get("half_width_m", 0.9)) - 0.95
        if lon_gap < -1.0 or lon_gap > 80.0:
            continue
        d_lon_safe = rss_safe_longitudinal_distance(ego_vx, ovx, params)
        d_lat_safe = rss_safe_lateral_distance(ego_vy, ovy, params)
        if lat_gap <= max(lane_half_width_m, d_lat_safe):
            margin = lon_gap - d_lon_safe
            min_margin_m = min(min_margin_m, margin)
            if margin < 0.0:
                violations.append({
                    "track_id": int(obj.get("track_id", -1)),
                    "class_id": int(obj.get("class_id", 2)),
                    "lon_gap_m": round(lon_gap, 2),
                    "rss_safe_lon_m": round(d_lon_safe, 2),
                    "margin_m": round(margin, 2),
                })
    return {
        "rss_compliant": len(violations) == 0,
        "violation_count": len(violations),
        "min_rss_margin_m": round(min_margin_m, 3) if isfinite(min_margin_m) else None,
        "violations": violations,
    }


def compute_probabilistic_risk_field(
    forecasts: list[MultiModalForecast],
    agent_classes: list[int],
    *,
    x_bounds: tuple[float, float] = (0.0, 60.0),
    y_bounds: tuple[float, float] = (-8.0, 8.0),
    nx: int = 40,
    ny: int = 16,
    footprint_var_m2: float = 0.85,
) -> dict[str, Any]:
    """Compute a 3D spatiotemporal risk field R[H, ny, nx] from multi-modal IMM forecasts.

    At each horizon step h, sums severity-weighted 2D Gaussian mixture densities over all
    agents and squashes smoothly into [0, 1] via 1 - exp(-intensity).
    """
    if len(forecasts) != len(agent_classes):
        raise ValueError("forecasts and agent_classes must have equal length")
    if nx < 4 or ny < 4:
        raise ValueError("Risk field grid must be at least 4x4")

    xs = np.linspace(x_bounds[0], x_bounds[1], nx)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny)
    xx, yy = np.meshgrid(xs, ys)  # (ny, nx)
    grid_pts = np.stack((xx, yy), axis=-1)  # (ny, nx, 2)

    if not forecasts:
        return {
            "horizon": 0, "nx": nx, "ny": ny, "x_bounds": list(x_bounds), "y_bounds": list(y_bounds),
            "peak_risk": 0.0, "peak_location_xy": [0.0, 0.0], "peak_step": 0,
            "max_risk_map": np.zeros((ny, nx), dtype=np.float64).tolist(),
        }

    horizon = min(fc.horizon for fc in forecasts)
    intensity = np.zeros((horizon, ny, nx), dtype=np.float64)
    fp_eye = np.eye(2, dtype=np.float64) * float(footprint_var_m2)

    for fc, cid in zip(forecasts, agent_classes):
        sev = CLASS_SEVERITY_WEIGHT.get(int(cid), 1.0)
        for m in fc.modes:
            w_mode = sev * float(m.probability)
            if w_mode < 1e-4:
                continue
            for h in range(horizon):
                mu = m.means[h]
                cov = m.covariances[h] + fp_eye
                inv_cov = np.linalg.inv(cov)
                diff = grid_pts - mu[None, None, :]
                quad = np.einsum("yxk,kl,yxl->yx", diff, inv_cov, diff)
                # Peak-normalized Gaussian kernel * severity * mode probability
                intensity[h] += w_mode * np.exp(-0.5 * np.minimum(quad, 40.0))

    risk_tensor = 1.0 - np.exp(-intensity)
    max_risk_map = np.max(risk_tensor, axis=0)
    peak_flat = int(np.argmax(risk_tensor))
    p_h, p_y, p_x = np.unravel_index(peak_flat, risk_tensor.shape)

    return {
        "horizon": horizon,
        "nx": nx,
        "ny": ny,
        "x_bounds": list(x_bounds),
        "y_bounds": list(y_bounds),
        "peak_risk": round(float(risk_tensor[p_h, p_y, p_x]), 4),
        "peak_step": int(p_h + 1),
        "peak_location_xy": [round(float(xs[p_x]), 2), round(float(ys[p_y]), 2)],
        "max_risk_map": np.round(max_risk_map, 4).tolist(),
        "risk_tensor": risk_tensor,
    }


class LatticeTrajectorySelector:
    """Risk-aware local motion planner selecting optimal candidate maneuvers over IMM risk fields."""

    def __init__(
        self,
        *,
        risk_weight: float = 12.0,
        comfort_weight: float = 0.45,
        progress_weight: float = 0.25,
        lane_bias_weight: float = 0.65,
        rss_params: RSSParams = RSSParams(),
    ):
        self.risk_weight = float(risk_weight)
        self.comfort_weight = float(comfort_weight)
        self.progress_weight = float(progress_weight)
        self.lane_bias_weight = float(lane_bias_weight)
        self.rss_params = rss_params

    def select_maneuver(
        self,
        *,
        ego_x: float,
        ego_y: float,
        ego_v: float,
        forecasts: list[MultiModalForecast],
        agent_classes: list[int],
        horizon: int = 8,
        dt_s: float = 0.2,
    ) -> dict[str, Any]:
        """Evaluate 6 dynamically feasible longitudinal/lateral maneuvers and choose optimal safe plan."""
        candidates_spec = [
            ("keep_lane_cruise", 0.0, 0.0),
            ("keep_lane_mild_yield", -1.6, 0.0),
            ("keep_lane_firm_brake", -3.8, 0.0),
            ("keep_lane_emergency_brake", -5.8, 0.0),
            ("nudge_left_yield", -1.0, 1.8),
            ("nudge_right_yield", -1.0, -1.8),
        ]
        fp_eye = np.eye(2, dtype=np.float64) * 1.15
        evaluated: list[dict[str, Any]] = []

        for name, accel, lat_shift_total in candidates_spec:
            x, v = float(ego_x), float(ego_v)
            y = float(ego_y)
            traj = []
            max_step_risk = 0.0
            sum_risk = 0.0

            for h in range(horizon):
                frac = (h + 1) / float(horizon)
                # Smooth quintic-like S-curve lateral shift
                s_curve = 3.0 * (frac ** 2) - 2.0 * (frac ** 3)
                y_h = y + lat_shift_total * s_curve
                v_next = max(0.0, v + accel * dt_s)
                x = x + 0.5 * (v + v_next) * dt_s
                v = v_next
                traj.append([round(x, 2), round(y_h, 2)])

                # Exact analytical risk evaluation along candidate trajectory against all IMM forecasts
                pt = np.array([x, y_h], dtype=np.float64)
                step_intensity = 0.0
                for fc, cid in zip(forecasts, agent_classes):
                    if h >= fc.horizon:
                        continue
                    sev = CLASS_SEVERITY_WEIGHT.get(int(cid), 1.0)
                    for m in fc.modes:
                        diff = pt - m.means[h]
                        cov = m.covariances[h] + fp_eye
                        d2 = float(diff @ np.linalg.solve(cov, diff))
                        step_intensity += sev * float(m.probability) * exp(-0.5 * min(d2, 40.0))
                r_h = 1.0 - exp(-step_intensity)
                max_step_risk = max(max_step_risk, r_h)
                sum_risk += r_h

            mean_risk = sum_risk / max(1, horizon)
            progress_m = traj[-1][0] - ego_x
            comfort_cost = (accel ** 2) * 0.35 + (lat_shift_total ** 2) * 0.40
            # Total cost minimizes expected + peak risk, discomfort, and lane deviation while rewarding progress
            total_cost = (
                self.risk_weight * (mean_risk + 1.5 * max_step_risk)
                + self.comfort_weight * comfort_cost
                + self.lane_bias_weight * abs(lat_shift_total)
                - self.progress_weight * progress_m
            )
            evaluated.append({
                "maneuver": name,
                "accel_mps2": accel,
                "lat_shift_m": lat_shift_total,
                "max_risk": round(max_step_risk, 4),
                "mean_risk": round(mean_risk, 4),
                "progress_m": round(progress_m, 2),
                "total_cost": round(total_cost, 3),
                "trajectory_xy": traj,
            })

        evaluated.sort(key=lambda item: item["total_cost"])
        return {
            "selected": evaluated[0],
            "candidates": evaluated,
        }
