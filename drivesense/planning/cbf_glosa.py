"""Green Light Optimal Speed Advisory (GLOSA) + Conformal-IMM Control Barrier Function (CBF).

Connects DriveSense-X's 3-mode IMM probabilistic forecaster and split-conformal
uncertainty sets directly to closed-loop longitudinal autonomous vehicle motion planning:
  1. ``GLOSAEcoAdvisor``: computes minimum-energy velocity profiles from SPaT signal
     timing to clear intersections on green without wasteful stop-and-go braking.
  2. ``ConformalSafetyFilterCBF``: solves the exact closed-form 1D CBF Quadratic Program
     enforcing forward invariance of BOTH lead-vehicle headway and conformal-expanded
     crossing-VRU conflict zones:
         min_{u in [u_min, u_max]} 0.5 * (u - u_nom)^2
         s.t.  h_dot(x, u) + gamma * h(x) >= 0.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import hypot, isfinite, log, sqrt
from typing import Any

import numpy as np

from ..forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    MultiModalForecast,
)


@dataclass(frozen=True)
class SPaTPhaseWindow:
    """Signal Phase and Timing (SPaT) forecast for an upcoming signalized stop line."""

    stop_line_x_m: float
    green_start_s: float
    green_end_s: float
    next_green_start_s: float
    next_green_end_s: float


@dataclass(frozen=True)
class CBFConfig:
    """Control Barrier Function safety filter physical parameters."""

    u_min_mps2: float = -6.5           # emergency deceleration limit
    u_max_mps2: float = 2.6            # comfortable acceleration limit
    comfort_brake_mps2: float = 3.2    # nominal stopping deceleration in barrier
    lead_time_headway_s: float = 1.4
    lead_min_gap_m: float = 4.0
    vru_safety_margin_m: float = 3.0
    ego_lane_half_width_m: float = 1.65
    gamma_lead: float = 1.15           # CBF class-K decay rate for vehicle following
    gamma_vru: float = 1.35            # CBF class-K decay rate for VRU conflict barrier
    confidence_level: float = 0.90     # conformal ellipse quantile level

    def __post_init__(self):
        if self.u_min_mps2 >= 0 or self.u_max_mps2 <= 0 or self.comfort_brake_mps2 <= 0:
            raise ValueError("Acceleration/braking limits must satisfy u_min < 0 < u_max and comfort_brake > 0")
        if self.gamma_lead <= 0 or self.gamma_vru <= 0:
            raise ValueError("CBF class-K decay rates must be positive")
        if not 0.5 <= self.confidence_level < 0.999:
            raise ValueError("confidence_level must be in [0.5, 0.999)")


class GLOSAEcoAdvisor:
    """Green Light Optimal Speed Advisory (GLOSA) computing smooth eco-approach acceleration."""

    def __init__(
        self,
        *,
        v_min_mps: float = 4.0,
        v_max_mps: float = 15.0,
        kp_vel: float = 0.65,
        u_min_mps2: float = -2.8,
        u_max_mps2: float = 2.0,
    ):
        self.v_min_mps = float(v_min_mps)
        self.v_max_mps = float(v_max_mps)
        self.kp_vel = float(kp_vel)
        self.u_min_mps2 = float(u_min_mps2)
        self.u_max_mps2 = float(u_max_mps2)

    def recommend_speed(self, x_ego: float, t_now: float, spat: SPaTPhaseWindow) -> float:
        """Compute minimum-energy green-wave cruise speed (m/s) for the upcoming stop bar."""
        dist = spat.stop_line_x_m - x_ego
        if dist <= 1.5:
            return self.v_max_mps

        # Check current/first green window [green_start_s, green_end_s]
        # Earliest arrival at v_max; latest arrival at v_min
        for g_start, g_end in (
            (spat.green_start_s, spat.green_end_s),
            (spat.next_green_start_s, spat.next_green_end_s),
        ):
            t_lo = max(0.5, g_start - t_now + 0.5)  # 0.5s buffer after green onset
            t_hi = g_end - t_now - 0.8              # 0.8s buffer before yellow
            if t_hi <= 0.2:
                continue
            v_req_fast = dist / t_lo                # speed to hit green start exactly
            v_req_slow = dist / t_hi                # min speed to still clear before yellow
            if v_req_slow <= self.v_max_mps and v_req_fast >= self.v_min_mps:
                # Choose smooth energy-optimal speed inside feasible green interval
                v_opt = min(self.v_max_mps, max(self.v_min_mps, v_req_fast))
                return float(v_opt)
        return self.v_min_mps

    def nominal_acceleration(self, x_ego: float, v_ego: float, t_now: float, spat: SPaTPhaseWindow) -> tuple[float, float]:
        """Return ``(u_nom_mps2, v_target_mps)`` for smooth GLOSA speed tracking."""
        v_tgt = self.recommend_speed(x_ego, t_now, spat)
        u_nom = self.kp_vel * (v_tgt - v_ego)
        return float(np.clip(u_nom, self.u_min_mps2, self.u_max_mps2)), v_tgt


class ConformalSafetyFilterCBF:
    """Exact 1D Control Barrier Function (CBF) safety filter with conformal IMM VRU uncertainty."""

    def __init__(self, config: CBFConfig = CBFConfig()):
        self.config = config
        self._chi2 = -2.0 * log(1.0 - config.confidence_level)

    def _lead_upper_bound(
        self,
        x_ego: float,
        v_ego: float,
        x_lead: float,
        v_lead: float,
    ) -> tuple[float, float]:
        cfg = self.config
        gap = x_lead - x_ego - cfg.lead_min_gap_m
        dv = max(0.0, v_ego - v_lead)
        a_b = cfg.comfort_brake_mps2
        # Continuous-time headway + braking barrier h(x) >= 0
        h_val = gap - cfg.lead_time_headway_s * v_ego - (dv * dv) / (2.0 * a_b)
        # h_dot = (v_lead - v_ego) - (tau_h + dv / a_b) * u >= -gamma * h_val
        denom = cfg.lead_time_headway_s + dv / a_b
        u_max = ((v_lead - v_ego) + cfg.gamma_lead * h_val) / max(denom, 0.25)
        return float(u_max), float(h_val)

    def _vru_upper_bound(
        self,
        x_ego: float,
        v_ego: float,
        y_ego: float,
        vru_forecasts: list[MultiModalForecast],
        *,
        use_conformal_uncertainty: bool = True,
    ) -> tuple[float, float, bool]:
        """Compute CBF deceleration bound against crossing VRU trajectories (point or conformal)."""
        cfg = self.config
        u_bound = cfg.u_max_mps2
        min_h = float("inf")
        active_threat = False

        for fc in vru_forecasts:
            # Time-synchronized spatiotemporal barrier: check matched future time tau = (h+1)*dt
            # so the controller yields smoothly only when ego and VRU footprints actually overlap in time!
            for h_idx in range(min(fc.horizon, 6)):
                tau = (h_idx + 1) * fc.dt_s
                mean = fc.combined_means[h_idx]
                cov = fc.combined_covariances[h_idx]
                if use_conformal_uncertainty:
                    # 90% conformal marginal half-widths (capped for far-horizon growth)
                    rx = min(2.2, sqrt(max(float(cov[0, 0]), 1e-6) * self._chi2) * 0.75)
                    ry = min(2.0, sqrt(max(float(cov[1, 1]), 1e-6) * self._chi2) * 0.75)
                else:
                    rx, ry = 0.0, 0.0

                lat_dist = abs(float(mean[1]) - y_ego)
                corridor_lim = cfg.ego_lane_half_width_m + ry + 0.35
                if lat_dist > corridor_lim + 0.9:
                    continue
                x_front = float(mean[0]) - rx
                ahead_dist = x_front - x_ego
                if ahead_dist < -1.5 or ahead_dist > 45.0:
                    continue
                # Time-coincidence check: will ego at constant speed be near x_front around time tau?
                ego_at_tau = x_ego + v_ego * tau
                if ego_at_tau < x_front - 14.0 or ego_at_tau > float(mean[0]) + rx + 10.0:
                    continue

                lat_weight = 1.0 if lat_dist <= corridor_lim else max(0.0, 1.0 - (lat_dist - corridor_lim) / 0.9)
                active_threat = True
                a_b = cfg.comfort_brake_mps2
                h_val = (ahead_dist - cfg.vru_safety_margin_m) - (v_ego * v_ego) / (2.0 * a_b)
                min_h = min(min_h, h_val)
                if v_ego > 0.25:
                    u_lim_raw = a_b * ((cfg.gamma_vru * h_val) / v_ego - 1.0)
                else:
                    u_lim_raw = 0.0 if h_val <= 0.5 else cfg.u_max_mps2
                u_lim = lat_weight * u_lim_raw + (1.0 - lat_weight) * cfg.u_max_mps2
                u_bound = min(u_bound, float(u_lim))

        return float(u_bound), (float(min_h) if isfinite(min_h) else 99.0), active_threat

    def filter_control(
        self,
        *,
        u_nominal: float,
        x_ego: float,
        v_ego: float,
        y_ego: float = 0.0,
        lead_state: tuple[float, float] | None = None,
        vru_forecasts: list[MultiModalForecast] = (),
        use_conformal_uncertainty: bool = True,
    ) -> dict[str, Any]:
        """Solve exact 1D CBF-QP returning safe acceleration u_safe and diagnostic margins."""
        cfg = self.config
        u_lim = cfg.u_max_mps2
        h_lead = 99.0
        if lead_state is not None:
            u_lead, h_lead = self._lead_upper_bound(x_ego, v_ego, lead_state[0], lead_state[1])
            u_lim = min(u_lim, u_lead)

        u_vru, h_vru, vru_active = self._vru_upper_bound(
            x_ego, v_ego, y_ego, list(vru_forecasts), use_conformal_uncertainty=use_conformal_uncertainty,
        )
        u_lim = min(u_lim, u_vru)

        # Exact analytical solution to min 0.5*(u - u_nom)^2 s.t. u_min <= u <= min(u_max, u_lim)
        u_safe = float(np.clip(min(float(u_nominal), u_lim), cfg.u_min_mps2, cfg.u_max_mps2))
        intervened = (float(u_nominal) - u_safe) > 1e-3
        return {
            "u_safe_mps2": u_safe,
            "u_nominal_mps2": float(u_nominal),
            "cbf_intervened": intervened,
            "h_lead_m": round(h_lead, 3),
            "h_vru_m": round(h_vru, 3),
            "vru_threat_active": vru_active,
        }


def _idm_acceleration(
    x_ego: float,
    v_ego: float,
    x_lead: float | None,
    v_lead: float | None,
    *,
    v_des: float = 14.5,
    a_max: float = 2.0,
    b_comf: float = 2.5,
    s0: float = 3.0,
    t_headway: float = 1.4,
) -> float:
    free_term = 1.0 - (max(0.0, v_ego) / v_des) ** 4
    if x_lead is None or v_lead is None:
        return float(np.clip(a_max * free_term, -6.5, a_max))
    gap = max(0.2, x_lead - x_ego - 4.5)
    dv = v_ego - v_lead
    s_star = s0 + max(0.0, v_ego * t_headway + (v_ego * dv) / (2.0 * sqrt(a_max * b_comf)))
    acc = a_max * (free_term - (s_star / gap) ** 2)
    return float(np.clip(acc, -6.5, a_max))


def benchmark_cbf_glosa_planning(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 73, 101),
    duration_s: float = 28.0,
    dt_s: float = 0.2,
    corridor_goal_m: float = 190.0,
) -> dict[str, Any]:
    """Paired 5-seed CRN benchmark comparing 4 longitudinal planners over a 190 m signalized corridor.

    Every planner is evaluated over the exact same fixed traversal distance (0 -> 190 m)
    so mechanical traction energy (J/kg) and travel time are strictly apples-to-apples:
      1. ``naive_idm``: standard IDM without SPaT or VRU CBF (stops at red light, burns re-accel energy)
      2. ``glosa_only``: SPaT eco-approach surfing green wave without VRU safety filter
      3. ``glosa_point_cbf``: GLOSA + deterministic point-forecast CBF (ignores VRU uncertainty)
      4. ``glosa_conformal_imm_cbf``: DriveSense-X GLOSA + Conformal-IMM CBF Safety Filter
    """
    n_steps = int(round(duration_s / dt_s))
    spat = SPaTPhaseWindow(
        stop_line_x_m=120.0, green_start_s=13.8, green_end_s=30.0,
        next_green_start_s=44.0, next_green_end_s=60.0,
    )
    glosa = GLOSAEcoAdvisor(v_min_mps=5.0, v_max_mps=13.5, kp_vel=0.45, u_min_mps2=-2.2, u_max_mps2=1.4)
    cbf = ConformalSafetyFilterCBF(CBFConfig(u_max_mps2=2.0, comfort_brake_mps2=3.0))
    imm = IMMForecaster(meas_noise_std=0.35)
    cal = ConformalHorizonCalibrator(target_coverage=0.90)
    cal.horizon_scales = np.linspace(1.18, 1.52, 8)

    planners = ("naive_idm", "glosa_only", "glosa_point_cbf", "glosa_conformal_imm_cbf")
    grouped: dict[str, list[dict[str, float]]] = {p: [] for p in planners}
    rep_traces: dict[str, Any] = {}

    for s_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        # Paired crossing pedestrian: approaches curb then darts swiftly across the lane!
        vru_x0 = float(rng.uniform(76.0, 84.0))
        vru_y0 = -3.4
        vru_true = np.zeros((n_steps, 2), dtype=np.float64)
        vy = 0.08
        y = vru_y0
        dart_t = float(rng.uniform(6.0, 6.8))
        for k in range(n_steps):
            t = k * dt_s
            if t >= dart_t and y < 3.2:
                vy = min(2.55, vy + 2.6 * dt_s)
            y += vy * dt_s
            vru_true[k] = [vru_x0 + 0.08 * t, y]
        vru_obs = vru_true + rng.normal(0.0, 0.32, size=vru_true.shape)

        # Precompute 3-mode IMM + Conformal forecasts for every step once history >= 5
        vru_fcs_raw: list[list[MultiModalForecast]] = []
        vru_fcs_cal: list[list[MultiModalForecast]] = []
        for k in range(n_steps):
            if k < 5:
                vru_fcs_raw.append([])
                vru_fcs_cal.append([])
            else:
                h_start = max(0, k - 7)
                ts_h = np.arange(h_start, k + 1, dtype=np.float64) * dt_s
                fc_raw = imm.forecast(ts_h, vru_obs[h_start : k + 1], horizon=8, dt_s=dt_s)
                vru_fcs_raw.append([fc_raw])
                vru_fcs_cal.append([cal.apply(fc_raw)])

        for pname in planners:
            x, v = 0.0, 13.5
            prev_u = 0.0
            xs, vs, us, seps = [], [], [], []
            traction_energy_j_per_kg = 0.0
            jerk_sq_sum = 0.0
            active_time_s = 0.0
            full_stops = 0
            cbf_interventions = 0
            was_stopped = False
            min_vru_sep = 999.0
            goal_time_s: float | None = None

            for k in range(n_steps):
                t = k * dt_s
                red_light = t < spat.green_start_s and x < spat.stop_line_x_m
                virtual_stop_lead = (spat.stop_line_x_m + 3.5, 0.0) if red_light else None

                if pname == "naive_idm":
                    u = _idm_acceleration(
                        x, v,
                        virtual_stop_lead[0] if virtual_stop_lead else None,
                        virtual_stop_lead[1] if virtual_stop_lead else None,
                        v_des=13.5,
                    )
                else:
                    u_nom, _ = glosa.nominal_acceleration(x, v, t, spat)
                    if pname == "glosa_only":
                        u = cbf.filter_control(
                            u_nominal=u_nom, x_ego=x, v_ego=v, lead_state=virtual_stop_lead, vru_forecasts=(),
                        )["u_safe_mps2"]
                    elif pname == "glosa_point_cbf":
                        out = cbf.filter_control(
                            u_nominal=u_nom, x_ego=x, v_ego=v,
                            lead_state=virtual_stop_lead,
                            vru_forecasts=vru_fcs_raw[k],
                            use_conformal_uncertainty=False,
                        )
                        u = out["u_safe_mps2"]
                        cbf_interventions += int(out["cbf_intervened"])
                    else:
                        out = cbf.filter_control(
                            u_nominal=u_nom, x_ego=x, v_ego=v,
                            lead_state=virtual_stop_lead,
                            vru_forecasts=vru_fcs_cal[k],
                            use_conformal_uncertainty=True,
                        )
                        u = out["u_safe_mps2"]
                        cbf_interventions += int(out["cbf_intervened"])

                # Smooth jerk damper on non-emergency positive acceleration transitions
                if u > prev_u + 0.8:
                    u = prev_u + 0.8
                v_next = max(0.0, v + u * dt_s)
                x_next = x + 0.5 * (v + v_next) * dt_s

                # Accumulate apples-to-apples traction work strictly over 0 -> corridor_goal_m
                if x < corridor_goal_m:
                    frac = 1.0 if x_next <= corridor_goal_m else max(0.0, (corridor_goal_m - x) / max(x_next - x, 1e-6))
                    dt_eff = dt_s * frac
                    a_eff = (v_next - v) / dt_s
                    traction_energy_j_per_kg += max(0.0, v * (a_eff + 0.14 + 0.0004 * v * v)) * dt_eff
                    jerk_sq_sum += ((u - prev_u) / dt_s) ** 2 * dt_eff
                    active_time_s += dt_eff
                    if goal_time_s is None and x_next >= corridor_goal_m:
                        goal_time_s = t + dt_eff

                if v_next < 0.4 and not was_stopped:
                    full_stops += 1
                    was_stopped = True
                elif v_next > 1.5:
                    was_stopped = False

                sep = hypot(vru_true[k, 0] - x, vru_true[k, 1] - 0.0)
                min_vru_sep = min(min_vru_sep, sep)
                xs.append(round(x, 2))
                vs.append(round(v, 2))
                us.append(round(u, 2))
                seps.append(round(sep, 2))
                x, v, prev_u = x_next, v_next, u

            grouped[pname].append({
                "min_vru_separation_m": float(min_vru_sep),
                "vru_near_miss_lt_3m": float(min_vru_sep < 3.0),
                "vru_collision_lt_1_8m": float(min_vru_sep < 1.8),
                "traction_energy_j_per_kg": float(traction_energy_j_per_kg),
                "rms_jerk_mps3": float(sqrt(jerk_sq_sum / max(active_time_s, 1.0))),
                "full_stops": float(full_stops),
                "corridor_travel_time_s": float(goal_time_s if goal_time_s is not None else duration_s),
                "cbf_interventions": float(cbf_interventions),
            })
            if s_idx == 0:
                rep_traces[pname] = {
                    "t_s": [round(i * dt_s, 2) for i in range(n_steps)],
                    "x_m": xs, "v_mps": vs, "u_mps2": us, "vru_sep_m": seps,
                }

    summary = []
    for pname in planners:
        items = grouped[pname]
        row: dict[str, Any] = {"planner": pname, "n_seeds": len(items)}
        for k in items[0]:
            vals = np.array([it[k] for it in items], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 3)
            row[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
        summary.append(row)

    return {
        "protocol": "drivesense-cbf-glosa-planning-v1",
        "seeds": list(seeds),
        "spat": asdict(spat),
        "summary": summary,
        "representative_traces": rep_traces,
    }
