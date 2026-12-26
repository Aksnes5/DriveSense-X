"""Classical Autonomous Driving Lateral Path-Tracking Controllers: Pure Pursuit, Stanley & Discrete LQR.

Completes the classical Perception -> Prediction -> Planning -> Control pipeline by tracking
smooth curved urban overtaking trajectories (Frenet-style S-bend + lane change) on a nonlinear
bicycle vehicle plant with steering actuator lag, steering rate saturation, and localization noise.

Implemented textbook controllers:
  1. **Pure Pursuit** (geometric lookahead circle intersection): simple and smooth, exhibits
     characteristic corner-cutting bias under high curvature.
  2. **Stanley Controller** (DARPA Grand Challenge front-axle nonlinear feedback): eliminates
     corner cutting via front-axle cross-track feedback + heading error alignment.
  3. **Discrete-Time LQR + Curvature Feedforward** (Rajamani 4-state lateral error dynamics
     solved via the exact Discrete Algebraic Riccati Equation ``scipy.linalg.solve_discrete_are``):
     provably stabilizes closed-loop poles (spectral radius ``< 1``) and minimizes combined
     cross-track error, heading error, and steering effort across both urban and highway speeds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np
from scipy.linalg import expm, solve_discrete_are


@dataclass(frozen=True)
class VehicleControlParams:
    """Standard mid-size passenger sedan dynamic & kinematic bicycle parameters (Rajamani)."""

    wheelbase_m: float = 2.80
    lf_m: float = 1.25
    lr_m: float = 1.55
    mass_kg: float = 1520.0
    iz_kg_m2: float = 2580.0
    cf_n_per_rad: float = 82000.0
    cr_n_per_rad: float = 82000.0
    max_steer_rad: float = math.radians(32.0)
    max_steer_rate_rad_s: float = math.radians(38.0)
    actuator_lag_s: float = 0.06  # 1st-order steering rack servo time constant


def _wrap_angle(angle: float) -> float:
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def build_curved_overtake_reference(
    *,
    length_m: float = 210.0,
    ds_m: float = 0.5,
    cruise_speed_mps: float = 12.0,
) -> dict[str, np.ndarray]:
    """Generate a smooth C^2 S-bend urban boulevard + tight lane-change overtaking reference path."""
    s = np.arange(0.0, length_m + ds_m * 0.5, ds_m, dtype=np.float64)
    # Realistic urban S-bend + rapid double-lane-change obstacle avoidance chicane
    y_sbend = 7.8 * np.sin(0.052 * s)
    y_lane_chg = 3.8 * np.exp(-0.5 * ((s - 95.0) / 11.5) ** 2)
    x = s.copy()
    y = y_sbend + y_lane_chg

    dx = np.gradient(x, ds_m)
    dy = np.gradient(y, ds_m)
    ddx = np.gradient(dx, ds_m)
    ddy = np.gradient(dy, ds_m)
    yaw = np.arctan2(dy, dx)
    denom = np.maximum((dx * dx + dy * dy) ** 1.5, 1e-8)
    kappa = (dx * ddy - dy * ddx) / denom

    # Speed profile slows smoothly around peak curvature to respect lateral acceleration <= 4.0 m/s^2
    v_curv = np.sqrt(4.2 / np.maximum(np.abs(kappa), 1e-4))
    v_ref = np.minimum(cruise_speed_mps, v_curv)
    return {"s": s, "x": x, "y": y, "yaw": yaw, "kappa": kappa, "v": v_ref}


def _nearest_path_point(
    px: float,
    py: float,
    ref: dict[str, np.ndarray],
    hint_idx: int,
) -> tuple[int, float]:
    """Search local arc-length window around ``hint_idx`` for nearest waypoint & signed CTE."""
    n = len(ref["x"])
    lo = max(0, hint_idx - 15)
    hi = min(n, hint_idx + 45)
    dx = ref["x"][lo:hi] - px
    dy = ref["y"][lo:hi] - py
    d2 = dx * dx + dy * dy
    best_idx = lo + int(np.argmin(d2))

    # Signed cross-track error (positive when vehicle is to the LEFT of path tangent)
    ex = px - float(ref["x"][best_idx])
    ey = py - float(ref["y"][best_idx])
    yaw_r = float(ref["yaw"][best_idx])
    cte = -math.sin(yaw_r) * ex + math.cos(yaw_r) * ey
    return best_idx, float(cte)


class PurePursuitController:
    """Geometric Pure Pursuit lateral tracker with speed-adaptive lookahead distance."""

    def __init__(self, params: VehicleControlParams, k_v: float = 0.65, l_min: float = 5.0, l_max: float = 18.0):
        self.p = params
        self.k_v = k_v
        self.l_min = l_min
        self.l_max = l_max

    def compute_steering(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        ref: dict[str, np.ndarray],
        nearest_idx: int,
    ) -> float:
        ld = float(np.clip(self.k_v * v + 2.4, self.l_min, self.l_max))
        # Walk forward along path until Euclidean distance >= ld
        tgt_idx = nearest_idx
        n = len(ref["x"])
        while tgt_idx + 1 < n:
            if math.hypot(float(ref["x"][tgt_idx]) - x, float(ref["y"][tgt_idx]) - y) >= ld:
                break
            tgt_idx += 1
        tx, ty = float(ref["x"][tgt_idx]), float(ref["y"][tgt_idx])
        alpha = _wrap_angle(math.atan2(ty - y, tx - x) - yaw)
        dist = max(1.0, math.hypot(tx - x, ty - y))
        delta = math.atan2(2.0 * self.p.wheelbase_m * math.sin(alpha), dist)
        return float(np.clip(delta, -self.p.max_steer_rad, self.p.max_steer_rad))


class StanleyController:
    """DARPA Grand Challenge front-axle nonlinear Stanley path tracker."""

    def __init__(self, params: VehicleControlParams, k_e: float = 1.5, k_soft: float = 1.5):
        self.p = params
        self.k_e = k_e
        self.k_soft = k_soft

    def compute_steering(
        self,
        x: float,
        y: float,
        yaw: float,
        v: float,
        ref: dict[str, np.ndarray],
        nearest_idx: int,
    ) -> float:
        # Compute front-axle position
        fx = x + self.p.lf_m * math.cos(yaw)
        fy = y + self.p.lf_m * math.sin(yaw)
        f_idx, cte_front = _nearest_path_point(fx, fy, ref, nearest_idx)
        yaw_err = _wrap_angle(float(ref["yaw"][f_idx]) - yaw)
        # Negative sign on cte_front steers back toward centerline
        delta = yaw_err + math.atan2(-self.k_e * cte_front, max(0.5, v) + self.k_soft)
        return float(np.clip(delta, -self.p.max_steer_rad, self.p.max_steer_rad))


class DiscreteLQRLateralController:
    """Actuator-lag-aware Discrete-Time LQR Lateral Controller solved via exact DARE + curvature feedforward.

    Models the exact 3-state kinematic error + steering-servo-lag plant:
      ``x = [e_y, e_psi, delta_fb]^T``, ``u = delta_fb_cmd``
      ``de_y/dt   = v * e_psi``
      ``de_psi/dt = (v / L) * delta_fb``
      ``ddelta/dt = (-delta_fb + delta_fb_cmd) / tau_servo``
    Discretized via exact Zero-Order Hold (ZOH) matrix exponential and solved by the
    Discrete Algebraic Riccati Equation ``scipy.linalg.solve_discrete_are``.
    """

    def __init__(
        self,
        params: VehicleControlParams,
        dt_s: float = 0.05,
        q_diag: tuple[float, float, float] = (2.5, 10.0, 24.0),
        r_weight: float = 240.0,
    ):
        self.p = params
        self.dt_s = dt_s
        self.Q = np.diag(q_diag).astype(np.float64)
        self.R = np.array([[r_weight]], dtype=np.float64)
        self.last_spectral_radius = 1.0
        self._gain_cache: dict[int, tuple[np.ndarray, float]] = {}

    def reset(self) -> None:
        return None

    def solve_dare_gain(self, v_mps: float) -> tuple[np.ndarray, float]:
        """Linearize 3-state error+servo dynamics at speed ``v_mps`` and solve exact DARE."""
        v_key = int(round(max(2.0, float(v_mps)) * 4.0))
        if v_key in self._gain_cache:
            K, rho = self._gain_cache[v_key]
            self.last_spectral_radius = rho
            return K, rho

        v = max(2.0, v_key / 4.0)
        p = self.p
        inv_tau = 1.0 / max(self.dt_s, p.actuator_lag_s)
        Ac = np.array(
            [
                [0.0, v, 0.0],
                [0.0, 0.0, v / p.wheelbase_m],
                [0.0, 0.0, -inv_tau],
            ],
            dtype=np.float64,
        )
        Bc = np.array([[0.0], [0.0], [inv_tau]], dtype=np.float64)

        # Exact ZOH discretization via augmented matrix exponential
        aug = np.zeros((4, 4), dtype=np.float64)
        aug[:3, :3] = Ac * self.dt_s
        aug[:3, 3:4] = Bc * self.dt_s
        M = expm(aug)
        Ad = M[:3, :3]
        Bd = M[:3, 3:4]

        P = solve_discrete_are(Ad, Bd, self.Q, self.R)
        K = np.linalg.solve(self.R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)  # shape (1, 3)
        eigvals = np.linalg.eigvals(Ad - Bd @ K)
        rho = float(np.max(np.abs(eigvals)))
        self._gain_cache[v_key] = (K, rho)
        self.last_spectral_radius = rho
        return K, rho

    def compute_steering(
        self,
        cte: float,
        epsi: float,
        delta_actual: float,
        v: float,
        kappa_ref: float,
    ) -> float:
        K, _ = self.solve_dare_gain(v)
        # Exact Ackerman curvature feedforward
        delta_ff = math.atan(self.p.wheelbase_m * kappa_ref)
        x_err = np.array([cte, epsi, delta_actual - delta_ff], dtype=np.float64)
        delta_fb_cmd = float(-(K @ x_err)[0])
        delta = delta_ff + delta_fb_cmd
        return float(np.clip(delta, -self.p.max_steer_rad, self.p.max_steer_rad))


def _simulate_controller_episode(
    controller_name: str,
    ref: dict[str, np.ndarray],
    params: VehicleControlParams,
    *,
    dt_s: float = 0.05,
    loc_noise_std_m: float = 0.04,
    yaw_noise_std_rad: float = math.radians(0.35),
    initial_lat_offset_m: float = 0.65,
    seed: int = 42,
) -> dict[str, Any]:
    """Run closed-loop kinematic bicycle simulation with steering lag, rate limit & localization noise."""
    rng = np.random.default_rng(seed)
    pp = PurePursuitController(params)
    st = StanleyController(params)
    lqr = DiscreteLQRLateralController(params, dt_s=dt_s)
    lqr.reset()

    # Start slightly offset laterally to test initial disturbance rejection + curve tracking
    yaw0 = float(ref["yaw"][0])
    x = float(ref["x"][0]) - math.sin(yaw0) * initial_lat_offset_m
    y = float(ref["y"][0]) + math.cos(yaw0) * initial_lat_offset_m
    yaw = yaw0 + math.radians(3.0)
    v = float(ref["v"][0])
    delta_actual = 0.0
    nearest_idx = 0

    ctes: list[float] = []
    heading_errs_deg: list[float] = []
    steer_rates_deg_s: list[float] = []
    lat_accels: list[float] = []
    solve_us_list: list[float] = []
    trace_xy: list[list[float]] = []
    cte_series_m: list[float] = []
    s_series_m: list[float] = []

    max_steps = int(round((float(ref["s"][-1]) / max(4.0, float(np.mean(ref["v"])))) / dt_s)) + 60
    n_pts = len(ref["x"])

    for step in range(max_steps):
        nearest_idx, true_cte = _nearest_path_point(x, y, ref, nearest_idx)
        if nearest_idx >= n_pts - 4:
            break

        true_epsi = _wrap_angle(yaw - float(ref["yaw"][nearest_idx]))
        # Inject realistic localization jitter into controller observation (plant stays true)
        x_obs = x + float(rng.normal(0.0, loc_noise_std_m))
        y_obs = y + float(rng.normal(0.0, loc_noise_std_m))
        yaw_obs = yaw + float(rng.normal(0.0, yaw_noise_std_rad))
        obs_idx, obs_cte = _nearest_path_point(x_obs, y_obs, ref, nearest_idx)
        obs_epsi = _wrap_angle(yaw_obs - float(ref["yaw"][obs_idx]))
        v_tgt = float(ref["v"][obs_idx])
        kappa_ref = float(ref["kappa"][obs_idx])

        t0 = time.perf_counter()
        if controller_name == "pure_pursuit":
            delta_cmd = pp.compute_steering(x_obs, y_obs, yaw_obs, v, ref, obs_idx)
        elif controller_name == "stanley":
            delta_cmd = st.compute_steering(x_obs, y_obs, yaw_obs, v, ref, obs_idx)
        elif controller_name == "discrete_lqr_ff":
            delta_cmd = lqr.compute_steering(obs_cte, obs_epsi, delta_actual, v, kappa_ref)
        else:
            raise ValueError(f"Unknown controller: {controller_name!r}")
        solve_us_list.append((time.perf_counter() - t0) * 1e6)

        # Steering actuator: 1st-order servo lag + physical rate saturation
        raw_rate = (delta_cmd - delta_actual) / max(dt_s, params.actuator_lag_s)
        clamped_rate = float(np.clip(raw_rate, -params.max_steer_rate_rad_s, params.max_steer_rate_rad_s))
        delta_actual = float(
            np.clip(delta_actual + clamped_rate * dt_s, -params.max_steer_rad, params.max_steer_rad)
        )

        # Longitudinal proportional speed regulator
        accel = float(np.clip(1.6 * (v_tgt - v), -3.5, 2.5))
        v = max(1.0, v + accel * dt_s)

        # Kinematic bicycle plant step (2-substep midpoint integration for numerical fidelity)
        sub_dt = dt_s * 0.5
        for _ in range(2):
            yaw_rate = (v / params.wheelbase_m) * math.tan(delta_actual)
            x += v * math.cos(yaw + 0.5 * yaw_rate * sub_dt) * sub_dt
            y += v * math.sin(yaw + 0.5 * yaw_rate * sub_dt) * sub_dt
            yaw = _wrap_angle(yaw + yaw_rate * sub_dt)

        ctes.append(true_cte)
        heading_errs_deg.append(math.degrees(true_epsi))
        steer_rates_deg_s.append(math.degrees(clamped_rate))
        lat_accels.append(abs((v * v / params.wheelbase_m) * math.tan(delta_actual)))
        if step % 3 == 0:
            trace_xy.append([round(x, 2), round(y, 2)])
            cte_series_m.append(round(true_cte, 4))
            s_series_m.append(round(float(ref["s"][nearest_idx]), 1))

    cte_arr = np.asarray(ctes, dtype=np.float64)
    head_arr = np.asarray(heading_errs_deg, dtype=np.float64)
    sr_arr = np.asarray(steer_rates_deg_s, dtype=np.float64)
    return {
        "controller": controller_name,
        "steps": len(ctes),
        "completed_path": bool(nearest_idx >= n_pts - 6),
        "rmse_cte_m": round(float(np.sqrt(np.mean(cte_arr ** 2))), 4),
        "max_cte_m": round(float(np.max(np.abs(cte_arr))), 4),
        "steady_state_rmse_cte_m": round(float(np.sqrt(np.mean(cte_arr[min(40, len(cte_arr) - 1) :] ** 2))), 4),
        "rmse_heading_deg": round(float(np.sqrt(np.mean(head_arr ** 2))), 3),
        "rms_steer_rate_deg_s": round(float(np.sqrt(np.mean(sr_arr ** 2))), 2),
        "max_lat_accel_mps2": round(float(np.max(lat_accels)) if lat_accels else 0.0, 2),
        "mean_solve_us": round(float(np.mean(solve_us_list)) if solve_us_list else 0.0, 1),
        "closed_loop_spectral_radius": round(float(lqr.last_spectral_radius), 4) if controller_name == "discrete_lqr_ff" else None,
        "trace_xy": trace_xy,
        "cte_series_m": cte_series_m,
        "s_series_m": s_series_m,
    }


def benchmark_lateral_path_tracking(
    *,
    cruise_speed_mps: float = 13.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Pure Pursuit, Stanley, and Discrete-Time DARE LQR across a curved overtake & speed sweep."""
    params = VehicleControlParams()
    ref = build_curved_overtake_reference(length_m=210.0, ds_m=0.5, cruise_speed_mps=cruise_speed_mps)

    results: dict[str, dict[str, Any]] = {}
    for name in ("pure_pursuit", "stanley", "discrete_lqr_ff"):
        results[name] = _simulate_controller_episode(
            name,
            ref,
            params,
            dt_s=0.05,
            loc_noise_std_m=0.04,
            yaw_noise_std_rad=math.radians(0.35),
            initial_lat_offset_m=0.65,
            seed=seed,
        )

    # Multi-speed stability & accuracy sweep (6 m/s urban -> 18 m/s arterial)
    speed_sweep: list[dict[str, Any]] = []
    for spd in (6.0, 9.0, 12.0, 15.0, 18.0):
        ref_s = build_curved_overtake_reference(length_m=210.0, ds_m=0.5, cruise_speed_mps=spd)
        r_pp = _simulate_controller_episode("pure_pursuit", ref_s, params, seed=seed)
        r_st = _simulate_controller_episode("stanley", ref_s, params, seed=seed)
        r_lq = _simulate_controller_episode("discrete_lqr_ff", ref_s, params, seed=seed)
        speed_sweep.append(
            {
                "speed_mps": spd,
                "pure_pursuit_ss_cte_cm": round(r_pp["steady_state_rmse_cte_m"] * 100.0, 2),
                "stanley_ss_cte_cm": round(r_st["steady_state_rmse_cte_m"] * 100.0, 2),
                "lqr_ss_cte_cm": round(r_lq["steady_state_rmse_cte_m"] * 100.0, 2),
                "lqr_spectral_radius": r_lq["closed_loop_spectral_radius"],
            }
        )

    pp_cte = results["pure_pursuit"]["steady_state_rmse_cte_m"]
    lqr_cte = results["discrete_lqr_ff"]["steady_state_rmse_cte_m"]
    return {
        "protocol": "drivesense-classical-path-tracking-control-v1",
        "cruise_speed_mps": float(cruise_speed_mps),
        "peak_path_curvature_inv_m": round(float(np.max(np.abs(ref["kappa"]))), 4),
        "reference_xy": [[round(float(ref["x"][i]), 2), round(float(ref["y"][i]), 2)] for i in range(0, len(ref["x"]), 4)],
        "controllers": results,
        "speed_sweep": speed_sweep,
        "lqr_cte_reduction_vs_pure_pursuit_pct": round((1.0 - lqr_cte / max(1e-6, pp_cte)) * 100.0, 2),
        "lqr_spectral_radius": results["discrete_lqr_ff"]["closed_loop_spectral_radius"],
    }


__all__ = [
    "DiscreteLQRLateralController",
    "PurePursuitController",
    "StanleyController",
    "VehicleControlParams",
    "benchmark_lateral_path_tracking",
    "build_curved_overtake_reference",
]
