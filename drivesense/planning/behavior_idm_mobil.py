"""Hierarchical Autonomous Driving Behavior FSM + IDM + MOBIL + Quintic + DARE LQR Simulator.

Textbook Computer-Science autonomous driving decision-making and coupled motion control
simulator on a 3-lane urban arterial with interacting multi-vehicle traffic and an occluded
crosswalk pedestrian (naturally bridging AD decision/control with microscopic ITS modeling):

  1. **6-State Behavior FSM**: ``LANE_KEEP``, ``PREPARE_LEFT``, ``PREPARE_RIGHT``,
     ``LANE_CHANGE``, ``YIELD_VRU``, ``EMERGENCY_BRAKE`` with hysteresis cooldowns.
  2. **IDM Longitudinal Car-Following** (Treiber et al. 2000) coupled with a
     **2-State Kalman Perception Tracker** vs. raw noisy sensor estimates.
  3. **MOBIL Tactical Lane-Change Policy** (Kesting et al. 2007): checks strict rear-follower
     safety deceleration (``a_new >= -b_safe``) and politeness-weighted net acceleration gain.
  4. **C^2 Quintic Polynomial Lateral Trajectory + Discrete-Time DARE LQR Steering**:
     ``y(tau) = y0 + dy * (10 tau^3 - 15 tau^4 + 6 tau^5)`` with zero boundary velocity/accel.
  5. **4-Stack Coupled Ablation** across 30 s (300 steps at 10 Hz):
       - ``raw_noisy_reactive`` (raw noisy detections + lane-keep + reactive AEB)
       - ``kf_lane_keep_idm`` (Kalman-tracked + lane-keep IDM, no overtaking)
       - ``kf_fsm_mobil_lqr`` (Kalman + FSM + MOBIL + Quintic + DARE LQR)
       - ``coop_v2i_fsm_mobil_lqr`` (full stack + V2I crosswalk early warning)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.linalg import solve_discrete_are


LANE_WIDTH_M = 3.5
LANE_CENTERS_M = (-LANE_WIDTH_M, 0.0, LANE_WIDTH_M)  # lane 0 (right), lane 1 (center), lane 2 (left)
CROSSWALK_X_M = 228.0
STOP_LINE_X_M = 221.5


@dataclass(frozen=True)
class IDMParams:
    v0: float = 15.0        # desired speed (m/s)
    t_headway: float = 1.3  # desired time headway (s)
    s0: float = 2.5         # minimum standstill bumper gap (m)
    a_max: float = 2.2      # comfortable max acceleration (m/s^2)
    b_comf: float = 2.4     # comfortable deceleration (m/s^2)
    delta: float = 4.0      # free-road acceleration exponent


@dataclass(frozen=True)
class MOBILParams:
    politeness: float = 0.25
    b_safe: float = 3.2         # max safe deceleration imposed on new follower (m/s^2)
    a_threshold: float = 0.25   # minimum net utility gain to initiate lane change (m/s^2)
    min_front_gap_m: float = 7.5
    min_rear_gap_m: float = 9.0
    cooldown_s: float = 2.4
    lc_duration_s: float = 3.0


def idm_acceleration(
    v: float,
    gap_m: float | None,
    lead_v: float | None,
    params: IDMParams = IDMParams(),
) -> float:
    """Compute classical Intelligent Driver Model (IDM) longitudinal acceleration (m/s^2)."""
    v_clamped = max(0.0, float(v))
    free_term = 1.0 - (v_clamped / max(params.v0, 0.5)) ** params.delta
    if gap_m is None or lead_v is None or gap_m > 120.0:
        return float(np.clip(params.a_max * free_term, -6.5, params.a_max))
    dv = v_clamped - float(lead_v)
    s_star = params.s0 + max(
        0.0,
        v_clamped * params.t_headway + (v_clamped * dv) / (2.0 * math.sqrt(params.a_max * params.b_comf)),
    )
    eff_gap = max(0.35, float(gap_m))
    acc = params.a_max * (free_term - (s_star / eff_gap) ** 2)
    return float(np.clip(acc, -7.5, params.a_max))


def quintic_lane_change(tau: float, y_start: float, y_end: float, duration_s: float) -> tuple[float, float, float]:
    """C^2 quintic lateral trajectory ``(y, vy, ay)`` with zero boundary slope and curvature."""
    u = float(np.clip(tau / max(duration_s, 1e-6), 0.0, 1.0))
    dy = y_end - y_start
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    ds = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / max(duration_s, 1e-6)
    dds = (60.0 * u - 180.0 * u**2 + 120.0 * u**3) / max(duration_s**2, 1e-6)
    return y_start + dy * s, dy * ds, dy * dds


def _dare_lqr_gain(v: float, dt: float, wheelbase_m: float = 2.8) -> np.ndarray:
    """Discrete-time LQR lateral feedback gain ``K`` for error state ``[e_y, e_yaw]``."""
    v_eff = max(2.5, float(v))
    a_mat = np.array([[1.0, v_eff * dt], [0.0, 1.0]], dtype=np.float64)
    b_mat = np.array([[0.5 * (v_eff**2) * (dt**2) / wheelbase_m], [v_eff * dt / wheelbase_m]], dtype=np.float64)
    q_mat = np.diag([4.5, 2.2])
    r_mat = np.array([[1.2]], dtype=np.float64)
    p_mat = solve_discrete_are(a_mat, b_mat, q_mat, r_mat)
    k_mat = np.linalg.solve(r_mat + b_mat.T @ p_mat @ b_mat, b_mat.T @ p_mat @ a_mat)
    return k_mat[0]


@dataclass
class BackgroundVehicle:
    vid: int
    lane: int
    x: float
    v: float
    v_des: float
    length: float = 4.6
    is_bus: bool = False


@dataclass
class TrackEstimate:
    x: float
    v: float
    p: np.ndarray = field(default_factory=lambda: np.diag([1.5, 1.5]))


def _init_traffic_scenario(seed: int = 19) -> list[BackgroundVehicle]:
    """Create a realistic 3-lane arterial with a slow bus ahead of Ego + staggered passing traffic."""
    rng = np.random.default_rng(seed)
    vehicles = [
        # Slow urban bus blocking Ego's center lane (lane 1) -> forces tactical MOBIL overtake
        BackgroundVehicle(1, lane=1, x=46.0, v=6.2, v_des=6.2, length=10.5, is_bus=True),
        BackgroundVehicle(2, lane=1, x=138.0, v=11.5, v_des=12.0, length=4.6),
        BackgroundVehicle(3, lane=1, x=265.0, v=12.0, v_des=12.5, length=4.6),
        # Left passing lane (lane 2): fast cars with safe merge windows between them
        BackgroundVehicle(4, lane=2, x=-14.0, v=14.0, v_des=14.4, length=4.5),
        BackgroundVehicle(5, lane=2, x=96.0, v=13.8, v_des=14.2, length=4.6),
        BackgroundVehicle(6, lane=2, x=178.0, v=14.2, v_des=14.5, length=4.5),
        BackgroundVehicle(7, lane=2, x=280.0, v=13.5, v_des=14.0, length=4.6),
        # Right lane (lane 0): medium-speed urban cars
        BackgroundVehicle(8, lane=0, x=22.0, v=10.6, v_des=11.0, length=4.6),
        BackgroundVehicle(9, lane=0, x=88.0, v=10.8, v_des=11.2, length=4.6),
        BackgroundVehicle(10, lane=0, x=156.0, v=10.2, v_des=10.8, length=4.8),
        BackgroundVehicle(11, lane=0, x=250.0, v=11.0, v_des=11.2, length=4.6),
        # Trailing vehicle behind Ego in center lane
        BackgroundVehicle(12, lane=1, x=-28.0, v=12.2, v_des=13.2, length=4.5),
    ]
    # Small seed-dependent position/speed jitter for multi-seed robustness
    for veh in vehicles:
        if not veh.is_bus:
            veh.x += float(rng.uniform(-2.0, 2.0))
            veh.v = max(5.0, veh.v + float(rng.uniform(-0.4, 0.4)))
    return vehicles


def _neighbors_in_lane(
    ego_x: float,
    ego_len: float,
    lane: int,
    estimates: dict[int, tuple[int, float, float, float]],
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Find closest (lead_gap_m, lead_v) and (rear_gap_m, rear_v) in ``lane``."""
    lead_best: tuple[float, float] | None = None
    rear_best: tuple[float, float] | None = None
    for _, (v_lane, vx, vv, vlen) in estimates.items():
        if v_lane != lane:
            continue
        dx = vx - ego_x
        if dx >= 0.0:
            gap = dx - 0.5 * (ego_len + vlen)
            if lead_best is None or gap < lead_best[0]:
                lead_best = (gap, vv)
        else:
            gap = (-dx) - 0.5 * (ego_len + vlen)
            if rear_best is None or gap < rear_best[0]:
                rear_best = (gap, vv)
    return lead_best, rear_best


def simulate_ad_behavior_episode(
    mode: str,
    *,
    duration_s: float = 28.0,
    dt: float = 0.1,
    seed: int = 19,
) -> dict[str, Any]:
    """Run one closed-loop 3-lane urban episode under one of the 4 AD behavior/perception stacks."""
    valid_modes = ("raw_noisy_reactive", "kf_lane_keep_idm", "kf_fsm_mobil_lqr", "coop_v2i_fsm_mobil_lqr")
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {valid_modes}")

    use_kf = mode != "raw_noisy_reactive"
    enable_mobil = mode in ("kf_fsm_mobil_lqr", "coop_v2i_fsm_mobil_lqr")
    use_v2i_vru = mode == "coop_v2i_fsm_mobil_lqr"

    rng = np.random.default_rng(seed)
    vehicles = _init_traffic_scenario(seed=seed)
    idm_ego = IDMParams(v0=14.8, t_headway=1.25, s0=2.8, a_max=2.2, b_comf=2.4)
    idm_bg = IDMParams(v0=14.0, t_headway=1.35, s0=2.6, a_max=1.8, b_comf=2.2)
    mobil = MOBILParams()

    # Ego bicycle state: x, y, yaw, v, a_prev
    ego_x, ego_y, ego_yaw, ego_v = 0.0, LANE_CENTERS_M[1], 0.0, 12.0
    ego_len = 4.6
    wheelbase = 2.8
    cur_lane = 1
    target_lane = 1
    fsm_state = "LANE_KEEP"
    lc_active = False
    lc_elapsed = 0.0
    lc_y0 = ego_y
    lc_y1 = ego_y
    last_lc_end_t = -10.0
    a_prev = 0.0

    # Crosswalk pedestrian steps out when Ego approaches crosswalk region so EVERY stack genuinely meets the VRU!
    vru_triggered = False
    vru_y = -6.0
    vru_vy = 1.45
    vru_active = False

    # Per-vehicle 2-state Kalman filters (x, v)
    kfs: dict[int, TrackEstimate] = {veh.vid: TrackEstimate(x=veh.x, v=veh.v) for veh in vehicles}
    f_kf = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    q_kf = np.diag([0.04, 0.25])
    r_kf = np.diag([1.6 ** 2, 1.3 ** 2])

    steps = int(round(duration_s / dt))
    state_counts: dict[str, int] = {}
    speeds: list[float] = []
    accels: list[float] = []
    jerks: list[float] = []
    cte_vals: list[float] = []
    min_veh_gap = float("inf")
    min_vru_dist = float("inf")
    collisions = 0
    emergency_brake_steps = 0
    phantom_brake_events = 0
    lane_changes_completed = 0
    trace: list[dict[str, Any]] = []

    for step in range(steps):
        t = step * dt

        # Trigger crosswalk pedestrian dynamically when Ego reaches 56 m before crosswalk
        if not vru_triggered and ego_x >= CROSSWALK_X_M - 56.0:
            vru_triggered = True
            vru_active = True
            vru_y = -5.6
        if vru_active:
            vru_y += vru_vy * dt
            if vru_y > 6.5:
                vru_active = False

        # 1. Perception update (noisy sensor measurements -> raw OR Kalman-filtered estimates)
        estimates: dict[int, tuple[int, float, float, float]] = {}
        for veh in vehicles:
            if abs(veh.x - ego_x) > 95.0:
                continue
            # Occasional detector range glitch (3.5% false-close measurement spike on raw perception)
            glitch = -5.2 if (rng.random() < 0.035 and (veh.x - ego_x) > 8.0 and veh.lane == cur_lane) else 0.0
            meas_x = veh.x + float(rng.normal(0.0, 1.35)) + glitch
            meas_v = max(0.0, veh.v + float(rng.normal(0.0, 1.25)))

            if use_kf:
                tr = kfs[veh.vid]
                # Predict
                x_pred = tr.x + tr.v * dt
                v_pred = tr.v
                p_pred = f_kf @ tr.p @ f_kf.T + q_kf
                # Mahalanobis innovation gate rejects single-frame false-close glitches!
                innov = np.array([meas_x - x_pred, meas_v - v_pred], dtype=np.float64)
                s_mat = p_pred + r_kf
                d2 = float(innov @ np.linalg.solve(s_mat, innov))
                if d2 <= 9.21:  # chi2(2, 0.99)
                    k_gain = p_pred @ np.linalg.inv(s_mat)
                    upd = np.array([x_pred, v_pred]) + k_gain @ innov
                    tr.x, tr.v = float(upd[0]), max(0.0, float(upd[1]))
                    tr.p = (np.eye(2) - k_gain) @ p_pred
                else:
                    tr.x, tr.v, tr.p = x_pred, v_pred, p_pred
                estimates[veh.vid] = (veh.lane, tr.x, tr.v, veh.length)
            else:
                estimates[veh.vid] = (veh.lane, meas_x, meas_v, veh.length)

        # 2. VRU visibility check (occluded curbside van blocks onboard view until 26 m before crosswalk)
        vru_dist_x = CROSSWALK_X_M - ego_x
        vru_in_corridor = vru_active and (-4.8 <= vru_y <= 4.8) and (vru_dist_x > -1.5)
        vru_sight_range = 60.0 if use_v2i_vru else 25.5
        vru_detected = vru_in_corridor and (vru_dist_x <= vru_sight_range)

        # 3. Behavior FSM + MOBIL tactical lane-change decision
        lead_cur, rear_cur = _neighbors_in_lane(ego_x, ego_len, cur_lane, estimates)
        a_cur = idm_acceleration(ego_v, lead_cur[0] if lead_cur else None, lead_cur[1] if lead_cur else None, idm_ego)

        # Advance any already-committed lateral lane change cleanly (never snap lateral reference mid-maneuver)
        if lc_active:
            lc_elapsed += dt
            if lc_elapsed >= mobil.lc_duration_s:
                cur_lane = target_lane
                lc_active = False
                last_lc_end_t = t
                lane_changes_completed += 1
                if fsm_state == "LANE_CHANGE":
                    fsm_state = "LANE_KEEP"

        if vru_detected and (STOP_LINE_X_M - ego_x) > -1.0:
            dist_to_stop = max(0.6, STOP_LINE_X_M - ego_x)
            req_decel = (ego_v ** 2) / (2.0 * dist_to_stop)
            if req_decel > 3.8:
                fsm_state = "EMERGENCY_BRAKE"
            else:
                fsm_state = "YIELD_VRU"
        elif fsm_state in ("YIELD_VRU", "EMERGENCY_BRAKE") and not vru_detected:
            fsm_state = "LANE_CHANGE" if lc_active else "LANE_KEEP"

        if enable_mobil and not lc_active and fsm_state == "LANE_KEEP" and (t - last_lc_end_t) >= mobil.cooldown_s and vru_dist_x > 62.0:
            # Evaluate MOBIL utility for candidate adjacent lanes (prefer left overtaking lane 2, else right lane 0)
            best_cand: tuple[float, int] | None = None
            for cand_lane in (cur_lane + 1, cur_lane - 1):
                if not (0 <= cand_lane <= 2):
                    continue
                lead_n, rear_n = _neighbors_in_lane(ego_x, ego_len, cand_lane, estimates)
                if lead_n is not None and lead_n[0] < mobil.min_front_gap_m:
                    continue
                if rear_n is not None and rear_n[0] < mobil.min_rear_gap_m:
                    continue
                a_ego_new = idm_acceleration(ego_v, lead_n[0] if lead_n else None, lead_n[1] if lead_n else None, idm_ego)
                if rear_n is not None:
                    old_gap_rear = (rear_n[0] + ego_len + (lead_n[0] if lead_n else 60.0))
                    a_n_old = idm_acceleration(rear_n[1], old_gap_rear, lead_n[1] if lead_n else None, idm_bg)
                    a_n_new = idm_acceleration(rear_n[1], rear_n[0], ego_v, idm_bg)
                else:
                    a_n_old, a_n_new = 0.0, 0.0
                if a_n_new < -mobil.b_safe:
                    continue
                if rear_cur is not None:
                    a_o_old = idm_acceleration(rear_cur[1], rear_cur[0], ego_v, idm_bg)
                    vacated_gap = rear_cur[0] + ego_len + (lead_cur[0] if lead_cur else 60.0)
                    a_o_new = idm_acceleration(rear_cur[1], vacated_gap, lead_cur[1] if lead_cur else None, idm_bg)
                else:
                    a_o_old, a_o_new = 0.0, 0.0
                utility = (a_ego_new - a_cur) + mobil.politeness * ((a_n_new - a_n_old) + (a_o_new - a_o_old))
                if utility > mobil.a_threshold and (best_cand is None or utility > best_cand[0]):
                    best_cand = (utility, cand_lane)

            if best_cand is not None:
                target_lane = best_cand[1]
                lc_y0 = ego_y
                lc_y1 = LANE_CENTERS_M[target_lane]
                lc_elapsed = 0.0
                lc_active = True
                fsm_state = "LANE_CHANGE"

        # 4. Longitudinal acceleration command
        if fsm_state == "YIELD_VRU":
            dist_to_stop = max(0.5, STOP_LINE_X_M - ego_x)
            # Smooth comfortable deceleration profile for early-warned crosswalk VRU
            a_vru = -min(2.8, (ego_v ** 2) / (2.0 * dist_to_stop) + 0.12) if ego_v > 0.15 else -0.4
            a_cmd = min(a_cur, a_vru)
        elif fsm_state == "EMERGENCY_BRAKE":
            dist_to_stop = max(0.4, STOP_LINE_X_M - ego_x)
            a_cmd = -min(7.5, max(4.8, (ego_v ** 2) / (2.0 * dist_to_stop) + 0.5))
            emergency_brake_steps += 1
        elif lc_active:
            lead_t, _ = _neighbors_in_lane(ego_x, ego_len, target_lane, estimates)
            a_t = idm_acceleration(ego_v, lead_t[0] if lead_t else None, lead_t[1] if lead_t else None, idm_ego)
            a_cmd = min(a_cur, a_t) if lc_elapsed < 0.45 * mobil.lc_duration_s else a_t
        else:
            a_cmd = a_cur
            if lead_cur is not None and (ego_v - lead_cur[1]) > 0.5:
                ttc = max(0.05, lead_cur[0]) / max(ego_v - lead_cur[1], 0.1)
                if ttc < 1.55 or lead_cur[0] < 4.0:
                    a_cmd = min(a_cmd, -5.8)
                    emergency_brake_steps += 1
            # Detect phantom hard braking caused by raw noisy range glitch despite >10 m real gap
            if a_cmd < -3.5 and not vru_detected:
                true_same = [v.x - ego_x - 0.5 * (ego_len + v.length) for v in vehicles if v.lane == cur_lane and v.x > ego_x]
                if true_same and min(true_same) > 9.5:
                    phantom_brake_events += 1

        # 5. Lateral reference (Quintic spline while lc_active, else lane center) + DARE LQR steering
        if lc_active:
            y_ref, vy_ref, _ = quintic_lane_change(lc_elapsed, lc_y0, lc_y1, mobil.lc_duration_s)
            yaw_ref = math.atan2(vy_ref, max(ego_v, 2.0))
        else:
            y_ref = LANE_CENTERS_M[cur_lane]
            yaw_ref = 0.0

        e_y = ego_y - y_ref
        e_yaw = math.atan2(math.sin(ego_yaw - yaw_ref), math.cos(ego_yaw - yaw_ref))
        k_lqr = _dare_lqr_gain(ego_v, dt, wheelbase)
        steer = float(np.clip(-(k_lqr[0] * e_y + k_lqr[1] * e_yaw), -0.42, 0.42))

        # 6. Kinematic bicycle integration for Ego
        ego_v = max(0.0, ego_v + a_cmd * dt)
        ego_x += ego_v * math.cos(ego_yaw) * dt
        ego_y += ego_v * math.sin(ego_yaw) * dt
        ego_yaw += (ego_v / wheelbase) * math.tan(steer) * dt
        ego_yaw = math.atan2(math.sin(ego_yaw), math.cos(ego_yaw))

        # 7. Background traffic IDM step
        for veh in vehicles:
            lead_bg_gap = None
            lead_bg_v = None
            for other in vehicles:
                if other.vid == veh.vid or other.lane != veh.lane or other.x <= veh.x:
                    continue
                g = (other.x - veh.x) - 0.5 * (veh.length + other.length)
                if lead_bg_gap is None or g < lead_bg_gap:
                    lead_bg_gap, lead_bg_v = g, other.v
            # Also yield to Ego if Ego is in veh's lane directly ahead
            if abs(ego_y - LANE_CENTERS_M[veh.lane]) < 1.5 and ego_x > veh.x:
                g_e = (ego_x - veh.x) - 0.5 * (veh.length + ego_len)
                if lead_bg_gap is None or g_e < lead_bg_gap:
                    lead_bg_gap, lead_bg_v = g_e, ego_v
            p_v = IDMParams(v0=veh.v_des, t_headway=1.35, s0=2.6, a_max=1.6, b_comf=2.2)
            a_v = idm_acceleration(veh.v, lead_bg_gap, lead_bg_v, p_v)
            veh.v = max(0.0, veh.v + a_v * dt)
            veh.x += veh.v * dt

        # 8. Ground-truth safety & comfort telemetry
        state_counts[fsm_state] = state_counts.get(fsm_state, 0) + 1
        speeds.append(ego_v)
        accels.append(a_cmd)
        jerks.append((a_cmd - a_prev) / dt)
        cte_vals.append(abs(e_y))
        a_prev = a_cmd

        for veh in vehicles:
            if abs(ego_y - LANE_CENTERS_M[veh.lane]) < 1.85:
                gap = abs(veh.x - ego_x) - 0.5 * (ego_len + veh.length)
                min_veh_gap = min(min_veh_gap, gap)
                if gap < 0.0:
                    collisions += 1
        if vru_active:
            d_vru = math.hypot(CROSSWALK_X_M - ego_x, vru_y - ego_y) - 2.3
            min_vru_dist = min(min_vru_dist, d_vru)
            if abs(CROSSWALK_X_M - ego_x) < 2.3 and abs(vru_y - ego_y) < 1.15:
                collisions += 1

        if step % 3 == 0:
            trace.append({
                "t": round(t, 2),
                "x": round(ego_x, 2),
                "y": round(ego_y, 2),
                "v": round(ego_v, 2),
                "a": round(a_cmd, 2),
                "fsm": fsm_state,
                "lane": cur_lane,
                "vru_y": round(vru_y, 2) if vru_active else None,
            })

    mean_speed = float(np.mean(speeds))
    rms_jerk = float(np.sqrt(np.mean(np.square(jerks))))
    peak_decel = float(-np.min(accels))
    mean_cte_cm = float(np.mean(cte_vals)) * 100.0
    max_cte_cm = float(np.max(cte_vals)) * 100.0
    return {
        "mode": mode,
        "distance_traveled_m": round(ego_x, 1),
        "mean_speed_mps": round(mean_speed, 2),
        "rms_jerk_mps3": round(rms_jerk, 2),
        "peak_decel_mps2": round(peak_decel, 2),
        "mean_lateral_cte_cm": round(mean_cte_cm, 2),
        "max_lateral_cte_cm": round(max_cte_cm, 2),
        "lane_changes_completed": lane_changes_completed,
        "emergency_brake_steps": emergency_brake_steps,
        "phantom_brake_events": phantom_brake_events,
        "min_vehicle_gap_m": round(min_veh_gap, 2),
        "min_vru_clearance_m": round(min_vru_dist, 2) if math.isfinite(min_vru_dist) else None,
        "collisions": collisions,
        "fsm_state_counts": state_counts,
        "trace": trace,
    }


def run_behavior_idm_mobil_benchmark(
    *,
    seeds: tuple[int, ...] = (19, 31, 47),
    duration_s: float = 28.0,
) -> dict[str, Any]:
    """Run 4-stack multi-seed coupled Perception -> FSM/MOBIL -> Quintic -> DARE LQR ablation."""
    modes = ("raw_noisy_reactive", "kf_lane_keep_idm", "kf_fsm_mobil_lqr", "coop_v2i_fsm_mobil_lqr")
    agg: dict[str, Any] = {}
    rep_traces: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        runs = [simulate_ad_behavior_episode(mode, duration_s=duration_s, seed=sd) for sd in seeds]
        rep_traces[mode] = runs[0]["trace"]
        agg[mode] = {
            "distance_traveled_m": round(float(np.mean([r["distance_traveled_m"] for r in runs])), 1),
            "mean_speed_mps": round(float(np.mean([r["mean_speed_mps"] for r in runs])), 2),
            "rms_jerk_mps3": round(float(np.mean([r["rms_jerk_mps3"] for r in runs])), 2),
            "peak_decel_mps2": round(float(np.mean([r["peak_decel_mps2"] for r in runs])), 2),
            "mean_lateral_cte_cm": round(float(np.mean([r["mean_lateral_cte_cm"] for r in runs])), 2),
            "lane_changes_completed": round(float(np.mean([r["lane_changes_completed"] for r in runs])), 2),
            "emergency_brake_steps": round(float(np.mean([r["emergency_brake_steps"] for r in runs])), 1),
            "phantom_brake_events": round(float(np.mean([r["phantom_brake_events"] for r in runs])), 1),
            "min_vehicle_gap_m": round(float(np.min([r["min_vehicle_gap_m"] for r in runs])), 2),
            "total_collisions": int(sum(r["collisions"] for r in runs)),
            "fsm_state_counts_seed0": runs[0]["fsm_state_counts"],
        }

    lk = agg["kf_lane_keep_idm"]
    mob = agg["kf_fsm_mobil_lqr"]
    coop = agg["coop_v2i_fsm_mobil_lqr"]
    raw = agg["raw_noisy_reactive"]

    return {
        "seeds": list(seeds),
        "duration_s": duration_s,
        "stacks": agg,
        "representative_traces": rep_traces,
        "summary": {
            "speed_gain_mobil_vs_lanekeep_pct": round(100.0 * (mob["mean_speed_mps"] - lk["mean_speed_mps"]) / max(lk["mean_speed_mps"], 0.1), 1),
            "jerk_reduction_coop_vs_raw_pct": round(100.0 * (raw["rms_jerk_mps3"] - coop["rms_jerk_mps3"]) / max(raw["rms_jerk_mps3"], 0.1), 1),
            "peak_decel_reduction_v2i_vs_onboard_pct": round(100.0 * (mob["peak_decel_mps2"] - coop["peak_decel_mps2"]) / max(mob["peak_decel_mps2"], 0.1), 1),
            "phantom_brakes_raw": raw["phantom_brake_events"],
            "phantom_brakes_kf": mob["phantom_brake_events"],
            "coop_mean_cte_cm": coop["mean_lateral_cte_cm"],
            "coop_total_collisions": coop["total_collisions"],
            "coop_emergency_brake_steps": coop["emergency_brake_steps"],
        },
    }
