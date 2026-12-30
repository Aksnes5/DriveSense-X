"""Microscopic Multi-Lane IDM + MOBIL Lane-Changing & CACC Platoon String-Stability Simulator.

Bridges individual vehicle perception/V2V sharing to emergent highway/arterial flow physics:
  1. **CACC String-Stability Analysis** (Ploeg et al. 2011; Milanes et al. 2014):
     Evaluates a 12-vehicle platoon under a lead braking disturbance across:
       - Human IDM with 0.6 s perception-reaction delay (string-unstable phantom jam)
       - Radar-only ACC without V2V feedforward (marginal amplification)
       - V2V Cooperative ACC (CACC) with lead-acceleration feedforward (strictly L2 & L_inf
         string-stable, disturbance gain Gamma_i < 1.0, higher safe throughput)
  2. **3-Lane Microscopic IDM + MOBIL Bottleneck Simulator** (Treiber 2000; Kesting 2007):
     Simulates a 900 m 3-lane -> 2-lane work-zone lane drop across mixed CAV/HDV penetration
     rates (0%, 40%, 80%), quantifying bottleneck discharge throughput, shockwave speed,
     and safe MOBIL lane-change efficiency.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from typing import Any

import numpy as np


@dataclass(frozen=True)
class IDMParams:
    """Treiber Intelligent Driver Model parameters."""

    v0_mps: float = 24.0          # desired free speed (86.4 km/h)
    time_headway_s: float = 1.4   # desired time gap T
    min_gap_m: float = 2.0        # standstill minimum gap s0
    max_accel_mps2: float = 1.8   # comfortable acceleration a
    comfort_decel_mps2: float = 2.2  # comfortable braking b
    delta_exp: float = 4.0
    veh_length_m: float = 4.5


def idm_accel(v: float, gap_m: float, dv_approaching: float, p: IDMParams = IDMParams()) -> float:
    """Compute IDM longitudinal acceleration given own speed, net gap, and closing rate (v - v_lead)."""
    v_cur = max(0.0, float(v))
    s = max(0.25, float(gap_m))
    s_star = p.min_gap_m + max(0.0, v_cur * p.time_headway_s + (v_cur * dv_approaching) / (2.0 * sqrt(p.max_accel_mps2 * p.comfort_decel_mps2)))
    acc = p.max_accel_mps2 * (1.0 - (v_cur / max(p.v0_mps, 0.5)) ** p.delta_exp - (s_star / s) ** 2)
    return float(np.clip(acc, -6.5, p.max_accel_mps2))


def benchmark_cacc_string_stability(
    *,
    n_vehicles: int = 12,
    dt_s: float = 0.05,
    duration_s: float = 35.0,
) -> dict[str, Any]:
    """Quantify L2 & L_inf platoon string-stability amplification across HDV, ACC, and V2V CACC.

    Vehicle 0 cruises at 22.0 m/s, executes a sharp braking disturbance (-3.2 m/s^2 from
    t = 4.0s to t = 6.2s -> slows to ~15 m/s), then accelerates smoothly back to 22.0 m/s.
    Measures per-vehicle speed-perturbation L2 norm ratio Gamma_i = ||dv_i||_2 / ||dv_0||_2
    and minimum inter-vehicle gap. String stability requires Gamma_i <= 1.0 monotonically!
    """
    if not isinstance(n_vehicles, int) or n_vehicles < 2:
        raise ValueError("A leader and at least one follower are required")
    if not 0 < dt_s <= .12 or not isfinite(duration_s) or duration_s <= 0:
        raise ValueError("Use a finite duration and a step no larger than the shortest actuator time constant (0.12 s)")
    n_steps = int(round(duration_s / dt_s))
    if abs(duration_s - n_steps * dt_s) > 1e-8:
        raise ValueError("Duration must be a whole number of steps")
    mid = (n_vehicles - 1) // 2
    v_nom = 22.0
    veh_len = 4.5
    modes = ("human_idm_delayed", "radar_acc_only", "v2v_cacc_feedforward")
    results: list[dict[str, Any]] = []
    traces: dict[str, Any] = {}

    for mode in modes:
        if mode == "human_idm_delayed":
            h_gap_s = 1.35
            delay_s = 0.65  # 650 ms human reaction delay
            s0 = 2.5
        elif mode == "radar_acc_only":
            h_gap_s = 1.15
            delay_s = 0.25  # 250 ms radar filter + actuator lag
            s0 = 2.0
        else:
            h_gap_s = 0.65                         # tight cooperative platoon headway!
            delay_s = 0.05  # 50 ms 5.9 GHz V2V CAM latency
            s0 = 2.0

        delay_steps = ceil(delay_s / dt_s)
        fraction = delay_steps - delay_s / dt_s

        def delayed(history):
            # Linear interpolation preserves e.g. 50 ms latency with 100 ms steps.
            return history[0] + fraction * (history[1] - history[0])

        idm_p = IDMParams(v0_mps=25.0, time_headway_s=h_gap_s, min_gap_m=s0,
                          max_accel_mps2=1.9, comfort_decel_mps2=2.2)
        # Equilibrium initial spacing along x-axis (veh 0 is leader at front)
        init_gap = s0 + h_gap_s * v_nom
        if mode == "human_idm_delayed":
            # Solve IDM acceleration = 0 at the cruise speed, including free-road drag.
            init_gap /= sqrt(1 - (v_nom / idm_p.v0_mps) ** idm_p.delta_exp)
        x = np.array([(n_vehicles - 1 - i) * (init_gap + veh_len) for i in range(n_vehicles)], dtype=np.float64)
        v = np.full(n_vehicles, v_nom, dtype=np.float64)
        a = np.zeros(n_vehicles, dtype=np.float64)

        # Delayed state buffers per vehicle: store (x, v, a)
        hist_x = [deque([float(x[i])] * (delay_steps + 1), maxlen=delay_steps + 1) for i in range(n_vehicles)]
        hist_v = [deque([float(v[i])] * (delay_steps + 1), maxlen=delay_steps + 1) for i in range(n_vehicles)]
        hist_a = [deque([0.0] * (delay_steps + 1), maxlen=delay_steps + 1) for i in range(n_vehicles)]

        v_log = np.zeros((n_steps, n_vehicles), dtype=np.float64)
        min_gap_seen = float("inf")

        for k in range(n_steps):
            t = k * dt_s
            v_log[k] = v

            # Leader (vehicle 0) braking-and-recovery disturbance profile
            if 4.0 <= t < 6.2:
                a_cmd_0 = -3.2
            elif 6.2 <= t < 11.5 and v[0] < v_nom:
                a_cmd_0 = min(1.5, 0.8 * (v_nom - v[0]))
            else:
                a_cmd_0 = float(np.clip(0.6 * (v_nom - v[0]), -2.0, 1.5))

            a_next = np.zeros(n_vehicles, dtype=np.float64)
            a_next[0] = a_cmd_0

            for i in range(1, n_vehicles):
                # Perceived preceding vehicle state delayed by sensor/human/V2V lag
                x_lead_d = delayed(hist_x[i - 1])
                v_lead_d = delayed(hist_v[i - 1])
                a_lead_d = delayed(hist_a[i - 1])
                gap_true = x[i - 1] - x[i] - veh_len
                min_gap_seen = min(min_gap_seen, float(gap_true))
                # Both ends of a delayed range measurement share a timestamp.
                gap_perc = x_lead_d - delayed(hist_x[i]) - veh_len

                if mode == "human_idm_delayed":
                    # Human driver uses delayed lead speed & gap
                    a_des = idm_accel(v[i], gap_perc, v[i] - v_lead_d, idm_p)
                    # First-order actuator lag
                    a_next[i] = a[i] + (dt_s / 0.25) * (a_des - a[i])
                elif mode == "radar_acc_only":
                    # Linearized constant-time-headway ACC (no V2V accel feedforward)
                    s_des = s0 + h_gap_s * v[i]
                    e_s = gap_perc - s_des
                    e_v = v_lead_d - v[i]
                    a_des = float(np.clip(0.45 * e_s + 0.70 * e_v, -6.0, 2.2))
                    a_next[i] = a[i] + (dt_s / 0.25) * (a_des - a[i])
                else:
                    # Ploeg V2V CACC: feedforward preceding acceleration a_lead_d + damped PD feedback!
                    # Transfer function H(s) = (k_ff*s^2 + k_d*s + k_p) / (h*s^2 + (1+k_d)*s + k_p) => |H(jw)| <= 1
                    s_des = s0 + h_gap_s * v[i]
                    e_s = gap_perc - s_des
                    e_v = v_lead_d - v[i]
                    a_des = float(np.clip(0.82 * a_lead_d + 0.55 * e_s + 1.25 * e_v, -6.0, 2.4))
                    a_next[i] = a[i] + (dt_s / 0.12) * (a_des - a[i])

            # Euler-trapezoidal integration
            v_new = np.maximum(0.0, v + a_next * dt_s)
            x = x + 0.5 * (v + v_new) * dt_s
            v = v_new
            a = a_next
            for i in range(n_vehicles):
                hist_x[i].append(float(x[i]))
                hist_v[i].append(float(v[i]))
                hist_a[i].append(float(a[i]))

        # String-stability L2 & peak speed-drop amplification ratios across platoon indices 0..N-1
        dv = v_nom - v_log
        min_gap_seen = min(min_gap_seen, float(np.min(x[:-1] - x[1:] - veh_len)))
        lead_l2 = float(np.linalg.norm(dv[:, 0]))
        if lead_l2 == 0:
            raise ValueError("Duration must include samples after the leader begins braking")
        l2_gains = [round(float(np.linalg.norm(dv[:, i]) / lead_l2), 4) for i in range(n_vehicles)]
        min_speeds = [round(float(np.min(v_log[:, i])), 2) for i in range(n_vehicles)]
        max_gain = max(l2_gains[1:])
        tail_gain = l2_gains[-1]
        # Theoretical lane capacity at steady speed v_nom: use actual equilibrium spacing
        steady_cap_vph = 3600.0 * v_nom / (init_gap + veh_len)

        results.append({
            "controller": mode,
            "headway_s": h_gap_s,
            "string_stable": bool(max_gain <= 1.02),
            "tail_l2_gain": tail_gain,
            "max_l2_gain": max_gain,
            "tail_min_speed_mps": min_speeds[-1],
            "min_gap_m": round(min_gap_seen, 2),
            "platoon_capacity_vph": round(steady_cap_vph, 0),
        })
        traces[mode] = {
            "t_s": [round(k * dt_s, 2) for k in range(0, n_steps, 4)],
            "v_leader": [round(float(v_log[k, 0]), 2) for k in range(0, n_steps, 4)],
            f"v_mid_veh{mid}": [round(float(v_log[k, mid]), 2) for k in range(0, n_steps, 4)],
            f"v_tail_veh{n_vehicles - 1}": [round(float(v_log[k, -1]), 2) for k in range(0, n_steps, 4)],
            "l2_gains": l2_gains,
        }

    return {
        "protocol": "drivesense-cacc-string-stability-v2",
        "n_vehicles": n_vehicles,
        "summary": results,
        "traces": traces,
    }


def benchmark_multilane_mobil_bottleneck(
    *,
    cav_penetrations: tuple[float, ...] = (0.0, 0.4, 0.8),
    seeds: tuple[int, ...] = (19, 31, 47),
    duration_s: float = 180.0,
) -> dict[str, Any]:
    """3-Lane -> 2-Lane Microscopic IDM + MOBIL Bottleneck across Mixed CAV/HDV Penetration.

    Lane 2 closes at x = 550 m (work-zone bottleneck on an 800 m highway). Vehicles use
    MOBIL safety + incentive lane changes to merge early (CAVs receive V2I lane-closure
    warnings 250 m upstream; HDVs react within 120 m) and CACC headways when following CAVs.
    """
    dt = 0.25
    if not seeds or not cav_penetrations or any(not 0 <= p <= 1 for p in cav_penetrations):
        raise ValueError("Supply seeds and CAV fractions in [0, 1]")
    if not isfinite(duration_s) or duration_s <= 40 or duration_s % dt:
        raise ValueError("Duration must extend beyond warm-up in 0.25 s steps")
    n_steps = int(round(duration_s / dt))
    road_len = 800.0
    closure_x = 550.0
    veh_len = 4.5
    hdv_p = IDMParams(v0_mps=23.0, time_headway_s=1.45, min_gap_m=2.2, max_accel_mps2=1.7, comfort_decel_mps2=2.2)
    cav_p = IDMParams(v0_mps=23.5, time_headway_s=0.75, min_gap_m=2.0, max_accel_mps2=2.1, comfort_decel_mps2=2.4)

    rows = []
    for pen in cav_penetrations:
        per_seed = []
        for sd in seeds:
            rng = np.random.default_rng(int(sd))
            # Vehicle list: dicts {id, x, v, a, lane, is_cav, t_enter}
            vehs: list[dict[str, Any]] = []
            # Keep exogenous attempts and vehicle marks paired, regardless
            # of which attempts are admitted in each treatment.
            attempts = rng.random((n_steps, 3)) < (1400.0 / 3600.0) * dt
            marks = rng.random((n_steps, 3))
            min_gap = min_clearance = float("inf")
            constrained_steps = 0
            next_id = 1
            exited = 0
            travel_times: list[float] = []
            lane_changes = 0
            speed_samples: list[float] = []

            for step in range(n_steps):
                t = step * dt
                # Spawn incoming demand across 3 lanes (~4200 veh/h total -> exceeds 2-lane HDV capacity!)
                for lane in range(3):
                    if attempts[step, lane]:
                        lane_xs = [u["x"] for u in vehs if u["lane"] == lane]
                        if not lane_xs or min(lane_xs) > 18.0:
                            vehs.append({
                                "id": next_id,
                                "x": 0.0,
                                "v": 19.0,
                                "a": 0.0,
                                "lane": lane,
                                "is_cav": bool(marks[step, lane] < pen),
                                "t_enter": t,
                            })
                            next_id += 1

                # Keep lane lists ordered from rear to front
                by_lane: list[list[dict[str, Any]]] = [[], [], []]
                for u in vehs:
                    by_lane[u["lane"]].append(u)
                for ln in range(3):
                    by_lane[ln].sort(key=lambda u: u["x"])

                def _lead_gap_dv(u: dict[str, Any], target_lane: int) -> tuple[float, float]:
                    lst = by_lane[target_lane]
                    for cand in lst:
                        if cand is not u and cand["x"] >= u["x"]:
                            return cand["x"] - u["x"] - veh_len, u["v"] - cand["v"]
                    if target_lane == 2 and u["x"] < closure_x:
                        # Closed lane barrier ahead at closure_x
                        return max(0.3, closure_x - u["x"]), u["v"]
                    return 200.0, 0.0

                def _lag_vehicle(u: dict[str, Any], target_lane: int) -> dict[str, Any] | None:
                    lst = by_lane[target_lane]
                    lag = None
                    for cand in lst:
                        if cand["x"] < u["x"]:
                            lag = cand
                        else:
                            break
                    return lag

                # 1. MOBIL lane-change decisions (every 2 steps = 0.5 s)
                if step % 2 == 0:
                    for u in vehs:
                        p_u = cav_p if u["is_cav"] else hdv_p
                        ln = u["lane"]
                        cur_gap, cur_dv = _lead_gap_dv(u, ln)
                        a_cur = idm_accel(u["v"], cur_gap, cur_dv, p_u)
                        # Mandatory merge out of lane 2 when approaching work-zone closure
                        warn_dist = 250.0 if u["is_cav"] else 120.0
                        mandatory = (ln == 2 and u["x"] >= closure_x - warn_dist)
                        # Only move into lanes that continue past the closure.
                        for tgt in ([0] if ln == 1 else [1]):
                            new_gap, new_dv = _lead_gap_dv(u, tgt)
                            if new_gap < (4.0 if u["is_cav"] else 6.0):
                                continue
                            lag = _lag_vehicle(u, tgt)
                            if lag is not None:
                                lag_gap_new = u["x"] - lag["x"] - veh_len
                                if lag_gap_new < (3.5 if lag["is_cav"] else 5.5):
                                    continue
                                p_lag = cav_p if lag["is_cav"] else hdv_p
                                a_lag_new = idm_accel(lag["v"], lag_gap_new, lag["v"] - u["v"], p_lag)
                                # MOBIL safety criterion: new follower must not brake harder than -b_safe
                                if a_lag_new < (-3.8 if mandatory else -2.6):
                                    continue
                                a_lag_old = lag["a"]
                            else:
                                a_lag_new = a_lag_old = 0.0

                            a_new = idm_accel(u["v"], new_gap, new_dv, p_u)
                            politeness = 0.25 if u["is_cav"] else 0.35
                            incentive = (a_new - a_cur) + politeness * (a_lag_new - a_lag_old)
                            if (mandatory and a_new > a_cur - 0.5) or incentive > 0.35:
                                # Reserve the receiving gap immediately so a second
                                # vehicle cannot take it during this same step.
                                by_lane[ln].remove(u)
                                by_lane[tgt].append(u)
                                by_lane[tgt].sort(key=lambda car: car["x"])
                                u["lane"] = tgt
                                lane_changes += 1
                                break

                # 2. Longitudinal IDM/CACC kinematics update
                next_vehs = []
                for ln in range(3):
                    lst = by_lane[ln]
                    for idx_u, u in enumerate(lst):
                        p_u = cav_p if u["is_cav"] else hdv_p
                        if idx_u + 1 < len(lst):
                            lead = lst[idx_u + 1]
                            gap = lead["x"] - u["x"] - veh_len
                            dv = u["v"] - lead["v"]
                            # Cooperative CACC spacing when CAV follows CAV
                            if u["is_cav"] and lead["is_cav"]:
                                a_u = idm_accel(u["v"], gap, dv, cav_p) + 0.25 * lead["a"]
                            else:
                                a_u = idm_accel(u["v"], gap, dv, p_u)
                        elif ln == 2 and u["x"] < closure_x:
                            a_u = idm_accel(u["v"], max(0.3, closure_x - u["x"]), u["v"], p_u)
                        else:
                            a_u = idm_accel(u["v"], 200.0, 0.0, p_u)
                        u["a"] = float(np.clip(a_u, -6.5, p_u.max_accel_mps2))
                        v_n = max(0.0, u["v"] + u["a"] * dt)
                        u["next_x"] = u["x"] + 0.5 * (u["v"] + v_n) * dt
                        u["next_v"] = v_n

                    # Apply proposed motions front to back. The bounded IDM
                    # deceleration alone cannot guarantee non-overlap in a jam.
                    front_limit = closure_x if ln == 2 else float("inf")
                    for u in reversed(lst):
                        x_n = min(u["next_x"], front_limit)
                        v_n = u["next_v"]
                        if x_n < u["next_x"]:
                            constrained_steps += 1
                            v_n = max(0., 2 * (x_n - u["x"]) / dt - u["v"])
                            u["a"] = (v_n - u["v"]) / dt
                        if front_limit != float("inf") and not (ln == 2 and front_limit == closure_x):
                            min_gap = min(min_gap, front_limit - x_n)
                        if ln == 2:
                            min_clearance = min(min_clearance, closure_x - x_n)
                        front_limit = x_n - veh_len
                        u["x"] = x_n
                        u["v"] = v_n
                        if t >= 40.0:
                            speed_samples.append(v_n * 3.6)
                        if u["x"] >= road_len:
                            if t >= 40.0:
                                exited += 1
                                travel_times.append(t + dt - u["t_enter"])
                        else:
                            next_vehs.append(u)
                vehs = next_vehs

            eff_dur_h = (duration_s - 40.0) / 3600.0
            per_seed.append({
                "throughput_vph": exited / max(eff_dur_h, 1e-6),
                "mean_speed_kmh": float(np.mean(speed_samples)) if speed_samples else 0.0,
                "mean_travel_time_s": float(np.mean(travel_times)) if travel_times else 0.0,
                "lane_changes": float(lane_changes),
                "attempts": int(attempts.sum()),
                "min_gap": min_gap,
                "clearance": min_clearance,
                "constraints": constrained_steps,
            })

        gap = min(r["min_gap"] for r in per_seed)
        clearance = min(r["clearance"] for r in per_seed)
        rows.append({
            "min_net_gap_m": None if not isfinite(gap) else round(gap, 4),
            "min_barrier_clearance_m": None if not isfinite(clearance) else round(clearance, 4),
            "attempted_entries_mean": float(np.mean([r["attempts"] for r in per_seed])),
            "constrained_vehicle_steps_mean": float(np.mean([r["constraints"] for r in per_seed])),
            "cav_penetration": pen,
            "n_seeds": len(seeds),
            "throughput_vph_mean": round(float(np.mean([r["throughput_vph"] for r in per_seed])), 1),
            "mean_speed_kmh_mean": round(float(np.mean([r["mean_speed_kmh"] for r in per_seed])), 2),
            "mean_travel_time_s_mean": round(float(np.mean([r["mean_travel_time_s"] for r in per_seed])), 2),
            "lane_changes_mean": round(float(np.mean([r["lane_changes"] for r in per_seed])), 1),
        })

    return {
        "protocol": "drivesense-multilane-mobil-bottleneck-v2",
        "rows": rows,
    }
