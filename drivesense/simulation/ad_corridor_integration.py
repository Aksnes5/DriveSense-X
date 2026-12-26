"""End-to-End 5-Layer Autonomous Driving & Cooperative Corridor Integration Simulator.

Couples DriveSense-X's five classical CS & intuitive smart-transportation pillars inside
a single deterministic closed-loop urban crosswalk scenario (zero esoteric math jargon):

  Layer 1 — Onboard 2D/3D Perception (line-of-sight bus occlusion + 3D LiDAR L-Shape audit)
  Layer 2 — Low-Bandwidth Binary V2I Fusion (ETSI CPM wire codec + Zero-Oracle Hungarian/CI)
  Layer 3 — Real-Time Adaptive Deadline Control (VFF-RLS + PI keeping 30 Hz / 33.3 ms SLA)
  Layer 4 — Classical 3-Mode IMM Pedestrian Forecasting + Smooth Deceleration Avoidance
  Layer 5 — Perception-Driven Adaptive Signal (Max-Pressure + VRU Protection) & Edie Flow

Provides both single-episode frame-by-frame traces (for interactive HTML5 Canvas playback)
and multi-seed 3-stack ablations comparing:
  (A) Ego-Only + Static Compute + Fixed-Time Signal
  (B) V2I Cooperative + Static Compute + Fixed-Time Signal
  (C) DriveSense-X Full Integrated 5-Layer Stack
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Any

import numpy as np

from ..cooperation.fusion_tracker import CooperativeConfig, CooperativeFusionTracker, SensorTrackObservation
from ..cooperation.lidar_3d_detection import run_lidar_3d_detection_benchmark
from ..cooperation.v2x_codec import CPMMessage, CPMPerceivedObject, decode_cpm, encode_cpm
from ..forecasting_prob import IMMForecaster
from ..smart_transport.safety_surrogates import braking_stopping_distance, compute_ttc
from ..smart_transport.traffic_flow import TrajectorySample, edie_traffic_state
from ..smart_transport.v2i_coop import AgentSnapshot, is_occluded_2d
from ..tracking.deadline_controller import AdaptiveDeadlineController, DeadlineControllerConfig


@dataclass(frozen=True)
class CorridorIntegrationConfig:
    """Scenario configuration for the 5-layer autonomous driving & cooperative corridor loop."""

    dt_s: float = 0.1
    horizon_s: float = 12.0
    corridor_length_m: float = 180.0
    crosswalk_x_m: float = 95.0
    ego_init_x_m: float = 12.0
    ego_lane_y_m: float = 1.75
    ego_cruise_mps: float = 13.5
    bus_lane_y_m: float = 5.25
    rsu_pos_xy: tuple[float, float] = (92.0, 10.5)
    target_deadline_ms: float = 33.3
    v2x_latency_s: float = 0.08
    v2x_drop_rate: float = 0.04
    seed: int = 42


def _audit_intersection_lidar_3d(seed: int) -> dict[str, float]:
    """Run real 3D LiDAR RANSAC + DBSCAN + L-Shape OBB verification on multi-object urban frames."""
    b = run_lidar_3d_detection_benchmark(n_frames=2, seed=seed)
    ls = b["methods"]["lshape_obb"]
    aabb = b["methods"]["aabb"]
    return {
        "f1_3d": round(float(ls["f1_3d_at_05"]), 4),
        "mean_iou_bev": round(float(ls["mean_iou_bev"]), 4),
        "mean_iou_3d": round(float(ls["mean_iou_3d"]), 4),
        "mean_yaw_err_deg": round(float(ls["mean_yaw_err_deg"]), 2),
        "iou_gain_vs_aabb": round(float(ls["mean_iou_3d"]) - float(aabb["mean_iou_3d"]), 4),
    }


def run_ad_corridor_episode(
    mode: str = "drivesense_full_integrated",
    cfg: CorridorIntegrationConfig | None = None,
    include_trace: bool = True,
    precomputed_lidar_audit: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one deterministic 5-layer closed-loop urban corridor episode.

    Supported ``mode`` values:
      - ``"ego_only_fixed_signal"``: Onboard perception only, static crop budget, fixed-time signal.
      - ``"v2i_fixed_signal"``: Binary V2I CPM + Zero-Oracle Fusion, static compute, fixed-time signal.
      - ``"drivesense_full_integrated"``: Full 5-layer stack (V2I + VFF-RLS/PI + IMM + Max-Pressure/VRU).
    """
    if mode not in ("ego_only_fixed_signal", "v2i_fixed_signal", "drivesense_full_integrated"):
        raise ValueError(f"Unsupported mode: {mode}")
    c = cfg or CorridorIntegrationConfig()
    rng = np.random.default_rng(c.seed)

    use_v2i = mode in ("v2i_fixed_signal", "drivesense_full_integrated")
    use_adaptive_deadline = mode == "drivesense_full_integrated"
    use_adaptive_signal = mode == "drivesense_full_integrated"

    n_steps = int(round(c.horizon_s / c.dt_s))

    # Layer 2: Zero-Oracle Cooperative Fusion Tracker
    fusion = CooperativeFusionTracker(
        CooperativeConfig(
            mahalanobis_gate_sq=16.0,
            max_euclidean_m=4.5,
            confirm_hits=2,
            compensate_latency=True,
        )
    )

    # Layer 3: Real-time VFF-RLS + PI Deadline Controller
    deadline_ctrl = AdaptiveDeadlineController(
        DeadlineControllerConfig(
            target_deadline_ms=c.target_deadline_ms,
            target_miss_rate=0.02,
            max_crops=14,
            min_crops=2,
            init_fixed_ms=11.5,
            init_per_crop_ms=2.3,
        )
    )

    # Layer 4: 3-Mode IMM Forecaster for crossing pedestrian (5 Hz forecast cadence)
    imm = IMMForecaster(meas_noise_std=0.28)
    vru_obs_times: list[float] = []
    vru_obs_positions: list[tuple[float, float]] = []
    last_dom_means: list[tuple[float, float]] = []

    # Ego kinematic state
    ego_x = float(c.ego_init_x_m)
    ego_y = float(c.ego_lane_y_m)
    ego_v = float(c.ego_cruise_mps)
    ego_a = 0.0
    ego_prev_a = 0.0

    # Background vehicles (bus in adjacent lane + 4 corridor cars)
    bus_x = 58.0
    bus_v = 5.6
    bg_cars = [
        {"id": 102, "x": 38.0, "y": 1.75, "v": 11.8},
        {"id": 103, "x": 112.0, "y": 1.75, "v": 12.2},
        {"id": 104, "x": 20.0, "y": 5.25, "v": 10.5},
        {"id": 105, "x": 124.0, "y": 5.25, "v": 11.0},
    ]

    # Crossing pedestrian stepping out from behind the adjacent-lane bus at t = 2.0 s
    vru_x = float(c.crosswalk_x_m - 0.5)
    vru_y = 8.4
    vru_vy_nominal = -1.45

    # Intersection signal & queue state (Layer 5)
    main_queue = 5.0
    cross_queue = 7.0
    signal_phase = "MAIN_GREEN"
    phase_timer = 0.0
    vru_protection_active = False
    vru_green_extensions = 0
    total_queue_veh_s = 0.0

    # Telemetry accumulators
    ego_first_detect_t: float | None = None
    fused_first_detect_t: float | None = None
    vru_occluded_frames = 0
    vru_recovered_by_v2i_frames = 0
    min_vru_dist_m = 999.0
    min_ttc_s = 999.0
    collision_occurred = False
    peak_decel_mps2 = 0.0
    jerk_sq_sum = 0.0

    frame_latencies_ms: list[float] = []
    timely_frames = 0
    total_crops_encoded = 0
    total_v2x_bytes = 0
    cpm_packets_sent = 0
    cpm_packets_decoded = 0

    edie_samples: list[TrajectorySample] = []
    trace_frames: list[dict[str, Any]] = []

    # Delayed RSU buffer to simulate real C-V2X latency
    delayed_rsu_buffer: list[tuple[float, bytes]] = []

    for step in range(n_steps):
        t = round(step * c.dt_s, 3)

        # Update adjacent-lane bus: slows gently near crosswalk so it shields the pedestrian
        bus_target_v = 2.6 if 76.0 <= bus_x <= 92.5 else 5.8
        bus_v += float(np.clip(bus_target_v - bus_v, -0.35, 0.25))
        bus_x += bus_v * c.dt_s

        # Update crossing pedestrian: starts walking across crosswalk at t >= 1.8 s
        if t >= 1.8 and vru_y > -1.2:
            # Slight natural lateral acceleration/speed variation
            vru_vy = vru_vy_nominal - 0.15 * float(np.sin(0.8 * t))
            vru_y += vru_vy * c.dt_s
        else:
            vru_vy = 0.0

        # Update background corridor cars
        for car in bg_cars:
            car["x"] = (car["x"] + car["v"] * c.dt_s) % c.corridor_length_m
            edie_samples.append(
                TrajectorySample(
                    track_id=car["id"],
                    class_id=2,
                    timestamp=t,
                    x_m=car["x"],
                    y_m=car["y"],
                    speed_mps=car["v"],
                )
            )
        edie_samples.append(
            TrajectorySample(track_id=100, class_id=2, timestamp=t, x_m=ego_x, y_m=ego_y, speed_mps=ego_v)
        )
        edie_samples.append(
            TrajectorySample(track_id=101, class_id=4, timestamp=t, x_m=bus_x, y_m=c.bus_lane_y_m, speed_mps=bus_v)
        )

        # Build physical scene snapshots for exact 2D ray-casting occlusion check
        bus_snap = AgentSnapshot(
            agent_id=101,
            class_id=4,
            kind="bus",
            x=bus_x,
            y=c.bus_lane_y_m,
            vx=bus_v,
            vy=0.0,
            length_m=11.0,
            width_m=2.6,
        )
        vru_snap = AgentSnapshot(
            agent_id=201,
            class_id=0,
            kind="pedestrian",
            x=vru_x,
            y=vru_y,
            vx=0.0,
            vy=vru_vy,
            length_m=0.8,
            width_m=0.8,
        )

        # Layer 1: Ego onboard line-of-sight check
        ego_occluded = is_occluded_2d(
            (ego_x, ego_y),
            vru_snap,
            [bus_snap],
            max_range_m=78.0,
            is_elevated_rsu=False,
        )
        if 1.8 <= t <= 7.8 and ego_occluded:
            vru_occluded_frames += 1

        ego_sees_vru = (not ego_occluded) and (hypot(vru_x - ego_x, vru_y - ego_y) <= 78.0)
        if ego_sees_vru and ego_first_detect_t is None and t >= 1.8:
            ego_first_detect_t = t

        # Build Ego local sensor observations (Zero-Oracle local IDs)
        ego_obs: list[SensorTrackObservation] = [
            SensorTrackObservation(
                sensor_id="ego",
                local_track_id=11,
                class_id=4,
                timestamp=t,
                pos_xy=(bus_x + float(rng.normal(0.0, 0.14)), c.bus_lane_y_m + float(rng.normal(0.0, 0.10))),
                vel_xy=(bus_v + float(rng.normal(0.0, 0.15)), 0.0),
                pos_cov_2x2=np.diag([0.16, 0.12]),
                confidence=0.92,
            )
        ]
        if ego_sees_vru:
            ego_obs.append(
                SensorTrackObservation(
                    sensor_id="ego",
                    local_track_id=21,
                    class_id=0,
                    timestamp=t,
                    pos_xy=(vru_x + float(rng.normal(0.0, 0.18)), vru_y + float(rng.normal(0.0, 0.18))),
                    vel_xy=(0.0, vru_vy + float(rng.normal(0.0, 0.15))),
                    pos_cov_2x2=np.diag([0.22, 0.22]),
                    confidence=0.86,
                )
            )

        # Layer 2: Elevated RSU binary ETSI CPM encoding -> channel -> decoding -> Zero-Oracle Fusion
        rsu_obs_decoded: list[SensorTrackObservation] = []
        if use_v2i:
            rsu_objs = [
                CPMPerceivedObject(
                    object_id=501,
                    class_id=4,
                    confidence=0.95,
                    x_m=bus_x + float(rng.normal(0.0, 0.12)),
                    y_m=c.bus_lane_y_m + float(rng.normal(0.0, 0.10)),
                    vx_mps=bus_v,
                    vy_mps=0.0,
                    cov_xx=0.14,
                    cov_yy=0.12,
                ),
                CPMPerceivedObject(
                    object_id=502,
                    class_id=0,
                    confidence=0.91,
                    x_m=vru_x + float(rng.normal(0.0, 0.14)),
                    y_m=vru_y + float(rng.normal(0.0, 0.14)),
                    vx_mps=0.0,
                    vy_mps=vru_vy + float(rng.normal(0.0, 0.12)),
                    cov_xx=0.18,
                    cov_yy=0.18,
                ),
            ]
            cpm_msg = CPMMessage(
                station_id=9001,
                timestamp_ms=int(round(t * 1000.0)),
                sensor_x_m=c.rsu_pos_xy[0],
                sensor_y_m=c.rsu_pos_xy[1],
                sensor_yaw_rad=-1.57,
                objects=tuple(rsu_objs),
            )
            payload = encode_cpm(cpm_msg)
            cpm_packets_sent += 1
            total_v2x_bytes += len(payload)
            if float(rng.random()) >= c.v2x_drop_rate:
                delayed_rsu_buffer.append((t + c.v2x_latency_s, payload))

            # Deliver packets whose latency has elapsed
            remaining: list[tuple[float, bytes]] = []
            for arr_t, pkt in delayed_rsu_buffer:
                if arr_t <= t + 1e-9:
                    dec = decode_cpm(pkt)
                    cpm_packets_decoded += 1
                    src_t = dec.timestamp_ms / 1000.0
                    for o in dec.objects:
                        rsu_obs_decoded.append(
                            SensorTrackObservation(
                                sensor_id="rsu_01",
                                local_track_id=o.object_id,
                                class_id=o.class_id,
                                timestamp=src_t,
                                pos_xy=(o.x_m, o.y_m),
                                vel_xy=(o.vx_mps, o.vy_mps),
                                pos_cov_2x2=np.array([[o.cov_xx, o.cov_xy], [o.cov_xy, o.cov_yy]], dtype=np.float64),
                                confidence=o.confidence,
                            )
                        )
                else:
                    remaining.append((arr_t, pkt))
            delayed_rsu_buffer = remaining

        sensor_batches = {"ego": ego_obs}
        if rsu_obs_decoded:
            sensor_batches["rsu_01"] = rsu_obs_decoded
        fused_tracks = fusion.update(sensor_batches, timestamp=t)

        # Find fused pedestrian track (class_id == 0)
        fused_vru = None
        for tr in fused_tracks:
            if int(tr.get("class_id", -1)) == 0:
                fused_vru = tr
                break
        if fused_vru is not None:
            if fused_first_detect_t is None and t >= 1.8:
                fused_first_detect_t = t
            if 1.8 <= t <= 7.8 and ego_occluded:
                vru_recovered_by_v2i_frames += 1
            fx, fy = float(fused_vru["pos_xy"][0]), float(fused_vru["pos_xy"][1])
            vru_obs_times.append(t)
            vru_obs_positions.append((fx, fy))

        # Layer 3: Real-Time Compute Scheduling under GPU Thermal / Load Drift
        # Simulates realistic mid-episode GPU contention (+7.5 ms fixed-overhead surge during t in [3.5, 8.5])
        thermal_surge_ms = 7.5 if 3.5 <= t <= 8.5 else 0.0
        fixed_ms = 12.0 + thermal_surge_ms + float(rng.normal(0.0, 0.7))
        per_crop_ms = 2.35 + (0.45 if thermal_surge_ms > 0 else 0.0)
        scene_candidates = 10  # active road participants eligible for appearance crops

        if use_adaptive_deadline:
            cap = deadline_ctrl.recommend_crop_cap()
            executed_crops = min(scene_candidates, cap)
        else:
            executed_crops = scene_candidates  # static full appearance encoding

        frame_ms = max(4.0, fixed_ms + executed_crops * per_crop_ms + float(rng.normal(0.0, 0.6)))
        if use_adaptive_deadline:
            deadline_ctrl.observe(executed_crops=executed_crops, total_frame_ms=frame_ms, detect_ms=fixed_ms)
        frame_latencies_ms.append(frame_ms)
        total_crops_encoded += executed_crops
        if frame_ms <= c.target_deadline_ms:
            timely_frames += 1

        # Layer 4: 3-Mode IMM Trajectory Forecast (5 Hz update) + Smooth Braking Avoidance
        forecast_pts: list[list[float]] = []
        perceived_vru_risk = False
        imm_min_sep = 999.0
        if len(vru_obs_times) >= 3:
            if (step % 2 == 0) or not last_dom_means:
                fc = imm.forecast(vru_obs_times[-12:], vru_obs_positions[-12:], horizon=10, dt_s=0.2)
                dom = max(fc.modes, key=lambda m: m.probability)
                last_dom_means = [(float(p[0]), float(p[1])) for p in dom.means]
            forecast_pts = [[round(p[0], 2), round(p[1], 2)] for p in last_dom_means]
            for h_idx, pt in enumerate(last_dom_means):
                pred_t = (h_idx + 1) * 0.2
                ego_pred_x = ego_x + ego_v * pred_t
                sep = hypot(pt[0] - ego_pred_x, pt[1] - ego_y)
                imm_min_sep = min(imm_min_sep, sep)
                # Conflict if predicted pedestrian enters ego lane envelope within stopping reach
                if abs(pt[1] - ego_y) < 2.2 and ego_x < pt[0] + 1.5:
                    d_stop = braking_stopping_distance(ego_v, reaction_time_s=0.35, max_decel_mps2=4.2)
                    if (pt[0] - ego_x) <= d_stop + 9.0:
                        perceived_vru_risk = True
        elif fused_vru is not None:
            fx, fy = float(fused_vru["pos_xy"][0]), float(fused_vru["pos_xy"][1])
            if abs(fy - ego_y) < 3.8 and ego_x < fx + 1.0:
                perceived_vru_risk = True

        # Layer 5: Perception-Driven Signal Control (Max-Pressure + VRU Crosswalk Protection)
        phase_timer += c.dt_s
        # Stochastic Poisson-like queue arrivals
        main_queue += 0.14 if float(rng.random()) < 0.7 else 0.0
        cross_queue += 0.20 if float(rng.random()) < 0.75 else 0.0
        vru_in_crosswalk = fused_vru is not None and (0.0 <= float(fused_vru["pos_xy"][1]) <= 7.2)

        if use_adaptive_signal:
            if vru_in_crosswalk and ego_x < c.crosswalk_x_m - 2.0:
                # Hold/trigger VRU protection (cross-street/pedestrian phase) until VRU clears ego lane
                if signal_phase == "MAIN_GREEN":
                    signal_phase = "VRU_PROTECT_RED"
                    phase_timer = 0.0
                    vru_green_extensions += 1
                vru_protection_active = True
            else:
                vru_protection_active = False
                # Max-Pressure switching with 3.0 s minimum green
                if phase_timer >= 3.0:
                    if signal_phase == "MAIN_GREEN" and cross_queue > main_queue + 1.2:
                        signal_phase = "CROSS_GREEN"
                        phase_timer = 0.0
                    elif signal_phase in ("CROSS_GREEN", "VRU_PROTECT_RED") and main_queue >= cross_queue:
                        signal_phase = "MAIN_GREEN"
                        phase_timer = 0.0
        else:
            # Fixed-Time 8.5 s main green / 3.5 s cross green split regardless of queue or occluded VRU
            vru_protection_active = False
            signal_phase = "MAIN_GREEN" if (t % 12.0) < 8.5 else "CROSS_GREEN"

        # Discharge active approach queue (saturation flow ~0.55 veh/step)
        if signal_phase == "MAIN_GREEN":
            main_queue = max(0.0, main_queue - 0.50 * c.dt_s * 5.0)
        else:
            cross_queue = max(0.0, cross_queue - 0.55 * c.dt_s * 5.0)
        total_queue_veh_s += (main_queue + cross_queue) * c.dt_s

        # Ego Longitudinal Control (Smooth MPC-style deceleration vs emergency slam brake)
        dist_to_crosswalk = (c.crosswalk_x_m - 3.5) - ego_x
        must_yield_signal = (signal_phase != "MAIN_GREEN") and (0.0 < dist_to_crosswalk < 42.0)
        if perceived_vru_risk or must_yield_signal:
            # Required constant deceleration to stop cleanly 3.5 m before crosswalk
            stop_gap = max(1.5, dist_to_crosswalk)
            req_decel = (ego_v * ego_v) / (2.0 * stop_gap)
            # In Ego-Only mode, late detection forces harsh emergency braking up to 8.0 m/s^2
            max_decel = 4.5 if (use_v2i and stop_gap > 12.0) else 8.0
            ego_a = -min(max_decel, max(2.2, req_decel))
        else:
            # Smoothly track cruise speed
            ego_a = float(np.clip(0.8 * (c.ego_cruise_mps - ego_v), -2.0, 2.0))

        peak_decel_mps2 = max(peak_decel_mps2, -ego_a)
        jerk = (ego_a - ego_prev_a) / c.dt_s
        jerk_sq_sum += jerk * jerk * c.dt_s
        ego_prev_a = ego_a

        ego_v = max(0.0, ego_v + ego_a * c.dt_s)
        ego_x += ego_v * c.dt_s

        # True ground-truth safety evaluation (TTC + closest separation + collision)
        true_dist = hypot(vru_x - ego_x, vru_y - ego_y)
        min_vru_dist_m = min(min_vru_dist_m, true_dist)
        if true_dist < 2.1:
            collision_occurred = True
        ttc_s, _ = compute_ttc((ego_x, ego_y), (ego_v, 0.0), (vru_x, vru_y), (0.0, vru_vy), collision_radius_m=2.0)
        if np.isfinite(ttc_s) and ttc_s > 0.0:
            min_ttc_s = min(min_ttc_s, float(ttc_s))

        if include_trace:
            trace_frames.append(
                {
                    "t_s": t,
                    "ego": {"x": round(ego_x, 2), "y": round(ego_y, 2), "v": round(ego_v, 2), "a": round(ego_a, 2)},
                    "bus": {"x": round(bus_x, 2), "y": round(c.bus_lane_y_m, 2), "v": round(bus_v, 2)},
                    "vru": {
                        "x": round(vru_x, 2),
                        "y": round(vru_y, 2),
                        "vy": round(vru_vy, 2),
                        "ego_occluded": bool(ego_occluded),
                        "fused_visible": fused_vru is not None,
                    },
                    "imm_forecast": forecast_pts,
                    "signal_phase": signal_phase,
                    "vru_protection": bool(vru_protection_active),
                    "main_queue": round(main_queue, 2),
                    "cross_queue": round(cross_queue, 2),
                    "executed_crops": int(executed_crops),
                    "frame_ms": round(frame_ms, 2),
                    "timely": bool(frame_ms <= c.target_deadline_ms),
                    "true_vru_dist_m": round(true_dist, 2),
                }
            )

    # Edie generalized traffic state across the episode
    edie = edie_traffic_state(
        edie_samples,
        x_min_m=0.0,
        x_max_m=c.corridor_length_m,
        t_min_s=0.0,
        t_max_s=c.horizon_s,
    )
    lidar_audit = precomputed_lidar_audit if precomputed_lidar_audit is not None else _audit_intersection_lidar_3d(seed=c.seed)

    lead_time_gain_s = 0.0
    if ego_first_detect_t is not None and fused_first_detect_t is not None:
        lead_time_gain_s = max(0.0, ego_first_detect_t - fused_first_detect_t)
    elif ego_first_detect_t is None and fused_first_detect_t is not None:
        lead_time_gain_s = max(0.0, 5.0 - fused_first_detect_t)

    p95_ms = float(np.percentile(frame_latencies_ms, 95))
    mean_ms = float(np.mean(frame_latencies_ms))
    v2x_kbps = (total_v2x_bytes * 8.0) / (c.horizon_s * 1000.0)

    metrics = {
        "mode": mode,
        "collision": bool(collision_occurred),
        "min_vru_distance_m": round(float(min_vru_dist_m), 3),
        "min_ttc_s": round(float(min_ttc_s), 3) if min_ttc_s < 900.0 else None,
        "peak_decel_mps2": round(float(peak_decel_mps2), 3),
        "rms_jerk_mps3": round(float(np.sqrt(jerk_sq_sum / c.horizon_s)), 3),
        "ego_first_detect_t_s": ego_first_detect_t,
        "fused_first_detect_t_s": fused_first_detect_t,
        "v2i_lead_time_gain_s": round(float(lead_time_gain_s), 2),
        "blind_spot_recovery_rate": round(
            vru_recovered_by_v2i_frames / max(1, vru_occluded_frames), 4
        ),
        "v2x_bandwidth_kbps": round(float(v2x_kbps), 2),
        "cpm_packets_decoded": int(cpm_packets_decoded),
        "timely_rate_30hz": round(timely_frames / max(1, n_steps), 4),
        "p95_latency_ms": round(p95_ms, 2),
        "mean_latency_ms": round(mean_ms, 2),
        "total_crops_encoded": int(total_crops_encoded),
        "total_queue_delay_veh_s": round(float(total_queue_veh_s), 2),
        "vru_protection_triggers": int(vru_green_extensions),
        "edie_flow_vph": round(float(edie.flow_vph), 1),
        "edie_density_vpkm": round(float(edie.density_vpkm), 2),
        "edie_space_mean_speed_kmh": round(float(edie.space_mean_speed_kmh), 2),
        "edie_identity_residual": round(
            abs(edie.flow_vph - edie.density_vpkm * edie.space_mean_speed_kmh), 6
        ),
        "lidar_3d_audit": lidar_audit,
    }

    return {
        "protocol": "drivesense-ad-corridor-e2e-v1",
        "config": {
            "corridor_length_m": c.corridor_length_m,
            "crosswalk_x_m": c.crosswalk_x_m,
            "rsu_pos_xy": list(c.rsu_pos_xy),
            "target_deadline_ms": c.target_deadline_ms,
            "seed": c.seed,
        },
        "metrics": metrics,
        "trace": trace_frames if include_trace else [],
    }


def benchmark_ad_corridor_integration(
    seeds: tuple[int, ...] = (11, 23, 37, 53, 71, 89),
) -> dict[str, Any]:
    """Run paired multi-seed 3-stack ablation of the 5-layer AD + Cooperative Corridor system."""
    modes = ("ego_only_fixed_signal", "v2i_fixed_signal", "drivesense_full_integrated")
    per_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for sd in seeds:
        lidar_audit_sd = _audit_intersection_lidar_3d(seed=sd)
        for m in modes:
            ep = run_ad_corridor_episode(
                mode=m,
                cfg=CorridorIntegrationConfig(seed=sd),
                include_trace=False,
                precomputed_lidar_audit=lidar_audit_sd,
            )
            per_mode[m].append(ep["metrics"])

    summary: list[dict[str, Any]] = []
    for m in modes:
        rows = per_mode[m]
        summary.append(
            {
                "mode": m,
                "n_seeds": len(rows),
                "collision_rate": round(float(np.mean([1.0 if r["collision"] else 0.0 for r in rows])), 4),
                "min_vru_distance_m_mean": round(float(np.mean([r["min_vru_distance_m"] for r in rows])), 3),
                "peak_decel_mps2_mean": round(float(np.mean([r["peak_decel_mps2"] for r in rows])), 3),
                "v2i_lead_time_gain_s_mean": round(float(np.mean([r["v2i_lead_time_gain_s"] for r in rows])), 2),
                "blind_spot_recovery_rate_mean": round(float(np.mean([r["blind_spot_recovery_rate"] for r in rows])), 4),
                "timely_rate_30hz_mean": round(float(np.mean([r["timely_rate_30hz"] for r in rows])), 4),
                "p95_latency_ms_mean": round(float(np.mean([r["p95_latency_ms"] for r in rows])), 2),
                "v2x_bandwidth_kbps_mean": round(float(np.mean([r["v2x_bandwidth_kbps"] for r in rows])), 2),
                "total_queue_delay_veh_s_mean": round(float(np.mean([r["total_queue_delay_veh_s"] for r in rows])), 2),
                "total_crops_encoded_mean": round(float(np.mean([r["total_crops_encoded"] for r in rows])), 1),
                "lidar_f1_3d_mean": round(float(np.mean([r["lidar_3d_audit"]["f1_3d"] for r in rows])), 4),
                "lidar_iou_bev_mean": round(float(np.mean([r["lidar_3d_audit"]["mean_iou_bev"] for r in rows])), 4),
                "per_seed_timely_rate": [r["timely_rate_30hz"] for r in rows],
                "per_seed_queue_delay": [r["total_queue_delay_veh_s"] for r in rows],
                "per_seed_peak_decel": [r["peak_decel_mps2"] for r in rows],
            }
        )

    # Also include one full interactive trace for the integrated stack
    sample_trace = run_ad_corridor_episode(
        mode="drivesense_full_integrated",
        cfg=CorridorIntegrationConfig(seed=seeds[0]),
        include_trace=True,
        precomputed_lidar_audit=per_mode["drivesense_full_integrated"][0]["lidar_3d_audit"],
    )

    return {
        "protocol": "drivesense-ad-corridor-e2e-benchmark-v1",
        "seeds": list(seeds),
        "summary": summary,
        "sample_episode": sample_trace,
    }


def render_ad_corridor_e2e_gif(
    output_gif: str | Path,
    *,
    seed: int = 11,
    stride: int = 2,
    fps: float = 8.0,
) -> dict[str, Any]:
    """Render a crisp 2-panel side-by-side animated GIF comparing Ego-Only vs Full 5-Layer DriveSense-X."""
    import io
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from PIL import Image

    out = Path(output_gif).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    lidar_once = _audit_intersection_lidar_3d(seed=seed)
    ep_ego = run_ad_corridor_episode(
        "ego_only_fixed_signal",
        CorridorIntegrationConfig(seed=seed),
        include_trace=True,
        precomputed_lidar_audit=lidar_once,
    )
    ep_full = run_ad_corridor_episode(
        "drivesense_full_integrated",
        CorridorIntegrationConfig(seed=seed),
        include_trace=True,
        precomputed_lidar_audit=lidar_once,
    )

    tr_ego = ep_ego["trace"]
    tr_full = ep_full["trace"]
    rsu_xy = ep_full["config"]["rsu_pos_xy"]
    cross_x = ep_full["config"]["crosswalk_x_m"]

    frames_pil: list[Image.Image] = []
    # Focus on the active approach & crossing window [t = 0.6s .. 9.6s]
    indices = list(range(6, min(len(tr_ego), len(tr_full), 98), max(1, int(stride))))

    def _draw_panel(ax: plt.Axes, f: dict[str, Any], title: str, is_full: bool) -> None:
        ax.set_facecolor("#0F172A")
        ax.set_xlim(15, 130)
        ax.set_ylim(-2.5, 12.2)
        # Road surface & lane divider
        ax.add_patch(Rectangle((15, -0.5), 115, 8.0, facecolor="#1E293B", edgecolor="none", zorder=1))
        ax.plot([15, 130], [3.5, 3.5], "--", color="#64748B", linewidth=1.1, zorder=2)
        ax.plot([15, 130], [-0.5, -0.5], "-", color="#475569", linewidth=1.2, zorder=2)
        ax.plot([15, 130], [7.5, 7.5], "-", color="#475569", linewidth=1.2, zorder=2)
        # Crosswalk stripes
        for y0 in np.arange(0.0, 7.0, 1.15):
            ax.add_patch(Rectangle((cross_x - 1.5, y0), 3.0, 0.55, facecolor="#E2E8F0", alpha=0.22, zorder=2))

        # RSU + Signal Lamp
        ax.scatter([rsu_xy[0]], [rsu_xy[1]], s=65, color="#A78BFA" if is_full else "#475569", zorder=5)
        ax.text(rsu_xy[0] - 8.5, rsu_xy[1] + 0.6, "RSU (ETSI CPM)" if is_full else "RSU (OFF)",
                color="#C4B5FD" if is_full else "#64748B", fontsize=7.5, fontweight="bold")
        sig = f["signal_phase"]
        sig_col = "#10B981" if sig == "MAIN_GREEN" else ("#F43F5E" if sig == "VRU_PROTECT_RED" else "#F59E0B")
        ax.scatter([cross_x + 3.8], [9.8], s=155, color=sig_col, edgecolor="white", linewidth=1.1, zorder=6)
        ax.text(cross_x + 5.8, 9.5, sig, color=sig_col, fontsize=7.5, fontweight="bold")

        # Bus + Occlusion shadow wedge when Ego is behind Bus
        bus = f["bus"]
        ego = f["ego"]
        vru = f["vru"]
        ax.add_patch(Rectangle((bus["x"] - 5.5, bus["y"] - 1.3), 11.0, 2.6, facecolor="#F59E0B", edgecolor="#FEF3C7", linewidth=1.0, zorder=4))
        ax.text(bus["x"], bus["y"], "BUS", ha="center", va="center", color="#0F172A", fontsize=7.5, fontweight="bold", zorder=5)
        if vru["ego_occluded"]:
            poly = Polygon(
                [(ego["x"] + 2.0, ego["y"]), (bus["x"] - 5.5, bus["y"] + 1.3), (bus["x"] + 5.5, bus["y"] + 1.3), (cross_x + 8.0, 11.2)],
                closed=True, facecolor="#EF4444", alpha=0.10, edgecolor="none", zorder=2,
            )
            ax.add_patch(poly)

        # Ego vehicle
        ax.add_patch(Rectangle((ego["x"] - 2.3, ego["y"] - 1.0), 4.6, 2.0, facecolor="#38BDF8", edgecolor="white", linewidth=1.0, zorder=5))
        ax.text(ego["x"], ego["y"] - 1.9, f"EGO v={ego['v']:.1f}m/s  a={ego['a']:+.1f}",
                ha="center", va="top", color="#7DD3FC", fontsize=7.5, fontweight="bold")

        # VRU + V2I beam + IMM forecast
        if is_full and vru["fused_visible"] and vru["ego_occluded"]:
            ax.plot([rsu_xy[0], vru["x"]], [rsu_xy[1], vru["y"]], "--", color="#A78BFA", linewidth=1.6, zorder=4)
        vru_col = "#10B981" if vru["fused_visible"] else "#EF4444"
        ax.scatter([vru["x"]], [vru["y"]], s=55, color=vru_col, edgecolor="white", linewidth=0.8, zorder=6)
        vru_lbl = "VRU (V2I Recovered!)" if (is_full and vru["ego_occluded"] and vru["fused_visible"]) else (
            "VRU (BLIND SPOT!)" if vru["ego_occluded"] else "VRU"
        )
        ax.text(vru["x"] + 1.8, vru["y"] + 0.3, vru_lbl, color=vru_col, fontsize=7.5, fontweight="bold", zorder=6)

        if f["imm_forecast"]:
            arr = np.asarray(f["imm_forecast"], dtype=np.float64)
            ax.plot(arr[:, 0], arr[:, 1], "o-", color="#38BDF8", markersize=2.6, linewidth=1.1, alpha=0.85, zorder=5)

        # Latency / SLA badge
        lat_col = "#10B981" if f["timely"] else "#EF4444"
        sla_txt = f"Frame: {f['frame_ms']:.1f} ms ({'30Hz OK' if f['timely'] else 'MISS!'}) | Crops: {f['executed_crops']} | Queue: {f['main_queue'] + f['cross_queue']:.1f}"
        ax.text(16.5, 11.1, sla_txt, color=lat_col, fontsize=8.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B111B", edgecolor=lat_col, alpha=0.9))
        ax.set_title(title, color="#F8FAFC", fontsize=9.8, fontweight="bold", pad=6)
        ax.set_ylabel("Lateral y (m)", color="#94A3B8", fontsize=8.0)
        ax.tick_params(colors="#94A3B8", labelsize=7.5)
        for sp in ax.spines.values():
            sp.set_color("#25344D")

    for idx in indices:
        fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(10.6, 5.8), facecolor="#0B111B")
        fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.09, hspace=0.34)
        t_now = tr_full[idx]["t_s"]
        _draw_panel(ax_top, tr_ego[idx], f"(A) Baseline: Ego-Only + Static Compute + Fixed Signal  [t = {t_now:.1f} s]", False)
        _draw_panel(ax_bot, tr_full[idx], f"(B) DriveSense-X Full 5-Layer Stack (V2I + VFF-RLS/PI + IMM + Max-P/VRU)  [t = {t_now:.1f} s]", True)
        ax_bot.set_xlabel("Corridor Longitudinal Position x (m)", color="#94A3B8", fontsize=8.5)
        fig.suptitle("DriveSense-X End-to-End 5-Layer Autonomous Driving & Cooperative Corridor Ablation", color="#F8FAFC", fontsize=11.0, fontweight="bold")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=115, facecolor="#0B111B")
        plt.close(fig)
        buf.seek(0)
        frames_pil.append(Image.open(buf).convert("RGB").copy())

    duration_ms = int(round(1000.0 / max(1.0, fps)))
    frames_pil[0].save(
        out,
        save_all=True,
        append_images=frames_pil[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return {
        "output_gif": str(out),
        "frames_rendered": len(frames_pil),
        "fps": fps,
        "ego_metrics": ep_ego["metrics"],
        "full_metrics": ep_full["metrics"],
    }
