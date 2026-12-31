"""Virtual traffic sensor arrays, online anomaly monitoring, and full-stream ITS analytics.

Operates directly on any DriveSense-X ``tracks.jsonl`` output (dashcam, roadside camera,
or simulated corridor) to extract:
  1. Per-zone vehicle/VRU volumes, occupancy, dwell times, queue counts, and screenline crossings
  2. Timestamped operational road anomaly episodes (hard braking, lane stoppage, VRU near-miss,
     track-ID churn burst, and congestion-wave onset)
  3. Real-track IMM probabilistic forecasting backtest (ADE, FDE, minADE_3, NLL, 90% coverage)
  4. Edie macroscopic traffic flow + onboard compute/latency summary
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from math import hypot, isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ..track_io import read_track_records
from ..forecasting_prob import IMMForecaster, evaluate_probabilistic_forecaster
from ..smart_transport.safety_surrogates import compute_drac, compute_ttc
from ..smart_transport.traffic_flow import (
    VEHICLE_CLASS_IDS,
    VRU_CLASS_IDS,
    BirdEyeProjector,
    analyze_tracks_jsonl_its,
)


@dataclass(frozen=True)
class VirtualZone:
    """Metric ground-plane rectangular monitoring zone (meters)."""

    name: str
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    screenline_x_m: float | None = None

    def contains(self, x_m: float, y_m: float) -> bool:
        return self.x_min_m <= x_m <= self.x_max_m and self.y_min_m <= y_m <= self.y_max_m

    def dwell_fraction(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """Fraction of a straight segment inside the rectangular zone."""
        enter, leave = 0., 1.
        for start, delta, lower, upper in (
            (x0, x1 - x0, self.x_min_m, self.x_max_m),
            (y0, y1 - y0, self.y_min_m, self.y_max_m),
        ):
            if delta == 0.:
                if not lower <= start <= upper:
                    return 0.
                continue
            a, b = sorted(((lower - start) / delta, (upper - start) / delta))
            enter, leave = max(enter, a), min(leave, b)
        return max(0., leave - enter)


@dataclass(frozen=True)
class AnomalyEvent:
    """Detected operational traffic or perception anomaly episode."""

    event_id: int
    kind: str
    severity: str
    sequence: str
    start_time_s: float
    end_time_s: float
    involved_track_ids: tuple[int, ...]
    peak_value: float
    unit: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ROAD_ZONES = (
    VirtualZone("near_approach", x_min_m=5.0, x_max_m=25.0, y_min_m=-8.0, y_max_m=8.0, screenline_x_m=15.0),
    VirtualZone("mid_corridor", x_min_m=25.0, x_max_m=55.0, y_min_m=-10.0, y_max_m=10.0, screenline_x_m=40.0),
    VirtualZone("vru_conflict_band", x_min_m=5.0, x_max_m=35.0, y_min_m=-7.5, y_max_m=7.5),
)


class GroundTrackSmoother:
    """Range-aware 2D constant-velocity Kalman filter for noisy monocular ground projections.

    Monocular footpoint projection amplifies vertical bounding-box jitter quadratically
    with range (dx/dv ~ x^2 / (f * h)). Filtering each track in metric road coordinates
    with range-dependent measurement noise prevents spurious speed spikes, Edie flow
    overestimation, and false hard-braking alerts.
    """

    def __init__(self, *, process_accel_std: float = 2.2):
        self.process_accel_std = float(process_accel_std)
        self._filters: dict[int, tuple[float, np.ndarray, np.ndarray]] = {}

    def reset_sequence(self) -> None:
        self._filters.clear()

    def expire_before(self, cutoff: float) -> None:
        """Discard inactive track filters on long-running camera streams."""
        self._filters = {key: row for key, row in self._filters.items() if row[0] >= cutoff}

    def update(self, track_id: int, timestamp: float, x_m: float, y_m: float, *, metric: bool = False) -> tuple[float, float, float, float]:
        """Return filtered ``(x_m, y_m, vx_mps, vy_mps)`` for track_id at timestamp."""
        z = np.array([float(x_m), float(y_m)], dtype=np.float64)
        # Monocular range-dependent measurement std: longitudinal grows ~ x^2, lateral grows ~ x
        # A metric track (e.g. SUMO world coordinates) has no monocular
        # depth error. Its accuracy cannot depend on the choice of origin.
        r_dist = 4.0 if metric else max(4.0, float(x_m))
        sig_x = 0.20 + 0.0018 * (r_dist ** 2)
        sig_y = 0.14 + 0.009 * r_dist
        r_mat = np.diag([sig_x ** 2, sig_y ** 2])

        prev = self._filters.get(track_id)
        if prev is None or not (0.0 < timestamp - prev[0] <= 1.5):
            state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
            cov = np.diag([sig_x ** 2, sig_y ** 2, 16.0, 9.0])
            self._filters[track_id] = (timestamp, state, cov)
            return float(state[0]), float(state[1]), 0.0, 0.0

        t_prev, state, cov = prev
        dt = float(timestamp - t_prev)
        f_mat = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        q_val = self.process_accel_std ** 2
        dt2, dt3, dt4 = dt ** 2, dt ** 3, dt ** 4
        q_mat = q_val * np.array([
            [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
            [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
            [0.5 * dt3, 0.0, dt2, 0.0],
            [0.0, 0.5 * dt3, 0.0, dt2],
        ], dtype=np.float64)

        state_pred = f_mat @ state
        cov_pred = f_mat @ cov @ f_mat.T + q_mat

        h_mat = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        innov = z - h_mat @ state_pred
        s_mat = h_mat @ cov_pred @ h_mat.T + r_mat
        k_gain = cov_pred @ h_mat.T @ np.linalg.inv(s_mat)
        state_upd = state_pred + k_gain @ innov
        i_kh = np.eye(4) - k_gain @ h_mat
        cov_upd = i_kh @ cov_pred @ i_kh.T + k_gain @ r_mat @ k_gain.T
        cov_upd = 0.5 * (cov_upd + cov_upd.T)
        self._filters[track_id] = (timestamp, state_upd, cov_upd)
        return float(state_upd[0]), float(state_upd[1]), float(state_upd[2]), float(state_upd[3])


class VirtualTrafficSensorArray:
    """Multi-zone virtual loop, occupancy, queue, and dwell-time monitor."""

    def __init__(self, zones: tuple[VirtualZone, ...] = DEFAULT_ROAD_ZONES, *, queue_speed_mps: float = 1.5):
        self.zones = tuple(zones)
        self.queue_speed_mps = float(queue_speed_mps)
        self.reset()

    def reset(self) -> None:
        self._frame_count = 0
        self._last_pos: dict[tuple[str, int], tuple[float, float, float]] = {}
        self._zone_stats: dict[str, dict[str, Any]] = {
            z.name: {
                "unique_vehicles": set(),
                "unique_vrus": set(),
                "vehicle_dwell_s": defaultdict(float),
                "vru_dwell_s": defaultdict(float),
                "occupancy_frames": 0,
                "max_concurrent_vehicles": 0,
                "max_queue_vehicles": 0,
                "queue_total": 0,
                "screenline_crossings_fwd": 0,
                "screenline_crossings_rev": 0,
            }
            for z in self.zones
        }

    def reset_sequence(self) -> None:
        """Clear per-sequence motion history when switching video sequences."""
        self._last_pos.clear()

    def update(self, timestamp: float, objects: list[dict[str, Any]], *, sequence: str = "default") -> None:
        """Ingest one frame of projected objects: ``{track_id, class_id, x_m, y_m, speed_mps}``."""
        self._frame_count += 1
        t = float(timestamp)
        zone_veh_now: dict[str, int] = {z.name: 0 for z in self.zones}
        zone_queue_now: dict[str, int] = {z.name: 0 for z in self.zones}
        zone_occ_now: dict[str, bool] = {z.name: False for z in self.zones}

        for obj in objects:
            tid = int(obj["track_id"])
            seq_tid = (sequence, tid)
            cid = int(obj["class_id"])
            x_m, y_m = float(obj["x_m"]), float(obj["y_m"])
            prev = self._last_pos.get(seq_tid)
            dt = (t - prev[0]) if prev is not None and 0.0 < (t - prev[0]) <= 1.5 else 0.0
            speed = obj.get("speed_mps")
            if speed is None:
                speed = hypot(x_m - prev[1], y_m - prev[2]) / dt if (prev is not None and dt > 1e-6) else 0.0

            is_veh = cid in VEHICLE_CLASS_IDS
            is_vru = cid in VRU_CLASS_IDS

            for z in self.zones:
                st = self._zone_stats[z.name]
                if z.contains(x_m, y_m):
                    zone_occ_now[z.name] = True
                    if is_veh:
                        st["unique_vehicles"].add(seq_tid)
                        zone_veh_now[z.name] += 1
                        if speed <= self.queue_speed_mps:
                            zone_queue_now[z.name] += 1
                    elif is_vru:
                        st["unique_vrus"].add(seq_tid)
                if prev is None or dt <= 0.0:
                    continue
                x0, y0 = prev[1], prev[2]
                dwell = dt * z.dwell_fraction(x0, y0, x_m, y_m)
                if dwell > 0. and (is_veh or is_vru):
                    key = "vehicle_dwell_s" if is_veh else "vru_dwell_s"
                    st[key][seq_tid] += dwell
                    st["unique_vehicles" if is_veh else "unique_vrus"].add(seq_tid)

                # Interpolate lateral position at the actual crossing.
                sl = z.screenline_x_m
                if sl is not None and (x0 < sl <= x_m or x0 > sl >= x_m):
                    # Use positive interpolation weights without dividing, so a
                    # crossing exactly at either endpoint stays on the line.
                    width = abs(x_m - x0)
                    weighted_y = y0 * abs(x_m - sl) + y_m * abs(sl - x0)
                    if z.y_min_m * width <= weighted_y <= z.y_max_m * width:
                        direction = "fwd" if x_m > x0 else "rev"
                        st[f"screenline_crossings_{direction}"] += 1

            self._last_pos[seq_tid] = (t, x_m, y_m)

        for z in self.zones:
            st = self._zone_stats[z.name]
            if zone_occ_now[z.name]:
                st["occupancy_frames"] += 1
            st["max_concurrent_vehicles"] = max(st["max_concurrent_vehicles"], zone_veh_now[z.name])
            st["max_queue_vehicles"] = max(st["max_queue_vehicles"], zone_queue_now[z.name])
            st["queue_total"] += zone_queue_now[z.name]

    def summary(self) -> dict[str, Any]:
        frames = max(1, self._frame_count)
        out = {}
        for z in self.zones:
            st = self._zone_stats[z.name]
            veh_dwells = list(st["vehicle_dwell_s"].values())
            vru_dwells = list(st["vru_dwell_s"].values())
            out[z.name] = {
                "unique_vehicles": len(st["unique_vehicles"]),
                "unique_vrus": len(st["unique_vrus"]),
                "occupancy_ratio": st["occupancy_frames"] / frames,
                "max_concurrent_vehicles": st["max_concurrent_vehicles"],
                "mean_queue_vehicles": st["queue_total"] / frames,
                "max_queue_vehicles": st["max_queue_vehicles"],
                "mean_vehicle_dwell_s": float(np.mean(veh_dwells)) if veh_dwells else 0.0,
                "mean_vru_dwell_s": float(np.mean(vru_dwells)) if vru_dwells else 0.0,
                "screenline_crossings_fwd": st["screenline_crossings_fwd"],
                "screenline_crossings_rev": st["screenline_crossings_rev"],
            }
        return out


class TrafficAnomalyMonitor:
    """Online detector for 5 operational road-traffic & perception anomaly classes."""

    def __init__(
        self,
        *,
        hard_brake_mps2: float = -3.5,
        stopped_speed_mps: float = 0.5,
        stopped_duration_s: float = 3.0,
        vru_ttc_threshold_s: float = 2.5,
        vru_close_distance_m: float = 4.0,
        churn_multiplier: float = 2.5,
    ):
        self.hard_brake_mps2 = float(hard_brake_mps2)
        self.stopped_speed_mps = float(stopped_speed_mps)
        self.stopped_duration_s = float(stopped_duration_s)
        self.vru_ttc_threshold_s = float(vru_ttc_threshold_s)
        self.vru_close_distance_m = float(vru_close_distance_m)
        self.churn_multiplier = float(churn_multiplier)
        self.reset()

    def reset(self) -> None:
        self._events: list[AnomalyEvent] = []
        self._next_event_id = 1
        self._track_state: dict[int, dict[str, Any]] = {}
        self._recent_ids: deque[set[int]] = deque(maxlen=25)
        self._new_id_window: deque[int] = deque(maxlen=25)
        self._speed_window: deque[float] = deque(maxlen=25)
        self._active_episodes: dict[tuple[str, tuple[int, ...], str], int] = {}
        self._sequence: str | None = None

    def reset_sequence(self) -> None:
        """Clear transient per-sequence tracking state at video sequence boundaries."""
        self._track_state.clear()
        self._recent_ids.clear()
        self._new_id_window.clear()
        self._speed_window.clear()
        self._active_episodes.clear()

    def _record_or_extend(
        self,
        *,
        kind: str,
        severity: str,
        sequence: str,
        timestamp: float,
        track_ids: tuple[int, ...],
        value: float,
        unit: str,
        summary: str,
    ) -> None:
        key = (kind, track_ids, unit)
        idx = self._active_episodes.get(key)
        if idx is not None:
            prev = self._events[idx]
            if 0 <= timestamp - prev.end_time_s <= 1.2:
                # Merge consecutive detections into one clean episode
                peak = min(prev.peak_value, value) if kind in ("SUDDEN_HARD_BRAKING", "VRU_NEAR_MISS_CONFLICT", "CONGESTION_WAVE_ONSET") else max(prev.peak_value, value)
                self._events[idx] = AnomalyEvent(
                    event_id=prev.event_id,
                    kind=prev.kind,
                    severity="HIGH" if "HIGH" in (prev.severity, severity) else prev.severity,
                    sequence=prev.sequence,
                    start_time_s=prev.start_time_s,
                    end_time_s=timestamp,
                    involved_track_ids=prev.involved_track_ids,
                    peak_value=float(peak),
                    unit=prev.unit,
                    summary=summary if peak == value else prev.summary,
                )
                return
        ev = AnomalyEvent(
            event_id=self._next_event_id,
            kind=kind,
            severity=severity,
            sequence=sequence,
            start_time_s=timestamp,
            end_time_s=timestamp,
            involved_track_ids=track_ids,
            peak_value=float(value),
            unit=unit,
            summary=summary,
        )
        self._next_event_id += 1
        self._active_episodes[key] = len(self._events)
        self._events.append(ev)

    def update(self, sequence: str, timestamp: float, objects: list[dict[str, Any]]) -> None:
        t = float(timestamp)
        if self._sequence != sequence:
            self.reset_sequence()
            self._sequence = sequence
        # Compare with the same 25 frames as the churn baseline, independent
        # of the live kinematics retention period and cleanup cadence.
        current_ids = {int(obj["track_id"]) for obj in objects}
        new_ids_this_frame = len(current_ids - set().union(*self._recent_ids))
        self._recent_ids.append(current_ids)
        veh_kinematics: list[tuple[int, np.ndarray, np.ndarray]] = []
        vru_kinematics: list[tuple[int, np.ndarray, np.ndarray]] = []
        veh_speeds_now: list[float] = []

        for obj in objects:
            tid = int(obj["track_id"])
            cid = int(obj["class_id"])
            pos = np.array([float(obj["x_m"]), float(obj["y_m"])], dtype=np.float64)

            prev = self._track_state.get(tid)
            vel = np.zeros(2, dtype=np.float64)
            speed = 0.0
            if prev is not None and 0.0 < (t - prev["t"]) <= 1.2:
                dt = t - prev["t"]
                # Prefer the filter's velocity state. Differentiating filtered
                # positions again amplifies warm-up transients at high FPS.
                if "vx_mps" in obj and "vy_mps" in obj:
                    vel = np.array([float(obj["vx_mps"]), float(obj["vy_mps"])])
                elif "vx" in obj and "vy" in obj:
                    vel = np.array([float(obj["vx"]), float(obj["vy"])])
                else:
                    raw_vel = (pos - prev["pos"]) / dt
                    vel = 0.45 * raw_vel + 0.55 * prev["vel"] if prev["has_vel"] else raw_vel
                speed = float(np.linalg.norm(vel))
                obs_count = prev["obs_count"] + 1
                accel_ema = prev["accel_ema"]
                if cid in VEHICLE_CLASS_IDS and prev["has_vel"] and obs_count >= 4:
                    inst_accel = (speed - prev["speed"]) / dt
                    accel_ema = 0.5 * inst_accel + 0.5 * accel_ema
                    if accel_ema <= self.hard_brake_mps2 and prev["speed"] >= 3.0:
                        self._record_or_extend(
                            kind="SUDDEN_HARD_BRAKING",
                            severity="HIGH" if accel_ema <= -5.0 else "MEDIUM",
                            sequence=sequence,
                            timestamp=t,
                            track_ids=(tid,),
                            value=accel_ema,
                            unit="m/s^2",
                            summary=f"Vehicle #{tid} hard deceleration ({accel_ema:.2f} m/s^2)",
                        )
                # Stopped-in-lane duration tracking
                if cid in VEHICLE_CLASS_IDS and speed <= self.stopped_speed_mps:
                    stopped_s = prev["stopped_s"] + dt
                else:
                    stopped_s = 0.0
                if cid in VEHICLE_CLASS_IDS and stopped_s >= self.stopped_duration_s:
                    self._record_or_extend(
                        kind="STOPPED_VEHICLE_IN_LANE",
                        severity="MEDIUM",
                        sequence=sequence,
                        timestamp=t,
                        track_ids=(tid,),
                        value=stopped_s,
                        unit="s",
                        summary=f"Vehicle #{tid} stationary in corridor for {stopped_s:.1f}s",
                    )
                self._track_state[tid] = {
                    "t": t, "pos": pos, "vel": vel, "speed": speed, "has_vel": True,
                    "stopped_s": stopped_s, "obs_count": obs_count, "accel_ema": accel_ema,
                }
            else:
                self._track_state[tid] = {
                    "t": t, "pos": pos, "vel": vel, "speed": 0.0, "has_vel": False,
                    "stopped_s": 0.0, "obs_count": 1, "accel_ema": 0.0,
                }

            if cid in VEHICLE_CLASS_IDS:
                veh_kinematics.append((tid, pos, vel))
                if self._track_state[tid]["has_vel"]:
                    veh_speeds_now.append(speed)
            elif cid in VRU_CLASS_IDS:
                vru_kinematics.append((tid, pos, vel))

        # 3. Vehicle–VRU near-miss conflict scan
        for v_id, v_pos, v_vel in veh_kinematics:
            for u_id, u_pos, u_vel in vru_kinematics:
                dist = float(np.linalg.norm(u_pos - v_pos))
                if dist > 25.0:
                    continue
                ttc, _ = compute_ttc(tuple(v_pos), tuple(v_vel), tuple(u_pos), tuple(u_vel), collision_radius_m=2.0)
                imminent = isfinite(ttc) and ttc <= self.vru_ttc_threshold_s
                if imminent or (
                    dist <= self.vru_close_distance_m and float(np.linalg.norm(v_vel)) >= 2.0
                ):
                    metric_val = ttc if imminent else dist
                    self._record_or_extend(
                        kind="VRU_NEAR_MISS_CONFLICT",
                        severity="HIGH" if imminent and ttc <= 1.5 else "MEDIUM",
                        sequence=sequence,
                        timestamp=t,
                        track_ids=(v_id, u_id),
                        value=metric_val,
                        unit="s" if imminent else "m",
                        summary=f"Vehicle #{v_id} vs VRU #{u_id} conflict (dist={dist:.1f}m, TTC={ttc:.2f}s)" if imminent
                                else f"Vehicle #{v_id} close proximity to VRU #{u_id} (dist={dist:.1f}m)",
                    )

        # 4. Track-ID churn spike (perception instability alert)
        if len(self._new_id_window) >= 8:
            baseline = max(1.0, float(np.median(self._new_id_window)))
            if new_ids_this_frame >= max(4, int(np.ceil(baseline * self.churn_multiplier))):
                self._record_or_extend(
                    kind="TRACK_ID_CHURN_SPIKE",
                    severity="LOW",
                    sequence=sequence,
                    timestamp=t,
                    track_ids=(),
                    value=float(new_ids_this_frame),
                    unit="new_ids/frame",
                    summary=f"ID churn burst: {new_ids_this_frame} new tracks in 1 frame (median={baseline:.1f})",
                )
        self._new_id_window.append(new_ids_this_frame)

        # 5. Congestion wave onset (sudden corridor mean speed drop with >= 3 vehicles)
        if len(veh_speeds_now) >= 3:
            mean_v = float(np.mean(veh_speeds_now))
            if len(self._speed_window) >= 8:
                base_v = float(np.median(self._speed_window))
                if base_v >= 4.0 and mean_v <= 0.55 * base_v:
                    self._record_or_extend(
                        kind="CONGESTION_WAVE_ONSET",
                        severity="MEDIUM",
                        sequence=sequence,
                        timestamp=t,
                        track_ids=(),
                        value=mean_v * 3.6,
                        unit="km/h",
                        summary=f"Corridor speed dropped from {base_v*3.6:.1f} to {mean_v*3.6:.1f} km/h ({len(veh_speeds_now)} vehs)",
                    )
            self._speed_window.append(mean_v)

    def expire_before(self, cutoff: float) -> None:
        """Forget stale live IDs and closed episodes without reusing event IDs."""
        self._track_state = {tid: row for tid, row in self._track_state.items() if row["t"] >= cutoff}
        # Remap only active indices. Rebuilding from all retained events
        # could reopen an older sequence when two videos share track IDs.
        kept = []
        active = {}
        for i, ev in enumerate(self._events):
            if ev.end_time_s < cutoff:
                continue
            key = (ev.kind, ev.involved_track_ids, ev.unit)
            if self._active_episodes.get(key) == i:
                active[key] = len(kept)
            kept.append(ev)
        self._events = kept
        self._active_episodes = active

    def events_after(self, event_id: int) -> tuple[AnomalyEvent, ...]:
        """Return newly opened events even if older entries have been pruned."""
        index = len(self._events)
        while index and self._events[index - 1].event_id > event_id:
            index -= 1
        return tuple(self._events[index:])

    @property
    def events(self) -> tuple[AnomalyEvent, ...]:
        """Return currently detected anomaly episodes."""
        return tuple(self._events)

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = defaultdict(int)
        for ev in self._events:
            counts[ev.kind] += 1
        return {
            "total_anomalies": len(self._events),
            "counts_by_kind": dict(sorted(counts.items())),
            "events": [ev.to_dict() for ev in self._events],
        }


def _forecast_step(times: np.ndarray, history: int, max_step: float) -> float | None:
    """Choose cadence from history alone. Only score actuals on that grid."""
    gaps = np.diff(times)
    if not np.isfinite(gaps).all() or np.any(gaps <= 1e-4):
        return None
    step = float(np.median(gaps[:history - 1]))
    # Allow rounding in tracks exported with millisecond timestamps.
    if step > max_step + 1e-9 or not np.allclose(gaps, step, rtol=0.0, atol=1e-3 + 1e-9):
        return None
    return step


def backtest_trajectories(
    trajectories: dict, forecast_history: int = 5, forecast_horizon: int = 5,
) -> dict[str, Any]:
    """Use the same sample selection for JSONL reports and stored telemetry."""
    # Backtest 3-mode IMM probabilistic forecaster directly on real tracked trajectories
    imm = IMMForecaster(meas_noise_std=0.35)
    fcs, gts = [], []
    min_len = forecast_history + forecast_horizon
    for pts in trajectories.values():
        pts = sorted(pts, key=lambda item: item[0])
        if len(pts) < min_len:
            continue
        # Sample up to 3 windows per track to keep runtime fast even on 20k-frame files
        starts = len(pts) - min_len + 1
        for start in np.linspace(0, starts - 1, min(starts, 3), dtype=int):
            win = pts[start : start + min_len]
            ts = np.array([p[0] for p in win], dtype=np.float64)
            dt_med = _forecast_step(ts, forecast_history, 0.6)
            if dt_med is None:
                continue
            xy = np.array([p[1] for p in win], dtype=np.float64)
            fcs.append(imm.forecast(ts[:forecast_history], xy[:forecast_history], horizon=forecast_horizon, dt_s=dt_med))
            gts.append(xy[forecast_history:])
            if len(fcs) >= 200:
                break
        if len(fcs) >= 200:
            break

    return (
        evaluate_probabilistic_forecaster(fcs, gts, coverage_level=0.90)
        if fcs else {"samples": 0, "note": "No contiguous tracks long enough for forecasting backtest"}
    )

def process_tracks_jsonl_full_analytics(
    tracks_jsonl: Path,
    *,
    projector: Any | None = None,
    homography_path: Path | None = None,
    forecast_history: int = 5,
    forecast_horizon: int = 5,
) -> dict[str, Any]:
    """Run full ITS + IMM forecasting + virtual sensor + anomaly analytics on any ``tracks.jsonl``."""
    for name, count, minimum in (("forecast_history", forecast_history, 2),
                                 ("forecast_horizon", forecast_horizon, 1)):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    path = Path(tracks_jsonl).resolve()
    if projector is not None:
        proj = projector
        proj_kind = type(proj).__name__
    elif homography_path is not None:
        from ..cooperation.extrinsics import HomographyGroundProjector

        proj = HomographyGroundProjector.load(Path(homography_path))
        proj_kind = f"HomographyGroundProjector({proj.camera_id})"
    else:
        proj = BirdEyeProjector()
        proj_kind = "BirdEyeProjector"
    its_base = analyze_tracks_jsonl_its(path, projector=proj)

    smoother = GroundTrackSmoother()
    sensors = VirtualTrafficSensorArray()
    anomalies = TrafficAnomalyMonitor()
    trajectories: dict[tuple[str, int], list[tuple[float, tuple[float, float]]]] = defaultdict(list)

    stream = read_track_records(path)
    try:
        header = next(stream, None)
        if not header or header.get("type") != "tracks":
            raise ValueError(f"Expected DriveSense-X tracks JSONL at {path}")
        current_seq = None
        for row in stream:
            frame = row.get("frame") or {}
            seq = str(frame.get("sequence") or "default")
            t = float(frame.get("time_seconds") or 0.0)
            if current_seq is not None and seq != current_seq:
                smoother.reset_sequence()
                sensors.reset_sequence()
                anomalies.reset_sequence()
            current_seq = seq
            objs = []
            for tr in row.get("tracks") or []:
                if "x_m" in tr and "y_m" in tr:
                    pt = (float(tr["x_m"]), float(tr["y_m"]))
                else:
                    pt = proj.project_bbox_footpoint(tr["bbox"])
                if pt is None:
                    continue
                tid = int(tr["track_id"])
                sx, sy, svx, svy = smoother.update(tid, t, pt[0], pt[1], metric="x_m" in tr and "y_m" in tr)
                objs.append({
                    "track_id": tid, "class_id": int(tr["class_id"]),
                    "x_m": sx, "y_m": sy, "speed_mps": hypot(svx, svy),
                    "vx_mps": svx, "vy_mps": svy,
                })
                trajectories[(seq, tid)].append((t, (sx, sy)))
            sensors.update(t, objs, sequence=seq)
            anomalies.update(seq, t, objs)
    finally:
        stream.close()

    forecast_eval = backtest_trajectories(trajectories, forecast_history, forecast_horizon)

    return {
        "protocol": "drivesense-road-intelligence-v1",
        "source_tracks_jsonl": str(path),
        "projector": proj_kind,
        "traffic_and_compute": its_base,
        "virtual_sensors": sensors.summary(),
        "anomalies": anomalies.summary(),
        "imm_forecasting_backtest": forecast_eval,
    }
