"""Real-time event-driven streaming road intelligence engine & SSE formatter.

Processes frame-by-frame perception packets (from live camera trackers, ``tracks.jsonl``
replays, or edge MQTT/HTTP feeds) in bounded O(W) memory, computing per-frame:
  - Range-aware Kalman-smoothed metric ground trajectories (x, y, vx, vy)
  - Rolling-window Edie macroscopic flow, density, and space-mean speed
  - Instantaneous virtual loop occupancy and queue length per zone
  - Live Mobileye Responsibility-Sensitive Safety (RSS) longitudinal/lateral envelope audits
  - Newly triggered traffic anomaly episode deltas
  - RFC-8895 Server-Sent Events (SSE) wire payloads for browser push streaming
"""

from __future__ import annotations

from collections import deque
import json
from math import hypot, isfinite
from pathlib import Path
from typing import Any, Iterator

from ..track_io import read_track_records, track_box
from ..planning.risk_field import RSSParams, audit_rss_safety_envelope
from ..smart_transport.traffic_flow import VEHICLE_CLASS_IDS, VRU_CLASS_IDS, BirdEyeProjector
from .road_intelligence import (
    DEFAULT_ROAD_ZONES,
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
    VirtualZone,
)


class StreamingRoadEngine:
    """Bounded-memory real-time road analytics & safety telemetry stream processor."""

    def __init__(
        self,
        *,
        window_s: float = 10.0,
        road_segment_len_m: float = 55.0,
        zones: tuple[VirtualZone, ...] = DEFAULT_ROAD_ZONES,
        rss_params: RSSParams = RSSParams(),
        projector: BirdEyeProjector | None = None,
    ):
        self.window_s = float(window_s)
        self.road_segment_len_m = float(road_segment_len_m)
        if not all(isfinite(x) and x > 0 for x in (self.window_s, self.road_segment_len_m)):
            raise ValueError("Rolling window and road length must be finite and positive")
        self.zones = tuple(zones)
        self.rss_params = rss_params
        self.projector = projector or BirdEyeProjector()
        self.smoother = GroundTrackSmoother()
        self._zone_history: deque[tuple[float, list[dict[str, Any]]]] = deque()
        self._last_cleanup: float | None = None
        self.anomalies = TrafficAnomalyMonitor()

        self._cur_seq: str | None = None
        self._last_ts: float | None = None
        self._frame_count = 0
        self._last_event_id = 0
        self._first_ts: float | None = None
        self._vehicle_positions: dict[int, tuple[float, float]] = {}
        # Corridor-clipped segments (entry time, exit time, longitudinal speed).
        # A vehicle may enter or exit between frames.
        self._edie_window: deque[tuple[float, float, float]] = deque()

    @property
    def sensors(self) -> VirtualTrafficSensorArray:
        """A snapshot for the current window. Offline analytics retain the full run."""
        snapshot = VirtualTrafficSensorArray(zones=self.zones)
        for ts, objects in self._zone_history:
            snapshot.update(ts, objects, sequence=self._cur_seq)
        return snapshot

    def reset_sequence(self, sequence: str) -> None:
        self._cur_seq = sequence
        self._last_ts = None
        self.smoother.reset_sequence()
        self._zone_history.clear()
        self._last_cleanup = None
        self.anomalies.expire_before(float("inf"))
        self.anomalies.reset_sequence()
        self._edie_window.clear()
        self._first_ts = None
        self._vehicle_positions.clear()

    def _add_segment(self, tid: int, ts: float, x: float) -> None:
        previous = self._vehicle_positions.get(tid)
        self._vehicle_positions[tid] = (ts, x)
        if previous is None:
            return
        t0, x0 = previous
        dt, dx = ts - t0, x - x0
        if dt < 1e-3 or dt > 2.0:
            return
        # Use the same near boundary and segment time limits as the offline
        # Edie estimator. Transverse motion does not add longitudinal distance.
        lo, hi = 5.0, 5.0 + self.road_segment_len_m
        if abs(dx) < 1e-9:
            if lo <= x0 <= hi:
                self._edie_window.append((t0, ts, 0.0))
            return
        a, b = sorted(((lo - x0) / dx, (hi - x0) / dx))
        start = t0 + dt * max(0.0, a)
        end = t0 + dt * min(1.0, b)
        if end > start:
            self._edie_window.append((start, end, abs(dx) / dt))

    def _edie(self, ts: float) -> dict[str, float]:
        if self._first_ts is None:
            self._first_ts = ts
        left = max(self._first_ts, ts - self.window_s)
        span = ts - left
        while self._edie_window and self._edie_window[0][1] <= left:
            self._edie_window.popleft()
        distance = duration = 0.0
        for start, end, speed in self._edie_window:
            # Segments ending on the same frame can have different exit times.
            dt = max(0.0, end - max(left, start))
            duration += dt
            distance += dt * speed
        area = self.road_segment_len_m * span
        return {
            "window_s": round(span, 6),
            "flow_vph": round(distance * 3600 / area, 1) if area else 0.0,
            "density_veh_per_km": round(duration * 1000 / area, 2) if area else 0.0,
            "space_mean_speed_kmh": round(distance * 3.6 / duration, 2) if duration > 1e-9 else 0.0,
        }

    def ingest_frame(self, record: dict[str, Any]) -> dict[str, Any]:
        """Process one tracker frame record (native DriveSense-X or flat schema) and return live telemetry."""
        frame_obj = record.get("frame") if isinstance(record.get("frame"), dict) else {}
        seq = str(frame_obj.get("sequence") or record.get("sequence") or "default")
        frame_idx = int(frame_obj.get("index", record.get("frame_index", self._frame_count)))
        raw_ts = frame_obj.get("time_seconds")
        if raw_ts is None:
            raw_ts = record.get("timestamp", frame_idx * 0.2)
        ts = float(raw_ts)
        if not isfinite(ts) or (seq == self._cur_seq and self._last_ts is not None and ts <= self._last_ts):
            raise ValueError("Frame timestamps must be finite and strictly increasing within a sequence")

        # Validate before changing even the sequence, so a failed record can be retried.
        ego = record.get("ego_state") or {}
        ego_x = float(ego.get("x_m", 0.0))
        ego_y = float(ego.get("y_m", 0.0))
        ego_vx = float(ego.get("vx_mps", 10.0))
        ego_vy = float(ego.get("vy_mps", 0.0))
        if not all(isfinite(v) for v in (ego_x, ego_y, ego_vx, ego_vy)):
            raise ValueError("Ego coordinates and velocity must be finite")
        observations = []
        ids = set()
        for tr in record.get("tracks", ()):
            if tr.get("track_id") is None:
                raise ValueError("Missing track_id")
            tid = int(tr["track_id"])
            if tid in ids:
                raise ValueError("Duplicate track_id in frame")
            ids.add(tid)
            cid = int(tr.get("class_id", 2))
            metric = "x_m" in tr and "y_m" in tr
            if metric:
                raw_x, raw_y = float(tr["x_m"]), float(tr["y_m"])
            else:
                bbox = track_box(tr)
                pt = self.projector.project_bbox_footpoint(bbox)
                if pt is None:
                    continue
                raw_x, raw_y = float(pt[0]), float(pt[1])
            if not (isfinite(raw_x) and isfinite(raw_y)):
                raise ValueError("Track coordinates must be finite")
            observations.append((tid, cid, raw_x, raw_y, metric))

        if seq != self._cur_seq:
            self.reset_sequence(seq)
        self._last_ts = ts
        self._frame_count += 1
        if self._last_cleanup is None or ts - self._last_cleanup >= 1.0:
            self.smoother.expire_before(ts - 1.5)
            self.anomalies.expire_before(ts - max(1.2, self.window_s))
            self._last_cleanup = ts
        self._vehicle_positions = {
            k: v for k, v in self._vehicle_positions.items() if ts - v[0] <= 2.0
        }
        objects: list[dict[str, Any]] = []
        for tid, cid, raw_x, raw_y, metric in observations:
            sx, sy, vx, vy = self.smoother.update(tid, ts, raw_x, raw_y, metric=metric)
            spd = hypot(vx, vy)
            obj = {
                "track_id": tid,
                "class_id": cid,
                "x_m": sx,
                "y_m": sy,
                "vx_mps": vx,
                "vy_mps": vy,
                "speed_mps": spd,
                "is_vru": cid in VRU_CLASS_IDS,
                "half_length_m": 0.45 if cid in VRU_CLASS_IDS else 2.2,
                "half_width_m": 0.45 if cid in VRU_CLASS_IDS else 0.9,
            }
            objects.append(obj)
            if cid in VEHICLE_CLASS_IDS:
                self._add_segment(tid, ts, raw_x)

        # Keep a copy so callers mutating a returned packet cannot edit history.
        self._zone_history.append((ts, [obj.copy() for obj in objects]))
        while self._zone_history and self._zone_history[0][0] < ts - self.window_s:
            self._zone_history.popleft()
        self.anomalies.update(seq, ts, objects)

        # Live zone counts
        zone_snapshot: dict[str, dict[str, int]] = {}
        for z in self.zones:
            n_veh = n_vru = n_q = 0
            for o in objects:
                if z.contains(o["x_m"], o["y_m"]):
                    if o["is_vru"]:
                        n_vru += 1
                    elif o["class_id"] in VEHICLE_CLASS_IDS:
                        n_veh += 1
                        if o["speed_mps"] <= 1.5:
                            n_q += 1
            zone_snapshot[z.name] = {"vehicles": n_veh, "vrus": n_vru, "queued_vehicles": n_q}

        # Live Mobileye RSS safety envelope audit from ego vehicle frame
        rss_audit = audit_rss_safety_envelope(
            ego_x, ego_y, ego_vx, ego_vy, objects, params=self.rss_params
        )

        # Newly opened anomaly episodes (streaming delta)
        new_anomalies = [ev.to_dict() for ev in self.anomalies.events_after(self._last_event_id)]
        if new_anomalies:
            self._last_event_id = new_anomalies[-1]["event_id"]

        # Round only at the presentation boundary. Two-decimal positions
        # can otherwise turn constant motion into apparent harsh braking.
        for obj in objects:
            for key in ("x_m", "y_m", "vx_mps", "vy_mps", "speed_mps"):
                obj[key] = round(obj[key], 2)

        return {
            "event_seq": self._frame_count,
            "sequence": seq,
            "frame_index": frame_idx,
            "timestamp_s": round(ts, 3),
            "n_tracks": len(objects),
            "n_vehicles": sum(1 for o in objects if o["class_id"] in VEHICLE_CLASS_IDS),
            "n_vrus": sum(1 for o in objects if o["is_vru"]),
            "rolling_edie": self._edie(ts),
            "zone_snapshot": zone_snapshot,
            "rss_safety": rss_audit,
            "new_anomalies": new_anomalies,
            "objects": objects,
        }


def stream_tracks_jsonl_events(
    tracks_jsonl: str | Path,
    *,
    max_frames: int | None = None,
    window_s: float = 10.0,
) -> Iterator[dict[str, Any]]:
    """Yield live ``StreamingRoadEngine`` telemetry packets from a ``tracks.jsonl`` file."""
    engine = StreamingRoadEngine(window_s=window_s)
    emitted = 0
    for rec in read_track_records(Path(tracks_jsonl)):
        if rec.get("type") == "tracks":
            continue  # skip DriveSense-X tracks JSONL header line
        if max_frames is not None and emitted >= max_frames:
            break
        emitted += 1
        yield engine.ingest_frame(rec)


def format_sse_event(
    payload: dict[str, Any],
    *,
    event_name: str = "telemetry",
    event_id: int | str | None = None,
) -> str:
    """Format a dictionary payload as an RFC-8895 Server-Sent Event block."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event_name:
        lines.append(f"event: {event_name}")
    lines.append(f"data: {json.dumps(payload, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"
