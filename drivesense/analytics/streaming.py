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

from ..core import read_lines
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
        self.window_s = max(1.0, float(window_s))
        self.road_segment_len_m = max(10.0, float(road_segment_len_m))
        self.zones = tuple(zones)
        self.rss_params = rss_params
        self.projector = projector or BirdEyeProjector()
        self.smoother = GroundTrackSmoother()
        self.sensors = VirtualTrafficSensorArray(zones=self.zones)
        self.anomalies = TrafficAnomalyMonitor()

        self._cur_seq: str | None = None
        self._last_ts: float | None = None
        self._frame_count = 0
        self._emitted_anomaly_ids: set[int] = set()
        # Rolling Edie window of (timestamp_s, total_dist_m, total_time_s)
        self._edie_window: deque[tuple[float, float, float]] = deque()

    def reset_sequence(self, sequence: str) -> None:
        self._cur_seq = sequence
        self._last_ts = None
        self.smoother.reset_sequence()
        self.sensors.reset_sequence()
        self.anomalies.reset_sequence()
        self._edie_window.clear()

    def ingest_frame(self, record: dict[str, Any]) -> dict[str, Any]:
        """Process one tracker frame record (native DriveSense-X or flat schema) and return live telemetry."""
        frame_obj = record.get("frame") if isinstance(record.get("frame"), dict) else {}
        seq = str(frame_obj.get("sequence") or record.get("sequence") or "default")
        if self._cur_seq is None or seq != self._cur_seq:
            self.reset_sequence(seq)

        frame_idx = int(frame_obj.get("index", record.get("frame_index", self._frame_count)))
        raw_ts = frame_obj.get("time_seconds")
        if raw_ts is None:
            raw_ts = record.get("timestamp", frame_idx * 0.2)
        ts = float(raw_ts)
        dt = 0.2 if self._last_ts is None else max(0.02, min(1.0, ts - self._last_ts))
        self._last_ts = ts
        self._frame_count += 1

        objects: list[dict[str, Any]] = []
        veh_dist_step_m = 0.0
        veh_time_step_s = 0.0

        for tr in record.get("tracks", ()):
            tid = int(tr.get("track_id", -1))
            cid = int(tr.get("class_id", 2))
            if "x_m" in tr and "y_m" in tr:
                raw_x, raw_y = float(tr["x_m"]), float(tr["y_m"])
            else:
                bbox = tr.get("bbox") or tr.get("bbox_xywh") or [0.0, 0.0, 20.0, 20.0]
                pt = self.projector.project_bbox_footpoint(bbox)
                if pt is None:
                    continue
                raw_x, raw_y = float(pt[0]), float(pt[1])
            if not (isfinite(raw_x) and isfinite(raw_y)):
                continue
            sx, sy, vx, vy = self.smoother.update(tid, ts, raw_x, raw_y)
            spd = hypot(vx, vy)
            obj = {
                "track_id": tid,
                "class_id": cid,
                "x_m": round(sx, 2),
                "y_m": round(sy, 2),
                "vx_mps": round(vx, 2),
                "vy_mps": round(vy, 2),
                "speed_mps": round(spd, 2),
                "is_vru": cid in VRU_CLASS_IDS,
                "half_length_m": 0.45 if cid in VRU_CLASS_IDS else 2.2,
                "half_width_m": 0.45 if cid in VRU_CLASS_IDS else 0.9,
            }
            objects.append(obj)
            if cid in VEHICLE_CLASS_IDS and 2.0 <= sx <= self.road_segment_len_m + 5.0:
                veh_dist_step_m += min(spd, 35.0) * dt
                veh_time_step_s += dt

        # Update virtual sensors & anomaly monitor
        self.sensors.update(ts, objects, sequence=seq)
        self.anomalies.update(seq, ts, objects)

        # Update rolling Edie window
        self._edie_window.append((ts, veh_dist_step_m, veh_time_step_s))
        while self._edie_window and (ts - self._edie_window[0][0]) > self.window_s:
            self._edie_window.popleft()

        span_s = max(dt, (ts - self._edie_window[0][0]) + dt) if self._edie_window else dt
        sum_dist_m = sum(it[1] for it in self._edie_window)
        sum_time_s = sum(it[2] for it in self._edie_window)
        area_km_h = (self.road_segment_len_m / 1000.0) * (span_s / 3600.0)
        flow_vph = (sum_dist_m / 1000.0) / max(area_km_h, 1e-9)
        density_vpkm = (sum_time_s / 3600.0) / max(area_km_h, 1e-9)
        sms_kmh = (sum_dist_m / max(sum_time_s, 1e-9)) * 3.6 if sum_time_s > 0.0 else 0.0

        # Live zone counts
        zone_snapshot: dict[str, dict[str, int]] = {}
        for z in self.zones:
            n_veh = n_vru = n_q = 0
            for o in objects:
                if z.contains(o["x_m"], o["y_m"]):
                    if o["is_vru"]:
                        n_vru += 1
                    else:
                        n_veh += 1
                        if o["speed_mps"] <= 1.5:
                            n_q += 1
            zone_snapshot[z.name] = {"vehicles": n_veh, "vrus": n_vru, "queued_vehicles": n_q}

        # Live Mobileye RSS safety envelope audit from ego vehicle frame
        ego = record.get("ego_state") or {}
        ego_x = float(ego.get("x_m", 0.0))
        ego_y = float(ego.get("y_m", 0.0))
        ego_vx = float(ego.get("vx_mps", 10.0))
        ego_vy = float(ego.get("vy_mps", 0.0))
        rss_audit = audit_rss_safety_envelope(
            ego_x, ego_y, ego_vx, ego_vy, objects, params=self.rss_params
        )

        # Newly opened anomaly episodes (streaming delta)
        all_events = self.anomalies.events
        new_anomalies = []
        for ev in all_events:
            if ev.event_id not in self._emitted_anomaly_ids:
                self._emitted_anomaly_ids.add(ev.event_id)
                new_anomalies.append(ev.to_dict())

        return {
            "event_seq": self._frame_count,
            "sequence": seq,
            "frame_index": frame_idx,
            "timestamp_s": round(ts, 3),
            "n_tracks": len(objects),
            "n_vehicles": sum(1 for o in objects if not o["is_vru"]),
            "n_vrus": sum(1 for o in objects if o["is_vru"]),
            "rolling_edie": {
                "window_s": round(span_s, 2),
                "flow_vph": round(flow_vph, 1),
                "density_veh_per_km": round(density_vpkm, 2),
                "space_mean_speed_kmh": round(sms_kmh, 2),
            },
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
    for rec in read_lines(Path(tracks_jsonl)):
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
