"""Zero-dependency SQLite WAL spatial-temporal telemetry store and query engine.

Provides persistent relational storage for DriveSense-X perception runs, frame timings,
range-smoothed metric road trajectories, virtual sensor zone KPIs, and operational
anomalies with:
  - SHA-256 content-addressed idempotent ingestion (no duplicate run bloat)
  - Composite B-tree indices over (run_id, sequence, timestamp), (run_id, x_m, y_m),
    and (run_id, severity, kind)
  - Spatial 2D occupancy & speed heatmap aggregation queries
  - Parameterized anomaly filtering, individual track profiling, multi-run SQL
    comparison, and GIS-ready CSV export
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from datetime import datetime, timezone
from math import hypot
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from ..analytics.road_intelligence import (
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
    backtest_trajectories,
)
from ..cooperation.extrinsics import HomographyGroundProjector
from ..track_io import read_track_records
from ..datasets.common import digest_file
from ..smart_transport.traffic_flow import (
    VEHICLE_CLASS_IDS,
    VRU_CLASS_IDS,
    BirdEyeProjector,
    analyze_tracks_jsonl_its,
)


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_label TEXT NOT NULL,
    source_path TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    ingestion_key TEXT NOT NULL UNIQUE,
    projector TEXT NOT NULL,
    ingested_at_utc TEXT NOT NULL,
    frames_count INTEGER NOT NULL,
    unique_tracks INTEGER NOT NULL,
    edie_flow_vph REAL NOT NULL,
    edie_speed_kmh REAL NOT NULL,
    edie_density_vpkm REAL NOT NULL,
    total_encoded_crops INTEGER NOT NULL,
    mean_compute_ms REAL,
    imm_ade_m REAL,
    imm_cov90 REAL
);

CREATE TABLE IF NOT EXISTS frames (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    sequence TEXT NOT NULL,
    frame_index INTEGER NOT NULL,
    timestamp_s REAL NOT NULL,
    track_count INTEGER NOT NULL,
    encoded_crops INTEGER NOT NULL,
    compute_ms REAL,
    PRIMARY KEY (run_id, sequence, frame_index)
);

CREATE TABLE IF NOT EXISTS track_points (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    sequence TEXT NOT NULL,
    timestamp_s REAL NOT NULL,
    track_id INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    speed_mps REAL NOT NULL,
    confidence REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS anomalies (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    event_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    severity TEXT NOT NULL,
    sequence TEXT NOT NULL,
    start_time_s REAL NOT NULL,
    end_time_s REAL NOT NULL,
    peak_value REAL NOT NULL,
    unit TEXT NOT NULL,
    summary TEXT NOT NULL,
    PRIMARY KEY (run_id, event_id)
);

CREATE TABLE IF NOT EXISTS zone_metrics (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    zone_name TEXT NOT NULL,
    unique_vehicles INTEGER NOT NULL,
    unique_vrus INTEGER NOT NULL,
    occupancy_ratio REAL NOT NULL,
    max_queue_vehicles INTEGER NOT NULL,
    mean_vehicle_dwell_s REAL NOT NULL,
    screenline_crossings_fwd INTEGER NOT NULL,
    PRIMARY KEY (run_id, zone_name)
);

CREATE INDEX IF NOT EXISTS idx_tp_run_seq_time ON track_points(run_id, sequence, timestamp_s);
CREATE INDEX IF NOT EXISTS idx_tp_run_xy ON track_points(run_id, x_m, y_m);
CREATE INDEX IF NOT EXISTS idx_tp_run_tid ON track_points(run_id, track_id);
CREATE INDEX IF NOT EXISTS idx_anom_run_sev_kind ON anomalies(run_id, severity, kind);
"""


class TelemetryStore:
    """Persistent SQLite WAL telemetry database for DriveSense-X road perception runs."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._write_seq = 0
        self._conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._initialize()
        except Exception:
            self._conn.close()
            raise

    def _initialize(self) -> None:
        self._conn.execute("PRAGMA busy_timeout = 10000;")
        # Simultaneous first opens can race the journal-mode transition.
        # SQLite can return SQLITE_BUSY here without invoking busy_timeout.
        deadline = time.monotonic() + 10.
        delay = 0.005
        while True:
            try:
                self._conn.execute("PRAGMA journal_mode = WAL;").fetchone()
                break
            except sqlite3.OperationalError as exc:
                code = getattr(exc, "sqlite_errorcode", None)
                busy = code == sqlite3.SQLITE_BUSY if code is not None else str(exc) == "database is locked"
                if not busy or time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.1)
        self._conn.execute("PRAGMA synchronous = NORMAL;")
        self._conn.executescript(SCHEMA_SQL)
        if "ingestion_key" in {row["name"] for row in self._conn.execute("PRAGMA table_info(runs)")}:
            return
        # Reuse the old UNIQUE index without rebuilding runs or its child tables.
        # Legacy calibrated runs lack a matrix fingerprint, so keep them distinct.
        with self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(runs)")}
            if "ingestion_key" not in columns:
                self._conn.execute("ALTER TABLE runs RENAME COLUMN source_sha256 TO ingestion_key")
                self._conn.execute("ALTER TABLE runs ADD COLUMN source_sha256 TEXT")
                self._conn.execute("UPDATE runs SET source_sha256 = ingestion_key")
                self._conn.execute(
                    "UPDATE runs SET ingestion_key = 'legacy:' || source_sha256 "
                    "WHERE projector LIKE 'HomographyGroundProjector(%'"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TelemetryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _existing_run(self, ingestion_key: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT run_id, run_label, frames_count, source_sha256 FROM runs WHERE ingestion_key = ?",
            (ingestion_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "run_id": int(row["run_id"]),
            "run_label": str(row["run_label"]),
            "source_sha256": row["source_sha256"],
            "frames_count": int(row["frames_count"]),
            "already_ingested": True,
        }

    def ingest_tracks_jsonl(
        self,
        tracks_jsonl: Path | str,
        *,
        run_label: str | None = None,
        homography_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Idempotently ingest any DriveSense-X ``tracks.jsonl`` with SHA-256 deduplication."""
        src = Path(tracks_jsonl).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Tracks JSONL not found: {src}")

        file_sha = digest_file(src)["sha256"]
        ingestion_key = file_sha
        if homography_path is not None:
            proj = HomographyGroundProjector.load(Path(homography_path))
            calibration = json.dumps(proj.to_dict(), sort_keys=True, allow_nan=False)
            ingestion_key += ":" + hashlib.sha256(calibration.encode("utf-8")).hexdigest()
            proj_kind = f"HomographyGroundProjector({proj.camera_id})"
        else:
            proj = BirdEyeProjector()
            proj_kind = "BirdEyeProjector"

        with self._lock:
            existing = self._existing_run(ingestion_key)
        if existing is not None:
            return existing

        its_base = analyze_tracks_jsonl_its(src, projector=proj)
        tf = its_base.get("traffic_flow") or {}

        smoother = GroundTrackSmoother()
        sensors = VirtualTrafficSensorArray()
        anomalies = TrafficAnomalyMonitor()

        frame_rows: list[tuple[Any, ...]] = []
        point_rows: list[tuple[Any, ...]] = []
        trajectories: dict[tuple[str, int], list[tuple[float, tuple[float, float]]]] = defaultdict(list)
        unique_track_keys: set[tuple[str, int]] = set()
        total_crops = 0
        compute_ms_vals: list[float] = []

        stream = read_track_records(src)
        try:
            header = next(stream, None)
            if not header or header.get("type") != "tracks":
                raise ValueError(f"Expected DriveSense-X tracks JSONL header in {src}")
            current_seq = None
            for idx_row, row in enumerate(stream):
                frame = row.get("frame") or {}
                seq = str(frame.get("sequence") or "default")
                f_idx = int(frame.get("index", idx_row))
                t = float(frame.get("time_seconds") or 0.0)
                if current_seq is not None and seq != current_seq:
                    smoother.reset_sequence()
                    sensors.reset_sequence()
                    anomalies.reset_sequence()
                current_seq = seq

                app = row.get("appearance_work") or {}
                crops = int(app.get("encoded_crops") or 0)
                total_crops += crops
                c_ms = row.get("compute_ms")
                if c_ms is None:
                    c_ms = row.get("track_ms")
                c_val = float(c_ms) if isinstance(c_ms, (int, float)) else None
                if c_val is not None:
                    compute_ms_vals.append(c_val)

                tracks = row.get("tracks") or []
                frame_rows.append((seq, f_idx, t, len(tracks), crops, c_val))
                objs = []
                for tr in tracks:
                    if "x_m" in tr and "y_m" in tr:
                        pt = (float(tr["x_m"]), float(tr["y_m"]))
                    else:
                        pt = proj.project_bbox_footpoint(tr["bbox"])
                        if pt is None:
                            continue
                    tid = int(tr["track_id"])
                    cid = int(tr["class_id"])
                    conf = float(tr.get("confidence", 0.9))
                    sx, sy, svx, svy = smoother.update(tid, t, pt[0], pt[1], metric="x_m" in tr and "y_m" in tr)
                    spd = hypot(svx, svy)
                    unique_track_keys.add((seq, tid))
                    point_rows.append((seq, t, tid, cid, sx, sy, spd, conf))
                    objs.append({
                        "track_id": tid, "class_id": cid, "x_m": sx, "y_m": sy,
                        "speed_mps": spd, "vx_mps": svx, "vy_mps": svy,
                    })
                    trajectories[(seq, tid)].append((t, (sx, sy)))
                sensors.update(t, objs, sequence=seq)
                anomalies.update(seq, t, objs)
        finally:
            stream.close()

        imm_eval = backtest_trajectories(trajectories)

        if digest_file(src)["sha256"] != file_sha:
            raise ValueError("Tracks changed during ingestion")
        label = str(run_label or src.stem)
        now_utc = datetime.now(timezone.utc).isoformat()
        anom_events = anomalies.summary()["events"]
        zone_sum = sensors.summary()

        # An instance lock cannot serialize other connections. Resolve only
        # the source collision in SQLite, in the same transaction as child rows.
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO runs (
                        run_label, source_path, source_sha256, ingestion_key, projector, ingested_at_utc,
                        frames_count, unique_tracks, edie_flow_vph, edie_speed_kmh, edie_density_vpkm,
                        total_encoded_crops, mean_compute_ms, imm_ade_m, imm_cov90
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(ingestion_key) DO NOTHING
                    """,
                    (
                        label, str(src), file_sha, ingestion_key, proj_kind, now_utc,
                        len(frame_rows), len(unique_track_keys),
                        float(tf.get("mean_flow_vph", 0.0)),
                        float(tf.get("mean_space_speed_kmh", 0.0)),
                        float(tf.get("mean_density_vpkm", 0.0)),
                        total_crops,
                        float(np.mean(compute_ms_vals)) if compute_ms_vals else None,
                        float(imm_eval["ADE_m"]) if "ADE_m" in imm_eval else None,
                        float(imm_eval["empirical_coverage"]) if "empirical_coverage" in imm_eval else None,
                    ),
                )
                if cur.rowcount == 0:
                    existing = self._existing_run(ingestion_key)
                    if existing is None:
                        raise RuntimeError("Conflicting telemetry run not found")
                    return existing
                run_id = int(cur.lastrowid)
                self._conn.executemany(
                    "INSERT INTO frames (run_id, sequence, frame_index, timestamp_s, track_count, encoded_crops, compute_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, *r) for r in frame_rows],
                )
                self._conn.executemany(
                    "INSERT INTO track_points (run_id, sequence, timestamp_s, track_id, class_id, x_m, y_m, speed_mps, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, *r) for r in point_rows],
                )
                self._conn.executemany(
                    "INSERT INTO anomalies (run_id, event_id, kind, severity, sequence, start_time_s, end_time_s, peak_value, unit, summary) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            run_id, int(ev["event_id"]), ev["kind"], ev["severity"], ev["sequence"],
                            float(ev["start_time_s"]), float(ev["end_time_s"]), float(ev["peak_value"]),
                            ev["unit"], ev["summary"],
                        )
                        for ev in anom_events
                    ],
                )
                self._conn.executemany(
                    "INSERT INTO zone_metrics (run_id, zone_name, unique_vehicles, unique_vrus, occupancy_ratio, max_queue_vehicles, mean_vehicle_dwell_s, screenline_crossings_fwd) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            run_id, zname, int(z["unique_vehicles"]), int(z["unique_vrus"]),
                            float(z["occupancy_ratio"]), int(z["max_queue_vehicles"]),
                            float(z["mean_vehicle_dwell_s"]), int(z["screenline_crossings_fwd"]),
                        )
                        for zname, z in zone_sum.items()
                    ],
                )

        return {
            "run_id": run_id,
            "run_label": label,
            "source_sha256": file_sha,
            "frames_count": len(frame_rows),
            "track_points_inserted": len(point_rows),
            "anomalies_inserted": len(anom_events),
            "already_ingested": False,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY run_id DESC").fetchall()
        return [dict(r) for r in rows]

    def record_closed_loop_run(
        self,
        *,
        run_label: str,
        sequence: str,
        frame_rows: list[tuple[int, float, int, int, float]],
        point_rows: list[tuple[float, int, int, float, float, float, float]],
        projector: str = "closed_loop_metric_bev",
    ) -> int:
        """Persist live closed-loop co-simulation frames & metric track points atomically into SQLite WAL."""

        now_utc = datetime.now(timezone.utc).isoformat()
        unique_tids = {p[1] for p in point_rows}
        total_crops = sum(f[3] for f in frame_rows)
        mean_ms = float(np.mean([f[4] for f in frame_rows])) if frame_rows else 0.0
        with self._lock:
            self._write_seq += 1
            sig = hashlib.sha256(
                f"{run_label}:{sequence}:{len(frame_rows)}:{len(point_rows)}:{time.time_ns()}:{self._write_seq}".encode("utf-8")
            ).hexdigest()
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO runs (
                        run_label, source_path, source_sha256, ingestion_key, projector, ingested_at_utc,
                        frames_count, unique_tracks, edie_flow_vph, edie_speed_kmh, edie_density_vpkm,
                        total_encoded_crops, mean_compute_ms, imm_ade_m, imm_cov90
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_label, f"cosim://{run_label}", sig, sig, projector, now_utc,
                        len(frame_rows), len(unique_tids), 0.0, 0.0, 0.0,
                        total_crops, mean_ms, None, None,
                    ),
                )
                run_id = int(cur.lastrowid)
                self._conn.executemany(
                    "INSERT INTO frames (run_id, sequence, frame_index, timestamp_s, track_count, encoded_crops, compute_ms) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, sequence, f[0], f[1], f[2], f[3], f[4]) for f in frame_rows],
                )
                self._conn.executemany(
                    "INSERT INTO track_points (run_id, sequence, timestamp_s, track_id, class_id, x_m, y_m, speed_mps, confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [(run_id, sequence, *p) for p in point_rows],
                )
        return run_id

    def query_spatial_heatmap(
        self,
        run_id: int,
        *,
        x_min_m: float = 0.0,
        x_max_m: float = 60.0,
        y_min_m: float = -10.0,
        y_max_m: float = 10.0,
        nx: int = 24,
        ny: int = 10,
        class_group: str = "all",
    ) -> dict[str, Any]:
        """Aggregate 2D metric spatial occupancy counts & cell mean speed (km/h) from SQL."""
        if nx < 2 or ny < 2 or x_max_m <= x_min_m or y_max_m <= y_min_m:
            raise ValueError("Invalid spatial heatmap grid bounds")
        if class_group not in ("all", "vehicle", "vru"):
            raise ValueError("class_group must be 'all', 'vehicle', or 'vru'")

        sql = "SELECT x_m, y_m, speed_mps, class_id FROM track_points WHERE run_id = ? AND x_m >= ? AND x_m <= ? AND y_m >= ? AND y_m <= ?"
        with self._lock:
            rows = self._conn.execute(sql, (int(run_id), float(x_min_m), float(x_max_m), float(y_min_m), float(y_max_m))).fetchall()

        counts = np.zeros((ny, nx), dtype=np.int32)
        speed_sum = np.zeros((ny, nx), dtype=np.float64)
        dx = (x_max_m - x_min_m) / nx
        dy = (y_max_m - y_min_m) / ny

        for r in rows:
            cid = int(r["class_id"])
            if class_group == "vehicle" and cid not in VEHICLE_CLASS_IDS:
                continue
            if class_group == "vru" and cid not in VRU_CLASS_IDS:
                continue
            ix = min(nx - 1, max(0, int((float(r["x_m"]) - x_min_m) / dx)))
            iy = min(ny - 1, max(0, int((float(r["y_m"]) - y_min_m) / dy)))
            counts[iy, ix] += 1
            speed_sum[iy, ix] += float(r["speed_mps"]) * 3.6

        mean_speed = np.where(counts > 0, speed_sum / np.maximum(counts, 1), 0.0)
        return {
            "run_id": int(run_id),
            "class_group": class_group,
            "bounds": {"x_min_m": x_min_m, "x_max_m": x_max_m, "y_min_m": y_min_m, "y_max_m": y_max_m},
            "nx": nx,
            "ny": ny,
            "total_points": int(np.sum(counts)),
            "max_cell_count": int(np.max(counts)) if counts.size else 0,
            "occupancy_grid": counts.tolist(),
            "mean_speed_kmh_grid": np.round(mean_speed, 2).tolist(),
        }

    def query_anomalies(
        self,
        run_id: int,
        *,
        severity: str | None = None,
        kind: str | None = None,
        t_min: float | None = None,
        t_max: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Parameterized SQL filter over detected operational road anomalies."""
        clauses = ["run_id = ?"]
        params: list[Any] = [int(run_id)]
        if severity:
            clauses.append("severity = ?")
            params.append(str(severity).upper())
        if kind:
            clauses.append("kind = ?")
            params.append(str(kind))
        if t_min is not None:
            clauses.append("end_time_s >= ?")
            params.append(float(t_min))
        if t_max is not None:
            clauses.append("start_time_s <= ?")
            params.append(float(t_max))
        params.append(max(1, min(1000, int(limit))))
        sql = f"SELECT * FROM anomalies WHERE {' AND '.join(clauses)} ORDER BY start_time_s ASC, event_id ASC LIMIT ?"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_track_profile(
        self,
        run_id: int,
        track_id: int,
        *,
        sequence: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve timestamped metric trajectory and speed profile for a single tracked object."""
        with self._lock:
            if sequence:
                rows = self._conn.execute(
                    "SELECT sequence, timestamp_s, class_id, x_m, y_m, speed_mps, confidence FROM track_points WHERE run_id = ? AND track_id = ? AND sequence = ? ORDER BY timestamp_s ASC",
                    (int(run_id), int(track_id), str(sequence)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT sequence, timestamp_s, class_id, x_m, y_m, speed_mps, confidence FROM track_points WHERE run_id = ? AND track_id = ? ORDER BY sequence ASC, timestamp_s ASC",
                    (int(run_id), int(track_id)),
                ).fetchall()
        return [dict(r) for r in rows]

    def compare_runs(self, run_ids: list[int] | None = None) -> list[dict[str, Any]]:
        """SQL comparison across stored perception runs joining anomaly totals and zone metrics."""
        with self._lock:
            if run_ids:
                placeholders = ",".join("?" for _ in run_ids)
                sql = f"""
                    SELECT r.*,
                           (SELECT COUNT(*) FROM anomalies a WHERE a.run_id = r.run_id) AS total_anomalies,
                           (SELECT COUNT(*) FROM anomalies a WHERE a.run_id = r.run_id AND a.severity = 'HIGH') AS high_anomalies
                    FROM runs r
                    WHERE r.run_id IN ({placeholders})
                    ORDER BY r.run_id DESC
                """
                rows = self._conn.execute(sql, [int(i) for i in run_ids]).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT r.*,
                           (SELECT COUNT(*) FROM anomalies a WHERE a.run_id = r.run_id) AS total_anomalies,
                           (SELECT COUNT(*) FROM anomalies a WHERE a.run_id = r.run_id AND a.severity = 'HIGH') AS high_anomalies
                    FROM runs r
                    ORDER BY r.run_id DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def export_run_csv(self, run_id: int, output_csv: Path | str) -> dict[str, Any]:
        """Export smoothed metric track points to GIS/pandas-friendly CSV."""
        out = Path(output_csv).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            rows = self._conn.execute(
                "SELECT sequence, timestamp_s, track_id, class_id, x_m, y_m, speed_mps, confidence FROM track_points WHERE run_id = ? ORDER BY sequence, timestamp_s, track_id",
                (int(run_id),),
            ).fetchall()
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sequence", "timestamp_s", "track_id", "class_id", "x_m", "y_m", "speed_mps", "confidence"])
            for r in rows:
                writer.writerow([r["sequence"], r["timestamp_s"], r["track_id"], r["class_id"], round(r["x_m"], 4), round(r["y_m"], 4), round(r["speed_mps"], 4), round(r["confidence"], 4)])
        return {"output_csv": str(out), "rows_exported": len(rows), "run_id": int(run_id)}
