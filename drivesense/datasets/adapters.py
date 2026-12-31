"""Real-world benchmark & traffic microsimulator format adapters (KITTI, MOTChallenge, SUMO FCD).

Provides zero-dependency, lossless-where-possible converters between DriveSense-X
``tracks.jsonl`` and three widely used autonomous-driving & ITS data standards:
  1. **KITTI Object Tracking** (17-column space-delimited ``label_02/*.txt``)
  2. **MOTChallenge / MOT17-20** (10-column CSV ``frame,id,x,y,w,h,conf,class,vis``)
  3. **SUMO Floating Car Data (FCD XML)** (``<fcd-export><timestep><vehicle .../></timestep></fcd-export>``)

Enables DriveSense-X analytics, SQLite telemetry storage, STL formal verification,
tracklet graph stitching, and ETSI CPM binary encoding to run directly on external
datasets and SUMO microsimulations.
"""

from __future__ import annotations

import csv
import json
from math import atan2, cos, degrees, hypot, isfinite, radians, sin
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from ..track_io import read_track_records, track_box, track_output


# Canonical DriveSense-X / BDD100K-aligned class IDs
KITTI_TO_DSX_CLASS = {
    "Pedestrian": 0,
    "Person": 0,
    "Person_sitting": 0,
    "Cyclist": 1,
    "Car": 2,
    "Van": 2,
    "Truck": 3,
    "Bus": 4,
    "Tram": 4,
}
DSX_TO_KITTI_CLASS = {
    0: "Pedestrian",
    1: "Cyclist",
    2: "Car",
    3: "Truck",
    4: "Bus",
}


def _iter_dsx_frames(tracks_jsonl: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for rec in read_track_records(tracks_jsonl):
        if rec.get("type") == "tracks":
            continue
        frames.append(rec)
    return frames


def _write_dsx_tracks_jsonl(source: Path, output_path: Path, frames: list[dict[str, Any]], *, source_format: str) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "type": "tracks",
        "schema_version": "drivesense-tracks-v2",
        "source_format": source_format,
        "bbox_format": "xyxy",
    }
    n_tracks = 0
    with track_output(source, output_path) as fh:
        fh.write(json.dumps(header, separators=(",", ":")) + "\n")
        for rec in frames:
            for tr in rec.get("tracks", ()):
                track_box(tr)
                n_tracks += 1
            fh.write(json.dumps(rec, separators=(",", ":"), allow_nan=False) + "\n")
    return {
        "output_path": str(output_path),
        "frames_written": len(frames),
        "track_observations_written": n_tracks,
    }


# ==================== 1. KITTI TRACKING ADAPTER ====================

def kitti_tracking_to_dsx_jsonl(
    kitti_txt: str | Path,
    output_jsonl: str | Path,
    *,
    sequence_name: str | None = None,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Convert a KITTI Object Tracking ``label_02/*.txt`` file to DriveSense-X ``tracks.jsonl``."""
    src = Path(kitti_txt).resolve()
    if not isfinite(fps) or fps <= 0.:
        raise ValueError("fps must be finite and positive")
    seq = sequence_name or src.stem
    by_frame: dict[int, list[dict[str, Any]]] = {}

    for number, raw_line in enumerate(src.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            raise ValueError(f"Incomplete KITTI record on line {number}")
        frame_idx = int(parts[0])
        tid = int(parts[1])
        cls_name = parts[2]
        if tid < 0 or cls_name == "DontCare" or cls_name not in KITTI_TO_DSX_CLASS:
            continue
        x1, y1, x2, y2 = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])
        conf = float(parts[17]) if len(parts) >= 18 else 1.0
        tr: dict[str, Any] = {
            "track_id": tid,
            "class_id": KITTI_TO_DSX_CLASS[cls_name],
            "bbox": [x1, y1, x2, y2],
            "confidence": round(conf, 4),
            "truncated": float(parts[3]),
            "occluded": int(float(parts[4])),
        }
        # Optional KITTI 3D camera coordinates (x_cam_right, y_cam_down, z_cam_fwd) -> road (x_fwd, y_left)
        if len(parts) >= 16:
            cx, cy, cz = float(parts[13]), float(parts[14]), float(parts[15])
            if cz > 0.1 and abs(cx) < 500.0:
                tr["x_m"] = round(cz, 3)
                tr["y_m"] = round(-cx, 3)
        by_frame.setdefault(frame_idx, []).append(tr)

    frames = []
    for f_idx in sorted(by_frame.keys()):
        frames.append({
            "frame": {"sequence": seq, "index": f_idx, "time_seconds": f_idx / fps},
            "tracks": by_frame[f_idx],
        })
    res = _write_dsx_tracks_jsonl(src, Path(output_jsonl).resolve(), frames, source_format="kitti_tracking")
    return {"adapter": "kitti_to_dsx", "input_path": str(src), **res}


def dsx_jsonl_to_kitti_tracking(tracks_jsonl: str | Path, output_txt: str | Path) -> dict[str, Any]:
    """Export DriveSense-X ``tracks.jsonl`` to standard 18-column KITTI Tracking prediction format."""
    src = Path(tracks_jsonl).resolve()
    out = Path(output_txt).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for idx, rec in enumerate(_iter_dsx_frames(src)):
        fobj = rec.get("frame") or {}
        f_idx = int(fobj.get("index", rec.get("frame_index", idx)))
        for tr in rec.get("tracks", ()):
            tid = int(tr["track_id"])
            cid = int(tr.get("class_id", 2))
            cls_name = DSX_TO_KITTI_CLASS.get(cid, "Car")
            x1, y1, x2, y2 = track_box(tr)
            conf = float(tr.get("confidence", 0.9))
            cx = -float(tr["y_m"]) if "y_m" in tr else -1000.0
            cy = 1.65 if "x_m" in tr else -1000.0
            cz = float(tr["x_m"]) if "x_m" in tr else -1000.0
            if not all(map(isfinite, (cx, cz, conf))):
                raise ValueError("Invalid KITTI position or confidence")
            lines.append(
                f"{f_idx} {tid} {cls_name} 0 0 -10 {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                f"-1 -1 -1 {cx:.2f} {cy:.2f} {cz:.2f} -10 {conf:.4f}"
            )
    with track_output(src, out) as fh:
        fh.writelines(line + "\n" for line in lines)
    return {"adapter": "dsx_to_kitti", "input_path": str(src), "output_path": str(out), "rows_written": len(lines)}


# ==================== 2. MOTCHALLENGE (MOT17/MOT20) ADAPTER ====================

def motchallenge_to_dsx_jsonl(
    mot_txt: str | Path,
    output_jsonl: str | Path,
    *,
    sequence_name: str | None = None,
    fps: float = 10.0,
) -> dict[str, Any]:
    """Convert a MOTChallenge CSV file (1-indexed ``frame,id,x,y,w,h,conf,class,vis``) to DriveSense-X JSONL."""
    src = Path(mot_txt).resolve()
    if not isfinite(fps) or fps <= 0.:
        raise ValueError("fps must be finite and positive")
    seq = sequence_name or src.stem
    by_frame: dict[int, list[dict[str, Any]]] = {}

    with src.open("r", encoding="utf-8", newline="") as fh:
        for number, row in enumerate(csv.reader(fh), 1):
            if not row or (len(row) == 1 and not row[0].strip()) or row[0].lstrip().startswith("#"):
                continue
            if len(row) < 6:
                raise ValueError(f"Incomplete MOT record on line {number}")
            frame_number = float(row[0])
            if not frame_number.is_integer() or frame_number < 1 or not float(row[1]).is_integer():
                raise ValueError(f"Invalid MOT frame or track ID on line {number}")
            f_idx = int(frame_number) - 1  # MOTChallenge is 1-indexed
            tid = int(float(row[1]))
            x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
            conf = float(row[6]) if len(row) >= 7 else 1.0
            raw_cls = int(float(row[7])) if len(row) >= 8 else 1
            # MOT17 class 1 = Pedestrian -> DSX 0; class 3 = Car -> DSX 2; class 4 = Bicycle -> DSX 1
            cid = 0 if raw_cls in (1, 2, 7) else (1 if raw_cls == 4 else 2)
            by_frame.setdefault(f_idx, []).append({
                "track_id": tid,
                "class_id": cid,
                "bbox": [x, y, x + w, y + h],
                "confidence": round(conf, 4),
            })

    frames = [
        {
            "frame": {"sequence": seq, "index": f_idx, "time_seconds": f_idx / fps},
            "tracks": by_frame[f_idx],
        }
        for f_idx in sorted(by_frame.keys())
    ]
    res = _write_dsx_tracks_jsonl(src, Path(output_jsonl).resolve(), frames, source_format="motchallenge")
    return {"adapter": "motchallenge_to_dsx", "input_path": str(src), **res}


def dsx_jsonl_to_motchallenge(tracks_jsonl: str | Path, output_txt: str | Path) -> dict[str, Any]:
    """Export DriveSense-X ``tracks.jsonl`` to standard 10-column MOTChallenge format."""
    src = Path(tracks_jsonl).resolve()
    out = Path(output_txt).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    frames = _iter_dsx_frames(src)
    with track_output(src, out) as fh:
        writer = csv.writer(fh)
        for idx, rec in enumerate(frames):
            fobj = rec.get("frame") or {}
            f_idx_1 = int(fobj.get("index", rec.get("frame_index", idx))) + 1
            for tr in rec.get("tracks", ()):
                x1, y1, x2, y2 = track_box(tr)
                conf = float(tr.get("confidence", 0.9))
                cid = int(tr.get("class_id", 2))
                if not isfinite(conf):
                    raise ValueError("Invalid MOT confidence")
                mot_cls = 1 if cid == 0 else (4 if cid == 1 else 3)
                writer.writerow([
                    f_idx_1, int(tr["track_id"]),
                    f"{x1:.2f}", f"{y1:.2f}",
                    f"{x2-x1:.2f}", f"{y2-y1:.2f}",
                    f"{conf:.4f}", mot_cls, "1.0", "-1",
                ])
                rows_written += 1
    return {"adapter": "dsx_to_motchallenge", "input_path": str(src), "output_path": str(out), "rows_written": rows_written}


# ==================== 3. SUMO FLOATING CAR DATA (FCD XML) ADAPTER ====================

def sumo_fcd_xml_to_dsx_jsonl(
    fcd_xml: str | Path,
    output_jsonl: str | Path,
    *,
    sequence_name: str | None = None,
) -> dict[str, Any]:
    """Parse SUMO ``--fcd-output`` XML into metric DriveSense-X ``tracks.jsonl``.

    Preserves exact metric ground coordinates ``(x_m, y_m)``, velocity ``(vx_mps, vy_mps)``,
    heading, and vehicle/person class mapping so SUMO scenarios flow straight into
    ``StreamingRoadEngine``, ``TelemetryStore``, ``verify_tracks_jsonl_stl``, and ``encode_cpm``.
    """
    src = Path(fcd_xml).resolve()
    seq = sequence_name or src.stem
    try:
        root = ET.parse(src).getroot()
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SUMO FCD XML: {exc}") from exc
    if root.tag != "fcd-export":
        raise ValueError("Expected a SUMO fcd-export document")

    id_table: dict[tuple[str, str], int] = {}
    frames: list[dict[str, Any]] = []

    for f_idx, ts_el in enumerate(root.findall("timestep")):
        t_s = float(ts_el.attrib.get("time", f_idx * 0.2))
        if not isfinite(t_s):
            raise ValueError("Invalid SUMO timestep")
        tracks: list[dict[str, Any]] = []
        seen = set()
        for elem in list(ts_el):
            tag = elem.tag.lower()
            if tag not in ("vehicle", "person"):
                continue
            if not elem.get("id") or "x" not in elem.attrib or "y" not in elem.attrib:
                raise ValueError("Expected SUMO actor ID and position")
            raw_id = elem.attrib["id"]
            # Vehicle and person IDs have separate namespaces in FCD.
            key = (tag, raw_id)
            if key in seen:
                raise ValueError(f"Duplicate SUMO actor {key} at time {t_s}")
            seen.add(key)
            tid = id_table.setdefault(key, len(id_table) + 1)
            x_m = float(elem.attrib["x"])
            y_m = float(elem.attrib["y"])
            spd = float(elem.attrib.get("speed", 0.0))
            # SUMO angle: 0 deg = North (+y), clockwise; convert to standard math rad (0 = +x, CCW)
            angle_deg = float(elem.attrib.get("angle", 90.0))
            if not all(map(isfinite, (t_s, x_m, y_m, angle_deg, spd))) or spd < 0:
                raise ValueError("Invalid SUMO time, position or velocity")
            yaw_rad = radians(90.0 - angle_deg)
            vx = spd * cos(yaw_rad)
            vy = spd * sin(yaw_rad)
            vtype = str(elem.attrib.get("type", "")).lower()
            if tag == "person" or "ped" in vtype:
                cid = 0
            elif "bike" in vtype or "cyc" in vtype:
                cid = 1
            elif "bus" in vtype:
                cid = 4
            elif "truck" in vtype:
                cid = 3
            else:
                cid = 2

            # Provide a synthetic pinhole bbox placeholder alongside authoritative metric coordinates
            tracks.append({
                "track_id": tid,
                "sumo_id": raw_id,
                "sumo_angle_deg": angle_deg,
                "sumo_type": elem.attrib.get("type"),
                "sumo_tag": tag,
                "class_id": cid,
                "x_m": x_m,
                "y_m": y_m,
                "vx_mps": vx,
                "vy_mps": vy,
                "speed_mps": spd,
                "confidence": 1.0,
                "bbox": [600.0, 380.0, 648.0, 416.0],
            })
        frames.append({
            "frame": {"sequence": seq, "index": f_idx, "time_seconds": t_s},
            "tracks": tracks,
        })

    res = _write_dsx_tracks_jsonl(src, Path(output_jsonl).resolve(), frames, source_format="sumo_fcd_xml")
    return {"adapter": "sumo_fcd_to_dsx", "input_path": str(src), "unique_actors": len(id_table), **res}


def dsx_jsonl_to_sumo_fcd_xml(tracks_jsonl: str | Path, output_xml: str | Path) -> dict[str, Any]:
    """Export DriveSense-X ``tracks.jsonl`` trajectories to valid SUMO ``fcd-export`` XML."""
    from ..smart_transport.traffic_flow import BirdEyeProjector

    src = Path(tracks_jsonl).resolve()
    out = Path(output_xml).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    proj = BirdEyeProjector()

    root = ET.Element("fcd-export")
    n_timesteps = 0
    n_entities = 0
    for idx, rec in enumerate(_iter_dsx_frames(src)):
        fobj = rec.get("frame") or {}
        t_s = float(fobj.get("time_seconds", rec.get("timestamp", idx * 0.2)))
        if not isfinite(t_s):
            raise ValueError("Invalid SUMO timestep")
        ts_el = ET.SubElement(root, "timestep", {"time": str(t_s)})
        n_timesteps += 1
        for tr in rec.get("tracks", ()):
            tid = int(tr["track_id"])
            cid = int(tr.get("class_id", 2))
            if "x_m" in tr and "y_m" in tr:
                xm, ym = float(tr["x_m"]), float(tr["y_m"])
            else:
                pt = proj.project_bbox_footpoint(track_box(tr))
                if pt is None:
                    continue
                xm, ym = float(pt[0]), float(pt[1])
            vx, vy = float(tr.get("vx_mps", 0.)), float(tr.get("vy_mps", 0.))
            spd = hypot(vx, vy) if "vx_mps" in tr or "vy_mps" in tr else float(tr.get("speed_mps", 0.))
            # SUMO uses clockwise degrees from north. Retain parked headings.
            angle = degrees(atan2(vx, vy)) if spd > 0. and (vx or vy) else float(tr.get("sumo_angle_deg", 90.))
            if not all(map(isfinite, (t_s, xm, ym, spd, angle))) or spd < 0:
                raise ValueError("Invalid SUMO time, position or velocity")
            tag = tr.get("sumo_tag", "person" if cid == 0 else "vehicle")
            if tag not in ("person", "vehicle"):
                raise ValueError("Invalid SUMO actor tag")
            vtype = {0: "pedestrian", 1: "bicycle", 2: "passenger", 3: "truck", 4: "bus"}.get(cid, "passenger")
            ET.SubElement(ts_el, tag, {
                "id": str(tr.get("sumo_id", f"dsx_{tid}")),
                "x": str(xm),
                "y": str(ym),
                "angle": str(round(angle % 360., 8) % 360.),
                "type": str(tr.get("sumo_type") or vtype),
                "speed": str(spd),
            })
            n_entities += 1

    ET.indent(root, space="  ")
    with track_output(src, out, binary=True) as fh:
        ET.ElementTree(root).write(fh, encoding="utf-8", xml_declaration=True)
    return {
        "adapter": "dsx_to_sumo_fcd",
        "input_path": str(src),
        "output_path": str(out),
        "timesteps_written": n_timesteps,
        "entities_written": n_entities,
    }
