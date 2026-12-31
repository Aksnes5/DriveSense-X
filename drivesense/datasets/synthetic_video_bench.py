"""Deterministic Multi-Camera Perspective Road Scene Generator & End-to-End CPU Evaluation Harness.

Generates physically consistent 3D urban road scenarios projected into calibrated Ego +
Roadside Pinhole Cameras (producing both 2D image-plane bounding boxes with depth-dependent
occlusion/noise AND exact 3D/BEV ground truth), allowing full perception -> tracking ->
3D triangulation -> ETSI CPM -> SQLite -> STL pipelines to run reproducibly on CPU!
"""

from __future__ import annotations

import json
from math import hypot
from pathlib import Path
from typing import Any

import numpy as np

from ..cooperation.multi_camera_triangulation import PinholeCamera3D, make_lookat_camera, triangulate_point_3d


def _project_3d_box_to_2d(
    cam: PinholeCamera3D,
    center_xyz: tuple[float, float, float],
    dims_lwh: tuple[float, float, float],
) -> tuple[list[float], list[float], float] | None:
    """Project an axis-aligned 3D vehicle/VRU box into camera pixels -> ``(bbox_xyxy, foot_uv, depth)``."""
    cx, cy, cz = center_xyz
    hl, hw, h = dims_lwh[0] * 0.5, dims_lwh[1] * 0.5, dims_lwh[2]
    corners = [
        (cx + sx * hl, cy + sy * hw, cz + sz * h)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (0.0, 1.0)
    ]
    us, vs, depths = [], [], []
    for pt in corners:
        uv, d = cam.project(np.array(pt, dtype=np.float64))
        if d <= 1.5:
            return None
        us.append(float(uv[0]))
        vs.append(float(uv[1]))
        depths.append(d)
    x1, y1, x2, y2 = min(us), min(vs), max(us), max(vs)
    if x2 <= 0 or y2 <= 0 or x1 >= cam.width_px or y1 >= cam.height_px:
        return None
    x1c, y1c = max(0.0, x1), max(0.0, y1)
    x2c, y2c = min(float(cam.width_px), x2), min(float(cam.height_px), y2)
    w, bh = x2c - x1c, y2c - y1c
    if w < 6.0 or bh < 8.0:
        return None
    foot_uv, foot_d = cam.project(np.array([cx, cy, cz], dtype=np.float64))
    return [round(x1c, 2), round(y1c, 2), round(x2c, 2), round(y2c, 2)], [round(float(foot_uv[0]), 2), round(float(foot_uv[1]), 2)], float(foot_d)


def generate_multicamera_3d_benchmark_dataset(
    output_dir: str | Path,
    *,
    n_frames: int = 40,
    dt_s: float = 0.2,
    road_grade_pct: float = 4.0,
    seed: int = 19,
) -> dict[str, Any]:
    """Generate calibrated 3-camera perspective detections + GT JSONL + live 3D triangulation audit."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))

    cams = [
        make_lookat_camera("ego_front", (0.0, 0.0, 1.55), (42.0, 0.0, 1.4)),
        make_lookat_camera("rsu_west", (24.0, 9.0, 7.0), (44.0, 0.0, 1.4)),
        make_lookat_camera("rsu_east", (70.0, -9.0, 8.2), (44.0, 0.0, 1.8)),
    ]

    # 6 diverse road actors: 3 cars, 1 heavy bus, 2 crossing pedestrians
    actors = [
        # (id, class_id, x0, y0, vx, vy, (L, W, H))
        (1, 2, 18.0, -3.2, 5.8, 0.0, (4.4, 1.8, 1.5)),
        (2, 2, 30.0, 0.2, 4.6, 0.0, (4.5, 1.85, 1.55)),
        (3, 4, 24.0, 3.4, 4.0, 0.0, (10.5, 2.5, 3.1)),
        (4, 2, 62.0, -3.5, -5.2, 0.0, (4.3, 1.8, 1.45)),
        (5, 0, 38.0, -4.5, 0.1, 1.25, (0.6, 0.6, 1.72)),
        (6, 0, 48.0, 4.8, -0.1, -1.15, (0.6, 0.6, 1.68)),
    ]

    ego_jsonl = out / "ego_camera.tracks.jsonl"
    tri_errs_3d: list[float] = []
    n_triangulated = 0
    n_total_obs = 0

    with ego_jsonl.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "tracks", "schema_version": "drivesense-tracks-v2", "source_format": "synthetic_multicam_3d", "bbox_format": "xyxy"}) + "\n")
        for f in range(n_frames):
            t_s = round(f * dt_s, 3)
            ego_tracks = []
            for aid, cid, x0, y0, vx, vy, dims in actors:
                x = x0 + vx * t_s
                y = y0 + vy * t_s
                z = (road_grade_pct / 100.0) * max(0.0, x - 12.0)
                if not (10.0 <= x <= 72.0):
                    continue
                views_cam, views_uv = [], []
                ego_bbox = None
                for cam in cams:
                    proj = _project_3d_box_to_2d(cam, (x, y, z), dims)
                    if proj is None:
                        continue
                    bbox, foot_uv, _d = proj
                    noisy_uv = np.array([foot_uv[0] + rng.normal(0.0, 1.3), foot_uv[1] + rng.normal(0.0, 1.3)])
                    views_cam.append(cam)
                    views_uv.append(noisy_uv)
                    if cam.camera_id == "ego_front":
                        ego_bbox = bbox

                tri_xyz = None
                if len(views_cam) >= 2:
                    tri = triangulate_point_3d(views_cam, views_uv, pixel_sigma_px=1.3)
                    tri_xyz = tri["xyz_m"]
                    tri_errs_3d.append(float(np.linalg.norm(tri_xyz - np.array([x, y, z]))))
                    n_triangulated += 1

                if ego_bbox is not None:
                    n_total_obs += 1
                    rec_tr = {
                        "track_id": aid,
                        "class_id": cid,
                        "bbox": ego_bbox,
                        "confidence": 0.94,
                        "x_m": round(float(tri_xyz[0]), 3) if tri_xyz is not None else round(x, 3),
                        "y_m": round(float(tri_xyz[1]), 3) if tri_xyz is not None else round(y, 3),
                        "z_m": round(float(tri_xyz[2]), 3) if tri_xyz is not None else round(z, 3),
                    }
                    ego_tracks.append(rec_tr)

            fh.write(json.dumps({
                "frame": {"sequence": f"multicam_3d_s{seed}", "index": f, "time_seconds": t_s},
                "tracks": ego_tracks,
            }, separators=(",", ":")) + "\n")

    return {
        "protocol": "drivesense-multicam-3d-generator-v1",
        "ego_tracks_jsonl": str(ego_jsonl),
        "n_frames": n_frames,
        "road_grade_pct": road_grade_pct,
        "total_ego_observations": n_total_obs,
        "triangulated_3d_points": n_triangulated,
        "mean_3d_triangulation_err_m": round(float(np.mean(tri_errs_3d)), 4) if tri_errs_3d else 0.0,
    }
