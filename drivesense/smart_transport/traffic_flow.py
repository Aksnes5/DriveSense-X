"""Traffic flow state estimation from tracked road trajectories.

Implements:
- Pinhole / homography ground-plane projection from image-plane bounding boxes to metric road coordinates
- Edie's (1963) generalized macroscopic definitions: flow ``q`` [veh/h], density ``k`` [veh/km],
  space-mean speed ``v_s`` [km/h], alongside time-mean speed ``v_t`` [km/h] (Wardrop's relation)
- Greenshields & Triangular (Newell-Daganzo) fundamental diagram fitting
- Lighthill-Whitham-Richards (LWR) kinematic shockwave speed
- Perception-to-traffic-state error propagation audit directly from DriveSense-X ``tracks.jsonl``
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import cos, isfinite, radians, sin, tan
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..track_io import read_track_records


VEHICLE_CLASS_IDS = frozenset({2, 3, 4, 5})  # car, truck, bus, train in BDD100K TRACK_CLASSES
VRU_CLASS_IDS = frozenset({0, 1, 6, 7})      # pedestrian, rider, motorcycle, bicycle


@dataclass(frozen=True)
class TrajectorySample:
    """Metric ground-plane observation of a tracked road participant."""

    track_id: int
    class_id: int
    timestamp: float  # seconds
    x_m: float        # longitudinal position along corridor (meters)
    y_m: float        # lateral position across lanes (meters)
    speed_mps: float | None = None


@dataclass(frozen=True)
class EdieState:
    """Edie's (1963) generalized macroscopic traffic variables over space-time window L x T."""

    corridor_length_m: float
    window_duration_s: float
    total_distance_m: float
    total_time_s: float
    flow_vph: float                  # q [veh/h]
    density_vpkm: float              # k [veh/km]
    space_mean_speed_kmh: float      # v_s = q / k [km/h]
    time_mean_speed_kmh: float       # midpoint crossing mean [km/h], 0 if no crossings
    wardrop_gap_kmh: float           # observed gap; finite-window populations may differ
    unique_tracks: int
    active_samples: int
    virtual_loop_counts: int         # tracks crossing midpoint x_mid


@dataclass(frozen=True)
class FundamentalDiagramFit:
    """Fitted macroscopic fundamental diagram parameters."""

    model: str
    free_flow_speed_kmh: float
    jam_density_vpkm: float
    capacity_vph: float
    critical_density_vpkm: float
    backward_wave_speed_kmh: float | None
    r_squared: float
    rmse_vph: float


class BirdEyeProjector:
    """Flat-ground pinhole or explicit 3x3 homography projector from image (u, v) to road (x_m, y_m).

    Default intrinsics approximate a 1280x720 dashcam mounted at height 1.35 m with slight
    downward pitch (3.5 deg), mapping bounding-box bottom centers onto the road plane.
    """

    def __init__(
        self,
        *,
        image_width: int = 1280,
        image_height: int = 720,
        focal_px: float = 920.0,
        camera_height_m: float = 1.35,
        pitch_deg: float = 3.5,
        homography: np.ndarray | None = None,
        max_range_m: float = 120.0,
    ):
        if image_width <= 0 or image_height <= 0 or focal_px <= 0 or camera_height_m <= 0:
            raise ValueError("Camera geometry parameters must be positive")
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.cx = 0.5 * image_width
        self.cy = 0.5 * image_height
        self.focal_px = float(focal_px)
        self.camera_height_m = float(camera_height_m)
        self.pitch_rad = radians(float(pitch_deg))
        self.max_range_m = float(max_range_m)
        self.homography = None if homography is None else np.asarray(homography, dtype=np.float64)
        if self.homography is not None and self.homography.shape != (3, 3):
            raise ValueError("Homography matrix must have shape (3, 3)")

    def project_point(self, u: float, v: float) -> tuple[float, float] | None:
        """Project image pixel (u, v) onto ground plane (x_longitudinal_m, y_lateral_m)."""
        if self.homography is not None:
            vec = self.homography @ np.array([float(u), float(v), 1.0], dtype=np.float64)
            if abs(vec[2]) < 1e-9 or not np.isfinite(vec).all():
                return None
            x_m, y_m = float(vec[0] / vec[2]), float(vec[1] / vec[2])
            if not (0.0 < x_m <= self.max_range_m):
                return None
            return x_m, y_m

        # Flat-ground pinhole ray intersection: downward ray below horizon intersects z = -h_cam
        ray_y = (float(v) - self.cy) / self.focal_px
        ray_x = (float(u) - self.cx) / self.focal_px
        # Rotate camera ray by pitch around camera x-axis
        cos_p, sin_p = cos(self.pitch_rad), sin(self.pitch_rad)
        down_component = ray_y * cos_p + sin_p
        fwd_component = cos_p - ray_y * sin_p
        if down_component <= 1e-4 or fwd_component <= 1e-4:
            return None
        depth_z = self.camera_height_m / down_component
        x_m = depth_z * fwd_component
        y_m = depth_z * ray_x
        if not (0.5 <= x_m <= self.max_range_m and abs(y_m) <= 60.0):
            return None
        return float(x_m), float(y_m)

    def project_bbox_footpoint(self, bbox_xyxy: Iterable[float]) -> tuple[float, float] | None:
        x1, y1, x2, y2 = (float(c) for c in bbox_xyxy)
        return self.project_point(0.5 * (x1 + x2), y2)


def edie_traffic_state(
    samples: list[TrajectorySample],
    *,
    x_min_m: float,
    x_max_m: float,
    t_min_s: float,
    t_max_s: float,
    vehicle_classes: frozenset[int] | None = VEHICLE_CLASS_IDS,
    min_dt_s: float = 1e-3,
    max_segment_dt_s: float = 2.0,
) -> EdieState:
    """Compute Edie's (1963) generalized q, k, v_s and time-mean speed v_t inside [x_min, x_max] x [t_min, t_max]."""
    length_m = float(x_max_m) - float(x_min_m)
    duration_s = float(t_max_s) - float(t_min_s)
    if not all(map(isfinite, (x_min_m, x_max_m, t_min_s, t_max_s, min_dt_s, max_segment_dt_s))):
        raise ValueError("Expected finite traffic window and sampling bounds")
    if not 0 < min_dt_s <= max_segment_dt_s:
        raise ValueError("Invalid trajectory segment duration bounds")
    if length_m <= 0 or duration_s <= 0:
        raise ValueError("Space-time box length and duration must be strictly positive")

    by_track: dict[int, list[TrajectorySample]] = defaultdict(list)
    for s in samples:
        if vehicle_classes is not None and s.class_id not in vehicle_classes:
            continue
        if not isfinite(s.timestamp) or not isfinite(s.x_m):
            raise ValueError("Nonfinite trajectory time or longitudinal position")
        by_track[int(s.track_id)].append(s)

    total_dist_m = 0.0
    total_time_s = 0.0
    crossing_speeds_mps: list[float] = []
    unique_in_box: set[int] = set()
    active_samples = 0
    x_mid = 0.5 * (x_min_m + x_max_m)
    loop_crossings = 0

    for tid, pts in by_track.items():
        pts.sort(key=lambda item: item.timestamp)
        for a, b in zip(pts, pts[1:]):
            dt = b.timestamp - a.timestamp
            if dt < min_dt_s or dt > max_segment_dt_s:
                continue
            # Clip segment linearly to time window [t_min_s, t_max_s]
            t0 = max(a.timestamp, t_min_s)
            t1 = min(b.timestamp, t_max_s)
            if t1 <= t0:
                continue
            f0 = (t0 - a.timestamp) / dt
            f1 = (t1 - a.timestamp) / dt
            x0 = a.x_m + f0 * (b.x_m - a.x_m)
            x1 = a.x_m + f1 * (b.x_m - a.x_m)
            seg_dt = t1 - t0
            seg_dx = x1 - x0

            # Clip linearly to spatial corridor [x_min_m, x_max_m]
            if abs(seg_dx) < 1e-9:
                if x_min_m <= x0 <= x_max_m:
                    s_lo, s_hi = 0.0, 1.0
                else:
                    continue
            else:
                r_min = (x_min_m - x0) / seg_dx
                r_max = (x_max_m - x0) / seg_dx
                s_lo = max(0.0, min(r_min, r_max))
                s_hi = min(1.0, max(r_min, r_max))
                if s_hi <= s_lo:
                    continue

            clipped_dt = (s_hi - s_lo) * seg_dt
            clipped_x0 = x0 + s_lo * seg_dx
            clipped_x1 = x0 + s_hi * seg_dx
            clipped_dist = abs(clipped_x1 - clipped_x0)

            total_dist_m += clipped_dist
            total_time_s += clipped_dt
            unique_in_box.add(tid)
            active_samples += 1
            # Half-open crossings count a sample on the loop once, in either direction.
            if (clipped_x0 <= x_mid < clipped_x1) or (clipped_x1 < x_mid <= clipped_x0):
                loop_crossings += 1
                crossing_speeds_mps.append(abs(seg_dx) / seg_dt)

    area_km_h = (length_m / 1000.0) * (duration_s / 3600.0)
    flow_vph = (total_dist_m / 1000.0) / area_km_h if area_km_h > 0 else 0.0
    density_vpkm = (total_time_s / 3600.0) / area_km_h if area_km_h > 0 else 0.0
    space_mean_kmh = (total_dist_m / total_time_s) * 3.6 if total_time_s > 1e-9 else 0.0
    # A point detector samples passing vehicles, not every trajectory segment.
    time_mean_kmh = float(np.mean(crossing_speeds_mps) * 3.6) if crossing_speeds_mps else 0.0

    return EdieState(
        corridor_length_m=length_m,
        window_duration_s=duration_s,
        total_distance_m=total_dist_m,
        total_time_s=total_time_s,
        flow_vph=float(flow_vph),
        density_vpkm=float(density_vpkm),
        space_mean_speed_kmh=float(space_mean_kmh),
        time_mean_speed_kmh=float(time_mean_kmh),
        wardrop_gap_kmh=float(time_mean_kmh - space_mean_kmh),
        unique_tracks=len(unique_in_box),
        active_samples=active_samples,
        virtual_loop_counts=loop_crossings,
    )


def fit_greenshields_diagram(densities_vpkm: Iterable[float], flows_vph: Iterable[float]) -> FundamentalDiagramFit:
    """Fit Greenshields parabolic flow-density model: q(k) = v_f * k - (v_f / k_j) * k^2."""
    k = np.asarray(list(densities_vpkm), dtype=np.float64)
    q = np.asarray(list(flows_vph), dtype=np.float64)
    valid = np.isfinite(k) & np.isfinite(q) & (k > 0) & (q >= 0)
    k, q = k[valid], q[valid]
    if len(k) < 3:
        raise ValueError("Greenshields fit requires at least 3 positive (k, q) observations")

    # Least squares for q = a*k - b*k^2 (a = v_f, b = v_f / k_j)
    X = np.column_stack((k, -(k ** 2)))
    coeffs, _, _, _ = np.linalg.lstsq(X, q, rcond=None)
    v_f = max(5.0, float(coeffs[0]))
    b = max(1e-4, float(coeffs[1]))
    k_j = v_f / b
    k_c = 0.5 * k_j
    cap = 0.25 * v_f * k_j
    q_hat = np.maximum(0.0, v_f * k * (1.0 - k / k_j))
    ss_res = float(np.sum((q - q_hat) ** 2))
    ss_tot = float(np.sum((q - np.mean(q)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 1.0
    rmse = float(np.sqrt(ss_res / len(k)))

    return FundamentalDiagramFit(
        model="greenshields",
        free_flow_speed_kmh=v_f,
        jam_density_vpkm=k_j,
        capacity_vph=cap,
        critical_density_vpkm=k_c,
        backward_wave_speed_kmh=None,
        r_squared=r2,
        rmse_vph=rmse,
    )


def fit_triangular_diagram(densities_vpkm: Iterable[float], flows_vph: Iterable[float]) -> FundamentalDiagramFit:
    """Fit Newell-Daganzo Triangular Fundamental Diagram: q(k) = min(v_f * k, w * (k_j - k))."""
    k = np.asarray(list(densities_vpkm), dtype=np.float64)
    q = np.asarray(list(flows_vph), dtype=np.float64)
    valid = np.isfinite(k) & np.isfinite(q) & (k > 0) & (q >= 0)
    k, q = k[valid], q[valid]
    if len(k) < 4:
        raise ValueError("Triangular FD fit requires at least 4 positive (k, q) observations")

    best = None
    k_candidates = np.linspace(float(np.percentile(k, 15)), float(np.percentile(k, 85)), 40)
    for k_c in k_candidates:
        free = k <= k_c
        cong = k > k_c
        if free.sum() < 2 or cong.sum() < 2:
            continue
        # Free-flow branch q = v_f * k through origin
        v_f = float(np.dot(k[free], q[free]) / max(np.dot(k[free], k[free]), 1e-9))
        if v_f <= 1.0:
            continue
        cap = v_f * float(k_c)
        # Congested branch q - cap = -w * (k - k_c) -> solve for w > 0
        dk = k[cong] - k_c
        dq = cap - q[cong]
        w = float(np.dot(dk, dq) / max(np.dot(dk, dk), 1e-9))
        if w <= 1.0:
            continue
        k_j = float(k_c) + cap / w
        q_hat = np.maximum(0.0, np.minimum(v_f * k, w * (k_j - k)))
        sse = float(np.sum((q - q_hat) ** 2))
        if best is None or sse < best[0]:
            best = (sse, v_f, k_j, cap, float(k_c), w)

    if best is None:
        # Fallback to Greenshields if observations only lie on one branch
        gs = fit_greenshields_diagram(k, q)
        return FundamentalDiagramFit(
            model="triangular_fallback_single_branch",
            free_flow_speed_kmh=gs.free_flow_speed_kmh,
            jam_density_vpkm=gs.jam_density_vpkm,
            capacity_vph=gs.capacity_vph,
            critical_density_vpkm=gs.critical_density_vpkm,
            backward_wave_speed_kmh=gs.free_flow_speed_kmh * 0.35,
            r_squared=gs.r_squared,
            rmse_vph=gs.rmse_vph,
        )

    sse, v_f, k_j, cap, k_c, w = best
    ss_tot = float(np.sum((q - np.mean(q)) ** 2))
    r2 = 1.0 - sse / ss_tot if ss_tot > 1e-9 else 1.0
    rmse = float(np.sqrt(sse / len(k)))
    return FundamentalDiagramFit(
        model="triangular_newell_daganzo",
        free_flow_speed_kmh=v_f,
        jam_density_vpkm=k_j,
        capacity_vph=cap,
        critical_density_vpkm=k_c,
        backward_wave_speed_kmh=w,
        r_squared=r2,
        rmse_vph=rmse,
    )


def lwr_shockwave_speed(q1_vph: float, k1_vpkm: float, q2_vph: float, k2_vpkm: float) -> float:
    """Rankine-Hugoniot LWR shockwave propagation speed u_s = (q2 - q1) / (k2 - k1) [km/h]."""
    dk = float(k2_vpkm) - float(k1_vpkm)
    if abs(dk) < 1e-9:
        raise ValueError("Cannot compute shockwave speed between identical traffic densities")
    return (float(q2_vph) - float(q1_vph)) / dk


def summarize_perception_bias(ground_truth: EdieState, observed: EdieState) -> dict[str, float]:
    """Quantify how upstream perception errors bias downstream macroscopic traffic state estimates."""
    def _rel(obs: float, gt: float) -> float:
        return (obs - gt) / gt if abs(gt) > 1e-9 else 0.0

    return {
        "flow_bias_vph": observed.flow_vph - ground_truth.flow_vph,
        "flow_rel_error": _rel(observed.flow_vph, ground_truth.flow_vph),
        "density_bias_vpkm": observed.density_vpkm - ground_truth.density_vpkm,
        "density_rel_error": _rel(observed.density_vpkm, ground_truth.density_vpkm),
        "speed_bias_kmh": observed.space_mean_speed_kmh - ground_truth.space_mean_speed_kmh,
        "speed_rel_error": _rel(observed.space_mean_speed_kmh, ground_truth.space_mean_speed_kmh),
        "unique_track_inflation_ratio": (
            observed.unique_tracks / max(1, ground_truth.unique_tracks)
        ),
    }


def project_tracks_jsonl_to_traffic_state(
    tracks_jsonl: Path,
    *,
    projector: BirdEyeProjector | None = None,
    x_min_m: float = 5.0,
    x_max_m: float = 55.0,
    ego_speed_mps: float = 0.0,
) -> dict[str, Any]:
    """Read a real DriveSense-X ``tracks.jsonl`` and compute per-sequence Edie traffic states.

    Note: For a moving onboard camera, ``ego_speed_mps`` adds the known ego longitudinal velocity
    (zero for stationary roadside/intersection cameras or stopped ego queues).
    """
    proj = projector or BirdEyeProjector()
    by_seq: dict[str, list[TrajectorySample]] = defaultdict(list)
    seq_times: dict[str, list[float]] = defaultdict(list)

    stream = read_track_records(Path(tracks_jsonl).resolve())
    try:
        header = next(stream, None)
        if not header or header.get("type") != "tracks":
            raise ValueError(f"Expected DriveSense-X tracks JSONL at {tracks_jsonl}")
        for row in stream:
            frame = row.get("frame") or {}
            seq = str(frame.get("sequence") or "default")
            ts = float(frame.get("time_seconds") or 0.0)
            seq_times[seq].append(ts)
            for tr in row.get("tracks") or []:
                if "x_m" in tr and "y_m" in tr:
                    x_rel, y_rel = float(tr["x_m"]), float(tr["y_m"])
                else:
                    pt = proj.project_bbox_footpoint(tr["bbox"])
                    if pt is None:
                        continue
                    x_rel, y_rel = pt
                # Convert relative longitudinal coordinate to road-fixed frame using ego displacement
                x_road = x_rel + ego_speed_mps * ts
                by_seq[seq].append(TrajectorySample(
                    track_id=int(tr["track_id"]),
                    class_id=int(tr["class_id"]),
                    timestamp=ts,
                    x_m=x_road,
                    y_m=y_rel,
                ))
    finally:
        stream.close()

    per_sequence = {}
    for seq, times in sorted(seq_times.items()):
        if len(times) < 2:
            continue
        t0, t1 = min(times), max(times)
        if t1 <= t0:
            continue
        state = edie_traffic_state(
            by_seq.get(seq, []),
            x_min_m=x_min_m,
            x_max_m=x_max_m,
            t_min_s=t0,
            t_max_s=t1,
        )
        per_sequence[seq] = {
            "flow_vph": state.flow_vph,
            "density_vpkm": state.density_vpkm,
            "space_mean_speed_kmh": state.space_mean_speed_kmh,
            "time_mean_speed_kmh": state.time_mean_speed_kmh,
            "unique_tracks": state.unique_tracks,
            "virtual_loop_counts": state.virtual_loop_counts,
        }

    flows = [v["flow_vph"] for v in per_sequence.values()]
    densities = [v["density_vpkm"] for v in per_sequence.values()]
    # A stationary queue is a valid zero-speed observation. Only windows
    # without any vehicle-time have undefined space-mean speed.
    speeds = [v["space_mean_speed_kmh"] for v in per_sequence.values() if v["density_vpkm"] > 0]
    return {
        "source_tracks_jsonl": str(Path(tracks_jsonl).resolve()),
        "sequences_evaluated": len(per_sequence),
        "mean_flow_vph": float(np.mean(flows)) if flows else 0.0,
        "mean_density_vpkm": float(np.mean(densities)) if densities else 0.0,
        "mean_space_speed_kmh": float(np.mean(speeds)) if speeds else 0.0,
        "per_sequence": per_sequence,
    }


def analyze_tracks_jsonl_its(
    tracks_jsonl: Path,
    *,
    projector: BirdEyeProjector | None = None,
    x_min_m: float = 5.0,
    x_max_m: float = 55.0,
) -> dict[str, Any]:
    """Comprehensive traffic & sensing analytics directly from any DriveSense-X ``tracks.jsonl``.

    Combines metric Edie traffic-flow projection with image-plane sensing KPIs (vehicle vs. VRU
    exposure, track persistence/fragmentation, encoded ReID crop ratio, and per-frame latency).
    """
    proj = projector or BirdEyeProjector()
    traffic = project_tracks_jsonl_to_traffic_state(
        tracks_jsonl, projector=proj, x_min_m=x_min_m, x_max_m=x_max_m,
    )
    frame_count = 0
    vehicle_obs = 0
    vru_obs = 0
    vehicle_ids: set[tuple[str, int]] = set()
    vru_ids: set[tuple[str, int]] = set()
    track_lengths: dict[tuple[str, int], int] = defaultdict(int)
    encoded_crops = 0
    eligible_crops = 0
    track_ms_vals: list[float] = []
    compute_ms_vals: list[float] = []

    stream = read_track_records(Path(tracks_jsonl).resolve())
    try:
        header = next(stream, None)
        if not header or header.get("type") != "tracks":
            raise ValueError(f"Expected DriveSense-X tracks JSONL at {tracks_jsonl}")
        for row in stream:
            frame_count += 1
            seq = str((row.get("frame") or {}).get("sequence") or "default")
            app = row.get("appearance_work") or {}
            encoded_crops += int(app.get("encoded_crops") or 0)
            eligible_crops += int(app.get("eligible_crops") or 0)
            if isinstance(row.get("track_ms"), (int, float)):
                track_ms_vals.append(float(row["track_ms"]))
            if isinstance(row.get("compute_ms"), (int, float)):
                compute_ms_vals.append(float(row["compute_ms"]))
            for tr in row.get("tracks") or []:
                key = (seq, int(tr["track_id"]))
                cid = int(tr["class_id"])
                track_lengths[key] += 1
                if cid in VEHICLE_CLASS_IDS:
                    vehicle_obs += 1
                    vehicle_ids.add(key)
                elif cid in VRU_CLASS_IDS:
                    vru_obs += 1
                    vru_ids.add(key)
    finally:
        stream.close()

    lengths = list(track_lengths.values())
    short_tracks = sum(1 for n in lengths if n <= 2)
    return {
        "source_tracks_jsonl": str(Path(tracks_jsonl).resolve()),
        "frames": frame_count,
        "traffic_flow": traffic,
        "road_users": {
            "vehicle_observations": vehicle_obs,
            "vru_observations": vru_obs,
            "unique_vehicle_tracks": len(vehicle_ids),
            "unique_vru_tracks": len(vru_ids),
            "mean_track_length_frames": float(np.mean(lengths)) if lengths else 0.0,
            "short_fragment_fraction": short_tracks / max(1, len(lengths)),
        },
        "compute_profile": {
            "encoded_crops": encoded_crops,
            "eligible_crops": eligible_crops,
            "crop_ratio": encoded_crops / eligible_crops if eligible_crops else 0.0,
            "mean_compute_ms": float(np.mean(compute_ms_vals)) if compute_ms_vals else None,
            "p95_compute_ms": float(np.percentile(compute_ms_vals, 95)) if compute_ms_vals else None,
            "mean_track_ms": float(np.mean(track_ms_vals)) if track_ms_vals else None,
            "p95_track_ms": float(np.percentile(track_ms_vals, 95)) if track_ms_vals else None,
        },
    }
