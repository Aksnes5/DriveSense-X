"""3D LiDAR Point Cloud Ground-Plane RANSAC, KD-Tree DBSCAN & L-Shape OBB Detection.

Implements an end-to-end 3D LiDAR object detection pipeline for autonomous driving
and connected roadside perception:
  1. Multi-beam 3D spinning LiDAR ray-casting simulator with sloped urban roads,
     realistic partial L-shape visibility (ray-box slab intersection), inter-object
     occlusion, range noise, and sparse airborne clutter.
  2. Iterative Ground-Plane RANSAC with slope verification and SVD least-squares
     inlier refinement (outperforming flat height thresholding on sloped roads).
  3. KD-Tree accelerated 3D Euclidean DBSCAN clustering (`scipy.spatial.cKDTree`)
     separating multi-vehicle and vulnerable-road-user (VRU) clusters while
     rejecting sparse clutter points.
  4. Search-Based L-Shape Oriented Bounding Box fitting (Zhang et al., IEEE IV 2017)
     using the Closeness & Variance criteria to recover vehicle heading from partial
     two-face LiDAR scans, benchmarked against PCA OBB and axis-aligned AABB.
  5. Exact 3D Oriented Box IoU via Sutherland-Hodgman 2D convex polygon clipping
     combined with vertical z-overlap, Hungarian 1-to-1 evaluation, and 3D AP@0.5.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Box3D:
    """Oriented 3D bounding box in ego/sensor frame (x forward, y left, z up)."""

    cx: float
    cy: float
    cz: float
    length: float
    width: float
    height: float
    yaw: float  # radians, [-pi, pi)
    label: str = "vehicle"
    score: float = 1.0
    n_points: int = 0

    @property
    def volume(self) -> float:
        return max(0.0, self.length) * max(0.0, self.width) * max(0.0, self.height)

    def bev_corners(self) -> np.ndarray:
        """Return (4, 2) CCW corners in BEV (x, y) plane."""
        c = math.cos(self.yaw)
        s = math.sin(self.yaw)
        hl = 0.5 * self.length
        hw = 0.5 * self.width
        local = np.array(
            [[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]],
            dtype=np.float64,
        )
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        return local @ rot.T + np.array([self.cx, self.cy], dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _polygon_area(poly: np.ndarray) -> float:
    """Signed area (positive for CCW) via Shoelace formula."""
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    if len(poly) >= 3 and _polygon_area(poly) < 0.0:
        return poly[::-1].copy()
    return poly


def convex_polygon_intersection_area(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    """Exact 2D intersection area of two convex polygons via Sutherland-Hodgman clipping."""
    subject = _ensure_ccw(np.asarray(poly_a, dtype=np.float64))
    clipper = _ensure_ccw(np.asarray(poly_b, dtype=np.float64))
    if len(subject) < 3 or len(clipper) < 3:
        return 0.0

    output = subject.tolist()
    n_clip = len(clipper)
    for i in range(n_clip):
        cp1 = clipper[i]
        cp2 = clipper[(i + 1) % n_clip]
        edge = cp2 - cp1
        input_list = output
        output = []
        if not input_list:
            break

        def _inside(pt: np.ndarray) -> bool:
            return float(edge[0] * (pt[1] - cp1[1]) - edge[1] * (pt[0] - cp1[0])) >= -1e-12

        def _intersect(s: np.ndarray, e: np.ndarray) -> np.ndarray:
            dc = cp1 - cp2
            dp = s - e
            n1 = cp1[0] * cp2[1] - cp1[1] * cp2[0]
            n2 = s[0] * e[1] - s[1] * e[0]
            denom = dc[0] * dp[1] - dc[1] * dp[0]
            if abs(denom) < 1e-15:
                return 0.5 * (s + e)
            return np.array(
                [(n1 * dp[0] - n2 * dc[0]) / denom, (n1 * dp[1] - n2 * dc[1]) / denom],
                dtype=np.float64,
            )

        s_pt = np.asarray(input_list[-1], dtype=np.float64)
        for pt_raw in input_list:
            e_pt = np.asarray(pt_raw, dtype=np.float64)
            e_in = _inside(e_pt)
            s_in = _inside(s_pt)
            if e_in:
                if not s_in:
                    output.append(_intersect(s_pt, e_pt).tolist())
                output.append(e_pt.tolist())
            elif s_in:
                output.append(_intersect(s_pt, e_pt).tolist())
            s_pt = e_pt

    if len(output) < 3:
        return 0.0
    return max(0.0, abs(_polygon_area(np.asarray(output, dtype=np.float64))))


def oriented_box_bev_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Exact 2D Bird's-Eye-View Oriented Box IoU."""
    area_a = max(0.0, box_a.length * box_a.width)
    area_b = max(0.0, box_b.length * box_b.width)
    if area_a <= 1e-12 or area_b <= 1e-12:
        return 0.0
    # Fast circle bounding rejection
    ra = 0.5 * math.hypot(box_a.length, box_a.width)
    rb = 0.5 * math.hypot(box_b.length, box_b.width)
    if math.hypot(box_a.cx - box_b.cx, box_a.cy - box_b.cy) >= ra + rb:
        return 0.0
    inter = convex_polygon_intersection_area(box_a.bev_corners(), box_b.bev_corners())
    union = area_a + area_b - inter
    if union <= 1e-12:
        return 0.0
    return float(np.clip(inter / union, 0.0, 1.0))


def oriented_box_3d_iou(box_a: Box3D, box_b: Box3D) -> float:
    """Exact 3D Oriented Bounding Box IoU (BEV polygon intersection * z overlap)."""
    vol_a = box_a.volume
    vol_b = box_b.volume
    if vol_a <= 1e-12 or vol_b <= 1e-12:
        return 0.0
    za_min = box_a.cz - 0.5 * box_a.height
    za_max = box_a.cz + 0.5 * box_a.height
    zb_min = box_b.cz - 0.5 * box_b.height
    zb_max = box_b.cz + 0.5 * box_b.height
    z_overlap = max(0.0, min(za_max, zb_max) - max(za_min, zb_min))
    if z_overlap <= 1e-12:
        return 0.0
    ra = 0.5 * math.hypot(box_a.length, box_a.width)
    rb = 0.5 * math.hypot(box_b.length, box_b.width)
    if math.hypot(box_a.cx - box_b.cx, box_a.cy - box_b.cy) >= ra + rb:
        return 0.0
    bev_inter = convex_polygon_intersection_area(box_a.bev_corners(), box_b.bev_corners())
    inter_vol = bev_inter * z_overlap
    union_vol = vol_a + vol_b - inter_vol
    if union_vol <= 1e-12:
        return 0.0
    return float(np.clip(inter_vol / union_vol, 0.0, 1.0))


def heading_error_deg_mod_pi(yaw_pred: float, yaw_gt: float) -> float:
    """Smallest undirected heading error in [0, 90] deg (symmetric vehicle orientation)."""
    diff = (yaw_pred - yaw_gt + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    return abs(math.degrees(diff))


def simulate_spinning_lidar_scene(
    boxes: Sequence[Box3D],
    road_grade_x: float = 0.032,
    road_cross_slope_y: float = -0.022,
    sensor_height_m: float = 1.75,
    n_elev_beams: int = 32,
    n_azimuth_bins: int = 600,
    max_range_m: float = 55.0,
    range_noise_std_m: float = 0.022,
    n_clutter_points: int = 75,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Ray-cast a realistic multi-beam spinning LiDAR scan over sloped road + 3D boxes.

    Uses exact vectorized ray-box slab intersection in each box's rotated frame so
    every vehicle exhibits authentic single/two-face L-shape visibility and realistic
    inter-object occlusion.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    elev_deg = np.linspace(-18.0, 6.0, n_elev_beams, dtype=np.float64)
    azim_rad = np.linspace(-math.pi, math.pi, n_azimuth_bins, endpoint=False, dtype=np.float64)
    el_grid, az_grid = np.meshgrid(np.deg2rad(elev_deg), azim_rad, indexing="ij")
    cos_el = np.cos(el_grid).ravel()
    dirs = np.stack(
        [
            cos_el * np.cos(az_grid).ravel(),
            cos_el * np.sin(az_grid).ravel(),
            np.sin(el_grid).ravel(),
        ],
        axis=1,
    )  # (R, 3) unit ray directions from sensor origin (0, 0, 0)

    n_rays = dirs.shape[0]
    best_t = np.full(n_rays, np.inf, dtype=np.float64)
    # 0 = none, 1 = ground, 2+idx = box idx
    hit_id = np.zeros(n_rays, dtype=np.int32)

    # 1. Ground plane intersection: z = grade_x * x + cross_y * y - sensor_height
    #    => (-grade_x) * x + (-cross_y) * y + 1 * z + sensor_height = 0
    g_normal = np.array([-road_grade_x, -road_cross_slope_y, 1.0], dtype=np.float64)
    g_norm_len = float(np.linalg.norm(g_normal))
    g_normal_unit = g_normal / g_norm_len
    g_d_unit = sensor_height_m / g_norm_len

    denom = dirs @ g_normal_unit
    valid_g = denom < -1e-4
    t_g = np.where(valid_g, -g_d_unit / np.where(valid_g, denom, -1.0), np.inf)
    g_hits = (t_g > 2.2) & (t_g < max_range_m)
    best_t[g_hits] = t_g[g_hits]
    hit_id[g_hits] = 1

    # 2. Exact vectorized ray-OBB slab intersection for every 3D box
    for idx, box in enumerate(boxes):
        c = math.cos(box.yaw)
        s = math.sin(box.yaw)
        # World-to-local rotation R^T
        rt = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Origin in box local frame: o_loc = R^T (0 - center)
        center = np.array([box.cx, box.cy, box.cz], dtype=np.float64)
        o_loc = -(rt @ center)
        d_loc = dirs @ rt.T  # (R, 3)
        half = np.array([0.5 * box.length, 0.5 * box.width, 0.5 * box.height], dtype=np.float64)

        inv_d = np.where(np.abs(d_loc) > 1e-9, 1.0 / np.where(np.abs(d_loc) > 1e-9, d_loc, 1.0), 1e12)
        t1 = (-half - o_loc) * inv_d
        t2 = (half - o_loc) * inv_d
        tmin = np.max(np.minimum(t1, t2), axis=1)
        tmax = np.min(np.maximum(t1, t2), axis=1)

        # Handle rays parallel to slab outside bounds
        parallel_out = np.any((np.abs(d_loc) <= 1e-9) & (np.abs(o_loc) > half), axis=1)
        hit = (~parallel_out) & (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1.5) & (tmin < best_t)
        best_t[hit] = tmin[hit]
        hit_id[hit] = 2 + idx

    valid = np.isfinite(best_t) & (best_t < max_range_m)
    noisy_t = best_t[valid] + rng.normal(0.0, range_noise_std_m, size=int(np.sum(valid)))
    pts = dirs[valid] * noisy_t[:, None]
    labels = hit_id[valid]

    # 3. Sparse airborne / roadside outlier clutter points (should be rejected by DBSCAN)
    if n_clutter_points > 0:
        cx = rng.uniform(-35.0, 35.0, size=n_clutter_points)
        cy = rng.uniform(-25.0, 25.0, size=n_clutter_points)
        gz = road_grade_x * cx + road_cross_slope_y * cy - sensor_height_m
        cz = gz + rng.uniform(0.35, 3.2, size=n_clutter_points)
        clutter = np.stack([cx, cy, cz], axis=1)
        pts = np.vstack([pts, clutter])
        labels = np.concatenate([labels, np.full(n_clutter_points, -1, dtype=np.int32)])

    return {
        "points": pts,
        "point_labels": labels,  # 1=ground, >=2=box_idx+2, -1=clutter
        "ground_plane_gt": np.array([g_normal_unit[0], g_normal_unit[1], g_normal_unit[2], g_d_unit]),
        "boxes_gt": list(boxes),
    }


def ransac_ground_plane(
    points: np.ndarray,
    dist_thresh: float = 0.14,
    n_iters: int = 160,
    max_slope_deg: float = 12.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Segment sloped urban road ground plane via RANSAC + SVD least-squares refit.

    Returns:
        plane: (4,) array [nx, ny, nz, d] with ||n||=1, nz > 0, satisfying n^T p + d = 0
        ground_mask: (N,) bool array where True denotes ground inliers
    """
    pts = np.asarray(points, dtype=np.float64)
    n_pts = pts.shape[0]
    if n_pts < 3:
        return np.array([0.0, 0.0, 1.0, 1.75]), np.zeros(n_pts, dtype=bool)
    if rng is None:
        rng = np.random.default_rng(7)

    cos_max_slope = math.cos(math.radians(max_slope_deg))
    # Bias sampling toward lower 65% of z-coordinates (ground prior) for fast convergence
    z_cut = float(np.percentile(pts[:, 2], 65.0))
    cand_idx = np.flatnonzero(pts[:, 2] <= z_cut)
    if len(cand_idx) < 3:
        cand_idx = np.arange(n_pts)

    best_inliers = np.zeros(n_pts, dtype=bool)
    best_count = -1
    best_plane = np.array([0.0, 0.0, 1.0, -float(np.median(pts[:, 2]))], dtype=np.float64)

    for _ in range(n_iters):
        sample = rng.choice(cand_idx, size=3, replace=False)
        p1, p2, p3 = pts[sample[0]], pts[sample[1]], pts[sample[2]]
        normal = np.cross(p2 - p1, p3 - p1)
        n_len = float(np.linalg.norm(normal))
        if n_len < 1e-6:
            continue
        normal = normal / n_len
        if normal[2] < 0.0:
            normal = -normal
        if normal[2] < cos_max_slope:
            continue
        d = -float(np.dot(normal, p1))
        dists = np.abs(pts @ normal + d)
        inliers = dists <= dist_thresh
        count = int(np.sum(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_plane = np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)

    # SVD least-squares plane refinement on all inliers
    if best_count >= 10:
        inlier_pts = pts[best_inliers]
        centroid = np.mean(inlier_pts, axis=0)
        centered = inlier_pts - centroid
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        normal = vh[-1]
        if normal[2] < 0.0:
            normal = -normal
        if normal[2] >= cos_max_slope:
            d = -float(np.dot(normal, centroid))
            best_plane = np.array([normal[0], normal[1], normal[2], d], dtype=np.float64)
            # Re-evaluate inliers against refined plane (also absorb points slightly below road)
            signed = pts @ normal + d
            best_inliers = signed <= dist_thresh

    return best_plane, best_inliers


def dbscan_3d_kdtree(
    points: np.ndarray,
    eps: float = 0.72,
    min_samples: int = 8,
) -> np.ndarray:
    """O(N log N) KD-Tree accelerated 3D Euclidean DBSCAN clustering.

    Returns integer labels (N,) where -1 marks rejected noise/clutter points.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    labels = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return labels

    tree = cKDTree(pts)
    neighbors_list = tree.query_ball_point(pts, r=eps)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        nbrs = neighbors_list[i]
        if len(nbrs) < min_samples:
            continue  # Noise
        labels[i] = cluster_id
        queue = list(nbrs)
        head = 0
        in_queue = set(queue)
        while head < len(queue):
            q = queue[head]
            head += 1
            if not visited[q]:
                visited[q] = True
                q_nbrs = neighbors_list[q]
                if len(q_nbrs) >= min_samples:
                    for nb in q_nbrs:
                        if nb not in in_queue:
                            in_queue.add(nb)
                            queue.append(nb)
            if labels[q] == -1:
                labels[q] = cluster_id
        cluster_id += 1

    return labels


def _lshape_score(c1: np.ndarray, c2: np.ndarray, criterion: str = "closeness") -> float:
    """Evaluate Zhang et al. (IEEE IV 2017) L-shape criterion at projected coordinates."""
    c1_max, c1_min = float(np.max(c1)), float(np.min(c1))
    c2_max, c2_min = float(np.max(c2)), float(np.min(c2))
    d1 = np.minimum(c1_max - c1, c1 - c1_min)
    d2 = np.minimum(c2_max - c2, c2 - c2_min)
    if criterion == "variance":
        mask = d1 < d2
        e1 = d1[mask]
        e2 = d2[~mask]
        v1 = -float(np.var(e1)) if len(e1) > 1 else 0.0
        v2 = -float(np.var(e2)) if len(e2) > 1 else 0.0
        return v1 + v2
    if criterion == "area":
        return -max(1e-6, (c1_max - c1_min) * (c2_max - c2_min))
    # Default: Zhang et al. (IV 2017) Closeness criterion (most robust to L-shape sparsity)
    d_min = np.maximum(np.minimum(d1, d2), 0.03)
    return float(np.sum(1.0 / d_min))


def _box_from_theta(
    pts_3d: np.ndarray,
    theta: float,
    ground_plane: np.ndarray,
    prior_min_dim: float = 0.45,
) -> Box3D:
    """Construct an oriented 3D bounding box at yaw `theta` from cluster points."""
    pts_2d = pts_3d[:, :2]
    c = math.cos(theta)
    s = math.sin(theta)
    e1 = np.array([c, s], dtype=np.float64)
    e2 = np.array([-s, c], dtype=np.float64)
    c1 = pts_2d @ e1
    c2 = pts_2d @ e2

    c1_min, c1_max = float(np.min(c1)), float(np.max(c1))
    c2_min, c2_max = float(np.min(c2)), float(np.max(c2))
    dim1 = max(prior_min_dim, c1_max - c1_min)
    dim2 = max(prior_min_dim, c2_max - c2_min)
    mid1 = 0.5 * (c1_min + c1_max)
    mid2 = 0.5 * (c2_min + c2_max)

    center_xy = mid1 * e1 + mid2 * e2
    yaw = theta
    length, width = dim1, dim2
    if dim2 > dim1:
        length, width = dim2, dim1
        yaw = theta + 0.5 * math.pi
    # Normalize yaw to [-pi/2, pi/2)
    yaw = (yaw + 0.5 * math.pi) % math.pi - 0.5 * math.pi

    # Vertical bounds anchored to estimated ground plane below cluster centroid
    gn = ground_plane[:3]
    gd = ground_plane[3]
    z_ground = -(gn[0] * center_xy[0] + gn[1] * center_xy[1] + gd) / max(1e-6, gn[2])
    z_min = min(float(np.min(pts_3d[:, 2])), z_ground + 0.08)
    z_max = max(float(np.max(pts_3d[:, 2])), z_min + 0.5)
    height = max(0.5, z_max - z_min)
    cz = 0.5 * (z_min + z_max)

    label = "vru" if (length < 1.8 and width < 1.3) else "vehicle"
    score = float(np.clip(len(pts_3d) / 120.0, 0.25, 0.99))
    return Box3D(
        cx=float(center_xy[0]),
        cy=float(center_xy[1]),
        cz=float(cz),
        length=float(length),
        width=float(width),
        height=float(height),
        yaw=float(yaw),
        label=label,
        score=score,
        n_points=int(len(pts_3d)),
    )


def fit_lshape_obb_3d(
    pts_3d: np.ndarray,
    ground_plane: np.ndarray,
    criterion: str = "closeness",
    n_coarse_angles: int = 90,
) -> Box3D:
    """Search-based L-Shape OBB fitting (Zhang et al., IEEE IV 2017) with coarse-to-fine search."""
    pts_2d = pts_3d[:, :2]
    thetas = np.linspace(0.0, 0.5 * math.pi, n_coarse_angles, endpoint=False)
    best_theta = 0.0
    best_score = -1e18

    for th in thetas:
        c, s = math.cos(th), math.sin(th)
        c1 = pts_2d[:, 0] * c + pts_2d[:, 1] * s
        c2 = -pts_2d[:, 0] * s + pts_2d[:, 1] * c
        sc = _lshape_score(c1, c2, criterion=criterion)
        if sc > best_score:
            best_score = sc
            best_theta = float(th)

    # Fine 0.1-deg local refinement around best coarse angle
    step = (0.5 * math.pi) / n_coarse_angles
    fine_thetas = np.linspace(best_theta - step, best_theta + step, 21)
    for th in fine_thetas:
        c, s = math.cos(th), math.sin(th)
        c1 = pts_2d[:, 0] * c + pts_2d[:, 1] * s
        c2 = -pts_2d[:, 0] * s + pts_2d[:, 1] * c
        sc = _lshape_score(c1, c2, criterion=criterion)
        if sc > best_score:
            best_score = sc
            best_theta = float(th)

    return _box_from_theta(pts_3d, best_theta, ground_plane)


def fit_pca_obb_3d(pts_3d: np.ndarray, ground_plane: np.ndarray) -> Box3D:
    """Baseline PCA eigenvalue oriented bounding box (biased on partial L-shapes)."""
    pts_2d = pts_3d[:, :2]
    centered = pts_2d - np.mean(pts_2d, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(pts_2d) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]
    theta = math.atan2(float(principal[1]), float(principal[0]))
    return _box_from_theta(pts_3d, theta, ground_plane)


def fit_aabb_3d(pts_3d: np.ndarray, ground_plane: np.ndarray) -> Box3D:
    """Baseline axis-aligned 3D bounding box (yaw = 0)."""
    return _box_from_theta(pts_3d, 0.0, ground_plane)


def evaluate_3d_detections(
    pred_boxes: Sequence[Box3D],
    gt_boxes: Sequence[Box3D],
    iou_thresh_bev: float = 0.50,
    iou_thresh_3d: float = 0.50,
) -> Dict[str, Any]:
    """Evaluate 3D detections against GT via exact Hungarian optimal 1-to-1 matching."""
    n_p = len(pred_boxes)
    n_g = len(gt_boxes)
    if n_p == 0 or n_g == 0:
        return {
            "tp_3d": 0,
            "tp_bev": 0,
            "fp_3d": n_p,
            "fn_3d": n_g,
            "precision_3d": 0.0,
            "recall_3d": 0.0,
            "f1_3d": 0.0,
            "mean_iou_3d": 0.0,
            "mean_iou_bev": 0.0,
            "mean_yaw_err_deg": 90.0,
            "mean_center_err_m": 0.0,
        }

    iou3d_mat = np.zeros((n_p, n_g), dtype=np.float64)
    ioubev_mat = np.zeros((n_p, n_g), dtype=np.float64)
    for i, pb in enumerate(pred_boxes):
        for j, gb in enumerate(gt_boxes):
            iou3d_mat[i, j] = oriented_box_3d_iou(pb, gb)
            ioubev_mat[i, j] = oriented_box_bev_iou(pb, gb)

    row_ind, col_ind = linear_sum_assignment(-iou3d_mat)
    tp_3d = 0
    tp_bev = 0
    matched_3d: List[float] = []
    matched_bev: List[float] = []
    yaw_errs: List[float] = []
    center_errs: List[float] = []
    for r, c in zip(row_ind, col_ind):
        i3 = float(iou3d_mat[r, c])
        ib = float(ioubev_mat[r, c])
        if ib >= 0.15:
            matched_3d.append(i3)
            matched_bev.append(ib)
            yaw_errs.append(heading_error_deg_mod_pi(pred_boxes[r].yaw, gt_boxes[c].yaw))
            center_errs.append(
                math.hypot(pred_boxes[r].cx - gt_boxes[c].cx, pred_boxes[r].cy - gt_boxes[c].cy)
            )
        if i3 >= iou_thresh_3d:
            tp_3d += 1
        if ib >= iou_thresh_bev:
            tp_bev += 1

    prec = tp_3d / max(1, n_p)
    rec = tp_3d / max(1, n_g)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp_3d": int(tp_3d),
        "tp_bev": int(tp_bev),
        "fp_3d": int(n_p - tp_3d),
        "fn_3d": int(n_g - tp_3d),
        "precision_3d": round(prec, 4),
        "recall_3d": round(rec, 4),
        "f1_3d": round(f1, 4),
        "mean_iou_3d": round(float(np.mean(matched_3d)) if matched_3d else 0.0, 4),
        "mean_iou_bev": round(float(np.mean(matched_bev)) if matched_bev else 0.0, 4),
        "mean_yaw_err_deg": round(float(np.mean(yaw_errs)) if yaw_errs else 90.0, 3),
        "mean_center_err_m": round(float(np.mean(center_errs)) if center_errs else 0.0, 4),
    }


def _compute_ap_11pt(
    all_preds: Sequence[Tuple[float, bool]],
    total_gt: int,
) -> float:
    """Compute exact PASCAL/KITTI area-under-PR-curve Average Precision."""
    if total_gt <= 0 or not all_preds:
        return 0.0
    ordered = sorted(all_preds, key=lambda item: item[0], reverse=True)
    tp = np.cumsum([1.0 if hit else 0.0 for _, hit in ordered])
    fp = np.cumsum([0.0 if hit else 1.0 for _, hit in ordered])
    rec = tp / float(total_gt)
    prec = tp / np.maximum(1.0, tp + fp)
    # All-point interpolated AP (KITTI R40 / COCO style)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _build_urban_scene_boxes(
    frame_idx: int,
    road_grade_x: float,
    road_cross_slope_y: float,
    sensor_height_m: float,
) -> List[Box3D]:
    """Generate an 8-object multi-heading urban intersection/arterial scene."""
    t = 0.35 * frame_idx
    specs = [
        # (cx, cy, L, W, H, yaw_deg, label)
        (11.5 + 0.6 * t, -4.8 + 0.25 * t, 4.55, 1.92, 1.55, 28.0 + 3.0 * frame_idx, "vehicle"),
        (16.0 - 0.5 * t, 5.6 - 0.15 * t, 4.85, 2.04, 1.72, -37.0 + 2.0 * frame_idx, "vehicle"),
        (-13.5 + 0.4 * t, 6.4 - 0.2 * t, 5.40, 2.15, 2.25, 48.0 - 2.0 * frame_idx, "vehicle"),
        (-11.2 - 0.3 * t, -6.2 + 0.1 * t, 4.40, 1.86, 1.52, -52.0 + 1.5 * frame_idx, "vehicle"),
        (21.5 + 0.2 * t, -1.6 + 0.3 * t, 4.70, 1.95, 1.60, 62.0 - 3.0 * frame_idx, "vehicle"),
        (8.8, 10.8 - 0.3 * t, 4.30, 1.85, 1.50, -24.0 + 2.5 * frame_idx, "vehicle"),
        (10.0 - 0.15 * t, 1.9 + 0.15 * t, 1.05, 0.72, 1.72, 15.0, "vru"),
        (-8.6 + 0.12 * t, -1.8 - 0.1 * t, 1.15, 0.78, 1.68, -40.0, "vru"),
    ]
    out: List[Box3D] = []
    for cx, cy, length, width, height, yaw_deg, label in specs:
        z_g = road_grade_x * cx + road_cross_slope_y * cy - sensor_height_m
        out.append(
            Box3D(
                cx=float(cx),
                cy=float(cy),
                cz=float(z_g + 0.5 * height),
                length=float(length),
                width=float(width),
                height=float(height),
                yaw=math.radians(yaw_deg),
                label=label,
            )
        )
    return out


def run_lidar_3d_detection_benchmark(
    n_frames: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run multi-frame 3D LiDAR RANSAC + DBSCAN + L-Shape vs PCA vs AABB benchmark."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    road_grade_x = 0.036
    road_cross_slope_y = -0.024
    sensor_height_m = 1.75

    ground_ransac_f1s: List[float] = []
    ground_naive_f1s: List[float] = []
    plane_normal_errs_deg: List[float] = []
    clutter_rejection_rates: List[float] = []

    methods = ("aabb", "pca_obb", "lshape_obb")
    metrics_acc: Dict[str, Dict[str, List[float]]] = {
        m: {"iou3d": [], "ioubev": [], "yaw_err": [], "center_err": [], "f1": []}
        for m in methods
    }
    ap_records: Dict[str, List[Tuple[float, bool]]] = {m: [] for m in methods}
    ap_bev_records: Dict[str, List[Tuple[float, bool]]] = {m: [] for m in methods}
    total_gt = 0
    sample_frame_vis: Dict[str, Any] = {}

    for f_idx in range(n_frames):
        gt_boxes = _build_urban_scene_boxes(f_idx, road_grade_x, road_cross_slope_y, sensor_height_m)
        total_gt += len(gt_boxes)
        scene = simulate_spinning_lidar_scene(
            gt_boxes,
            road_grade_x=road_grade_x,
            road_cross_slope_y=road_cross_slope_y,
            sensor_height_m=sensor_height_m,
            rng=rng,
        )
        pts = scene["points"]
        pt_labels = scene["point_labels"]
        gt_ground = pt_labels == 1
        gt_plane = scene["ground_plane_gt"]

        # 1. Ground segmentation: Sloped RANSAC vs Naive Flat Z-Threshold
        est_plane, pred_ground = ransac_ground_plane(pts, dist_thresh=0.14, n_iters=160, rng=rng)
        naive_ground = pts[:, 2] <= (-sensor_height_m + 0.18)

        def _f1_bool(pred: np.ndarray, truth: np.ndarray) -> float:
            tp = int(np.sum(pred & truth))
            fp = int(np.sum(pred & ~truth))
            fn = int(np.sum(~pred & truth))
            return (2.0 * tp) / max(1, 2 * tp + fp + fn)

        ground_ransac_f1s.append(_f1_bool(pred_ground, gt_ground))
        ground_naive_f1s.append(_f1_bool(naive_ground, gt_ground))
        cos_ang = float(np.clip(np.dot(est_plane[:3], gt_plane[:3]), -1.0, 1.0))
        plane_normal_errs_deg.append(math.degrees(math.acos(cos_ang)))

        # 2. KD-Tree 3D DBSCAN on non-ground points
        non_ground_mask = ~pred_ground
        ng_pts = pts[non_ground_mask]
        ng_true = pt_labels[non_ground_mask]
        cluster_ids = dbscan_3d_kdtree(ng_pts, eps=0.78, min_samples=8)

        clutter_mask = ng_true == -1
        if int(np.sum(clutter_mask)) > 0:
            clutter_rej = float(np.mean(cluster_ids[clutter_mask] == -1))
            clutter_rejection_rates.append(clutter_rej)

        unique_cids = [cid for cid in np.unique(cluster_ids) if cid >= 0]
        preds_by_method: Dict[str, List[Box3D]] = {m: [] for m in methods}
        for cid in unique_cids:
            c_pts = ng_pts[cluster_ids == cid]
            if len(c_pts) < 8:
                continue
            preds_by_method["aabb"].append(fit_aabb_3d(c_pts, est_plane))
            preds_by_method["pca_obb"].append(fit_pca_obb_3d(c_pts, est_plane))
            preds_by_method["lshape_obb"].append(
                fit_lshape_obb_3d(c_pts, est_plane, criterion="closeness")
            )

        # 3. Evaluate all 3 box fitters
        for m in methods:
            ev = evaluate_3d_detections(preds_by_method[m], gt_boxes, iou_thresh_bev=0.5, iou_thresh_3d=0.5)
            metrics_acc[m]["iou3d"].append(ev["mean_iou_3d"])
            metrics_acc[m]["ioubev"].append(ev["mean_iou_bev"])
            metrics_acc[m]["yaw_err"].append(ev["mean_yaw_err_deg"])
            metrics_acc[m]["center_err"].append(ev["mean_center_err_m"])
            metrics_acc[m]["f1"].append(ev["f1_3d"])

            # Per-prediction TP assignment for exact AP@0.5
            used_gt_3d = set()
            used_gt_bev = set()
            for pb in sorted(preds_by_method[m], key=lambda b: b.score, reverse=True):
                best_j3, best_v3 = -1, 0.0
                best_jb, best_vb = -1, 0.0
                for j, gb in enumerate(gt_boxes):
                    if j not in used_gt_3d:
                        v3 = oriented_box_3d_iou(pb, gb)
                        if v3 > best_v3:
                            best_v3, best_j3 = v3, j
                    if j not in used_gt_bev:
                        vb = oriented_box_bev_iou(pb, gb)
                        if vb > best_vb:
                            best_vb, best_jb = vb, j
                hit3 = best_j3 >= 0 and best_v3 >= 0.50
                if hit3:
                    used_gt_3d.add(best_j3)
                ap_records[m].append((pb.score, hit3))
                hitb = best_jb >= 0 and best_vb >= 0.50
                if hitb:
                    used_gt_bev.add(best_jb)
                ap_bev_records[m].append((pb.score, hitb))

        if f_idx == 0:
            # Save lightweight BEV visualization snapshot (subsampled non-ground points + boxes)
            step = max(1, len(ng_pts) // 900)
            sample_frame_vis = {
                "non_ground_xy": np.round(ng_pts[::step, :2], 3).tolist(),
                "non_ground_cluster": cluster_ids[::step].tolist(),
                "gt_boxes": [b.to_dict() for b in gt_boxes],
                "lshape_boxes": [b.to_dict() for b in preds_by_method["lshape_obb"]],
                "pca_boxes": [b.to_dict() for b in preds_by_method["pca_obb"]],
                "aabb_boxes": [b.to_dict() for b in preds_by_method["aabb"]],
            }

    summary: Dict[str, Any] = {}
    for m in methods:
        summary[m] = {
            "mean_iou_3d": round(float(np.mean(metrics_acc[m]["iou3d"])), 4),
            "mean_iou_bev": round(float(np.mean(metrics_acc[m]["ioubev"])), 4),
            "mean_yaw_err_deg": round(float(np.mean(metrics_acc[m]["yaw_err"])), 3),
            "mean_center_err_m": round(float(np.mean(metrics_acc[m]["center_err"])), 4),
            "f1_3d_at_05": round(float(np.mean(metrics_acc[m]["f1"])), 4),
            "ap_3d_at_05": round(_compute_ap_11pt(ap_records[m], total_gt), 4),
            "ap_bev_at_05": round(_compute_ap_11pt(ap_bev_records[m], total_gt), 4),
        }

    pca_yaw = max(1e-6, summary["pca_obb"]["mean_yaw_err_deg"])
    lshape_yaw = summary["lshape_obb"]["mean_yaw_err_deg"]
    yaw_err_reduction_vs_pca_pct = round(100.0 * (pca_yaw - lshape_yaw) / pca_yaw, 2)

    aabb_iou = max(1e-6, summary["aabb"]["mean_iou_3d"])
    lshape_iou = summary["lshape_obb"]["mean_iou_3d"]
    iou3d_gain_vs_aabb_pct = round(100.0 * (lshape_iou - aabb_iou) / aabb_iou, 2)

    return {
        "n_frames": int(n_frames),
        "total_gt_objects": int(total_gt),
        "road_slope": {"grade_x": road_grade_x, "cross_slope_y": road_cross_slope_y},
        "ground_segmentation": {
            "ransac_f1": round(float(np.mean(ground_ransac_f1s)), 4),
            "naive_flat_z_f1": round(float(np.mean(ground_naive_f1s)), 4),
            "ransac_plane_normal_err_deg": round(float(np.mean(plane_normal_errs_deg)), 4),
            "dbscan_clutter_rejection_rate": round(
                float(np.mean(clutter_rejection_rates)) if clutter_rejection_rates else 1.0, 4
            ),
        },
        "methods": summary,
        "improvements": {
            "lshape_yaw_err_reduction_vs_pca_pct": yaw_err_reduction_vs_pca_pct,
            "lshape_iou3d_gain_vs_aabb_pct": iou3d_gain_vs_aabb_pct,
            "ground_f1_gain_vs_naive_flat_z": round(
                float(np.mean(ground_ransac_f1s) - np.mean(ground_naive_f1s)), 4
            ),
        },
        "sample_frame_bev": sample_frame_vis,
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "Box3D",
    "convex_polygon_intersection_area",
    "oriented_box_bev_iou",
    "oriented_box_3d_iou",
    "heading_error_deg_mod_pi",
    "simulate_spinning_lidar_scene",
    "ransac_ground_plane",
    "dbscan_3d_kdtree",
    "fit_lshape_obb_3d",
    "fit_pca_obb_3d",
    "fit_aabb_3d",
    "evaluate_3d_detections",
    "run_lidar_3d_detection_benchmark",
]
