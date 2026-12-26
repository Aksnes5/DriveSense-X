"""Coordinate transforms, Hartley-normalized DLT homography, and covariance propagation.

Bridges image-plane pixel observations, ego-vehicle body coordinates, and fixed world
road coordinates with exact first-order Jacobian covariance propagation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import cos, isfinite, sin
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class SE2Pose:
    """Planar rigid pose (x_m, y_m, yaw_rad) of a vehicle or roadside sensor in world frame."""

    x: float
    y: float
    yaw: float = 0.0

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.x, self.y, self.yaw)):
            raise ValueError("SE2Pose coordinates and yaw must be finite")

    @property
    def rotation(self) -> np.ndarray:
        c, s = cos(self.yaw), sin(self.yaw)
        return np.array([[c, -s], [s, c]], dtype=np.float64)

    def local_to_world_point(self, point_xy: Iterable[float]) -> np.ndarray:
        p = np.asarray(list(point_xy), dtype=np.float64)
        if p.shape != (2,):
            raise ValueError("Expected a 2D point")
        return self.rotation @ p + np.array([self.x, self.y], dtype=np.float64)

    def world_to_local_point(self, point_xy: Iterable[float]) -> np.ndarray:
        p = np.asarray(list(point_xy), dtype=np.float64)
        if p.shape != (2,):
            raise ValueError("Expected a 2D point")
        return self.rotation.T @ (p - np.array([self.x, self.y], dtype=np.float64))

    def local_to_world_velocity(self, vel_xy: Iterable[float], ego_world_vel: Iterable[float] = (0.0, 0.0)) -> np.ndarray:
        v = np.asarray(list(vel_xy), dtype=np.float64)
        ev = np.asarray(list(ego_world_vel), dtype=np.float64)
        return self.rotation @ v + ev

    def local_to_world_covariance(self, cov_2x2: np.ndarray) -> np.ndarray:
        return rotate_covariance_2d(cov_2x2, self.yaw)


@dataclass(frozen=True)
class HomographyFitResult:
    """Calibrated 3x3 image-to-ground homography and reprojection quality diagnostics."""

    matrix: np.ndarray
    reprojection_rmse_m: float
    max_error_m: float
    num_correspondences: int
    inlier_count: int | None = None
    inlier_ratio: float | None = None
    inlier_mask: tuple[bool, ...] | None = None


def rotate_covariance_2d(cov_2x2: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Rotate a 2x2 symmetric positive-definite covariance matrix by yaw_rad."""
    cov = np.asarray(cov_2x2, dtype=np.float64)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        raise ValueError("Covariance must be a finite (2, 2) matrix")
    c, s = cos(yaw_rad), sin(yaw_rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    out = rot @ cov @ rot.T
    return 0.5 * (out + out.T)


def _hartley_normalization(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute Hartley isotropic similarity transform normalizing mean->0 and mean dist->sqrt(2)."""
    centroid = np.mean(points, axis=0)
    shifted = points - centroid
    mean_dist = float(np.mean(np.linalg.norm(shifted, axis=1)))
    scale = (np.sqrt(2.0) / mean_dist) if mean_dist > 1e-9 else 1.0
    t_mat = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    hom = np.column_stack((points, np.ones(len(points), dtype=np.float64)))
    normed = (t_mat @ hom.T).T
    return normed[:, :2], t_mat


def fit_homography_dlt(
    image_points_uv: np.ndarray,
    ground_points_xy: np.ndarray,
) -> HomographyFitResult:
    """Fit a projective homography H: (u, v, 1) -> (x_m, y_m, 1) via Hartley-normalized DLT.

    Requires at least 4 non-collinear correspondences (e.g., lane markings, crosswalk corners).
    """
    src = np.asarray(image_points_uv, dtype=np.float64)
    dst = np.asarray(ground_points_xy, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("DLT homography requires >= 4 paired 2D correspondences of shape (N, 2)")
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        raise ValueError("Homography correspondences must be finite")

    src_n, t_src = _hartley_normalization(src)
    dst_n, t_dst = _hartley_normalization(dst)

    rows = []
    for (u, v), (x, y) in zip(src_n, dst_n):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    a_mat = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(a_mat)
    h_norm = vt[-1].reshape(3, 3)
    h_mat = np.linalg.inv(t_dst) @ h_norm @ t_src
    if abs(h_mat[2, 2]) > 1e-12:
        h_mat = h_mat / h_mat[2, 2]

    # Measure metric reprojection error on ground plane
    hom_src = np.column_stack((src, np.ones(len(src), dtype=np.float64)))
    proj = (h_mat @ hom_src.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-9):
        raise ValueError("Degenerate homography configuration (points mapped to infinity)")
    pred_xy = proj[:, :2] / proj[:, 2:3]
    errors = np.linalg.norm(pred_xy - dst, axis=1)
    return HomographyFitResult(
        matrix=h_mat,
        reprojection_rmse_m=float(np.sqrt(np.mean(errors ** 2))),
        max_error_m=float(np.max(errors)),
        num_correspondences=len(src),
    )


def project_image_to_ground_cov(
    homography: np.ndarray,
    u: float,
    v: float,
    pixel_cov_2x2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project pixel mean (u, v) and 2x2 pixel covariance to ground (x, y) via exact Jacobian.

    Captures the true physical anisotropy of monocular cameras: longitudinal depth variance
    grows quadratically with range while lateral variance stays tight.
    """
    h = np.asarray(homography, dtype=np.float64)
    p_cov = np.asarray(pixel_cov_2x2, dtype=np.float64)
    if h.shape != (3, 3) or p_cov.shape != (2, 2):
        raise ValueError("Expected (3, 3) homography and (2, 2) pixel covariance")
    vec = h @ np.array([float(u), float(v), 1.0], dtype=np.float64)
    w = float(vec[2])
    if abs(w) < 1e-9:
        raise ValueError("Pixel maps onto camera horizon (w == 0)")
    x = float(vec[0] / w)
    y = float(vec[1] / w)

    # Exact partial derivatives d(x, y) / d(u, v) for projective quotient
    j = np.array([
        [(h[0, 0] - x * h[2, 0]) / w, (h[0, 1] - x * h[2, 1]) / w],
        [(h[1, 0] - y * h[2, 0]) / w, (h[1, 1] - y * h[2, 1]) / w],
    ], dtype=np.float64)
    g_cov = j @ p_cov @ j.T
    g_cov = 0.5 * (g_cov + g_cov.T) + np.eye(2) * 1e-6
    return np.array([x, y], dtype=np.float64), g_cov


class EgoOdometryTrack:
    """Timestamped ego-vehicle SE(2) trajectory with linear pose interpolation."""

    def __init__(self, samples: Iterable[tuple[float, SE2Pose]] = ()):
        self._samples: list[tuple[float, SE2Pose]] = sorted(
            ((float(t), pose) for t, pose in samples), key=lambda item: item[0],
        )

    def append(self, timestamp: float, pose: SE2Pose) -> None:
        ts = float(timestamp)
        if self._samples and ts <= self._samples[-1][0]:
            raise ValueError("Ego odometry timestamps must be strictly increasing")
        self._samples.append((ts, pose))

    def pose_at(self, timestamp: float) -> SE2Pose:
        if not self._samples:
            return SE2Pose(0.0, 0.0, 0.0)
        ts = float(timestamp)
        if ts <= self._samples[0][0]:
            return self._samples[0][1]
        if ts >= self._samples[-1][0]:
            return self._samples[-1][1]
        # Binary search bracketing timestamps
        lo, hi = 0, len(self._samples) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self._samples[mid][0] <= ts:
                lo = mid
            else:
                hi = mid
        t0, p0 = self._samples[lo]
        t1, p1 = self._samples[hi]
        alpha = (ts - t0) / max(t1 - t0, 1e-9)
        # Shortest angular interpolation for yaw
        dyaw = (p1.yaw - p0.yaw + np.pi) % (2.0 * np.pi) - np.pi
        return SE2Pose(
            x=p0.x + alpha * (p1.x - p0.x),
            y=p0.y + alpha * (p1.y - p0.y),
            yaw=p0.yaw + alpha * dyaw,
        )


def _reprojection_errors(h_mat: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    hom_src = np.column_stack((src, np.ones(len(src), dtype=np.float64)))
    proj = (h_mat @ hom_src.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-9):
        return None
    pred_xy = proj[:, :2] / proj[:, 2:3]
    return np.linalg.norm(pred_xy - dst, axis=1)


def fit_homography_ransac(
    image_points_uv: np.ndarray,
    ground_points_xy: np.ndarray,
    *,
    inlier_threshold_m: float = 0.35,
    max_trials: int = 300,
    seed: int = 19,
) -> HomographyFitResult:
    """Robustly estimate image-to-ground homography via RANSAC + Hartley-DLT inlier refinement."""
    src = np.asarray(image_points_uv, dtype=np.float64)
    dst = np.asarray(ground_points_xy, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or len(src) < 4:
        raise ValueError("RANSAC homography requires >= 4 paired 2D correspondences")
    if inlier_threshold_m <= 0 or not isfinite(inlier_threshold_m):
        raise ValueError("inlier_threshold_m must be finite and positive")

    n = len(src)
    if n == 4:
        res = fit_homography_dlt(src, dst)
        return HomographyFitResult(
            matrix=res.matrix,
            reprojection_rmse_m=res.reprojection_rmse_m,
            max_error_m=res.max_error_m,
            num_correspondences=n,
            inlier_count=n,
            inlier_ratio=1.0,
            inlier_mask=(True, True, True, True),
        )

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_rmse = float("inf")

    for _ in range(max_trials):
        idx = rng.choice(n, size=4, replace=False)
        try:
            cand = fit_homography_dlt(src[idx], dst[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errs = _reprojection_errors(cand.matrix, src, dst)
        if errs is None:
            continue
        inliers = errs <= inlier_threshold_m
        cnt = int(np.sum(inliers))
        if cnt < 4:
            continue
        rmse = float(np.sqrt(np.mean(errs[inliers] ** 2)))
        if cnt > best_count or (cnt == best_count and rmse < best_rmse):
            best_count = cnt
            best_rmse = rmse
            best_inliers = inliers
            if cnt == n and rmse < 1e-6:
                break

    if best_count < 4:
        # Graceful fallback to full DLT if threshold was too tight for all random 4-tuples
        res = fit_homography_dlt(src, dst)
        errs = _reprojection_errors(res.matrix, src, dst)
        mask = tuple(bool(e <= inlier_threshold_m) for e in errs) if errs is not None else tuple([False] * n)
        return HomographyFitResult(
            matrix=res.matrix,
            reprojection_rmse_m=res.reprojection_rmse_m,
            max_error_m=res.max_error_m,
            num_correspondences=n,
            inlier_count=sum(mask),
            inlier_ratio=sum(mask) / n,
            inlier_mask=mask,
        )

    refined = fit_homography_dlt(src[best_inliers], dst[best_inliers])
    errs_all = _reprojection_errors(refined.matrix, src, dst)
    if errs_all is not None:
        inlier_errs = errs_all[best_inliers]
        inlier_rmse = float(np.sqrt(np.mean(inlier_errs ** 2)))
        inlier_max = float(np.max(inlier_errs))
    else:
        inlier_rmse = refined.reprojection_rmse_m
        inlier_max = refined.max_error_m

    return HomographyFitResult(
        matrix=refined.matrix,
        reprojection_rmse_m=inlier_rmse,
        max_error_m=inlier_max,
        num_correspondences=n,
        inlier_count=int(np.sum(best_inliers)),
        inlier_ratio=float(np.sum(best_inliers)) / n,
        inlier_mask=tuple(bool(v) for v in best_inliers),
    )


class HomographyGroundProjector:
    """Metric road-plane projector using a calibrated 3x3 image-to-ground homography.

    Drop-in replacement for pinhole ``BirdEyeProjector`` in road-intelligence analytics,
    providing both footpoint projection and exact first-order covariance propagation.
    """

    def __init__(
        self,
        matrix: np.ndarray,
        *,
        camera_id: str = "roadside_cam",
        reprojection_rmse_m: float | None = None,
        inlier_ratio: float | None = None,
        min_x_m: float = -5.0,
        max_x_m: float = 150.0,
        max_abs_y_m: float = 40.0,
    ):
        h = np.asarray(matrix, dtype=np.float64)
        if h.shape != (3, 3) or not np.isfinite(h).all():
            raise ValueError("Homography matrix must be a finite (3, 3) array")
        self.matrix = h
        self.camera_id = str(camera_id)
        self.reprojection_rmse_m = reprojection_rmse_m
        self.inlier_ratio = inlier_ratio
        self.min_x_m = float(min_x_m)
        self.max_x_m = float(max_x_m)
        self.max_abs_y_m = float(max_abs_y_m)

    def project_bbox_footpoint(self, bbox_xyxy: Iterable[float]) -> tuple[float, float] | None:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        u = 0.5 * (x1 + x2)
        v = y2
        vec = self.matrix @ np.array([u, v, 1.0], dtype=np.float64)
        w = float(vec[2])
        if abs(w) < 1e-6:
            return None
        x_m = float(vec[0] / w)
        y_m = float(vec[1] / w)
        if not (isfinite(x_m) and isfinite(y_m)):
            return None
        if not (self.min_x_m <= x_m <= self.max_x_m and abs(y_m) <= self.max_abs_y_m):
            return None
        return (x_m, y_m)

    def project_bbox_with_covariance(
        self,
        bbox_xyxy: Iterable[float],
        pixel_std_uv: tuple[float, float] = (2.5, 3.5),
    ) -> tuple[np.ndarray, np.ndarray] | None:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        u = 0.5 * (x1 + x2)
        v = y2
        p_cov = np.diag([float(pixel_std_uv[0]) ** 2, float(pixel_std_uv[1]) ** 2])
        try:
            pos, cov = project_image_to_ground_cov(self.matrix, u, v, p_cov)
        except ValueError:
            return None
        if not (self.min_x_m <= pos[0] <= self.max_x_m and abs(pos[1]) <= self.max_abs_y_m):
            return None
        return pos, cov

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": "drivesense-homography-calibration-v1",
            "camera_id": self.camera_id,
            "matrix": [[float(v) for v in row] for row in self.matrix],
            "reprojection_rmse_m": self.reprojection_rmse_m,
            "inlier_ratio": self.inlier_ratio,
            "bounds": {
                "min_x_m": self.min_x_m,
                "max_x_m": self.max_x_m,
                "max_abs_y_m": self.max_abs_y_m,
            },
        }

    def save(self, path: Path) -> Path:
        out = Path(path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path) -> "HomographyGroundProjector":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("protocol") != "drivesense-homography-calibration-v1":
            raise ValueError(f"Unsupported homography calibration protocol in {path}")
        bounds = data.get("bounds") or {}
        return cls(
            np.asarray(data["matrix"], dtype=np.float64),
            camera_id=str(data.get("camera_id", "roadside_cam")),
            reprojection_rmse_m=data.get("reprojection_rmse_m"),
            inlier_ratio=data.get("inlier_ratio"),
            min_x_m=float(bounds.get("min_x_m", -5.0)),
            max_x_m=float(bounds.get("max_x_m", 150.0)),
            max_abs_y_m=float(bounds.get("max_abs_y_m", 40.0)),
        )
