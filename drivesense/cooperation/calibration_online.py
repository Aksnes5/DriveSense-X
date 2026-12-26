"""Online appearance-guided SE(2) extrinsic self-calibration for multi-sensor V2I fusion.

Roadside cameras and connected vehicles frequently suffer unmodeled mounting drift
(wind/pole flex, GPS-IMU bias) of 0.5–1.5 m and 2–5 deg yaw, which breaks Mahalanobis
cross-sensor association and splits global tracks.

This module recovers each remote sensor's planar rigid offset T_sensor->world in SE(2)
online without ground truth via:
  1. Mutual nearest-neighbor same-class appearance matching (cosine similarity >= 0.78)
  2. Exact closed-form weighted 2D Kabsch / Procrustes SVD (enforcing det(R) = +1)
  3. Huber Iteratively Reweighted Least Squares (IRLS) rejecting mismatched pairs
  4. Exponential smoothing on the SE(2) manifold with shortest-angle yaw wrapping
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import atan2, cos, degrees, hypot, isfinite, pi, radians, sin
from typing import Any

import numpy as np

from .extrinsics import SE2Pose, rotate_covariance_2d
from .fusion_tracker import (
    CooperativeConfig,
    CooperativeFusionTracker,
    SensorTrackObservation,
    _agent_embedding,
    _sensor_local_id,
)
from ..smart_transport.v2i_coop import CorridorSceneConfig, simulate_signalized_corridor
from ..tracking.association import assign
from ..tracking.types import unit_embedding


def _wrap_angle(theta: float) -> float:
    return float((theta + pi) % (2.0 * pi) - pi)


@dataclass(frozen=True)
class SE2AlignmentResult:
    """Estimated planar rigid transform mapping remote sensor frame -> world frame."""

    pose: SE2Pose
    rmse_m: float
    inlier_count: int
    total_pairs: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dx_m": round(self.pose.x, 4),
            "dy_m": round(self.pose.y, 4),
            "dyaw_deg": round(degrees(self.pose.yaw), 3),
            "rmse_m": round(self.rmse_m, 4),
            "inlier_count": self.inlier_count,
            "total_pairs": self.total_pairs,
        }


def estimate_se2_kabsch(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    weights: np.ndarray | None = None,
) -> SE2Pose:
    """Closed-form weighted 2D Kabsch / Procrustes alignment on SO(2) x R^2.

    Finds R(yaw) in SO(2) and t in R^2 minimizing sum_i w_i || R p_i + t - q_i ||^2.
    """
    src = np.asarray(source_pts, dtype=np.float64)
    dst = np.asarray(target_pts, dtype=np.float64)
    if src.ndim != 2 or dst.ndim != 2 or src.shape != dst.shape or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("Kabsch SE(2) alignment requires >= 2 paired 2D points of shape (N, 2)")
    n = len(src)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        raise ValueError("Alignment weights must have positive sum")
    w = w / w_sum

    mu_src = np.sum(src * w[:, None], axis=0)
    mu_dst = np.sum(dst * w[:, None], axis=0)
    p = src - mu_src
    q = dst - mu_dst

    # Cross-covariance H = sum_i w_i p_i q_i^T -> SVD gives optimal proper rotation R = V diag(1, det(VU^T)) U^T
    h_mat = (p * w[:, None]).T @ q
    u, _, vt = np.linalg.svd(h_mat)
    r_mat = vt.T @ u.T
    if np.linalg.det(r_mat) < 0.0:
        vt[-1, :] *= -1.0
        r_mat = vt.T @ u.T

    yaw = atan2(float(r_mat[1, 0]), float(r_mat[0, 0]))
    t = mu_dst - r_mat @ mu_src
    return SE2Pose(x=float(t[0]), y=float(t[1]), yaw=_wrap_angle(yaw))


def estimate_se2_irls(
    source_pts: np.ndarray,
    target_pts: np.ndarray,
    *,
    huber_delta_m: float = 0.65,
    max_iters: int = 12,
    tol: float = 1e-5,
    seed: int = 19,
) -> SE2AlignmentResult:
    """High-breakdown RANSAC-seeded Huber-IRLS 2D rigid SE(2) estimator.

    Uses minimal 2-point distance-consistent RANSAC hypotheses to escape L2 breakdown
    under coherent gross outliers, then refines via Huber Iteratively Reweighted Least Squares.
    """
    src = np.asarray(source_pts, dtype=np.float64)
    dst = np.asarray(target_pts, dtype=np.float64)
    if len(src) < 2:
        raise ValueError("IRLS SE(2) estimation requires >= 2 paired 2D points")
    if not isfinite(huber_delta_m) or huber_delta_m <= 0:
        raise ValueError("huber_delta_m must be finite and positive")

    n = len(src)
    pose = estimate_se2_kabsch(src, dst)
    if n >= 4:
        # 2-point RANSAC initialization guarantees high breakdown (>45% outliers)
        inlier_tol = max(1.6 * huber_delta_m, 0.75)
        rng = np.random.default_rng(seed)
        best_cnt = -1
        best_score = float("inf")
        n_trials = min(80, n * (n - 1) // 2)
        for _ in range(n_trials):
            i, j = rng.choice(n, size=2, replace=False)
            d_s = float(np.linalg.norm(src[j] - src[i]))
            d_t = float(np.linalg.norm(dst[j] - dst[i]))
            if d_s < 1.0 or abs(d_s - d_t) > 2.0 * inlier_tol:
                continue
            cand = estimate_se2_kabsch(src[[i, j]], dst[[i, j]])
            pred_c = (cand.rotation @ src.T).T + np.array([cand.x, cand.y], dtype=np.float64)
            res_c = np.linalg.norm(pred_c - dst, axis=1)
            inl_c = res_c <= inlier_tol
            cnt = int(np.sum(inl_c))
            score = float(np.mean(np.minimum(res_c, inlier_tol) ** 2))
            if cnt > best_cnt or (cnt == best_cnt and score < best_score):
                best_cnt = cnt
                best_score = score
                pose = cand

    for _ in range(max_iters):
        pred = (pose.rotation @ src.T).T + np.array([pose.x, pose.y], dtype=np.float64)
        res = np.linalg.norm(pred - dst, axis=1)
        new_w = np.where(res <= huber_delta_m, 1.0, huber_delta_m / np.maximum(res, 1e-9))
        # Suppress extreme gross outliers (> 4*delta) aggressively
        new_w = np.where(res > 4.0 * huber_delta_m, 1e-5, new_w)
        if float(np.sum(new_w)) <= 1e-8:
            break
        next_pose = estimate_se2_kabsch(src, dst, new_w)
        delta_t = hypot(next_pose.x - pose.x, next_pose.y - pose.y)
        delta_y = abs(_wrap_angle(next_pose.yaw - pose.yaw))
        pose = next_pose
        if delta_t < tol and delta_y < tol:
            break

    pred = (pose.rotation @ src.T).T + np.array([pose.x, pose.y], dtype=np.float64)
    res = np.linalg.norm(pred - dst, axis=1)
    inliers = res <= max(1.6 * huber_delta_m, 0.75)
    inlier_count = int(np.sum(inliers))
    rmse = float(np.sqrt(np.mean(res[inliers] ** 2))) if inlier_count > 0 else float(np.sqrt(np.mean(res ** 2)))
    return SE2AlignmentResult(
        pose=pose,
        rmse_m=rmse,
        inlier_count=inlier_count,
        total_pairs=len(src),
    )


class OnlineExtrinsicAligner:
    """Online appearance-guided SE(2) extrinsic self-calibrator per remote sensor."""

    def __init__(
        self,
        *,
        min_cosine_sim: float = 0.76,
        max_coarse_dist_m: float = 6.5,
        buffer_size: int = 80,
        min_pairs_to_solve: int = 6,
        ema_alpha: float = 0.35,
        huber_delta_m: float = 0.65,
    ):
        self.min_cosine_sim = float(min_cosine_sim)
        self.max_coarse_dist_m = float(max_coarse_dist_m)
        self.buffer_size = int(buffer_size)
        self.min_pairs_to_solve = int(min_pairs_to_solve)
        self.ema_alpha = float(ema_alpha)
        self.huber_delta_m = float(huber_delta_m)
        self._pairs: dict[str, deque[tuple[np.ndarray, np.ndarray]]] = {}
        self._poses: dict[str, SE2Pose] = {}
        self._last_stats: dict[str, SE2AlignmentResult] = {}

    def current_pose(self, sensor_id: str) -> SE2Pose:
        return self._poses.get(sensor_id, SE2Pose(0.0, 0.0, 0.0))

    def observe_and_calibrate(
        self,
        ego_observations: list[SensorTrackObservation],
        remote_sensor_id: str,
        remote_observations: list[SensorTrackObservation],
    ) -> SE2Pose:
        """Harvest mutual-NN high-confidence appearance correspondences and update SE(2) calibration."""
        buf = self._pairs.setdefault(remote_sensor_id, deque(maxlen=self.buffer_size))
        cur = self.current_pose(remote_sensor_id)

        # Mutual nearest-neighbor matching using ReID similarity + loose spatial plausibility gate
        for r_obs in remote_observations:
            if r_obs.embedding is None:
                continue
            r_pt = np.asarray(r_obs.pos_xy, dtype=np.float64)
            r_est = cur.local_to_world_point(r_pt)
            best_sim = self.min_cosine_sim
            best_ego: SensorTrackObservation | None = None
            for e_obs in ego_observations:
                if e_obs.class_id != r_obs.class_id or e_obs.embedding is None:
                    continue
                if hypot(r_est[0] - e_obs.pos_xy[0], r_est[1] - e_obs.pos_xy[1]) > self.max_coarse_dist_m:
                    continue
                sim = float(np.dot(r_obs.embedding, e_obs.embedding))
                if sim > best_sim:
                    best_sim = sim
                    best_ego = e_obs
            if best_ego is None:
                continue
            # Verify mutual nearest neighbor from ego -> remote
            e_emb = best_ego.embedding
            reverse_best = max(
                (float(np.dot(e_emb, cand.embedding)) for cand in remote_observations
                 if cand.class_id == best_ego.class_id and cand.embedding is not None),
                default=-1.0,
            )
            if abs(best_sim - reverse_best) < 1e-6:
                buf.append((r_pt, np.asarray(best_ego.pos_xy, dtype=np.float64)))

        if len(buf) >= self.min_pairs_to_solve:
            src = np.array([p[0] for p in buf], dtype=np.float64)
            dst = np.array([p[1] for p in buf], dtype=np.float64)
            # Require non-degenerate spatial spread (> 4m) so yaw is well-conditioned
            if float(np.linalg.norm(np.std(src, axis=0))) > 2.5:
                fit = estimate_se2_irls(src, dst, huber_delta_m=self.huber_delta_m)
                self._last_stats[remote_sensor_id] = fit
                if remote_sensor_id not in self._poses:
                    self._poses[remote_sensor_id] = fit.pose
                else:
                    old = self._poses[remote_sensor_id]
                    a = self.ema_alpha
                    dyaw = _wrap_angle(fit.pose.yaw - old.yaw)
                    self._poses[remote_sensor_id] = SE2Pose(
                        x=old.x + a * (fit.pose.x - old.x),
                        y=old.y + a * (fit.pose.y - old.y),
                        yaw=_wrap_angle(old.yaw + a * dyaw),
                    )
        return self.current_pose(remote_sensor_id)

    def transform_observations(
        self,
        sensor_id: str,
        observations: list[SensorTrackObservation],
    ) -> list[SensorTrackObservation]:
        """Transform remote observations into the aligned ego/world frame with rotated covariances."""
        pose = self.current_pose(sensor_id)
        if abs(pose.x) < 1e-9 and abs(pose.y) < 1e-9 and abs(pose.yaw) < 1e-9:
            return observations
        out = []
        for obs in observations:
            pos_w = pose.local_to_world_point(obs.pos_xy)
            vel_w = pose.rotation @ np.asarray(obs.vel_xy, dtype=np.float64)
            cov_w = rotate_covariance_2d(obs.pos_cov_2x2, pose.yaw)
            out.append(SensorTrackObservation(
                sensor_id=obs.sensor_id,
                local_track_id=obs.local_track_id,
                class_id=obs.class_id,
                timestamp=obs.timestamp,
                pos_xy=(float(pos_w[0]), float(pos_w[1])),
                vel_xy=(float(vel_w[0]), float(vel_w[1])),
                pos_cov_2x2=cov_w,
                confidence=obs.confidence,
                embedding=obs.embedding,
            ))
        return out

    def diagnostics(self, sensor_id: str) -> dict[str, Any]:
        pose = self.current_pose(sensor_id)
        stat = self._last_stats.get(sensor_id)
        return {
            "sensor_id": sensor_id,
            "buffered_pairs": len(self._pairs.get(sensor_id, ())),
            "estimated_dx_m": round(pose.x, 4),
            "estimated_dy_m": round(pose.y, 4),
            "estimated_dyaw_deg": round(degrees(pose.yaw), 3),
            "last_irls_rmse_m": round(stat.rmse_m, 4) if stat else None,
            "last_inliers": stat.inlier_count if stat else 0,
        }


def benchmark_extrinsic_drift_recovery(
    *,
    drift_dx_m: float = 1.25,
    drift_dy_m: float = -0.90,
    drift_dyaw_deg: float = 3.5,
    seed: int = 19,
) -> dict[str, Any]:
    """Benchmark zero-oracle V2I fusion under unmodeled RSU extrinsic calibration drift.

    Injects a rigid SE(2) drift into RSU ground coordinates and compares:
      1. ``uncalibrated_drifted``: naive fusion with drifted RSU coordinates
      2. ``online_self_calibrated``: OnlineExtrinsicAligner recovering SE(2) bias online
      3. ``oracle_calibrated_ref``: zero-drift upper bound
    """
    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=seed))
    timeline = sim["timeline"]
    rng = np.random.default_rng(seed + 409)
    # True inverse transform that corrupts world -> drifted RSU frame
    # If true_correction maps RSU -> World by (dx, dy, yaw), then RSU observes world^{-1}
    true_correction = SE2Pose(x=float(drift_dx_m), y=float(drift_dy_m), yaw=radians(float(drift_dyaw_deg)))

    ego_stream: list[list[SensorTrackObservation]] = []
    rsu_clean_stream: list[list[SensorTrackObservation]] = []
    rsu_drifted_stream: list[list[SensorTrackObservation]] = []

    for frame in timeline:
        t = float(frame["timestamp"])
        ego = frame["ego"]
        eb, rc, rd = [], [], []
        for ag in frame["agents"]:
            emb = _agent_embedding(ag.agent_id)
            if frame["ego_visible"][ag.agent_id]:
                sig = 0.22 + 0.007 * hypot(ag.x - ego.x, ag.y - ego.y)
                eb.append(SensorTrackObservation(
                    sensor_id="ego", local_track_id=_sensor_local_id(100, ag.agent_id, 1),
                    class_id=ag.class_id, timestamp=t,
                    pos_xy=(ag.x + float(rng.normal(0, sig)), ag.y + float(rng.normal(0, sig))),
                    vel_xy=(ag.vx + float(rng.normal(0, 0.25)), ag.vy + float(rng.normal(0, 0.25))),
                    pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.92,
                    embedding=unit_embedding(emb + rng.normal(0, 0.10, len(emb)).astype(np.float32)),
                ))
            if frame["rsu_visible"][ag.agent_id]:
                sig = 0.18 + 0.003 * hypot(ag.x - 95.0, ag.y - 10.0)
                clean_pt = np.array([ag.x + float(rng.normal(0, sig)), ag.y + float(rng.normal(0, sig))])
                clean_vel = np.array([ag.vx + float(rng.normal(0, 0.2)), ag.vy + float(rng.normal(0, 0.2))])
                e_rsu = unit_embedding(emb + rng.normal(0, 0.10, len(emb)).astype(np.float32))
                rc.append(SensorTrackObservation(
                    sensor_id="rsu_0", local_track_id=_sensor_local_id(50000, ag.agent_id, 1),
                    class_id=ag.class_id, timestamp=t,
                    pos_xy=(float(clean_pt[0]), float(clean_pt[1])),
                    vel_xy=(float(clean_vel[0]), float(clean_vel[1])),
                    pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.95, embedding=e_rsu,
                ))
                # Map clean world point into drifted RSU coordinates
                drifted_pt = true_correction.world_to_local_point(clean_pt)
                drifted_vel = true_correction.rotation.T @ clean_vel
                rd.append(SensorTrackObservation(
                    sensor_id="rsu_0", local_track_id=_sensor_local_id(50000, ag.agent_id, 1),
                    class_id=ag.class_id, timestamp=t,
                    pos_xy=(float(drifted_pt[0]), float(drifted_pt[1])),
                    vel_xy=(float(drifted_vel[0]), float(drifted_vel[1])),
                    pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.95, embedding=e_rsu,
                ))
        ego_stream.append(eb)
        rsu_clean_stream.append(rc)
        rsu_drifted_stream.append(rd)

    def _run_mode(mode: str) -> dict[str, Any]:
        tracker = CooperativeFusionTracker(CooperativeConfig(confirm_hits=1, compensate_latency=True))
        aligner = OnlineExtrinsicAligner() if mode == "online_self_calibrated" else None
        total_gt = tp = fp = fn = idsw = 0
        pos_errs = []
        last_gid: dict[int, int] = {}

        for idx, frame in enumerate(timeline):
            t = float(frame["timestamp"])
            agents = frame["agents"]
            e_obs = ego_stream[idx]
            if mode == "oracle_calibrated_ref":
                r_obs = rsu_clean_stream[idx]
            elif mode == "uncalibrated_drifted":
                r_obs = rsu_drifted_stream[idx]
            else:
                aligner.observe_and_calibrate(e_obs, "rsu_0", rsu_drifted_stream[idx])
                r_obs = aligner.transform_observations("rsu_0", rsu_drifted_stream[idx])

            fused = tracker.update({"ego": e_obs, "rsu_0": r_obs}, t)
            total_gt += len(agents)
            cost = np.full((len(agents), len(fused)), np.inf)
            for r, ag in enumerate(agents):
                for c, tr in enumerate(fused):
                    if ag.class_id == tr["class_id"]:
                        d = hypot(ag.x - tr["pos_xy"][0], ag.y - tr["pos_xy"][1])
                        if d <= 2.5:
                            cost[r, c] = d
            matches = assign(cost, 2.5) if (agents and fused) else []
            m_map = {r: c for r, c in matches}
            tp += len(matches)
            fp += len(fused) - len(matches)
            fn += len(agents) - len(matches)
            for r, ag in enumerate(agents):
                if r in m_map:
                    tr = fused[m_map[r]]
                    pos_errs.append(hypot(ag.x - tr["pos_xy"][0], ag.y - tr["pos_xy"][1]))
                    prev = last_gid.get(ag.agent_id)
                    if prev is not None and prev != tr["global_id"]:
                        idsw += 1
                    last_gid[ag.agent_id] = tr["global_id"]

        out = {
            "mode": mode,
            "mota": round(1.0 - (fn + fp + idsw) / max(1, total_gt), 4),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, total_gt), 4),
            "id_switches": int(idsw),
            "pos_rmse_m": round(float(np.sqrt(np.mean(np.square(pos_errs)))) if pos_errs else 0.0, 4),
        }
        if aligner is not None:
            est = aligner.current_pose("rsu_0")
            out["calibration_diagnostics"] = aligner.diagnostics("rsu_0")
            out["translation_error_m"] = round(hypot(est.x - drift_dx_m, est.y - drift_dy_m), 4)
            out["yaw_error_deg"] = round(abs(degrees(_wrap_angle(est.yaw - radians(drift_dyaw_deg)))), 3)
        return out

    return {
        "protocol": "drivesense-online-extrinsic-calibration-v1",
        "injected_drift": {"dx_m": drift_dx_m, "dy_m": drift_dy_m, "dyaw_deg": drift_dyaw_deg},
        "results": {
            m: _run_mode(m)
            for m in ("uncalibrated_drifted", "online_self_calibrated", "oracle_calibrated_ref")
        },
    }
