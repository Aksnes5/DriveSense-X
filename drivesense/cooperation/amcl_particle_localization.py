"""Adaptive Monte Carlo Localization (AMCL) with KLD-Sampling & Kidnapped-Robot Recovery.

Implements a textbook pure-CS Probabilistic Robotics localization stack (Thrun, Burgard & Fox):
1. 2D urban corridor occupancy grid map with asymmetric buildings, alcoves, side-streets,
   and roadside pillars, plus exact Euclidean Distance Transform (EDT) likelihood field.
2. Vectorized 2D LiDAR range-beam ray-caster with Gaussian range noise and random outlier drops,
   scored via the Likelihood Field Range Finder sensor model.
3. Four localization baselines evaluated across multi-seed runs and a kidnapped-robot fault:
   - Dead-Reckoning Odometry (unbounded drift baseline)
   - Fixed-N Multinomial SIR Particle Filter
   - Fixed-N Low-Variance Systematic SIR Particle Filter
   - KLD-Adaptive Augmented AMCL (Wilson-Hilferty dynamic particle count + w_fast/w_slow
     kidnapped-robot global particle injection)

Zero external robotics dependencies (pure NumPy + SciPy EDT).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt


def _wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


def kld_sample_bound(
    num_bins_k: int,
    *,
    epsilon: float = 0.04,
    z_quantile: float = 2.3263,
    min_particles: int = 64,
    max_particles: int = 800,
) -> int:
    """Fox (NIPS 2001) Wilson-Hilferty KLD-Sampling particle count bound.

    Computes the minimum number of samples needed so the KL divergence between the
    true posterior and the MLE discrete histogram over ``k`` occupied bins is <= epsilon
    with probability 1 - delta (z_quantile = Phi^{-1}(1 - delta), e.g. 2.3263 for delta=0.01).
    """
    k = max(2, int(num_bins_k))
    km1 = float(k - 1)
    term = 1.0 - 2.0 / (9.0 * km1) + z_quantile * math.sqrt(2.0 / (9.0 * km1))
    n_kld = (km1 / (2.0 * max(1e-6, epsilon))) * (term ** 3)
    return int(np.clip(math.ceil(n_kld), min_particles, max_particles))


@dataclass
class UrbanOccupancyMap:
    """2D metric occupancy grid + precomputed Euclidean Distance Transform (EDT) likelihood field."""

    x_min: float = 0.0
    x_max: float = 72.0
    y_min: float = -16.0
    y_max: float = 16.0
    resolution: float = 0.20

    def __post_init__(self) -> None:
        self.width = int(round((self.x_max - self.x_min) / self.resolution))
        self.height = int(round((self.y_max - self.y_min) / self.resolution))
        self.grid = np.zeros((self.height, self.width), dtype=bool)
        self._build_urban_corridor()
        self.dist_field_m = distance_transform_edt(~self.grid).astype(np.float64) * self.resolution
        # Precompute corridor drivable free-space coordinates for global/augmented particle injection
        free_rows, free_cols = np.where((~self.grid) & (self.dist_field_m >= 1.1))
        xs = self.x_min + (free_cols + 0.5) * self.resolution
        ys = self.y_min + (free_rows + 0.5) * self.resolution
        road_mask = (xs >= 2.0) & (xs <= 69.0) & (np.abs(ys) <= 6.2)
        self.free_road_xy = np.column_stack([xs[road_mask], ys[road_mask]])

    def _fill_rect(self, x0: float, x1: float, y0: float, y1: float) -> None:
        c0 = max(0, int(math.floor((x0 - self.x_min) / self.resolution)))
        c1 = min(self.width, int(math.ceil((x1 - self.x_min) / self.resolution)))
        r0 = max(0, int(math.floor((y0 - self.y_min) / self.resolution)))
        r1 = min(self.height, int(math.ceil((y1 - self.y_min) / self.resolution)))
        if c1 > c0 and r1 > r0:
            self.grid[r0:r1, c0:c1] = True

    def _build_urban_corridor(self) -> None:
        # Outer boundary walls
        self._fill_rect(0.0, 72.0, -16.0, -15.4)
        self._fill_rect(0.0, 72.0, 15.4, 16.0)
        self._fill_rect(0.0, 0.6, -16.0, 16.0)
        self._fill_rect(71.4, 72.0, -16.0, 16.0)

        # Asymmetric North facades with distinct building setbacks & side-street gaps
        north_blocks = [
            (0.6, 11.0, 7.2, 15.4),
            (13.8, 22.5, 9.6, 15.4),   # recessed plaza bay
            (25.0, 34.0, 6.8, 15.4),   # protruding block
            (38.5, 47.0, 8.8, 15.4),   # intersection opening 34..38.5
            (49.5, 58.0, 7.0, 15.4),
            (61.5, 71.4, 10.2, 15.4),
        ]
        for b in north_blocks:
            self._fill_rect(*b)

        # Asymmetric South facades with different longitudinal geometry (eliminates symmetry ambiguity)
        south_blocks = [
            (0.6, 8.5, -15.4, -7.8),
            (11.5, 19.0, -15.4, -6.8),
            (23.2, 31.0, -15.4, -10.0),  # wide bus-bay alcove
            (33.5, 43.0, -15.4, -7.0),
            (47.2, 55.5, -15.4, -9.2),   # intersection opening 43..47.2
            (58.2, 71.4, -15.4, -7.4),
        ]
        for b in south_blocks:
            self._fill_rect(*b)

        # Asymmetric roadside landmarks: traffic signal gantries, parked vans, street kiosks
        landmarks = [
            (9.2, 10.2, -6.2, -5.0),
            (16.5, 18.8, 5.6, 7.0),
            (27.0, 28.4, -7.2, -5.6),
            (36.0, 37.2, 5.8, 6.8),
            (44.2, 46.8, -6.8, -5.4),
            (52.5, 53.7, 5.3, 6.4),
            (60.0, 62.6, -6.4, -5.0),
            (65.5, 66.8, 5.8, 7.2),
        ]
        for lm in landmarks:
            self._fill_rect(*lm)

    def lookup_distance(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized O(1) lookup of nearest-obstacle metric distance (meters)."""
        cols = np.floor((xs - self.x_min) / self.resolution).astype(np.int32)
        rows = np.floor((ys - self.y_min) / self.resolution).astype(np.int32)
        in_bounds = (cols >= 0) & (cols < self.width) & (rows >= 0) & (rows < self.height)
        safe_cols = np.clip(cols, 0, self.width - 1)
        safe_rows = np.clip(rows, 0, self.height - 1)
        dists = self.dist_field_m[safe_rows, safe_cols]
        return np.where(in_bounds, dists, 8.0)

    def cast_lidar_scan(
        self,
        pose: np.ndarray,
        beam_angles: np.ndarray,
        *,
        max_range: float = 22.0,
        step_m: float = 0.14,
        range_sigma: float = 0.08,
        outlier_prob: float = 0.03,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Vectorized 2D LiDAR ray marching across all beams simultaneously."""
        x0, y0, th0 = float(pose[0]), float(pose[1]), float(pose[2])
        world_angles = th0 + beam_angles
        steps = np.arange(0.30, max_range + 1e-6, step_m, dtype=np.float64)  # (S,)
        rx = x0 + np.outer(np.cos(world_angles), steps)  # (B, S)
        ry = y0 + np.outer(np.sin(world_angles), steps)  # (B, S)
        cols = np.floor((rx - self.x_min) / self.resolution).astype(np.int32)
        rows = np.floor((ry - self.y_min) / self.resolution).astype(np.int32)
        oob = (cols < 0) | (cols >= self.width) | (rows < 0) | (rows >= self.height)
        sc = np.clip(cols, 0, self.width - 1)
        sr = np.clip(rows, 0, self.height - 1)
        hits = oob | self.grid[sr, sc]  # (B, S)
        has_hit = np.any(hits, axis=1)
        first_idx = np.argmax(hits, axis=1)
        ranges = np.where(has_hit, steps[first_idx], max_range)
        if rng is not None:
            ranges = ranges + rng.normal(0.0, range_sigma, size=ranges.shape)
            outliers = rng.random(size=ranges.shape) < outlier_prob
            if np.any(outliers):
                ranges = np.where(outliers, rng.uniform(1.0, max_range, size=ranges.shape), ranges)
            ranges = np.clip(ranges, 0.30, max_range)
        return ranges


def _generate_corridor_trajectory(
    num_steps: int = 64,
    dt: float = 0.25,
    *,
    kidnap_step: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth urban corridor ground-truth poses (T, 3) and exact odometry deltas (T-1, 3)."""
    ts = np.arange(num_steps, dtype=np.float64) * dt
    # Smooth speed modulation + sinusoidal lane shift through the urban corridor
    xs = 6.0 + 3.55 * ts + 0.65 * np.sin(0.35 * ts)
    ys = 2.05 * np.sin(0.28 * ts + 0.35) - 0.55 * np.cos(0.14 * ts)
    dx = np.gradient(xs, dt)
    dy = np.gradient(ys, dt)
    thetas = np.arctan2(dy, dx)
    poses = np.column_stack([xs, ys, thetas])

    # Exact body-frame odometry (rot1, trans, rot2) between consecutive true poses
    odom_exact = np.zeros((num_steps - 1, 3), dtype=np.float64)
    for t in range(num_steps - 1):
        d_x = poses[t + 1, 0] - poses[t, 0]
        d_y = poses[t + 1, 1] - poses[t, 1]
        trans = math.hypot(d_x, d_y)
        rot1 = float(_wrap_angle(math.atan2(d_y, d_x) - poses[t, 2]))
        rot2 = float(_wrap_angle(poses[t + 1, 2] - poses[t, 2] - rot1))
        odom_exact[t] = (rot1, trans, rot2)

    if kidnap_step is not None and 5 <= kidnap_step < num_steps - 5:
        # Teleport vehicle at kidnap_step (GPS/odometry slip fault): keep smooth motion afterward
        # while odometry sensor still reports normal step motion (blind to the teleport!)
        shift_x, shift_y, shift_th = 7.2, -2.2, 0.24
        # Apply rigid shift to remaining trajectory while keeping inside drivable corridor
        poses[kidnap_step:, 0] = np.clip(poses[kidnap_step:, 0] + shift_x, 3.0, 68.0)
        poses[kidnap_step:, 1] = np.clip(poses[kidnap_step:, 1] + shift_y, -4.4, 4.4)
        poses[kidnap_step:, 2] = _wrap_angle(poses[kidnap_step:, 2] + shift_th)
        # Recompute post-kidnap body odometry (NOT the kidnap jump itself — odometry missed the jump!)
        for t in range(kidnap_step, num_steps - 1):
            d_x = poses[t + 1, 0] - poses[t, 0]
            d_y = poses[t + 1, 1] - poses[t, 1]
            trans = math.hypot(d_x, d_y)
            rot1 = float(_wrap_angle(math.atan2(d_y, d_x) - poses[t, 2]))
            rot2 = float(_wrap_angle(poses[t + 1, 2] - poses[t, 2] - rot1))
            odom_exact[t] = (rot1, trans, rot2)

    return poses, odom_exact


def _sample_motion_model_odometry(
    particles: np.ndarray,
    odom_u: np.ndarray,
    rng: np.random.Generator,
    *,
    a1: float = 0.045,
    a2: float = 0.020,
    a3: float = 0.055,
    a4: float = 0.025,
) -> np.ndarray:
    """Probabilistic Robotics Table 5.6 odometry motion model (vectorized across N particles)."""
    rot1, trans, rot2 = float(odom_u[0]), float(odom_u[1]), float(odom_u[2])
    n = particles.shape[0]
    s_rot1 = math.sqrt(a1 * rot1 * rot1 + a2 * trans * trans) + 0.008
    s_trans = math.sqrt(a3 * trans * trans + a4 * (rot1 * rot1 + rot2 * rot2)) + 0.025
    s_rot2 = math.sqrt(a1 * rot2 * rot2 + a2 * trans * trans) + 0.008

    d_rot1 = rot1 + rng.normal(0.0, s_rot1, size=n)
    d_trans = trans + rng.normal(0.0, s_trans, size=n)
    d_rot2 = rot2 + rng.normal(0.0, s_rot2, size=n)

    out = particles.copy()
    heading = out[:, 2] + d_rot1
    out[:, 0] += d_trans * np.cos(heading)
    out[:, 1] += d_trans * np.sin(heading)
    out[:, 2] = _wrap_angle(out[:, 2] + d_rot1 + d_rot2)
    return out


def _likelihood_field_log_weights(
    particles: np.ndarray,
    scan_ranges: np.ndarray,
    beam_angles: np.ndarray,
    occ_map: UrbanOccupancyMap,
    *,
    max_range: float = 22.0,
    sigma_hit: float = 0.35,
    z_hit: float = 0.90,
    z_rand: float = 0.10,
) -> tuple[np.ndarray, float]:
    """Vectorized Likelihood Field Range Finder log-likelihood for N particles x B beams.

    Returns (log_likelihoods_per_particle, mean_raw_beam_likelihood_proxy).
    """
    valid = scan_ranges < (max_range - 0.25)
    if not np.any(valid):
        return np.zeros(particles.shape[0], dtype=np.float64), 1.0
    r_v = scan_ranges[valid]  # (Bv,)
    a_v = beam_angles[valid]  # (Bv,)

    # Beam endpoint world coordinates for all (N, Bv)
    world_ang = particles[:, 2:3] + a_v[None, :]  # (N, Bv)
    end_x = particles[:, 0:1] + r_v[None, :] * np.cos(world_ang)
    end_y = particles[:, 1:2] + r_v[None, :] * np.sin(world_ang)

    dists = occ_map.lookup_distance(end_x, end_y)  # (N, Bv)
    inv_2sig2 = 1.0 / (2.0 * sigma_hit * sigma_hit)
    gauss = np.exp(-dists * dists * inv_2sig2) / (math.sqrt(2.0 * math.pi) * sigma_hit)
    p_beam = z_hit * gauss + (z_rand / max_range)
    log_w = np.sum(np.log(np.maximum(p_beam, 1e-12)), axis=1)

    # Penalty for particles inside walls / outside road corridor
    self_dist = occ_map.lookup_distance(particles[:, 0], particles[:, 1])
    log_w = np.where(self_dist < 0.25, log_w - 40.0, log_w)

    # Top-5% particle geometric-mean beam likelihood (robust against random background particles
    # and single-beam sensor outliers; drops sharply only when the true pose is genuinely lost!)
    per_beam_log = log_w / max(1, int(np.sum(valid)))
    k_top = max(1, int(math.ceil(0.05 * particles.shape[0])))
    top_vals = np.partition(per_beam_log, -k_top)[-k_top:]
    top_beam_lik = float(np.mean(np.exp(np.clip(top_vals, -20.0, 2.0))))
    return log_w, top_beam_lik


def _systematic_resample_indices(weights: np.ndarray, num_out: int, rng: np.random.Generator) -> np.ndarray:
    """Thrun Table 4.4 O(N) Low-Variance Systematic Resampling."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u0 = float(rng.uniform(0.0, 1.0 / num_out))
    positions = u0 + np.arange(num_out, dtype=np.float64) / num_out
    return np.searchsorted(cdf, positions, side="right").clip(0, len(weights) - 1)


def _multinomial_resample_indices(weights: np.ndarray, num_out: int, rng: np.random.Generator) -> np.ndarray:
    """Standard Multinomial Resampling (higher variance than systematic)."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u = rng.uniform(0.0, 1.0, size=num_out)
    return np.searchsorted(cdf, u, side="right").clip(0, len(weights) - 1)


def _weighted_pose_mean(particles: np.ndarray, weights: np.ndarray) -> np.ndarray:
    x = float(np.sum(weights * particles[:, 0]))
    y = float(np.sum(weights * particles[:, 1]))
    s = float(np.sum(weights * np.sin(particles[:, 2])))
    c = float(np.sum(weights * np.cos(particles[:, 2])))
    return np.array([x, y, math.atan2(s, c)], dtype=np.float64)


def _count_kld_occupied_bins(
    particles: np.ndarray,
    *,
    xy_bin_m: float = 0.50,
    theta_bin_rad: float = math.radians(12.0),
) -> int:
    bx = np.floor(particles[:, 0] / xy_bin_m).astype(np.int32)
    by = np.floor(particles[:, 1] / xy_bin_m).astype(np.int32)
    bt = np.floor((particles[:, 2] + math.pi) / theta_bin_rad).astype(np.int32)
    # Pack 3 integers into unique 64-bit keys for fast C-speed np.unique
    keys = (bx.astype(np.int64) + 10000) * 1_000_000_000 + (by.astype(np.int64) + 10000) * 10_000 + (bt.astype(np.int64) + 100)
    return int(np.unique(keys).size)


def _run_single_amcl_episode(
    occ_map: UrbanOccupancyMap,
    gt_poses: np.ndarray,
    noisy_odom: np.ndarray,
    scans: np.ndarray,
    beam_angles: np.ndarray,
    *,
    method: str,
    seed: int,
    kidnap_step: int | None = None,
    capture_snapshots: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    t_steps = gt_poses.shape[0]
    est_poses = np.zeros((t_steps, 3), dtype=np.float64)
    pos_errs = np.zeros(t_steps, dtype=np.float64)
    yaw_errs_deg = np.zeros(t_steps, dtype=np.float64)
    particle_counts = np.zeros(t_steps, dtype=np.int32)
    neff_ratios = np.zeros(t_steps, dtype=np.float64)
    step_ms_list: list[float] = []
    snapshots: dict[str, Any] = {}
    snapshot_steps = {0, 12, 36, 52} if kidnap_step is not None else {0, 8, 25, 55}

    if method == "dead_reckoning_odom":
        t0 = time.perf_counter()
        cur = gt_poses[0].copy() + np.array([rng.normal(0.0, 0.12), rng.normal(0.0, 0.12), rng.normal(0.0, 0.02)])
        est_poses[0] = cur
        for t in range(t_steps):
            if t > 0:
                rot1, trans, rot2 = noisy_odom[t - 1]
                cur = cur.copy()
                cur[0] += trans * math.cos(cur[2] + rot1)
                cur[1] += trans * math.sin(cur[2] + rot1)
                cur[2] = float(_wrap_angle(cur[2] + rot1 + rot2))
                est_poses[t] = cur
            pos_errs[t] = math.hypot(est_poses[t, 0] - gt_poses[t, 0], est_poses[t, 1] - gt_poses[t, 1])
            yaw_errs_deg[t] = abs(math.degrees(float(_wrap_angle(est_poses[t, 2] - gt_poses[t, 2]))))
            particle_counts[t] = 1
            neff_ratios[t] = 1.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        step_ms_list = [elapsed_ms / t_steps] * t_steps
    else:
        is_kld = method == "kld_augmented_amcl"
        is_multinomial = method == "multinomial_sir_fixed"
        n_init = 760 if is_kld else 400
        # Initialize with wide regional uncertainty (+/- 4.5 m x, +/- 2.6 m y, +/- 25 deg yaw)
        # so global convergence & KLD particle shrinkage are exercised from t=0!
        particles = np.empty((n_init, 3), dtype=np.float64)
        particles[:, 0] = np.clip(gt_poses[0, 0] + rng.uniform(-4.5, 4.5, size=n_init), 2.0, 69.0)
        particles[:, 1] = np.clip(gt_poses[0, 1] + rng.uniform(-2.6, 2.6, size=n_init), -5.5, 5.5)
        particles[:, 2] = _wrap_angle(gt_poses[0, 2] + rng.uniform(-0.42, 0.42, size=n_init))
        weights = np.full(n_init, 1.0 / n_init, dtype=np.float64)

        w_slow = 0.0
        w_fast = 0.0
        alpha_slow = 0.015
        alpha_fast = 0.45
        injected_total = 0

        for t in range(t_steps):
            t0 = time.perf_counter()
            if t > 0:
                particles = _sample_motion_model_odometry(particles, noisy_odom[t - 1], rng)

            log_w, top_beam_lik = _likelihood_field_log_weights(
                particles, scans[t], beam_angles, occ_map
            )
            log_w_shifted = log_w - float(np.max(log_w))
            w_unnorm = weights * np.exp(np.clip(log_w_shifted, -60.0, 0.0))
            w_sum = float(np.sum(w_unnorm))
            if w_sum <= 1e-30 or not math.isfinite(w_sum):
                weights = np.full(particles.shape[0], 1.0 / particles.shape[0], dtype=np.float64)
            else:
                weights = w_unnorm / w_sum

            # Update Augmented-MCL slow/fast likelihood trackers (never drag w_slow down during active fault)
            if w_slow == 0.0:
                w_slow = top_beam_lik
                w_fast = top_beam_lik
            else:
                w_fast += alpha_fast * (top_beam_lik - w_fast)
                if top_beam_lik >= 0.72 * w_slow:
                    w_slow += alpha_slow * (top_beam_lik - w_slow)

            neff = 1.0 / float(np.sum(weights * weights))
            neff_ratio = neff / max(1, particles.shape[0])
            est = _weighted_pose_mean(particles, weights)
            est_poses[t] = est
            pos_errs[t] = math.hypot(est[0] - gt_poses[t, 0], est[1] - gt_poses[t, 1])
            yaw_errs_deg[t] = abs(math.degrees(float(_wrap_angle(est[2] - gt_poses[t, 2]))))
            particle_counts[t] = int(particles.shape[0])
            neff_ratios[t] = neff_ratio

            if capture_snapshots and t in snapshot_steps:
                # Subsample up to 140 particles for lightweight JSON & Canvas rendering
                step_sub = max(1, particles.shape[0] // 140)
                sub = particles[::step_sub]
                snapshots[f"t_{t}"] = {
                    "step": t,
                    "gt_xy": [round(float(gt_poses[t, 0]), 3), round(float(gt_poses[t, 1]), 3)],
                    "est_xy": [round(float(est[0]), 3), round(float(est[1]), 3)],
                    "pos_err_m": round(float(pos_errs[t]), 3),
                    "num_particles": int(particles.shape[0]),
                    "cloud_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in sub],
                }

            # Resampling & Fox KLD-Sampling adaptation + Augmented-MCL global recovery injection
            inject_prob = 0.0
            if is_kld and w_slow > 1e-9:
                lik_drop = 1.0 - (w_fast / w_slow)
                if lik_drop > 0.28:
                    inject_prob = min(0.75, lik_drop * 1.15)

            should_resample = (neff_ratio < 0.55) or is_kld or (inject_prob > 0.0)
            if should_resample:
                if is_kld:
                    if inject_prob > 0.0:
                        # Kidnapped / global-loss recovery mode: expand particle budget & inject globally
                        n_next = 760
                        n_inject = int(round(n_next * inject_prob))
                        n_keep = max(32, n_next - n_inject)
                        idx = _systematic_resample_indices(weights, n_keep, rng)
                        kept = particles[idx]
                        kept[:, 0] += rng.normal(0.0, 0.05, size=n_keep)
                        kept[:, 1] += rng.normal(0.0, 0.05, size=n_keep)
                        kept[:, 2] = _wrap_angle(kept[:, 2] + rng.normal(0.0, 0.015, size=n_keep))
                        injected_total += n_inject
                        free_idx = rng.integers(0, occ_map.free_road_xy.shape[0], size=n_inject)
                        inj = np.empty((n_inject, 3), dtype=np.float64)
                        inj[:, :2] = occ_map.free_road_xy[free_idx]
                        inj[:, 2] = rng.uniform(-0.75, 0.75, size=n_inject)
                        particles = np.vstack([kept, inj])
                    else:
                        # Exact KLD-Sampling: count occupied bins on resampled posterior support!
                        pilot_idx = _systematic_resample_indices(weights, particles.shape[0], rng)
                        k_bins = _count_kld_occupied_bins(particles[pilot_idx])
                        n_next = kld_sample_bound(
                            k_bins, epsilon=0.05, z_quantile=2.3263, min_particles=64, max_particles=760
                        )
                        idx = _systematic_resample_indices(weights, n_next, rng)
                        kept = particles[idx]
                        kept[:, 0] += rng.normal(0.0, 0.04, size=n_next)
                        kept[:, 1] += rng.normal(0.0, 0.04, size=n_next)
                        kept[:, 2] = _wrap_angle(kept[:, 2] + rng.normal(0.0, 0.012, size=n_next))
                        particles = kept
                    weights = np.full(particles.shape[0], 1.0 / particles.shape[0], dtype=np.float64)
                else:
                    n_keep = particles.shape[0]
                    if is_multinomial:
                        idx = _multinomial_resample_indices(weights, n_keep, rng)
                    else:
                        idx = _systematic_resample_indices(weights, n_keep, rng)
                    particles = particles[idx]
                    particles[:, 0] += rng.normal(0.0, 0.04, size=n_keep)
                    particles[:, 1] += rng.normal(0.0, 0.04, size=n_keep)
                    particles[:, 2] = _wrap_angle(particles[:, 2] + rng.normal(0.0, 0.012, size=n_keep))
                    weights = np.full(n_keep, 1.0 / n_keep, dtype=np.float64)

            step_ms_list.append((time.perf_counter() - t0) * 1000.0)

    # Steady-state tracking window (after initial convergence t >= 8)
    steady_rmse = float(np.sqrt(np.mean(pos_errs[8:] ** 2)))
    overall_rmse = float(np.sqrt(np.mean(pos_errs ** 2)))
    yaw_rmse = float(np.sqrt(np.mean(yaw_errs_deg[8:] ** 2)))

    # Kidnapped-robot recovery metrics (if kidnap_step active)
    recovery_steps: int | None = None
    recovered = False
    post_kidnap_rmse: float | None = None
    if kidnap_step is not None:
        post_errs = pos_errs[kidnap_step + 4 :]
        post_kidnap_rmse = float(np.sqrt(np.mean(post_errs ** 2)))
        for k_offset in range(1, t_steps - kidnap_step):
            if pos_errs[kidnap_step + k_offset] < 0.70:
                recovery_steps = k_offset
                recovered = True
                break

    return {
        "overall_pos_rmse_m": overall_rmse,
        "steady_pos_rmse_m": steady_rmse,
        "steady_yaw_rmse_deg": yaw_rmse,
        "final_pos_err_m": float(pos_errs[-1]),
        "mean_particles": float(np.mean(particle_counts)),
        "min_particles": int(np.min(particle_counts)),
        "max_particles": int(np.max(particle_counts)),
        "mean_neff_ratio": float(np.mean(neff_ratios)),
        "mean_step_ms": float(np.mean(step_ms_list)),
        "recovered_from_kidnap": recovered,
        "kidnap_recovery_steps": recovery_steps,
        "post_kidnap_rmse_m": post_kidnap_rmse,
        "trace": {
            "steps": list(range(t_steps)),
            "pos_err_m": [round(float(v), 4) for v in pos_errs],
            "particle_count": [int(v) for v in particle_counts],
            "gt_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in gt_poses],
            "est_xy": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in est_poses],
        },
        "snapshots": snapshots,
    }


def run_amcl_localization_benchmark(
    *,
    seeds: tuple[int, ...] = (7, 19, 42),
    num_steps: int = 64,
    num_beams: int = 24,
) -> dict[str, Any]:
    """Run full multi-seed AMCL localization & kidnapped-robot benchmark suite."""
    occ_map = UrbanOccupancyMap()
    beam_angles = np.linspace(-math.pi, math.pi, num_beams, endpoint=False)

    methods = (
        "dead_reckoning_odom",
        "multinomial_sir_fixed",
        "systematic_sir_fixed",
        "kld_augmented_amcl",
    )

    # Suite A: Standard urban corridor localization (wide initial uncertainty -> convergence -> tracking)
    gt_std, odom_std = _generate_corridor_trajectory(num_steps=num_steps, kidnap_step=None)
    std_accum: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    rep_std_traces: dict[str, Any] = {}
    rep_std_snapshots: dict[str, Any] = {}

    for si, seed in enumerate(seeds):
        rng_s = np.random.default_rng(seed * 101 + 3)
        # Noisy odometry with realistic systematic scale/heading drift + zero-mean noise
        noisy_odom = odom_std.copy()
        noisy_odom[:, 0] += rng_s.normal(0.008, 0.018, size=num_steps - 1)
        noisy_odom[:, 1] *= 1.0 + rng_s.normal(0.025, 0.040, size=num_steps - 1)
        noisy_odom[:, 2] += rng_s.normal(0.006, 0.015, size=num_steps - 1)
        scans = np.array(
            [occ_map.cast_lidar_scan(gt_std[t], beam_angles, rng=rng_s) for t in range(num_steps)]
        )
        for m in methods:
            ep = _run_single_amcl_episode(
                occ_map, gt_std, noisy_odom, scans, beam_angles,
                method=m, seed=seed * 31 + 17, kidnap_step=None, capture_snapshots=(si == 0 and m == "kld_augmented_amcl"),
            )
            std_accum[m].append(ep)
            if si == 0:
                rep_std_traces[m] = ep["trace"]
                if m == "kld_augmented_amcl":
                    rep_std_snapshots = ep["snapshots"]

    std_summary: dict[str, dict[str, Any]] = {}
    for m in methods:
        eps = std_accum[m]
        std_summary[m] = {
            "overall_pos_rmse_m": round(float(np.mean([e["overall_pos_rmse_m"] for e in eps])), 4),
            "steady_pos_rmse_m": round(float(np.mean([e["steady_pos_rmse_m"] for e in eps])), 4),
            "steady_yaw_rmse_deg": round(float(np.mean([e["steady_yaw_rmse_deg"] for e in eps])), 3),
            "final_pos_err_m": round(float(np.mean([e["final_pos_err_m"] for e in eps])), 4),
            "mean_particles": round(float(np.mean([e["mean_particles"] for e in eps])), 1),
            "min_particles": int(np.min([e["min_particles"] for e in eps])),
            "mean_neff_ratio": round(float(np.mean([e["mean_neff_ratio"] for e in eps])), 3),
            "mean_step_ms": round(float(np.mean([e["mean_step_ms"] for e in eps])), 3),
        }

    # Suite B: Kidnapped-Robot Fault Recovery (sudden +7.2m/-2.2m/+14deg teleport at step 34)
    kidnap_step = 34
    gt_kid, odom_kid = _generate_corridor_trajectory(num_steps=num_steps, kidnap_step=kidnap_step)
    kid_methods = ("systematic_sir_fixed", "kld_augmented_amcl")
    kid_accum: dict[str, list[dict[str, Any]]] = {m: [] for m in kid_methods}
    rep_kid_traces: dict[str, Any] = {}
    rep_kid_snapshots: dict[str, Any] = {}

    for si, seed in enumerate(seeds):
        rng_k = np.random.default_rng(seed * 211 + 9)
        noisy_odom_k = odom_kid.copy()
        noisy_odom_k[:, 0] += rng_k.normal(0.006, 0.016, size=num_steps - 1)
        noisy_odom_k[:, 1] *= 1.0 + rng_k.normal(0.020, 0.035, size=num_steps - 1)
        noisy_odom_k[:, 2] += rng_k.normal(0.005, 0.014, size=num_steps - 1)
        scans_k = np.array(
            [occ_map.cast_lidar_scan(gt_kid[t], beam_angles, rng=rng_k) for t in range(num_steps)]
        )
        for m in kid_methods:
            ep = _run_single_amcl_episode(
                occ_map, gt_kid, noisy_odom_k, scans_k, beam_angles,
                method=m, seed=seed * 47 + 5, kidnap_step=kidnap_step,
                capture_snapshots=(si == 0 and m == "kld_augmented_amcl"),
            )
            kid_accum[m].append(ep)
            if si == 0:
                rep_kid_traces[m] = ep["trace"]
                if m == "kld_augmented_amcl":
                    rep_kid_snapshots = ep["snapshots"]

    kid_summary: dict[str, dict[str, Any]] = {}
    for m in kid_methods:
        eps = kid_accum[m]
        rec_rate = float(np.mean([1.0 if e["recovered_from_kidnap"] else 0.0 for e in eps]))
        rec_steps = [e["kidnap_recovery_steps"] for e in eps if e["kidnap_recovery_steps"] is not None]
        kid_summary[m] = {
            "recovery_success_rate": round(rec_rate, 4),
            "mean_recovery_steps": round(float(np.mean(rec_steps)), 1) if rec_steps else None,
            "post_kidnap_rmse_m": round(float(np.mean([e["post_kidnap_rmse_m"] for e in eps])), 4),
            "final_pos_err_m": round(float(np.mean([e["final_pos_err_m"] for e in eps])), 4),
            "mean_particles": round(float(np.mean([e["mean_particles"] for e in eps])), 1),
        }

    fixed_p = std_summary["systematic_sir_fixed"]["mean_particles"]
    kld_p = std_summary["kld_augmented_amcl"]["mean_particles"]
    fixed_ms = std_summary["systematic_sir_fixed"]["mean_step_ms"]
    kld_ms = std_summary["kld_augmented_amcl"]["mean_step_ms"]
    dr_rmse = std_summary["dead_reckoning_odom"]["steady_pos_rmse_m"]
    kld_rmse = std_summary["kld_augmented_amcl"]["steady_pos_rmse_m"]

    return {
        "schema_version": "amcl_particle_localization_v1",
        "map_spec": {
            "x_range_m": [occ_map.x_min, occ_map.x_max],
            "y_range_m": [occ_map.y_min, occ_map.y_max],
            "resolution_m": occ_map.resolution,
            "grid_shape": [occ_map.height, occ_map.width],
            "occupied_pct": round(float(np.mean(occ_map.grid) * 100.0), 2),
            "num_lidar_beams": num_beams,
            "num_steps": num_steps,
            "seeds": list(seeds),
        },
        "standard_corridor": std_summary,
        "kidnapped_robot": {
            "kidnap_step": kidnap_step,
            "teleport_delta": {"dx_m": 7.2, "dy_m": -2.2, "dyaw_deg": round(math.degrees(0.24), 1)},
            "methods": kid_summary,
        },
        "representative_traces": {
            "standard": rep_std_traces,
            "kidnapped": rep_kid_traces,
        },
        "representative_snapshots": {
            "standard": rep_std_snapshots,
            "kidnapped": rep_kid_snapshots,
        },
        "summary": {
            "dead_reckoning_rmse_m": dr_rmse,
            "systematic_sir_rmse_m": std_summary["systematic_sir_fixed"]["steady_pos_rmse_m"],
            "kld_amcl_rmse_m": kld_rmse,
            "rmse_reduction_vs_odom_pct": round((1.0 - kld_rmse / max(1e-6, dr_rmse)) * 100.0, 1),
            "kld_particle_reduction_pct": round((1.0 - kld_p / max(1.0, fixed_p)) * 100.0, 1),
            "kld_cpu_speedup_x": round(fixed_ms / max(1e-6, kld_ms), 2),
            "kld_mean_step_ms": kld_ms,
            "kidnap_fixed_sir_recovery_rate": kid_summary["systematic_sir_fixed"]["recovery_success_rate"],
            "kidnap_augmented_amcl_recovery_rate": kid_summary["kld_augmented_amcl"]["recovery_success_rate"],
            "kidnap_recovery_steps": kid_summary["kld_augmented_amcl"]["mean_recovery_steps"],
            "kidnap_post_rmse_fixed_m": kid_summary["systematic_sir_fixed"]["post_kidnap_rmse_m"],
            "kidnap_post_rmse_amcl_m": kid_summary["kld_augmented_amcl"]["post_kidnap_rmse_m"],
        },
    }
