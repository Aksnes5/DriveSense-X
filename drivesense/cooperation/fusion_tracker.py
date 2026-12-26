"""Zero-oracle multi-sensor cooperative tracker & uncertainty-aware V2X scheduler.

Unlike idealized oracle-ID fusion baselines, ``CooperativeFusionTracker`` consumes
independent local track streams from heterogeneous agents (e.g., onboard Ego tracker +
one or more Roadside Units / V2V peers) with **disjoint local track IDs**, asynchronous
arrival latency, and optional appearance embeddings:
  1. Latency-compensated state & covariance propagation to the fusion epoch.
  2. Same-class Mahalanobis (+ optional cosine appearance) Hungarian track-to-track association.
  3. Conservative 2D Covariance Intersection (CI) fusion eliminating double-counting under
     unknown cross-sensor correlation.
  4. Persistent global track lifecycle (birth, confirmation, coasting across ego blind-spot
     entry/exit, and expiration) with full MOTA/IDSW/Precision/Recall evaluation against GT.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import hypot, isfinite
from typing import Any

import numpy as np

from ..smart_transport.safety_surrogates import ConflictEvent, compute_drac, compute_ttc, evaluate_vru_conflicts
from ..smart_transport.traffic_flow import TrajectorySample, edie_traffic_state, summarize_perception_bias
from ..smart_transport.v2i_coop import (
    COMPACT_STATE_BYTES,
    FULL_PACKET_BYTES,
    REID_EMBEDDING_BYTES,
    ChannelProfile,
    CorridorSceneConfig,
    covariance_intersection_2d,
    simulate_signalized_corridor,
)
from ..tracking.association import assign
from ..tracking.types import unit_embedding


@dataclass(frozen=True)
class SensorTrackObservation:
    """Local track estimate transmitted by a single sensor agent (world metric frame)."""

    sensor_id: str
    local_track_id: int
    class_id: int
    timestamp: float
    pos_xy: tuple[float, float]
    vel_xy: tuple[float, float]
    pos_cov_2x2: np.ndarray
    confidence: float = 0.9
    embedding: np.ndarray | None = None


@dataclass
class GlobalTrackState:
    """Fused global track maintained across heterogeneous sensors."""

    global_id: int
    class_id: int
    pos: np.ndarray
    vel: np.ndarray
    cov: np.ndarray
    last_updated: float
    hits: int
    misses: int
    confirmed: bool
    sources: set[str]
    embedding: np.ndarray | None
    history: deque[tuple[float, tuple[float, float]]]

    def snapshot(self) -> dict[str, Any]:
        return {
            "global_id": self.global_id,
            "class_id": self.class_id,
            "pos_xy": [float(self.pos[0]), float(self.pos[1])],
            "vel_xy": [float(self.vel[0]), float(self.vel[1])],
            "pos_cov_2x2": [[float(v) for v in row] for row in self.cov],
            "cov_trace": float(np.trace(self.cov)),
            "sources": sorted(self.sources),
            "hits": self.hits,
            "confirmed": self.confirmed,
        }


@dataclass(frozen=True)
class CooperativeConfig:
    """Parameters governing zero-oracle track-to-track association and lifecycle."""

    mahalanobis_gate_sq: float = 13.82    # chi2(2, 0.999)
    max_euclidean_m: float = 4.5
    appearance_weight: float = 0.30
    appearance_min_sim: float = 0.35
    confirm_hits: int = 2
    max_lost_seconds: float = 1.4
    process_accel_std: float = 1.6
    velocity_blend_alpha: float = 0.55
    compensate_latency: bool = True
    auto_calibrate_extrinsics: bool = False


@dataclass(frozen=True)
class CooperativeMetrics:
    """True zero-oracle cooperative MOT & ITS evaluation metrics."""

    policy: str
    bandwidth_budget_kbps: float
    actual_bandwidth_kbps: float
    latency_ms: float
    packet_drop_rate: float
    precision: float
    recall: float
    f1: float
    mota: float
    id_switches: int
    cross_sensor_fused_fraction: float
    occluded_vru_recall: float
    mean_pos_rmse_m: float
    mean_warning_lead_gain_s: float
    edie_density_rel_error: float
    reid_packets_sent: int
    compact_packets_sent: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def propagate_observation_to_time(
    obs: SensorTrackObservation,
    target_time: float,
    *,
    compensate_latency: bool = True,
    process_accel_std: float = 1.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate an asynchronous sensor observation from obs.timestamp -> target_time."""
    dt = max(0.0, float(target_time) - float(obs.timestamp))
    pos = np.asarray(obs.pos_xy, dtype=np.float64).copy()
    vel = np.asarray(obs.vel_xy, dtype=np.float64).copy()
    cov = np.asarray(obs.pos_cov_2x2, dtype=np.float64).copy()
    if compensate_latency and dt > 0.0:
        pos = pos + vel * dt
        q_var = (0.35 * dt) ** 2 + (0.5 * process_accel_std * (dt ** 2)) ** 2
        cov = cov + np.eye(2, dtype=np.float64) * q_var
    cov = 0.5 * (cov + cov.T) + np.eye(2, dtype=np.float64) * 1e-6
    return pos, vel, cov


def _symmetric_mahalanobis_sq(
    pos_a: np.ndarray,
    cov_a: np.ndarray,
    pos_b: np.ndarray,
    cov_b: np.ndarray,
) -> float:
    diff = pos_a - pos_b
    s_mat = cov_a + cov_b + np.eye(2, dtype=np.float64) * 1e-6
    return float(diff @ np.linalg.solve(s_mat, diff))


class CooperativeFusionTracker:
    """Zero-oracle multi-sensor cooperative tracker with Covariance Intersection fusion."""

    def __init__(self, config: CooperativeConfig = CooperativeConfig()):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, GlobalTrackState] = {}
        self._next_id = 1
        self._last_time: float | None = None
        self.last_associations: list[dict[str, Any]] = []
        self._calibrated_sensors: set[str] = set()
        if self.config.auto_calibrate_extrinsics:
            from .calibration_online import OnlineExtrinsicAligner

            self._aligner = OnlineExtrinsicAligner()
        else:
            self._aligner = None

    def extrinsic_diagnostics(self) -> dict[str, Any]:
        """Return online SE(2) extrinsic calibration diagnostics per remote sensor."""
        if self._aligner is None:
            return {}
        return {sid: self._aligner.diagnostics(sid) for sid in sorted(self._calibrated_sensors)}

    def _predict_global_tracks(self, timestamp: float) -> None:
        dt = (timestamp - self._last_time) if self._last_time is not None else 0.0
        dt = max(0.0, float(dt))
        expired = [
            gid for gid, tr in self._tracks.items()
            if timestamp - tr.last_updated > self.config.max_lost_seconds
        ]
        for gid in expired:
            del self._tracks[gid]
        q_var = (0.30 * dt) ** 2 + (0.5 * self.config.process_accel_std * (dt ** 2)) ** 2
        for tr in self._tracks.values():
            if dt > 0.0:
                tr.pos = tr.pos + tr.vel * dt
                tr.cov = tr.cov + np.eye(2, dtype=np.float64) * q_var
            tr.sources.clear()

    def _fuse_sensor_batch(
        self,
        observations: list[SensorTrackObservation],
        timestamp: float,
        updated_global: set[int],
    ) -> None:
        if not observations:
            return
        cfg = self.config
        propagated = [
            propagate_observation_to_time(
                obs, timestamp,
                compensate_latency=cfg.compensate_latency,
                process_accel_std=cfg.process_accel_std,
            )
            for obs in observations
        ]

        gids = list(self._tracks.keys())
        matched_obs: set[int] = set()
        if gids:
            cost = np.full((len(gids), len(observations)), np.inf, dtype=np.float64)
            for r, gid in enumerate(gids):
                tr = self._tracks[gid]
                for c, (obs, (opos, _, ocov)) in enumerate(zip(observations, propagated)):
                    if tr.class_id != obs.class_id:
                        continue
                    euclid = float(np.linalg.norm(tr.pos - opos))
                    if euclid > cfg.max_euclidean_m:
                        continue
                    d2 = _symmetric_mahalanobis_sq(tr.pos, tr.cov, opos, ocov)
                    if d2 > cfg.mahalanobis_gate_sq:
                        continue
                    geom_cost = d2 / cfg.mahalanobis_gate_sq
                    if tr.embedding is not None and obs.embedding is not None:
                        sim = float(np.clip(np.dot(tr.embedding, unit_embedding(obs.embedding)), -1.0, 1.0))
                        if sim < cfg.appearance_min_sim and euclid > 1.5:
                            continue
                        app_cost = 0.5 * (1.0 - sim)
                        total_cost = (1.0 - cfg.appearance_weight) * geom_cost + cfg.appearance_weight * app_cost
                    else:
                        total_cost = geom_cost
                    cost[r, c] = total_cost

            for r, c in assign(cost, 1.0):
                gid = gids[r]
                tr = self._tracks[gid]
                obs = observations[c]
                opos, ovel, ocov = propagated[c]
                fused_pos, fused_cov, omega = covariance_intersection_2d(tr.pos, tr.cov, opos, ocov)
                tr.pos = fused_pos
                tr.cov = fused_cov
                alpha = cfg.velocity_blend_alpha
                tr.vel = (1.0 - alpha) * tr.vel + alpha * ovel
                tr.last_updated = timestamp
                tr.sources.add(obs.sensor_id)
                if obs.embedding is not None:
                    emb = unit_embedding(obs.embedding)
                    tr.embedding = emb if tr.embedding is None else unit_embedding(0.8 * tr.embedding + 0.2 * emb)
                if gid not in updated_global:
                    tr.hits += 1
                    tr.misses = 0
                    if tr.hits >= cfg.confirm_hits:
                        tr.confirmed = True
                    updated_global.add(gid)
                matched_obs.add(c)
                self.last_associations.append({
                    "global_id": gid,
                    "sensor_id": obs.sensor_id,
                    "local_track_id": obs.local_track_id,
                    "ci_omega": round(omega, 3),
                })

        # Spawn new global tracks for unmatched observations
        for c, (obs, (opos, ovel, ocov)) in enumerate(zip(observations, propagated)):
            if c in matched_obs:
                continue
            gid = self._next_id
            self._next_id += 1
            tr = GlobalTrackState(
                global_id=gid,
                class_id=obs.class_id,
                pos=opos,
                vel=ovel,
                cov=ocov,
                last_updated=timestamp,
                hits=1,
                misses=0,
                confirmed=(cfg.confirm_hits <= 1),
                sources={obs.sensor_id},
                embedding=unit_embedding(obs.embedding) if obs.embedding is not None else None,
                history=deque([(timestamp, (float(opos[0]), float(opos[1])))], maxlen=40),
            )
            self._tracks[gid] = tr
            updated_global.add(gid)

    def update(
        self,
        sensor_batches: dict[str, list[SensorTrackObservation]],
        timestamp: float,
    ) -> list[dict[str, Any]]:
        """Fuse observations from one or more independent sensors at fusion time ``timestamp``."""
        ts = float(timestamp)
        if not isfinite(ts) or (self._last_time is not None and ts < self._last_time):
            raise ValueError("Cooperative fusion timestamps must be finite and monotonic")
        self.last_associations = []
        self._predict_global_tracks(ts)
        self._last_time = ts

        updated_global: set[int] = set()
        # Deterministic sensor fusion order: onboard ego first, then roadside / peer sensors
        ego_batch = sensor_batches.get("ego", [])
        ordered_sensors = sorted(sensor_batches.keys(), key=lambda s: (0 if s == "ego" else 1, s))
        for sensor_id in ordered_sensors:
            batch = sensor_batches[sensor_id]
            if self._aligner is not None and sensor_id != "ego" and batch:
                self._calibrated_sensors.add(sensor_id)
                if ego_batch:
                    self._aligner.observe_and_calibrate(ego_batch, sensor_id, batch)
                batch = self._aligner.transform_observations(sensor_id, batch)
            self._fuse_sensor_batch(batch, ts, updated_global)

        for gid, tr in self._tracks.items():
            if gid in updated_global:
                tr.history.append((ts, (float(tr.pos[0]), float(tr.pos[1]))))
            else:
                tr.misses += 1

        # Emit confirmed tracks observed on this step (or briefly coasted < 0.25s)
        return [
            self._tracks[gid].snapshot()
            for gid in sorted(updated_global)
            if self._tracks[gid].confirmed
        ]


def _agent_embedding(agent_id: int, dim: int = 16) -> np.ndarray:
    """Deterministic unit identity signature for cross-camera appearance simulation."""
    rng = np.random.default_rng(5000 + int(agent_id) * 37)
    return unit_embedding(rng.normal(size=dim).astype(np.float32))


def _sensor_local_id(sensor_offset: int, agent_id: int, break_count: int) -> int:
    """Assign realistic disjoint local track IDs per sensor (zero shared oracle IDs!)."""
    return int(sensor_offset + agent_id * 17 + break_count * 1009)


def evaluate_zero_oracle_v2i(
    simulation: dict[str, Any],
    policy: str,
    channel: ChannelProfile = ChannelProfile(),
    *,
    seed: int = 19,
    return_timeline: bool = False,
) -> dict[str, Any]:
    """Run FULL zero-oracle track-to-track cooperative tracking & score MOTA, IDSW, VRU safety & Edie flow."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unknown cooperative policy: {policy!r}")

    rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(seed + 10007)
    cfg = simulation["config"]
    timeline = simulation["timeline"]
    dt = float(cfg["dt_s"])
    latency_s = max(0.0, float(channel.latency_ms) / 1000.0)
    frame_byte_budget = int(round(channel.bandwidth_kbps * 1000.0 * dt))

    # Build independent noisy local sensor track streams (disjoint local IDs, zero shared IDs!)
    ego_stream: list[list[SensorTrackObservation]] = []
    rsu_stream: list[list[tuple[SensorTrackObservation, bool]]] = []
    drop_draws: list[dict[int, float]] = []

    ego_seen_breaks: dict[int, int] = {}
    ego_prev_vis: set[int] = set()
    rsu_seen_breaks: dict[int, int] = {}
    rsu_prev_vis: set[int] = set()

    for frame in timeline:
        t = float(frame["timestamp"])
        ego = frame["ego"]
        rsu_pos = tuple(cfg["rsu_pos_m"])
        e_batch: list[SensorTrackObservation] = []
        r_batch: list[tuple[SensorTrackObservation, bool]] = []
        f_drops: dict[int, float] = {}
        cur_ego_vis: set[int] = set()
        cur_rsu_vis: set[int] = set()

        for ag in frame["agents"]:
            f_drops[ag.agent_id] = float(rng.random())
            base_emb = _agent_embedding(ag.agent_id)
            if frame["ego_visible"][ag.agent_id]:
                cur_ego_vis.add(ag.agent_id)
                if ag.agent_id not in ego_prev_vis:
                    ego_seen_breaks[ag.agent_id] = ego_seen_breaks.get(ag.agent_id, 0) + 1
                dist = hypot(ag.x - ego.x, ag.y - ego.y)
                sigma = 0.22 + 0.008 * dist
                pos = (ag.x + float(rng.normal(0.0, sigma)), ag.y + float(rng.normal(0.0, sigma)))
                vel = (ag.vx + float(rng.normal(0.0, 0.35)), ag.vy + float(rng.normal(0.0, 0.35)))
                emb = unit_embedding(base_emb + rng.normal(0.0, 0.12, size=len(base_emb)).astype(np.float32))
                e_batch.append(SensorTrackObservation(
                    sensor_id="ego",
                    local_track_id=_sensor_local_id(100, ag.agent_id, ego_seen_breaks[ag.agent_id]),
                    class_id=ag.class_id,
                    timestamp=t,
                    pos_xy=pos,
                    vel_xy=vel,
                    pos_cov_2x2=np.eye(2, dtype=np.float64) * (sigma ** 2),
                    confidence=0.92,
                    embedding=emb,
                ))
            if frame["rsu_visible"][ag.agent_id]:
                cur_rsu_vis.add(ag.agent_id)
                if ag.agent_id not in rsu_prev_vis:
                    rsu_seen_breaks[ag.agent_id] = rsu_seen_breaks.get(ag.agent_id, 0) + 1
                dist = hypot(ag.x - rsu_pos[0], ag.y - rsu_pos[1])
                sigma = 0.18 + 0.004 * dist
                pos = (ag.x + float(rng.normal(0.0, sigma)), ag.y + float(rng.normal(0.0, sigma)))
                vel = (ag.vx + float(rng.normal(0.0, 0.25)), ag.vy + float(rng.normal(0.0, 0.25)))
                emb = unit_embedding(base_emb + rng.normal(0.0, 0.15, size=len(base_emb)).astype(np.float32))
                r_obs = SensorTrackObservation(
                    sensor_id="rsu_0",
                    local_track_id=_sensor_local_id(50000, ag.agent_id, rsu_seen_breaks[ag.agent_id]),
                    class_id=ag.class_id,
                    timestamp=t,
                    pos_xy=pos,
                    vel_xy=vel,
                    pos_cov_2x2=np.eye(2, dtype=np.float64) * (sigma ** 2),
                    confidence=0.95,
                    embedding=emb,
                )
                r_batch.append((r_obs, not frame["ego_visible"][ag.agent_id]))

        ego_prev_vis = cur_ego_vis
        rsu_prev_vis = cur_rsu_vis
        ego_stream.append(e_batch)
        rsu_stream.append(r_batch)
        drop_draws.append(f_drops)

    tracker = CooperativeFusionTracker(CooperativeConfig(
        confirm_hits=1,
        compensate_latency=channel.compensate_latency,
    ))

    # Ground-truth MOTA/IDSW/VRU/Edie accumulators (strictly external evaluation!)
    total_gt = tp = fp = fn = idsw = 0
    total_occ_vru = occ_vru_tp = 0
    multi_source_tracks = total_emitted_tracks = 0
    total_bytes_sent = compact_sent = reid_sent = 0
    pos_errors: list[float] = []
    last_gt_to_gid: dict[int, int] = {}
    conflict_events: list[ConflictEvent] = []
    gt_samples: list[TrajectorySample] = []
    obs_samples: list[TrajectorySample] = []
    timeline_frames: list[dict[str, Any]] = []

    for step_idx, frame in enumerate(timeline):
        t = float(frame["timestamp"])
        ego = frame["ego"]
        agents = frame["agents"]

        # Select RSU packets causally at t_send = t - latency_s
        rsu_rx: list[SensorTrackObservation] = []
        bytes_used = 0
        t_send = t - latency_s
        if policy != "ego_only" and t_send >= 0.0 and frame_byte_budget > 0:
            send_idx = min(len(timeline) - 1, max(0, int(np.floor(t_send / dt + 1e-9))))
            src_frame = timeline[send_idx]
            src_ego = src_frame["ego"]
            cands = list(rsu_stream[send_idx])
            bytes_used = 0
            chosen: list[tuple[SensorTrackObservation, bool, bool]] = []  # (obs, ego_occ, include_reid)

            if policy == "full_rsu_broadcast":
                cands.sort(key=lambda item: item[0].local_track_id)
                for obs, ego_occ in cands:
                    if bytes_used + FULL_PACKET_BYTES <= frame_byte_budget:
                        chosen.append((obs, ego_occ, True))
                        bytes_used += FULL_PACKET_BYTES
            elif policy == "random_rsu_subset":
                order = list(range(len(cands)))
                policy_rng.shuffle(order)
                for idx in order:
                    obs, ego_occ = cands[idx]
                    if bytes_used + COMPACT_STATE_BYTES <= frame_byte_budget:
                        chosen.append((obs, ego_occ, False))
                        bytes_used += COMPACT_STATE_BYTES
            elif policy == "uncertainty_selective_v2i":
                # Causal information-gain + safety + cross-camera ambiguity packet selection
                scored = []
                for idx_c, (obs, ego_occ) in enumerate(cands):
                    is_vru = obs.class_id in (0, 1)
                    ttc, _ = compute_ttc((src_ego.x, src_ego.y), (src_ego.vx, src_ego.vy), obs.pos_xy, obs.vel_xy)
                    ttc_urg = max(0.0, 1.0 - ttc / 6.0) if isfinite(ttc) else 0.0
                    # Check nearby same-class competition -> triggers optional ReID attachment if budget allows
                    min_rival = min(
                        (hypot(obs.pos_xy[0] - o2.pos_xy[0], obs.pos_xy[1] - o2.pos_xy[1])
                         for j_c, (o2, _) in enumerate(cands) if j_c != idx_c and o2.class_id == obs.class_id),
                        default=99.0,
                    )
                    ambiguous = min_rival < 3.0
                    unc = float(np.sqrt(np.trace(obs.pos_cov_2x2)))
                    util = 3.5 * float(ego_occ) + 2.5 * float(is_vru) + 4.0 * ttc_urg + 0.5 * unc
                    scored.append((util, obs.local_track_id, obs, ego_occ, ambiguous))
                scored.sort(key=lambda r: (-r[0], r[1]))
                # Pass 1: allocate compact 48B Gaussian states by utility so primary state coverage is never starved
                staged: list[list[Any]] = []
                for _, _, obs, ego_occ, ambiguous in scored:
                    if bytes_used + COMPACT_STATE_BYTES <= frame_byte_budget:
                        staged.append([obs, ego_occ, False, ambiguous])
                        bytes_used += COMPACT_STATE_BYTES
                # Pass 2: spend ONLY remaining surplus bandwidth upgrading ambiguous tracks with ReID embeddings
                for entry in staged:
                    if entry[3] and bytes_used + REID_EMBEDDING_BYTES <= frame_byte_budget:
                        entry[2] = True
                        bytes_used += REID_EMBEDDING_BYTES
                for obs, ego_occ, need_reid, _ in staged:
                    chosen.append((obs, ego_occ, need_reid))

            total_bytes_sent += bytes_used
            delta_from_frame = t_send - float(src_frame["timestamp"])
            # Map local_track_id back to CRN draw via closest agent at send_idx
            for obs, _, include_reid in chosen:
                if include_reid:
                    reid_sent += 1
                else:
                    compact_sent += 1
                nearest_ag = min(
                    src_frame["agents"],
                    key=lambda a: hypot(a.x - obs.pos_xy[0], a.y - obs.pos_xy[1]),
                )
                if drop_draws[step_idx].get(nearest_ag.agent_id, 1.0) < channel.packet_drop_rate:
                    continue
                # Shift observation timestamp exactly to t_send so latency compensation operates on true lag
                shifted_pos = (
                    obs.pos_xy[0] + obs.vel_xy[0] * delta_from_frame,
                    obs.pos_xy[1] + obs.vel_xy[1] * delta_from_frame,
                )
                rsu_rx.append(SensorTrackObservation(
                    sensor_id=obs.sensor_id,
                    local_track_id=obs.local_track_id,
                    class_id=obs.class_id,
                    timestamp=t_send,
                    pos_xy=shifted_pos,
                    vel_xy=obs.vel_xy,
                    pos_cov_2x2=obs.pos_cov_2x2,
                    confidence=obs.confidence,
                    embedding=obs.embedding if include_reid else None,
                ))

        # Run REAL zero-oracle fusion tracker
        sensor_batches: dict[str, list[SensorTrackObservation]] = {"ego": ego_stream[step_idx]}
        if rsu_rx:
            sensor_batches["rsu_0"] = rsu_rx
        fused_tracks = tracker.update(sensor_batches, t)

        total_emitted_tracks += len(fused_tracks)
        multi_source_tracks += sum(1 for tr in fused_tracks if len(tr["sources"]) >= 2)

        for tr in fused_tracks:
            obs_samples.append(TrajectorySample(tr["global_id"], tr["class_id"], t, tr["pos_xy"][0], tr["pos_xy"][1]))

        # External Hungarian evaluation of fused_tracks vs ground-truth agents (2.5m match radius, same class)
        total_gt += len(agents)
        for ag in agents:
            gt_samples.append(TrajectorySample(ag.agent_id, ag.class_id, t, ag.x, ag.y))
        eval_cost = np.full((len(agents), len(fused_tracks)), np.inf, dtype=np.float64)
        for r, ag in enumerate(agents):
            for c, tr in enumerate(fused_tracks):
                if ag.class_id != tr["class_id"]:
                    continue
                d = hypot(ag.x - tr["pos_xy"][0], ag.y - tr["pos_xy"][1])
                if d <= 2.5:
                    eval_cost[r, c] = d
        matches = assign(eval_cost, 2.5) if (agents and fused_tracks) else []
        matched_gt = {r: c for r, c in matches}
        tp += len(matches)
        fp += len(fused_tracks) - len(matches)
        fn += len(agents) - len(matches)

        for r, ag in enumerate(agents):
            ego_occ = not frame["ego_visible"][ag.agent_id]
            is_vru = ag.class_id in (0, 1)
            if ego_occ and is_vru:
                total_occ_vru += 1
            perceived = r in matched_gt
            if perceived:
                tr = fused_tracks[matched_gt[r]]
                pos_errors.append(hypot(ag.x - tr["pos_xy"][0], ag.y - tr["pos_xy"][1]))
                if ego_occ and is_vru:
                    occ_vru_tp += 1
                prev_gid = last_gt_to_gid.get(ag.agent_id)
                if prev_gid is not None and prev_gid != tr["global_id"]:
                    idsw += 1
                last_gt_to_gid[ag.agent_id] = tr["global_id"]
            if is_vru:
                ttc, min_sep = compute_ttc((ego.x, ego.y), (ego.vx, ego.vy), (ag.x, ag.y), (ag.vx, ag.vy))
                drac = compute_drac(ego.vx, ag.vx, max(0.1, ag.x - ego.x))
                conflict_events.append(ConflictEvent(
                    timestamp=t, agent_id=ag.agent_id, agent_kind=ag.kind,
                    ttc_s=ttc, drac_mps2=drac, distance_m=hypot(ag.x - ego.x, ag.y - ego.y),
                    min_separation_m=min_sep, perceived_by_ego=frame["ego_visible"][ag.agent_id],
                    perceived_by_v2i=perceived,
                ))

        if return_timeline:
            timeline_frames.append({
                "timestamp": round(t, 3),
                "ego": {"x": round(ego.x, 2), "y": round(ego.y, 2), "vx": round(ego.vx, 2), "vy": round(ego.vy, 2)},
                "rsu_rx_count": len(rsu_rx),
                "bytes_used": bytes_used,
                "agents": [
                    {
                        "id": ag.agent_id, "kind": ag.kind, "class_id": ag.class_id,
                        "x": round(ag.x, 2), "y": round(ag.y, 2), "vx": round(ag.vx, 2), "vy": round(ag.vy, 2),
                        "length_m": ag.length_m, "width_m": ag.width_m,
                        "ego_visible": bool(frame["ego_visible"][ag.agent_id]),
                        "rsu_visible": bool(frame["rsu_visible"][ag.agent_id]),
                        "perceived": r in matched_gt,
                    }
                    for r, ag in enumerate(agents)
                ],
                "fused_tracks": [
                    {
                        "global_id": int(tr["global_id"]),
                        "class_id": int(tr["class_id"]),
                        "x": round(float(tr["pos_xy"][0]), 2),
                        "y": round(float(tr["pos_xy"][1]), 2),
                        "vx": round(float(tr["vel_xy"][0]), 2),
                        "vy": round(float(tr["vel_xy"][1]), 2),
                        "cov": [[round(float(v), 4) for v in row] for row in tr["pos_cov_2x2"]],
                        "sources": list(tr["sources"]),
                    }
                    for tr in fused_tracks
                ],
            })

    safety = evaluate_vru_conflicts(conflict_events, critical_ttc_s=3.5)
    t_end = float(cfg["duration_s"])
    gt_edie = edie_traffic_state(gt_samples, x_min_m=20.0, x_max_m=140.0, t_min_s=0.0, t_max_s=t_end)
    obs_edie = edie_traffic_state(obs_samples, x_min_m=20.0, x_max_m=140.0, t_min_s=0.0, t_max_s=t_end)
    bias = summarize_perception_bias(gt_edie, obs_edie)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, total_gt)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    mota = 1.0 - (fn + fp + idsw) / max(1, total_gt)
    actual_kbps = (total_bytes_sent / 1000.0) / max(t_end, 1e-6)

    metrics = CooperativeMetrics(
        policy=policy,
        bandwidth_budget_kbps=float(channel.bandwidth_kbps),
        actual_bandwidth_kbps=float(actual_kbps),
        latency_ms=float(channel.latency_ms),
        packet_drop_rate=float(channel.packet_drop_rate),
        precision=prec,
        recall=rec,
        f1=f1,
        mota=mota,
        id_switches=idsw,
        cross_sensor_fused_fraction=multi_source_tracks / max(1, total_emitted_tracks),
        occluded_vru_recall=occ_vru_tp / max(1, total_occ_vru),
        mean_pos_rmse_m=float(np.sqrt(np.mean(np.square(pos_errors)))) if pos_errors else 0.0,
        mean_warning_lead_gain_s=float(safety["mean_warning_lead_time_gain_s"]),
        edie_density_rel_error=float(bias["density_rel_error"]),
        reid_packets_sent=reid_sent,
        compact_packets_sent=compact_sent,
    )
    out: dict[str, Any] = {"metrics": metrics.to_dict(), "safety": safety, "edie_bias": bias}
    if return_timeline:
        out["timeline"] = timeline_frames
        out["rsu_pos_m"] = list(cfg["rsu_pos_m"])
    return out


def evaluate_multi_rsu_corridor_handoff(
    *,
    seeds: tuple[int, ...] = (19, 31, 47),
    rsu_west_range_m: tuple[float, float] = (0.0, 82.0),
    rsu_east_range_m: tuple[float, float] = (64.0, 165.0),
    west_latency_ms: float = 45.0,
    east_latency_ms: float = 75.0,
    packet_drop_rate: float = 0.05,
) -> dict[str, Any]:
    """Evaluate zero-oracle global track continuity across overlapping West/East RSUs + Ego.

    Compares 4 cooperative architectures on the same multi-agent arterial corridor:
      - ``ego_only``: onboard camera only (blind behind transit bus)
      - ``single_rsu_west``: Ego + West RSU only (loses coverage beyond x=82m)
      - ``uncoordinated_rsu_switch``: Ego + disjoint West/East RSUs without cross-sensor fusion
        (hard ID reset whenever an occluded target crosses the RSU boundary)
      - ``cooperative_multi_rsu_fusion``: full zero-oracle ``CooperativeFusionTracker`` fusing
        Ego + West RSU + East RSU with latency compensation and Covariance Intersection
    """
    modes = ("ego_only", "single_rsu_west", "uncoordinated_rsu_switch", "cooperative_multi_rsu_fusion")
    per_mode: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    handoff_lo, handoff_hi = rsu_east_range_m[0], rsu_west_range_m[1]

    for sd in seeds:
        sim = simulate_signalized_corridor(CorridorSceneConfig(seed=int(sd), duration_s=14.0))
        timeline = sim["timeline"]
        dt = float(sim["config"]["dt_s"])
        rng = np.random.default_rng(int(sd) + 991)

        # Pre-generate independent local streams for ego, rsu_west, and rsu_east (disjoint IDs!)
        ego_s: list[list[SensorTrackObservation]] = []
        west_s: list[list[SensorTrackObservation]] = []
        east_s: list[list[SensorTrackObservation]] = []
        west_drops: list[dict[int, float]] = []
        east_drops: list[dict[int, float]] = []

        for frame in timeline:
            t = float(frame["timestamp"])
            ego = frame["ego"]
            eb, wb, eab = [], [], []
            wd, ed = {}, {}
            for ag in frame["agents"]:
                wd[ag.agent_id] = float(rng.random())
                ed[ag.agent_id] = float(rng.random())
                emb = _agent_embedding(ag.agent_id)
                if frame["ego_visible"][ag.agent_id]:
                    d = hypot(ag.x - ego.x, ag.y - ego.y)
                    sig = 0.22 + 0.008 * d
                    eb.append(SensorTrackObservation(
                        sensor_id="ego", local_track_id=100 + ag.agent_id * 13, class_id=ag.class_id,
                        timestamp=t, pos_xy=(ag.x + float(rng.normal(0, sig)), ag.y + float(rng.normal(0, sig))),
                        vel_xy=(ag.vx + float(rng.normal(0, 0.3)), ag.vy + float(rng.normal(0, 0.3))),
                        pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.92,
                        embedding=unit_embedding(emb + rng.normal(0, 0.12, len(emb)).astype(np.float32)),
                    ))
                if rsu_west_range_m[0] <= ag.x <= rsu_west_range_m[1]:
                    sig = 0.20 + 0.003 * abs(ag.x - 45.0)
                    wb.append(SensorTrackObservation(
                        sensor_id="rsu_west", local_track_id=20000 + ag.agent_id * 19, class_id=ag.class_id,
                        timestamp=t, pos_xy=(ag.x + float(rng.normal(0, sig)), ag.y + float(rng.normal(0, sig))),
                        vel_xy=(ag.vx + float(rng.normal(0, 0.25)), ag.vy + float(rng.normal(0, 0.25))),
                        pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.95,
                        embedding=unit_embedding(emb + rng.normal(0, 0.12, len(emb)).astype(np.float32)),
                    ))
                if rsu_east_range_m[0] <= ag.x <= rsu_east_range_m[1]:
                    sig = 0.20 + 0.003 * abs(ag.x - 105.0)
                    eab.append(SensorTrackObservation(
                        sensor_id="rsu_east", local_track_id=70000 + ag.agent_id * 23, class_id=ag.class_id,
                        timestamp=t, pos_xy=(ag.x + float(rng.normal(0, sig)), ag.y + float(rng.normal(0, sig))),
                        vel_xy=(ag.vx + float(rng.normal(0, 0.25)), ag.vy + float(rng.normal(0, 0.25))),
                        pos_cov_2x2=np.eye(2) * (sig ** 2), confidence=0.95,
                        embedding=unit_embedding(emb + rng.normal(0, 0.12, len(emb)).astype(np.float32)),
                    ))
            ego_s.append(eb)
            west_s.append(wb)
            east_s.append(eab)
            west_drops.append(wd)
            east_drops.append(ed)

        def _lagged(stream, drops, idx, lag_ms, t_now):
            t_send = t_now - lag_ms / 1000.0
            if t_send < 0.0:
                return []
            s_idx = min(len(timeline) - 1, max(0, int(np.floor(t_send / dt + 1e-9))))
            delta = t_send - float(timeline[s_idx]["timestamp"])
            out_obs = []
            for o in stream[s_idx]:
                near = min(timeline[s_idx]["agents"], key=lambda a: hypot(a.x - o.pos_xy[0], a.y - o.pos_xy[1]))
                if drops[idx].get(near.agent_id, 1.0) < packet_drop_rate:
                    continue
                out_obs.append(SensorTrackObservation(
                    sensor_id=o.sensor_id, local_track_id=o.local_track_id, class_id=o.class_id,
                    timestamp=t_send,
                    pos_xy=(o.pos_xy[0] + o.vel_xy[0] * delta, o.pos_xy[1] + o.vel_xy[1] * delta),
                    vel_xy=o.vel_xy, pos_cov_2x2=o.pos_cov_2x2, confidence=o.confidence, embedding=o.embedding,
                ))
            return out_obs

        for mode in modes:
            tracker = CooperativeFusionTracker(CooperativeConfig(confirm_hits=1, compensate_latency=True))
            total_gt = tp = fp = fn = idsw = handoff_idsw = 0
            occ_vru_gt = occ_vru_tp = multi_rsu_fused = emitted = 0
            last_gid: dict[int, int] = {}

            for step_idx, frame in enumerate(timeline):
                t = float(frame["timestamp"])
                agents = frame["agents"]
                if mode == "ego_only":
                    fused = tracker.update({"ego": ego_s[step_idx]}, t)
                elif mode == "single_rsu_west":
                    batches = {"ego": ego_s[step_idx]}
                    w_obs = _lagged(west_s, west_drops, step_idx, west_latency_ms, t)
                    if w_obs:
                        batches["rsu_west"] = w_obs
                    fused = tracker.update(batches, t)
                elif mode == "uncoordinated_rsu_switch":
                    # Raw uncoordinated broadcast: pick whichever sensor sees target, keeping raw disjoint IDs!
                    w_obs = _lagged(west_s, west_drops, step_idx, west_latency_ms, t)
                    e_obs = _lagged(east_s, east_drops, step_idx, east_latency_ms, t)
                    fused = []
                    for o in ego_s[step_idx]:
                        fused.append({"global_id": o.local_track_id, "class_id": o.class_id, "pos_xy": o.pos_xy, "sources": ["ego"]})
                    for o in w_obs + e_obs:
                        pred_pos, _, _ = propagate_observation_to_time(o, t)
                        if all(hypot(float(pred_pos[0]) - f["pos_xy"][0], float(pred_pos[1]) - f["pos_xy"][1]) > 2.2 for f in fused):
                            fused.append({"global_id": o.local_track_id, "class_id": o.class_id, "pos_xy": (float(pred_pos[0]), float(pred_pos[1])), "sources": [o.sensor_id]})
                else:
                    batches = {"ego": ego_s[step_idx]}
                    w_obs = _lagged(west_s, west_drops, step_idx, west_latency_ms, t)
                    e_obs = _lagged(east_s, east_drops, step_idx, east_latency_ms, t)
                    if w_obs:
                        batches["rsu_west"] = w_obs
                    if e_obs:
                        batches["rsu_east"] = e_obs
                    fused = tracker.update(batches, t)

                emitted += len(fused)
                multi_rsu_fused += sum(1 for f in fused if len(set(f["sources"])) >= 2)
                total_gt += len(agents)
                cost = np.full((len(agents), len(fused)), np.inf, dtype=np.float64)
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
                    ego_occ = not frame["ego_visible"][ag.agent_id]
                    if ego_occ and ag.class_id in (0, 1):
                        occ_vru_gt += 1
                    if r in m_map:
                        gid = int(fused[m_map[r]]["global_id"])
                        if ego_occ and ag.class_id in (0, 1):
                            occ_vru_tp += 1
                        prev = last_gid.get(ag.agent_id)
                        if prev is not None and prev != gid:
                            idsw += 1
                            if handoff_lo - 5.0 <= ag.x <= handoff_hi + 10.0:
                                handoff_idsw += 1
                        last_gid[ag.agent_id] = gid

            per_mode[mode].append({
                "mota": 1.0 - (fn + fp + idsw) / max(1, total_gt),
                "recall": tp / max(1, total_gt),
                "precision": tp / max(1, tp + fp),
                "id_switches": float(idsw),
                "handoff_zone_id_switches": float(handoff_idsw),
                "occluded_vru_recall": occ_vru_tp / max(1, occ_vru_gt),
                "multi_sensor_fused_fraction": multi_rsu_fused / max(1, emitted),
            })

    summary = []
    for mode in modes:
        items = per_mode[mode]
        row: dict[str, Any] = {"mode": mode, "n_seeds": len(items)}
        for k in items[0]:
            vals = np.array([it[k] for it in items], dtype=np.float64)
            row[k] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary.append(row)

    return {
        "protocol": "drivesense-multi-rsu-handoff-v1",
        "rsu_west_range_m": list(rsu_west_range_m),
        "rsu_east_range_m": list(rsu_east_range_m),
        "handoff_overlap_m": [handoff_lo, handoff_hi],
        "west_latency_ms": west_latency_ms,
        "east_latency_ms": east_latency_ms,
        "packet_drop_rate": packet_drop_rate,
        "summary": summary,
    }


def run_zero_oracle_bandwidth_benchmark(
    *,
    budgets_kbps: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    seeds: tuple[int, ...] = (19, 31, 47),
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
) -> list[dict[str, Any]]:
    """Multi-seed zero-oracle cooperative MOT benchmark across V2X bandwidth budgets."""
    sims = [simulate_signalized_corridor(CorridorSceneConfig(seed=s)) for s in seeds]
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for s_idx, sim in enumerate(sims):
        seed = seeds[s_idx]
        ego = evaluate_zero_oracle_v2i(
            sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=latency_ms, packet_drop_rate=packet_drop_rate), seed=seed,
        )["metrics"]
        grouped.setdefault(("ego_only", 0.0), []).append(ego)
        for bw in budgets_kbps:
            ch = ChannelProfile(bandwidth_kbps=bw, latency_ms=latency_ms, packet_drop_rate=packet_drop_rate, compensate_latency=True)
            for pol in ("full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
                m = evaluate_zero_oracle_v2i(sim, pol, ch, seed=seed)["metrics"]
                grouped.setdefault((pol, bw), []).append(m)

    summary = []
    mean_fields = (
        "actual_bandwidth_kbps", "precision", "recall", "f1", "mota", "id_switches",
        "cross_sensor_fused_fraction", "occluded_vru_recall", "mean_pos_rmse_m",
        "mean_warning_lead_gain_s", "edie_density_rel_error",
    )
    for (pol, bw), items in sorted(grouped.items()):
        row = {"policy": pol, "bandwidth_budget_kbps": bw, "n_seeds": len(items)}
        for f in mean_fields:
            vals = np.array([float(it[f]) for it in items], dtype=np.float64)
            row[f] = float(np.mean(vals))
            row[f"{f}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary.append(row)
    return summary
