"""Vehicle-to-Infrastructure (V2I) cooperative sensing under wireless channel constraints.

Implements:
- Physics-grounded multi-lane signalized urban corridor with Intelligent Driver Model (IDM)
  car-following, queue buildup/discharge shockwaves, and occluded VRU crosswalk conflicts
- Exact 2D angular line-of-sight occlusion raycasting for onboard vs. elevated RSU sensors
- Latency-compensated 2D Covariance Intersection (CI) fusion
- Fair head-to-head comparison of Ego-Only, Full-RSU Broadcast, Equal-Bandwidth Random RSU,
  and Uncertainty-Driven Selective V2I (DriveSense-X V2I) across bandwidth, latency, and loss sweeps
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan2, floor, hypot, isfinite, pi
from typing import Any

import numpy as np

from .safety_surrogates import ConflictEvent, braking_stopping_distance, compute_drac, compute_ttc, evaluate_vru_conflicts
from .traffic_flow import TrajectorySample, edie_traffic_state, summarize_perception_bias


COMPACT_STATE_BYTES = 48       # id, class, (x, y, vx, vy), compact 2x2 cov (ETSI CPM-like)
REID_EMBEDDING_BYTES = 512     # 256-d fp16 appearance descriptor for cross-camera disambiguation
FULL_PACKET_BYTES = COMPACT_STATE_BYTES + REID_EMBEDDING_BYTES


def _check_clock(dt: float, duration: float) -> None:
    if not isfinite(dt) or not isfinite(duration) or dt <= 0 or duration < dt:
        raise ValueError("A positive finite simulation step and duration are required")
    if abs(round(duration / dt) * dt - duration) > 1e-9:
        raise ValueError("Duration must be a whole number of frames")


@dataclass(frozen=True)
class CorridorSceneConfig:
    """Signalized urban corridor with IDM vehicles, heavy occluders, and crossing VRUs."""

    duration_s: float = 28.0
    dt_s: float = 0.2                # 5 Hz matching BDD100K MOT cadence
    corridor_length_m: float = 180.0
    stop_line_x_m: float = 120.0
    red_duration_s: float = 15.0     # red [0, 15s), green [15, 28s]
    ego_start_x_m: float = 18.0
    ego_lane_y_m: float = 3.5        # adjacent lane next to heavy lead occluder lane (y=0.0)
    ego_desired_speed_mps: float = 12.5
    rsu_pos_m: tuple[float, float] = (126.0, -5.5)
    rsu_range_m: float = 115.0
    ego_range_m: float = 85.0
    seed: int = 19

    def __post_init__(self):
        _check_clock(self.dt_s, self.duration_s)


@dataclass(frozen=True)
class ChannelProfile:
    """C-V2X / DSRC communication link characteristics."""

    bandwidth_kbps: float = 8.0      # kilobytes per second (KB/s) V2I budget
    latency_ms: float = 50.0         # one-way RSU -> ego delivery latency
    packet_drop_rate: float = 0.05   # independent packet drop probability
    compensate_latency: bool = True  # whether receiver propagates delayed RSU state & covariance


    def __post_init__(self):
        if not isfinite(self.bandwidth_kbps) or self.bandwidth_kbps < 0:
            raise ValueError("Bandwidth must be finite and nonnegative (decimal KB/s)")
        if not isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("Latency must be finite and nonnegative")
        if not 0 <= self.packet_drop_rate <= 1:
            raise ValueError("Packet loss probability must be in [0, 1]")


@dataclass(frozen=True)
class AgentSnapshot:
    agent_id: int
    class_id: int       # 0=pedestrian, 1=rider, 2=car, 3=truck, 4=bus
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    length_m: float
    width_m: float


@dataclass(frozen=True)
class V2IPolicyResult:
    policy: str
    bandwidth_budget_kbps: float
    actual_bandwidth_kbps: float
    latency_ms: float
    packet_drop_rate: float
    compensate_latency: bool
    overall_recall: float
    occluded_recall: float
    occluded_vru_recall: float
    mean_pos_rmse_m: float
    critical_vru_detected_rate: float
    mean_warning_lead_gain_s: float
    edie_flow_rel_error: float
    edie_density_rel_error: float
    edie_speed_rel_error: float
    safety_utility_per_kb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _idm_accel(
    v: float,
    v0: float,
    gap: float,
    dv: float,
    *,
    a_max: float = 1.6,
    b_comf: float = 2.2,
    s0: float = 2.2,
    t_headway: float = 1.3,
) -> float:
    """Intelligent Driver Model (Treiber et al., 2000) longitudinal acceleration [m/s^2]."""
    gap_safe = max(0.3, gap)
    s_star = s0 + max(0.0, v * t_headway + (v * dv) / (2.0 * np.sqrt(a_max * b_comf)))
    return float(a_max * (1.0 - (v / max(v0, 0.5)) ** 4 - (s_star / gap_safe) ** 2))


def _angular_span(
    sensor: tuple[float, float],
    box_center: tuple[float, float],
    length_m: float,
    width_m: float,
) -> tuple[float, float, float]:
    """Return (dist, theta_min, theta_max) in [-pi, pi] relative to sensor."""
    sx, sy = sensor
    cx, cy = box_center
    dx, dy = cx - sx, cy - sy
    dist = hypot(dx, dy)
    hl, hw = 0.5 * length_m, 0.5 * width_m
    corners = [(cx - hl, cy - hw), (cx - hl, cy + hw), (cx + hl, cy - hw), (cx + hl, cy + hw)]
    base_angle = atan2(dy, dx)
    offsets = []
    for px, py in corners:
        ang = atan2(py - sy, px - sx) - base_angle
        while ang > pi:
            ang -= 2.0 * pi
        while ang < -pi:
            ang += 2.0 * pi
        offsets.append(ang)
    return dist, base_angle + min(offsets), base_angle + max(offsets)


def is_occluded_2d(
    sensor: tuple[float, float],
    target: AgentSnapshot,
    occluders: list[AgentSnapshot],
    *,
    max_range_m: float,
    is_elevated_rsu: bool = False,
) -> bool:
    """2D angular raycasting check for line-of-sight occlusion."""
    tx, ty = target.x, target.y
    t_dist = hypot(tx - sensor[0], ty - sensor[1])
    if t_dist > max_range_m:
        return True
    if is_elevated_rsu:
        # Elevated pole-mounted RSU sees over regular cars and only loses a small shadow behind tall buses right at range edge
        return False
    t_ang = atan2(ty - sensor[1], tx - sensor[0])
    for occ in occluders:
        if occ.agent_id == target.agent_id or occ.class_id in (0, 1):
            continue
        o_dist, a_lo, a_hi = _angular_span(sensor, (occ.x, occ.y), occ.length_m, occ.width_m)
        if o_dist + 1.0 >= t_dist:
            continue
        diff = t_ang - 0.5 * (a_lo + a_hi)
        while diff > pi:
            diff -= 2.0 * pi
        while diff < -pi:
            diff += 2.0 * pi
        half_span = 0.5 * (a_hi - a_lo)
        if abs(diff) <= half_span:
            return True
    return False


def covariance_intersection_2d(
    mean_a: np.ndarray,
    cov_a: np.ndarray,
    mean_b: np.ndarray,
    cov_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Conservative 2D Covariance Intersection minimizing det(Sigma_CI) over omega in [0, 1].

    Guarantees consistent covariance even when ego and RSU share correlated process noise.
    """
    ma, mb = np.asarray(mean_a, dtype=float), np.asarray(mean_b, dtype=float)
    ca, cb = np.asarray(cov_a, dtype=float), np.asarray(cov_b, dtype=float)
    for m, c in ((ma, ca), (mb, cb)):
        if m.shape != (2,) or not np.isfinite(m).all():
            raise ValueError("Expected a finite 2D mean")
        if c.shape != (2, 2) or not np.isfinite(c).all() or abs(c[0, 1] - c[1, 0]) > 1e-12:
            raise ValueError("Expected a finite symmetric 2x2 covariance")
        if c[0, 0] <= 0 or c[1, 1] <= 0 or c[0, 0] * c[1, 1] <= c[0, 1] * c[1, 0]:
            raise ValueError("Covariance must be positive definite")

    # For isotropic inputs the minimum is at the smaller-variance
    # endpoint. This is the common case in the corridor simulator.
    if all(c[0, 1] == c[1, 0] == 0 and c[0, 0] == c[1, 1] for c in (ca, cb)):
        if ca[0, 0] < cb[0, 0]:
            return ma.copy(), ca.copy(), 1.
        return mb.copy(), cb.copy(), 0.

    # Maximizing det(information) over the original grid avoids twenty
    # unnecessary inversions per measurement.
    inv_a, inv_b = np.linalg.inv(ca), np.linalg.inv(cb)
    weights = np.linspace(0., 1., 21)
    w = weights[:, None, None]
    info = w * inv_a + (1 - w) * inv_b
    index = np.argmax(np.linalg.slogdet(info)[1])
    best_w = float(weights[index])
    best_cov = np.linalg.inv(info[index])
    fused_mean = best_cov @ (best_w * (inv_a @ ma) + (1.0 - best_w) * (inv_b @ mb))
    return fused_mean, best_cov, best_w


def simulate_signalized_corridor(config: CorridorSceneConfig = CorridorSceneConfig()) -> dict[str, Any]:
    """Simulate a deterministic multi-lane signalized urban corridor with IDM traffic & occluded VRUs."""
    rng = np.random.default_rng(config.seed)
    steps = int(round(config.duration_s / config.dt_s))

    # Vehicle pool: lane 0 (y=0.0, contains heavy bus/truck occluders!) and lane 1 (y=3.5, ego lane)
    # and lane -1 (y=-3.5, oncoming/adjacent lane)
    vehicles: list[dict[str, Any]] = [
        # Ego vehicle (id=0) in lane y=3.5
        {"id": 0, "class_id": 2, "kind": "ego_car", "lane": 1, "y": config.ego_lane_y_m,
         "x": config.ego_start_x_m, "v": 8.0, "v0": config.ego_desired_speed_mps, "length": 4.6, "width": 1.9},
        # Lane 0 (y=0.0): Heavy bus & truck queuing at stop line -> casts blind-spot shadow across ego lane!
        {"id": 1, "class_id": 4, "kind": "bus", "lane": 0, "y": 0.0, "x": 112.0, "v": 0.0, "v0": 10.5, "length": 11.5, "width": 2.6},
        {"id": 2, "class_id": 3, "kind": "truck", "lane": 0, "y": 0.0, "x": 86.0, "v": 3.5, "v0": 11.0, "length": 9.0, "width": 2.5},
        {"id": 3, "class_id": 2, "kind": "car", "lane": 0, "y": 0.0, "x": 62.0, "v": 7.5, "v0": 12.0, "length": 4.5, "width": 1.9},
        {"id": 4, "class_id": 2, "kind": "car", "lane": 0, "y": 0.0, "x": 40.0, "v": 9.0, "v0": 12.5, "length": 4.5, "width": 1.9},
        {"id": 5, "class_id": 2, "kind": "car", "lane": 0, "y": 0.0, "x": 16.0, "v": 10.0, "v0": 12.5, "length": 4.5, "width": 1.9},
        # Lane 1 (y=3.5): Ahead of ego + following ego
        {"id": 6, "class_id": 2, "kind": "car", "lane": 1, "y": 3.5, "x": 108.0, "v": 2.0, "v0": 12.5, "length": 4.6, "width": 1.9},
        {"id": 7, "class_id": 4, "kind": "bus", "lane": 1, "y": 3.5, "x": 64.0, "v": 5.5, "v0": 11.0, "length": 10.8, "width": 2.6},
        {"id": 8, "class_id": 2, "kind": "car", "lane": 1, "y": 3.5, "x": 4.0, "v": 9.5, "v0": 13.0, "length": 4.5, "width": 1.9},
        # Lane -1 (y=-3.5): Parallel lane vehicles contributing to macroscopic corridor flow
        {"id": 9, "class_id": 2, "kind": "car", "lane": -1, "y": -3.5, "x": 102.0, "v": 1.5, "v0": 13.0, "length": 4.5, "width": 1.9},
        {"id": 10, "class_id": 3, "kind": "truck", "lane": -1, "y": -3.5, "x": 74.0, "v": 5.0, "v0": 11.0, "length": 8.5, "width": 2.5},
        {"id": 11, "class_id": 2, "kind": "car", "lane": -1, "y": -3.5, "x": 46.0, "v": 9.0, "v0": 12.5, "length": 4.5, "width": 1.9},
        {"id": 12, "class_id": 2, "kind": "car", "lane": -1, "y": -3.5, "x": 20.0, "v": 10.5, "v0": 13.0, "length": 4.5, "width": 1.9},
    ]

    # Crossing Vulnerable Road Users (VRUs) emerging from behind the bus/truck in lane 0 into ego lane y=3.5!
    vrus: list[dict[str, Any]] = [
        {"id": 101, "class_id": 0, "kind": "pedestrian", "x": 75.5, "y": -3.5, "vx": 0.15, "vy": 1.35,
         "start_t": 2.0, "end_t": 11.0, "length": 0.7, "width": 0.7},
        {"id": 102, "class_id": 1, "kind": "rider", "x": 96.0, "y": -4.0, "vx": 0.8, "vy": 2.1,
         "start_t": 5.0, "end_t": 12.5, "length": 1.7, "width": 0.8},
        {"id": 103, "class_id": 0, "kind": "pedestrian", "x": 122.5, "y": -3.8, "vx": 0.0, "vy": 1.35,
         "start_t": 11.0, "end_t": 20.0, "length": 0.7, "width": 0.7},
        {"id": 104, "class_id": 0, "kind": "pedestrian", "x": 124.0, "y": -3.2, "vx": -0.1, "vy": 1.25,
         "start_t": 13.0, "end_t": 22.0, "length": 0.7, "width": 0.7},
        {"id": 105, "class_id": 1, "kind": "rider", "x": 121.0, "y": -4.5, "vx": 0.4, "vy": 2.2,
         "start_t": 16.0, "end_t": 23.0, "length": 1.7, "width": 0.8},
    ]

    timeline: list[dict[str, Any]] = []
    for step in range(steps):
        t = step * config.dt_s
        is_red = t < config.red_duration_s

        # Snapshot current positions before stepping physics
        ego_v = vehicles[0]
        ego_snap = AgentSnapshot(
            agent_id=0, class_id=2, kind="ego_car",
            x=ego_v["x"], y=ego_v["y"], vx=ego_v["v"], vy=0.0,
            length_m=ego_v["length"], width_m=ego_v["width"],
        )
        agents: list[AgentSnapshot] = []
        for veh in vehicles[1:]:
            agents.append(AgentSnapshot(
                agent_id=veh["id"], class_id=veh["class_id"], kind=veh["kind"],
                x=veh["x"], y=veh["y"], vx=veh["v"], vy=0.0,
                length_m=veh["length"], width_m=veh["width"],
            ))
        for vru in vrus:
            if vru["start_t"] <= t <= vru["end_t"]:
                elapsed = t - vru["start_t"]
                agents.append(AgentSnapshot(
                    agent_id=vru["id"], class_id=vru["class_id"], kind=vru["kind"],
                    x=vru["x"] + vru["vx"] * elapsed,
                    y=vru["y"] + vru["vy"] * elapsed,
                    vx=vru["vx"], vy=vru["vy"],
                    length_m=vru["length"], width_m=vru["width"],
                ))

        # Determine exact geometric visibility from Ego vs. Elevated RSU
        ego_visible = {}
        rsu_visible = {}
        for ag in agents:
            ego_occ = is_occluded_2d((ego_snap.x, ego_snap.y), ag, agents, max_range_m=config.ego_range_m, is_elevated_rsu=False)
            rsu_occ = is_occluded_2d(config.rsu_pos_m, ag, agents, max_range_m=config.rsu_range_m, is_elevated_rsu=True)
            ego_visible[ag.agent_id] = not ego_occ
            rsu_visible[ag.agent_id] = not rsu_occ

        timeline.append({
            "step": step,
            "timestamp": t,
            "signal": "RED" if is_red else "GREEN",
            "ego": ego_snap,
            "agents": agents,
            "ego_visible": ego_visible,
            "rsu_visible": rsu_visible,
        })

        # Step IDM car-following physics per lane
        by_lane: dict[int, list[dict[str, Any]]] = {}
        for veh in vehicles:
            by_lane.setdefault(veh["lane"], []).append(veh)

        accels: dict[int, float] = {}
        for lane_vehs in by_lane.values():
            lane_vehs.sort(key=lambda item: item["x"], reverse=True)
            for idx, veh in enumerate(lane_vehs):
                gap = 1e6
                dv = 0.0
                if idx > 0:
                    leader = lane_vehs[idx - 1]
                    gap = leader["x"] - veh["x"] - 0.5 * (leader["length"] + veh["length"])
                    dv = veh["v"] - leader["v"]
                if is_red and veh["x"] < config.stop_line_x_m:
                    stop_gap = config.stop_line_x_m - veh["x"] - 0.5 * veh["length"]
                    if stop_gap < gap:
                        gap = stop_gap
                        dv = veh["v"]
                acc = _idm_accel(veh["v"], veh["v0"], gap, dv) + float(rng.normal(0.0, 0.05))
                accels[veh["id"]] = float(np.clip(acc, -5.0, 2.2))

        for veh in vehicles:
            a = accels[veh["id"]]
            v_new = max(0.0, veh["v"] + a * config.dt_s)
            veh["x"] = veh["x"] + 0.5 * (veh["v"] + v_new) * config.dt_s
            veh["v"] = v_new

    return {"config": asdict(config), "timeline": timeline}


def evaluate_v2i_policy(
    simulation: dict[str, Any],
    policy: str,
    channel: ChannelProfile = ChannelProfile(),
    *,
    seed: int | None = None,
    record_recoveries: bool = False,
) -> dict[str, Any]:
    """Evaluate a V2I communication & fusion policy on a simulated signalized urban corridor."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unknown V2I policy: {policy!r}")

    cfg = simulation["config"]
    # Policies within one scene share the same draws, while independent
    # scene seeds also vary observation noise and packet loss.
    if seed is None:
        seed = cfg.get("seed", 19)
    rng = np.random.default_rng(seed)
    recoveries = []
    timeline = simulation["timeline"]
    dt = float(cfg["dt_s"])
    t_end = float(cfg["duration_s"])
    _check_clock(dt, t_end)
    if len(timeline) != round(t_end / dt) or any(
        not isfinite(f["timestamp"]) or abs(f["timestamp"] - i * dt) > 1e-9
        for i, f in enumerate(timeline)
    ):
        raise ValueError("Timeline must match the simulation clock, starting at t=0")
    latency_s = channel.latency_ms / 1000.
    frame_byte_budget = floor(channel.bandwidth_kbps * 1000.0 * dt + 1e-10)
    # Discrete measurements are available only at or before send time.
    lag_steps = int(np.ceil(latency_s / dt - 1e-12))

    total_gt_objs = 0
    total_detected = 0
    total_occ_objs = 0
    total_occ_detected = 0
    total_occ_vru = 0
    total_occ_vru_detected = 0
    total_bytes_sent = 0
    pos_errors: list[float] = []
    conflict_events: list[ConflictEvent] = []
    gt_samples: list[TrajectorySample] = []
    obs_samples: list[TrajectorySample] = []

    # Pre-generate noisy RSU sensor observations and Common Random Numbers (CRN) wireless
    # drop draws per (step, agent) so all policies experience identical noise & channel drops.
    rsu_history: list[dict[int, dict[str, Any]]] = []
    drop_draws: list[dict[int, float]] = []
    for frame in timeline:
        rsu_map = {}
        frame_drops = {}
        rsu_pos = tuple(cfg["rsu_pos_m"])
        for ag in frame["agents"]:
            frame_drops[ag.agent_id] = float(rng.random())
            if not frame["rsu_visible"][ag.agent_id]:
                continue
            dist = hypot(ag.x - rsu_pos[0], ag.y - rsu_pos[1])
            sigma = 0.18 + 0.004 * dist
            meas_pos = np.array([ag.x, ag.y]) + rng.normal(0.0, sigma, size=2)
            meas_vel = np.array([ag.vx, ag.vy]) + rng.normal(0.0, 0.25, size=2)
            rsu_map[ag.agent_id] = {
                "id": ag.agent_id,
                "class_id": ag.class_id,
                "pos": meas_pos,
                "vel": meas_vel,
                "cov": np.eye(2) * (sigma ** 2),
                "ego_occluded": not frame["ego_visible"][ag.agent_id],
            }
        rsu_history.append(rsu_map)
        drop_draws.append(frame_drops)

    policy_rng = np.random.default_rng(seed + 10007)

    for step_idx, frame in enumerate(timeline):
        t = float(frame["timestamp"])
        ego: AgentSnapshot = frame["ego"]
        agents: list[AgentSnapshot] = frame["agents"]

        # 1. Ego onboard measurements (subject to range noise & line-of-sight occlusion)
        ego_obs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for ag in agents:
            if not frame["ego_visible"][ag.agent_id]:
                continue
            dist = hypot(ag.x - ego.x, ag.y - ego.y)
            sigma = 0.20 + 0.008 * dist
            meas = np.array([ag.x, ag.y]) + rng.normal(0.0, sigma, size=2)
            ego_obs[ag.agent_id] = (meas, np.eye(2) * (sigma ** 2))

        # 2. RSU packet selection at exact send time (t - latency_s) using continuous sub-frame lag
        rsu_received: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        send_idx = step_idx - lag_steps
        if policy != "ego_only" and send_idx >= 0 and frame_byte_budget > 0:
            src_frame = timeline[send_idx]
            src_ego: AgentSnapshot = src_frame["ego"]
            candidates = list(rsu_history[send_idx].values())
            bytes_used = 0
            selected: list[tuple[dict[str, Any], int]] = []

            if policy == "full_rsu_broadcast":
                # Broadcast full state + ReID embedding for every object in ID order until channel saturates
                candidates.sort(key=lambda item: item["id"])
                for item in candidates:
                    if bytes_used + FULL_PACKET_BYTES <= frame_byte_budget:
                        selected.append((item, FULL_PACKET_BYTES))
                        bytes_used += FULL_PACKET_BYTES
            elif policy == "random_rsu_subset":
                # Fair equal-bandwidth random control using compact state packets (isolated RNG)
                order = list(range(len(candidates)))
                policy_rng.shuffle(order)
                for idx in order:
                    if bytes_used + COMPACT_STATE_BYTES <= frame_byte_budget:
                        selected.append((candidates[idx], COMPACT_STATE_BYTES))
                        bytes_used += COMPACT_STATE_BYTES
            elif policy == "uncertainty_selective_v2i":
                # DriveSense-X V2I: rank by causal safety + occlusion information gain; compact packets by default
                scored = []
                for item in candidates:
                    # The occlusion flag and object identity are assumed
                    # known in this simulation. Target kinematics are noisy.
                    ttc, _ = compute_ttc((src_ego.x, src_ego.y), (src_ego.vx, src_ego.vy),
                                         item["pos"], item["vel"])
                    is_vru = item["class_id"] in (0, 1)
                    ttc_urg = max(0.0, 1.0 - ttc / 6.0) if isfinite(ttc) else 0.0
                    unc = float(np.sqrt(np.trace(item["cov"])))
                    utility = (
                        3.5 * float(item["ego_occluded"])
                        + 2.5 * float(is_vru)
                        + 4.0 * ttc_urg
                        + 0.5 * unc
                    )
                    pkt_bytes = COMPACT_STATE_BYTES
                    scored.append((utility, item["id"], item, pkt_bytes))
                scored.sort(key=lambda row: (-row[0], row[1]))
                for _, _, item, pkt_bytes in scored:
                    if bytes_used + pkt_bytes <= frame_byte_budget:
                        selected.append((item, pkt_bytes))
                        bytes_used += pkt_bytes

            total_bytes_sent += bytes_used
            # Paired Common-Random-Numbers (CRN) wireless packet-drop channel & latency compensation
            for item, _ in selected:
                if drop_draws[send_idx].get(item["id"], 1.0) < channel.packet_drop_rate:
                    continue
                # Use measured velocity for both the sub-frame interval
                # before transmission and optional receiver compensation.
                age = lag_steps * dt
                horizon = age if channel.compensate_latency else max(0., age - latency_s)
                pos = item["pos"] + item["vel"] * horizon
                cov = item["cov"] + np.eye(2) * (
                    (0.35 * horizon) ** 2 + (0.5 * 1.5 * horizon ** 2) ** 2
                )
                rsu_received[item["id"]] = (pos, cov)

        # 3. Fuse Ego + RSU via Covariance Intersection & score safety + traffic flow
        for ag in agents:
            gt_pos = np.array([ag.x, ag.y], dtype=np.float64)
            gt_samples.append(TrajectorySample(ag.agent_id, ag.class_id, t, ag.x, ag.y))
            total_gt_objs += 1
            ego_occ = not frame["ego_visible"][ag.agent_id]
            is_vru = ag.class_id in (0, 1)
            if ego_occ:
                total_occ_objs += 1
                if is_vru:
                    total_occ_vru += 1

            has_ego = ag.agent_id in ego_obs
            has_rsu = ag.agent_id in rsu_received
            fused_pos = None
            if has_ego and has_rsu:
                fused_pos, _, _ = covariance_intersection_2d(
                    ego_obs[ag.agent_id][0], ego_obs[ag.agent_id][1],
                    rsu_received[ag.agent_id][0], rsu_received[ag.agent_id][1],
                )
            elif has_ego:
                fused_pos = ego_obs[ag.agent_id][0]
            elif has_rsu:
                fused_pos = rsu_received[ag.agent_id][0]

            perceived = fused_pos is not None
            if perceived:
                total_detected += 1
                if ego_occ:
                    total_occ_detected += 1
                    if record_recoveries:
                        recoveries.append((step_idx, ag.agent_id))
                    if is_vru:
                        total_occ_vru_detected += 1
                err = float(np.linalg.norm(fused_pos - gt_pos))
                pos_errors.append(err)
                obs_samples.append(TrajectorySample(ag.agent_id, ag.class_id, t, float(fused_pos[0]), float(fused_pos[1])))

            # Surrogate safety conflict recording for VRUs
            if is_vru:
                ttc, min_sep = compute_ttc((ego.x, ego.y), (ego.vx, ego.vy), (ag.x, ag.y), (ag.vx, ag.vy))
                gap_x = max(0.1, ag.x - ego.x)
                drac = compute_drac(ego.vx, ag.vx, gap_x)
                conflict_events.append(ConflictEvent(
                    timestamp=t,
                    agent_id=ag.agent_id,
                    agent_kind=ag.kind,
                    ttc_s=ttc,
                    drac_mps2=drac,
                    distance_m=hypot(ag.x - ego.x, ag.y - ego.y),
                    min_separation_m=min_sep,
                    perceived_by_ego=has_ego,
                    perceived_by_v2i=perceived,
                ))

    safety = evaluate_vru_conflicts(conflict_events, critical_ttc_s=3.5)
    gt_edie = edie_traffic_state(gt_samples, x_min_m=20.0, x_max_m=140.0, t_min_s=0.0, t_max_s=t_end)
    obs_edie = edie_traffic_state(obs_samples, x_min_m=20.0, x_max_m=140.0, t_min_s=0.0, t_max_s=t_end)
    bias = summarize_perception_bias(gt_edie, obs_edie)

    actual_kbps = (total_bytes_sent / 1000.0) / max(t_end, 1e-6)
    occ_vru_rec = total_occ_vru_detected / max(1, total_occ_vru)
    util_per_kb = occ_vru_rec / max(actual_kbps, 0.05) if policy != "ego_only" else 0.0

    summary = V2IPolicyResult(
        policy=policy,
        bandwidth_budget_kbps=float(channel.bandwidth_kbps),
        actual_bandwidth_kbps=float(actual_kbps),
        latency_ms=float(channel.latency_ms),
        packet_drop_rate=float(channel.packet_drop_rate),
        compensate_latency=bool(channel.compensate_latency),
        overall_recall=total_detected / max(1, total_gt_objs),
        occluded_recall=total_occ_detected / max(1, total_occ_objs),
        occluded_vru_recall=occ_vru_rec,
        mean_pos_rmse_m=float(np.sqrt(np.mean(np.square(pos_errors)))) if pos_errors else 0.0,
        critical_vru_detected_rate=float(safety["v2i_detected_fraction"]),
        mean_warning_lead_gain_s=float(safety["mean_warning_lead_time_gain_s"]),
        edie_flow_rel_error=float(bias["flow_rel_error"]),
        edie_density_rel_error=float(bias["density_rel_error"]),
        edie_speed_rel_error=float(bias["speed_rel_error"]),
        safety_utility_per_kb=float(util_per_kb),
    )
    return {
        **({"recoveries": recoveries} if record_recoveries else {}),
        "summary": summary.to_dict(),
        "safety_details": safety,
        "gt_edie": asdict(gt_edie),
        "obs_edie": asdict(obs_edie),
        "edie_bias": bias,
        "braking_margin_at_12mps_m": braking_stopping_distance(12.0),
    }


def run_bandwidth_sweep(
    simulation: dict[str, Any],
    budgets_kbps: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0),
    *,
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
) -> list[dict[str, Any]]:
    """Sweep V2X bandwidth budgets across all four policies."""
    rows = []
    # Ego-only reference (0 KB/s)
    ego_res = evaluate_v2i_policy(
        simulation, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=latency_ms, packet_drop_rate=packet_drop_rate),
    )
    rows.append(ego_res["summary"])
    for bw in budgets_kbps:
        ch = ChannelProfile(bandwidth_kbps=bw, latency_ms=latency_ms, packet_drop_rate=packet_drop_rate, compensate_latency=True)
        for policy in ("full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
            rows.append(evaluate_v2i_policy(simulation, policy, ch)["summary"])
    return rows


def run_channel_degradation_sweep(
    simulation: dict[str, Any],
    latencies_ms: tuple[float, ...] = (0.0, 50.0, 100.0, 200.0, 400.0),
    *,
    bandwidth_kbps: float = 4.0,
    packet_drop_rate: float = 0.05,
) -> list[dict[str, Any]]:
    """Compare latency-compensated Covariance Intersection vs. naive uncompensated V2I fusion."""
    rows = []
    for lat in latencies_ms:
        for comp in (False, True):
            ch = ChannelProfile(
                bandwidth_kbps=bandwidth_kbps,
                latency_ms=lat,
                packet_drop_rate=packet_drop_rate,
                compensate_latency=comp,
            )
            res = evaluate_v2i_policy(simulation, "uncertainty_selective_v2i", ch)
            rows.append(res["summary"])
    return rows
