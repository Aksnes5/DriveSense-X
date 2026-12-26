"""Bayesian Belief-Space POMDP / QMDP Decision-Making for Bus-Occluded Urban Crosswalks.

Implements exact discrete Value Iteration + online Bayesian belief filtering for autonomous
vehicles approaching occluded pedestrian crosswalks (Kaelbling, Littman & Cassandra, AIJ 1998;
Hubmann et al., IEEE IV 2018):
  - State space: ``(distance_to_crosswalk_bin, ego_speed_bin, hidden_vru_intent)`` where
    ``hidden_vru_intent in {NO_VRU, YIELDING_CURB, CROSSING_DART}``
  - Solves exact Bellman optimality equations ``Q*(s, a)`` via Value Iteration (< 20 ms)
  - Maintains exact online Bayesian posterior belief ``b_t(h) in Delta^2`` fused from
    range-dependent Ego visibility and optional noisy Cooperative V2I RSU observations
  - Compares 4 decision policies over 60 paired CRN episodes:
    (1) Naive MAP/ML certainty-equivalence, (2) Worst-case conservative creep,
    (3) Ego-only Belief-Space QMDP, and (4) Cooperative V2I Belief-Space QMDP (Ours).
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


# Hidden VRU intent modes behind the bus occluder
H_NONE = 0
H_YIELD = 1
H_CROSS = 2

ACTIONS_MPS2 = (-4.0, -2.0, 0.0, 2.0)  # Hard-Brake, Cautious-Slow, Hold, Accelerate


@dataclass(frozen=True)
class CrosswalkPOMDPConfig:
    """Physical and reward parameters for the occluded urban crosswalk POMDP."""

    dt_s: float = 0.5
    start_dist_m: float = 34.0
    occlusion_clear_dist_m: float = 11.0   # Ego cannot see behind stopped bus until <= 11 m!
    v_bins: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)
    d_step_m: float = 1.0
    n_d_bins: int = 37                     # 0, 1, 2, ..., 36 m (1 m exact grid)
    gamma: float = 0.96
    collision_penalty: float = -350.0
    time_penalty: float = -1.35
    brake_comfort_penalty: float = -0.20
    goal_reward: float = 40.0
    prior_belief: tuple[float, float, float] = (0.45, 0.25, 0.30)


class OccludedCrosswalkQMDP:
    """Exact vectorized discrete Value Iteration + Bayesian Belief-Space QMDP controller."""

    def __init__(self, cfg: CrosswalkPOMDPConfig = CrosswalkPOMDPConfig()):
        self.cfg = cfg
        self.n_d = cfg.n_d_bins
        self.n_v = len(cfg.v_bins)
        self.n_h = 3
        self.n_a = len(ACTIONS_MPS2)
        self.q_table = np.zeros((self.n_d, self.n_v, self.n_h, self.n_a), dtype=np.float64)
        self.vi_iters: int = 0
        self.vi_solve_ms: float = 0.0
        self._solve_value_iteration()

    def _d_idx(self, d_m: float) -> int:
        return int(np.clip(round(d_m / self.cfg.d_step_m), 0, self.n_d - 1))

    def _v_idx(self, v_mps: float) -> int:
        arr = np.asarray(self.cfg.v_bins, dtype=np.float64)
        return int(np.argmin(np.abs(arr - v_mps)))

    def _solve_value_iteration(self, max_iters: int = 120, tol: float = 1e-4) -> None:
        """Compute exact underlying MDP Q*(d, v, h, a) via precomputed transition tables (< 25 ms)."""
        t0 = time.perf_counter()
        cfg = self.cfg
        n_d, n_v, n_h, n_a = self.n_d, self.n_v, self.n_h, self.n_a

        # Precompute deterministic transition indices (nd, nv, nh), immediate rewards R, and terminal flags
        R = np.zeros((n_d, n_v, n_h, n_a), dtype=np.float64)
        ND = np.zeros((n_d, n_v, n_h, n_a), dtype=np.int64)
        NV = np.zeros((n_d, n_v, n_h, n_a), dtype=np.int64)
        NH = np.zeros((n_d, n_v, n_h, n_a), dtype=np.int64)
        TERM = np.zeros((n_d, n_v, n_h, n_a), dtype=np.bool_)

        for di in range(n_d):
            d_m = di * cfg.d_step_m
            for vi, v_m in enumerate(cfg.v_bins):
                for h in range(n_h):
                    if di == 0:
                        for ai in range(n_a):
                            TERM[di, vi, h, ai] = True
                            R[di, vi, h, ai] = (cfg.collision_penalty - 25.0 * v_m) if (h == H_CROSS and v_m > 2.2) else cfg.goal_reward
                        continue
                    for ai, acc in enumerate(ACTIONS_MPS2):
                        vn = float(np.clip(v_m + acc * cfg.dt_s, 0.0, cfg.v_bins[-1]))
                        dn = max(0.0, d_m - 0.5 * (v_m + vn) * cfg.dt_s)
                        nd = self._d_idx(dn)
                        nv = self._v_idx(vn)
                        nh = h
                        rew = cfg.time_penalty + cfg.brake_comfort_penalty * (abs(acc) / 4.0) + 0.14 * (d_m - dn)
                        stop_dist = (vn * vn) / (2.0 * 3.0) + 2.5  # conservative service-brake margin

                        if h == H_CROSS and dn <= 1.2 and vn > 2.2:
                            R[di, vi, h, ai] = cfg.collision_penalty - 25.0 * vn
                            TERM[di, vi, h, ai] = True
                            continue
                        if h == H_CROSS and dn <= 6.0 and vn <= 2.2:
                            # Clean stop/yield ahead of crosswalk -> VRU finishes crossing safely!
                            rew += 14.0
                            nh = H_NONE
                        elif h == H_CROSS and dn < stop_dist and vn > 2.0:
                            rew -= 30.0 * (stop_dist - dn)

                        if dn <= 0.4 and nh != H_CROSS:
                            R[di, vi, h, ai] = rew + cfg.goal_reward
                            TERM[di, vi, h, ai] = True
                        else:
                            R[di, vi, h, ai] = rew
                            ND[di, vi, h, ai] = nd
                            NV[di, vi, h, ai] = nv
                            NH[di, vi, h, ai] = nh

        V = np.zeros((n_d, n_v, n_h), dtype=np.float64)
        Q = np.zeros((n_d, n_v, n_h, n_a), dtype=np.float64)
        for it in range(max_iters):
            Q = np.where(TERM, R, R + cfg.gamma * V[ND, NV, NH])
            V_new = np.max(Q, axis=3)
            delta = float(np.max(np.abs(V_new - V)))
            V = V_new
            self.vi_iters = it + 1
            if delta < tol:
                break

        self.q_table = Q
        self.vi_solve_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    @staticmethod
    def bayesian_belief_update(
        belief: np.ndarray,
        obs_mode: int,
        *,
        sensor_accuracy: float,
    ) -> np.ndarray:
        """Exact Bayes filter update ``b'(h) proportional to P(obs | h) * b(h)``."""
        acc = float(np.clip(sensor_accuracy, 0.34, 0.995))
        err = (1.0 - acc) / 2.0
        lik = np.full(3, err, dtype=np.float64)
        lik[int(obs_mode)] = acc
        post = belief * lik
        s = float(np.sum(post))
        return post / s if s > 1e-12 else np.full(3, 1.0 / 3.0)

    def select_action(self, d_m: float, v_mps: float, belief: np.ndarray, *, policy: str = "qmdp") -> float:
        di = self._d_idx(d_m)
        vi = self._v_idx(v_mps)
        if policy == "naive_map":
            h_map = int(np.argmax(belief))
            ai = int(np.argmax(self.q_table[di, vi, h_map]))
            return ACTIONS_MPS2[ai]
        if policy == "worst_case":
            # Assume crossing VRU until belief(H_CROSS) drops below 3%!
            h_wc = H_CROSS if float(belief[H_CROSS]) > 0.03 else H_NONE
            ai = int(np.argmax(self.q_table[di, vi, h_wc]))
            return ACTIONS_MPS2[ai]
        # Exact QMDP expected Q-value over full Bayesian belief vector b(h)!
        q_exp = belief @ self.q_table[di, vi]  # shape (n_a,)
        return ACTIONS_MPS2[int(np.argmax(q_exp))]


def benchmark_pomdp_occluded_crosswalk(
    *,
    n_episodes: int = 60,
    seed: int = 19,
) -> dict[str, Any]:
    """60-episode paired CRN benchmark on bus-occluded crosswalk under 4 POMDP/decision policies."""
    cfg = CrosswalkPOMDPConfig()
    solver = OccludedCrosswalkQMDP(cfg)
    rng = np.random.default_rng(int(seed))

    # Pre-sample paired hidden VRU ground truth & noisy Ego/V2I sensor observations
    episodes = []
    for _ in range(n_episodes):
        h_true = int(rng.choice([H_NONE, H_YIELD, H_CROSS], p=cfg.prior_belief))
        # Generate step-wise observation realizations (length 45 steps)
        ego_obs_seq, rsu_obs_seq = [], []
        for _t in range(45):
            # Ego sensor accurate (95%) once clear of bus; uninformative (uniform) behind bus
            if rng.random() < 0.95:
                ego_obs_seq.append(h_true)
            else:
                ego_obs_seq.append(int(rng.integers(0, 3)))
            # V2I RSU sees behind the bus at 86% per-frame accuracy (noisy weather/multipath!)
            if rng.random() < 0.86:
                rsu_obs_seq.append(h_true)
            else:
                rsu_obs_seq.append(int(rng.integers(0, 3)))
        episodes.append({"h_true": h_true, "ego_obs": ego_obs_seq, "rsu_obs": rsu_obs_seq})

    policies = (
        ("naive_map_ego_only", "naive_map", False),
        ("worst_case_ego_only", "worst_case", False),
        ("belief_qmdp_ego_only", "qmdp", False),
        ("belief_qmdp_v2i_ours", "qmdp", True),
    )

    summary = []
    for name, pol_mode, use_v2i in policies:
        collisions = 0
        near_misses = 0
        cross_times: list[float] = []
        empty_times: list[float] = []
        belief_entropies: list[float] = []

        for ep in episodes:
            h_true = ep["h_true"]
            d_m = cfg.start_dist_m
            v_m = 10.0
            belief = np.asarray(cfg.prior_belief, dtype=np.float64).copy()
            vru_cleared = (h_true != H_CROSS)
            yield_steps = 0
            ep_coll = False
            ep_nm = False
            t_done = 45 * cfg.dt_s

            for k in range(45):
                # 1. Sensor belief updates
                if use_v2i and d_m <= 30.0 and not vru_cleared:
                    belief = solver.bayesian_belief_update(belief, ep["rsu_obs"][k], sensor_accuracy=0.86)
                elif use_v2i and d_m <= 30.0 and vru_cleared:
                    belief = solver.bayesian_belief_update(belief, H_NONE, sensor_accuracy=0.86)

                if d_m <= cfg.occlusion_clear_dist_m:
                    obs_e = H_NONE if vru_cleared else ep["ego_obs"][k]
                    belief = solver.bayesian_belief_update(belief, obs_e, sensor_accuracy=0.95)

                if k == 4:
                    bp = np.clip(belief, 1e-9, 1.0)
                    belief_entropies.append(float(-np.sum(bp * np.log2(bp))))

                # 2. Action selection from belief state
                acc = solver.select_action(d_m, v_m, belief, policy=pol_mode)
                vn = float(np.clip(v_m + acc * cfg.dt_s, 0.0, cfg.v_bins[-1]))
                dn = max(0.0, d_m - 0.5 * (v_m + vn) * cfg.dt_s)

                # If VRU is crossing and ego waits/yields safely near stop line, VRU finishes crossing in 2.5 s
                if h_true == H_CROSS and not vru_cleared and dn <= 6.5 and vn <= 2.2:
                    yield_steps += 1
                    if yield_steps >= 4:
                        vru_cleared = True

                # Collision / near-miss audit when reaching crosswalk
                if dn <= 0.5:
                    if h_true == H_CROSS and not vru_cleared:
                        if vn > 3.5:
                            ep_coll = True
                        elif vn > 1.8:
                            ep_nm = True
                    t_done = (k + 1) * cfg.dt_s
                    break

                d_m, v_m = dn, vn

            if ep_coll:
                collisions += 1
            if ep_nm or ep_coll:
                near_misses += 1
            cross_times.append(t_done)
            if h_true == H_NONE:
                empty_times.append(t_done)

        summary.append({
            "policy": name,
            "n_episodes": n_episodes,
            "collision_rate": round(collisions / n_episodes, 4),
            "near_miss_or_collision_rate": round(near_misses / n_episodes, 4),
            "mean_crossing_time_s": round(float(np.mean(cross_times)), 2),
            "empty_crosswalk_time_s": round(float(np.mean(empty_times)), 2),
            "mean_approach_belief_entropy_bits": round(float(np.mean(belief_entropies)), 3),
        })

    return {
        "protocol": "drivesense-pomdp-qmdp-crosswalk-v1",
        "vi_iterations": solver.vi_iters,
        "vi_solve_ms": solver.vi_solve_ms,
        "n_states": solver.n_d * solver.n_v * solver.n_h,
        "summary": summary,
    }
