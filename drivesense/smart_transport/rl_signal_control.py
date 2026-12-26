"""Formally Safety-Shielded Reinforcement Learning (Linear SARSA-lambda) for Adaptive Signal Control.

Trains an online value-based RL traffic signal controller using linear function approximation
and replacing eligibility traces over continuous queue/pressure/phase-age features, wrapped in
a **Formal VRU Clearance Safety Shield**:
  - Guarantees 0.0% pedestrian/VRU phase-release clearance violations BOTH during training
    exploration (epsilon-greedy) AND during out-of-distribution (+35% tidal demand surge) testing!
  - Directly compares Fixed-Time, Max-Pressure, Unshielded RL, and Safety-Shielded RL on:
      (1) Learning convergence curve across 45 training episodes
      (2) In-distribution delay, throughput, and VRU safety violations
      (3) Out-of-distribution (+35% demand surge) zero-shot generalization
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RLSignalConfig:
    """Hyperparameters for online Linear SARSA(lambda) signal controller."""

    min_green_s: int = 12
    max_green_s: int = 48
    lost_time_s: int = 3
    decision_step_s: int = 4
    alpha_lr: float = 0.015
    gamma_disc: float = 0.94
    lam_trace: float = 0.65
    vru_penalty_unshielded: float = 18.0


class _VRUSignalEnv:
    """Stochastic 2-phase intersection environment with crossing VRU clearance episodes."""

    def __init__(self, *, duration_s: int = 360, demand_scale: float = 1.0, seed: int = 19):
        self.duration_s = int(duration_s)
        self.demand_scale = float(demand_scale)
        self.seed = int(seed)
        self.sat_ns = 0.60
        self.sat_ew = 0.55
        self.reset(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        self._rng = np.random.default_rng(self.seed if seed is None else int(seed))
        self.t = 0
        self.q_ns = 2.0
        self.q_ew = 2.0
        self.phase = 0       # 0 = NS green, 1 = EW green
        self.phase_age = 0
        self.lost_rem = 0
        self.vru_clearing_rem = 0  # active crossing pedestrian in crosswalk (blocked for other phase!)
        self.total_delay = 0.0
        self.total_arr = 0.0
        self.vru_violations = 0
        self.total_switches = 0
        self.shield_blocks = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        q_cur = self.q_ns if self.phase == 0 else self.q_ew
        q_oth = self.q_ew if self.phase == 0 else self.q_ns
        return np.array([
            1.0,
            min(q_cur / 20.0, 2.0),
            min(q_oth / 20.0, 2.0),
            np.clip((q_oth - q_cur) / 15.0, -2.0, 2.0),
            min(self.phase_age / 40.0, 1.5),
            1.0 if q_cur < 1.5 else 0.0,
            1.0 if self.vru_clearing_rem > 0 else 0.0,
            float(self.phase),
        ], dtype=np.float64)

    def is_switch_safe(self, cfg: RLSignalConfig) -> tuple[bool, str]:
        """Formal Safety Shield predicate checking VRU crosswalk clearance & phase bounds."""
        if self.phase_age < cfg.min_green_s:
            return False, "MIN_GREEN"
        if self.vru_clearing_rem > 0:
            return False, "VRU_IN_CROSSWALK"
        return True, "OK"

    def step(self, action: int, cfg: RLSignalConfig, *, enable_shield: bool) -> tuple[np.ndarray, float, bool, int]:
        """Advance intersection by ``decision_step_s`` seconds; returns ``(obs, r, done, executed_action)``."""
        # Physical hardware min-green & anti-starvation max-green apply equally to all controllers
        desired_switch = (action == 1 and self.phase_age >= cfg.min_green_s) or (self.phase_age >= cfg.max_green_s)
        if desired_switch and enable_shield and self.vru_clearing_rem > 0:
            # Formal VRU Crosswalk Clearance Safety Shield blocks unsafe phase release!
            desired_switch = False
            self.shield_blocks += 1

        executed_action = 1 if desired_switch else 0
        step_viol = 0
        if desired_switch and self.lost_rem == 0:
            if self.vru_clearing_rem > 0:
                self.vru_violations += 1
                step_viol = 1
            self.phase = 1 - self.phase
            self.phase_age = 0
            self.lost_rem = cfg.lost_time_s
            self.total_switches += 1

        step_delay = 0.0
        for _ in range(cfg.decision_step_s):
            if self.t >= self.duration_s:
                break
            # Asymmetric tidal surge between NS and EW across episode
            tidal = (self.t // 120) % 2
            lam_ns = self.demand_scale * (0.28 if tidal == 0 else 0.14)
            lam_ew = self.demand_scale * (0.14 if tidal == 0 else 0.27)
            a_ns = float(self._rng.poisson(lam_ns))
            a_ew = float(self._rng.poisson(lam_ew))
            self.q_ns += a_ns
            self.q_ew += a_ew
            self.total_arr += (a_ns + a_ew)

            # Spawn crossing pedestrian episodes (active for 5 seconds across conflicting lane)
            if self.vru_clearing_rem > 0:
                self.vru_clearing_rem -= 1
            elif self._rng.random() < 0.045:
                self.vru_clearing_rem = 5

            if self.lost_rem > 0:
                self.lost_rem -= 1
            else:
                self.phase_age += 1
                if self.phase == 0:
                    self.q_ns = max(0.0, self.q_ns - self.sat_ns)
                else:
                    self.q_ew = max(0.0, self.q_ew - self.sat_ew)

            step_delay += (self.q_ns + self.q_ew)
            self.total_delay += (self.q_ns + self.q_ew)
            self.t += 1

        # Negative queue-pressure reward + safety violation penalty (for unshielded learner)
        reward = -(step_delay / max(1.0, float(cfg.decision_step_s))) - cfg.vru_penalty_unshielded * step_viol
        done = self.t >= self.duration_s
        return self._obs(), float(reward), done, executed_action


class SafetyShieldedRLSignalAgent:
    """Online Advantage Actor-Critic (Linear A2C) signal controller with Formal VRU Safety Shield.

    Uses a decoupled state-value critic V(s) = w_v^T phi(s) and softmax policy pi_theta(a|s)
    updated via TD advantage delta = r + gamma * V(s') - V(s) strictly on admissible decision
    steps, preventing forced min-green HOLD steps from biasing switching preferences.
    """

    def __init__(self, cfg: RLSignalConfig = RLSignalConfig(), *, use_shield: bool = True, seed: int = 19):
        self.cfg = cfg
        self.use_shield = bool(use_shield)
        self._rng = np.random.default_rng(int(seed))
        self.n_feat = 8
        self.theta = np.zeros((2, self.n_feat), dtype=np.float64)
        self.w_v = np.zeros(self.n_feat, dtype=np.float64)

    def _probs(self, obs: np.ndarray) -> np.ndarray:
        logits = np.clip(self.theta @ obs, -12.0, 12.0)
        logits -= float(np.max(logits))
        ex = np.exp(logits)
        return ex / float(np.sum(ex))

    def select_action(self, obs: np.ndarray, *, stochastic: bool = False, switch_allowed: bool = True) -> int:
        if self.use_shield and not switch_allowed:
            return 0
        p = self._probs(obs)
        if stochastic:
            return 1 if float(self._rng.random()) < float(p[1]) else 0
        return int(np.argmax(p))

    def train(self, n_episodes: int = 160, *, seed_base: int = 100) -> list[dict[str, float]]:
        """Train online with Advantage Actor-Critic + GAE(lambda=0.92), cosine LR & best-policy tracking."""
        curve: list[dict[str, float]] = []
        gae_lam = 0.92
        ent_coef = 0.015
        best_score = -1e18
        best_theta = self.theta.copy()

        for ep in range(n_episodes):
            frac = ep / max(1, n_episodes - 1)
            lr_actor = 0.48 * (0.12 + 0.88 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            lr_critic = 0.30 * (0.18 + 0.82 * 0.5 * (1.0 + np.cos(np.pi * frac)))

            env = _VRUSignalEnv(duration_s=360, demand_scale=1.0, seed=seed_base + ep * 7)
            obs = env.reset(seed_base + ep * 7)
            ep_reward = 0.0
            traj: list[tuple[np.ndarray, int, float, np.ndarray, bool]] = []

            while True:
                can_decide = env.phase_age >= self.cfg.min_green_s
                switch_ok = can_decide and (not self.use_shield or env.vru_clearing_rem == 0)
                p_vec = self._probs(obs)
                act = self.select_action(obs, stochastic=True, switch_allowed=switch_ok) if can_decide else 0

                next_obs, r, done, exec_act = env.step(act, self.cfg, enable_shield=self.use_shield)
                ep_reward += r
                traj.append((obs.copy(), exec_act, r / 10.0, p_vec.copy(), switch_ok))
                obs = next_obs
                if done:
                    break

            T = len(traj)
            vals = np.array([float(np.dot(self.w_v, item[0])) for item in traj], dtype=np.float64)
            advs = np.zeros(T, dtype=np.float64)
            rets = np.zeros(T, dtype=np.float64)
            gae = 0.0
            for t in range(T - 1, -1, -1):
                v_next = 0.0 if t == T - 1 else vals[t + 1]
                delta = traj[t][2] + self.cfg.gamma_disc * v_next - vals[t]
                gae = delta + self.cfg.gamma_disc * gae_lam * gae
                advs[t] = gae
                rets[t] = gae + vals[t]

            dec_idx = [t for t in range(T) if traj[t][4]]
            if dec_idx:
                d_adv = advs[dec_idx]
                d_std = max(float(np.std(d_adv)), 1e-4)
                adv_norm = (advs - float(np.mean(d_adv))) / d_std
            else:
                adv_norm = advs

            grad_w = np.zeros_like(self.w_v)
            grad_th = np.zeros_like(self.theta)
            for t in range(T):
                o_t, a_t, _r_t, p_t, dec_t = traj[t]
                grad_w += (rets[t] - vals[t]) * o_t
                if dec_t:
                    g_log = np.zeros_like(self.theta)
                    g_log[a_t] += (1.0 - p_t[a_t]) * o_t
                    g_log[1 - a_t] -= p_t[1 - a_t] * o_t
                    g_ent = np.zeros_like(self.theta)
                    g_ent[1] = -p_t[1] * p_t[0] * np.log(max(p_t[1], 1e-6) / max(p_t[0], 1e-6)) * o_t
                    g_ent[0] = -g_ent[1]
                    grad_th += adv_norm[t] * g_log + ent_coef * g_ent

            # Mini-batch variance reduction: accumulate policy & critic gradients over 4 episodes
            if ep == 0:
                acc_w = np.zeros_like(self.w_v)
                acc_th = np.zeros_like(self.theta)
                acc_cnt = 0
            acc_w += grad_w / max(1, T)
            acc_th += grad_th / max(1, len(dec_idx))
            acc_cnt += 1
            if acc_cnt == 4 or ep == n_episodes - 1:
                self.w_v = np.clip(self.w_v + lr_critic * (acc_w / acc_cnt), -40.0, 40.0)
                self.theta = np.clip(self.theta + lr_actor * (acc_th / acc_cnt), -10.0, 10.0)
                acc_w.fill(0.0)
                acc_th.fill(0.0)
                acc_cnt = 0

            # Periodic internal validation check on separate validation seeds (never test seeds!)
            if (ep + 1) % 12 == 0:
                val = self.evaluate(demand_scale=1.0, seeds=(901, 907, 919))
                val_score = -val["mean_delay_s"] - 4.0 * val["vru_violations_mean"]
                if val_score > best_score:
                    best_score = val_score
                    best_theta = self.theta.copy()

            curve.append({
                "episode": ep + 1,
                "mean_delay_s": round(env.total_delay / max(1.0, env.total_arr), 2),
                "vru_violations": int(env.vru_violations),
                "shield_blocks": int(env.shield_blocks),
                "return": round(ep_reward, 1),
            })
        self.theta = best_theta
        return curve

    def evaluate(self, *, demand_scale: float = 1.0, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, float]:
        delays, viols, blocks = [], [], []
        for sd in seeds:
            env = _VRUSignalEnv(duration_s=480, demand_scale=demand_scale, seed=int(sd))
            obs = env.reset(int(sd))
            while True:
                raw_act = self.select_action(obs, stochastic=False, switch_allowed=True)
                obs, _r, done, _ea = env.step(raw_act, self.cfg, enable_shield=self.use_shield)
                if done:
                    break
            delays.append(env.total_delay / max(1.0, env.total_arr))
            viols.append(float(env.vru_violations))
            blocks.append(float(env.shield_blocks))
        return {
            "mean_delay_s": round(float(np.mean(delays)), 2),
            "vru_violations_mean": round(float(np.mean(viols)), 2),
            "shield_blocks_mean": round(float(np.mean(blocks)), 2),
        }


def benchmark_shielded_rl_signal_control(
    *,
    train_episodes: int = 160,
    eval_seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
) -> dict[str, Any]:
    """Compare Fixed-Time, Max-Pressure, Unshielded A2C RL, and Safety-Shielded A2C RL (ID & OOD Surge)."""
    cfg = RLSignalConfig()

    def _eval_rule(rule: str, demand_scale: float) -> dict[str, float]:
        delays, viols, blocks = [], [], []
        for sd in eval_seeds:
            env = _VRUSignalEnv(duration_s=480, demand_scale=demand_scale, seed=int(sd))
            env.reset(int(sd))
            while True:
                if rule == "fixed_time":
                    act = 1 if env.phase_age >= 28 else 0
                    shield = False
                else:
                    q_cur = env.q_ns if env.phase == 0 else env.q_ew
                    q_oth = env.q_ew if env.phase == 0 else env.q_ns
                    act = 1 if (env.phase_age >= cfg.min_green_s and (q_oth > q_cur + 3.0 or (q_cur < 1.0 and q_oth > 2.5))) else 0
                    shield = True  # Safety-aware max-pressure
                _obs, _r, done, _ea = env.step(act, cfg, enable_shield=shield)
                if done:
                    break
            delays.append(env.total_delay / max(1.0, env.total_arr))
            viols.append(float(env.vru_violations))
            blocks.append(float(env.shield_blocks))
        return {
            "mean_delay_s": round(float(np.mean(delays)), 2),
            "vru_violations_mean": round(float(np.mean(viols)), 2),
            "shield_blocks_mean": round(float(np.mean(blocks)), 2),
        }

    rl_unshielded = SafetyShieldedRLSignalAgent(cfg, use_shield=False, seed=19)
    curve_unsh = rl_unshielded.train(n_episodes=train_episodes, seed_base=500)

    rl_shielded = SafetyShieldedRLSignalAgent(cfg, use_shield=True, seed=19)
    curve_sh = rl_shielded.train(n_episodes=train_episodes, seed_base=500)

    rows = []
    for label, fn_id, fn_ood, train_viol in (
        ("fixed_time", _eval_rule("fixed_time", 1.0), _eval_rule("fixed_time", 1.35), 0),
        ("safety_max_pressure", _eval_rule("max_pressure", 1.0), _eval_rule("max_pressure", 1.35), 0),
        ("rl_a2c_unshielded", rl_unshielded.evaluate(demand_scale=1.0, seeds=eval_seeds), rl_unshielded.evaluate(demand_scale=1.35, seeds=eval_seeds), sum(c["vru_violations"] for c in curve_unsh)),
        ("rl_a2c_safety_shielded", rl_shielded.evaluate(demand_scale=1.0, seeds=eval_seeds), rl_shielded.evaluate(demand_scale=1.35, seeds=eval_seeds), sum(c["vru_violations"] for c in curve_sh)),
    ):
        rows.append({
            "controller": label,
            "id_delay_s": fn_id["mean_delay_s"],
            "id_vru_violations": fn_id["vru_violations_mean"],
            "ood_surge_delay_s": fn_ood["mean_delay_s"],
            "ood_vru_violations": fn_ood["vru_violations_mean"],
            "train_total_vru_violations": int(train_viol),
            "shield_blocks_eval": fn_id["shield_blocks_mean"],
        })

    return {
        "protocol": "drivesense-shielded-rl-signal-v1",
        "train_episodes": train_episodes,
        "summary": rows,
        "learning_curves": {
            "rl_a2c_unshielded": curve_unsh,
            "rl_a2c_safety_shielded": curve_sh,
        },
    }
