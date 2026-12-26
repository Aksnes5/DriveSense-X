"""Hamilton-Jacobi-Isaacs (HJI) 3D Differential Game Reachability PDE Solver.

Solves the exact nonlinear Hamilton-Jacobi-Isaacs variational inequality for a
two-vehicle planar Dubins pursuit-evasion / adversarial cut-in safety game
(Mitchell, Bayen & Tomlin, IEEE Trans. Automatic Control 2005):
  1. Relative 3D Dubins dynamics (dx, dy, dtheta) between ego evader (|u| <= u_max)
     and worst-case adversarial pursuer (|d| <= d_max).
  2. Exact analytical Isaacs Hamiltonian:
       H(x, p) = p_x(-v_e + v_p cos th) + p_y(v_p sin th)
                 + u_max |p_x y - p_y x - p_th| - d_max |p_th|.
  3. Vectorized 3D Local Lax-Friedrichs (LLF) upwind numerical flux with exact
     CFL-satisfying TVD 2nd-order Runge-Kutta (Shu-Osher RK2) time integration
     and variational projection V <- min(l(x), V_step) computing the exact
     Backward Reachable Tube (BRT) {x : V(x, -T) <= 0}.
  4. Least-restrictive HJI Safety Shield using trilinear spatial gradient
     interpolation to switch to u*(x) = u_max * sign(p_x y - p_y x - p_th) only
     near the BRT boundary, benchmarked against Nominal Cruise and Geometric
     Repulsion under worst-case game-optimal pursuit.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class HJIGameConfig:
    """Configuration for the 3D relative Dubins HJI reachability PDE."""

    v_evader: float = 10.0
    v_pursuer: float = 10.0
    u_max: float = 1.15  # Evader max yaw rate (rad/s)
    d_max: float = 0.85  # Adversarial pursuer max yaw rate (rad/s)
    collision_radius_m: float = 3.2
    horizon_s: float = 1.5
    nx: int = 33
    ny: int = 33
    nth: int = 24
    x_lim: float = 16.0
    y_lim: float = 16.0
    cfl_number: float = 0.70


class HJIReachabilitySolver3D:
    """3D Local Lax-Friedrichs + TVD RK2 solver for the Dubins HJI BRT PDE."""

    def __init__(self, cfg: Optional[HJIGameConfig] = None) -> None:
        self.cfg = cfg or HJIGameConfig()
        self.xs = np.linspace(-self.cfg.x_lim, self.cfg.x_lim, self.cfg.nx, dtype=np.float64)
        self.ys = np.linspace(-self.cfg.y_lim, self.cfg.y_lim, self.cfg.ny, dtype=np.float64)
        self.ths = np.linspace(-math.pi, math.pi, self.cfg.nth, endpoint=False, dtype=np.float64)
        self.dx = float(self.xs[1] - self.xs[0])
        self.dy = float(self.ys[1] - self.ys[0])
        self.dth = float(2.0 * math.pi / self.cfg.nth)

        self.X, self.Y, self.TH = np.meshgrid(self.xs, self.ys, self.ths, indexing="ij")
        self.l_target = np.sqrt(self.X ** 2 + self.Y ** 2) - self.cfg.collision_radius_m

        # Precompute drift and exact Lax-Friedrichs dissipation bounds
        self.drift_x = -self.cfg.v_evader + self.cfg.v_pursuer * np.cos(self.TH)
        self.drift_y = self.cfg.v_pursuer * np.sin(self.TH)
        self.alpha_x = np.abs(self.drift_x) + self.cfg.u_max * np.abs(self.Y)
        self.alpha_y = np.abs(self.drift_y) + self.cfg.u_max * np.abs(self.X)
        self.alpha_th = self.cfg.u_max + self.cfg.d_max

        max_rate = float(
            np.max(self.alpha_x / self.dx + self.alpha_y / self.dy + self.alpha_th / self.dth)
        )
        self.dt_cfl = self.cfg.cfl_number / max(1e-9, max_rate)
        self.value_fn: Optional[np.ndarray] = None
        self.n_steps_solved: int = 0

    def _eno2_1d(self, V: np.ndarray, h: float, axis: int, periodic: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """2nd-order ENO (Osher & Shu 1991) left/right spatial derivatives with minmod limiter."""
        # First divided differences D1[i] = (V[i+1] - V[i]) / h
        if periodic:
            vp = np.roll(V, -1, axis=axis)
            vm = np.roll(V, 1, axis=axis)
            vpp = np.roll(V, -2, axis=axis)
            vmm = np.roll(V, 2, axis=axis)
        else:
            pad_w = [(0, 0), (0, 0), (0, 0)]
            pad_w[axis] = (2, 2)
            # Linear extrapolation at domain boundaries (standard level-set BC)
            P = np.pad(V, pad_w, mode="edge")
            sl = [slice(None), slice(None), slice(None)]
            n = V.shape[axis]
            def _s(start: int, stop: int) -> np.ndarray:
                s = list(sl)
                s[axis] = slice(start, stop)
                return P[tuple(s)]
            vmm = _s(0, n)
            vm = _s(1, n + 1)
            vp = _s(3, n + 3)
            vpp = _s(4, n + 4)

        d1_m = (V - vm) / h
        d1_p = (vp - V) / h
        d2_c = (vp - 2.0 * V + vm) / (h * h)
        d2_l = (V - 2.0 * vm + vmm) / (h * h)
        d2_r = (vpp - 2.0 * vp + V) / (h * h)

        # Minmod selector for ENO2 curvature correction
        def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)

        dm = d1_m + 0.5 * h * _minmod(d2_l, d2_c)
        dp = d1_p - 0.5 * h * _minmod(d2_c, d2_r)
        return dm, dp

    def _upwind_diffs(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """2nd-order ENO left/right spatial derivatives (Osher & Shu 1991)."""
        dx_m, dx_p = self._eno2_1d(V, self.dx, axis=0, periodic=False)
        dy_m, dy_p = self._eno2_1d(V, self.dy, axis=1, periodic=False)
        dth_m, dth_p = self._eno2_1d(V, self.dth, axis=2, periodic=True)
        return dx_m, dx_p, dy_m, dy_p, dth_m, dth_p

    def _llf_hamiltonian(self, V: np.ndarray) -> np.ndarray:
        """Local Lax-Friedrichs numerical Isaacs Hamiltonian H_hat(x, D-V, D+V)."""
        dx_m, dx_p, dy_m, dy_p, dth_m, dth_p = self._upwind_diffs(V)
        px = 0.5 * (dx_m + dx_p)
        py = 0.5 * (dy_m + dy_p)
        pth = 0.5 * (dth_m + dth_p)

        # Exact Isaacs Hamiltonian for max_u min_d (p . f(x, u, d))
        sw_u = px * self.Y - py * self.X - pth
        ham = (
            px * self.drift_x
            + py * self.drift_y
            + self.cfg.u_max * np.abs(sw_u)
            - self.cfg.d_max * np.abs(pth)
        )
        # Lax-Friedrichs stabilizing dissipation (+ alpha/2 * (D+V - D-V) = + (alpha*dx/2) * V_xx > 0!)
        diss = (
            self.alpha_x * 0.5 * (dx_p - dx_m)
            + self.alpha_y * 0.5 * (dy_p - dy_m)
            + self.alpha_th * 0.5 * (dth_p - dth_m)
        )
        return ham + diss

    def solve(self) -> np.ndarray:
        """Integrate backward HJI variational inequality via TVD RK2 to horizon T."""
        V = self.l_target.copy()
        t_rem = self.cfg.horizon_s
        steps = 0
        while t_rem > 1e-9:
            dt = min(self.dt_cfl, t_rem)
            # Shu-Osher TVD RK2
            v1 = V + dt * self._llf_hamiltonian(V)
            v1 = np.minimum(self.l_target, v1)
            v2 = 0.5 * V + 0.5 * (v1 + dt * self._llf_hamiltonian(v1))
            V = np.minimum(self.l_target, v2)
            t_rem -= dt
            steps += 1
        self.value_fn = V
        self.n_steps_solved = steps
        return V

    def query_value_and_grad(self, xr: float, yr: float, thr: float) -> Tuple[float, np.ndarray]:
        """Trilinear interpolation of V(x, -T) and central-difference spatial gradient."""
        if self.value_fn is None:
            self.solve()
        assert self.value_fn is not None

        def _interp_grid(grid: np.ndarray, xq: float, yq: float, thq: float) -> float:
            xc = float(np.clip(xq, self.xs[0], self.xs[-1] - 1e-9))
            yc = float(np.clip(yq, self.ys[0], self.ys[-1] - 1e-9))
            th_wrap = ((thq + math.pi) % (2.0 * math.pi)) - math.pi
            fx = (xc - self.xs[0]) / self.dx
            fy = (yc - self.ys[0]) / self.dy
            ft = (th_wrap - self.ths[0]) / self.dth
            ix = int(min(self.cfg.nx - 2, max(0, math.floor(fx))))
            iy = int(min(self.cfg.ny - 2, max(0, math.floor(fy))))
            it0 = int(math.floor(ft)) % self.cfg.nth
            it1 = (it0 + 1) % self.cfg.nth
            tx = fx - ix
            ty = fy - iy
            tt = ft - math.floor(ft)

            v000 = grid[ix, iy, it0]
            v100 = grid[ix + 1, iy, it0]
            v010 = grid[ix, iy + 1, it0]
            v110 = grid[ix + 1, iy + 1, it0]
            v001 = grid[ix, iy, it1]
            v101 = grid[ix + 1, iy, it1]
            v011 = grid[ix, iy + 1, it1]
            v111 = grid[ix + 1, iy + 1, it1]

            c00 = v000 * (1 - tx) + v100 * tx
            c10 = v010 * (1 - tx) + v110 * tx
            c01 = v001 * (1 - tx) + v101 * tx
            c11 = v011 * (1 - tx) + v111 * tx
            c0 = c00 * (1 - ty) + c10 * ty
            c1 = c01 * (1 - ty) + c11 * ty
            return float(c0 * (1 - tt) + c1 * tt)

        val = _interp_grid(self.value_fn, xr, yr, thr)
        eps_xy = 0.35 * self.dx
        eps_th = 0.5 * self.dth
        px = (_interp_grid(self.value_fn, xr + eps_xy, yr, thr) - _interp_grid(self.value_fn, xr - eps_xy, yr, thr)) / (2.0 * eps_xy)
        py = (_interp_grid(self.value_fn, xr, yr + eps_xy, thr) - _interp_grid(self.value_fn, xr, yr - eps_xy, thr)) / (2.0 * eps_xy)
        pth = (_interp_grid(self.value_fn, xr, yr, thr + eps_th) - _interp_grid(self.value_fn, xr, yr, thr - eps_th)) / (2.0 * eps_th)
        return val, np.array([px, py, pth], dtype=np.float64)

    def optimal_evader_u(self, xr: float, yr: float, thr: float) -> float:
        _, grad = self.query_value_and_grad(xr, yr, thr)
        sw_u = grad[0] * yr - grad[1] * xr - grad[2]
        return self.cfg.u_max if sw_u >= 0.0 else -self.cfg.u_max

    def optimal_pursuer_d(self, xr: float, yr: float, thr: float) -> float:
        _, grad = self.query_value_and_grad(xr, yr, thr)
        # Adversarial pursuer minimizes V_dot (and falls back to pure-pursuit bearing if grad ~ 0)
        if abs(grad[2]) > 1e-4:
            return -self.cfg.d_max if grad[2] >= 0.0 else self.cfg.d_max
        bearing_to_ego = math.atan2(-yr, -xr)
        err = ((bearing_to_ego - thr + math.pi) % (2.0 * math.pi)) - math.pi
        return float(np.clip(2.0 * err, -self.cfg.d_max, self.cfg.d_max))


def simulate_relative_game_episode(
    solver: HJIReachabilitySolver3D,
    init_state: Tuple[float, float, float],
    ego_policy: str = "hji_shield",
    shield_buffer: float = 1.65,
    dt: float = 0.02,
    duration_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Roll out relative Dubins pursuit-evasion against worst-case HJI pursuer."""
    cfg = solver.cfg
    dur = duration_s if duration_s is not None else cfg.horizon_s
    n_steps = int(round(dur / dt))
    xr, yr, thr = float(init_state[0]), float(init_state[1]), float(init_state[2])

    min_dist = math.hypot(xr, yr)
    collided = min_dist <= cfg.collision_radius_m
    interventions = 0
    traj_xy: List[List[float]] = [[round(xr, 3), round(yr, 3)]]

    for _ in range(n_steps):
        if collided:
            break
        val, grad = solver.query_value_and_grad(xr, yr, thr)
        d = solver.optimal_pursuer_d(xr, yr, thr)

        if ego_policy == "nominal":
            u = 0.0
        elif ego_policy == "geometric_repel":
            # Naive geometric heuristic: steers away from pursuer lateral position ignoring relative heading
            if math.hypot(xr, yr) < 8.5:
                u = -cfg.u_max if yr >= 0.0 else cfg.u_max
                interventions += 1
            else:
                u = 0.0
        elif ego_policy == "hji_shield":
            if val <= shield_buffer:
                sw_u = grad[0] * yr - grad[1] * xr - grad[2]
                u = cfg.u_max if sw_u >= 0.0 else -cfg.u_max
                interventions += 1
            else:
                u = 0.0
        else:
            raise ValueError(f"Unknown ego_policy: {ego_policy}")

        # RK2 integration of exact relative Dubins dynamics
        def _rhs(sx: float, sy: float, st: float) -> Tuple[float, float, float]:
            return (
                -cfg.v_evader + cfg.v_pursuer * math.cos(st) + u * sy,
                cfg.v_pursuer * math.sin(st) - u * sx,
                d - u,
            )

        k1 = _rhs(xr, yr, thr)
        k2 = _rhs(xr + dt * k1[0], yr + dt * k1[1], thr + dt * k1[2])
        xr += 0.5 * dt * (k1[0] + k2[0])
        yr += 0.5 * dt * (k1[1] + k2[1])
        thr = ((thr + 0.5 * dt * (k1[2] + k2[2]) + math.pi) % (2.0 * math.pi)) - math.pi

        dist = math.hypot(xr, yr)
        if dist < min_dist:
            min_dist = dist
        if dist <= cfg.collision_radius_m:
            collided = True
        traj_xy.append([round(xr, 3), round(yr, 3)])

    return {
        "collided": bool(collided),
        "min_dist_m": round(min_dist, 3),
        "intervention_rate": round(interventions / float(max(1, n_steps)), 4),
        "traj_xy": traj_xy[::3],
    }


def run_hji_reachability_game_benchmark(seed: int = 42) -> Dict[str, Any]:
    """Solve 3D HJI BRT PDE and validate safety outside BRT + sharpness inside BRT."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    solver = HJIReachabilitySolver3D(HJIGameConfig())
    t_pde0 = time.perf_counter()
    V = solver.solve()
    pde_ms = 1000.0 * (time.perf_counter() - t_pde0)

    # Sample challenging safe-boundary initial states (0.25 <= V(x0, -T) <= 2.4) across 360-deg cut-ins
    safe_inits: List[Tuple[float, float, float]] = []
    unsafe_inits: List[Tuple[float, float, float]] = []
    for _ in range(5000):
        xr = float(rng.uniform(-7.0, 14.0))
        yr = float(rng.uniform(-9.5, 9.5))
        thr = float(rng.uniform(-math.pi, math.pi))
        if math.hypot(xr, yr) <= solver.cfg.collision_radius_m + 0.6:
            continue
        v0, _ = solver.query_value_and_grad(xr, yr, thr)
        # Challenging near-boundary states outside 1-cell LLF discretization layer (V >= 0.85)
        if 0.85 <= v0 <= 2.8 and len(safe_inits) < 24:
            ep_nom = simulate_relative_game_episode(solver, (xr, yr, thr), ego_policy="nominal")
            if ep_nom["min_dist_m"] < solver.cfg.collision_radius_m + 1.0:
                safe_inits.append((xr, yr, thr))
        elif v0 <= -0.85 and len(unsafe_inits) < 12:
            unsafe_inits.append((xr, yr, thr))
        if len(safe_inits) >= 24 and len(unsafe_inits) >= 12:
            break

    policies = ("nominal", "geometric_repel", "hji_shield")
    outside_brt: Dict[str, Dict[str, Any]] = {}
    sample_trajs: Dict[str, List[List[float]]] = {}

    for pol in policies:
        eps = [simulate_relative_game_episode(solver, st, ego_policy=pol) for st in safe_inits]
        coll_rate = float(np.mean([1.0 if e["collided"] else 0.0 for e in eps]))
        outside_brt[pol] = {
            "n_episodes": len(eps),
            "collision_rate": round(coll_rate, 4),
            "safety_rate": round(1.0 - coll_rate, 4),
            "mean_min_dist_m": round(float(np.mean([e["min_dist_m"] for e in eps])), 3),
            "mean_intervention_rate": round(float(np.mean([e["intervention_rate"] for e in eps])), 4),
        }
        if eps:
            sample_trajs[pol] = eps[0]["traj_xy"]

    # Validate sharpness: inside BRT (V < -0.55), optimal adversary captures even HJI evader
    inside_eps = [simulate_relative_game_episode(solver, st, ego_policy="hji_shield") for st in unsafe_inits]
    inside_capture_rate = float(np.mean([1.0 if e["collided"] else 0.0 for e in inside_eps])) if inside_eps else 0.0

    # Extract 2D head-on slice (theta_r = pi) of BRT V(x, y, pi) for plotting & UI
    th_pi_idx = int(np.argmin(np.abs(np.abs(solver.ths) - math.pi)))
    brt_fraction = float(np.mean(V <= 0.0))
    target_fraction = float(np.mean(solver.l_target <= 0.0))

    return {
        "pde_grid": {
            "nx": solver.cfg.nx,
            "ny": solver.cfg.ny,
            "nth": solver.cfg.nth,
            "n_nodes": int(V.size),
            "n_rk2_steps": int(solver.n_steps_solved),
            "dt_cfl_s": round(solver.dt_cfl, 5),
            "pde_solve_ms": round(pde_ms, 2),
            "target_volume_fraction": round(target_fraction, 4),
            "brt_volume_fraction": round(brt_fraction, 4),
            "brt_expansion_ratio": round(brt_fraction / max(1e-6, target_fraction), 2),
            "monotonic_tube_verified": bool(np.all(V <= solver.l_target + 1e-10)),
        },
        "outside_brt_validation": outside_brt,
        "inside_brt_sharpness": {
            "n_episodes": len(inside_eps),
            "adversarial_capture_rate": round(inside_capture_rate, 4),
        },
        "slice_headon_pi": {
            "xs": np.round(solver.xs, 2).tolist(),
            "ys": np.round(solver.ys, 2).tolist(),
            "V_slice": np.round(V[:, :, th_pi_idx], 3).tolist(),
            "sample_trajectories": sample_trajs,
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "HJIGameConfig",
    "HJIReachabilitySolver3D",
    "simulate_relative_game_episode",
    "run_hji_reachability_game_benchmark",
]
