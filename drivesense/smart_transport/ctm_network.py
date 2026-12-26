"""Macroscopic Cell Transmission Model (CTM) PDE solver & Localized EnKF data assimilation.

Implements Daganzo's (1994, 1995) Godunov finite-volume discretization of the LWR
hyperbolic traffic conservation law:
    dk/dt + dq(k)/dx = 0,   q(k) = min(v_f * k, Q_max, w * (k_jam - k))
with strict Courant-Friedrichs-Lewy (CFL) stability enforcement, time-varying
bottleneck capacity drops (incidents / signalized discharge), and a Stochastic
Ensemble Kalman Filter (EnKF) with Gaspari-Cohn covariance localization.

Bridges DriveSense-X sparse road-perception sensors (RSU + connected-vehicle virtual
loops observing only a subset of corridor cells) to full corridor-wide traffic density
reconstruction, incident shockwave tracking, and corridor travel-time estimation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CTMConfig:
    """Physical and numerical parameters for a 1D multi-cell corridor CTM."""

    num_cells: int = 24
    cell_length_m: float = 100.0            # 2.4 km urban arterial corridor
    dt_s: float = 5.0                       # CFL: v_f * dt <= dx (18 * 5 = 90 <= 100 m)
    free_flow_speed_mps: float = 18.0       # 64.8 km/h
    backward_wave_speed_mps: float = 5.0    # 18.0 km/h
    capacity_vph: float = 2160.0            # 0.60 veh/s
    jam_density_vpkm: float = 150.0         # 0.15 veh/m

    def __post_init__(self):
        if self.num_cells < 4 or self.cell_length_m <= 0 or self.dt_s <= 0:
            raise ValueError("CTM grid dimensions and time step must be positive (num_cells >= 4)")
        cfl = max(self.free_flow_speed_mps, self.backward_wave_speed_mps) * self.dt_s / self.cell_length_m
        if not isfinite(cfl) or cfl > 1.0 + 1e-9:
            raise ValueError(
                f"CFL stability condition violated: max(v_f, w)*dt/dx = {cfl:.3f} > 1.0"
            )
        if self.capacity_vph <= 0 or self.jam_density_vpkm <= 0:
            raise ValueError("Capacity and jam density must be positive")

    @property
    def cfl_number(self) -> float:
        return self.free_flow_speed_mps * self.dt_s / self.cell_length_m

    @property
    def q_max_vps(self) -> float:
        return self.capacity_vph / 3600.0

    @property
    def k_jam_vpm(self) -> float:
        return self.jam_density_vpkm / 1000.0


def ctm_step(
    density_vpm: np.ndarray,
    cfg: CTMConfig,
    *,
    inflow_vps: float,
    outflow_cap_vps: float | None = None,
    cell_capacity_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance corridor cell densities (veh/m) by one Godunov finite-volume step dt.

    Returns ``(next_density_vpm, interface_flows_vps)`` where ``interface_flows_vps``
    has length ``num_cells + 1`` (upstream entry, internal interfaces, downstream exit).
    """
    k = np.asarray(density_vpm, dtype=np.float64)
    n = cfg.num_cells
    if k.shape != (n,):
        raise ValueError(f"Expected density vector of shape ({n},), got {k.shape}")

    q_cap = np.full(n, cfg.q_max_vps, dtype=np.float64)
    if cell_capacity_scale is not None:
        q_cap = q_cap * np.clip(np.asarray(cell_capacity_scale, dtype=np.float64), 0.05, 1.5)

    # Sending flow S_i(k_i) = min(v_f * k_i, Q_i)
    sending = np.minimum(cfg.free_flow_speed_mps * k, q_cap)
    # Receiving flow R_i(k_i) = min(Q_i, w * (k_jam - k_i))
    receiving = np.minimum(q_cap, np.maximum(0.0, cfg.backward_wave_speed_mps * (cfg.k_jam_vpm - k)))

    flows = np.zeros(n + 1, dtype=np.float64)
    flows[0] = min(max(0.0, float(inflow_vps)), float(receiving[0]))
    flows[1:n] = np.minimum(sending[:-1], receiving[1:])
    exit_cap = cfg.q_max_vps if outflow_cap_vps is None else max(0.0, float(outflow_cap_vps))
    flows[n] = min(float(sending[-1]), exit_cap)

    # Conservation update: k_i^{t+1} = k_i^t + (dt/dx) * (f_{i-1/2} - f_{i+1/2})
    k_next = k + (cfg.dt_s / cfg.cell_length_m) * (flows[:-1] - flows[1:])
    k_next = np.clip(k_next, 0.0, cfg.k_jam_vpm)
    return k_next, flows


def ctm_cell_speeds_mps(density_vpm: np.ndarray, cfg: CTMConfig) -> np.ndarray:
    """Compute physical cell space-mean speed v_i = q(k_i) / k_i (m/s) from CTM state."""
    k = np.asarray(density_vpm, dtype=np.float64)
    q = np.minimum(
        np.minimum(cfg.free_flow_speed_mps * k, cfg.q_max_vps),
        np.maximum(0.0, cfg.backward_wave_speed_mps * (cfg.k_jam_vpm - k)),
    )
    return np.where(k > 1e-6, q / np.maximum(k, 1e-6), cfg.free_flow_speed_mps)


def ctm_corridor_travel_time_s(density_vpm: np.ndarray, cfg: CTMConfig) -> float:
    """Instantaneous corridor traversal time (seconds) summed across all cells."""
    speeds = np.maximum(ctm_cell_speeds_mps(density_vpm, cfg), 0.8)
    return float(np.sum(cfg.cell_length_m / speeds))


def _gaspari_cohn_taper(distance: float, cutoff: float) -> float:
    """Compactly supported 5th-order Gaspari-Cohn covariance localization kernel."""
    r = abs(distance) / max(cutoff, 1e-6)
    if r >= 2.0:
        return 0.0
    if r <= 1.0:
        return float(1.0 - (5.0 / 3.0) * r**2 + (5.0 / 8.0) * r**3 + 0.5 * r**4 - 0.25 * r**5)
    return float(
        4.0 - 5.0 * r + (5.0 / 3.0) * r**2 + (5.0 / 8.0) * r**3 - 0.5 * r**4 + (1.0 / 12.0) * r**5 - 2.0 / (3.0 * r)
    )


class CTMEnsembleKalmanAssimilator:
    """Localized Stochastic Ensemble Kalman Filter (EnKF) for real-time CTM corridor estimation.

    Jointly assimilates sparse cell density measurements from roadside RSUs and connected
    vehicles into the nonlinear Godunov CTM state vector, reconstructing unobserved
    congestion shockwaves even when an unmodeled incident bottleneck occurs.
    """

    def __init__(
        self,
        cfg: CTMConfig,
        *,
        ensemble_size: int = 40,
        process_noise_vpkm: float = 4.5,
        localization_radius_cells: float = 4.5,
        seed: int = 19,
    ):
        if ensemble_size < 10:
            raise ValueError("EnKF requires ensemble_size >= 10")
        self.cfg = cfg
        self.ensemble_size = int(ensemble_size)
        self.process_noise_vpm = float(process_noise_vpkm) / 1000.0
        self.localization_radius = float(localization_radius_cells)
        self._rng = np.random.default_rng(seed)

        # Precompute symmetric spatial localization matrix L (N x N)
        n = cfg.num_cells
        self._loc = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(n):
                self._loc[i, j] = _gaspari_cohn_taper(abs(i - j), self.localization_radius)

        self.ensemble = np.zeros((self.ensemble_size, n), dtype=np.float64)
        self.reset(initial_density_vpkm=22.0)

    def reset(self, *, initial_density_vpkm: float = 22.0) -> None:
        base = np.full((self.ensemble_size, self.cfg.num_cells), float(initial_density_vpkm) / 1000.0)
        spread = self._rng.normal(0.0, 0.004, size=base.shape)
        self.ensemble = np.clip(base + spread, 0.0, self.cfg.k_jam_vpm)

    @property
    def mean_density_vpm(self) -> np.ndarray:
        return np.mean(self.ensemble, axis=0)

    @property
    def std_density_vpm(self) -> np.ndarray:
        return np.std(self.ensemble, axis=0, ddof=1)

    def predict(
        self,
        *,
        inflow_vps: float,
        outflow_cap_vps: float | None = None,
        cell_capacity_scale: np.ndarray | None = None,
    ) -> np.ndarray:
        """Propagate every ensemble member through the nonlinear Godunov CTM with process noise."""
        for m in range(self.ensemble_size):
            inflow_m = max(0.0, inflow_vps + float(self._rng.normal(0.0, 0.04)))
            k_next, _ = ctm_step(
                self.ensemble[m],
                self.cfg,
                inflow_vps=inflow_m,
                outflow_cap_vps=outflow_cap_vps,
                cell_capacity_scale=cell_capacity_scale,
            )
            noise = self._rng.normal(0.0, self.process_noise_vpm, size=self.cfg.num_cells)
            self.ensemble[m] = np.clip(k_next + noise, 0.0, self.cfg.k_jam_vpm)
        return self.mean_density_vpm

    def assimilate(
        self,
        observed_cells: list[int],
        observed_density_vpm: np.ndarray,
        obs_std_vpm: float,
    ) -> np.ndarray:
        """Perform localized EnKF measurement update on sparse observed corridor cells."""
        if not observed_cells:
            return self.mean_density_vpm
        idx = np.asarray(observed_cells, dtype=np.int64)
        z = np.asarray(observed_density_vpm, dtype=np.float64)
        m_obs = len(idx)
        r_var = max(float(obs_std_vpm) ** 2, 1e-8)

        # Ensemble anomalies A (N x E) and observation-space anomalies Y = H A (M x E)
        mean_x = np.mean(self.ensemble, axis=0)
        anom_x = (self.ensemble - mean_x[None, :]).T  # (N, E)
        anom_y = anom_x[idx, :]                       # (M, E)

        denom = max(1, self.ensemble_size - 1)
        p_xy = (anom_x @ anom_y.T) / denom            # (N, M)
        p_yy = (anom_y @ anom_y.T) / denom            # (M, M)

        # Apply Gaspari-Cohn localization (prevents spurious long-range correlations in finite ensembles)
        p_xy_loc = p_xy * self._loc[:, idx]
        p_yy_loc = p_yy * self._loc[np.ix_(idx, idx)] + np.eye(m_obs) * r_var

        gain = p_xy_loc @ np.linalg.inv(p_yy_loc)     # (N, M)

        # Perturbed-observation stochastic EnKF update preserves posterior ensemble spread
        for m in range(self.ensemble_size):
            z_pert = z + self._rng.normal(0.0, np.sqrt(r_var), size=m_obs)
            innov = z_pert - self.ensemble[m, idx]
            self.ensemble[m] = np.clip(self.ensemble[m] + gain @ innov, 0.0, self.cfg.k_jam_vpm)

        return self.mean_density_vpm


def benchmark_ctm_enkf_incident_assimilation(
    *,
    n_steps: int = 90,
    incident_cell: int = 16,
    incident_window: tuple[int, int] = (20, 62),
    incident_capacity_factor: float = 0.28,
    seeds: tuple[int, ...] = (19, 31, 47, 73, 101),
) -> dict[str, Any]:
    """Benchmark corridor-wide incident shockwave reconstruction under sparse perception.

    Ground truth experiences an unmodeled 72% capacity drop (lane-blocking incident) at
    cell 16 during steps [20..62]. Estimators do NOT know about the incident in their CTM
    prior; they must infer the resulting backward-propagating congestion shockwave purely
    from sparse roadside / connected-vehicle cell density observations:
      1. ``open_loop_ctm``: CTM PDE prior without live perception assimilation
      2. ``ego_only_biased_enkf``: sparse cells with ego-only occlusion undercounting (-30%)
      3. ``cooperative_v2i_enkf``: DriveSense-X cooperative V2I virtual loops (6/24 cells = 25% coverage)
    """
    cfg = CTMConfig()
    rsu_cells = [3, 7, 11, 14, 18, 22]  # 25% spatial sensor coverage across 2.4 km corridor
    n_cells = cfg.num_cells

    # Pre-simulate deterministic physical ground-truth corridor density field (T x N)
    gt_field = np.zeros((n_steps, n_cells), dtype=np.float64)
    k_gt = np.full(n_cells, 24.0 / 1000.0, dtype=np.float64)
    inflows = []
    for t in range(n_steps):
        # Rush-hour demand wave
        inflow_vph = 1550.0 + 380.0 * np.sin(np.pi * t / max(1, n_steps))
        inflow_vps = inflow_vph / 3600.0
        inflows.append(inflow_vps)
        cap_scale = np.ones(n_cells, dtype=np.float64)
        if incident_window[0] <= t < incident_window[1]:
            cap_scale[incident_cell] = incident_capacity_factor
        k_gt, _ = ctm_step(k_gt, cfg, inflow_vps=inflow_vps, cell_capacity_scale=cap_scale)
        gt_field[t] = k_gt

    gt_tt = np.array([ctm_corridor_travel_time_s(gt_field[t], cfg) for t in range(n_steps)])
    modes = ("open_loop_ctm", "ego_only_biased_enkf", "cooperative_v2i_enkf")
    per_mode: dict[str, list[dict[str, float]]] = {m: [] for m in modes}
    rep_fields: dict[str, np.ndarray] = {"ground_truth_vpkm": gt_field * 1000.0}

    for s_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        for mode in modes:
            est_field = np.zeros((n_steps, n_cells), dtype=np.float64)
            if mode == "open_loop_ctm":
                k_ol = np.full(n_cells, 24.0 / 1000.0, dtype=np.float64)
                for t in range(n_steps):
                    k_ol, _ = ctm_step(k_ol, cfg, inflow_vps=inflows[t])
                    est_field[t] = k_ol
            else:
                enkf = CTMEnsembleKalmanAssimilator(
                    cfg, ensemble_size=40, process_noise_vpkm=5.5, localization_radius_cells=4.5, seed=int(sd),
                )
                enkf.reset(initial_density_vpkm=24.0)
                for t in range(n_steps):
                    enkf.predict(inflow_vps=inflows[t])
                    true_obs = gt_field[t, rsu_cells]
                    if mode == "ego_only_biased_enkf":
                        # Onboard-only occlusion undercounts congested queues by ~30% with higher noise
                        noisy_obs = np.clip(
                            true_obs * 0.70 + rng.normal(0.0, 0.010, size=len(rsu_cells)),
                            0.0, cfg.k_jam_vpm,
                        )
                        enkf.assimilate(rsu_cells, noisy_obs, obs_std_vpm=0.010)
                    else:
                        # Cooperative V2I virtual loop sensors: unbiased with low noise (4 veh/km)
                        noisy_obs = np.clip(
                            true_obs + rng.normal(0.0, 0.004, size=len(rsu_cells)),
                            0.0, cfg.k_jam_vpm,
                        )
                        enkf.assimilate(rsu_cells, noisy_obs, obs_std_vpm=0.004)
                    est_field[t] = enkf.mean_density_vpm

            if s_idx == 0:
                rep_fields[f"{mode}_vpkm"] = est_field * 1000.0

            # Evaluate corridor-wide density RMSE (veh/km), unobserved-cell RMSE, and travel-time MAE (s)
            err_vpkm = (est_field - gt_field) * 1000.0
            unobs_mask = np.ones(n_cells, dtype=bool)
            unobs_mask[rsu_cells] = False
            inc_slice = slice(incident_window[0], min(n_steps, incident_window[1] + 10))
            est_tt = np.array([ctm_corridor_travel_time_s(est_field[t], cfg) for t in range(n_steps)])
            per_mode[mode].append({
                "corridor_density_rmse_vpkm": float(np.sqrt(np.mean(err_vpkm ** 2))),
                "incident_window_rmse_vpkm": float(np.sqrt(np.mean(err_vpkm[inc_slice] ** 2))),
                "unobserved_cells_rmse_vpkm": float(np.sqrt(np.mean(err_vpkm[:, unobs_mask] ** 2))),
                "travel_time_mae_s": float(np.mean(np.abs(est_tt - gt_tt))),
                "peak_travel_time_err_s": float(np.max(np.abs(est_tt - gt_tt))),
            })

    summary = []
    for mode in modes:
        items = per_mode[mode]
        row: dict[str, Any] = {"mode": mode, "n_seeds": len(items)}
        for k in items[0]:
            vals = np.array([it[k] for it in items], dtype=np.float64)
            row[f"{k}_mean"] = round(float(np.mean(vals)), 3)
            row[f"{k}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 3)
        summary.append(row)

    return {
        "protocol": "drivesense-ctm-enkf-assimilation-v1",
        "config": asdict(cfg),
        "cfl_number": round(cfg.cfl_number, 4),
        "sensor_cells": rsu_cells,
        "sensor_coverage_fraction": round(len(rsu_cells) / n_cells, 4),
        "incident_cell": incident_cell,
        "incident_window": list(incident_window),
        "incident_capacity_factor": incident_capacity_factor,
        "summary": summary,
        "representative_fields_vpkm": {k: np.round(v, 2).tolist() for k, v in rep_fields.items()},
        "gt_travel_time_s": [round(float(v), 2) for v in gt_tt],
    }
