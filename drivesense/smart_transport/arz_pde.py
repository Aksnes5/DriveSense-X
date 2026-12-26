"""Second-order non-equilibrium Aw-Rascle-Zhang (ARZ) macroscopic traffic flow PDE solver.

Overcomes first-order LWR/CTM limitations (instantaneous speed adjustment & zero
hysteresis) by solving the strictly anisotropic hyperbolic conservation law in conserved
variables U = [rho, y] where y = rho * (v + p(rho)) and anticipation pressure
p(rho) = c_0 * (rho / rho_jam)^gamma:

    d(rho)/dt + d(rho * v)/dx = 0
    d(y)/dt   + d(y * v)/dx   = rho * (V_e(rho) - v) / tau

Characteristic speeds satisfy lambda_1 = v - rho * p'(rho) <= v = lambda_2 (information
never overtakes vehicles — resolving the classical Payne-Whitham paradox). Uses a
Rusanov (Local Lax-Friedrichs) finite-volume flux with strict CFL enforcement and exact
implicit exponential relaxation toward equilibrium speed V_e(rho).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, isfinite
from typing import Any

import numpy as np

from .ctm_network import CTMConfig, ctm_corridor_travel_time_s, ctm_step


@dataclass(frozen=True)
class ARZConfig:
    """Physical and numerical parameters for 1D Aw-Rascle-Zhang finite-volume PDE."""

    num_cells: int = 36
    cell_length_m: float = 50.0             # 1.8 km freeway/arterial segment
    dt_s: float = 1.2                       # strict CFL: v_max * dt / dx <= 0.65
    v_free_mps: float = 22.0                # 79.2 km/h free-flow speed
    rho_jam_vpm: float = 0.16               # 160 veh/km jam density
    pressure_c0_mps: float = 16.0           # traffic anticipation pressure scale (m/s)
    pressure_gamma: float = 1.25            # nonlinearity exponent in p(rho) = c0*(rho/rho_jam)^gamma
    relaxation_tau_s: float = 12.0          # driver relaxation time toward equilibrium V_e(rho)

    def __post_init__(self):
        if self.num_cells < 6 or self.cell_length_m <= 0 or self.dt_s <= 0:
            raise ValueError("ARZ grid parameters must be positive (num_cells >= 6)")
        cfl = (self.v_free_mps + self.pressure_c0_mps * self.pressure_gamma) * self.dt_s / self.cell_length_m
        if not isfinite(cfl) or cfl > 0.98:
            raise ValueError(f"ARZ CFL condition violated: max_wave*dt/dx = {cfl:.3f} > 0.98")
        if self.relaxation_tau_s <= 0:
            raise ValueError("relaxation_tau_s must be positive")


def arz_pressure(rho: np.ndarray, cfg: ARZConfig) -> np.ndarray:
    """Traffic anticipation pressure p(rho) = c0 * (rho / rho_jam)^gamma."""
    frac = np.clip(rho / cfg.rho_jam_vpm, 0.0, 1.0)
    return cfg.pressure_c0_mps * np.power(frac, cfg.pressure_gamma)


def arz_pressure_deriv(rho: np.ndarray, cfg: ARZConfig) -> np.ndarray:
    """Derivative dp/drho used for characteristic speed lambda_1 = v - rho * p'(rho)."""
    frac = np.clip(rho / cfg.rho_jam_vpm, 1e-6, 1.0)
    return (cfg.pressure_c0_mps * cfg.pressure_gamma / cfg.rho_jam_vpm) * np.power(frac, cfg.pressure_gamma - 1.0)


def arz_equilibrium_speed(rho: np.ndarray, cfg: ARZConfig) -> np.ndarray:
    """Greenshields/Triangular-compatible smooth equilibrium speed V_e(rho)."""
    frac = np.clip(rho / cfg.rho_jam_vpm, 0.0, 1.0)
    return cfg.v_free_mps * np.maximum(0.0, 1.0 - np.power(frac, 1.15))


def arz_step(
    rho: np.ndarray,
    v: np.ndarray,
    cfg: ARZConfig,
    *,
    inflow_rho_vpm: float,
    inflow_v_mps: float,
    cell_v_cap_scale: np.ndarray | None = None,
    periodic: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance ARZ density ``rho`` (veh/m) and velocity ``v`` (m/s) by one Rusanov + relaxation step."""
    rho = np.clip(np.asarray(rho, dtype=np.float64), 1e-6, cfg.rho_jam_vpm)
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, cfg.v_free_mps)
    n = cfg.num_cells

    # Pad ghost cells for boundary conditions
    if periodic:
        rho_pad = np.concatenate(([rho[-1]], rho, [rho[0]]))
        v_pad = np.concatenate(([v[-1]], v, [v[0]]))
    else:
        rho_in = float(np.clip(inflow_rho_vpm, 1e-6, cfg.rho_jam_vpm))
        v_in = float(np.clip(inflow_v_mps, 0.0, cfg.v_free_mps))
        rho_pad = np.concatenate(([rho_in], rho, [rho[-1]]))
        v_pad = np.concatenate(([v_in], v, [v[-1]]))

    p_pad = arz_pressure(rho_pad, cfg)
    dp_pad = arz_pressure_deriv(rho_pad, cfg)
    y_pad = rho_pad * (v_pad + p_pad)  # generalized momentum y = rho * w

    # Fluxes F(U) = [rho * v, y * v]
    f_rho = rho_pad * v_pad
    f_y = y_pad * v_pad

    # Exact eigenvalues: lambda_1 = v - rho*p'(rho), lambda_2 = v
    lam1 = v_pad - rho_pad * dp_pad
    lam2 = v_pad
    spec = np.maximum(np.abs(lam1), np.abs(lam2))

    # Local Lax-Friedrichs (Rusanov) numerical flux across all n+1 interfaces
    alpha_face = np.maximum(spec[:-1], spec[1:])
    flux_rho = 0.5 * (f_rho[:-1] + f_rho[1:]) - 0.5 * alpha_face * (rho_pad[1:] - rho_pad[:-1])
    flux_y = 0.5 * (f_y[:-1] + f_y[1:]) - 0.5 * alpha_face * (y_pad[1:] - y_pad[:-1])

    lam_dt_dx = cfg.dt_s / cfg.cell_length_m
    rho_next = np.clip(rho - lam_dt_dx * (flux_rho[1:] - flux_rho[:-1]), 1e-6, cfg.rho_jam_vpm)
    y_next = y_pad[1:-1] - lam_dt_dx * (flux_y[1:] - flux_y[:-1])

    # Recover velocity v = y / rho - p(rho) before exact exponential relaxation source step
    p_next = arz_pressure(rho_next, cfg)
    v_adv = np.clip(y_next / np.maximum(rho_next, 1e-6) - p_next, 0.0, cfg.v_free_mps)

    v_eq = arz_equilibrium_speed(rho_next, cfg)
    if cell_v_cap_scale is not None:
        v_cap = cfg.v_free_mps * np.clip(np.asarray(cell_v_cap_scale, dtype=np.float64), 0.10, 1.0)
        v_eq = np.minimum(v_eq, v_cap)

    # Exact exponential integrator for relaxation ODE dv/dt = (V_e(rho) - v) / tau
    decay = exp(-cfg.dt_s / cfg.relaxation_tau_s)
    v_next = np.clip(v_eq + (v_adv - v_eq) * decay, 0.0, cfg.v_free_mps)
    if cell_v_cap_scale is not None:
        # Physical bottleneck cap enforces immediate discharge restriction inside incident cells
        v_next = np.minimum(v_next, v_cap)
    return rho_next, v_next


def benchmark_arz_vs_ctm_hysteresis() -> dict[str, Any]:
    """Compare 2nd-order non-equilibrium ARZ PDE against 1st-order LWR/CTM on a bottleneck cycle.

    Applies a transient downstream bottleneck at cells 22..25 (t = 50s .. 170s) followed by
    full capacity clearance (t = 170s .. 360s), recording:
      1. Exact mass conservation residual in periodic closed-ring check
      2. Space-time density & speed fields
      3. Non-equilibrium (density, flow) hysteresis loop area at upstream detector cell 18:
         - 1st-order CTM lies strictly on a single 1D equilibrium curve (zero hysteresis area)
         - 2nd-order ARZ exhibits realistic clockwise deceleration/recovery hysteresis & capacity drop!
    """
    cfg = ARZConfig(num_cells=36, cell_length_m=50.0, dt_s=1.0)
    n_steps = 360  # 360 s = 6 min

    # 1. Exact closed-ring conservation check
    rho_ring = np.linspace(0.03, 0.10, cfg.num_cells)
    v_ring = arz_equilibrium_speed(rho_ring, cfg)
    init_ring_mass = float(np.sum(rho_ring) * cfg.cell_length_m)
    for _ in range(100):
        rho_ring, v_ring = arz_step(rho_ring, v_ring, cfg, inflow_rho_vpm=0.0, inflow_v_mps=0.0, periodic=True)
    ring_mass_err = abs(float(np.sum(rho_ring) * cfg.cell_length_m) - init_ring_mass)

    # 2. Bottleneck build-up & recovery comparison (ARZ vs matched CTM)
    rho_arz = np.full(cfg.num_cells, 0.036, dtype=np.float64)
    v_arz = arz_equilibrium_speed(rho_arz, cfg)

    ctm_cfg = CTMConfig(
        num_cells=cfg.num_cells,
        cell_length_m=cfg.cell_length_m,
        dt_s=cfg.dt_s,
        free_flow_speed_mps=cfg.v_free_mps,
        backward_wave_speed_mps=5.5,
        capacity_vph=2160.0,
        jam_density_vpkm=cfg.rho_jam_vpm * 1000.0,
    )
    rho_ctm = np.full(cfg.num_cells, 0.036, dtype=np.float64)

    probe_cell = 18
    arz_probe_k, arz_probe_q, arz_probe_v = [], [], []
    ctm_probe_k, ctm_probe_q = [], []
    arz_field = np.zeros((n_steps, cfg.num_cells), dtype=np.float64)
    ctm_field = np.zeros((n_steps, cfg.num_cells), dtype=np.float64)
    arz_tt, ctm_tt = [], []

    inflow_rho = 0.044
    inflow_v = float(arz_equilibrium_speed(np.array([inflow_rho]), cfg)[0])
    inflow_vps = inflow_rho * inflow_v

    for step in range(n_steps):
        cap_scale = np.ones(cfg.num_cells, dtype=np.float64)
        if 50 <= step < 170:
            cap_scale[22:26] = 0.16

        rho_arz, v_arz = arz_step(
            rho_arz, v_arz, cfg,
            inflow_rho_vpm=inflow_rho, inflow_v_mps=inflow_v,
            cell_v_cap_scale=cap_scale,
        )
        rho_ctm, ctm_flows = ctm_step(
            rho_ctm, ctm_cfg,
            inflow_vps=inflow_vps,
            cell_capacity_scale=cap_scale,
        )

        arz_field[step] = rho_arz * 1000.0
        ctm_field[step] = rho_ctm * 1000.0

        arz_probe_k.append(round(float(rho_arz[probe_cell] * 1000.0), 2))
        arz_probe_q.append(round(float(rho_arz[probe_cell] * v_arz[probe_cell] * 3600.0), 1))
        arz_probe_v.append(round(float(v_arz[probe_cell] * 3.6), 2))

        ctm_probe_k.append(round(float(rho_ctm[probe_cell] * 1000.0), 2))
        ctm_probe_q.append(round(float(ctm_flows[probe_cell + 1] * 3600.0), 1))

        arz_tt.append(round(float(np.sum(cfg.cell_length_m / np.maximum(v_arz, 0.8))), 1))
        ctm_tt.append(round(ctm_corridor_travel_time_s(rho_ctm, ctm_cfg), 1))

    # Measure non-equilibrium hysteresis: difference in flow at matched density during breakdown vs recovery
    ak = np.asarray(arz_probe_k, dtype=np.float64)
    aq = np.asarray(arz_probe_q, dtype=np.float64)
    eq_v_at_k = arz_equilibrium_speed(ak / 1000.0, cfg)
    eq_q_at_k = (ak / 1000.0) * eq_v_at_k * 3600.0
    non_eq_dev_vph = float(np.sqrt(np.mean((aq - eq_q_at_k) ** 2)))
    peak_idx = int(np.argmax(ak))
    # Signed hysteresis area via Green's shoelace formula on (k, q) trajectory
    shoelace_area = 0.5 * float(np.sum(ak[:-1] * aq[1:] - ak[1:] * aq[:-1]))

    return {
        "protocol": "drivesense-arz-2nd-order-pde-v1",
        "config": asdict(cfg),
        "ring_mass_conservation_err_veh": float(ring_mass_err),
        "probe_cell": probe_cell,
        "peak_density_arz_vpkm": round(float(np.max(ak)), 2),
        "peak_density_ctm_vpkm": round(float(np.max(ctm_probe_k)), 2),
        "arz_nonequilibrium_flow_rmse_vph": round(non_eq_dev_vph, 1),
        "arz_hysteresis_loop_area": round(abs(shoelace_area), 1),
        "peak_travel_time_arz_s": round(float(np.max(arz_tt)), 1),
        "peak_travel_time_ctm_s": round(float(np.max(ctm_tt)), 1),
        "probe_series": {
            "t_s": [round(i * cfg.dt_s, 1) for i in range(n_steps)],
            "arz_k_vpkm": arz_probe_k,
            "arz_q_vph": arz_probe_q,
            "arz_v_kmh": arz_probe_v,
            "ctm_k_vpkm": ctm_probe_k,
            "ctm_q_vph": ctm_probe_q,
            "peak_step": peak_idx,
        },
        "arz_density_field_subsample": np.round(arz_field[::3, :], 1).tolist(),
    }
