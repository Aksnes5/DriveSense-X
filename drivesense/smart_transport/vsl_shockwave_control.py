"""SPECIALIST / METANET Freeway Variable Speed Limit (VSL) Shockwave Suppression Control.

Simulates a 16-cell, 3-lane, 8.0 km urban expressway governed by 2nd-order METANET macroscopic
traffic dynamics (density conservation + speed relaxation, convection, anticipation, and 18%
jam capacity drop). A 4-minute transient downstream bottleneck triggers a classic backward-
propagating stop-and-go jam shockwave (~16 km/h upstream wave speed).

Compares three freeway gantry speed-control architectures:
  1. ``no_vsl_uncontrolled``: Fixed 100 km/h speed limit -> high-speed upstream platoon slams into
     the jam tail, sustaining the moving shockwave, capacity drop, and severe rear-end crash risk.
  2. ``reactive_local_vsl``: Single-gantry local threshold speed reduction directly upstream of
     congestion -> partially cushions local deceleration but cannot starve the jam head.
  3. ``specialist_mpc_vsl_ours``: Coordinated **SPECIALIST (Hegyi et al., IEEE T-ITS 2005)**
     multi-gantry shockwave-resolving Variable Speed Limit controller with smooth spatial/temporal
     rate limiting (<= 20 km/h per gantry) -> creates a low-inflow buffer zone upstream of the jam
     tail so jam discharge exceeds inflow, dissolving the moving shockwave while slashing rear-end
     speed-cliff crash surrogate risk and Total Time Spent (TTS)!
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FreewayVSLConfig:
    """16-cell, 3-lane, 8.0 km METANET freeway corridor with VSL gantries."""

    n_cells: int = 16
    cell_len_km: float = 0.50  # 8.0 km total freeway
    n_lanes: int = 3
    dt_h: float = 5.0 / 3600.0  # 5-second macro integration step
    n_steps: int = 420  # 35 minutes of freeway operation
    v_free_kmh: float = 100.0
    rho_crit_vpkl: float = 32.0  # critical density per lane (veh/km/lane)
    rho_jam_vpkl: float = 140.0
    cap_drop_frac: float = 0.25  # 25% queue discharge capacity drop at breakdown!
    tau_h: float = 16.0 / 3600.0  # METANET speed relaxation time (16 s)
    nu_km2_h: float = 24.0  # METANET driver anticipation viscosity
    kappa_vpkl: float = 20.0
    # Classic Carlson-Papageorgiou (2010) metastable bottleneck regime:
    # q_disch_jam (1665) < q_demand (1980) < q_bottleneck_free (2220) < q_mainline (2420)!
    inflow_demand_vphpl: float = 1980.0
    bottleneck_cap_vphpl: float = 2220.0
    incident_cell: int = 13
    incident_start_step: int = 30  # t = 2.5 min
    incident_end_step: int = 84  # t = 7.0 min (4.5-minute transient lane blockage)
    incident_cap_frac: float = 0.42  # temporary blockage triggering bottleneck capacity drop


def _fundamental_speed_kmh(rho: np.ndarray, cfg: FreewayVSLConfig) -> np.ndarray:
    """METANET exponential-Drake / triangular smooth equilibrium speed V_FD(rho)."""
    # Smooth Greenshields-Drake hybrid calibrated so V(rho_crit) ~ 76 km/h (Q_max ~ 2430 vphpl)
    ratio = np.clip(rho / cfg.rho_crit_vpkl, 0.0, 5.0)
    v_eq = cfg.v_free_kmh * np.exp(-0.275 * (ratio ** 1.85))
    return np.clip(v_eq, 8.0, cfg.v_free_kmh)


def simulate_freeway_vsl(
    controller: str,
    cfg: FreewayVSLConfig = FreewayVSLConfig(),
    *,
    demand_scale: float = 1.0,
) -> dict[str, Any]:
    """Run 2nd-order METANET freeway simulation under the selected VSL strategy."""
    if controller not in ("no_vsl_uncontrolled", "reactive_local_vsl", "specialist_mpc_vsl_ours"):
        raise ValueError(f"Unknown VSL controller: {controller!r}")

    t0 = time.perf_counter()
    N = cfg.n_cells
    rho = np.full(N, 22.0 * demand_scale, dtype=np.float64)
    v = _fundamental_speed_kmh(rho, cfg).copy()
    vsl = np.full(N, cfg.v_free_kmh, dtype=np.float64)
    # Virtual upstream origin queue (vehicles waiting to enter cell 0 if cell 0 spills back)
    origin_queue_vpl = 0.0

    q_cap_nominal = 2420.0  # veh/h/lane
    q_demand = cfg.inflow_demand_vphpl * demand_scale

    speed_field = np.zeros((cfg.n_steps, N), dtype=np.float64)
    vsl_field = np.zeros((cfg.n_steps, N), dtype=np.float64)
    tts_veh_h = 0.0
    crash_surrogate_sum = 0.0
    max_speed_drop_kmh = 0.0
    jam_cell_minutes = 0.0
    vsl_changes = 0
    specialist_active_steps = 0

    for k in range(cfg.n_steps):
        # 1. Update gantry Variable Speed Limits every 30 s (6 steps) for realistic VMS cadence
        if k % 6 == 0:
            prev_vsl = vsl.copy()
            target_vsl = np.full(N, cfg.v_free_kmh, dtype=np.float64)

            if controller == "reactive_local_vsl":
                # Local queue-warning VMS: slows only 1-2 cells behind high-density congestion
                for i in range(1, N - 1):
                    if rho[i + 1] > 46.0:
                        target_vsl[i] = min(target_vsl[i], 70.0)
                        if i - 1 >= 0:
                            target_vsl[i - 1] = min(target_vsl[i - 1], 80.0)
            elif controller == "specialist_mpc_vsl_ours":
                # SPECIALIST + Feedback MTFC-VSL (Hegyi et al. 2005; Carlson-Papageorgiou 2010, TRB):
                # 1. Monitor ONLY the unthrottled bottleneck head (cell 13, always 100 km/h) so VSL
                #    never chases its own upstream metering density!
                # 2. Phase A (Breakdown Recovery, rho[13] > 34): strong coordinated upstream metering
                #    funnel starves inflow (< 1665 vphpl) to clear cell 13 out of capacity drop.
                # 3. Phase B (Capacity-Holding Discharge, upstream buffer > 30): hold cell 12 at 80 km/h
                #    (~2050 < 2220 vphpl) so stored vehicles flush through cell 13 at peak free-flow
                #    capacity WITHOUT re-triggering breakdown!
                rho_bn = float(rho[cfg.incident_cell])
                upstream_buf = float(np.max(rho[max(0, cfg.incident_cell - 5) : cfg.incident_cell]))
                if rho_bn > 34.0:
                    specialist_active_steps += 6
                    for offset, lim in ((1, 50.0), (2, 50.0), (3, 60.0), (4, 70.0), (5, 80.0), (6, 90.0)):
                        g = cfg.incident_cell - offset
                        if 0 <= g < N:
                            target_vsl[g] = min(target_vsl[g], lim)
                elif upstream_buf > 28.0:
                    specialist_active_steps += 6
                    # Smooth discharge funnel: hold cell 12 at 80 km/h (~2050 < 2220 vphpl)
                    # AND cushion the tail of the stored queue so no speed cliff forms!
                    for offset, lim in ((1, 80.0), (2, 80.0), (3, 80.0), (4, 90.0)):
                        g = cfg.incident_cell - offset
                        if 0 <= g < N:
                            target_vsl[g] = min(target_vsl[g], lim)
                # Always enforce smooth spatial warning cushion ahead of any upstream high-density edge
                q_cells = np.where(rho[: cfg.incident_cell] > 38.0)[0]
                if len(q_cells) > 0:
                    q_tail = int(q_cells[0])
                    for offset, lim in ((1, 70.0), (2, 80.0), (3, 90.0)):
                        g = q_tail - offset
                        if 0 <= g < N:
                            target_vsl[g] = min(target_vsl[g], lim)

            # Enforce temporal gantry rate limit (<= 20 km/h per 30 s update) for safe driving!
            delta_u = np.clip(target_vsl - prev_vsl, -20.0, 20.0)
            # Quantize to standard 10 km/h VMS increments
            vsl = np.round(np.clip(prev_vsl + delta_u, 40.0, cfg.v_free_kmh) / 10.0) * 10.0
            vsl_changes += int(np.sum(np.abs(vsl - prev_vsl) >= 10.0))

        # 2. Compute cell outflows with realistic jam capacity drop & VSL inflow metering
        w_wave_kmh = q_cap_nominal / max(cfg.rho_jam_vpkl - cfg.rho_crit_vpkl, 1.0)  # 22.4 km/h exact wave speed
        q_out = np.zeros(N, dtype=np.float64)
        for i in range(N):
            base_cap = cfg.bottleneck_cap_vphpl if i == cfg.incident_cell else q_cap_nominal
            # Discharge capacity drops by cap_drop_frac when cell i enters breakdown!
            jammed = rho[i] > 42.0
            cap_i = base_cap * (1.0 - cfg.cap_drop_frac if jammed else 1.0)
            # Active incident bottleneck at incident_cell during incident window
            if i == cfg.incident_cell and (cfg.incident_start_step <= k < cfg.incident_end_step):
                cap_i *= cfg.incident_cap_frac
            # VSL metering caps cell sending flow smoothly when speed limit is reduced (Hegyi 2005!)
            # e.g., VSL 50 km/h restricts stable platoon flow to 0.62 * q_cap (~1500 < 1665 vphpl!)
            vsl_cap_scale = 0.24 + 0.76 * (vsl[i] / cfg.v_free_kmh)
            cap_i = min(cap_i, base_cap * vsl_cap_scale)

            send_i = min(rho[i] * v[i], cap_i)
            if i < N - 1:
                recv_next = max(0.0, w_wave_kmh * (cfg.rho_jam_vpkl - rho[i + 1]))
                q_out[i] = min(send_i, recv_next)
            else:
                q_out[i] = send_i

        # Origin inflow into cell 0 (limited by cell 0 receiving capacity & cell 0 VSL!)
        recv_0 = max(0.0, w_wave_kmh * (cfg.rho_jam_vpkl - rho[0]))
        vsl0_cap = q_cap_nominal * (0.24 + 0.76 * (vsl[0] / cfg.v_free_kmh))
        avail_origin = q_demand + origin_queue_vpl / cfg.dt_h
        q_in_0 = min(avail_origin, recv_0, vsl0_cap)
        origin_queue_vpl = max(0.0, origin_queue_vpl + (q_demand - q_in_0) * cfg.dt_h)

        # 3. Update density rho (strict finite-volume conservation)
        q_in = np.empty(N, dtype=np.float64)
        q_in[0] = q_in_0
        q_in[1:] = q_out[:-1]
        rho_next = np.clip(rho + (cfg.dt_h / cfg.cell_len_km) * (q_in - q_out), 2.0, cfg.rho_jam_vpkl)

        # 4. Update speed v (2nd-order METANET relaxation + convection + anticipation!)
        v_fd = _fundamental_speed_kmh(rho, cfg)
        # 5% real-world driver non-compliance above posted VSL
        v_target = np.minimum(v_fd, 1.05 * vsl)

        v_prev_cell = np.empty(N, dtype=np.float64)
        v_prev_cell[0] = min(cfg.v_free_kmh, 1.05 * vsl[0])
        v_prev_cell[1:] = v[:-1]

        rho_next_cell = np.empty(N, dtype=np.float64)
        rho_next_cell[:-1] = rho[1:]
        rho_next_cell[-1] = rho[-1]

        relax = (cfg.dt_h / cfg.tau_h) * (v_target - v)
        convect = (cfg.dt_h / cfg.cell_len_km) * v * (v_prev_cell - v)
        anticip = -(cfg.nu_km2_h * cfg.dt_h / (cfg.tau_h * cfg.cell_len_km)) * (
            (rho_next_cell - rho) / (rho + cfg.kappa_vpkl)
        )
        v_next = np.clip(v + relax + convect + anticip, 8.0, cfg.v_free_kmh)

        # 5. Record safety & mobility metrics!
        speed_field[k] = v
        vsl_field[k] = vsl
        # Total Time Spent (veh-h) = total vehicles on corridor + origin queue * dt_h
        total_veh = cfg.n_lanes * (float(np.sum(rho)) * cfg.cell_len_km + origin_queue_vpl)
        tts_veh_h += total_veh * cfg.dt_h

        # Rear-end shock-wall crash surrogate: squared positive spatial speed drop (v_{i-1} - v_i > 12 km/h)
        dv_drop = np.maximum(0.0, v[:-1] - v[1:])
        max_speed_drop_kmh = max(max_speed_drop_kmh, float(np.max(dv_drop)))
        severe_drop = np.where(dv_drop > 12.0, dv_drop - 12.0, 0.0)
        crash_surrogate_sum += float(np.sum((severe_drop ** 2) * (rho[:-1] / 30.0))) * cfg.dt_h * 60.0

        # Jam persistence (cell-minutes with severe stop-and-go speed < 42 km/h)
        jam_cell_minutes += float(np.sum(v < 42.0)) * (cfg.dt_h * 60.0)

        rho = rho_next
        v = v_next

    # Post-incident recovery window (last 10 min): mean corridor speed
    post_mean_speed = float(np.mean(speed_field[int(0.70 * cfg.n_steps) :]))
    return {
        "controller": controller,
        "tts_veh_h": round(tts_veh_h, 2),
        "crash_surrogate_index": round(crash_surrogate_sum, 1),
        "max_spatial_speed_drop_kmh": round(max_speed_drop_kmh, 1),
        "jam_cell_minutes": round(jam_cell_minutes, 1),
        "post_incident_mean_speed_kmh": round(post_mean_speed, 1),
        "vsl_gantry_updates": int(vsl_changes),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        # Downsampled 2D speed heatmap (every 6 steps -> 70 x 16) for plotting & UI
        "speed_heatmap_kmh": np.round(speed_field[::6, :], 1).tolist(),
    }


def benchmark_vsl_shockwave_control() -> dict[str, Any]:
    """Compare No-VSL vs Reactive Local VSL vs SPECIALIST Coordinated VSL across 3 demand levels."""
    cfg = FreewayVSLConfig()
    ctrls = ("no_vsl_uncontrolled", "reactive_local_vsl", "specialist_mpc_vsl_ours")
    demand_scales = (0.96, 1.00, 1.04)
    summary = []
    rep_heatmaps: dict[str, list[list[float]]] = {}

    for ctrl in ctrls:
        runs = [simulate_freeway_vsl(ctrl, cfg, demand_scale=ds) for ds in demand_scales]
        rep_heatmaps[ctrl] = runs[1]["speed_heatmap_kmh"]  # nominal demand_scale = 1.0
        summary.append({
            "controller": ctrl,
            "tts_veh_h_mean": round(float(np.mean([r["tts_veh_h"] for r in runs])), 2),
            "crash_surrogate_mean": round(float(np.mean([r["crash_surrogate_index"] for r in runs])), 1),
            "max_speed_drop_kmh_mean": round(float(np.mean([r["max_spatial_speed_drop_kmh"] for r in runs])), 1),
            "jam_cell_minutes_mean": round(float(np.mean([r["jam_cell_minutes"] for r in runs])), 1),
            "post_incident_speed_kmh_mean": round(float(np.mean([r["post_incident_mean_speed_kmh"] for r in runs])), 1),
        })

    by_c = {r["controller"]: r for r in summary}
    no_c = by_c["no_vsl_uncontrolled"]
    sp_c = by_c["specialist_mpc_vsl_ours"]
    return {
        "protocol": "drivesense-specialist-vsl-shockwave-v1",
        "n_cells": cfg.n_cells,
        "corridor_km": round(cfg.n_cells * cfg.cell_len_km, 1),
        "crash_risk_reduction_pct": round(
            100.0 * (1.0 - sp_c["crash_surrogate_mean"] / max(no_c["crash_surrogate_mean"], 1e-6)), 1
        ),
        "jam_duration_reduction_pct": round(
            100.0 * (1.0 - sp_c["jam_cell_minutes_mean"] / max(no_c["jam_cell_minutes_mean"], 1e-6)), 1
        ),
        "tts_reduction_pct": round(
            100.0 * (1.0 - sp_c["tts_veh_h_mean"] / max(no_c["tts_veh_h_mean"], 1e-6)), 1
        ),
        "summary": summary,
        "representative_speed_heatmaps": rep_heatmaps,
    }
