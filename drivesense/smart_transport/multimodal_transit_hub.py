"""Multi-Modal Urban Mobility Equilibrium: Nested Logit Discrete Choice + Revenue-Neutral MaaS Pricing.

Models coupled mode-choice & road-congestion equilibrium for a 12,000-commuter metropolitan
corridor choosing among 4 urban transport modes across two income groups (Ben-Akiva & Lerman,
Discrete Choice Analysis):
  - **Nest 1 (Private Motorized)**: Private Auto (BPR link congestion + parking + optional cordon toll)
  - **Nest 2 (Public & Shared Transit)**:
      1. Express Bus / BRT (mixed-lane vs dedicated bus lane + crowding disutility)
      2. Rail + AMoD First-Mile Feeder (high speed + feeder wait/fare subsidy)
  - **Nest 3 (Active Micro-Mobility)**: E-Bike / Cycling (distance-sensitive, zero congestion, zero tailpipe CO2)

Solves exact fixed-point Nested-Logit + BPR equilibrium via Method of Successive Averages (MSA)
across 4 municipal policies, quantifying Mode Share, Door-to-Door Generalized Cost, Per-Capita CO2,
and Low-Income Commuter Consumer Surplus (Logsum Welfare Equity)!
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, log
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CorridorPolicy:
    """Municipal multi-modal transport policy bundle."""

    name: str
    cordon_car_toll_usd: float = 0.0          # Peak-hour congestion charge for private cars
    dedicated_bus_lane: bool = False          # Reallocate 1 road lane to BRT (reduces car cap, isolates bus speed!)
    transit_bus_priority_speed_gain: float = 0.0  # Extra bus speed from V2I TSP (km/h)
    maas_feeder_subsidy_usd: float = 0.0      # Revenue-recycled subsidy on Rail+AMoD first-mile feeder
    maas_wait_reduction_min: float = 0.0      # Integrated MaaS dispatch synchronization cut in feeder wait


def solve_multimodal_nested_logit_equilibrium(
    policy: CorridorPolicy,
    *,
    total_commuters: float = 12000.0,
    trip_length_km: float = 12.0,
    car_occupancy: float = 1.25,
    max_iters: int = 120,
) -> dict[str, Any]:
    """Solve coupled 2-income-group Nested-Logit + BPR road congestion fixed point via MSA."""
    # Two commuter classes: 55% Lower/Middle-Income (VOT = $12/h), 45% High-Income (VOT = $32/h)
    groups = [
        {"name": "low_mid_income", "share": 0.55, "vot_usd_per_min": 12.0 / 60.0, "beta_cost": -0.34, "asc_car": 0.55},
        {"name": "high_income", "share": 0.45, "vot_usd_per_min": 32.0 / 60.0, "beta_cost": -0.14, "asc_car": 1.35},
    ]

    # Roadway capacity (veh/h): 3 lanes x 1800 = 5400 vph, or 2 lanes = 3800 vph if 1 dedicated BRT lane
    road_cap_vph = 3800.0 if policy.dedicated_bus_lane else 5400.0
    t0_car_min = (trip_length_km / 48.0) * 60.0   # 15.0 min free-flow car time
    bus_cap_pax = 5200.0
    rail_cap_pax = 7500.0
    lambda_transit = 0.65  # Nested-logit dissimilarity parameter inside Public/Shared Transit nest (0 < lam <= 1)

    # Initial mode demand guesses (commuters/hr): [car, bus, rail_amod, ebike]
    q_modes = np.array([0.48, 0.20, 0.22, 0.10], dtype=np.float64) * total_commuters
    logsum_welfare: dict[str, float] = {}
    group_shares: dict[str, list[float]] = {}

    for it in range(1, max_iters + 1):
        car_vehs = q_modes[0] / car_occupancy
        # BPR road travel time (min)
        bpr_mult = 1.0 + 0.35 * ((car_vehs / road_cap_vph) ** 3.2)
        t_car = t0_car_min * bpr_mult + 4.0  # +4 min parking search

        # Express Bus / BRT travel time (isolated from car jam if dedicated lane + V2I TSP!)
        if policy.dedicated_bus_lane:
            v_bus_kmh = 28.0 + policy.transit_bus_priority_speed_gain
            t_bus_iv = (trip_length_km / v_bus_kmh) * 60.0
        else:
            t_bus_iv = (trip_length_km / (22.0 + policy.transit_bus_priority_speed_gain)) * 60.0 * (1.0 + 0.22 * ((car_vehs / road_cap_vph) ** 2.8))
        bus_crowd_pen = 1.0 + 0.35 * max(0.0, q_modes[1] / bus_cap_pax - 0.65)
        t_bus_eff = t_bus_iv * bus_crowd_pen + 7.5  # walk + wait time

        # Rail + AMoD First-Mile Feeder
        rail_crowd_pen = 1.0 + 0.22 * max(0.0, q_modes[2] / rail_cap_pax - 0.70)
        t_rail_iv = (trip_length_km / 40.0) * 60.0 * rail_crowd_pen
        t_rail_access = max(3.5, 9.5 - policy.maas_wait_reduction_min)
        t_rail_eff = t_rail_iv + t_rail_access

        # Active / E-Bike (21 km/h dedicated bikeway, zero traffic congestion)
        t_ebike = (trip_length_km / 21.0) * 60.0

        # Monetary out-of-pocket costs ($)
        c_car = 3.20 + policy.cordon_car_toll_usd  # fuel + parking + cordon toll
        c_bus = 1.50
        c_rail = max(1.20, 3.80 - policy.maas_feeder_subsidy_usd)
        c_ebike = 0.60

        q_next = np.zeros(4, dtype=np.float64)
        for g in groups:
            vot = g["vot_usd_per_min"]
            bc = g["beta_cost"]
            # Systematic utilities V_m = beta_cost * (Cost_m + VOT * Time_m) + ASC_m
            v_car = bc * (c_car + vot * t_car) + g["asc_car"]
            v_bus = bc * (c_bus + vot * t_bus_eff) + 0.15
            v_rail = bc * (c_rail + vot * t_rail_eff) + 0.30
            v_ebike = bc * (c_ebike + vot * t_ebike) - 0.55

            # Nested Logit: Transit Nest inclusive value IV = log(exp(v_bus/lam) + exp(v_rail/lam))
            m_tr = max(v_bus / lambda_transit, v_rail / lambda_transit)
            iv_tr = m_tr + log(exp(v_bus / lambda_transit - m_tr) + exp(v_rail / lambda_transit - m_tr))
            v_nest_tr = lambda_transit * iv_tr

            # Upper-level nest probabilities: {Car, TransitNest, E-Bike}
            m_up = max(v_car, v_nest_tr, v_ebike)
            e_car = exp(v_car - m_up)
            e_tr = exp(v_nest_tr - m_up)
            e_eb = exp(v_ebike - m_up)
            denom_up = e_car + e_tr + e_eb
            p_car = e_car / denom_up
            p_tr = e_tr / denom_up
            p_eb = e_eb / denom_up

            # Conditional lower-level probabilities inside Transit Nest
            p_bus_given_tr = exp(v_bus / lambda_transit - iv_tr)
            p_rail_given_tr = exp(v_rail / lambda_transit - iv_tr)
            probs = np.array([p_car, p_tr * p_bus_given_tr, p_tr * p_rail_given_tr, p_eb], dtype=np.float64)
            q_next += (total_commuters * g["share"]) * probs

            # Exact Small & Rosen (1981) Consumer Surplus (Logsum / |beta_cost| in USD/commuter)
            logsum_val = m_up + log(denom_up)
            logsum_welfare[g["name"]] = float(logsum_val / abs(bc))
            group_shares[g["name"]] = [round(float(x), 4) for x in probs]

        step = 1.0 / (it ** 0.65 + 2.0)
        diff = float(np.max(np.abs(q_next - q_modes))) / total_commuters
        q_modes = (1.0 - step) * q_modes + step * q_next
        if diff < 1e-6:
            break

    shares = q_modes / total_commuters
    # Real lifecycle tailpipe CO2 per commuter-trip (g CO2 / passenger-km * trip_length_km):
    # Private car ~148 g/pkm (185/1.25), Express Bus ~42 g/pkm, Electric Rail+EV Feeder ~18 g/pkm, E-Bike ~4 g/pkm
    co2_per_commuter_g = trip_length_km * (
        shares[0] * 148.0 + shares[1] * 42.0 + shares[2] * 18.0 + shares[3] * 4.0
    )
    mean_tt_min = float(shares[0] * t_car + shares[1] * t_bus_eff + shares[2] * t_rail_eff + shares[3] * t_ebike)
    toll_rev = float(q_modes[0] * policy.cordon_car_toll_usd)
    subsidy_cost = float(q_modes[2] * policy.maas_feeder_subsidy_usd)
    net_fiscal_usd = toll_rev - subsidy_cost

    return {
        "policy": policy.name,
        "mode_shares": {
            "private_car": round(float(shares[0]), 4),
            "express_bus_brt": round(float(shares[1]), 4),
            "rail_plus_amod": round(float(shares[2]), 4),
            "ebike_active": round(float(shares[3]), 4),
        },
        "transit_plus_active_share": round(float(1.0 - shares[0]), 4),
        "car_travel_time_min": round(float(t_car), 2),
        "bus_travel_time_min": round(float(t_bus_eff), 2),
        "mean_commuter_time_min": round(mean_tt_min, 2),
        "co2_g_per_commuter_trip": round(float(co2_per_commuter_g), 1),
        "low_income_welfare_usd": round(logsum_welfare["low_mid_income"], 2),
        "high_income_welfare_usd": round(logsum_welfare["high_income"], 2),
        "toll_revenue_usd_hr": round(toll_rev, 0),
        "subsidy_spend_usd_hr": round(subsidy_cost, 0),
        "net_fiscal_balance_usd_hr": round(net_fiscal_usd, 0),
    }


def benchmark_multimodal_maas_policies() -> dict[str, Any]:
    """Compare 4 urban mobility policies on mode shift, CO2 emissions, travel time & social equity."""
    policies = [
        CorridorPolicy("status_quo_unpriced"),
        CorridorPolicy("dedicated_brt_lane", dedicated_bus_lane=True, transit_bus_priority_speed_gain=4.0),
        CorridorPolicy("cordon_pricing_only", cordon_car_toll_usd=5.50),
        CorridorPolicy(
            "integrated_maas_pricing_subsidy_ours",
            cordon_car_toll_usd=5.50,
            dedicated_bus_lane=True,
            transit_bus_priority_speed_gain=5.0,
            maas_feeder_subsidy_usd=2.10,
            maas_wait_reduction_min=4.5,
        ),
    ]
    rows = [solve_multimodal_nested_logit_equilibrium(p) for p in policies]
    base = rows[0]
    ours = rows[-1]
    for r in rows:
        r["co2_reduction_vs_sq_pct"] = round(100.0 * (1.0 - r["co2_g_per_commuter_trip"] / max(base["co2_g_per_commuter_trip"], 1e-6)), 1)
        r["low_income_welfare_delta_usd"] = round(r["low_income_welfare_usd"] - base["low_income_welfare_usd"], 2)

    return {
        "protocol": "drivesense-multimodal-nested-logit-maas-v1",
        "co2_reduction_pct": ours["co2_reduction_vs_sq_pct"],
        "low_income_equity_gain_usd": ours["low_income_welfare_delta_usd"],
        "rows": rows,
    }
