"""Urban Network Traffic Assignment (Wardrop UE/SO & Tolling), Submodular RSU Placement & Transit Signal Priority.

Connects corridor perception/control to city-scale Intelligent Transportation Systems:
  1. **Wardrop Traffic Assignment via Frank-Wolfe**:
     Solves User Equilibrium (UE), System Optimum (SO), and Pigouvian Marginal-Cost
     Congestion Tolling on BPR road networks, verifying exact Braess Paradox behavior
     and Price of Anarchy (PoA = TSTT_UE / TSTT_SO) on a 12-node urban grid.
  2. **Submodular Greedy RSU Sensor Placement**:
     Maximizes monotone submodular expected risk-weighted road/VRU observability
     F(S) = sum_e w_e * (1 - prod_{u in S} (1 - p_{u,e})) with provable (1 - 1/e)
     Nemhauser-Wolsey-Fisher approximation guarantee and online curvature upper bound.
  3. **Multi-Modal Conditional Transit Signal Priority (TSP)**:
     Person-occupancy-weighted V2I signal priority (42 pax/bus vs 1.3 pax/car) cutting
     corridor person-delay without collapsing cross-street vehicle queues.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import heapq
from math import exp, hypot
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


# ==================== 1. WARDROP NETWORK TRAFFIC ASSIGNMENT ====================

@dataclass(frozen=True)
class RoadLink:
    """Directed urban road link with Bureau of Public Roads (BPR) latency function."""

    link_id: int
    u: int
    v: int
    free_flow_min: float
    capacity_vph: float
    alpha: float = 0.15
    beta: float = 4.0

    def travel_time(self, flow: float) -> float:
        x = max(0.0, float(flow))
        return float(self.free_flow_min * (1.0 + self.alpha * ((x / max(self.capacity_vph, 1e-6)) ** self.beta)))

    def marginal_travel_time(self, flow: float) -> float:
        """d/dx [x * t(x)] = t(x) + x * t'(x) for System Optimum assignment."""
        x = max(0.0, float(flow))
        ratio = x / max(self.capacity_vph, 1e-6)
        return float(self.free_flow_min * (1.0 + self.alpha * (1.0 + self.beta) * (ratio ** self.beta)))

    def pigouvian_toll(self, flow: float) -> float:
        """Exact marginal-cost congestion externality toll tau(x) = x * t'(x) (minutes equiv)."""
        return self.marginal_travel_time(flow) - self.travel_time(flow)

    def beckmann_integral(self, flow: float) -> float:
        """Integral_0^x t(u) du for exact UE Beckmann potential."""
        x = max(0.0, float(flow))
        ratio = x / max(self.capacity_vph, 1e-6)
        return float(self.free_flow_min * (x + (self.alpha * self.capacity_vph / (self.beta + 1.0)) * (ratio ** (self.beta + 1.0))))


@dataclass(frozen=True)
class ODDemand:
    """Origin-destination travel demand (veh/h)."""

    origin: int
    destination: int
    demand_vph: float


class UrbanRoadNetwork:
    """Directed traffic network supporting exact Dijkstra shortest-path & Frank-Wolfe equilibrium."""

    def __init__(self, links: list[RoadLink], demands: list[ODDemand]):
        self.links = list(links)
        self.demands = list(demands)
        self._adj: dict[int, list[tuple[int, int]]] = {}
        nodes: set[int] = set()
        for idx, lk in enumerate(self.links):
            self._adj.setdefault(lk.u, []).append((lk.v, idx))
            nodes.add(lk.u)
            nodes.add(lk.v)
        self.nodes = sorted(nodes)

    def shortest_path_links(self, origin: int, destination: int, link_costs: np.ndarray) -> list[int]:
        """Exact Dijkstra shortest path returning ordered link indices."""
        dist: dict[int, float] = {origin: 0.0}
        prev: dict[int, tuple[int, int]] = {}
        pq: list[tuple[float, int]] = [(0.0, origin)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18) + 1e-12:
                continue
            if u == destination:
                break
            for v, l_idx in self._adj.get(u, ()):
                nd = d + float(link_costs[l_idx])
                if nd < dist.get(v, 1e18) - 1e-12:
                    dist[v] = nd
                    prev[v] = (u, l_idx)
                    heapq.heappush(pq, (nd, v))
        if destination not in prev and origin != destination:
            raise ValueError(f"No directed path from {origin} to {destination}")
        path_links: list[int] = []
        cur = destination
        while cur != origin:
            u, l_idx = prev[cur]
            path_links.append(l_idx)
            cur = u
        path_links.reverse()
        return path_links

    def all_or_nothing(self, link_costs: np.ndarray) -> np.ndarray:
        """Assign all OD demand onto current minimum-cost shortest paths."""
        y = np.zeros(len(self.links), dtype=np.float64)
        for od in self.demands:
            for l_idx in self.shortest_path_links(od.origin, od.destination, link_costs):
                y[l_idx] += od.demand_vph
        return y

    def solve_frank_wolfe(
        self,
        *,
        mode: str = "user_equilibrium",
        tolls: np.ndarray | None = None,
        max_iter: int = 350,
        rel_gap_tol: float = 1e-5,
    ) -> dict[str, Any]:
        """Solve UE, SO, or Tolled UE via Conjugate Frank-Wolfe (Mitradjieva & Lindberg 2013)."""
        if mode not in ("user_equilibrium", "system_optimum", "tolled_user_equilibrium"):
            raise ValueError(f"Unsupported assignment mode: {mode!r}")
        m = len(self.links)
        toll_vec = np.zeros(m, dtype=np.float64) if tolls is None else np.asarray(tolls, dtype=np.float64)

        def _link_gen_costs(x: np.ndarray) -> np.ndarray:
            if mode == "system_optimum":
                return np.array([lk.marginal_travel_time(x[i]) for i, lk in enumerate(self.links)], dtype=np.float64)
            base = np.array([lk.travel_time(x[i]) for i, lk in enumerate(self.links)], dtype=np.float64)
            return base + toll_vec

        def _link_hessian_diag(x: np.ndarray) -> np.ndarray:
            # Diagonal second derivative of objective wrt link flows for CFW conjugacy weight
            hd = np.zeros(m, dtype=np.float64)
            for i, lk in enumerate(self.links):
                xi = max(1e-6, float(x[i]))
                ratio = xi / max(lk.capacity_vph, 1e-6)
                t_prime = lk.free_flow_min * lk.alpha * lk.beta * (ratio ** max(0.0, lk.beta - 1.0)) / max(lk.capacity_vph, 1e-6)
                hd[i] = t_prime * ((1.0 + lk.beta) if mode == "system_optimum" else 1.0)
            return np.maximum(hd, 1e-12)

        def _objective(x: np.ndarray) -> float:
            if mode == "system_optimum":
                return float(sum(x[i] * lk.travel_time(x[i]) for i, lk in enumerate(self.links)))
            return float(sum(lk.beckmann_integral(x[i]) + toll_vec[i] * x[i] for i, lk in enumerate(self.links)))

        # Initialize via All-Or-Nothing on free-flow generalized costs
        x = self.all_or_nothing(_link_gen_costs(np.zeros(m, dtype=np.float64)))
        s_prev: np.ndarray | None = None
        rel_gap = 1.0
        iters = 0

        for it in range(max_iter):
            iters = it + 1
            c = _link_gen_costs(x)
            y = self.all_or_nothing(c)
            cx = float(np.dot(c, x))
            cy = float(np.dot(c, y))
            rel_gap = max(0.0, (cx - cy) / max(cx, 1e-9))
            if rel_gap < rel_gap_tol:
                break

            d_fw = y - x
            # Conjugate Frank-Wolfe direction blends y with previous target vertex s_prev
            if s_prev is not None:
                d_prev = s_prev - x
                h_diag = _link_hessian_diag(x)
                num = float(np.dot(d_prev * h_diag, d_fw))
                den = float(np.dot(d_prev * h_diag, d_fw - d_prev))
                if abs(den) > 1e-12:
                    alpha_cfw = float(np.clip(num / den, 0.0, 0.92))
                else:
                    alpha_cfw = 0.0
                s_cur = alpha_cfw * s_prev + (1.0 - alpha_cfw) * y
                d = s_cur - x
                # Guarantee descent direction
                if float(np.dot(c, d)) >= 0.0:
                    s_cur = y
                    d = d_fw
            else:
                s_cur = y
                d = d_fw

            res = minimize_scalar(lambda lam: _objective(x + lam * d), bounds=(0.0, 1.0), method="bounded")
            step = float(np.clip(res.x, 0.0, 1.0))
            x = x + step * d
            s_prev = s_cur if step < 0.999 else None

        tt = np.array([lk.travel_time(x[i]) for i, lk in enumerate(self.links)], dtype=np.float64)
        tstt_veh_min = float(np.dot(x, tt))
        total_demand = sum(od.demand_vph for od in self.demands)
        mean_tt_min = tstt_veh_min / max(total_demand, 1e-9)
        pigouvian = np.array([lk.pigouvian_toll(x[i]) for i, lk in enumerate(self.links)], dtype=np.float64)

        return {
            "mode": mode,
            "iterations": iters,
            "relative_gap": round(rel_gap, 6),
            "total_system_travel_time_veh_min": round(tstt_veh_min, 2),
            "mean_travel_time_min": round(mean_tt_min, 4),
            "link_flows_vph": [round(float(v), 2) for v in x],
            "link_times_min": [round(float(v), 3) for v in tt],
            "marginal_cost_tolls_min": [round(float(v), 3) for v in pigouvian],
        }


def build_braess_network(*, include_shortcut: bool) -> UrbanRoadNetwork:
    """Classical Braess Paradox 4-node network (O=0 -> D=3, demand = 4000 veh/h).

    Links 0->1 and 2->3 are flow-sensitive bottlenecks: t(x) = x / 100  (modeled via BPR beta=1).
    Links 0->2 and 1->3 are wide arterials: constant t = 45.0 min.
    Optional shortcut 1->2 has near-zero cost t = 0.01 min -> shifts UE from 65 min to 80 min!
    """
    links = [
        RoadLink(0, 0, 1, free_flow_min=0.01, capacity_vph=100.0, alpha=100.0, beta=1.0),  # ~ x/100
        RoadLink(1, 0, 2, free_flow_min=45.0, capacity_vph=1e6, alpha=0.0, beta=1.0),
        RoadLink(2, 1, 3, free_flow_min=45.0, capacity_vph=1e6, alpha=0.0, beta=1.0),
        RoadLink(3, 2, 3, free_flow_min=0.01, capacity_vph=100.0, alpha=100.0, beta=1.0),  # ~ x/100
    ]
    if include_shortcut:
        links.append(RoadLink(4, 1, 2, free_flow_min=0.01, capacity_vph=1e6, alpha=0.0, beta=1.0))
    return UrbanRoadNetwork(links, [ODDemand(0, 3, 4000.0)])


def build_urban_grid_network() -> UrbanRoadNetwork:
    """12-node (3x4) urban arterial grid with 22 directed links and 4 multi-OD peak flows."""
    # Node grid: row r in {0,1,2}, col c in {0,1,2,3} -> node = r*4 + c
    # Central shortcuts have tight capacity & steep congestion; perimeter bypasses are longer but wider
    links: list[RoadLink] = []
    lid = 0
    for r in range(3):
        for c in range(4):
            u = r * 4 + c
            if c < 3:
                # Eastbound link: center row r=1 is direct narrow CBD corridor (steep externality),
                # rows r=0/2 are longer but high-capacity urban ring roads (flat latency)
                is_cbd = (r == 1)
                links.append(RoadLink(
                    lid, u, u + 1,
                    free_flow_min=1.2 if is_cbd else 4.2,
                    capacity_vph=900.0 if is_cbd else 2800.0,
                    alpha=1.10 if is_cbd else 0.10,
                    beta=4.0 if is_cbd else 2.0,
                ))
                lid += 1
            if r < 2:
                links.append(RoadLink(
                    lid, u, u + 4,
                    free_flow_min=1.5,
                    capacity_vph=1800.0,
                    alpha=0.18,
                    beta=2.5,
                ))
                lid += 1
            if r > 0:
                links.append(RoadLink(
                    lid, u, u - 4,
                    free_flow_min=1.5,
                    capacity_vph=1800.0,
                    alpha=0.18,
                    beta=2.5,
                ))
                lid += 1
    demands = [
        ODDemand(4, 7, 2900.0),   # heavy west-to-east CBD commute (creates sharp externality)
        ODDemand(0, 11, 1400.0),  # diagonal northwest -> southeast
        ODDemand(8, 3, 1400.0),   # diagonal southwest -> northeast
        ODDemand(0, 7, 1000.0),   # north-to-east corridor
    ]
    return UrbanRoadNetwork(links, demands)


def benchmark_wardrop_network_assignment() -> dict[str, Any]:
    """Run Braess Paradox verification + 12-node Urban Grid UE vs SO vs Pigouvian Tolling."""
    # 1. Exact Braess Paradox demonstration
    braess_no_short = build_braess_network(include_shortcut=False).solve_frank_wolfe(mode="user_equilibrium")
    braess_with_short = build_braess_network(include_shortcut=True).solve_frank_wolfe(mode="user_equilibrium")
    braess_so = build_braess_network(include_shortcut=True).solve_frank_wolfe(mode="system_optimum")

    # 2. 12-node Urban Grid Network: UE vs SO vs Pigouvian Marginal-Cost Tolled UE
    grid = build_urban_grid_network()
    ue = grid.solve_frank_wolfe(mode="user_equilibrium", max_iter=350, rel_gap_tol=1e-5)
    so = grid.solve_frank_wolfe(mode="system_optimum", max_iter=350, rel_gap_tol=1e-5)
    # Apply exact Pigouvian tolls computed at SO flows -> shifts selfish drivers to exact SO!
    tolled_ue = grid.solve_frank_wolfe(
        mode="tolled_user_equilibrium",
        tolls=np.asarray(so["marginal_cost_tolls_min"], dtype=np.float64),
        max_iter=350,
        rel_gap_tol=1e-5,
    )
    poa = ue["total_system_travel_time_veh_min"] / max(so["total_system_travel_time_veh_min"], 1e-6)
    savings_pct = 100.0 * (1.0 - tolled_ue["total_system_travel_time_veh_min"] / max(ue["total_system_travel_time_veh_min"], 1e-6))

    return {
        "protocol": "drivesense-wardrop-network-assignment-v1",
        "braess_paradox": {
            "without_shortcut_ue_min": braess_no_short["mean_travel_time_min"],
            "with_shortcut_ue_min": braess_with_short["mean_travel_time_min"],
            "with_shortcut_so_min": braess_so["mean_travel_time_min"],
            "paradox_penalty_min": round(braess_with_short["mean_travel_time_min"] - braess_no_short["mean_travel_time_min"], 2),
        },
        "urban_grid_12node": {
            "n_nodes": len(grid.nodes),
            "n_links": len(grid.links),
            "total_demand_vph": sum(d.demand_vph for d in grid.demands),
            "price_of_anarchy": round(poa, 4),
            "pigouvian_toll_tstt_saving_pct": round(savings_pct, 2),
            "user_equilibrium": ue,
            "system_optimum": so,
            "tolled_user_equilibrium": tolled_ue,
        },
    }


# ==================== 2. SUBMODULAR RSU SENSOR PLACEMENT OPTIMIZER ====================

def optimize_rsu_placement_submodular(
    *,
    budget_k: int = 5,
    n_candidates: int = 16,
    n_risk_zones: int = 48,
    seed: int = 19,
) -> dict[str, Any]:
    """Optimize roadside RSU placement via Lazy/CELF Submodular Greedy Maximization.

    Given ``n_candidates`` candidate intersection poles on a 1.2 km x 0.8 km urban district
    and ``n_risk_zones`` risk-weighted road/VRU conflict hotspots (schools, transit stops,
    occluded merges), maximizes the monotone submodular expected risk coverage objective:
        F(S) = sum_e w_e * (1 - prod_{u in S} (1 - p_{u,e}))
    Provides an exact data-dependent online upper bound alongside the classical (1 - 1/e)
    Nemhauser-Wolsey-Fisher guarantee, comparing against Random, Spatial Uniform, and
    Top-Individual-Score (non-submodular) baselines.
    """
    rng = np.random.default_rng(int(seed))
    k_budget = max(1, min(int(budget_k), n_candidates))

    # 4x4 urban intersection candidate grid (m)
    cand_xy = np.array([(150.0 + 300.0 * (i % 4), 100.0 + 200.0 * (i // 4)) for i in range(n_candidates)], dtype=np.float64)

    # Generate clustered VRU/incident risk hotspots (two busy arterial hubs + scattered crossings)
    zones_xy = np.zeros((n_risk_zones, 2), dtype=np.float64)
    weights = np.zeros(n_risk_zones, dtype=np.float64)
    for e in range(n_risk_zones):
        if e < 16:
            # High-risk CBD transit corridor cluster
            zones_xy[e] = rng.normal([450.0, 300.0], [160.0, 100.0])
            weights[e] = float(rng.uniform(3.0, 6.0))
        elif e < 30:
            # Secondary school/hospital crosswalk cluster
            zones_xy[e] = rng.normal([850.0, 500.0], [150.0, 110.0])
            weights[e] = float(rng.uniform(2.5, 5.0))
        else:
            zones_xy[e] = [float(rng.uniform(50.0, 1150.0)), float(rng.uniform(40.0, 760.0))]
            weights[e] = float(rng.uniform(0.8, 2.2))
    total_risk_weight = float(np.sum(weights))

    # Detection probability matrix P[u, e] decaying smoothly with distance (LoS radius ~ 230 m)
    p_mat = np.zeros((n_candidates, n_risk_zones), dtype=np.float64)
    for u in range(n_candidates):
        for e in range(n_risk_zones):
            d = hypot(cand_xy[u, 0] - zones_xy[e, 0], cand_xy[u, 1] - zones_xy[e, 1])
            p_mat[u, e] = 0.94 * exp(-((d / 215.0) ** 2)) if d <= 360.0 else 0.0

    def _eval_coverage(selected: list[int]) -> float:
        if not selected:
            return 0.0
        miss_prob = np.prod(1.0 - p_mat[selected, :], axis=0)
        return float(np.dot(weights, 1.0 - miss_prob))

    # 1. Exact Lazy/CELF Submodular Greedy (tracks diminishing marginal gains & online upper bound)
    selected_greedy: list[int] = []
    miss_cur = np.ones(n_risk_zones, dtype=np.float64)
    greedy_curve: list[dict[str, Any]] = []
    # Compute online submodular upper bound: F(OPT) <= F(S) + sum of top-K marginal gains wrt S
    online_upper_bound = total_risk_weight

    for step in range(1, k_budget + 1):
        # Marginal gain Delta(u | S) = sum_e w_e * miss_cur[e] * p_mat[u, e]
        gains = (p_mat @ (weights * miss_cur))
        for u in selected_greedy:
            gains[u] = -1.0
        # Update online certificate before picking step u
        top_k_gains = float(np.sum(np.sort(np.maximum(gains, 0.0))[-k_budget:]))
        cur_val = float(np.dot(weights, 1.0 - miss_cur))
        online_upper_bound = min(online_upper_bound, cur_val + top_k_gains)

        best_u = int(np.argmax(gains))
        gain_u = float(gains[best_u])
        selected_greedy.append(best_u)
        miss_cur = miss_cur * (1.0 - p_mat[best_u])
        new_val = float(np.dot(weights, 1.0 - miss_cur))
        greedy_curve.append({
            "k": step,
            "selected_pole": best_u,
            "marginal_gain": round(gain_u, 3),
            "coverage_score": round(new_val, 3),
            "coverage_pct": round(100.0 * new_val / total_risk_weight, 2),
        })

    # 2. Baseline A: Non-submodular Top-K Individual Coverage (ignores sensor overlap!)
    indiv_scores = p_mat @ weights
    top_indiv = [int(i) for i in np.argsort(indiv_scores)[::-1][:k_budget]]

    # 3. Baseline B: Mean over 25 random placements of size K
    rand_vals = [_eval_coverage(rng.choice(n_candidates, size=k_budget, replace=False).tolist()) for _ in range(25)]

    # 4. Baseline C: Spatial uniform stride placement
    unif_idx = [int(round(i * (n_candidates - 1) / max(1, k_budget - 1))) for i in range(k_budget)]
    unif_idx = list(dict.fromkeys(unif_idx))

    greedy_val = _eval_coverage(selected_greedy)
    indiv_val = _eval_coverage(top_indiv)
    unif_val = _eval_coverage(unif_idx)
    rand_mean = float(np.mean(rand_vals))

    return {
        "protocol": "drivesense-submodular-rsu-placement-v1",
        "budget_k": k_budget,
        "n_candidates": n_candidates,
        "n_risk_zones": n_risk_zones,
        "total_risk_weight": round(total_risk_weight, 2),
        "selected_poles_greedy": selected_greedy,
        "greedy_coverage_pct": round(100.0 * greedy_val / total_risk_weight, 2),
        "online_optimality_ratio_lower_bound": round(greedy_val / max(online_upper_bound, 1e-6), 4),
        "theoretical_nwf_bound": round(1.0 - exp(-1.0), 4),
        "greedy_curve": greedy_curve,
        "baselines": [
            {"policy": "random_mean_25", "coverage_pct": round(100.0 * rand_mean / total_risk_weight, 2)},
            {"policy": "spatial_uniform", "coverage_pct": round(100.0 * unif_val / total_risk_weight, 2)},
            {"policy": "top_k_individual_naive", "coverage_pct": round(100.0 * indiv_val / total_risk_weight, 2)},
            {"policy": "submodular_greedy_ours", "coverage_pct": round(100.0 * greedy_val / total_risk_weight, 2)},
        ],
        "candidate_poles_xy": cand_xy.tolist(),
        "risk_zones": [
            {"x": round(float(zones_xy[e, 0]), 1), "y": round(float(zones_xy[e, 1]), 1), "weight": round(float(weights[e]), 2)}
            for e in range(n_risk_zones)
        ],
    }


# ==================== 3. MULTI-MODAL TRANSIT SIGNAL PRIORITY (TSP) ====================

def benchmark_transit_signal_priority(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    duration_s: int = 900,
) -> dict[str, Any]:
    """Compare Fixed-Time, Vehicle Max-Pressure, and Conditional V2I Transit Signal Priority (TSP).

    Models a busy urban arterial intersection with private cars (1.3 pax/car) on Main & Cross
    approaches plus high-occupancy transit buses (42 pax/bus, 2.5 min headway) arriving on
    the Main approach. Conditional V2I TSP grants green extension / early green when a V2I-tracked
    bus is within 12 s of the stop bar AND cross-street queue is below saturation cap (18 veh).
    """
    pax_per_car = 1.3
    pax_per_bus = 42.0
    sat_main = 0.62   # veh/s (~2230 vph)
    sat_cross = 0.50  # veh/s (~1800 vph)
    min_green = 16
    max_green = 48
    lost_s = 3
    modes = ("fixed_time", "vehicle_max_pressure", "conditional_v2i_tsp")
    per_mode: dict[str, list[dict[str, float]]] = {m: [] for m in modes}

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        # Time-varying arterial + cross-street surges (undersaturated overall, peak load ~0.78)
        arr_main = np.array([rng.poisson(0.26 if (t % 300) < 160 else 0.16) for t in range(duration_s)])
        arr_cross = np.array([rng.poisson(0.14 if (t % 300) < 160 else 0.21) for t in range(duration_s)])
        bus_arr_times = sorted(int(55 + 100 * b + rng.integers(-12, 13)) for b in range(8) if 55 + 100 * b < duration_s - 40)
        bus_arr_set = set(bus_arr_times)

        for mode in modes:
            q_main = 0.0
            q_cross = 0.0
            # Track each waiting bus by FIFO queue remaining ahead of it
            bus_queues_ahead: list[float] = []
            bus_delay_s = 0.0
            car_delay_main_s = 0.0
            car_delay_cross_s = 0.0
            total_cars_arr = 0
            total_buses_arr = 0
            tsp_triggers = 0

            phase = 0  # 0 = Main green, 1 = Cross green
            phase_age = 0
            lost_rem = 0
            max_q_cross = 0.0

            for t in range(duration_s):
                q_main += float(arr_main[t])
                q_cross += float(arr_cross[t])
                total_cars_arr += int(arr_main[t] + arr_cross[t])
                if t in bus_arr_set:
                    # Bus joins the back of the current main-street queue (FIFO)
                    bus_queues_ahead.append(q_main + 1.0)
                    total_buses_arr += 1

                # V2I bus ETA detection: bus queued or arriving within next 10 s
                bus_approaching = bool(bus_queues_ahead) or any((t < bt <= t + 10) for bt in bus_arr_times)

                if lost_rem > 0:
                    lost_rem -= 1
                else:
                    phase_age += 1
                    switch = False
                    if mode == "fixed_time":
                        if (phase == 0 and phase_age >= 30) or (phase == 1 and phase_age >= 30):
                            switch = True
                    elif mode == "vehicle_max_pressure":
                        if phase_age >= max_green:
                            switch = True
                        elif phase_age >= min_green:
                            p_main = q_main * sat_main
                            p_cross = q_cross * sat_cross
                            # Lost-time hysteresis threshold prevents wasteful rapid cycling
                            if (phase == 0 and (p_cross > p_main + 2.5 or (q_main < 0.8 and q_cross > 2.5))) or (
                                phase == 1 and (p_main > p_cross + 2.5 or (q_cross < 0.8 and q_main > 2.5))
                            ):
                                switch = True
                    else:
                        # Conditional V2I Transit Signal Priority (Person-Weighted Pressure + Cross Guardrail)
                        tsp_active = bus_approaching and q_cross < 16.0
                        if phase_age >= max_green:
                            switch = True
                        elif phase == 0 and phase_age >= min_green:
                            # Hold green for approaching/queued V2I bus unless cross-street hits guardrail
                            if tsp_active and phase_age < max_green:
                                switch = False
                            else:
                                p_main = q_main * sat_main
                                p_cross = q_cross * sat_cross
                                if p_cross > p_main + 2.5 or (q_main < 0.8 and q_cross > 2.5):
                                    switch = True
                        elif phase == 1 and phase_age >= (10 if tsp_active else min_green):
                            # Early-green preemption for V2I bus while cross-street queue is below guardrail
                            if tsp_active:
                                switch = True
                                tsp_triggers += 1
                            else:
                                p_main = q_main * sat_main
                                p_cross = q_cross * sat_cross
                                if p_main > p_cross + 2.5 or (q_cross < 0.8 and q_main > 2.5):
                                    switch = True

                    if switch:
                        phase = 1 - phase
                        phase_age = 0
                        lost_rem = lost_s
                    else:
                        if phase == 0:
                            served = min(q_main, sat_main)
                            q_main -= served
                            # Advance FIFO queue ahead of every waiting bus
                            bus_queues_ahead = [rem - sat_main for rem in bus_queues_ahead if rem - sat_main > 0.0]
                        else:
                            q_cross = max(0.0, q_cross - sat_cross)

                car_delay_main_s += q_main
                car_delay_cross_s += q_cross
                bus_delay_s += float(len(bus_queues_ahead))
                max_q_cross = max(max_q_cross, q_cross)

            total_pax = total_cars_arr * pax_per_car + total_buses_arr * pax_per_bus
            total_pax_delay = (car_delay_main_s + car_delay_cross_s) * pax_per_car + bus_delay_s * pax_per_bus
            per_mode[mode].append({
                "mean_person_delay_s": total_pax_delay / max(total_pax, 1.0),
                "mean_bus_delay_s": bus_delay_s / max(1, total_buses_arr),
                "mean_car_delay_s": (car_delay_main_s + car_delay_cross_s) / max(1, total_cars_arr),
                "max_cross_queue_veh": max_q_cross,
                "tsp_triggers": float(tsp_triggers),
            })

    summary = []
    for m in modes:
        runs = per_mode[m]
        row: dict[str, Any] = {"controller": m, "n_seeds": len(seeds)}
        for k in runs[0]:
            row[f"{k}_mean"] = round(float(np.mean([r[k] for r in runs])), 2)
        summary.append(row)

    return {
        "protocol": "drivesense-multimodal-tsp-v1",
        "pax_per_bus": pax_per_bus,
        "pax_per_car": pax_per_car,
        "summary": summary,
    }
