"""Hidden Markov Model (HMM) Road-Network Map Matching with Exact Viterbi Decoding.

Implements Newson & Krumm (ACM SIGSPATIAL 2009) probabilistic map matching for noisy
GPS / V2X floating-car probes in dense urban canyons with parallel streets and overpasses:
  - Exact orthogonal point-to-segment projection onto directed road links
  - Gaussian lateral emission model + optional wrapped-heading likelihood for V2X/IMU probes
  - Exponential route-vs-great-circle transition probability using Dijkstra network shortest paths
  - Exact Viterbi dynamic programming with backpointer decoding for globally optimal MAP routes
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from math import atan2, cos, hypot, log, pi, sin, sqrt
import time
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MapEdge:
    """Directed urban road link between two 2D metric nodes."""

    edge_id: str
    u: int
    v: int
    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    length_m: float
    heading_rad: float
    speed_limit_mps: float = 15.0


class RoadMapGraph:
    """Directed planar urban street network with projection & Dijkstra shortest-path queries."""

    def __init__(self, nodes_xy: dict[int, tuple[float, float]], edges: list[MapEdge]):
        self.nodes_xy = dict(nodes_xy)
        self.edges = list(edges)
        self.edge_by_id: dict[str, MapEdge] = {e.edge_id: e for e in self.edges}
        self.out_adj: dict[int, list[MapEdge]] = {nid: [] for nid in self.nodes_xy}
        for e in self.edges:
            self.out_adj.setdefault(e.u, []).append(e)
        self._node_dist_cache: dict[int, dict[int, float]] = {}

    @staticmethod
    def project_point_to_edge(pt_xy: tuple[float, float], edge: MapEdge) -> tuple[tuple[float, float], float, float]:
        """Return ``((x_snap, y_snap), perpendicular_dist_m, along_s_m)``."""
        ax, ay = edge.start_xy
        bx, by = edge.end_xy
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            return (ax, ay), hypot(pt_xy[0] - ax, pt_xy[1] - ay), 0.0
        t = ((pt_xy[0] - ax) * dx + (pt_xy[1] - ay) * dy) / l2
        t_c = max(0.0, min(1.0, t))
        sx, sy = ax + t_c * dx, ay + t_c * dy
        dist = hypot(pt_xy[0] - sx, pt_xy[1] - sy)
        return (sx, sy), dist, t_c * edge.length_m

    def _dijkstra_from_node(self, src: int) -> dict[int, float]:
        if src in self._node_dist_cache:
            return self._node_dist_cache[src]
        dist: dict[int, float] = {src: 0.0}
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18):
                continue
            for e in self.out_adj.get(u, ()):
                nd = d + e.length_m
                if nd < dist.get(e.v, 1e18):
                    dist[e.v] = nd
                    heapq.heappush(pq, (nd, e.v))
        self._node_dist_cache[src] = dist
        return dist

    def shortest_route_distance(
        self,
        edge_a: MapEdge,
        s_a: float,
        edge_b: MapEdge,
        s_b: float,
        *,
        max_dist_m: float = 350.0,
    ) -> float:
        """Exact directed network shortest path from ``(edge_a, s_a)`` to ``(edge_b, s_b)``."""
        # Case 1: advancing (or slight GPS jitter backward <= 6 m) on the same directed edge
        if edge_a.edge_id == edge_b.edge_id:
            if s_b >= s_a - 6.0:
                return max(0.0, s_b - s_a)
            # Otherwise must loop around the block from edge_a.v back to edge_b.u
        rem_a = max(0.0, edge_a.length_m - s_a)
        if edge_a.v == edge_b.u:
            return rem_a + s_b
        dists = self._dijkstra_from_node(edge_a.v)
        mid = dists.get(edge_b.u, 1e9)
        tot = rem_a + mid + s_b
        return tot if tot <= max_dist_m else 1e9

    def are_topologically_reachable(self, edge_id_a: str, edge_id_b: str, max_hops: int = 3) -> bool:
        """Check whether ``edge_id_b`` is reachable from ``edge_id_a`` within ``max_hops`` links."""
        if edge_id_a == edge_id_b:
            return True
        ea = self.edge_by_id[edge_id_a]
        eb = self.edge_by_id[edge_id_b]
        if ea.v == eb.u:
            return True
        frontier = {ea.v}
        for _ in range(max_hops - 1):
            nxt: set[int] = set()
            for u in frontier:
                for e in self.out_adj.get(u, ()):
                    if e.u == eb.u and e.v == eb.v:
                        return True
                    if e.v == eb.u:
                        return True
                    nxt.add(e.v)
            frontier = nxt
            if not frontier:
                break
        return False


def build_dense_urban_grid_map(
    *,
    rows: int = 4,
    cols: int = 4,
    block_m: float = 85.0,
    avenue_sep_m: float = 24.0,
) -> RoadMapGraph:
    """Build a realistic 4x4 urban street grid with closely spaced parallel service roads."""
    nodes_xy: dict[int, tuple[float, float]] = {}
    nid = 0
    grid_id: dict[tuple[int, int], int] = {}
    for r in range(rows):
        for c in range(cols):
            # Add realistic non-uniform parallel spacing to create genuine urban-canyon ambiguity
            x = c * block_m
            y = r * block_m if r < 2 else (block_m + avenue_sep_m + (r - 2) * block_m)
            nodes_xy[nid] = (float(x), float(y))
            grid_id[(r, c)] = nid
            nid += 1

    edges: list[MapEdge] = []

    def _add(u: int, v: int, tag: str) -> None:
        ax, ay = nodes_xy[u]
        bx, by = nodes_xy[v]
        length = hypot(bx - ax, by - ay)
        hdg = atan2(by - ay, bx - ax)
        edges.append(MapEdge(edge_id=f"{tag}_{u}_{v}", u=u, v=v, start_xy=(ax, ay), end_xy=(bx, by), length_m=length, heading_rad=hdg))

    for r in range(rows):
        for c in range(cols):
            u = grid_id[(r, c)]
            # Bidirectional horizontal streets except parallel one-way arterial couplet on rows 1 & 2
            if c + 1 < cols:
                v = grid_id[(r, c + 1)]
                if r != 2:  # Row 2 is westbound one-way parallel arterial
                    _add(u, v, "E")
                if r != 1:  # Row 1 is eastbound one-way parallel arterial
                    _add(v, u, "W")
            if r + 1 < rows:
                v = grid_id[(r + 1, c)]
                _add(u, v, "N")
                _add(v, u, "S")

    # Add a realistic diagonal arterial shortcut across the central district
    _add(grid_id[(0, 0)], grid_id[(1, 1)], "DIAG")
    _add(grid_id[(1, 1)], grid_id[(2, 2)], "DIAG")
    _add(grid_id[(2, 2)], grid_id[(3, 3)], "DIAG")

    return RoadMapGraph(nodes_xy, edges)


def _angle_diff(a: float, b: float) -> float:
    return (a - b + pi) % (2.0 * pi) - pi


class HMMMapMatcher:
    """Newson & Krumm (2009) HMM Map Matcher with exact Viterbi dynamic programming."""

    def __init__(
        self,
        road_map: RoadMapGraph,
        *,
        sigma_z_m: float = 9.0,
        beta_m: float = 8.0,
        search_radius_m: float = 55.0,
        max_candidates: int = 8,
        heading_sigma_rad: float | None = 0.55,
    ):
        self.road_map = road_map
        self.sigma_z_m = max(1.0, float(sigma_z_m))
        self.beta_m = max(1.0, float(beta_m))
        self.search_radius_m = float(search_radius_m)
        self.max_candidates = int(max_candidates)
        self.heading_sigma_rad = heading_sigma_rad

    def _candidates(self, pt_xy: tuple[float, float]) -> list[tuple[MapEdge, tuple[float, float], float, float]]:
        cands = []
        for e in self.road_map.edges:
            snap, d, s = self.road_map.project_point_to_edge(pt_xy, e)
            if d <= self.search_radius_m:
                cands.append((e, snap, d, s))
        cands.sort(key=lambda item: item[2])
        if not cands:
            # Fallback to nearest edge globally so matcher never drops a timestamp
            all_c = [(e, *self.road_map.project_point_to_edge(pt_xy, e)) for e in self.road_map.edges]
            all_c.sort(key=lambda item: item[2])
            return all_c[: max(1, min(3, len(all_c)))]
        return cands[: self.max_candidates]

    def _emission_logp(self, perp_dist_m: float, edge_hdg: float, probe_hdg: float | None) -> float:
        lp = -0.5 * (perp_dist_m / self.sigma_z_m) ** 2 - log(sqrt(2.0 * pi) * self.sigma_z_m)
        if probe_hdg is not None and self.heading_sigma_rad is not None:
            ang = abs(_angle_diff(probe_hdg, edge_hdg))
            lp += -0.5 * (ang / self.heading_sigma_rad) ** 2
        return lp

    def match_naive_nearest(self, probes_xy: list[tuple[float, float]]) -> list[dict[str, Any]]:
        """Baseline: independent nearest-link snapping without road-network topology."""
        out = []
        for pt in probes_xy:
            best = min(
                ((e, *self.road_map.project_point_to_edge(pt, e)) for e in self.road_map.edges),
                key=lambda item: item[2],
            )
            out.append({"edge_id": best[0].edge_id, "snapped_xy": best[1], "dist_m": best[2], "s_m": best[3]})
        return out

    def match_viterbi(
        self,
        probes_xy: list[tuple[float, float]],
        *,
        probes_heading_rad: list[float | None] | None = None,
    ) -> dict[str, Any]:
        """Run exact Viterbi decoding over the candidate road-link trellis."""
        t0 = time.perf_counter()
        n = len(probes_xy)
        if n == 0:
            return {"matched": [], "total_log_prob": 0.0, "solve_ms": 0.0}

        hdgs = probes_heading_rad if probes_heading_rad is not None else [None] * n
        trellis_cands = [self._candidates(pt) for pt in probes_xy]

        dp: list[list[float]] = []
        back: list[list[int]] = []

        # t = 0 initialization
        dp0 = [self._emission_logp(d, e.heading_rad, hdgs[0]) for (e, _sn, d, _s) in trellis_cands[0]]
        dp.append(dp0)
        back.append([-1] * len(dp0))

        # Dynamic programming recursion t = 1 .. n-1
        for t in range(1, n):
            euclid = hypot(probes_xy[t][0] - probes_xy[t - 1][0], probes_xy[t][1] - probes_xy[t - 1][1])
            cur_cands = trellis_cands[t]
            prev_cands = trellis_cands[t - 1]
            dp_t = [-1e18] * len(cur_cands)
            bk_t = [0] * len(cur_cands)

            for j, (ej, _snj, dj, sj) in enumerate(cur_cands):
                em_j = self._emission_logp(dj, ej.heading_rad, hdgs[t])
                best_val = -1e18
                best_i = 0
                for i, (ei, _sni, _di, si) in enumerate(prev_cands):
                    r_dist = self.road_map.shortest_route_distance(ei, si, ej, sj, max_dist_m=max(260.0, euclid * 3.5 + 90.0))
                    if r_dist >= 1e8:
                        trans = -42.0  # Soft break penalty if probe jumps across disconnected links
                    else:
                        trans = -abs(r_dist - euclid) / self.beta_m - log(self.beta_m)
                    val = dp[t - 1][i] + trans + em_j
                    if val > best_val:
                        best_val = val
                        best_i = i
                dp_t[j] = best_val
                bk_t[j] = best_i
            dp.append(dp_t)
            back.append(bk_t)

        # Backtrack globally optimal MAP link sequence
        idx = int(np.argmax(dp[-1]))
        total_lp = float(dp[-1][idx])
        seq_idx = [0] * n
        seq_idx[-1] = idx
        for t in range(n - 1, 0, -1):
            idx = back[t][idx]
            seq_idx[t - 1] = idx

        matched = []
        for t in range(n):
            e, snap, d, s = trellis_cands[t][seq_idx[t]]
            matched.append({"edge_id": e.edge_id, "snapped_xy": snap, "dist_m": round(d, 3), "s_m": round(s, 3)})

        return {
            "matched": matched,
            "total_log_prob": round(total_lp, 3),
            "solve_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


def benchmark_hmm_map_matching(
    *,
    seeds: tuple[int, ...] = (19, 31, 47, 61, 73),
    gps_sigma_m: float = 10.5,
    outlier_prob: float = 0.08,
) -> dict[str, Any]:
    """5-seed urban-canyon GPS/V2X map matching benchmark on a 4x4 grid with parallel one-way arterials."""
    road_map = build_dense_urban_grid_map()

    # Construct a realistic multi-turn urban route traversing parallel one-way couplets & diagonal arterial
    def _find_edge(u: int, v: int) -> MapEdge:
        for e in road_map.out_adj[u]:
            if e.v == v:
                return e
        raise ValueError(f"No edge {u}->{v}")

    # Node IDs in 4x4 grid: row*4 + col
    route_nodes = [0, 5, 6, 7, 11, 10, 9, 13, 14, 15]
    route_edges = [_find_edge(route_nodes[i], route_nodes[i + 1]) for i in range(len(route_nodes) - 1)]

    # Sample ground-truth vehicle positions every ~16 m along the route
    gt_points: list[tuple[tuple[float, float], str, float]] = []
    step_m = 16.0
    for e in route_edges:
        n_pts = max(2, int(round(e.length_m / step_m)))
        for k in range(n_pts):
            frac = (k + 0.5) / n_pts
            px = e.start_xy[0] + frac * (e.end_xy[0] - e.start_xy[0])
            py = e.start_xy[1] + frac * (e.end_xy[1] - e.start_xy[1])
            gt_points.append(((px, py), e.edge_id, e.heading_rad))

    matcher_pos = HMMMapMatcher(road_map, sigma_z_m=gps_sigma_m, beta_m=9.0, heading_sigma_rad=None)
    matcher_hdg = HMMMapMatcher(road_map, sigma_z_m=gps_sigma_m, beta_m=9.0, heading_sigma_rad=0.55)

    methods = ("naive_nearest_link", "hmm_viterbi_position", "hmm_viterbi_heading_ours")
    stats: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    rep_trace: dict[str, Any] = {}

    for sd_idx, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        probes_xy: list[tuple[float, float]] = []
        probes_hdg: list[float] = []
        for (gx, gy), _eid, ghdg in gt_points:
            sig = gps_sigma_m * (2.2 if rng.random() < outlier_prob else 1.0)
            probes_xy.append((gx + float(rng.normal(0.0, sig)), gy + float(rng.normal(0.0, sig))))
            probes_hdg.append(ghdg + float(rng.normal(0.0, 0.25)))

        t0 = time.perf_counter()
        res_naive = matcher_pos.match_naive_nearest(probes_xy)
        ms_naive = (time.perf_counter() - t0) * 1000.0
        res_pos = matcher_pos.match_viterbi(probes_xy)
        res_hdg = matcher_hdg.match_viterbi(probes_xy, probes_heading_rad=probes_hdg)

        for name, matched, ms in (
            ("naive_nearest_link", res_naive, ms_naive),
            ("hmm_viterbi_position", res_pos["matched"], res_pos["solve_ms"]),
            ("hmm_viterbi_heading_ours", res_hdg["matched"], res_hdg["solve_ms"]),
        ):
            acc = float(np.mean([m["edge_id"] == gt[1] for m, gt in zip(matched, gt_points)]))
            cont = float(
                np.mean([
                    road_map.are_topologically_reachable(matched[i]["edge_id"], matched[i + 1]["edge_id"])
                    for i in range(len(matched) - 1)
                ])
            )
            rmse = sqrt(
                float(
                    np.mean([
                        (m["snapped_xy"][0] - gt[0][0]) ** 2 + (m["snapped_xy"][1] - gt[0][1]) ** 2
                        for m, gt in zip(matched, gt_points)
                    ])
                )
            )
            stats[name].append({"link_acc": acc, "topo_cont": cont, "pos_rmse_m": rmse, "solve_ms": ms})

        if sd_idx == 0:
            rep_trace = {
                "gt_xy": [[round(p[0][0], 1), round(p[0][1], 1)] for p in gt_points],
                "probes_xy": [[round(p[0], 1), round(p[1], 1)] for p in probes_xy],
                "naive_xy": [[round(m["snapped_xy"][0], 1), round(m["snapped_xy"][1], 1)] for m in res_naive],
                "hmm_hdg_xy": [[round(m["snapped_xy"][0], 1), round(m["snapped_xy"][1], 1)] for m in res_hdg["matched"]],
            }

    summary = []
    for name in methods:
        runs = stats[name]
        summary.append({
            "method": name,
            "n_seeds": len(seeds),
            "link_accuracy_mean": round(float(np.mean([r["link_acc"] for r in runs])), 4),
            "topological_continuity_mean": round(float(np.mean([r["topo_cont"] for r in runs])), 4),
            "snapped_pos_rmse_m_mean": round(float(np.mean([r["pos_rmse_m"] for r in runs])), 3),
            "mean_solve_ms": round(float(np.mean([r["solve_ms"] for r in runs])), 2),
        })

    return {
        "protocol": "drivesense-hmm-viterbi-map-matching-v1",
        "gps_sigma_m": gps_sigma_m,
        "n_probes_per_route": len(gt_points),
        "summary": summary,
        "representative_trace": rep_trace,
    }
