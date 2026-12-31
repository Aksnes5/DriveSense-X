"""Globally optimal Tracklet Graph Stitching via minimum-cost disjoint DAG path cover.

Solves post-hoc / sliding-window track fragmentation caused by prolonged full
occlusions (0.4 s - 3.5 s) where online causal trackers expire track state:
  1. Extracts per-tracklet robust head/tail kinematics (position + least-squares velocity)
     in metric ground coordinates (or image-plane fallback).
  2. Constructs a temporally causal Directed Acyclic Graph (DAG) with bidirectional
     constant-velocity kinematic Mahalanobis gating, heading consistency, and optional
     appearance cosine affinity.
  3. Reduces minimum-cost vertex-disjoint path cover on the DAG to an exact Linear Sum
     Assignment Problem (LSAP) solved via sparse bipartite matching followed by
     chain contraction.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from math import hypot, isfinite, sqrt
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from ..track_io import read_track_records, track_box, track_output
from ..smart_transport.traffic_flow import BirdEyeProjector


@dataclass(frozen=True)
class TrackletStitchConfig:
    """Parameters governing DAG edge eligibility and global min-cost path cover."""

    max_gap_s: float = 3.2
    min_gap_s: float = 0.05
    max_mahalanobis: float = 3.2
    max_speed_mps: float = 28.0
    pos_sigma_base_m: float = 1.1
    vel_sigma_mps: float = 1.4
    accel_sigma_mps2: float = 1.6
    time_penalty_per_s: float = 0.25
    heading_weight: float = 0.45
    appearance_weight: float = 1.5
    merge_cost_threshold: float = 3.2  # only edges with total cost < threshold are eligible
    endpoint_fit_frames: int = 5
    max_appearance_cosine_dist: float = 0.42

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not isinstance(self.endpoint_fit_frames, int) or self.endpoint_fit_frames < 1:
            raise ValueError("endpoint_fit_frames must be a positive integer")
        if self.min_gap_s > self.max_gap_s:
            raise ValueError("min_gap_s exceeds max_gap_s")


@dataclass(frozen=True)
class TrackletSummary:
    """Compact kinematic & appearance representation of a continuous tracklet."""

    sequence: str
    track_id: int
    class_id: int
    t_start: float
    t_end: float
    n_obs: int
    pos_start: tuple[float, float]
    vel_start: tuple[float, float]
    pos_end: tuple[float, float]
    vel_end: tuple[float, float]
    embedding: tuple[float, ...] | None = None
    can_start: bool = True
    can_end: bool = True


def _fit_endpoint_kinematics(times: np.ndarray, coords: np.ndarray, *, from_end: bool, k: int = 5) -> tuple[tuple[float, float], tuple[float, float]]:
    """Estimate robust endpoint position and velocity via weighted linear regression."""
    n = len(times)
    if n == 0:
        return (0.0, 0.0), (0.0, 0.0)
    idx_slice = slice(max(0, n - k), n) if from_end else slice(0, min(n, k))
    t_sub = times[idx_slice]
    xy_sub = coords[idx_slice]
    anchor_pos = (float(xy_sub[-1, 0]), float(xy_sub[-1, 1])) if from_end else (float(xy_sub[0, 0]), float(xy_sub[0, 1]))
    if len(t_sub) < 2 or float(t_sub[-1] - t_sub[0]) < 1e-4:
        return anchor_pos, (0.0, 0.0)
    t_ref = t_sub[-1] if from_end else t_sub[0]
    dt = t_sub - t_ref
    denom = float(np.dot(dt, dt))
    if denom < 1e-8:
        return anchor_pos, (0.0, 0.0)
    # Ordinary least squares slope through anchored mean
    dt_c = dt - float(np.mean(dt))
    denom_c = float(np.dot(dt_c, dt_c))
    if denom_c < 1e-8:
        return anchor_pos, (0.0, 0.0)
    vx = float(np.dot(dt_c, xy_sub[:, 0] - float(np.mean(xy_sub[:, 0]))) / denom_c)
    vy = float(np.dot(dt_c, xy_sub[:, 1] - float(np.mean(xy_sub[:, 1]))) / denom_c)
    # Clamp implausible monocular jitter velocity spikes
    spd = hypot(vx, vy)
    if spd > 30.0:
        scale = 30.0 / spd
        vx, vy = vx * scale, vy * scale
    return anchor_pos, (vx, vy)


def extract_tracklets_from_records(
    records: list[dict[str, Any]],
    *,
    projector: BirdEyeProjector | None = None,
    endpoint_fit_frames: int = 5,
) -> dict[str, list[TrackletSummary]]:
    """Extract per-sequence tracklet summaries from frame records."""
    proj = projector or BirdEyeProjector()
    observed: dict[tuple[str, int], tuple[float, float]] = {}
    grouped: dict[tuple[str, int], dict[str, Any]] = {}

    for idx, rec in enumerate(records):
        if rec.get("type") == "tracks":
            continue
        frame_obj = rec.get("frame") if isinstance(rec.get("frame"), dict) else {}
        seq = str(frame_obj.get("sequence") or rec.get("sequence") or "default")
        raw_ts = frame_obj.get("time_seconds")
        if raw_ts is None:
            raw_ts = rec.get("timestamp", idx * 0.2)
        ts = float(raw_ts)
        if not isfinite(ts):
            raise ValueError("Non-finite track timestamp")
        seen: set[int] = set()
        for tr in rec.get("tracks", ()):
            tid = int(tr.get("track_id", -1))
            if tid < 0:
                continue
            if tid in seen:
                raise ValueError(f"Duplicate track ID {tid} in frame {idx}")
            seen.add(tid)
            # A missing projection does not end a track in the original video.
            key = (seq, tid)
            lo, hi = observed.get(key, (ts, ts))
            observed[key] = (min(lo, ts), max(hi, ts))
            cid = int(tr.get("class_id", 2))
            if "x_m" in tr and "y_m" in tr:
                x_m, y_m = float(tr["x_m"]), float(tr["y_m"])
            else:
                bbox = track_box(tr)
                pt = proj.project_bbox_footpoint(bbox)
                if pt is None:
                    continue
                x_m, y_m = float(pt[0]), float(pt[1])
            if not (isfinite(x_m) and isfinite(y_m)):
                continue
            bucket = grouped.get(key)
            if bucket is None:
                bucket = {"class_counts": defaultdict(int), "times": [], "xy": [], "embs": []}
                grouped[key] = bucket
            bucket["class_counts"][cid] += 1
            bucket["times"].append(ts)
            bucket["xy"].append((x_m, y_m))
            emb = tr.get("embedding")
            if isinstance(emb, (list, tuple)) and len(emb) >= 4:
                vec = np.asarray(emb, dtype=np.float64)
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-8:
                    bucket["embs"].append(vec / nrm)

    per_seq: dict[str, list[TrackletSummary]] = defaultdict(list)
    for (seq, tid), b in sorted(grouped.items()):
        order = np.argsort(np.asarray(b["times"], dtype=np.float64))
        times = np.asarray(b["times"], dtype=np.float64)[order]
        xy = np.asarray(b["xy"], dtype=np.float64)[order]
        cid = max(b["class_counts"].items(), key=lambda kv: kv[1])[0]
        p_start, v_start = _fit_endpoint_kinematics(times, xy, from_end=False, k=endpoint_fit_frames)
        p_end, v_end = _fit_endpoint_kinematics(times, xy, from_end=True, k=endpoint_fit_frames)
        mean_emb: tuple[float, ...] | None = None
        if b["embs"]:
            m = np.mean(np.stack(b["embs"], axis=0), axis=0)
            nrm = float(np.linalg.norm(m))
            if nrm > 1e-8:
                mean_emb = tuple(float(v) for v in (m / nrm))
        per_seq[seq].append(
            TrackletSummary(
                sequence=seq,
                track_id=tid,
                class_id=int(cid),
                t_start=float(times[0]),
                t_end=float(times[-1]),
                n_obs=int(len(times)),
                pos_start=p_start,
                vel_start=v_start,
                pos_end=p_end,
                vel_end=v_end,
                embedding=mean_emb,
                can_start=observed[seq, tid][0] == times[0],
                can_end=observed[seq, tid][1] == times[-1],
            )
        )
    return dict(per_seq)


class TrackletGraphStitcher:
    """Exact minimum-cost vertex-disjoint DAG path cover via Jonker-Volgenant LSAP."""

    def __init__(self, cfg: TrackletStitchConfig = TrackletStitchConfig()):
        self.cfg = cfg

    def pair_transition_cost(self, src: TrackletSummary, dst: TrackletSummary) -> float | None:
        """Compute directed edge cost ``src -> dst`` or return ``None`` if infeasible."""
        if src.sequence != dst.sequence or src.track_id == dst.track_id:
            return None
        if not src.can_end or not dst.can_start or src.class_id != dst.class_id:
            return None
        dt = dst.t_start - src.t_end
        if dt <= 0 or dt < self.cfg.min_gap_s or dt > self.cfg.max_gap_s:
            return None

        # Average transit speed sanity bound
        dx = dst.pos_start[0] - src.pos_end[0]
        dy = dst.pos_start[1] - src.pos_end[1]
        dist = hypot(dx, dy)
        if dist / dt > self.cfg.max_speed_mps:
            return None

        # Bidirectional constant-velocity kinematic consistency
        pred_dst_x = src.pos_end[0] + src.vel_end[0] * dt
        pred_dst_y = src.pos_end[1] + src.vel_end[1] * dt
        err_fwd = hypot(dst.pos_start[0] - pred_dst_x, dst.pos_start[1] - pred_dst_y)

        pred_src_x = dst.pos_start[0] - dst.vel_start[0] * dt
        pred_src_y = dst.pos_start[1] - dst.vel_start[1] * dt
        err_bwd = hypot(src.pos_end[0] - pred_src_x, src.pos_end[1] - pred_src_y)

        # Midpoint consistency residual
        mid_err = 0.5 * (err_fwd + err_bwd)
        sigma = sqrt(
            (self.cfg.pos_sigma_base_m ** 2)
            + ((self.cfg.vel_sigma_mps * dt) ** 2)
            + ((0.5 * self.cfg.accel_sigma_mps2 * (dt ** 2)) ** 2)
        )
        maha = mid_err / max(sigma, 1e-6)
        if maha > self.cfg.max_mahalanobis:
            return None

        # Velocity / heading direction agreement (only when both endpoints have meaningful motion)
        heading_cost = 0.0
        s1 = hypot(src.vel_end[0], src.vel_end[1])
        s2 = hypot(dst.vel_start[0], dst.vel_start[1])
        if s1 >= 0.8 and s2 >= 0.8:
            cos_sim = (src.vel_end[0] * dst.vel_start[0] + src.vel_end[1] * dst.vel_start[1]) / (s1 * s2)
            cos_sim = max(-1.0, min(1.0, cos_sim))
            if cos_sim < -0.25:
                return None  # hard reject opposite-direction merge
            heading_cost = self.cfg.heading_weight * (1.0 - cos_sim)

        # Optional cosine appearance term
        app_cost = 0.0
        if src.embedding is not None and dst.embedding is not None and len(src.embedding) == len(dst.embedding):
            dot = float(np.dot(np.asarray(src.embedding), np.asarray(dst.embedding)))
            cos_dist = max(0.0, min(2.0, 1.0 - dot))
            if cos_dist > self.cfg.max_appearance_cosine_dist:
                return None
            app_cost = self.cfg.appearance_weight * cos_dist

        total_cost = maha + self.cfg.time_penalty_per_s * dt + heading_cost + app_cost
        if not isfinite(total_cost) or total_cost >= self.cfg.merge_cost_threshold:
            return None
        return float(total_cost)

    def solve_sequence(self, tracklets: list[TrackletSummary]) -> dict[str, Any]:
        """Solve exact minimum-cost disjoint path cover for one sequence's tracklets.

        Returns ``id_map`` (old_track_id -> canonical_track_id), selected directed edges,
        and merged chains.
        """
        n = len(tracklets)
        if len({t.sequence for t in tracklets}) > 1 or len({t.track_id for t in tracklets}) != n:
            raise ValueError("Expected distinct IDs within a single sequence")
        if any(not isfinite(t.t_start) or not isfinite(t.t_end) or t.t_end < t.t_start for t in tracklets):
            raise ValueError("Invalid tracklet time interval")
        if n <= 1:
            id_map = {t.track_id: t.track_id for t in tracklets}
            return {
                "n_tracklets_before": n,
                "n_tracks_after": n,
                "n_merges": 0,
                "id_map": id_map,
                "edges": [],
                "chains": [[t.track_id] for t in tracklets],
                "mean_merged_gap_s": 0.0,
            }

        # Each tail takes a later head or its own dummy column. Unused heads
        # are free. Every assignment has n entries, so charging the threshold
        # for a dummy is equivalent to maximizing sum(threshold - edge_cost).
        # Sparse matching treats explicit zeros as absent. Keep zero-cost
        # links present with the smallest positive floating-point value.
        order = sorted(range(n), key=lambda i: tracklets[i].t_start)
        starts = [tracklets[i].t_start for i in order]
        raw_edge_costs: dict[tuple[int, int], float] = {}
        offsets = [0]
        columns = []
        weights = []
        tiny = float(np.nextafter(0., 1.))
        for i, src in enumerate(tracklets):
            for k in range(bisect_right(starts, src.t_end), n):
                j = order[k]
                if starts[k] - src.t_end > self.cfg.max_gap_s:
                    break
                cost = self.pair_transition_cost(src, tracklets[j])
                if cost is not None:
                    raw_edge_costs[i, j] = cost
                    columns.append(j)
                    weights.append(max(cost, tiny))
            columns.append(n + i)
            weights.append(max(self.cfg.merge_cost_threshold, tiny))
            offsets.append(len(columns))

        matrix = csr_matrix((weights, columns, offsets), shape=(n, 2 * n))
        row_ind, col_ind = min_weight_full_bipartite_matching(matrix)
        selected_edges: list[dict[str, Any]] = []
        next_of: dict[int, int] = {}
        has_pred: set[int] = set()

        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if c < n:
                next_of[r] = c
                has_pred.add(c)
                selected_edges.append({
                    "src_track_id": tracklets[r].track_id,
                    "dst_track_id": tracklets[c].track_id,
                    "gap_s": round(tracklets[c].t_start - tracklets[r].t_end, 3),
                    "cost": round(raw_edge_costs[(r, c)], 4),
                })

        # Contract DAG paths into canonical chains (earliest tracklet ID becomes canonical)
        chains: list[list[int]] = []
        id_map: dict[int, int] = {}
        visited: set[int] = set()
        for i in range(n):
            if i in has_pred or i in visited:
                continue
            chain_idxs: list[int] = []
            cur: int | None = i
            while cur is not None and cur not in visited:
                visited.add(cur)
                chain_idxs.append(cur)
                cur = next_of.get(cur)
            chain_tids = [tracklets[idx].track_id for idx in chain_idxs]
            canonical = chain_tids[0]
            for tid in chain_tids:
                id_map[tid] = canonical
            chains.append(chain_tids)

        # Safety fallback for any unvisited index (cannot occur in strict DAG, kept defensively)
        for i in range(n):
            if i not in visited:
                tid = tracklets[i].track_id
                id_map[tid] = tid
                chains.append([tid])

        gaps = [e["gap_s"] for e in selected_edges]
        return {
            "n_tracklets_before": n,
            "n_tracks_after": len(chains),
            "n_merges": len(selected_edges),
            "id_map": id_map,
            "edges": selected_edges,
            "chains": chains,
            "mean_merged_gap_s": round(float(np.mean(gaps)), 3) if gaps else 0.0,
        }


def stitch_tracks_records(
    records: list[dict[str, Any]],
    *,
    cfg: TrackletStitchConfig = TrackletStitchConfig(),
    projector: BirdEyeProjector | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply global Tracklet Graph Stitching to frame records and return ``(stitched_records, report)``."""
    per_seq = extract_tracklets_from_records(
        records, projector=projector, endpoint_fit_frames=cfg.endpoint_fit_frames
    )
    stitcher = TrackletGraphStitcher(cfg=cfg)

    seq_reports: dict[str, Any] = {}
    id_maps: dict[str, dict[int, int]] = {}
    total_before = total_after = total_merges = 0
    for seq, tracklets in sorted(per_seq.items()):
        res = stitcher.solve_sequence(tracklets)
        id_maps[seq] = res["id_map"]
        seq_reports[seq] = {k: v for k, v in res.items() if k != "id_map"}
        total_before += res["n_tracklets_before"]
        total_after += res["n_tracks_after"]
        total_merges += res["n_merges"]

    stitched: list[dict[str, Any]] = []
    for rec in records:
        if rec.get("type") == "tracks":
            stitched.append(dict(rec))
            continue
        frame_obj = rec.get("frame") if isinstance(rec.get("frame"), dict) else {}
        seq = str(frame_obj.get("sequence") or rec.get("sequence") or "default")
        mapping = id_maps.get(seq, {})
        new_tracks = []
        seen_tids: set[int] = set()
        for tr in rec.get("tracks", ()):
            old_id = int(tr.get("track_id", -1))
            new_id = mapping.get(old_id, old_id)
            if new_id >= 0 and new_id in seen_tids:
                raise ValueError(f"Conflicting stitched ID {new_id}")
            seen_tids.add(new_id)
            tr_copy = dict(tr)
            tr_copy["track_id"] = new_id
            if new_id != old_id:
                tr_copy["pre_stitch_track_id"] = old_id
            new_tracks.append(tr_copy)
        rec_copy = dict(rec)
        rec_copy["tracks"] = new_tracks
        stitched.append(rec_copy)

    report = {
        "protocol": "drivesense-tracklet-graph-stitch-v1",
        "config": asdict(cfg),
        "n_sequences": len(per_seq),
        "total_tracklets_before": total_before,
        "total_tracks_after": total_after,
        "total_merges": total_merges,
        "fragmentation_reduction_pct": round(100.0 * total_merges / max(1, total_before), 2),
        "per_sequence": seq_reports,
    }
    return stitched, report


def stitch_tracks_jsonl(
    input_jsonl: str | Path,
    output_jsonl: str | Path,
    *,
    cfg: TrackletStitchConfig = TrackletStitchConfig(),
) -> dict[str, Any]:
    """Read a ``tracks.jsonl`` file, run global Tracklet Graph Stitching, and write the output JSONL."""
    in_path = Path(input_jsonl)
    out_path = Path(output_jsonl)
    records = list(read_track_records(in_path))
    stitched, report = stitch_tracks_records(records, cfg=cfg)
    with track_output(in_path, out_path) as fh:
        for rec in stitched:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    report["input_jsonl"] = str(in_path)
    report["output_jsonl"] = str(out_path)
    return report


def _compute_identity_metrics(
    gt_records: list[dict[str, Any]], pred_records: list[dict[str, Any]]
) -> dict[str, float]:
    """Compute exact global IDF1, IDSW, Fragmentations, and Track Count via optimal GT-Pred bijection."""
    gt_counts: dict[int, int] = defaultdict(int)
    pred_counts: dict[int, int] = defaultdict(int)
    pair_overlap: dict[tuple[int, int], int] = defaultdict(int)
    gt_last_pred: dict[int, int] = {}
    idsw = 0
    total_gt_obs = 0
    total_pred_obs = 0

    for gt_r, pr_r in zip(gt_records, pred_records):
        gt_by_id = {int(o["gt_id"]): o for o in gt_r["tracks"]}
        pr_list = pr_r["tracks"]
        total_gt_obs += len(gt_by_id)
        total_pred_obs += len(pr_list)
        for gid in gt_by_id:
            gt_counts[gid] += 1
        for pr in pr_list:
            pred_counts[int(pr["track_id"])] += 1

        # Exact per-frame minimum-distance Hungarian matching (same class, <= 2.5 m gate)
        g_items = sorted(gt_by_id.items())
        if g_items and pr_list:
            m_g, m_p = len(g_items), len(pr_list)
            dmat = np.full((m_g, m_p), 1e5, dtype=np.float64)
            for i, (_, gobj) in enumerate(g_items):
                for j, pr in enumerate(pr_list):
                    if int(pr["class_id"]) != int(gobj["class_id"]):
                        continue
                    d = hypot(float(pr["x_m"]) - float(gobj["x_m"]), float(pr["y_m"]) - float(gobj["y_m"]))
                    if d <= 2.5:
                        dmat[i, j] = d
            ri_f, ci_f = linear_sum_assignment(dmat)
            for i, j in zip(ri_f.tolist(), ci_f.tolist()):
                if dmat[i, j] <= 2.5:
                    gid = g_items[i][0]
                    pid = int(pr_list[j]["track_id"])
                    pair_overlap[(gid, pid)] += 1
                    prev_pid = gt_last_pred.get(gid)
                    if prev_pid is not None and prev_pid != pid:
                        idsw += 1
                    gt_last_pred[gid] = pid

    gids = sorted(gt_counts.keys())
    pids = sorted(pred_counts.keys())
    mat = np.zeros((len(gids), len(pids)), dtype=np.float64)
    for i, g in enumerate(gids):
        for j, p in enumerate(pids):
            mat[i, j] = -float(pair_overlap.get((g, p), 0))
    ri, ci = linear_sum_assignment(mat)
    idtp = sum(pair_overlap.get((gids[i], pids[j]), 0) for i, j in zip(ri.tolist(), ci.tolist()))
    idf1 = (2.0 * idtp) / max(1, total_gt_obs + total_pred_obs)
    return {
        "idf1": round(float(idf1), 4),
        "idsw": int(idsw),
        "n_tracks": len(pids),
        "n_gt_identities": len(gids),
        "idtp": int(idtp),
    }


def benchmark_tracklet_stitching(*, seeds: tuple[int, ...] = (19, 31, 47, 61, 73)) -> dict[str, Any]:
    """Multi-seed benchmark of Tracklet Graph Stitching on an occlusion-heavy urban corridor.

    Simulates 12 road users (8 vehicles + 4 crossing/walking VRUs) traversing a 120 m urban
    corridor over 90 frames (18 s at 5 Hz), with 2 heavy-vehicle occlusion zones that split
    online tracker trajectories into fragmented tracklets across 0.8 s - 2.4 s blind intervals,
    plus realistic measurement jitter and 2 short false-positive clutter tracklets.
    """
    per_seed: list[dict[str, Any]] = []
    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        n_frames = 90
        dt = 0.2
        agents = [
            # (gt_id, class_id, x0, y0, vx, vy, occ_start_f, occ_end_f, lane_shift_during_occ)
            (1, 2, 5.0, -3.5, 6.2, 0.0, 26, 36, 0.0),
            (2, 2, 18.0, -3.5, 5.8, 0.0, 20, 31, 0.0),
            # Pair (3, 4): parallel closely spaced vehicles executing an occluded overtake/lane-swap!
            (3, 2, 10.0, -0.4, 5.6, 0.0, 24, 34, 2.2),
            (4, 2, 12.5, 1.8, 5.2, 0.0, 24, 34, -2.2),
            (5, 2, 88.0, 3.5, -6.0, 0.0, 28, 39, 0.0),
            (6, 2, 74.0, 3.5, -5.6, 0.0, 18, 28, 0.0),
            (7, 2, 14.0, 7.0, 4.8, -0.05, 35, 45, 0.0),
            (8, 2, 62.0, -7.0, -4.5, 0.04, 40, 51, 0.0),
            # Pair (9, 10): two pedestrians crossing & weaving behind an occluding bus
            (9, 0, 31.0, -4.5, 0.15, 1.25, 22, 32, 1.6),
            (10, 0, 32.8, -4.3, -0.15, 1.25, 22, 32, -1.6),
            (11, 0, 22.0, -5.5, 0.3, 1.20, 42, 50, 0.0),
            (12, 0, 54.0, 5.8, -0.25, -1.30, 36, 44, 0.0),
        ]

        # Assign distinct L2-normalized appearance prototypes per true identity (noisy at observation)
        emb_dim = 16
        gt_embs = {}
        for ag in agents:
            v = rng.normal(0.0, 1.0, size=emb_dim)
            gt_embs[ag[0]] = v / float(np.linalg.norm(v))

        # Online tracker splits each occluded agent into a new track_id after blind gap
        next_tid = 100
        active_tid: dict[int, int] = {}
        was_occluded: dict[int, bool] = {}

        gt_records: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []
        for f in range(n_frames):
            ts = f * dt
            gt_tr = []
            raw_tr = []
            for gid, cid, x0, y0, vx, vy, occ_s, occ_e, shift in agents:
                # Smooth S-curve lateral/longitudinal maneuver hidden inside occlusion window
                if shift != 0.0:
                    if f <= occ_s:
                        prog = 0.0
                    elif f >= occ_e:
                        prog = 1.0
                    else:
                        prog = (f - occ_s) / max(1, occ_e - occ_s)
                    if cid == 2:
                        dy_maneuver, dx_maneuver = shift * prog, 0.0
                    else:
                        dx_maneuver, dy_maneuver = shift * prog, 0.0
                else:
                    dx_maneuver = dy_maneuver = 0.0
                gx = x0 + vx * ts + dx_maneuver + 0.12 * np.sin(0.25 * ts + gid)
                gy = y0 + vy * ts + dy_maneuver
                gt_tr.append({"gt_id": gid, "class_id": cid, "x_m": float(gx), "y_m": float(gy)})
                if occ_s <= f <= occ_e:
                    was_occluded[gid] = True
                    continue
                if gid not in active_tid or was_occluded.get(gid, False):
                    active_tid[gid] = next_tid
                    next_tid += 1
                    was_occluded[gid] = False
                # Noisy measurement + noisy appearance embedding
                mx = float(gx + rng.normal(0.0, 0.28))
                my = float(gy + rng.normal(0.0, 0.22))
                emb = gt_embs[gid] + rng.normal(0.0, 0.16, size=emb_dim)
                emb = emb / float(np.linalg.norm(emb))
                raw_tr.append({
                    "track_id": active_tid[gid],
                    "class_id": cid,
                    "x_m": mx,
                    "y_m": my,
                    "embedding": emb.tolist(),
                })

            # Inject 2 brief false-positive clutter tracklets that must NOT be falsely merged
            if 10 <= f <= 16:
                raw_tr.append({"track_id": 901, "class_id": 2, "x_m": 92.0, "y_m": -9.0})
            if 60 <= f <= 66:
                raw_tr.append({"track_id": 902, "class_id": 0, "x_m": 4.0, "y_m": 9.0})

            gt_records.append({"sequence": f"corridor_s{sd}", "frame_index": f, "timestamp": ts, "tracks": gt_tr})
            raw_records.append({"sequence": f"corridor_s{sd}", "frame_index": f, "timestamp": ts, "tracks": raw_tr})

        raw_m = _compute_identity_metrics(gt_records, raw_records)
        stitched_kin, rep_kin = stitch_tracks_records(
            [{**r, "tracks": [{k: v for k, v in t.items() if k != "embedding"} for t in r["tracks"]]} for r in raw_records]
        )
        kin_m = _compute_identity_metrics(gt_records, stitched_kin)
        stitched_full, rep_full = stitch_tracks_records(raw_records)
        full_m = _compute_identity_metrics(gt_records, stitched_full)

        per_seed.append({
            "raw": raw_m,
            "kinematic_stitch": {**kin_m, "n_merges": rep_kin["total_merges"]},
            "kinematic_appearance_stitch": {**full_m, "n_merges": rep_full["total_merges"]},
        })

    rows = []
    for key, label in (
        ("raw", "online_fragmented_raw"),
        ("kinematic_stitch", "dag_stitch_kinematic_only"),
        ("kinematic_appearance_stitch", "dag_stitch_kinematic_plus_appearance"),
    ):
        idf1s = [it[key]["idf1"] for it in per_seed]
        idsws = [it[key]["idsw"] for it in per_seed]
        ntrks = [it[key]["n_tracks"] for it in per_seed]
        merges = [it[key].get("n_merges", 0) for it in per_seed]
        rows.append({
            "method": label,
            "n_seeds": len(seeds),
            "idf1_mean": round(float(np.mean(idf1s)), 4),
            "idsw_mean": round(float(np.mean(idsws)), 2),
            "track_count_mean": round(float(np.mean(ntrks)), 2),
            "merges_mean": round(float(np.mean(merges)), 2),
        })

    return {
        "protocol": "drivesense-tracklet-graph-stitch-benchmark-v1",
        "n_gt_identities": 12,
        "rows": rows,
    }
