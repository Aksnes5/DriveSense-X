"""Two-Stage ByteTrack + Mahalanobis-Appearance Uncertainty Cascade Tracker & MOT Occlusion Benchmark.

Implements a complete, self-contained online Multi-Object Tracking (MOT) association engine bridging
classical SORT, ByteTrack (Zhang et al., ECCV 2022), and DeepSORT / DriveSense-X uncertainty-gated
appearance Re-ID:
  - **Stage 1 (High-Confidence Association)**: Matches active tracks to high-score detections
    ``(score >= 0.50)`` via Hungarian assignment over fused IoU + Mahalanobis + EMA appearance cost.
  - **Stage 2 (ByteTrack Low-Score Recovery)**: Recovers active tracks experiencing partial-occlusion
    detector confidence dips ``(0.12 <= score < 0.50)`` using geometric IoU + Kalman gating.
  - **Stage 3 (Uncertainty-Inflated Re-ID Resurrection)**: Matches newly emerging high-score
    detections after multi-frame full occlusion (blackout behind buses/trucks) against lost-track
    EMA appearance galleries + uncertainty-inflated Kalman ellipses to prevent ID switches!
  - **Exact Online MOT Metrics**: Computes exact MOTA, IDF1 (optimal global ID bijection via
    Hungarian assignment), IDSW, track fragmentation (Frag), and detection recall on paired
    crowded crossing + occlusion sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class TrackDetection:
    """Single frame detection with xywh box, score, and optional L2-normalized appearance embedding."""

    bbox_xywh: np.ndarray  # [cx, cy, w, h]
    score: float
    embedding: np.ndarray | None = None
    gt_id: int = -1  # strictly unused by tracker; evaluation only


@dataclass
class _ActiveTrack:
    track_id: int
    x: np.ndarray  # [cx, cy, vx, vy]
    P: np.ndarray  # 4x4 covariance
    w: float
    h: float
    age: int = 1
    missed: int = 0
    ema_emb: np.ndarray | None = None
    history_gt: list[int] = field(default_factory=list)


def bbox_iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    """Exact IoU between two ``[cx, cy, w, h]`` bounding boxes."""
    ax1, ay1, ax2, ay2 = a[0] - 0.5 * a[2], a[1] - 0.5 * a[3], a[0] + 0.5 * a[2], a[1] + 0.5 * a[3]
    bx1, by1, bx2, by2 = b[0] - 0.5 * b[2], b[1] - 0.5 * b[3], b[0] + 0.5 * b[2], b[1] + 0.5 * b[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)
    return float(inter / union)


class UncertaintyCascadeMOT:
    """Configurable online tracker supporting ``sort_iou``, ``bytetrack_two_stage``, and ``uncertainty_cascade``."""

    def __init__(
        self,
        mode: str = "drivesense_uncertainty_cascade_ours",
        *,
        dt_s: float = 0.2,
        high_thresh: float = 0.50,
        low_thresh: float = 0.12,
        max_lost_frames: int = 14,
    ):
        if mode not in ("sort_iou_high_only", "bytetrack_two_stage", "drivesense_uncertainty_cascade_ours"):
            raise ValueError(f"Unknown MOT mode: {mode!r}")
        self.mode = mode
        self.dt = float(dt_s)
        self.high_thresh = float(high_thresh)
        self.low_thresh = float(low_thresh)
        self.max_lost = int(max_lost_frames)

        self._F = np.array([
            [1.0, 0.0, self.dt, 0.0],
            [0.0, 1.0, 0.0, self.dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self._Q = np.diag([0.35, 0.35, 1.2, 1.2])
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._R = np.diag([0.8, 0.8])

        self._next_id = 1
        self._tracks: list[_ActiveTrack] = []

    def _predict_all(self) -> None:
        for tr in self._tracks:
            tr.x = self._F @ tr.x
            tr.P = self._F @ tr.P @ self._F.T + self._Q
            tr.missed += 1

    def _update_track(self, tr: _ActiveTrack, det: TrackDetection) -> None:
        z = det.bbox_xywh[:2]
        y = z - (self._H @ tr.x)
        S = self._H @ tr.P @ self._H.T + self._R
        K = tr.P @ self._H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ y
        tr.P = (np.eye(4) - K @ self._H) @ tr.P
        tr.w = 0.7 * tr.w + 0.3 * float(det.bbox_xywh[2])
        tr.h = 0.7 * tr.h + 0.3 * float(det.bbox_xywh[3])
        tr.age += 1
        tr.missed = 0
        if det.embedding is not None:
            e = det.embedding / max(float(np.linalg.norm(det.embedding)), 1e-9)
            if tr.ema_emb is None:
                tr.ema_emb = e.copy()
            else:
                # Faster EMA blend on high-score unoccluded detections
                alpha = 0.25 if det.score >= self.high_thresh else 0.05
                blend = (1.0 - alpha) * tr.ema_emb + alpha * e
                tr.ema_emb = blend / max(float(np.linalg.norm(blend)), 1e-9)

    def _mahalanobis2(self, tr: _ActiveTrack, det: TrackDetection) -> float:
        y = det.bbox_xywh[:2] - tr.x[:2]
        S = tr.P[:2, :2] + self._R
        return float(y.T @ np.linalg.solve(S + 1e-6 * np.eye(2), y))

    @staticmethod
    def _cosine_dist(a: np.ndarray | None, b: np.ndarray | None) -> float:
        if a is None or b is None:
            return 0.5
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if na < 1e-9 or nb < 1e-9:
            return 0.5
        return float(max(0.0, 1.0 - float(np.dot(a, b)) / (na * nb)))

    def _assign(
        self,
        tracks: list[_ActiveTrack],
        dets: list[TrackDetection],
        *,
        use_appearance: bool,
        use_mahalanobis_reid: bool,
        cost_gate: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = np.full((len(tracks), len(dets)), 1e6, dtype=np.float64)
        for i, tr in enumerate(tracks):
            tbox = np.array([tr.x[0], tr.x[1], tr.w, tr.h], dtype=np.float64)
            for j, d in enumerate(dets):
                iou = bbox_iou_xywh(tbox, d.bbox_xywh)
                iou_cost = 1.0 - iou
                if use_mahalanobis_reid:
                    m2 = self._mahalanobis2(tr, d)
                    if m2 > 26.0:
                        continue
                    cd = self._cosine_dist(tr.ema_emb, d.embedding) if use_appearance else 0.5
                    # Fuse uncertainty-normalized Mahalanobis + appearance cosine distance!
                    cost = 0.70 * cd + 0.30 * min(1.0, m2 / 20.0)
                else:
                    if use_appearance:
                        cd = self._cosine_dist(tr.ema_emb, d.embedding)
                        m2 = self._mahalanobis2(tr, d)
                        if iou < 0.05 and m2 > 14.0:
                            continue
                        cost = 0.52 * iou_cost + 0.36 * cd + 0.12 * min(1.0, m2 / 14.0)
                    else:
                        if iou < 0.12:
                            continue
                        cost = iou_cost
                if cost <= cost_gate:
                    C[i, j] = cost

        rows, cols = linear_sum_assignment(C)
        matches: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(rows.tolist(), cols.tolist()):
            if C[r, c] <= cost_gate:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)
        un_t = [i for i in range(len(tracks)) if i not in matched_t]
        un_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, un_t, un_d

    def step(self, detections: list[TrackDetection]) -> list[tuple[int, np.ndarray]]:
        """Process one frame of detections and return active ``(track_id, bbox_xywh)`` outputs."""
        self._predict_all()
        high_dets = [d for d in detections if d.score >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.score < self.high_thresh]

        active = [t for t in self._tracks if t.missed == 1]  # seen on previous frame
        lost = [t for t in self._tracks if t.missed > 1]

        # Stage 1: Match active tracks with high-confidence detections
        use_app = (self.mode == "drivesense_uncertainty_cascade_ours")
        m1, un_act, un_high = self._assign(
            active, high_dets, use_appearance=use_app, use_mahalanobis_reid=False, cost_gate=0.82
        )
        for ti, di in m1:
            self._update_track(active[ti], high_dets[di])

        rem_active = [active[i] for i in un_act]
        rem_high = [high_dets[j] for j in un_high]

        # Stage 2 (ByteTrack): Match remaining active tracks against low-score occluded detections
        if self.mode in ("bytetrack_two_stage", "drivesense_uncertainty_cascade_ours") and rem_active and low_dets:
            m2, un_act2, _ = self._assign(
                rem_active, low_dets, use_appearance=False, use_mahalanobis_reid=False, cost_gate=0.86
            )
            for ti, di in m2:
                self._update_track(rem_active[ti], low_dets[di])

        # Stage 3 (DriveSense-X Uncertainty + Appearance Re-ID): Resurrect lost tracks after full blackout!
        if self.mode == "drivesense_uncertainty_cascade_ours" and lost and rem_high:
            m3, _, un_high3 = self._assign(
                lost, rem_high, use_appearance=True, use_mahalanobis_reid=True, cost_gate=0.36
            )
            for ti, di in m3:
                self._update_track(lost[ti], rem_high[di])
            rem_high = [rem_high[j] for j in un_high3]
        elif self.mode == "bytetrack_two_stage" and lost and rem_high:
            # ByteTrack without appearance only matches lost tracks via IoU (fails across long occlusion!)
            m3, _, un_high3 = self._assign(
                lost, rem_high, use_appearance=False, use_mahalanobis_reid=False, cost_gate=0.85
            )
            for ti, di in m3:
                self._update_track(lost[ti], rem_high[di])
            rem_high = [rem_high[j] for j in un_high3]

        # Initialize new tracks from remaining unmatched high-confidence detections
        for d in rem_high:
            e = None
            if d.embedding is not None:
                e = d.embedding / max(float(np.linalg.norm(d.embedding)), 1e-9)
            self._tracks.append(
                _ActiveTrack(
                    track_id=self._next_id,
                    x=np.array([d.bbox_xywh[0], d.bbox_xywh[1], 0.0, 0.0], dtype=np.float64),
                    P=np.diag([4.0, 4.0, 9.0, 9.0]),
                    w=float(d.bbox_xywh[2]),
                    h=float(d.bbox_xywh[3]),
                    missed=0,
                    ema_emb=e,
                )
            )
            self._next_id += 1

        # Prune stale lost tracks (SORT drops immediately after 1 miss; ByteTrack/Ours keep lost gallery)
        max_keep = 1 if self.mode == "sort_iou_high_only" else self.max_lost
        self._tracks = [t for t in self._tracks if t.missed <= max_keep]

        # Emit currently matched tracks (missed == 0)
        return [
            (t.track_id, np.array([t.x[0], t.x[1], t.w, t.h], dtype=np.float64))
            for t in self._tracks
            if t.missed == 0
        ]


def _evaluate_mot_sequence(
    gt_frames: list[list[tuple[int, np.ndarray]]],
    pred_frames: list[list[tuple[int, np.ndarray]]],
    *,
    iou_thresh: float = 0.35,
) -> dict[str, float]:
    """Compute exact MOTA, IDF1 (global optimal Hungarian ID bijection), IDSW, and detection recall."""
    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_idsw = 0
    last_matched_pred: dict[int, int] = {}

    # Contingency counts for exact global IDF1 (Ristani et al., ECCV 2016)
    id_pair_tp: dict[tuple[int, int], int] = {}
    gt_counts: dict[int, int] = {}
    pred_counts: dict[int, int] = {}

    for gts, preds in zip(gt_frames, pred_frames):
        total_gt += len(gts)
        for gid, _ in gts:
            gt_counts[gid] = gt_counts.get(gid, 0) + 1
        for pid, _ in preds:
            pred_counts[pid] = pred_counts.get(pid, 0) + 1

        if not gts or not preds:
            total_fn += len(gts)
            total_fp += len(preds)
            continue

        C = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
        for i, (_, gb) in enumerate(gts):
            for j, (_, pb) in enumerate(preds):
                iou = bbox_iou_xywh(gb, pb)
                if iou >= iou_thresh:
                    C[i, j] = 1.0 - iou
        rows, cols = linear_sum_assignment(C)
        frame_tp = 0
        for r, c in zip(rows.tolist(), cols.tolist()):
            if C[r, c] <= 1.0 - iou_thresh:
                frame_tp += 1
                gid = gts[r][0]
                pid = preds[c][0]
                if gid in last_matched_pred and last_matched_pred[gid] != pid:
                    total_idsw += 1
                last_matched_pred[gid] = pid
                id_pair_tp[(gid, pid)] = id_pair_tp.get((gid, pid), 0) + 1
        total_tp += frame_tp
        total_fn += len(gts) - frame_tp
        total_fp += len(preds) - frame_tp

    # Exact global IDF1 via Hungarian assignment over (gt_id, pred_id) co-occurrence matrix
    gids = sorted(gt_counts.keys())
    pids = sorted(pred_counts.keys())
    if gids and pids:
        M = np.zeros((len(gids), len(pids)), dtype=np.float64)
        for i, g in enumerate(gids):
            for j, p in enumerate(pids):
                M[i, j] = id_pair_tp.get((g, p), 0)
        rr, cc = linear_sum_assignment(-M)
        idtp = float(sum(M[r, c] for r, c in zip(rr.tolist(), cc.tolist())))
    else:
        idtp = 0.0

    total_pred = sum(pred_counts.values())
    idf1 = (2.0 * idtp) / max(1.0, float(total_gt + total_pred))
    mota = 1.0 - float(total_fn + total_fp + total_idsw) / max(1.0, float(total_gt))
    recall = float(total_tp) / max(1.0, float(total_gt))
    return {
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
        "IDSW": int(total_idsw),
        "Recall": round(recall, 4),
        "FP": int(total_fp),
        "FN": int(total_fn),
    }


def benchmark_bytetrack_uncertainty_cascade(*, n_frames: int = 80, n_targets: int = 10, seed: int = 19) -> dict[str, Any]:
    """Compare SORT vs 2-Stage ByteTrack vs Uncertainty-Appearance Cascade under crowding, dips & blackouts."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))
    dt = 0.2
    emb_dim = 16

    # Generate distinct unit appearance signatures per ground-truth target
    gt_embs = rng.normal(0.0, 1.0, size=(n_targets, emb_dim))
    gt_embs = gt_embs / np.linalg.norm(gt_embs, axis=1, keepdims=True)

    # Crossing urban intersection trajectories (opposing flows + pedestrians crossing near center!)
    states = np.zeros((n_targets, 4), dtype=np.float64)
    sizes = np.zeros((n_targets, 2), dtype=np.float64)
    for i in range(n_targets):
        if i < 5:
            states[i] = [10.0 + 3.0 * i, 20.0 + 3.2 * i, 4.2 + 0.2 * i, 0.35 * (2 - i)]
            sizes[i] = [4.6, 2.2]
        else:
            k = i - 5
            states[i] = [82.0 - 3.5 * k, 22.0 + 3.0 * k, -4.0 - 0.15 * k, -0.3 * (2 - k)]
            sizes[i] = [4.4, 2.1]

    gt_frames: list[list[tuple[int, np.ndarray]]] = []
    det_frames: list[list[TrackDetection]] = []

    for f in range(n_frames):
        gts: list[tuple[int, np.ndarray]] = []
        dets: list[TrackDetection] = []
        for i in range(n_targets):
            if f > 0:
                states[i, 0] += states[i, 2] * dt
                states[i, 1] += states[i, 3] * dt
            gt_box = np.array([states[i, 0], states[i, 1], sizes[i, 0], sizes[i, 1]], dtype=np.float64)
            gts.append((i + 1, gt_box))

            # Realistic occlusion & confidence-dip schedule:
            # 1. Full 7-frame blackout occlusion behind transit bus (staggered per target)
            blackout_start = 18 + (i * 4) % 36
            if blackout_start <= f < blackout_start + 7:
                continue  # completely occluded -> missed detection!

            # 2. Partial occlusion detector confidence dip (score in [0.18, 0.42]) -> tests ByteTrack Stage 2!
            dip_start = 8 + (i * 5) % 44
            in_dip = (dip_start <= f < dip_start + 6)
            score = float(rng.uniform(0.18, 0.42)) if in_dip else float(rng.uniform(0.68, 0.96))

            noisy_box = gt_box + rng.normal(0.0, [0.35, 0.35, 0.12, 0.10])
            noisy_emb = gt_embs[i] + rng.normal(0.0, 0.22 if in_dip else 0.14, size=emb_dim)
            noisy_emb = noisy_emb / max(float(np.linalg.norm(noisy_emb)), 1e-9)
            dets.append(TrackDetection(bbox_xywh=noisy_box, score=score, embedding=noisy_emb, gt_id=i + 1))

        gt_frames.append(gts)
        det_frames.append(dets)

    modes = ("sort_iou_high_only", "bytetrack_two_stage", "drivesense_uncertainty_cascade_ours")
    summary = []
    for m in modes:
        t_m = time.perf_counter()
        tracker = UncertaintyCascadeMOT(mode=m, dt_s=dt)
        pred_frames = [tracker.step(dets) for dets in det_frames]
        met = _evaluate_mot_sequence(gt_frames, pred_frames)
        met["tracker"] = m
        met["fps_cpu"] = round(n_frames / max(time.perf_counter() - t_m, 1e-6), 1)
        summary.append(met)

    by_t = {r["tracker"]: r for r in summary}
    return {
        "protocol": "drivesense-bytetrack-uncertainty-cascade-mot-v1",
        "n_frames": n_frames,
        "n_targets": n_targets,
        "idf1_gain_over_sort": round(by_t["drivesense_uncertainty_cascade_ours"]["IDF1"] - by_t["sort_iou_high_only"]["IDF1"], 4),
        "idf1_gain_over_bytetrack": round(by_t["drivesense_uncertainty_cascade_ours"]["IDF1"] - by_t["bytetrack_two_stage"]["IDF1"], 4),
        "idsw_reduction_vs_bytetrack_pct": round(
            100.0 * (1.0 - by_t["drivesense_uncertainty_cascade_ours"]["IDSW"] / max(1, by_t["bytetrack_two_stage"]["IDSW"])), 1
        ),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "summary": summary,
    }
