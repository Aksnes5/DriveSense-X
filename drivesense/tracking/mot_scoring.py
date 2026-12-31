"""Shared scoring for synthetic tracking sequences.

Each observation is (identity, xyxy) or (identity, xyxy, class_id).
The three metrics use the same geometry but different assignments.
See https://github.com/JonathonLuiten/TrackEval/tree/12c8791/trackeval/metrics.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .association import pairwise_iou
from .types import validated_box


@dataclass(frozen=True)
class MatchFrame:
    truth: np.ndarray
    predicted: np.ndarray
    overlap: np.ndarray


def _read_frame(observations, indices):
    ids, boxes, labels = [], [], []
    for record in observations:
        if len(record) not in (2, 3):
            raise ValueError("Expected an identity, a box and an optional class")
        identity, box = record[:2]
        ids.append(indices.setdefault(identity, len(indices)))
        boxes.append(validated_box(box))
        labels.append(record[2] if len(record) == 3 else None)
    if len(set(ids)) != len(ids):
        raise ValueError("An identity cannot occur twice in the same frame")
    return np.asarray(ids, dtype=int), boxes, np.asarray(labels, dtype=object)


def prepare(truth, predictions):
    if len(truth) != len(predictions):
        raise ValueError("Ground truth and predictions must cover the same frames")
    frames = []
    gt_map, pred_map = {}, {}
    for g, p in zip(truth, predictions):
        gids, left, gclasses = _read_frame(g, gt_map)
        pids, right, pclasses = _read_frame(p, pred_map)
        overlap = pairwise_iou(left, right)
        overlap[gclasses[:, None] != pclasses[None, :]] = 0.
        frames.append(MatchFrame(gids, pids, overlap))
    return frames


def _check_threshold(threshold):
    if not isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")


def clear(frames, threshold):
    """Prefer continuity among valid pairs and count switches across gaps."""
    _check_threshold(threshold)
    total_gt = total_pred = tp = switches = fragments = 0
    overlap_sum = 0.
    last_seen = {}
    previous = {}
    for f in frames:
        total_gt += len(f.truth)
        total_pred += len(f.predicted)
        if not f.overlap.size:
            # TrackEval counts misses / extras here but does not advance
            # its matching history on one-sided empty frames.
            continue
        prior = np.array([previous.get(g, -1) for g in f.truth])
        valid = f.overlap >= threshold - np.finfo(float).eps
        continuity = prior[:, None] == f.predicted[None, :]
        weights = np.where(valid, f.overlap + 1000. * continuity, 0.)
        rows, cols = linear_sum_assignment(-weights)
        this_frame = {}
        for r, c in zip(rows, cols):
            if weights[r, c] <= np.finfo(float).eps:
                continue
            g, p = int(f.truth[r]), int(f.predicted[c])
            tp += 1
            overlap_sum += float(f.overlap[r, c])
            if g in last_seen:
                switches += int(last_seen[g] != p)
                fragments += int(g not in previous)
            last_seen[g] = this_frame[g] = p
        previous = this_frame

    fp, fn = total_pred - tp, total_gt - tp
    return {
        "MOTA": round((tp - fp - switches) / total_gt, 4) if total_gt else 0.,
        "MOTP": round(overlap_sum / max(1, tp), 4),
        "TP": tp, "FP": fp, "FN": fn, "IDSW": switches, "Frag": fragments,
        "Precision": round(tp / max(1, total_pred), 4),
        "Recall": round(tp / max(1, total_gt), 4),
        "GT_Dets": total_gt,
    }


def identity(frames, threshold):
    """Assign complete trajectories using all eligible overlaps."""
    _check_threshold(threshold)
    counts = Counter()
    total_gt = total_pred = 0
    for f in frames:
        total_gt += len(f.truth)
        total_pred += len(f.predicted)
        r, c = np.nonzero(f.overlap >= threshold)
        counts.update(zip(f.truth[r], f.predicted[c]))

    # Isolated identities are already counted in the denominator and
    # cannot contribute any true positives to the optimal assignment.
    idtp = 0
    if counts:
        gt = {g: i for i, g in enumerate(sorted({g for g, _ in counts}))}
        pr = {p: i for i, p in enumerate(sorted({p for _, p in counts}))}
        scores = np.zeros((len(gt), len(pr)), dtype=np.int64)
        for (g, p), count in counts.items():
            scores[gt[g], pr[p]] = count
        rows, cols = linear_sum_assignment(-scores)
        idtp = int(scores[rows, cols].sum())
    return {
        "IDF1": round(2 * idtp / max(1, total_gt + total_pred), 4),
        "IDP": round(idtp / max(1, total_pred), 4),
        "IDR": round(idtp / max(1, total_gt), 4),
        "IDTP": idtp, "IDFP": total_pred - idtp, "IDFN": total_gt - idtp,
    }


def hota(frames, alphas):
    grid = np.arange(.05, 1., .05) if alphas is None else np.asarray(alphas, dtype=float)
    if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
            or np.any((grid <= 0.) | (grid > 1.))):
        raise ValueError("Expected a nonempty vector of thresholds in (0, 1]")
    # Compute the 0.50 diagnostic even when omitted from the requested mean.
    levels = np.append(grid, .5)
    gt_counts, pr_counts = Counter(), Counter()
    support = defaultdict(float)
    for f in frames:
        gt_counts.update(f.truth)
        pr_counts.update(f.predicted)
        # Competing overlaps discount an ambiguous observation.
        s = f.overlap
        union = s.sum(axis=1)[:, None] + s.sum(axis=0) - s
        for r, c in zip(*np.nonzero(s)):
            if union[r, c] > np.finfo(float).eps:
                support[f.truth[r], f.predicted[c]] += s[r, c] / union[r, c]

    align = {pair: value / (gt_counts[pair[0]] + pr_counts[pair[1]] - value)
             for pair, value in support.items()}
    matched = defaultdict(lambda: np.zeros_like(levels))
    loc_sum = np.zeros_like(levels)
    for f in frames:
        if not f.overlap.size:
            continue
        scores = np.zeros_like(f.overlap)
        for r, c in zip(*np.nonzero(f.overlap)):
            scores[r, c] = f.overlap[r, c] * align.get((f.truth[r], f.predicted[c]), 0.)
        # One assignment per frame. Each threshold filters that same assignment.
        rows, cols = linear_sum_assignment(-scores)
        for r, c in zip(rows, cols):
            overlap = f.overlap[r, c]
            accepted = overlap >= levels - np.finfo(float).eps
            if accepted.any():
                matched[f.truth[r], f.predicted[c]] += accepted
                loc_sum += overlap * accepted

    tp = np.zeros_like(levels)
    association = np.zeros_like(levels)
    for (g, p), hits in matched.items():
        tp += hits
        association += hits**2 / (gt_counts[g] + pr_counts[p] - hits)
    det = tp / np.maximum(1., sum(gt_counts.values()) + sum(pr_counts.values()) - tp)
    assoc = association / np.maximum(1., tp)
    loc = np.divide(loc_sum, tp, out=np.ones_like(tp), where=tp > 0)
    values = np.sqrt(det * assoc)

    result = {"alphas": np.round(grid, 12).tolist(), "LocA": round(float(loc[:-1].mean()), 4)}
    for key, curve in (("HOTA", values), ("DetA", det), ("AssA", assoc)):
        result[key] = round(float(curve[:-1].mean()), 4)
        result[key + "_at_50"] = round(float(curve[-1]), 4)
        result[key.lower() + "_alpha_curve"] = np.round(curve[:-1], 4).tolist()
    result["geom_identity_err_50"] = float(abs(values[-1] - np.sqrt(det[-1] * assoc[-1])))
    return result


def score_tracks(gt_frames, prediction_frames, threshold=.45):
    """Score class-labelled synthetic observations shared by both benchmarks."""
    frames = prepare(gt_frames, prediction_frames)
    primary = clear(frames, threshold)
    return {
        "mota": primary["MOTA"], "idf1": identity(frames, threshold)["IDF1"],
        "precision": primary["Precision"], "recall": primary["Recall"],
        "idsw": primary["IDSW"], "frag": primary["Frag"],
        "fp": primary["FP"], "fn": primary["FN"],
    }
