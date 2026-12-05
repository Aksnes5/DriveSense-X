"""Conservative auxiliary matching after both ordinary IoU stages."""

from collections import Counter, defaultdict
from math import hypot, isfinite, sqrt

import numpy as np


CENTER_CHI_SQUARE_REFERENCE = 5.991464547107979
MAX_CENTER_ENVELOPE = 1.20


def center_radius(covariance, width, height):
    """Conservative circular envelope of the normalized 2D position covariance."""
    center = np.asarray(covariance, dtype=float)
    if center.shape != (8, 8) or not np.isfinite(center).all() or min(width, height) <= 0:
        return None
    if not np.allclose(center, center.T, rtol=1e-8, atol=1e-12):
        return None
    try:
        np.linalg.cholesky(center)
    except np.linalg.LinAlgError:
        return None
    center = center[:2, :2] / np.outer([width, height], [width, height])
    spectrum = np.linalg.eigvalsh(center)
    if spectrum[0] <= 1e-12 or not np.isfinite(spectrum).all():
        return None
    return sqrt(CENTER_CHI_SQUARE_REFERENCE * spectrum[-1])


def recover(tracks, detections, high, high_matches, low_matches, geometry, timestamp, confirm_hits,
            *, uncertainty_aware=False):
    used_tracks = {track for track, _ in high_matches + low_matches}
    used_detections = {index for _, index in high_matches}
    by_track, by_detection, ledger = defaultdict(list), Counter(), []
    for track_id, track in tracks.items():
        gap = timestamp - track.observed_at
        if track_id in used_tracks or track.hits < confirm_hits or not track.misses or not 0 < gap <= 1.0:
            continue
        x1, y1, x2, y2 = track.motion.bbox
        w, h = x2 - x1, y2 - y1
        radius = center_radius(track.motion.covariance, w, h)
        for index in high:
            detection = detections[index]
            if index in used_detections or detection.class_id != track.class_id:
                continue
            a, b, c, d = detection.bbox
            distance = geometry[track_id, index].distance
            center = hypot((a + c - x1 - x2) / (2 * w), (b + d - y1 - y2) / (2 * h))
            reason = ("innovation" if not isfinite(distance) or distance > 9.49 else
                      "scale" if not .75 <= (c - a) / w <= 4 / 3 or not .75 <= (d - b) / h <= 4 / 3 else
                      "center" if center > .75 else None)
            ledger.append({"track_id": track_id, "class_id": detection.class_id, "detection_index": index,
                           "gap_seconds": gap, "confidence": detection.confidence, "predicted_box": [x1, y1, x2, y2],
                           "detection_box": detection.bbox, "innovation_squared": distance if isfinite(distance) else None,
                           "normalized_center_distance": center, "center_uncertainty_radius": radius,
                           "center_envelope": center + radius if radius is not None else None, "reason": reason})
            if reason:
                continue
            by_track[track_id].append(index)
            by_detection[index] += 1
    matches = []
    for row in ledger:
        track, detection = row["track_id"], row["detection_index"]
        row["track_candidates"] = len(by_track.get(track, ()))
        row["detection_candidates"] = by_detection[detection]
        if row["reason"] is None:
            if row["track_candidates"] != 1 or row["detection_candidates"] != 1:
                row["reason"] = "competition"
            elif uncertainty_aware and row["center_envelope"] is None:
                row["reason"] = "invalid_center_covariance"
            elif uncertainty_aware and row["center_envelope"] > MAX_CENTER_ENVELOPE:
                row["reason"] = "center_uncertainty"
            else:
                row["reason"] = "committed"
        row["committed"] = row["reason"] == "committed"
        if row["committed"]:
            matches.append((track, detection))
    return matches, {"geometry_recovery_candidates": sum(by_detection.values()),
                     "geometry_recovery_committed": len(matches)}, ledger
