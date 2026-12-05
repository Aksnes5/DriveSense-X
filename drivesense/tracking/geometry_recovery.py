"""Conservative auxiliary matching after both ordinary IoU stages."""

from collections import Counter, defaultdict
from math import hypot, isfinite


def recover(tracks, detections, high, high_matches, low_matches, geometry, timestamp, confirm_hits):
    used_tracks = {track for track, _ in high_matches + low_matches}
    used_detections = {index for _, index in high_matches}
    by_track, by_detection, ledger = defaultdict(list), Counter(), []
    for track_id, track in tracks.items():
        gap = timestamp - track.observed_at
        if track_id in used_tracks or track.hits < confirm_hits or not track.misses or not 0 < gap <= 1.0:
            continue
        x1, y1, x2, y2 = track.motion.bbox
        w, h = x2 - x1, y2 - y1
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
                           "normalized_center_distance": center, "reason": reason})
            if reason:
                continue
            by_track[track_id].append(index)
            by_detection[index] += 1
    matches = [(track, indices[0]) for track, indices in by_track.items()
               if len(indices) == 1 and by_detection[indices[0]] == 1]
    committed = set(matches)
    for row in ledger:
        track, detection = row["track_id"], row["detection_index"]
        row["track_candidates"] = len(by_track.get(track, ()))
        row["detection_candidates"] = by_detection[detection]
        row["committed"] = (track, detection) in committed
        row["reason"] = row["reason"] or ("committed" if row["committed"] else "competition")
    return matches, {"geometry_recovery_candidates": sum(by_detection.values()),
                     "geometry_recovery_committed": len(matches)}, ledger
