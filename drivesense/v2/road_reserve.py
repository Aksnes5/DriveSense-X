"""Causal waiting evidence for the existing road-reserved appearance slots."""

from collections import Counter
from dataclasses import dataclass


PROTOCOL = "drivesense-road-reserve-wait-v1"


@dataclass(frozen=True)
class WaitingOpportunity:
    denied: int
    first_denied_frame: int


@dataclass(frozen=True)
class RoadWaitReceipt:
    detection_index: int
    priority: str
    predecessor_id: int | None
    preceding_denials: int
    first_denied_frame: int | None
    next_denials: int
    advanced_by_wait: bool
    status: str


@dataclass(frozen=True)
class RoadWaitFrame:
    protocol: str
    source_frame_index: int | None
    contiguous: bool
    candidates: tuple[RoadWaitReceipt, ...]


def unique_road_predecessors(indices, ranked, tracks, *, eligible, gate, min_iou, confirm_hits,
                             iou_only=False, auxiliary=()):
    """Check both ends of the high-confidence, same-class geometry graph.

    ``ranked`` already applies same-class filtering. Count all ordinary gated
    edges before deciding whether any individual edge is trusted enough. An
    alternate tentative track or a second externally encoded box can break
    uniqueness even when it cannot itself inherit one of these road waits.
    """
    def ordinary(pair):
        return pair.iou >= min_iou if iou_only else pair.distance <= gate

    pending = set(auxiliary) if not iou_only else set()
    adjacent = {index: tuple((track, pair) for track, pair in ranked[index]
                            if ordinary(pair) or (track, index) in pending) for index in indices}
    incidence = Counter(track for edges in adjacent.values() for track, _ in edges)
    anchors = {}
    for index in eligible:
        edges = adjacent[index]
        if len(edges) != 1:
            continue
        track_id, pair = edges[0]
        if incidence[track_id] == 1 and ordinary(pair) and pair.iou >= min_iou and tracks[track_id].hits >= confirm_hits:
            anchors[index] = track_id
    return anchors


class RoadReserveWait:
    """Commit consecutive eligible denials only after causal association succeeds."""

    def __init__(self, cap, max_gap_seconds):
        self.cap = cap
        self.max_gap_seconds = max_gap_seconds
        self.frame_index = None
        self.waiting = {}

    def contiguous(self, frame_index, dt):
        return (frame_index is not None and self.frame_index is not None
                and frame_index == self.frame_index + 1 and 0. < dt <= self.max_gap_seconds + 1e-9)

    def previous(self, track_id, *, contiguous):
        return self.waiting.get(track_id) if contiguous else None

    def commit(self, frame_index, *, contiguous, opportunities, anchors, assignments, encoded, advanced):
        served = set(encoded)
        advanced = set(advanced)
        next_wait = {}
        rows = []
        for candidate in sorted(opportunities, key=lambda item: item.index):
            index = candidate.index
            track_id = anchors.get(index)
            prior = self.previous(track_id, contiguous=contiguous)
            next_state = None
            if track_id is None:
                status = "no_unique_predecessor"
            elif assignments.get(track_id) != index:
                status = "predecessor_not_committed"
            elif index in served:
                status = "encoded"
            elif frame_index is None:
                status = "unknown_frame_order"
            else:
                status = "anchored_no_crop"
                if prior is None:
                    next_state = WaitingOpportunity(1, frame_index)
                else:
                    next_state = WaitingOpportunity(min(self.cap, prior.denied + 1), prior.first_denied_frame)
                next_wait[track_id] = next_state
            rows.append(RoadWaitReceipt(index, candidate.road_priority, track_id, prior.denied if prior else 0,
                                        prior.first_denied_frame if prior else None, next_state.denied if next_state else 0,
                                        index in advanced, status))
        self.frame_index = frame_index
        self.waiting = next_wait
        return RoadWaitFrame(PROTOCOL, frame_index, contiguous, tuple(rows))
