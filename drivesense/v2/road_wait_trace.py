"""Reconcile recorded road-wait state transitions with frame and crop evidence."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from ..datasets.common import file_name, json_line, write_json
from ..learning.contract import sha256_string
from ..tracking import TrackerConfig
from . import EVIDENCE_PROTOCOL
from .config import parse_options
from .observability import synthetic_evidence
from .road_compare import _detected, _fixed_contract, _frame_status, _timestamp
from .road_crop_audit import _detections, _frame_crop
from .road_reserve import PROTOCOL as WAIT_PROTOCOL
from .tracker import VULNERABLE_CLASSES


PROTOCOL = "drivesense-v2-road-wait-state-audit-v1"


def _links(action, detections, threshold):
    high = {index for index, row in enumerate(detections)
            if row["class_id"] in VULNERABLE_CLASSES and row["confidence"] >= threshold}
    edges = set()
    for label in ("after_geometry", "auxiliary_pending"):
        entries = action.get(label)
        if (not isinstance(entries, list) or any(not isinstance(edge, list) or len(edge) != 2
                or type(edge[0]) is not int or edge[0] < 1 or type(edge[1]) is not int
                or not 0 <= edge[1] < len(detections) for edge in entries)):
            raise ValueError("Invalid pre-association road edge evidence")
        edges.update((track, index) for track, index in entries if index in high)
    track_degree, detection_degree = (Counter(edge[axis] for edge in edges) for axis in (0, 1))
    ordinary = {tuple(edge) for edge in action["after_geometry"]}
    return {(track, index) for track, index in ordinary if track_degree[track] == detection_degree[index] == 1}


class _WaitAudit:
    def __init__(self, contract, settings, options, include_frames):
        self.contract, self.settings, self.options = contract, settings, options
        self.frames = [] if include_frames else None
        self.by_sequence = Counter()
        self.current = self.last_commit = None
        self.waiting = {}
        self.counts = Counter()
        self.deadline = contract["processing"]["replay_deadline_ms"]
        self.offer_period = 1000 / contract["processing"]["replay_fps"] if self.deadline is not None else None

    def _record_ordinal(self, frame, status):
        sequence = file_name(frame.get("sequence"), "road wait source sequence")
        index, timestamp = frame.get("index"), frame.get("time_seconds")
        if (sequence not in self.contract["sequences"] or type(index) is not int or index != self.by_sequence[sequence]
                or not _timestamp(timestamp) or not isclose(timestamp, index / 5, rel_tol=0., abs_tol=1e-7)):
            raise ValueError("Road wait trace must retain complete ordered native frames")
        if sequence != self.current:
            if self.by_sequence[sequence]:
                raise ValueError("Road wait trace sequences may not interleave")
            self.current, self.last_commit, self.waiting = sequence, None, {}
        self.counts["offered_frames"] += 1
        self.counts[status + "_frames"] += 1
        self.by_sequence[sequence] += 1
        return sequence, index, timestamp

    def _opportunities(self, receipt, crop, detections, processing_index, contiguous, qualified_edges):
        wanted = {index: priority for index, (_, priority) in crop.steps.items() if priority is not None}
        candidates = receipt.get("candidates")
        receipt_fields = {"detection_index", "priority", "predecessor_id", "preceding_denials", "first_denied_frame",
                          "next_denials", "advanced_by_wait", "status"}
        seen, claimed_anchors, next_wait = set(), set(), {}
        if not isinstance(candidates, list):
            raise ValueError("Road wait candidate evidence must be a list")
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != receipt_fields:
                raise ValueError("Road wait candidate evidence lacks required fields")
            index, prior_id = candidate["detection_index"], candidate["predecessor_id"]
            advanced = candidate["advanced_by_wait"]
            if (type(index) is not int or index not in wanted or index in seen
                    or candidate["priority"] != wanted[index] or detections[index]["class_id"] not in VULNERABLE_CLASSES
                    or type(advanced) is not bool or prior_id is not None and (type(prior_id) is not int or prior_id < 1)):
                raise ValueError("Invalid or duplicate road wait opportunity")
            seen.add(index)
            if prior_id is not None:
                if prior_id in claimed_anchors or qualified_edges is not None and (prior_id, index) not in qualified_edges:
                    raise ValueError("Road wait receipt lacks a unique pre-association predecessor")
                claimed_anchors.add(prior_id)
            old_denials, first = self.waiting.get(prior_id, (0, None)) if contiguous else (0, None)
            if (type(candidate["preceding_denials"]) is not int or candidate["preceding_denials"] != old_denials
                    or first is not None and type(candidate["first_denied_frame"]) is not int
                    or candidate["first_denied_frame"] != first):
                raise ValueError("Road wait receipt carries a stale or uncommitted opportunity")
            physical_work = index in crop.encoded
            if advanced and (not old_denials or not physical_work or crop.steps[index][0] != "road_reserved"):
                raise ValueError("Reported priority advancement lacks carried wait and actual reserved work")
            detection = detections[index]
            same_assignment = (detection.get("track_id") == prior_id and detection.get("assignment") == "matched"
                               and detection.get("state") == "confirmed")
            if prior_id is None:
                status, next_denials = "no_unique_predecessor", 0
            elif not same_assignment:
                status, next_denials = "predecessor_not_committed", 0
            elif physical_work:
                status, next_denials = "encoded", 0
            else:
                status = "anchored_no_crop"
                next_denials = min(self.options.vru_wait_cap, old_denials + 1)
                next_wait[prior_id] = (next_denials, processing_index if first is None else first)
            if candidate["status"] != status or type(candidate["next_denials"]) is not int or candidate["next_denials"] != next_denials:
                raise ValueError("Waiting state disagrees with actual crop or committed association")
            self.counts["opportunity:" + status] += 1
            self.counts["road_priority_opportunities"] += 1
            self.counts["road_priority_physically_encoded"] += physical_work
            self.counts["priority_advancement_receipts"] += advanced
        if seen != wanted.keys():
            raise ValueError("Road wait opportunities do not cover the recorded priority candidates")
        return next_wait

    def consume(self, row):
        frame = row["frame"]
        status = _frame_status(row, self.deadline)
        if self.offer_period is not None and not isclose(row["replay"]["scheduled_ms"], self.counts["offered_frames"] * self.offer_period,
                                                        rel_tol=0., abs_tol=1e-5):
            raise ValueError("Road wait clock violates recorded offered cadence")
        sequence, index, timestamp = self._record_ordinal(frame, status)
        trace = row.get("v2_evidence")
        if not isinstance(trace, dict) or trace.get("protocol") != EVIDENCE_PROTOCOL or trace.get("source_time") != timestamp:
            raise ValueError("Every offer needs current V2 frame evidence")
        detections = _detections(row)
        crop = _frame_crop(row, detections, self.settings.high_confidence, status)
        if status == "dropped":
            if trace.get("action") is not None:
                raise ValueError("Dropped offer cannot commit waiting state")
            if self.frames is not None:
                self.frames.append({"sequence": sequence, "frame_index": index, "delivery": status, "wait": None})
            return
        _detected(row, self.contract)
        action = trace.get("action")
        if not isinstance(action, dict) or crop.encoded is None:
            raise ValueError("Completed frame lacks reconciled crop evidence")
        budget = action.get("budget")
        reserved = sum(reason == "road_reserved" for reason, _ in crop.steps.values())
        if (budget is not None and (type(budget) is not int or budget < len(crop.encoded))
                or self.settings.max_features is not None and len(crop.encoded) > self.settings.max_features
                or reserved > self.options.vru_reserve):
            raise ValueError("Recorded work exceeds the hard crop or road reservation limit")
        contiguous = (self.last_commit is not None and self.last_commit[0] + 1 == index
                      and 0 < timestamp - self.last_commit[1] <= self.options.vru_wait_max_gap_seconds + 1e-9)
        receipt = action.get("road_wait")
        if (not isinstance(receipt, dict) or receipt.get("protocol") != WAIT_PROTOCOL
                or type(receipt.get("source_frame_index")) is not int or receipt["source_frame_index"] != index
                or type(receipt.get("contiguous")) is not bool or receipt["contiguous"] != contiguous):
            raise ValueError("Recorded road wait continuity contradicts the processed native frame order")
        edges = None if self.settings.association == "iou" else _links(action, detections, self.settings.high_confidence)
        self.waiting = self._opportunities(receipt, crop, detections, index, contiguous, edges)
        self.last_commit = index, timestamp
        self.counts["processed_frames"] += 1
        self.counts["processed_without_continuity"] += not contiguous
        self.counts["encoded_crops"] += len(crop.encoded)
        self.counts["encoded_on_late_frames"] += len(crop.encoded) if status == "late" else 0
        if self.frames is not None:
            self.frames.append({"sequence": sequence, "frame_index": index, "delivery": status, "wait": receipt})


def audit_wait_trace(tracks, *, include_frames=False):
    with Path(tracks).open("rb") as handle:
        digest = sha256()
        source = next(handle, b"{}")
        digest.update(source)
        header = json.loads(source)
        if header.get("type") != "tracks" or header.get("version") != 1:
            raise ValueError("Road wait audit needs a versioned tracks stream")
        manifest = header["manifest"]
        options = parse_options(manifest["config"]["v2"])
        if (options is None or options.vru_reserve_policy != "bounded-wait" or not options.trace
                or manifest.get("v2", {}).get("road_wait_protocol") != WAIT_PROTOCOL):
            raise ValueError("Road wait audit requires recorded bounded-wait trace mode")
        contract = _fixed_contract(manifest)
        if not sha256_string(contract["encoder_sha256"]):
            raise ValueError("Road wait audit requires the recorded fixed encoder identity")
        settings = TrackerConfig(**manifest["config"].get("tracker", {}))
        ledger = _WaitAudit(contract, settings, options, include_frames)
        for source in handle:
            digest.update(source)
            ledger.consume(json.loads(source))
    if set(ledger.by_sequence) != set(contract["sequences"]) or not ledger.counts["processed_frames"]:
        raise ValueError("Road wait trace lacks the complete declared sequence receipts")
    expected = (manifest.get("evaluation_scope", {}).get("core_evidence") or {}).get("frames_per_sequence")
    if expected is not None and dict(ledger.by_sequence) != expected:
        raise ValueError("Road wait trace does not cover the sealed native frame counts")
    result = {
        "protocol": PROTOCOL, "wait_protocol": WAIT_PROTOCOL, **synthetic_evidence(manifest),
        "tracks_sha256": digest.hexdigest(), "measurement_mode": contract["mode"], "workload": contract,
        "count_cap": options.vru_wait_cap, "max_contiguous_gap_seconds": options.vru_wait_max_gap_seconds,
        "edge_scope": ("recorded_ordinary_and_auxiliary_adjacency" if settings.association != "iou"
                       else "iou_predecessor_claim_unresolved_from_distance_trace"),
        "evidence_scope": "state_transitions_on_recorded_assignments_and_physical_encoding",
        "priority_scope": "advance_flags_reconciled_with_carried_wait_and_dispatched_slots",
        "native_frame_scope": "sealed_frame_counts" if expected is not None else "contiguous_through_each_logged_end",
        "counts": dict(ledger.counts), "frames_by_sequence": dict(ledger.by_sequence),
    }
    if ledger.frames is not None:
        result["frames"] = ledger.frames
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-frames", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh road wait audit output")
    try:
        result = audit_wait_trace(args.tracks, include_frames=args.include_frames)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    write_json(args.output, result)
    print(json_line({"output": str(args.output), "protocol": PROTOCOL, "counts": result["counts"]}))


if __name__ == "__main__":
    main()
