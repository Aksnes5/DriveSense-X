"""Audit V2 crop deadline decisions from recorded paced tracking evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json

import numpy as np

from ..datasets.common import digest_file, file_name, json_line, read_json, write_json
from ..learning.contract import sha256_string
from . import EVIDENCE_PROTOCOL, PROTOCOL
from .value import ENCODER_COST_SCOPE, CostProfile


DEADLINE_AUDIT_PROTOCOL = "drivesense-v2-deadline-audit-v1"
DEADLINE_TRACE_PROTOCOL = "drivesense-v2-paced-cutoff-v1"
CLOCK_TOLERANCE_MS = 1e-4


def _number(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True)
class _Contract:
    replay_fps: float
    deadline_ms: float
    reserve_ms: float
    source_kind: str
    source_fps: float
    scope: dict
    models: dict
    timing_provenance: str
    evidence_level: str
    cost: CostProfile | None
    cost_kind: str | None
    cost_scope: str | None
    cost_capture_sha256: str | None


def _contract(header, profile_path, allow_synthetic):
    manifest = header.get("manifest") or {}
    cfg = manifest.get("config") or {}
    v2 = manifest.get("v2") or {}
    options = cfg.get("v2") or {}
    source_kind = (manifest.get("source") or {}).get("kind")
    if (header.get("type") != "tracks" or header.get("version") != 1
            or manifest.get("measurement_mode") != "paced_replay"
            or manifest.get("detection_cache") is not None or manifest.get("detection_cache_sha256") is not None
            or source_kind not in ("mot", "sequence") or cfg.get("frame_stride") != 1
            or options.get("trace") is not True or v2.get("v2_protocol") != PROTOCOL
            or v2.get("evidence_protocol") != EVIDENCE_PROTOCOL):
        raise ValueError("Deadline audit requires a native paced tracking stream with V2 evidence enabled")
    marker = v2.get("deadline_trace_protocol")
    if marker is not None and marker != DEADLINE_TRACE_PROTOCOL:
        raise ValueError("Unsupported paced deadline trace clock")
    cadence, deadline, reserve = cfg.get("replay_fps"), cfg.get("replay_deadline_ms"), options.get("reserve_ms", 0)
    source_fps = cfg.get("fps")
    if source_fps is None:
        source_fps = 5 if source_kind == "mot" else 30
    if (any(not _number(value) or value <= 0 for value in (cadence, deadline, source_fps))
            or not _number(reserve) or reserve < 0):
        raise ValueError("The recorded cadence, source rate, deadline or reserve is invalid")

    model_records = manifest.get("models") or {}
    models = {name: row.get("sha256") for name, row in model_records.items()}
    if any(not sha256_string(value) for value in models.values()):
        raise ValueError("Deadline audit requires valid recorded model digests")
    configured_profile = cfg.get("run_profile")
    run_profile = manifest.get("run_profile") or configured_profile
    if (not isinstance(run_profile, str) or not run_profile
            or configured_profile is not None and run_profile != configured_profile):
        raise ValueError("A deadline trace must identify its run profile")
    scope = manifest.get("evaluation_scope") or {}
    sequences = scope.get("sequences")
    if scope:
        if (scope.get("role") not in ("development", "final") or not sha256_string(scope.get("policy_sha256"))
                or not isinstance(sequences, list) or not sequences
                or len({file_name(name, "evaluation sequence") for name in sequences}) != len(sequences)):
            raise ValueError("Invalid evaluation scope in paced deadline trace")
        if scope["role"] == "final" and not sha256_string(scope.get("final_seal_sha256")):
            raise ValueError("A final deadline trace needs its sealed plan digest")
    if source_kind == "mot" and run_profile != "demo" and not scope:
        raise ValueError("Formal BDD deadline audit needs an explicit evaluation scope")
    if run_profile != "demo" and "detector" not in models:
        raise ValueError("Formal paced trace lacks the live detector identity")

    kind = v2.get("cost_model_kind")
    cost_scope = v2.get("cost_model_scope")
    capture = v2.get("cost_capture_sha256")
    cost_digest = models.get("v2_cost_profile")
    if ((cost_digest is None) != (kind is None) or bool(options.get("cost_profile")) != (kind is not None)
            or kind not in (None, "measured", "synthetic")
            or (kind is not None and cost_scope not in (ENCODER_COST_SCOPE, "declared_full_action"))
            or (kind is None and (cost_scope is not None or capture is not None))
            or (capture is not None and not sha256_string(capture))
            or (cost_scope == ENCODER_COST_SCOPE and (kind != "measured" or capture is None or reserve <= 0))):
        raise ValueError("Inconsistent crop cost provenance in paced deadline trace")
    synthetic = run_profile == "demo" or kind == "synthetic"
    if synthetic and not allow_synthetic:
        raise ValueError("Demo and synthetic traces require explicit --allow-synthetic")
    cost = None
    if profile_path is not None:
        if cost_digest != digest_file(profile_path)["sha256"]:
            raise ValueError("Crop cost artifact differs from the recorded profile digest")
        cost = CostProfile.from_dict(read_json(profile_path))
        if (cost.kind, cost.scope, cost.capture_sha256) != (kind, cost_scope, capture):
            raise ValueError("Crop cost artifact scope does not match the trace")
    return _Contract(
        cadence, deadline, reserve, source_kind, source_fps, scope, models,
        "explicit_paced_cutoff" if marker else "legacy_paced_cutoff",
        "demo_or_synthetic" if synthetic else "recorded_paced_diagnostic",
        cost, kind, cost_scope, capture,
    )


def _selection(action, key):
    values = action.get(key)
    if (not isinstance(values, list) or any(type(value) is not int or value < 0 for value in values)
            or len(values) != len(set(values))):
        raise ValueError(f"Invalid {key} crop set")
    return set(values)


@dataclass(frozen=True)
class _Observation:
    sequence: str
    frame: int
    status: str
    scheduled_ms: float
    ready_ms: float
    started_ms: float | None
    finished_ms: float | None
    encoded_crops: int
    reason: str | None = None
    planning_remaining_ms: float | None = None
    dispatch_remaining_ms: float | None = None
    estimated_crop_ms: float | None = None

    def timings(self, deadline_ms, reserve_ms):
        result = {"offered_to_ready_ms": max(0., self.ready_ms - self.scheduled_ms)}
        if self.finished_ms is None:
            return result
        cutoff = self.scheduled_ms + deadline_ms
        result.update(
            offered_to_finish_ms=self.finished_ms - self.scheduled_ms,
            ready_to_start_ms=max(0., self.started_ms - self.ready_ms),
            finish_remaining_ms=cutoff - self.finished_ms,
        )
        if self.dispatch_remaining_ms is not None:
            dispatched = cutoff - self.dispatch_remaining_ms
            result.update(
                final_check_ms=dispatched,
                started_to_final_check_ms=max(0., dispatched - self.started_ms),
                final_check_to_finish_ms=max(0., self.finished_ms - dispatched),
                initial_to_final_check_ms=max(0., self.planning_remaining_ms - self.dispatch_remaining_ms),
            )
        if self.calibratable:
            result["profile_plus_reserve_ms"] = self.estimated_crop_ms + reserve_ms
            result["estimated_headroom_at_check_ms"] = self.dispatch_remaining_ms - result["profile_plus_reserve_ms"]
            result["final_check_window_minus_profile_and_reserve_ms"] = (
                result["final_check_to_finish_ms"] - result["profile_plus_reserve_ms"]
            )
        return result

    @property
    def calibratable(self):
        return self.encoded_crops > 0 and self.dispatch_remaining_ms is not None and self.estimated_crop_ms is not None


def _observation(row, contract, ordinal, previous_finish):
    frame = row.get("frame") or {}
    seq = file_name(frame.get("sequence"), "deadline trace sequence")
    index, frame_time = frame.get("index"), frame.get("time_seconds")
    if (type(index) is not int or index < 0 or not _number(frame_time)
            or abs(frame_time - index / contract.source_fps) * 1000 > CLOCK_TOLERANCE_MS
            or not sha256_string(row.get("rgb_sha256"))):
        raise ValueError("Invalid native frame coordinates or RGB identity in deadline trace")
    replay = row.get("replay") or {}
    status, scheduled, ready, started, finished = (
        replay.get(name) for name in ("status", "scheduled_ms", "ready_ms", "started_ms", "finished_ms")
    )
    cutoff = ordinal * 1000 / contract.replay_fps
    if (status not in ("timely", "late", "dropped") or not _number(scheduled) or not _number(ready)
            or abs(scheduled - cutoff) > CLOCK_TOLERANCE_MS or ready + CLOCK_TOLERANCE_MS < scheduled):
        raise ValueError(f"Invalid paced schedule or ready timestamp at {seq}/{index}")
    trace = row.get("v2_evidence") or {}
    if trace.get("protocol") != EVIDENCE_PROTOCOL or trace.get("source_time") != frame_time or "action" not in trace:
        raise ValueError(f"Missing or mismatched V2 frame evidence at {seq}/{index}")
    action = trace["action"]
    work = row.get("appearance_work") or {}
    deadline = scheduled + contract.deadline_ms
    if status == "dropped":
        if (started is not None or finished is not None or replay.get("reason") != "deadline_before_detection"
                or row.get("detector") is not None or row.get("tracks") or row.get("detections")
                or action is not None or work.get("encoded_crops", 0) != 0):
            raise ValueError(f"Dropped frame claims executed work at {seq}/{index}")
        return _Observation(seq, index, status, scheduled, ready, None, None, 0)
    if (not _number(started) or not _number(finished)
            or started + CLOCK_TOLERANCE_MS < max(ready, previous_finish)
            or finished + CLOCK_TOLERANCE_MS < started or started > deadline + CLOCK_TOLERANCE_MS
            or abs(finished - deadline) > CLOCK_TOLERANCE_MS and (finished <= deadline) != (status == "timely")):
        raise ValueError(f"Invalid cutoff or completion clock at {seq}/{index}")
    detector = row.get("detector")
    if (not isinstance(detector, dict) or contract.models.get("detector") is not None
            and detector.get("model_sha256") != contract.models["detector"]):
        raise ValueError(f"Completed frame lacks its recorded live detector identity at {seq}/{index}")
    if (not isinstance(action, dict) or action.get("timestamp") != frame_time
            or not isinstance(action.get("reason"), str) or not action["reason"]):
        raise ValueError(f"Completed frame lacks the current V2 action at {seq}/{index}")
    requested, encoded = (_selection(action, key) for key in ("requested_crops", "encoded_crops"))
    declared_count = work.get("encoded_crops", 0)
    if requested != encoded or type(declared_count) is not int or declared_count != len(encoded):
        raise ValueError(f"Requested and actually encoded crop evidence disagrees at {seq}/{index}")
    planning, dispatch, estimate = (
        action.get(key) for key in ("remaining_ms", "dispatch_remaining_ms", "estimated_ms")
    )
    if (any(value is not None and not _number(value) for value in (planning, dispatch, estimate))
            or estimate is not None and estimate < 0
            or dispatch is not None and planning is None
            or dispatch is not None and dispatch > planning + CLOCK_TOLERANCE_MS):
        raise ValueError(f"Invalid planning budget record at {seq}/{index}")
    for remaining in (planning, dispatch):
        if remaining is not None and not started - CLOCK_TOLERANCE_MS <= deadline - remaining <= finished + CLOCK_TOLERANCE_MS:
            raise ValueError(f"Crop budget check is outside the processing window at {seq}/{index}")
    if (estimate is not None and estimate > 0 and contract.cost_kind is None
            or not encoded and estimate not in (0, None)
            or estimate is not None and contract.cost is not None and contract.cost.estimate(len(encoded)) != estimate):
        raise ValueError(f"Crop estimate differs from compatible profile evidence at {seq}/{index}")
    return _Observation(seq, index, status, scheduled, ready, started, finished, len(encoded),
                        action["reason"], planning, dispatch, estimate)


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    p50, p95 = np.quantile(values, (.5, .95))
    return {"rows": int(len(values)), "mean": float(values.mean()), "p50": float(p50),
            "p95": float(p95), "maximum": float(values.max())}


@dataclass
class _Summary:
    counts: Counter = field(default_factory=Counter)
    timings: dict = field(default_factory=lambda: defaultdict(list))

    def add(self, observation, timings):
        self.counts["offered"] += 1
        self.counts[observation.status] += 1
        if observation.finished_ms is not None:
            self.counts["completed"] += 1
            self.counts["positive_crop_completed"] += bool(observation.encoded_crops)
            self.counts["with_final_budget_check"] += observation.dispatch_remaining_ms is not None
        if observation.calibratable:
            self.counts["comparable_positive_crop"] += 1
            planned_over = timings["estimated_headroom_at_check_ms"] < -CLOCK_TOLERANCE_MS
            observed_over = timings["final_check_window_minus_profile_and_reserve_ms"] > CLOCK_TOLERANCE_MS
            self.counts["estimate_exceeds_remaining_at_check"] += planned_over
            self.counts["estimate_fits_at_check"] += not planned_over
            self.counts["observed_window_exceeds_profile_plus_reserve"] += observed_over
            self.counts["late_despite_estimate_fitting"] += not planned_over and observation.status == "late"
        if observation.status == "late":
            if observation.dispatch_remaining_ms is None:
                self.counts["late_without_final_budget_check"] += 1
            elif observation.dispatch_remaining_ms < -CLOCK_TOLERANCE_MS:
                self.counts["late_already_at_final_check"] += 1
            else:
                self.counts["late_after_final_check"] += 1
        for name, value in timings.items():
            if name != "final_check_ms":
                self.timings[name].append(value)

    def report(self, *, conditional_on_completed=False):
        count_names = (
            "offered", "timely", "late", "dropped", "completed", "positive_crop_completed", "with_final_budget_check",
            "comparable_positive_crop", "estimate_exceeds_remaining_at_check", "estimate_fits_at_check",
            "observed_window_exceeds_profile_plus_reserve", "late_despite_estimate_fitting", "late_already_at_final_check",
            "late_after_final_check", "late_without_final_budget_check",
        )
        counts = {key: self.counts[key] for key in count_names}
        if conditional_on_completed:
            del counts["offered"], counts["dropped"]
            coverage = (("timely", "completed"), ("late", "completed"))
        else:
            coverage = (("timely", "offered"), ("late", "offered"), ("dropped", "offered"))
        rates = {}
        for name, denominator in (*coverage,
            ("with_final_budget_check", "completed"),
            ("comparable_positive_crop", "positive_crop_completed"),
            ("estimate_exceeds_remaining_at_check", "comparable_positive_crop"),
            ("observed_window_exceeds_profile_plus_reserve", "comparable_positive_crop"),
            ("late_despite_estimate_fitting", "estimate_fits_at_check"),
        ):
            total = counts[denominator]
            rates[name] = {"count": counts[name], "denominator": total,
                           "denominator_name": denominator, "rate": counts[name] / total if total else None}
        return {"counts": counts, "rates": rates,
                "timings_ms": {key: _stats(values) for key, values in sorted(self.timings.items())}}


def audit_deadlines(tracks, *, cost_profile=None, allow_synthetic=False, include_frames=False):
    """Compare recorded final-gate budgets against observed cutoff windows."""
    frame_digest, input_digest = sha256(), sha256()
    observed, by_crops, rows = _Summary(), defaultdict(_Summary), []
    reasons, sequences = Counter(), Counter()
    sequence = None
    previous_finish = -float("inf")
    tracks = Path(tracks)
    with tracks.open("rb") as handle:
        line = handle.readline()
        input_digest.update(line)
        contract = _contract(json.loads(line or b"{}"), Path(cost_profile) if cost_profile is not None else None,
                             allow_synthetic)
        for ordinal, line in enumerate(handle):
            row = json.loads(line)
            observation = _observation(row, contract, ordinal, previous_finish)
            name, index = observation.sequence, observation.frame
            if index != sequences[name] or name != sequence and sequences[name]:
                raise ValueError("A paced sequence is incomplete, repeated or reordered")
            sequences[name] += 1
            sequence = name
            if observation.finished_ms is not None:
                previous_finish = observation.finished_ms
            timings = observation.timings(contract.deadline_ms, contract.reserve_ms)
            observed.add(observation, timings)
            if observation.finished_ms is not None:
                by_crops[observation.encoded_crops].add(observation, timings)
                reasons[observation.reason] += 1
            frame_digest.update((json_line([row["frame"], row["rgb_sha256"]]) + "\n").encode("utf-8"))
            input_digest.update(line)
            if include_frames:
                rows.append({**dict(vars(observation)), **timings})
    if not sequences:
        raise ValueError("A deadline audit needs at least one offered frame")
    expected = contract.scope.get("sequences")
    sealed = (contract.scope.get("core_evidence") or {}).get("frames_per_sequence")
    if expected is not None and set(sequences) != set(expected) or sealed is not None and dict(sequences) != sealed:
        raise ValueError("A deadline trace does not cover its declared evaluation workloads")
    result = {
        "protocol": DEADLINE_AUDIT_PROTOCOL,
        "measurement_mode": "paced_replay",
        "evidence_level": contract.evidence_level,
        "clock_provenance": contract.timing_provenance,
        "cutoff_boundary": "runtime_finish_before_v2_recording_and_jsonl_serialization",
        "window_scope": "final_budget_check_to_runtime_cutoff_including_unseparated_remaining_work",
        "estimate_scope": contract.cost_scope,
        "estimate_provenance": ("verified_profile_file" if contract.cost is not None else
                                "recorded_estimate_only" if contract.cost_kind is not None else None),
        "cost_model_kind": contract.cost_kind,
        "cost_capture_sha256": contract.cost_capture_sha256,
        "timing_contract": {"replay_fps": contract.replay_fps, "deadline_ms": contract.deadline_ms,
                            "reserve_ms": contract.reserve_ms, "source_kind": contract.source_kind,
                            "source_fps": contract.source_fps, "tolerance_ms": CLOCK_TOLERANCE_MS},
        "input": {"tracks_sha256": input_digest.hexdigest(), "frame_population_sha256": frame_digest.hexdigest(),
                  "frames_by_sequence": dict(sorted(sequences.items())), "models": contract.models,
                  "evaluation_policy_sha256": contract.scope.get("policy_sha256"),
                  "final_seal_sha256": contract.scope.get("final_seal_sha256")},
        "summary": observed.report(),
        "by_completed_crop_count": {str(count): group.report(conditional_on_completed=True)
                                    for count, group in sorted(by_crops.items())},
        "completed_reasons": dict(sorted(reasons.items())),
    }
    if contract.cost is not None:
        counts = dict(contract.cost.sample_counts)
        result["verified_profile_knots"] = [
            {"maximum_crops": size, "p95_ms": cost, "samples": counts[size]}
            for size, cost in contract.cost.p95_ms
        ]
    if include_frames:
        result["frames"] = rows
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", required=True, type=Path, help="V2 paced replay tracks JSONL with trace enabled")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cost-profile", type=Path, help="Verify the cost profile used by the trace")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow diagnostic demo or synthetic input")
    parser.add_argument("--include-frames", action="store_true", help="Include all computed row timing details")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        report = audit_deadlines(args.tracks, cost_profile=args.cost_profile, allow_synthetic=args.allow_synthetic,
                                 include_frames=args.include_frames)
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        parser.error(str(exc))
    write_json(args.output, report)
    print(json_line({"output": str(args.output), "protocol": DEADLINE_AUDIT_PROTOCOL,
                     "offered": report["summary"]["counts"]["offered"]}))


if __name__ == "__main__":
    main()
