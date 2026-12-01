"""Attribute matched road service episodes using recorded stage and clock evidence."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..datasets.common import json_line, write_json
from .observability import REAPPEARANCE, synthetic_evidence
from .road_compare import compare_roads
from .road_episodes import AMBIGUOUS_IDENTITY, first_unobserved_offer


FAILURE_PROTOCOL = "drivesense-road-failure-transitions-v1"
DELIVERY_BLOCKERS = frozenset(("late_frame", "dropped_frame", "delivery_pending_at_horizon"))
AMBIGUITIES = AMBIGUOUS_IDENTITY | {"stage_ambiguous"}
REPLACEMENTS = {"new": "fresh_id_reset", "matched": "different_existing_id"}
BLOCKER_RANK = {**dict.fromkeys(DELIVERY_BLOCKERS, 0), "detector_miss": 1, "below_tracker_threshold": 2,
                "association_failure": 3, "confirmation_pending": 4, "track_localization_failure": 5,
                **dict.fromkeys((*REPLACEMENTS.values(), "different_id_unclassified"), 6)}
CLOCK_EPSILON = 1e-7


def _available(frame, unit, horizon):
    if unit == "frames":
        return frame.outcome if frame.frame_offset <= horizon else None
    offered = frame.offered_offset_ms
    if offered is None or frame.frame_deadline_offset_ms is None:
        raise ValueError("Millisecond failure attribution requires paced replay")
    if offered > horizon + CLOCK_EPSILON:
        return None
    available = (frame.frame_deadline_offset_ms if frame.outcome in ("late_frame", "dropped_frame")
                 else frame.completed_offset_ms)
    if available is None:
        raise ValueError("Paced episode lacks the recorded completion clock")
    return frame.outcome if available <= horizon + CLOCK_EPSILON else "delivery_pending_at_horizon"


def _observed_stage(outcome, frame, metric, prior, mismatch_origins):
    if outcome == "confirmed":
        if frame.track_id is None:
            raise ValueError("A confirmed road stage requires its attributable track ID")
        if metric == "unique_confirmation" or frame.track_id == prior:
            return "verified"
        if prior is None:
            return "unique_confirmation_without_predecessor"
        return mismatch_origins.setdefault(frame.track_id, REPLACEMENTS.get(frame.assignment, "different_id_unclassified"))
    if outcome in BLOCKER_RANK or outcome in AMBIGUITIES:
        return outcome
    raise ValueError(f"Unknown audited road stage {outcome!r}")


def _advanced_blockers(barriers):
    greatest = max((BLOCKER_RANK[cause] for cause in barriers if cause in BLOCKER_RANK), default=-1)
    return sorted(cause for cause in barriers if BLOCKER_RANK.get(cause, -2) == greatest)


def _classify(detail, timeline, metric, unit, horizon, *, include_evidence, period=None, deadline=None):
    prior = detail["prior_track_id"]
    supported = detail["supported_category"]
    next_offer = first_unobserved_offer(detail, unit, period=period, deadline=deadline)
    barriers = Counter()
    first_verified = None
    mismatch_origins = {}
    evidence = []
    for frame in timeline:
        outcome = _available(frame, unit, horizon)
        if outcome is None:
            break
        cause = (_observed_stage(outcome, frame, metric, prior, mismatch_origins)
                 if supported or outcome in DELIVERY_BLOCKERS else "unsupported_detector_class")
        if cause == "verified":
            first_verified = {"frame_offset": frame.frame_offset, "service_ms": frame.completed_offset_ms}
        else:
            barriers[cause] += 1
        if include_evidence:
            visible = outcome != "delivery_pending_at_horizon"
            evidence.append({"frame_index": frame.frame_index, "stage": cause,
                             "offered_offset_ms": frame.offered_offset_ms,
                             "completed_offset_ms": (frame.completed_offset_ms if visible and outcome != "late_frame" else None),
                             "frame_deadline_offset_ms": frame.frame_deadline_offset_ms,
                             "official_outcome": outcome if visible else None,
                             "track_id": frame.track_id if visible else None,
                             "recorded_assignment": frame.assignment if visible else None})
        if first_verified is not None:
            break

    advanced = _advanced_blockers(barriers)
    ambiguous = sorted(AMBIGUITIES.intersection(barriers))
    endpoint_uncertainty = sorted(AMBIGUOUS_IDENTITY.intersection(barriers))
    censor = detail["close_reason"] if next_offer <= horizon + CLOCK_EPSILON else None
    if not supported:
        terminal, reason = "unsupported", "unsupported_detector_class"
    elif metric == "same_id_recovery" and prior is None:
        terminal, reason = "no_predecessor", "unavailable_predecessor"
    elif first_verified is not None:
        terminal, reason = "verified", "verified"
    elif endpoint_uncertainty:
        terminal = "ambiguous"
        reason = endpoint_uncertainty[0] if len(endpoint_uncertainty) == 1 else "multiple_ambiguous_stages"
    elif censor:
        terminal, reason = "censored", "right_censored_" + censor
    else:
        terminal = "blocked"
        # A stage tie has no confirmed option. A definitive later pipeline stage still explains the blocker.
        if ("stage_ambiguous" in barriers
                and not any(BLOCKER_RANK[cause] >= BLOCKER_RANK["track_localization_failure"] for cause in advanced)):
            reason = "stage_ambiguous"
        elif len(advanced) == 1:
            reason = advanced[0]
        else:
            reason = "multiple_equally_advanced_blockers" if advanced else "unattributed"
    result = {"terminal": terminal, "reason": reason, "barrier_counts": dict(barriers),
              "most_advanced_observed_blockers": advanced, "ambiguous_stages": ambiguous,
              "endpoint_uncertainty_stages": endpoint_uncertainty, "verified_offset": first_verified,
              "short_followup_reason": censor, "first_unobserved_offer": next_offer, "prior_track_id": prior}
    if include_evidence:
        result["evidence"] = evidence
    return result


_METADATA_FIELDS = ("sequence", "gt_id", "category", "kind", "strata", "supported_category",
                    "start_frame", "last_visible_frame", "close_reason")


class _EpisodeIndex:
    def __init__(self, unit, horizon, include_evidence):
        self.unit, self.horizon, self.include_evidence = unit, horizon, include_evidence
        self.episodes = {}

    def accept(self, detail, timeline, *, period, deadline):
        key = tuple(detail[field] for field in ("sequence", "gt_id", "kind", "start_frame"))
        if key in self.episodes or not timeline:
            raise ValueError("Failure audit requires each visible episode exactly once with recorded observations")
        metrics = ("unique_confirmation", "same_id_recovery") if detail["kind"] in REAPPEARANCE else ("unique_confirmation",)
        judgments = {metric: _classify(detail, timeline, metric, self.unit, self.horizon,
                                      include_evidence=self.include_evidence, period=period, deadline=deadline)
                     for metric in metrics}
        self.episodes[key] = ({name: detail[name] for name in _METADATA_FIELDS}, judgments)


@dataclass
class _Arm:
    terminal: Counter = field(default_factory=Counter)
    reasons: Counter = field(default_factory=Counter)
    barrier_episodes: Counter = field(default_factory=Counter)
    barrier_observations: Counter = field(default_factory=Counter)
    recorded_predecessors: int = 0
    ambiguous_evidence: int = 0
    uncertain_endpoint_evidence: int = 0
    short_followup: int = 0

    def accept(self, result):
        self.terminal[result["terminal"]] += 1
        self.reasons[result["reason"]] += 1
        self.barrier_episodes.update(result["barrier_counts"].keys())
        self.barrier_observations.update(result["barrier_counts"])
        self.recorded_predecessors += result["prior_track_id"] is not None
        self.ambiguous_evidence += bool(result["ambiguous_stages"])
        self.uncertain_endpoint_evidence += bool(result["endpoint_uncertainty_stages"])
        self.short_followup += result["short_followup_reason"] is not None

    def report(self, denominator):
        return {"terminal": dict(self.terminal), "reasons": dict(self.reasons),
                "episodes_with_observed_barrier": dict(self.barrier_episodes),
                "observations_with_barrier": dict(self.barrier_observations),
                "episodes_with_recorded_predecessor": self.recorded_predecessors,
                "episodes_with_ambiguous_evidence": self.ambiguous_evidence,
                "episodes_with_endpoint_uncertainty_evidence": self.uncertain_endpoint_evidence,
                "episodes_with_short_followup": self.short_followup,
                "verified_rate_all_episode_starts": self.terminal["verified"] / denominator}


@dataclass
class _Pair:
    denominator: int = 0
    supported: int = 0
    reference: _Arm = field(default_factory=_Arm)
    candidate: _Arm = field(default_factory=_Arm)
    transitions: dict = field(default_factory=lambda: defaultdict(Counter))

    def accept(self, before, after, supported):
        self.denominator += 1
        self.supported += supported
        self.reference.accept(before)
        self.candidate.accept(after)
        self.transitions[before["reason"]][after["reason"]] += 1

    def report(self):
        return {"episode_starts": self.denominator, "detector_supported_episode_starts": self.supported,
                "reference": self.reference.report(self.denominator), "candidate": self.candidate.report(self.denominator),
                "reason_transitions": {origin: dict(targets) for origin, targets in self.transitions.items()}}


def _nested(groups):
    result = {}
    for (kind, stratum, metric), pair in sorted(groups.items()):
        result.setdefault(kind, {}).setdefault(stratum, {})[metric] = pair.report()
    return result


def audit_road_failures(reference, candidate, ground_truth, *, unit="service_ms", horizon=400, include_episodes=False):
    minimum = 0 if unit == "frames" else 1
    if unit not in ("frames", "service_ms") or type(horizon) is not int or horizon < minimum:
        raise ValueError("Choose a nonnegative frame horizon or a positive millisecond horizon")
    if type(include_episodes) is not bool:
        raise ValueError("include_episodes requires a Boolean flag")
    before, after = (_EpisodeIndex(unit, horizon, include_episodes) for _ in range(2))
    pair = compare_roads(reference, candidate, ground_truth, samples=0, service_episodes=True,
                         service_horizons_ms=(horizon,) if unit == "service_ms" else None,
                         episode_sinks=(before.accept, after.accept))
    if unit == "service_ms" and pair["contract"]["mode"] != "paced_replay":
        raise ValueError("Millisecond failure attribution requires paced replay")
    if before.episodes.keys() != after.episodes.keys():
        raise ValueError("Road failure transitions require identical annotated episode starts")
    groups = defaultdict(_Pair)
    per_sequence = defaultdict(lambda: defaultdict(_Pair))
    details = []
    for identity in sorted(before.episodes):
        meta, left = before.episodes[identity]
        other, right = after.episodes[identity]
        if meta != other or left.keys() != right.keys():
            raise ValueError("Road failure transitions require identical GT episodes and strata")
        for metric, result in left.items():
            for stratum in meta["strata"]:
                key = meta["kind"], stratum, metric
                groups[key].accept(result, right[metric], meta["supported_category"])
                per_sequence[meta["sequence"]][key].accept(result, right[metric], meta["supported_category"])
        if include_episodes:
            details.append({**meta, "reference": left, "candidate": right})
    report = {"protocol": FAILURE_PROTOCOL, "paired_road_protocol": pair["protocol"], **synthetic_evidence(pair["contract"]),
              "road_audit_protocol": pair["road_audit_protocol"],
              "road_episode_protocol": pair["service_episodes"]["protocol"],
              "horizon": {"unit": unit, "value": horizon}, "workload": pair["contract"],
              "reference_tracks_sha256": pair["baseline_tracks_sha256"], "candidate_tracks_sha256": pair["candidate_tracks_sha256"],
              "source_frames_sha256": pair["source_frames_sha256"], "labels_sha256": pair["labels_sha256"],
              "annotation_population_sha256": pair["annotation_population_sha256"],
              "cohort_population_sha256": pair["service_episodes"]["cohort_population_sha256"],
              "planned_frames": pair["planned_frames"], "unlabeled_frames": pair["unlabeled_frames"],
              "episode_starts": len(before.episodes), "excluded_starts": pair["service_episodes"]["excluded_starts"],
              "denominator": "all_annotated_episode_starts_in_each_possibly_overlapping_stratum",
              "attribution_rule": "first_verified_endpoint_else_terminal_uncertainty_or_observed_blocker",
              "delivery_rule": "retrospective_recorded_late_or_drop_at_own_frame_deadline",
              "censoring_rule": "first_unobserved_native_frame_offer",
              "historical_episode_followup_rule": "last_observed_frame_deadline_in_millisecond_episode_reports",
              "cohorts": _nested(groups), "by_sequence": {key: _nested(value) for key, value in sorted(per_sequence.items())}}
    if include_episodes:
        report["episodes"] = details
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "ground-truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    units = parser.add_mutually_exclusive_group()
    units.add_argument("--horizon-ms", type=int)
    units.add_argument("--horizon-frames", type=int)
    parser.add_argument("--include-episodes", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    unit = "service_ms" if args.horizon_frames is None else "frames"
    horizon = (400 if args.horizon_ms is None else args.horizon_ms) if unit == "service_ms" else args.horizon_frames
    try:
        result = audit_road_failures(args.reference, args.candidate, args.ground_truth, unit=unit, horizon=horizon,
                                     include_episodes=args.include_episodes)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    write_json(args.output, result)
    print(json_line({"output": str(args.output), "protocol": FAILURE_PROTOCOL, "episode_starts": result["episode_starts"]}))


if __name__ == "__main__":
    main()
