"""Measure GT-defined first-sighting and reappearance service on audited road tracks."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import file_name, json_line, write_json
from ..detectors import COCO_TO_BDD
from ..learning.contract import sha256_string
from .observability import REAPPEARANCE, evaluate_road_files, synthetic_evidence


EPISODE_PROTOCOL = "drivesense-road-service-episodes-v1"
FRAME_HORIZONS = (0, 1, 2, 5)
SERVICE_HORIZONS_MS = (100, 200, 400, 1000)
COHORTS = REAPPEARANCE | {"first_visible_annotated"}
START_CENSORING = frozenset(("left_censored", "first_visibility_censored", "visibility_gap_censored"))
AMBIGUOUS_LOCATION = frozenset(("coverage_ambiguous", "attribution_ambiguous"))
AMBIGUOUS_IDENTITY = AMBIGUOUS_LOCATION | {"identity_ambiguous"}
NO_DETECTION = frozenset(("detector_miss", "late_frame", "dropped_frame", "coverage_ambiguous"))
METRICS = ("audited_detection", "localized_delivery", "unique_confirmation", "same_id_recovery")


def _horizons(values, *, first, label):
    values = tuple(values)
    if not values or any(type(value) is not int or value < first for value in values) or tuple(sorted(set(values))) != values:
        raise ValueError(f"{label} requires a strictly increasing list of integers >= {first}")
    return values


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def first_unobserved_offer(episode, unit, period=None, deadline=None):
    """Return the next possible offer after contiguous observed GT visibility."""
    if unit == "frames":
        return episode["last_visible_frame"] - episode["start_frame"] + 1
    followup = episode["followup_service_ms"]
    if period is None or deadline is None or followup is None:
        raise ValueError("Millisecond road service requires paced replay")
    return followup - deadline + period


def _contract(manifest):
    cfg = manifest.get("config") or {}
    scope = manifest.get("evaluation_scope") or {}
    mode = manifest.get("measurement_mode")
    if (manifest.get("source", {}).get("kind") != "mot" or cfg.get("frame_stride") != 1
            or cfg.get("fps") not in (None, 5) or cfg.get("perturbation")
            or mode not in ("paced_replay", "cache_replay", "offline")
            or scope.get("role") not in ("development", "final") or not sha256_string(scope.get("policy_sha256"))):
        raise ValueError("Episode analysis needs a recorded native BDD MOT development or final run")
    sequences = scope.get("sequences")
    if not isinstance(sequences, list) or not sequences:
        raise ValueError("Episode analysis requires the declared evaluation sequences")
    sequences = tuple(file_name(name, "BDD episode sequence") for name in sequences)
    if len(set(sequences)) != len(sequences):
        raise ValueError("Duplicate sequence in road episode scope")
    if scope["role"] == "final" and not sha256_string(scope.get("final_seal_sha256")):
        raise ValueError("Final episode analysis needs the registered final seal digest")
    period, deadline = cfg.get("replay_fps"), cfg.get("replay_deadline_ms")
    if mode == "paced_replay":
        if not all(_number(item) and item > 0 for item in (period, deadline)):
            raise ValueError("Paced episode analysis requires the recorded cadence and deadline")
    elif period is not None or deadline is not None:
        raise ValueError("Unpaced episode analysis cannot inherit a paced deadline")
    space = (cfg.get("detector") or {}).get("class_space")
    if space not in ("bdd", "coco"):
        raise ValueError("Road episode class coverage needs a registered detector class space")
    supported = set(TRACK_CLASSES)
    if space == "coco":
        supported &= set(COCO_TO_BDD.values())
    return mode, sequences, supported, (1000 / period if period else None), deadline


@dataclass(frozen=True)
class _Offset:
    frames: int
    service_ms: float | None


@dataclass(frozen=True)
class RoadEpisodeFrame:
    frame_index: int
    frame_offset: int
    offered_offset_ms: float | None
    completed_offset_ms: float | None
    frame_deadline_offset_ms: float | None
    outcome: str
    track_id: int | None
    assignment: str | None


@dataclass
class _Episode:
    sequence: str
    identity: str
    category: str
    kind: str
    strata: tuple[str, ...]
    supported: bool
    prior_track_id: int | None
    start: int
    offered_ms: float | None
    end: int = field(init=False)
    followup_ms: float | None = None
    outcomes: Counter = field(default_factory=Counter)
    start_outcome: str | None = None
    first: dict[str, _Offset] = field(default_factory=dict)
    uncertain: dict[str, _Offset] = field(default_factory=dict)
    wrong_confirmations: int = 0
    timeline: list[RoadEpisodeFrame] | None = None

    def __post_init__(self):
        self.end = self.start

    def record(self, sample, index, offered, finished, deadline):
        self.end = index
        if offered is not None:
            # A visibility opportunity carries its own available delivery window.
            self.followup_ms = offered + deadline - self.offered_ms
        outcome = sample.outcome
        if self.start_outcome is None:
            self.start_outcome = outcome
        self.outcomes[outcome] += 1
        offset = _Offset(index - self.start, None if finished is None else finished - self.offered_ms)
        if self.timeline is not None:
            self.timeline.append(RoadEpisodeFrame(index, offset.frames,
                                                  None if offered is None else offered - self.offered_ms,
                                                  offset.service_ms, self.followup_ms,
                                                  outcome, sample.track_id, sample.assignment))
        if outcome not in NO_DETECTION:
            self.first.setdefault("audited_detection", offset)
        if outcome in ("confirmed", "identity_ambiguous"):
            self.first.setdefault("localized_delivery", offset)
        if outcome == "confirmed":
            if sample.track_id is None:
                raise ValueError("Confirmed road observation needs a uniquely attributed track")
            self.first.setdefault("unique_confirmation", offset)
            if self.prior_track_id is not None:
                if self.prior_track_id == sample.track_id:
                    self.first.setdefault("same_id_recovery", offset)
                else:
                    self.wrong_confirmations += 1
        if outcome == "coverage_ambiguous":
            self.uncertain.setdefault("audited_detection", offset)
        if outcome in AMBIGUOUS_LOCATION:
            self.uncertain.setdefault("localized_delivery", offset)
        if outcome in AMBIGUOUS_IDENTITY:
            self.uncertain.setdefault("unique_confirmation", offset)
            self.uncertain.setdefault("same_id_recovery", offset)

    def disposition(self, metric, unit, horizon, reason):
        if metric == "same_id_recovery" and self.prior_track_id is None:
            return "no_prior_id"
        for evidence, status in ((self.first, "hit"), (self.uncertain, "ambiguous")):
            detail = evidence.get(metric)
            offset = None if detail is None else getattr(detail, unit)
            if offset is not None and offset <= horizon + 1e-7:
                return status
        end = self.end - self.start if unit == "frames" else self.followup_ms
        if end + 1e-7 >= horizon:
            return "unmet_with_observed_followup"
        return "right_censored_" + reason

    def detail(self, reason):
        return {
            "sequence": self.sequence, "gt_id": self.identity, "category": self.category, "kind": self.kind,
            "strata": list(self.strata), "supported_category": self.supported,
            "start_frame": self.start, "last_visible_frame": self.end, "prior_track_id": self.prior_track_id,
            "close_reason": reason, "followup_service_ms": self.followup_ms, "first_frame_outcome": self.start_outcome,
            "observation_outcomes": dict(self.outcomes), "wrong_confirmations": self.wrong_confirmations,
            "first_verified": {metric: vars(offset) for metric, offset in self.first.items()},
            "first_ambiguous": {metric: vars(offset) for metric, offset in self.uncertain.items()},
        }


@dataclass
class _Group:
    counts: Counter = field(default_factory=Counter)
    closes: Counter = field(default_factory=Counter)
    starts: Counter = field(default_factory=Counter)
    outcomes: Counter = field(default_factory=Counter)
    horizons: dict = field(default_factory=lambda: defaultdict(Counter))
    supported_informative: Counter = field(default_factory=Counter)

    def add(self, episode, reason, disposition):
        self.counts["episodes"] += 1
        self.counts["supported_episodes"] += episode.supported
        self.counts["prior_unique_id_episodes"] += episode.prior_track_id is not None
        self.counts["wrong_confirmations"] += episode.wrong_confirmations
        self.closes[reason] += 1
        self.starts[episode.start_outcome] += 1
        self.outcomes.update(episode.outcomes)
        for key, status in disposition.items():
            self.horizons[key][status] += 1
            if episode.supported and status in ("hit", "unmet_with_observed_followup"):
                self.supported_informative[key] += 1

    def report(self):
        results, informative = {}, {}
        for (unit, horizon, metric), counts in self.horizons.items():
            results.setdefault(unit, {}).setdefault(str(horizon), {})[metric] = dict(counts)
            informative.setdefault(unit, {}).setdefault(str(horizon), {})[metric] = self.supported_informative[
                (unit, horizon, metric)
            ]
        return {**self.counts, "close_reasons": dict(self.closes), "first_frame_outcomes": dict(self.starts),
                "observation_outcomes": dict(self.outcomes), "within_horizon": results,
                "supported_informative_within_horizon": informative}


class _EpisodeLedger:
    def __init__(self, sequences, period, deadline, frames, service, *, include_episodes, episode_sink=None):
        self.sequences = set(sequences)
        self.period, self.deadline = period, deadline
        self.frame_horizons, self.service_horizons = frames, service if deadline is not None else ()
        self.include_episodes = include_episodes
        self.episode_sink = episode_sink
        self.current = None
        self.ordinal = 0
        self.last_finished = None
        self.received = Counter()
        self.excluded = Counter()
        self.active = {}
        self.cohorts = defaultdict(_Group)
        self.by_sequence = defaultdict(lambda: defaultdict(_Group))
        self.population = sha256()
        self.details = []

    def _timing(self, replay):
        if self.period is None:
            if replay:
                raise ValueError("Unpaced episode stream contains replay clock records")
            return None, None
        status, offered, finished = (replay.get(key) for key in ("status", "scheduled_ms", "finished_ms"))
        if not _number(offered) or not isclose(offered, self.ordinal * self.period, rel_tol=0., abs_tol=1e-5):
            raise ValueError("Road episode stream violates its offered cadence")
        if status == "dropped":
            if finished is not None:
                raise ValueError("Dropped frame cannot have a completion timestamp")
        elif status not in ("timely", "late") or not _number(finished) or finished < offered:
            raise ValueError("Recorded paced frame needs a valid completion clock")
        elif (not isclose(finished - offered, self.deadline, rel_tol=0., abs_tol=1e-7)
              and (finished - offered <= self.deadline) != (status == "timely")):
            raise ValueError("Recorded road timing contradicts the frame deadline")
        if finished is not None:
            if self.last_finished is not None and finished < self.last_finished:
                raise ValueError("Road episode frame completion times may not move backwards")
            self.last_finished = finished
        return offered, finished

    def _close(self, identity, reason):
        episode = self.active.pop(identity)
        horizons = {"frames": self.frame_horizons, "service_ms": self.service_horizons}
        metrics = METRICS if episode.kind in REAPPEARANCE else METRICS[:-1]
        dispositions = {(unit, horizon, metric): episode.disposition(metric, unit, horizon, reason)
                        for unit, values in horizons.items() for horizon in values for metric in metrics}
        for stratum in episode.strata:
            key = episode.kind, stratum
            self.cohorts[key].add(episode, reason, dispositions)
            self.by_sequence[episode.sequence][key].add(episode, reason, dispositions)
        evidence = [episode.sequence, episode.identity, episode.category, episode.kind, episode.start, episode.end,
                    reason, sorted(episode.strata), episode.supported]
        self.population.update((json_line(evidence) + "\n").encode("utf-8"))
        if self.include_episodes:
            self.details.append(episode.detail(reason))
        if self.episode_sink is not None:
            self.episode_sink(episode.detail(reason), tuple(episode.timeline), period=self.period, deadline=self.deadline)

    def finish(self):
        for identity in sorted(self.active):
            self._close(identity, "sequence_end")

    def record_frame(self, frame, replay, annotations_known, samples):
        sequence, index, time = frame["sequence"], frame["index"], frame.get("time_seconds")
        if (sequence not in self.sequences or type(index) is not int or index != self.received[sequence]
                or not _number(time) or not isclose(time, index / 5, rel_tol=0., abs_tol=1e-7)):
            raise ValueError("Road episode analysis requires complete native frame order")
        if sequence != self.current:
            if self.received[sequence]:
                raise ValueError("Road episode sequences may not interleave")
            self.finish()
            self.current = sequence
        offered, finished = self._timing(replay)
        self.received[sequence] += 1
        self.ordinal += 1
        visible = {value.identity for value in samples}
        for identity in sorted(self.active.keys() - visible):
            self._close(identity, "visibility_ended" if annotations_known else "annotation_unknown")
        for sample in samples:
            if sample.kind in START_CENSORING:
                self.excluded[sample.kind] += 1
            elif sample.kind in COHORTS:
                self.active[sample.identity] = _Episode(
                    sequence, sample.identity, sample.category, sample.kind, sample.strata, sample.supported,
                    sample.prior_track_id, index, offered, timeline=[] if self.episode_sink is not None else None,
                )
            if sample.identity in self.active:
                self.active[sample.identity].record(sample, index, offered, finished, self.deadline)


def _nested(groups):
    result = {}
    for (kind, stratum), value in sorted(groups.items()):
        result.setdefault(kind, {})[stratum] = value.report()
    return result


def road_episode_reports(tracks, ground_truth, *, frame_horizons=FRAME_HORIZONS,
                         service_horizons_ms=SERVICE_HORIZONS_MS, include_episodes=False, episode_sink=None):
    """Collect both frame and service reports in a single annotation and attribution pass."""
    tracks = Path(tracks)
    frame_horizons = _horizons(frame_horizons, first=0, label="Frame horizons")
    service_horizons_ms = _horizons(service_horizons_ms, first=1, label="Service horizons")
    with tracks.open(encoding="utf-8") as handle:
        header = json.loads(next(handle, "{}"))
    if header.get("type") != "tracks" or header.get("version") != 1 or not isinstance(header.get("manifest"), dict):
        raise ValueError("Road episode analysis expects an audited DriveSense tracks stream")
    mode, sequences, supported, period, deadline = _contract(header["manifest"])
    ledger = _EpisodeLedger(sequences, period, deadline, frame_horizons, service_horizons_ms,
                            include_episodes=include_episodes, episode_sink=episode_sink)
    road = evaluate_road_files(tracks, ground_truth, supported_classes=supported, include_events=False,
                               frame_sink=ledger.record_frame)
    if (road["gt_missing_frames"] or dict(ledger.received) != road["annotation_frames_by_sequence"]
            or set(ledger.received) != ledger.sequences):
        raise ValueError("Road episode analysis requires the complete annotated sequence workloads")
    ledger.finish()
    result = {
        "protocol": EPISODE_PROTOCOL, "road_audit_protocol": road["protocol"],
        **synthetic_evidence(header["manifest"]),
        "base_attribution_protocol": road["base_attribution_protocol"], "measurement_mode": mode,
        "evaluation_scope": road["evaluation_scope"], "tracks_sha256": road["tracks_sha256"],
        "labels_sha256": road["labels_sha256"], "annotation_population_sha256": road["annotation_population_sha256"],
        "cohort_population_sha256": ledger.population.hexdigest(), "stratum_contract": road["stratum_contract"],
        "annotation_frames_by_sequence": road["annotation_frames_by_sequence"], "accounting": road["accounting"],
        "gt_unlabeled_frames": road["gt_unlabeled_frames"], "excluded_starts": dict(ledger.excluded),
        "frame_horizons": list(ledger.frame_horizons), "service_horizons_ms": list(ledger.service_horizons),
        "deadline_ms": deadline, "cohorts": _nested(ledger.cohorts),
        "by_sequence": {seq: _nested(ledger.by_sequence.get(seq, {})) for seq in sorted(sequences)},
    }
    if include_episodes:
        result["episodes"] = ledger.details
    return result, road


def evaluate_road_episodes(tracks, ground_truth, output=None, *, frame_horizons=FRAME_HORIZONS,
                           service_horizons_ms=SERVICE_HORIZONS_MS, include_episodes=False):
    """Use the shared road audit to collect comparable GT service episodes."""
    result, _ = road_episode_reports(tracks, ground_truth, frame_horizons=frame_horizons,
                                     service_horizons_ms=service_horizons_ms, include_episodes=include_episodes)
    if output is not None:
        write_json(Path(output), result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("tracks", "ground-truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--frame-horizon", type=int, action="append")
    parser.add_argument("--service-horizon-ms", type=int, action="append")
    parser.add_argument("--include-episodes", action="store_true", help="Include per-episode provenance and first verified delays")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        report = evaluate_road_episodes(
            args.tracks, args.ground_truth, args.output, frame_horizons=args.frame_horizon or FRAME_HORIZONS,
            service_horizons_ms=args.service_horizon_ms or SERVICE_HORIZONS_MS, include_episodes=args.include_episodes,
        )
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json_line({"output": str(args.output), "protocol": EPISODE_PROTOCOL,
                     "planned": report["accounting"]["planned"], "excluded_starts": report["excluded_starts"]}))


if __name__ == "__main__":
    main()
