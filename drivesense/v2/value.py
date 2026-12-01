"""Counterfactual identity value and deadline-aware selection of appearance crops."""

from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from math import ceil, isfinite
from numbers import Real
from random import Random
from typing import TypeVar

import numpy as np

from .crop_factorized import search_linear_crops
from .crop_search import CropSearchEvidence, search_crops


COUNTERFACTUAL_PROTOCOL = "drivesense-v2-crop-counterfactual-v1"
MINING_PROTOCOL = "drivesense-v2-crop-value-mining-v1"
VALUE_PROTOCOL = "drivesense-v2-crop-value-v1"
COST_PROTOCOL = "drivesense-v2-crop-cost-v1"
ENCODER_COST_SCOPE = "encoder_pipeline_only"
ROAD_PRIORITIES = ("reobservation_candidate", "new_or_uninitialized", "ambiguous_identity")
CROP_LIMIT_STATUSES = frozenset({"budget", "hard_limit", "cost_or_deadline_limit", "deadline_exhausted",
                                 "deadline_after_planning"})
VALUE_FEATURES = (
    "ambiguity", "motion_uncertainty", "history_age", "history_quality", "misses",
    "overlap", "confidence", "protected", "component_size", "component_selected",
    "selected", "component_selected_ambiguity", "remaining_ms", "deadline_present",
)


def _check_real(value, name, *, minimum=0.0, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f"Invalid {name}")


def _check_integer(value, name, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}")


def _check_signature(value):
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)):
        raise ValueError("Expected a lowercase SHA-256 contract")


@dataclass(frozen=True)
class CropCandidate:
    index: int
    component: int
    ambiguity: float = 0.0
    motion_uncertainty: float = 0.0
    history_age: float = 0.0
    history_quality: float = 0.0
    misses: int = 0
    overlap: float = 0.0
    confidence: float = 0.0
    protected: bool = False
    road_priority: str | None = None
    road_wait_denials: int = 0
    road_wait_since_frame: int | None = None

    def __post_init__(self):
        for name in ("index", "component", "misses"):
            _check_integer(getattr(self, name), name)
        for name in ("ambiguity", "history_quality", "overlap", "confidence"):
            _check_real(getattr(self, name), name, maximum=1.0)
        for name in ("motion_uncertainty", "history_age"):
            _check_real(getattr(self, name), name)
        if type(self.protected) is not bool:
            raise ValueError("Invalid protected flag")
        if self.road_priority is not None and self.road_priority not in ROAD_PRIORITIES:
            raise ValueError("Unknown road crop priority")
        _check_integer(self.road_wait_denials, "previous road crop denials")
        if (self.road_wait_denials > 16 or bool(self.road_wait_denials) != (self.road_wait_since_frame is not None)
                or self.road_wait_denials and self.road_priority is None):
            raise ValueError("Road crop waiting evidence needs a bounded count, start frame and priority")
        if self.road_wait_since_frame is not None:
            _check_integer(self.road_wait_since_frame, "first road crop denial frame")


def _candidate_map(candidates):
    by_index = {candidate.index: candidate for candidate in candidates}
    if len(by_index) != len(candidates):
        raise ValueError("Duplicate crop candidate index")
    return by_index


def _selection(indices, candidates):
    unique = set(indices)
    for index in indices:
        _check_integer(index, "crop index")
    if len(unique) != len(indices) or not unique <= candidates.keys():
        raise ValueError("Crop actions must be unique indices from the causal candidate set")
    return tuple(sorted(unique))


def _features(candidate, component_size, component_selected, selected, remaining_ms):
    return (
        candidate.ambiguity, candidate.motion_uncertainty, candidate.history_age, candidate.history_quality,
        candidate.misses, candidate.overlap, candidate.confidence, float(candidate.protected), component_size,
        component_selected, selected, component_selected * candidate.ambiguity,
        max(0.0, remaining_ms) if remaining_ms is not None else 0.0, float(remaining_ms is not None),
    )


@dataclass(frozen=True)
class IdentityTruth:
    """Independent offline labels for detections and predecessor track identities.

    Missing labels and None represent unknown or censored identities.
    """

    detections: Mapping[int, Hashable | None]
    tracks: Mapping[int, Hashable | None]

    def loss(self, matches: Mapping[int, int]) -> tuple[int, int]:
        predecessors = {identity for identity in self.tracks.values() if identity is not None}
        opportunities = {
            index: identity for index, identity in self.detections.items()
            if identity is not None and identity in predecessors
        }
        incorrect = sum(self.tracks.get(matches.get(index)) != identity for index, identity in opportunities.items())
        return incorrect, len(opportunities)


@dataclass(frozen=True)
class BranchOutcome:
    """Past-state assignment results with optional subsequent-frame assignments."""

    applied: tuple[int, ...]
    matches: Mapping[int, int]
    future_matches: tuple[Mapping[int, int], ...] = ()


@dataclass(frozen=True)
class CounterfactualSample:
    sequence: str
    frame_index: int
    snapshot: str
    detector_input: str
    candidate: int
    candidates: tuple[CropCandidate, ...]
    selected: tuple[int, ...]
    remaining_ms: float | None
    baseline_loss: int
    augmented_loss: int
    opportunities: int
    future_delta: int | None = None
    future_opportunities: int = 0

    def __post_init__(self):
        if not isinstance(self.sequence, str) or not self.sequence:
            raise ValueError("Counterfactual sample needs a sequence")
        _check_signature(self.snapshot)
        _check_signature(self.detector_input)
        for name in ("frame_index", "candidate", "baseline_loss", "augmented_loss", "opportunities",
                     "future_opportunities"):
            _check_integer(getattr(self, name), name)
        if self.remaining_ms is not None:
            _check_real(self.remaining_ms, "remaining budget", minimum=None)
        by_index = _candidate_map(self.candidates)
        _selection(self.selected, by_index)
        if self.candidate not in by_index or self.candidate in self.selected:
            raise ValueError("The added crop must be an unselected candidate")
        if max(self.baseline_loss, self.augmented_loss) > self.opportunities:
            raise ValueError("Identity loss exceeds the trusted denominator")
        if (self.future_delta is None and self.future_opportunities
                or self.future_delta is not None and (
                    type(self.future_delta) is not int or abs(self.future_delta) > self.future_opportunities
                )):
            raise ValueError("Invalid future identity loss and denominator")

    @property
    def delta(self):
        return self.baseline_loss - self.augmented_loss

    def feature_row(self):
        by_index = _candidate_map(self.candidates)
        candidate = by_index[self.candidate]
        size = sum(other.component == candidate.component for other in self.candidates)
        selected = sum(by_index[index].component == candidate.component for index in self.selected)
        return _features(candidate, size, selected, len(self.selected), self.remaining_ms)

    def to_dict(self):
        return {"protocol": COUNTERFACTUAL_PROTOCOL, **asdict(self)}

    @classmethod
    def from_dict(cls, record):
        if record.get("protocol") != COUNTERFACTUAL_PROTOCOL:
            raise ValueError("Unsupported crop counterfactual protocol")
        fields = dict(record)
        fields.pop("protocol")
        fields["candidates"] = tuple(CropCandidate(**candidate) for candidate in fields["candidates"])
        fields["selected"] = tuple(fields["selected"])
        return cls(**fields)


State = TypeVar("State")
Detection = TypeVar("Detection")


def counterfactual_label(
    *, sequence: str, frame_index: int, snapshot: str, detector_input: str,
    detections: Sequence[Detection], candidates: Sequence[CropCandidate], selected: Sequence[int],
    candidate: int, remaining_ms: float | None, fork_state: Callable[[], State],
    run_branch: Callable[[State, tuple[Detection, ...], tuple[int, ...]], BranchOutcome],
    truth: IdentityTruth, future_truth: Sequence[IdentityTruth] = (),
) -> CounterfactualSample:
    """Fork the same committed state and verify the two applied interventions.

    The callback uses the given state and inputs, and returns actual applied crops.
    Optional rollouts apply an identical predeclared future action protocol.
    Ground truth is visible only to the offline scorer after the branches run.
    """
    pool = tuple(candidates)
    by_index = _candidate_map(pool)
    baseline = _selection(selected, by_index)
    if candidate in baseline:
        raise ValueError("Candidate is already selected")
    augmented = _selection((*baseline, candidate), by_index)
    if augmented[-1] >= len(detections):
        raise ValueError("Crop index outside the frozen detector input")
    unchanged_state = fork_state()
    augmented_state = fork_state()
    if unchanged_state is augmented_state:
        raise ValueError("Counterfactual branches require independent state")
    frozen = tuple(deepcopy(detection) for detection in detections)
    without = deepcopy(run_branch(unchanged_state, deepcopy(frozen), baseline))
    with_crop = deepcopy(run_branch(augmented_state, deepcopy(frozen), augmented))
    if tuple(sorted(without.applied)) != baseline or tuple(sorted(with_crop.applied)) != augmented:
        raise ValueError("Counterfactual branch changed or omitted an intended crop")
    if len(without.future_matches) != len(future_truth) or len(with_crop.future_matches) != len(future_truth):
        raise ValueError("Counterfactual rollout evaluation windows differ")
    start_loss, count = truth.loss(without.matches)
    added_loss, _ = truth.loss(with_crop.matches)
    later_delta = None
    later_count = 0
    if future_truth:
        later_delta = 0
        for reference, old, new in zip(future_truth, without.future_matches, with_crop.future_matches):
            old_loss, denominator = reference.loss(old)
            new_loss, _ = reference.loss(new)
            later_delta += old_loss - new_loss
            later_count += denominator
    return CounterfactualSample(
        sequence, frame_index, snapshot, detector_input, candidate, pool, baseline, remaining_ms,
        start_loss, added_loss, count, later_delta, later_count,
    )


def value_fit_rows(records, *, complete_rollouts_only):
    return [record for record in records if record.opportunities and (
        not complete_rollouts_only or record.future_delta is not None and record.future_opportunities
    )]


def value_label(record, future_weight):
    """Use signed immediate gain, adding a normalized future term only when requested."""
    if not future_weight:
        return float(record.delta)
    if record.future_delta is None or not record.future_opportunities:
        raise ValueError("Rollout value has no witnessed future observations")
    return record.delta + future_weight * record.future_delta / record.future_opportunities


@dataclass(frozen=True)
class CropValueModel:
    """Standardized ridge regression fitted to signed appearance interventions."""

    signature: str
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    samples: int
    provenance: dict | None = None

    def __post_init__(self):
        _check_signature(self.signature)
        _check_integer(self.samples, "fitted sample count", minimum=1)
        if any(len(values) != len(VALUE_FEATURES)
               for values in (self.centers, self.scales, self.coefficients)):
            raise ValueError("Crop value model feature dimensions changed")
        for name in ("centers", "scales", "coefficients"):
            for value in getattr(self, name):
                _check_real(value, name, minimum=None)
        if min(self.scales) <= 0:
            raise ValueError("Crop value scales must be positive")
        _check_real(self.intercept, "crop value intercept", minimum=None)
        if self.provenance is not None:
            self._check_provenance()

    def _check_provenance(self):
        source = self.provenance
        if (not isinstance(source, dict) or source.get("role") != "train"
                or source.get("mining_protocol") != MINING_PROTOCOL):
            raise ValueError("Crop value checkpoint needs authenticated training-role evidence")
        for key in ("dataset_sha256", "split_policy_sha256", "detection_cache_sha256"):
            _check_signature(source.get(key))
        sequences = source.get("training_sequences")
        if (not isinstance(sequences, list) or not sequences
                or not all(isinstance(sequence, str) and sequence for sequence in sequences)
                or sequences != sorted(set(sequences))):
            raise ValueError("Crop value checkpoint training sequences must be canonical")
        target = source.get("value_target", "immediate")
        if target not in ("immediate", "rollout"):
            raise ValueError("Unknown crop value training target")
        if target == "rollout":
            _check_real(source.get("future_weight"), "rollout identity weight", minimum=0., maximum=5.)
            if (source["future_weight"] <= 0 or type(source.get("rollout_frames")) is not int
                    or not 1 <= source["rollout_frames"] <= 5
                    or source.get("training_rows_basis") != "complete_witnessed_rollouts"):
                raise ValueError("Invalid bounded-horizon crop value supervision")

    @classmethod
    def fit(cls, records: Sequence[CounterfactualSample], signature: str, *, ridge: float = 1.0,
            future_weight: float = 0., complete_rollouts_only: bool = False):
        _check_real(ridge, "ridge")
        if ridge == 0:
            raise ValueError("Ridge regularization must be positive")
        _check_real(future_weight, "rollout identity weight", maximum=5.)
        eligible = value_fit_rows(records, complete_rollouts_only=complete_rollouts_only or bool(future_weight))
        if not eligible:
            raise ValueError("No trustworthy identity outcomes for the selected crop value target")
        keys = {(row.sequence, row.frame_index, row.snapshot, row.detector_input, tuple(sorted(row.selected)), row.candidate)
                for row in eligible}
        if len(keys) != len(eligible):
            raise ValueError("Duplicate crop interventions would change training weights")
        rows = np.asarray([record.feature_row() for record in eligible], dtype=np.float64)
        targets = np.asarray([value_label(record, future_weight) for record in eligible], dtype=np.float64)
        centers = rows.mean(axis=0)
        scales = rows.std(axis=0)
        scales[scales < 1e-12] = 1.0
        normalized = (rows - centers) / scales
        intercept = float(targets.mean())
        coefficient = np.linalg.solve(
            normalized.T @ normalized + ridge * np.eye(len(VALUE_FEATURES)),
            normalized.T @ (targets - intercept),
        )
        return cls(signature, tuple(centers), tuple(scales), tuple(coefficient), intercept, len(eligible))

    def predict(self, features):
        values = np.asarray(features, dtype=np.float64)
        if values.shape != (len(VALUE_FEATURES),) or not np.all(np.isfinite(values)):
            raise ValueError("Invalid crop value features")
        return float(((values - self.centers) / self.scales) @ self.coefficients + self.intercept)

    def count_slopes(self):
        """Effective weights on local count, local count times ambiguity and total count."""
        names = ("component_selected", "component_selected_ambiguity", "selected")
        columns = (VALUE_FEATURES.index(name) for name in names)
        return tuple(float(self.coefficients[index]) / float(self.scales[index]) for index in columns)

    def to_dict(self):
        return {"protocol": VALUE_PROTOCOL, "features": list(VALUE_FEATURES), **asdict(self)}

    @classmethod
    def from_dict(cls, record):
        if record.get("protocol") != VALUE_PROTOCOL or record.get("features") != list(VALUE_FEATURES):
            raise ValueError("Unsupported crop value model protocol or feature order")
        fields = dict(record)
        fields.pop("protocol")
        fields.pop("features")
        for key in ("centers", "scales", "coefficients"):
            fields[key] = tuple(fields[key])
        return cls(**fields)


@dataclass(frozen=True)
class CostMeasurement:
    crops: int
    preprocess_ms: float
    transfer_ms: float
    forward_ms: float
    scheduler_ms: float
    queue_ms: float
    output_ms: float

    def __post_init__(self):
        _check_integer(self.crops, "measured crop count", minimum=1)
        for field in ("preprocess_ms", "transfer_ms", "forward_ms", "scheduler_ms", "queue_ms", "output_ms"):
            _check_real(getattr(self, field), field)

    @property
    def total_ms(self):
        return (self.preprocess_ms + self.transfer_ms + self.forward_ms + self.scheduler_ms
                + self.queue_ms + self.output_ms)


@dataclass(frozen=True)
class CostProfile:
    """Empirical per-frame appearance-action envelope for one device/configuration."""

    signature: str
    kind: str
    p95_ms: tuple[tuple[int, float], ...]
    sample_counts: tuple[tuple[int, int], ...]
    scope: str = "declared_full_action"
    capture_sha256: str | None = None

    def __post_init__(self):
        _check_signature(self.signature)
        if self.kind not in ("synthetic", "measured"):
            raise ValueError("Crop cost requires synthetic or measured provenance")
        if self.scope not in ("declared_full_action", ENCODER_COST_SCOPE):
            raise ValueError("Unknown crop measurement scope")
        if self.scope == ENCODER_COST_SCOPE and self.kind != "measured":
            raise ValueError("An encoder capture requires measured input")
        if self.scope == ENCODER_COST_SCOPE or self.capture_sha256 is not None:
            _check_signature(self.capture_sha256)
        counts = tuple(size for size, _ in self.p95_ms)
        if not counts or tuple(sorted(set(counts))) != counts:
            raise ValueError("Crop cost knots must be distinct and increasing")
        if tuple(size for size, _ in self.sample_counts) != counts:
            raise ValueError("Crop cost calibration sample counts must match the knots")
        previous = 0.0
        for size, elapsed in self.p95_ms:
            _check_integer(size, "cost crop count", minimum=1)
            _check_real(elapsed, "cost upper envelope", minimum=previous)
            previous = elapsed
        minimum = 20 if self.kind == "measured" else 1
        for _, count in self.sample_counts:
            _check_integer(count, "cost calibration count", minimum=minimum)

    @classmethod
    def calibrate(cls, measurements: Sequence[CostMeasurement], signature: str, *,
                  kind: str, minimum_samples: int | None = None, scope="declared_full_action", capture_sha256=None):
        if kind not in ("synthetic", "measured"):
            raise ValueError("Crop cost requires synthetic or measured provenance")
        floor = 20 if kind == "measured" else 1
        threshold = floor if minimum_samples is None else minimum_samples
        _check_integer(threshold, "minimum calibration count", minimum=floor)
        grouped = {}
        for measurement in measurements:
            grouped.setdefault(measurement.crops, []).append(measurement.total_ms)
        knots = []
        counts = []
        previous = 0.0
        for size, times in sorted(grouped.items()):
            if len(times) < threshold:
                continue
            rank = ceil(0.95 * len(times)) - 1
            previous = max(previous, sorted(times)[rank])
            knots.append((size, previous))
            counts.append((size, len(times)))
        return cls(signature, kind, tuple(knots), tuple(counts), scope=scope, capture_sha256=capture_sha256)

    def estimate(self, crops):
        _check_integer(crops, "requested crop count")
        if not crops:
            return 0.0
        for limit, elapsed in self.p95_ms:
            if crops <= limit:
                return elapsed
        return None

    def to_dict(self):
        return {"protocol": COST_PROTOCOL, **asdict(self)}

    @classmethod
    def from_dict(cls, record):
        if record.get("protocol") != COST_PROTOCOL:
            raise ValueError("Unsupported crop batch cost protocol")
        fields = dict(record)
        fields.pop("protocol")
        for key in ("p95_ms", "sample_counts"):
            fields[key] = tuple(tuple(value) for value in fields[key])
        return cls(**fields)


@dataclass(frozen=True)
class CropStep:
    index: int
    status: str
    value: float | None = None
    estimated_ms: float | None = None
    road_priority: str | None = None


@dataclass(frozen=True)
class CropDecision:
    requested: tuple[int, ...]
    reason: str
    estimated_ms: float | None
    trace: tuple[CropStep, ...]
    dispatch_remaining_ms: float | None = None
    search: CropSearchEvidence | None = None
    road_wait_promotions: tuple[int, ...] = ()


def plan_crops(
    candidates: Sequence[CropCandidate], *, policy: str, hard_limit: int | None,
    remaining_ms: float | None, fallback: Sequence[int] | Callable[[int], Sequence[int]], model: CropValueModel | None = None,
    cost: CostProfile | None = None, seed: int = 0, reserve_ms: float = 0.0,
    expected_model_signature: str | None = None, expected_cost_signature: str | None = None,
    allow_synthetic: bool = False, random_count: int | None = None,
    vru_reserve: int = 0, dispatch_clock: Callable[[], float] | None = None,
    search_clock: Callable[[], float] | None = None,
    optimizer: str = "greedy", beam_width: int = 8, expansion_limit: int = 4096,
) -> CropDecision:
    """Recalculate crop value after selections, optionally searching the optional suffix.

    Remaining time is measured before crop extraction. Reserve is an additional
    caller allowance beyond costs represented in the supplied profile.
    A replay can declare a planning-time search clock and a separate dispatch cutoff.
    """
    if policy not in ("value", "random"):
        raise ValueError("Unknown experimental crop policy")
    if optimizer not in ("greedy", "beam", "factorized") or optimizer != "greedy" and policy != "value":
        raise ValueError("Crop optimization requires the value policy")
    by_index = _candidate_map(candidates)
    if random_count is not None:
        _check_integer(random_count, "reference random count")
        if policy != "random":
            raise ValueError("Reference crop count belongs only to random control")
    if hard_limit is not None:
        _check_integer(hard_limit, "crop hard limit")
    _check_integer(vru_reserve, "road crop reservation")
    if remaining_ms is not None:
        _check_real(remaining_ms, "remaining budget", minimum=None)
    _check_real(reserve_ms, "reserve")
    maximum = min(len(candidates), hard_limit) if hard_limit is not None else len(candidates)
    if remaining_ms is not None and remaining_ms <= reserve_ms:
        return CropDecision((), "deadline_exhausted", 0.0,
                            tuple(CropStep(index, "deadline_exhausted", road_priority=by_index[index].road_priority)
                                  for index in sorted(by_index)), remaining_ms)

    reason = None
    cost_compatible = (cost is not None and cost.signature == expected_cost_signature
                       and (cost.kind == "measured" or allow_synthetic))
    if not cost_compatible:
        reason = "fallback_unverified_cost"
    elif policy == "value" and (model is None or model.signature != expected_model_signature):
        reason = "fallback_unverified_value"
    elif optimizer == "factorized" and type(model) is not CropValueModel:
        reason = "fallback_incompatible_value_form"
    def capacity(time_left):
        if time_left is not None and time_left <= reserve_ms:
            return 0
        if not cost_compatible:
            return maximum
        feasible = (count for count, elapsed in cost.p95_ms
                    if time_left is None or elapsed + reserve_ms <= time_left)
        return min(maximum, max(feasible, default=0))

    permitted = capacity(remaining_ms)

    def road_tier(index):
        return ROAD_PRIORITIES.index(by_index[index].road_priority)

    def wait_rank(index):
        item = by_index[index]
        return -item.road_wait_denials, item.road_wait_since_frame or 0

    def fallback_requests(cap):
        requests = fallback(cap) if callable(fallback) else fallback[:cap]
        if len(requests) > cap:
            raise ValueError("Heuristic fallback exceeded the permitted crop budget")
        return _selection(requests, by_index)

    def finish(selected, trace, chosen_reason, *, search=None, rebuild=None, mandatory=0, promotions=()):
        final_ms = dispatch_clock() if dispatch_clock is not None else remaining_ms
        if final_ms is not None:
            _check_real(final_ms, "dispatch budget", minimum=None)
            if remaining_ms is not None:
                final_ms = min(final_ms, remaining_ms)
        final_cap = capacity(final_ms)
        if len(selected) > final_cap:
            before = set(selected)
            if rebuild is not None and final_cap >= mandatory:
                selected, trace, search = rebuild(final_cap)
            else:
                selected = fallback_requests(final_cap) if chosen_reason.startswith("fallback_") else selected[:final_cap]
                if search is not None:
                    search = replace(search, expected_suffix_value=0.)
            after = set(selected)
            revoked, added = before - after, after - before
            trace = tuple(replace(step, status="deadline_after_planning", estimated_ms=None)
                          if step.index in revoked else replace(step, status="heuristic")
                          if step.index in added and rebuild is None else step for step in trace)
            if not selected:
                chosen_reason = "deadline_after_planning"
        return CropDecision(tuple(sorted(selected)), chosen_reason,
                            cost.estimate(len(selected)) if cost_compatible else None, tuple(trace), final_ms, search,
                            tuple(index for index in promotions if index in selected))

    if reason:
        requested = fallback_requests(permitted)
        trace = tuple(CropStep(index, "heuristic" if index in requested else reason, road_priority=by_index[index].road_priority)
                      for index in sorted(by_index))
        return finish(requested, trace, reason)

    if policy == "random":
        choices = sorted(by_index)
        Random(seed).shuffle(choices)
        # Preserve the same explicit protected-class allocation when comparing policies.
        choices.sort(key=lambda index: not by_index[index].protected)
        count = min(random_count, permitted) if random_count is not None else permitted
        road = [index for index in choices if by_index[index].road_priority]
        reserve_count = min(count, vru_reserve)
        reserve = sorted(road, key=lambda index: (road_tier(index), *wait_rank(index)))[:reserve_count]
        promotions = ()
        if any(by_index[index].road_wait_denials for index in road):
            ordinary_position = {index: slot for slot, index in enumerate(sorted(road, key=road_tier))}
            promotions = tuple(index for slot, index in enumerate(reserve)
                               if by_index[index].road_wait_denials and ordinary_position[index] > slot)
        reserved = set(reserve)
        requested = (*reserve, *(index for index in choices if index not in reserved))[:count]
        trace = tuple(CropStep(index, "road_reserved" if index in reserved else "random" if index in requested
                               else "budget", road_priority=by_index[index].road_priority) for index in sorted(by_index))
        return finish(requested, trace, "random", promotions=promotions)

    component_sizes = Counter(candidate.component for candidate in candidates)
    component_selected = Counter()
    remaining = dict(by_index)
    selected = []
    trace = []
    promotions = []
    reserved_total = 0
    budget_status = "hard_limit" if permitted == maximum else "cost_or_deadline_limit"

    def predict(item, component_count, total_count):
        return model.predict(_features(item, component_sizes[item.component], component_count, total_count, remaining_ms))

    def search_suffix():
        prefix = tuple(selected)
        original_trace = tuple(trace)
        availability = None
        probe_clock = search_clock if search_clock is not None else dispatch_clock
        if probe_clock is not None:
            availability = lambda: capacity(probe_clock()) > len(prefix)
        suffix_limit = permitted - len(prefix)
        if optimizer == "factorized":
            group, interaction, global_slope = model.count_slopes()

            def terms(item):
                return predict(item, 0, 0), group + interaction * item.ambiguity

            result = search_linear_crops(remaining.values(), component_selected, suffix_limit, terms, global_slope,
                                         expansion_limit=expansion_limit, has_time=availability)
            chosen_status = "factorized_value"
        else:
            result = search_crops(remaining.values(), component_selected, suffix_limit, predict,
                                  width=beam_width, expansion_limit=expansion_limit, has_time=availability)
            chosen_status = "searched_value"
        if not result.by_depth:
            return None, result.evidence

        def rebuild(capacity):
            path = result.best_within(capacity - len(prefix))
            chosen = (*prefix, *path.indices)
            steps = tuple(
                CropStep(index, chosen_status, value, cost.estimate(position), remaining[index].road_priority)
                for position, (index, value) in enumerate(zip(path.indices, path.marginals, strict=True), len(prefix) + 1)
            )
            admitted = set(path.indices)
            status = budget_status if len(chosen) == permitted else "search_not_selected"
            skipped = tuple(CropStep(index, status, road_priority=item.road_priority)
                            for index, item in sorted(remaining.items()) if index not in admitted)
            return chosen, (*original_trace, *steps, *skipped), replace(result.evidence, expected_suffix_value=path.total)

        return rebuild, result.evidence

    while remaining and len(selected) < permitted:
        road = [index for index, item in remaining.items() if item.road_priority] if reserved_total < vru_reserve else []
        search_failure = None
        if optimizer != "greedy" and not road and not any(item.protected for item in remaining.values()):
            rebuild, search_failure = search_suffix()
            if rebuild is not None:
                chosen, steps, search = rebuild(permitted)
                return finish(chosen, steps, "value", search=search, rebuild=rebuild, mandatory=len(selected), promotions=promotions)
        predictions = {index: predict(item, component_selected[item.component], len(selected))
                       for index, item in remaining.items()} if search_failure is None else {}
        if search_failure is not None or any(not isfinite(value) for value in predictions.values()):
            requested = fallback_requests(permitted)
            trace = tuple(CropStep(index, "heuristic" if index in requested else "fallback_nonfinite_value",
                                   road_priority=by_index[index].road_priority)
                          for index in sorted(by_index))
            return finish(requested, trace, "fallback_nonfinite_value", search=search_failure)
        if road:
            best = min(road, key=lambda index: (road_tier(index), *wait_rank(index), -predictions[index], index))
            if by_index[best].road_wait_denials:
                ordinary = min(road, key=lambda index: (road_tier(index), -predictions[index], index))
                if best != ordinary:
                    promotions.append(best)
            reserved_total += 1
        else:
            best = min(remaining, key=lambda index: (not remaining[index].protected, -predictions[index], index))
        candidate = remaining[best]
        benefit = predictions[best]
        if benefit <= 0 and not candidate.protected and not road:
            trace.extend(CropStep(index, "nonpositive_value", predictions[index], road_priority=remaining[index].road_priority)
                         for index in sorted(remaining))
            remaining.clear()
            break
        selected.append(best)
        component_selected[candidate.component] += 1
        del remaining[best]
        status = "road_reserved" if road else "protected" if candidate.protected else "positive_value"
        trace.append(CropStep(best, status, benefit, cost.estimate(len(selected)), candidate.road_priority))
    trace.extend(CropStep(index, budget_status, road_priority=remaining[index].road_priority) for index in sorted(remaining))
    return finish(selected, trace, "value", promotions=promotions)
