"""Audit sequence-level identity effects from a registered road wait replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from functools import partial
from hashlib import sha256
from html import escape
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import atomic_file, json_line, write_json
from ..datasets.partitions import validate_policy
from ..learning.contract import sha256_string
from .evidence import CropReplayBudget
from .road_wait_cases import MAX_CASES_PER_GROUP, CaseSelector, identity_state
from .road_wait_context import annotation_population, valid_annotation_stratum
from .road_wait_intervention import POLICIES
from .road_wait_witness import (
    CONTROL_FIELDS, REPLAY_HASH_FIELDS, REPLAY_THRESHOLD_FIELDS, SYNTHETIC, finite_number, json_object,
    validate_scope, verify_witness, whole_number,
)
from .value import MINING_PROTOCOL
from .value_mining import MAX_ROLLOUT_FRAMES


PLAN_PROTOCOL = "drivesense-road-wait-effect-plan-v1"
EFFECT_PROTOCOL = "drivesense-road-wait-sequence-effect-v1"
CASEBOOK_PROTOCOL = "drivesense-road-wait-casebook-v1"
COHORTS = ("all", "prior_tracker_gap", "redetected_after_shared_input_gap", "adjacent_trusted_input")
ARTIFACT_FIELDS = (*REPLAY_HASH_FIELDS, "appearance_sha256", "checkpoint_sha256", "cost_profile_sha256")
ORIGIN_STATUSES = ("no_effective_intervention", "native_gap", "sequence_tail", "unequal_crop_history",
                   "no_trusted_pair_in_stratum", "contributing")
ANNOTATION_FRAME_COUNTS = ("known_frames", "unknown_frames", "unknown_attribute_frames")
ANNOTATION_COUNTS = (*ANNOTATION_FRAME_COUNTS, "visible_gt_object_frames", "trusted_detector_gt_object_frames")
ANNOTATION_POPULATIONS = {
    "observed_common": (*ANNOTATION_COUNTS, "native_gap_frames", "sequence_tail_frames"),
    "changed_equal_work": (*ANNOTATION_COUNTS, "anchored_endpoint_pairs"),
}
CROP_TRANSITIONS = ("gained_crop", "lost_crop", "unchanged_crop", "no_trusted_origin_link")


@dataclass(frozen=True)
class Endpoint:
    offset: int
    category: str
    cohort: str
    min_pairs: int
    min_sequences: int
    min_discordant: int
    annotation_slice: str | None = None

    @classmethod
    def parse(cls, value, horizon):
        required = cls.__dataclass_fields__.keys() - {"annotation_slice"}
        if not isinstance(value, dict) or not required <= value.keys() <= cls.__dataclass_fields__.keys():
            raise ValueError("Each road wait endpoint requires an offset, category, cohort and support gates")
        endpoint = cls(**value)
        if (not whole_number(endpoint.offset) or endpoint.offset > horizon or endpoint.category not in ("all", *TRACK_CLASSES)
                or endpoint.cohort not in COHORTS or endpoint.offset == 0 and endpoint.cohort in COHORTS[2:]
                or not whole_number(endpoint.min_pairs, 1) or not whole_number(endpoint.min_sequences, 2)
                or not whole_number(endpoint.min_discordant, 1)):
            raise ValueError("Invalid road wait endpoint or support gates for the declared continuation")
        if endpoint.annotation_slice is not None and not valid_annotation_stratum(endpoint.annotation_slice):
            raise ValueError("Invalid road wait annotation slice")
        return endpoint

    def matches(self, item):
        if self.category != "all" and item["class"] != self.category:
            return False
        if self.cohort == "all":
            return True
        if self.cohort == "prior_tracker_gap":
            return item["prior_tracker_gap"]
        return item["previous_shared_input_without_trusted_detection"] == (self.cohort == COHORTS[2])

    def report(self):
        fields = asdict(self)
        if self.annotation_slice is None:
            del fields["annotation_slice"]
        return fields


def read_effect_plan(path, expected_sha256):
    raw = Path(path).read_bytes()
    if not sha256_string(expected_sha256) or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Provide the previously registered road wait effect plan SHA-256")
    plan = json_object(raw)
    if (plan.keys() != {"protocol", "scope", "comparison", "primary", "diagnostics", "bootstrap"}
            or plan["protocol"] != PLAN_PROTOCOL):
        raise ValueError("Unsupported or incomplete road wait effect plan")
    validate_scope(plan["scope"])
    comparison = plan["comparison"]
    required = {*CONTROL_FIELDS, *ARTIFACT_FIELDS, *REPLAY_THRESHOLD_FIELDS,
                "reference_policy", "max_features", "road_context_sha256"}
    if (not isinstance(comparison, dict)
            or not required <= comparison.keys() <= required | {"annotation_context_sha256"}
            or comparison["reference_policy"] not in POLICIES or comparison["optimizer"] != "factorized"
            or (comparison["road_context_sha256"] is not None and not sha256_string(comparison["road_context_sha256"]))
            or ("annotation_context_sha256" in comparison and not sha256_string(comparison["annotation_context_sha256"]))
            or not all(sha256_string(comparison[key]) for key in ARTIFACT_FIELDS)):
        raise ValueError("Register the exact road wait inputs, policies and scheduling controls")
    horizon, cap, reserve = (comparison[key] for key in ("rollout_frames", "max_features", "vru_reserve"))
    gap, outside = comparison["vru_wait_max_gap_seconds"], comparison["reserve_ms"]
    wait_cap, expansion_limit, seed = (comparison[key] for key in ("vru_wait_cap", "expansion_limit", "seed"))
    minimum_iou, identity_margin = (comparison[key] for key in REPLAY_THRESHOLD_FIELDS)
    if (not whole_number(horizon) or horizon > MAX_ROLLOUT_FRAMES or not whole_number(cap, 1) or cap > 32
            or not whole_number(reserve, 1) or reserve > min(cap, 4) or not whole_number(wait_cap, 1) or wait_cap > 16
            or not finite_number(gap) or not 0 < gap <= 2 or not finite_number(outside) or outside < 0
            or not whole_number(expansion_limit, 1) or expansion_limit > 65_536 or not whole_number(seed) or seed >= 2**32
            or not finite_number(minimum_iou) or not finite_number(identity_margin) or not 0 <= identity_margin < minimum_iou <= 1
            or not isinstance(comparison["budgets"], list) or not comparison["budgets"]):
        raise ValueError("Invalid registered road wait controls")
    for budget in comparison["budgets"]:
        if (not isinstance(budget, dict) or budget.keys() != {"planning_ms", "dispatch_ms"}
                or not all(finite_number(value) for value in budget.values())):
            raise ValueError("Each registered budget requires planning and dispatch milliseconds")
        CropReplayBudget(**budget)

    bootstrap = plan["bootstrap"]
    if (not isinstance(bootstrap, dict) or bootstrap.keys() != {"seed", "replicates"}
            or not whole_number(bootstrap["seed"]) or bootstrap["seed"] >= 2**32
            or not whole_number(bootstrap["replicates"], 100) or bootstrap["replicates"] > 20_000):
        raise ValueError("Register a deterministic bootstrap seed and 100 to 20000 replicates")
    if not isinstance(plan["diagnostics"], list) or len(plan["diagnostics"]) > 24:
        raise ValueError("Register zero to 24 diagnostic endpoints")
    endpoints = tuple(Endpoint.parse(value, horizon) for value in (plan["primary"], *plan["diagnostics"]))
    if "annotation_context_sha256" not in comparison and any(row.annotation_slice is not None for row in endpoints):
        raise ValueError("Annotation slices require a registered road wait annotation context")
    if len({(row.offset, row.category, row.cohort, row.annotation_slice or "all") for row in endpoints}) != len(endpoints):
        raise ValueError("The primary and each road wait diagnostic endpoint must be distinct")
    return plan, endpoints


@dataclass
class PairCounts:
    kept_in_both: int = 0
    gained: int = 0
    lost: int = 0
    lost_in_both: int = 0

    def add(self, before, after):
        if before and after:
            self.kept_in_both += 1
        elif after:
            self.gained += 1
        elif before:
            self.lost += 1
        else:
            self.lost_in_both += 1

    @property
    def pairs(self):
        return self.kept_in_both + self.gained + self.lost + self.lost_in_both

    @property
    def net(self):
        return self.gained - self.lost

    @property
    def discordant(self):
        return self.gained + self.lost

    @property
    def delta(self):
        return Fraction(self.net, self.pairs) if self.pairs else None

    def merge(self, other):
        self.kept_in_both += other.kept_in_both
        self.gained += other.gained
        self.lost += other.lost
        self.lost_in_both += other.lost_in_both

    def report(self):
        return {"pairs": self.pairs, **asdict(self), "discordant_pairs": self.discordant,
                "static_same_id": self.kept_in_both + self.lost, "bounded_wait_same_id": self.kept_in_both + self.gained,
                "difference_pp": _pp(self.delta)}


@dataclass
class SequenceCounts:
    origins: Counter = field(default_factory=Counter)
    pairs: PairCounts = field(default_factory=PairCounts)
    identity_transitions: Counter = field(default_factory=Counter)
    by_crop_transition: dict = field(default_factory=lambda: defaultdict(PairCounts))
    by_dispatch_budget: dict = field(default_factory=lambda: defaultdict(PairCounts))
    annotation_support: dict | None = None

    def record_native(self, record, native_steps, endpoint):
        observed = self.annotation_support["observed_common"]
        if endpoint.offset >= len(native_steps):
            observed[f"{record['native_window_boundary']}_frames"] += 1
            return
        visible, _, support = annotation_population(native_steps[endpoint.offset], endpoint.category, endpoint.annotation_slice)
        observed.update(support)
        return visible

    def record(self, record, endpoint, consume_pairs=None):
        steps = record["steps"]
        if not record["current_effective_input_changed"]:
            self.origins["no_effective_intervention"] += 1
            return
        if endpoint.offset >= len(steps):
            self.origins[record["native_window_boundary"]] += 1
            return
        row = steps[endpoint.offset]
        if not row["equal_work_so_far"]:
            self.origins["unequal_crop_history"] += 1
            return
        if self.annotation_support is not None:
            _, trusted_visible, support = annotation_population(row, endpoint.category, endpoint.annotation_slice)
            eligible = self.annotation_support["changed_equal_work"]
            eligible.update(support)
            if trusted_visible is None:
                self.origins["unknown_annotation_context"] += 1
                return
            pairs = [pair for pair in row["identity_pairs"] if endpoint.matches(pair)
                     and pair.get("annotation_identity_sha256") in trusted_visible]
            eligible["anchored_endpoint_pairs"] += len(pairs)
        else:
            pairs = [pair for pair in row["identity_pairs"] if endpoint.matches(pair)]
        if not pairs:
            self.origins["no_trusted_pair_in_stratum"] += 1
            return
        if consume_pairs is not None:
            consume_pairs(record, pairs)
        self.origins["contributing"] += 1
        origin = steps[0]
        original_rows = {pair["predecessor"]: pair["detection_index"] for pair in origin["identity_pairs"]}
        static, wait = (set(origin["arms"][key]["encoded_crops"]) for key in POLICIES)
        added, removed = wait - static, static - wait
        shrank = any(step["crop_budget"]["dispatch_ms"] < step["crop_budget"]["planning_ms"]
                     for step in steps[:endpoint.offset + 1])
        budget = "declared_contraction" if shrank else "declared_steady"
        for pair in pairs:
            index = original_rows.get(pair["predecessor"])
            if index is None:
                transition = "no_trusted_origin_link"
            elif index in added:
                transition = "gained_crop"
            elif index in removed:
                transition = "lost_crop"
            else:
                transition = "unchanged_crop"
            states = tuple(identity_state(pair, policy) for policy in POLICIES)
            self.identity_transitions["->".join(states)] += 1
            preserved = tuple(state == "same_id" for state in states)
            self.pairs.add(*preserved)
            self.by_crop_transition[transition].add(*preserved)
            self.by_dispatch_budget[budget].add(*preserved)
        if self.annotation_support is not None:
            return {pair["annotation_identity_sha256"] for pair in pairs}

    def merge(self, other):
        self.origins.update(other.origins)
        self.pairs.merge(other.pairs)
        self.identity_transitions.update(other.identity_transitions)
        if other.annotation_support is not None:
            if self.annotation_support is None:
                self.annotation_support = _annotation_ledgers()
            for name, counts in other.annotation_support.items():
                self.annotation_support[name].update(counts)
        for grouped, rows in ((self.by_crop_transition, other.by_crop_transition),
                              (self.by_dispatch_budget, other.by_dispatch_budget)):
            for key, value in rows.items():
                grouped[key].merge(value)

    def report(self):
        total = sum(self.origins.values())
        changed = total - self.origins["no_effective_intervention"]
        comparable = self.origins["contributing"] + self.origins["no_trusted_pair_in_stratum"] + self.origins["unknown_annotation_context"]
        empty = PairCounts()
        result = {"origins": {"all": total, **{key: self.origins[key] for key in ORIGIN_STATUSES}},
                "origin_support": {"effective_intervention_share": changed / total if total else None,
                                   "observed_equal_crop_share_of_changed": comparable / changed if changed else None,
                                   "contributing_share_of_observed_equal_crop": self.origins["contributing"] / comparable
                                   if comparable else None},
                "identity": self.pairs.report(), "identity_transitions": dict(sorted(self.identity_transitions.items())),
                "by_origin_crop_transition": {
                    key: self.by_crop_transition.get(key, empty).report() for key in CROP_TRANSITIONS},
                "by_dispatch_budget": {key: self.by_dispatch_budget.get(key, empty).report()
                                       for key in ("declared_steady", "declared_contraction")}}
        if self.annotation_support is not None:
            observed, eligible = (self.annotation_support[name] for name in ANNOTATION_POPULATIONS)
            observed_frames = sum(observed[key] for key in (*ANNOTATION_FRAME_COUNTS, "native_gap_frames", "sequence_tail_frames"))
            unknown_contexts = eligible["unknown_frames"] + eligible["unknown_attribute_frames"]
            if (observed_frames != total or eligible["known_frames"] + unknown_contexts != comparable
                    or unknown_contexts != self.origins["unknown_annotation_context"]
                    or any(eligible[key] > observed[key] for key in ANNOTATION_COUNTS)
                    or not (eligible["anchored_endpoint_pairs"] == self.pairs.pairs <= eligible["trusted_detector_gt_object_frames"]
                            <= eligible["visible_gt_object_frames"])
                    or observed["trusted_detector_gt_object_frames"] > observed["visible_gt_object_frames"]):
                raise ValueError("Road wait annotation denominators do not reconcile with the native windows and identity pairs")
            result["origins"]["unknown_annotation_context"] = self.origins["unknown_annotation_context"]
            result["annotation_support"] = {
                name: {key: self.annotation_support[name][key] for key in fields}
                for name, fields in ANNOTATION_POPULATIONS.items()
            }
        return result


def _annotation_ledgers():
    return {name: Counter() for name in ANNOTATION_POPULATIONS}


def _membership_overlap(left_count, right_count, shared):
    if not 0 <= shared <= min(left_count, right_count):
        raise ValueError("Road annotation slice overlap does not reconcile with endpoint support")
    union = left_count + right_count - shared
    return {"left": left_count, "right": right_count, "shared": shared,
            "intersection_share_of_union": shared / union if union else None,
            "identical_nonempty_membership": bool(shared) and left_count == right_count == shared}


class AnnotationSliceOverlap:
    """Count repeated evidence in registered endpoints at the same native offset."""

    def __init__(self, endpoints):
        self.cells = [(left, right) for left, right in combinations(range(len(endpoints)), 2)
                      if endpoints[left].offset == endpoints[right].offset]
        self.visible = Counter()
        self.anchored = Counter()

    def add(self, counts, memberships):
        for left, right in self.cells:
            a, b = memberships[left], memberships[right]
            if a and b:
                counts[left, right] += len(a & b)

    def report(self, summaries):
        rows = []
        for left, right in self.cells:
            a, b = summaries[left], summaries[right]
            visible_counts = [row["annotation_support"]["observed_common"]["visible_gt_object_frames"] for row in (a, b)]
            rows.append({"left_endpoint_index": left, "right_endpoint_index": right, "offset": a["endpoint"]["offset"],
                         "shared_native_visible_gt": _membership_overlap(*visible_counts, self.visible[left, right]),
                         "anchored_endpoint_pairs": _membership_overlap(a["identity"]["pairs"], b["identity"]["pairs"],
                                                                       self.anchored[left, right])})
        return rows


def _pp(ratio):
    return None if ratio is None else float(100 * ratio)


def _direction(ratio):
    return None if ratio is None else "positive" if ratio > 0 else "negative" if ratio < 0 else "zero"


def _bootstrap(rows, seed, replicates):
    counts, differences = (np.array([getattr(row, key) for row in rows], dtype=np.float64) for key in ("pairs", "net"))
    ratios = differences / counts
    rng = np.random.default_rng(seed)
    pooled, balanced = [], []
    batch = min(256, max(1, 1_000_000 // len(rows)))
    for start in range(0, replicates, batch):
        draw = rng.integers(len(rows), size=(min(batch, replicates - start), len(rows)))
        pooled.extend((100 * differences[draw].sum(axis=1) / counts[draw].sum(axis=1)).tolist())
        balanced.extend((100 * ratios[draw].mean(axis=1)).tolist())
    return {"pooled": np.quantile(pooled, [.025, .975]).tolist(), "sequence_balanced": np.quantile(balanced, [.025, .975]).tolist()}


def _shortfalls(endpoint, pairs, sequences, discordant):
    return [name for name, count, required in (("pairs", pairs, endpoint.min_pairs),
             ("contributing_sequences", sequences, endpoint.min_sequences), ("discordant_pairs", discordant, endpoint.min_discordant))
            if count < required]


def _estimate(endpoint, by_sequence, bootstrap):
    total = SequenceCounts()
    for row in by_sequence.values():
        total.merge(row)
    active = {seq: row.pairs for seq, row in by_sequence.items() if row.pairs.pairs}
    count = len(active)
    summed = sum((row.delta for row in active.values()), Fraction())
    balanced = summed / count if count else None
    pooled = total.pairs.delta
    omissions = []
    for sequence, row in active.items():
        kept_pairs = total.pairs.pairs - row.pairs
        discordant = total.pairs.discordant - row.discordant
        remaining = (summed - row.delta) / (count - 1) if count > 1 else None
        remaining_pooled = Fraction(total.pairs.net - row.net, kept_pairs) if kept_pairs else None
        omissions.append({"omitted_sequence": sequence, "pairs": kept_pairs, "sequences": count - 1,
                          "discordant_pairs": discordant, "sequence_balanced_difference_pp": _pp(remaining),
                          "pooled_difference_pp": _pp(remaining_pooled), "pooled_direction": _direction(remaining_pooled),
                          "sequence_balanced_direction": _direction(remaining),
                          "support_shortfalls": _shortfalls(endpoint, kept_pairs, count - 1, discordant)})
    shortfalls = _shortfalls(endpoint, total.pairs.pairs, count, total.pairs.discordant)
    intervals = None if shortfalls else _bootstrap(list(active.values()), **bootstrap)
    direction = _direction(balanced)
    weighting_change = _direction(pooled) != direction
    omission_change = any(row["sequence_balanced_direction"] != direction or row["pooled_direction"] != _direction(pooled)
                          for row in omissions)
    omission_shortfall = any(row["support_shortfalls"] for row in omissions)
    if shortfalls:
        status = "insufficient_support"
    elif weighting_change:
        status = "weighting_sensitive"
    elif omission_change or omission_shortfall:
        status = "sequence_sensitive"
    elif direction == "positive" and all(interval[0] > 0 for interval in intervals.values()):
        status = "positive_direction"
    elif direction == "negative" and all(interval[1] < 0 for interval in intervals.values()):
        status = "negative_direction"
    else:
        status = "unresolved_direction"
    absolute_net = sum(abs(row.net) for row in active.values())
    return {"endpoint": endpoint.report(), **total.report(), "contributing_sequences": count,
            "discordant_sequences": sum(row.discordant > 0 for row in active.values()),
            "sequence_balanced_difference_pp": _pp(balanced), "paired_sequence_bootstrap_95_pp": intervals,
            "weighting_changes_direction": weighting_change, "omission_changes_direction": omission_change,
            "omission_has_support_shortfall": omission_shortfall, "support_shortfalls": shortfalls, "status": status,
            "max_sequence_share_of_absolute_net": max(abs(row.net) for row in active.values()) / absolute_net if absolute_net else None,
            "max_sequence_share_of_pairs": max(row.pairs for row in active.values()) / total.pairs.pairs if active else None,
            "by_sequence": {seq: result.report() for seq, result in by_sequence.items()}, "leave_one_sequence_out": omissions}


def _diagnostic_bindings(effect):
    bindings = {key: effect[key] for key in ("plan_sha256", "intervention_report_sha256", "frame_witness_sha256",
                                            "plan_bound_before_replay", "cache_proposal_supervision_reverified")}
    bindings["effect_report_content_sha256"] = sha256(json_line(effect).encode("utf-8")).hexdigest()
    return bindings


def _casebook_contents(selector, effect, endpoint_index, detector_class_space, bindings):
    from .road_wait_case_render import render_casebook
    from .road_wait_case_trace import build_case_trace

    endpoint = (effect["primary"], *effect["diagnostics"])[endpoint_index]
    selection = selector.report()
    groups, support = selection["groups"], endpoint["annotation_support"]
    observed, eligible = support["observed_common"], support["changed_equal_work"]
    visible_without_trusted = observed["visible_gt_object_frames"] - observed["trusted_detector_gt_object_frames"]
    trusted_without_pair = (eligible["trusted_detector_gt_object_frames"] - eligible["anchored_endpoint_pairs"]
                            - selection["diagnostics"]["trusted_in_pair_outside_endpoint_cohort"])
    identity = endpoint["identity"]
    expected_counts = {
        "gained_same_id": identity["gained"], "lost_same_id": identity["lost"],
        "kept_same_id_in_both": identity["kept_in_both"], "lost_same_id_in_both": identity["lost_in_both"],
        "visible_without_trusted_detector": visible_without_trusted, "trusted_without_anchored_pair": trusted_without_pair,
    }
    if {name: group["eligible_cases"] for name, group in groups.items()} != expected_counts:
        raise ValueError("Casebook counts disagree with the verified road wait endpoint")
    for group in groups.values():
        group["cases"] = []
    for candidate in selector.selected():
        trace = build_case_trace(candidate.origin, candidate.native_steps, token=candidate.identity_sha256,
                                 offset=selector.endpoint.offset, group=candidate.group, detector_class_space=detector_class_space)
        groups[candidate.group]["cases"].append(trace)

    book = {
        "protocol": CASEBOOK_PROTOCOL, "scope": effect["scope"], "evidence_status": effect["evidence_status"],
        "server_validation": effect["server_validation"], "reference_policy": effect["comparison"]["reference_policy"],
        "endpoint_index": endpoint_index, "bindings": bindings, "detector_class_space": detector_class_space,
        **selection, "annotation_support": support,
        "identity_effect": {key: endpoint[key] for key in ("identity", "status", "sequence_balanced_difference_pp",
                                                           "paired_sequence_bootstrap_95_pp", "contributing_sequences",
                                                           "discordant_sequences", "support_shortfalls")},
    }
    return book, render_casebook(book)


def _diagnostic_files(name, data, rendered):
    return {f"{name}.json": data, f"{name}.md": rendered}


def _write_diagnostic(destination, name, files):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=f".road-wait-{name}-") as directory:
        staged = Path(directory) / name
        for relative, value in files.items():
            path = staged / relative
            if isinstance(value, str):
                with atomic_file(path) as handle:
                    handle.write(value)
            else:
                write_json(path, value)
        if destination.exists():
            raise ValueError(f"Choose a fresh road wait {name.replace('-', ' ')} directory")
        staged.rename(destination)


def _verify_diagnostic(directory, name, files, *, complete=False):
    label = name.replace("-", " ").capitalize()
    if complete:
        expected = set(files)
        expected.update(parent.as_posix() for relative in files for parent in Path(relative).parents if parent != Path("."))
        entries = list(directory.rglob("*"))
        if any(entry.is_symlink() for entry in entries) or {entry.relative_to(directory).as_posix() for entry in entries} != expected:
            raise ValueError(f"{label} directory entries differ from the registered report bundle")
    for relative, value in files.items():
        raw = (directory / relative).read_bytes()
        if isinstance(value, str):
            if raw != value.encode("utf-8"):
                raise ValueError(f"{label} Markdown differs from the verified {label.lower()} rendering: {relative}")
        elif json_line(json_object(raw)) != json_line(value):
            raise ValueError(f"{label} JSON differs from the verified witness and registered selection: {relative}")


def _path_audit_files(censuses, effect, bindings, all_endpoints):
    from .road_wait_path_census import path_audit_index
    from .road_wait_path_render import render_path_audit

    reports = [census.report(effect, index, bindings) for index, census in censuses.items()]
    rendered = [render_path_audit(report) for report in reports]
    if not all_endpoints:
        return _diagnostic_files("path-audit", reports[0], rendered[0])
    files = _diagnostic_files("index", *path_audit_index(zip(reports, rendered, strict=True), effect, bindings))
    for index, report, markdown in zip(censuses, reports, rendered, strict=True):
        files.update({f"endpoint-{index}/{name}": value
                      for name, value in _diagnostic_files("path-audit", report, markdown).items()})
    return files


def _diagnostic_directory(destination, check, name, outputs):
    if destination is not None and check is not None:
        raise ValueError(f"Choose either publishing or verifying a road wait {name}")
    if destination is None and check is None:
        return None
    path = Path(destination if destination is not None else check).resolve()
    overlaps = any(other.is_relative_to(path) or path.is_relative_to(other) for other in outputs)
    if destination is not None and (path.exists() or overlaps
                                    or any(parent.exists() and not parent.is_dir() for parent in path.parents)):
        raise ValueError(f"Choose a fresh road wait {name} directory disjoint from the effect outputs")
    if check is not None and (not path.is_dir() or overlaps):
        raise ValueError(f"Check an existing road wait {name} directory disjoint from the effect outputs")
    return path


def audit_road_wait_effect(plan, plan_sha256, report, frame_witness, output=None, *, split_policy=None, ground_truth=None,
                           detection_cache=None, appearance_index=None, markdown=None, casebook_dir=None,
                           check_casebook_dir=None, case_endpoint=0, cases_per_group=1, path_audit_dir=None,
                           check_path_audit_dir=None, path_endpoint=0):
    planned, endpoints = read_effect_plan(plan, plan_sha256)
    outputs = [Path(path).resolve() for path in (output, markdown) if path is not None]
    if (any(path.exists() or any(parent.exists() and not parent.is_dir() for parent in path.parents) for path in outputs)
            or any(left.is_relative_to(right) or right.is_relative_to(left) for left, right in combinations(outputs, 2))):
        raise ValueError("Choose distinct fresh road wait effect outputs")
    scope = planned["scope"]
    annotated = "annotation_context_sha256" in planned["comparison"]
    selector, detector_class_space, censuses = None, None, {}
    casebook_path = _diagnostic_directory(casebook_dir, check_casebook_dir, "casebook", outputs)
    if casebook_path is not None:
        if not annotated:
            raise ValueError("Casebooks require a registered road wait annotation context")
        if not whole_number(case_endpoint) or case_endpoint >= len(endpoints):
            raise ValueError("Casebook endpoint must be an index in the registered road wait effect plan")
        selector = CaseSelector(endpoints[case_endpoint], cases_per_group)
    elif case_endpoint != 0 or cases_per_group != 1:
        raise ValueError("Specify a road wait casebook directory when selecting cases")
    path_audit_path = _diagnostic_directory(path_audit_dir, check_path_audit_dir, "path audit",
                                            outputs if casebook_path is None else [*outputs, casebook_path])
    if path_audit_path is not None:
        if not annotated:
            raise ValueError("Path audits require a registered road wait annotation context")
        if path_endpoint == "all":
            indices = range(len(endpoints))
        elif whole_number(path_endpoint) and path_endpoint < len(endpoints):
            indices = (path_endpoint,)
        else:
            raise ValueError("Path audit endpoint must be an index in the registered road wait effect plan or all")
        from .road_wait_path import PairPathWindow
        from .road_wait_path_census import PathCensus

        censuses = {index: PathCensus(endpoints[index].offset, scope["sequences"]) for index in indices}
    elif path_endpoint != 0:
        raise ValueError("Specify a road wait path audit directory when selecting an endpoint")
    if annotated and ground_truth is None:
        raise ValueError("An annotation-enabled road wait effect requires the original --ground-truth directory")
    if annotated and scope["role"] == "development" and detection_cache is None:
        raise ValueError("Annotation-enabled development analysis requires the original --detection-cache")
    if annotated and scope["role"] == "development" and appearance_index is None:
        raise ValueError("Annotation-enabled development analysis requires the original --appearance-index")
    if not annotated and (ground_truth is not None or detection_cache is not None or appearance_index is not None):
        raise ValueError("Register the road wait annotation context before supplying original MOT inputs")
    policy = None
    if scope["role"] == "development":
        if split_policy is None:
            raise ValueError("Development effect analysis requires the registered --split-policy")
        policy_bytes = Path(split_policy).read_bytes()
        policy = validate_policy(json_object(policy_bytes))
        if sha256(policy_bytes).hexdigest() != scope["policy_sha256"] or not set(scope["sequences"]) <= policy["development"]:
            raise ValueError("Road wait effect plan differs from the registered development split policy")
    source = Path(report).read_bytes()
    published = json_object(source)
    if published["scope"] != scope:
        raise ValueError("Road wait report did not use the registered evaluation sequences and policy")
    bound_plan = published.get("effect_plan_sha256")
    if bound_plan is not None and bound_plan != plan_sha256:
        raise ValueError("The road wait replay was bound to a different effect plan")
    if policy is not None:
        fit = published["checkpoint"]["fitting"]
        if not isinstance(fit, dict):
            raise ValueError("Road wait report is missing value fitting provenance")
        training = fit.get("training_sequences")
        if (fit["role"] != "train" or fit["mining_protocol"] != MINING_PROTOCOL or fit["split_policy_sha256"] != scope["policy_sha256"]
                or fit["reference_observation_policy"] != "selective" or not isinstance(training, list)
                or not training or not set(training) <= policy["train"]
                or not all(sha256_string(fit[key]) for key in ("dataset_sha256", "detection_cache_sha256"))
                or fit["detection_cache_sha256"] == planned["comparison"]["detection_cache_sha256"]):
            raise ValueError("Value fitting provenance overlaps or differs from the registered development plan")
    ledgers = [{name: SequenceCounts(annotation_support=_annotation_ledgers() if annotated else None)
                for name in scope["sequences"]} for _ in endpoints]
    overlap = AnnotationSliceOverlap(endpoints) if annotated else None

    consume_paths = {index: census.observe for index, census in censuses.items()}

    def consume(record):
        callbacks = consume_paths
        if len(consume_paths) > 1 and record["current_effective_input_changed"]:
            window = PairPathWindow(record, record["steps"])
            callbacks = {index: partial(callback, window=window) for index, callback in consume_paths.items()}
        memberships = [ledger[record["sequence"]].record(record, endpoint, callbacks.get(i))
                       for i, (endpoint, ledger) in enumerate(zip(endpoints, ledgers, strict=True))]
        if overlap is not None:
            overlap.add(overlap.anchored, memberships)

    def consume_native(record, native_steps):
        memberships = [ledger[record["sequence"]].record_native(record, native_steps, endpoint)
                       for endpoint, ledger in zip(endpoints, ledgers, strict=True)]
        overlap.add(overlap.visible, memberships)
        if selector is not None:
            selector.observe(record, native_steps)

    if annotated:
        cache_contract = verify_witness(frame_witness, published, planned["comparison"], consume, ground_truth=ground_truth,
                                        detection_cache=detection_cache, consume_native=consume_native,
                                        appearance_index=appearance_index, development_sequences=policy["development"] if policy else None)
        if selector is not None and cache_contract is not None:
            detector = cache_contract.get("detector")
            if isinstance(detector, dict) and detector.get("class_space") in ("bdd", "coco"):
                detector_class_space = detector["class_space"]
    else:
        verify_witness(frame_witness, published, planned["comparison"], consume)
    primary, *diagnostics = [_estimate(endpoint, ledger, planned["bootstrap"]) for endpoint, ledger in zip(endpoints, ledgers, strict=True)]
    result = {"protocol": EFFECT_PROTOCOL, "plan_sha256": plan_sha256, "scope": scope,
              "comparison": planned["comparison"], "intervention_report_sha256": sha256(source).hexdigest(),
              "frame_witness_sha256": published["frame_witness_sha256"], "bootstrap": planned["bootstrap"],
              "evidence_status": SYNTHETIC if scope["role"] == "synthetic" else "HELD_OUT_DEVELOPMENT_DIAGNOSTIC",
              "development_split_verified": scope["role"] == "development",
              "plan_bound_before_replay": bound_plan is not None,
              "measurement_scope": "same_origin_changed_input_equal_crop_counts_through_fixed_offset",
              "primary": primary, "diagnostics": diagnostics, "server_validation": "SERVER_VALIDATION_PENDING"}
    if annotated:
        result["annotation_context"] = published["annotation_context"]
        result["cache_proposal_supervision_reverified"] = appearance_index is not None
        result["annotation_slice_overlap"] = overlap.report((primary, *diagnostics))
    bindings = _diagnostic_bindings(result) if selector is not None or censuses else None
    if selector is not None:
        casebook_files = _diagnostic_files("casebook", *_casebook_contents(selector, result, case_endpoint, detector_class_space, bindings))
        if check_casebook_dir is not None:
            _verify_diagnostic(casebook_path, "casebook", casebook_files)
    if censuses:
        path_files = _path_audit_files(censuses, result, bindings, path_endpoint == "all")
        if check_path_audit_dir is not None:
            _verify_diagnostic(path_audit_path, "path-audit", path_files, complete=path_endpoint == "all")
    effect_markdown = render_effect(result) if markdown is not None else None
    if output is not None:
        write_json(Path(output), result)
    if markdown is not None:
        with atomic_file(Path(markdown)) as handle:
            handle.write(effect_markdown)
    if casebook_dir is not None:
        _write_diagnostic(casebook_path, "casebook", casebook_files)
    if path_audit_dir is not None:
        _write_diagnostic(path_audit_path, "path-audit", path_files)
    return result


def render_effect(result):
    primary = result["primary"]
    categories = dict(zip(("all", *TRACK_CLASSES), ("全部类别", "行人", "骑行者", "轿车", "卡车", "公交车", "列车", "摩托车", "自行车"), strict=True))
    cohorts = dict(zip(COHORTS, ("全部可信配对", "干预前参考轨迹漏配", "共用输入缺口后重获可信检测", "相邻两帧均有可信检测"), strict=True))
    annotation_names = {"all": "全部可见原标注", "dense": "密集道路场景", "small": "小目标", "same_class_overlap": "同类目标重叠",
                        "reappeared_after_annotated_occlusion": "原标注明确遮挡后重现", "first_visible_annotated": "原标注首次可见"}
    statuses = {"insufficient_support": "证据不足", "weighting_sensitive": "方向随加权方式改变",
                "sequence_sensitive": "对序列取舍敏感", "unresolved_direction": "方向未决",
                "positive_direction": "开发诊断呈正向", "negative_direction": "开发诊断呈负向"}

    def pp(value):
        return "—" if value is None else f"{value:+.2f}"

    markdown_chars = str.maketrans({character: "\\" + character for character in "\\|[]`*_~"})

    binding = "回放开始时已核对并记录本计划摘要。" if result["plan_bound_before_replay"] else "本报告对已有回放记录做离线分析，计划摘要用于核对本次分析。"
    lines = ["# 路口外观名额的序列级身份结果", "", result["evidence_status"] + " · SERVER_VALIDATION_PENDING", "", binding, "",
             "各组从同一追踪状态出发。只纳入当帧输入确实改变、截至指定偏移每帧实际提取次数相同的窗口。"
             "序列均权先在每段视频内计算原 ID 的净得失，再平均各视频结果。", "",
             "| 分组 | 原生帧偏移 | 可信配对 | 多找回 | 少找回 | 汇总差值（百分点） | 序列均权差值（百分点） | 结论状态 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    endpoint_rows = []
    for index, row in enumerate((primary, *result["diagnostics"])):
        endpoint, count = row["endpoint"], row["identity"]
        name = ("主终点" if index == 0 else "诊断") + f" · {categories[endpoint['category']]} / {cohorts[endpoint['cohort']]}"
        if "annotation_support" in row:
            tag = endpoint.get("annotation_slice", "all")
            name += " / " + annotation_names.get(tag, escape(tag, quote=False).translate(markdown_chars))
        endpoint_rows.append((name, row))
        lines.append(f"| {name} | {endpoint['offset']} | {count['pairs']} | {count['gained']} | {count['lost']} | "
                     f"{pp(count['difference_pp'])} | {pp(row['sequence_balanced_difference_pp'])} | {statuses[row['status']]} |")
    if "annotation_support" in primary:
        lines.extend(["", "原标注分母按目标帧统计。共用原生窗口包含无动作变化和计算量不等的窗口。"
                      "可信检测关联采用两臂共用的检测结果。原身份比较需要等量干预窗口和可信前驱。", "",
                      "| 分组 | 共用窗口可见 GT | 共用窗口可信检测 | 等量干预可见 GT | 等量干预可信检测 | 等量干预可信配对 | 标签未知帧 | 所选属性未知帧 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name, row in endpoint_rows:
            support = row["annotation_support"]
            observed, equal = support["observed_common"], support["changed_equal_work"]
            lines.append(f"| {name} | {observed['visible_gt_object_frames']} | {observed['trusted_detector_gt_object_frames']} | "
                         f"{equal['visible_gt_object_frames']} | {equal['trusted_detector_gt_object_frames']} | "
                         f"{equal['anchored_endpoint_pairs']} | {observed['unknown_frames']} | {observed['unknown_attribute_frames']} |")
        if result.get("cache_proposal_supervision_reverified"):
            lines.extend(["", "可信身份关联已用原始检测缓存、原标注和登记的外观索引逐框复算。"])
        repeated = [row for row in result.get("annotation_slice_overlap", ())
                    if row["anchored_endpoint_pairs"]["identical_nonempty_membership"]]
        if repeated:
            lines.extend(["", "以下切片在同一偏移使用完全相同的可信配对。单独判断某个道路因素需要它自己的样本支持。", ""])
            for row in repeated[:8]:
                left, right = (endpoint_rows[row[key]][0] for key in ("left_endpoint_index", "right_endpoint_index"))
                lines.append(f"- {left} 与 {right} 共用 {row['anchored_endpoint_pairs']['shared']} 个配对。")
            if len(repeated) > 8:
                lines.append(f"- 其余 {len(repeated) - 8} 组重合见 JSON 报告。")
    omitted = {row["omitted_sequence"]: row["sequence_balanced_difference_pp"] for row in primary["leave_one_sequence_out"]}
    lines.extend(["", "| 主终点序列 | 可信配对 | 多找回 | 少找回 | 本序列差值（百分点） | 去掉本序列后的均权差值（百分点） |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for sequence, row in primary["by_sequence"].items():
        count = row["identity"]
        safe_name = sequence.replace("`", "\\`").replace("|", "\\|")
        lines.append(f"| {safe_name} | {count['pairs']} | {count['gained']} | {count['lost']} | "
                     f"{pp(count['difference_pp'])} | {pp(omitted.get(sequence))} |")
    counts = primary["origins"]
    excluded_annotation = (f"、标签或所选属性未知 {counts['unknown_annotation_context']}" if "annotation_support" in primary else "")
    lines.extend(["", f"主终点核对 {counts['all']} 个起点，其中 {counts['contributing']} 个提供可信身份配对。"
                  f"其余起点分为动作无实际改变 {counts['no_effective_intervention']}、随访遇到原生帧缺口 {counts['native_gap']}、"
                  f"到达序列尾部 {counts['sequence_tail']}、逐帧提取量不同 {counts['unequal_crop_history']}、"
                  f"当前切片无可信配对 {counts['no_trusted_pair_in_stratum']}{excluded_annotation}。"])
    if "annotation_support" in primary:
        observed = primary["annotation_support"]["observed_common"]
        lines.extend(["", f"主终点有 {observed['known_frames']} 帧具备所需标注，{observed['unknown_frames']} 帧目标标签未知，"
                      f"{observed['unknown_attribute_frames']} 帧缺少所选道路或昼夜属性，"
                      f"另有 {observed['native_gap_frames']} 个起点遇到原生帧缺口，{observed['sequence_tail_frames']} 个起点到达序列尾部。"
                      f"等量干预窗口中因标签或属性未知而排除的起点为 {counts['unknown_annotation_context']}。"])
    if intervals := primary["paired_sequence_bootstrap_95_pp"]:
        low, high = intervals["sequence_balanced"]
        lines.extend(["", f"按视频成组重采样，主终点的序列均权 95% 区间为 {pp(low)} 到 {pp(high)} 个百分点。"])
    by_crop = primary["by_origin_crop_transition"]
    if by_crop["gained_crop"]["pairs"] or by_crop["lost_crop"]["pairs"]:
        lines.extend(["", f"主终点中，等待组在干预帧给 {by_crop['gained_crop']['pairs']} 个可信配对的目标新增了外观名额，"
                      f"给 {by_crop['lost_crop']['pairs']} 个配对的目标撤去了名额。"
                      f"这两类配对的净身份增减分别为 {by_crop['gained_crop']['gained'] - by_crop['gained_crop']['lost']:+d} 和 "
                      f"{by_crop['lost_crop']['gained'] - by_crop['lost_crop']['lost']:+d} 次。"])
    lines.extend(["", "共同输入缺口指上一帧没有可信检测。真实遮挡、检测器覆盖和及时交付需分别核对原始标注与有节拍实验。"
                  "身份配对有分母才报告差值。支持不足或删去一段视频后方向改变时，保留结果及其不确定性。", "",
                  f"计划 SHA-256 `{result['plan_sha256']}`", "", f"逐帧见证 SHA-256 `{result['frame_witness_sha256']}`", ""])
    return "\n".join(lines)


def _cli_path_endpoint(value):
    return value if value == "all" else int(value)


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("plan", "report", "frame-witness"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Fresh effect JSON output (optional in report check mode)")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--split-policy", type=Path, help="Required for development evidence")
    parser.add_argument("--ground-truth", type=Path, help="Original BDD100K MOT annotation directory for annotation-enabled evidence")
    parser.add_argument("--detection-cache", type=Path, help="Original fixed detection cache for annotation-enabled development evidence")
    parser.add_argument("--appearance-index", type=Path, help="Original development appearance index for independent proposal verification")
    parser.add_argument("--markdown", type=Path)
    book = parser.add_mutually_exclusive_group()
    book.add_argument("--casebook-dir", type=Path, help="Fresh directory for linked JSON and Chinese Markdown examples")
    book.add_argument("--check-casebook-dir", type=Path, help="Recompute and verify both files in an existing casebook without overwriting it")
    parser.add_argument("--case-endpoint", type=int, default=0, help="Registered endpoint index (0 primary, 1 and above diagnostics)")
    parser.add_argument("--cases-per-group", type=int, choices=range(1, MAX_CASES_PER_GROUP + 1), default=1)
    path = parser.add_mutually_exclusive_group()
    path.add_argument("--path-audit-dir", type=Path, help="Fresh directory for a complete registered identity path census")
    path.add_argument("--check-path-audit-dir", type=Path, help="Recompute and verify an existing path audit without overwriting it")
    parser.add_argument("--path-endpoint", type=_cli_path_endpoint, default=0,
                        help="Registered endpoint for the path census (0 primary, 1 and above diagnostics, or all)")
    args = parser.parse_args()
    if args.output is None and args.check_casebook_dir is None and args.check_path_audit_dir is None:
        parser.error("--output is required unless checking an existing casebook or path audit")
    try:
        summary = audit_road_wait_effect(args.plan, args.plan_sha256, args.report, args.frame_witness, args.output,
                                        split_policy=args.split_policy, ground_truth=args.ground_truth,
                                        detection_cache=args.detection_cache, appearance_index=args.appearance_index,
                                        markdown=args.markdown, casebook_dir=args.casebook_dir,
                                        check_casebook_dir=args.check_casebook_dir, case_endpoint=args.case_endpoint,
                                        cases_per_group=args.cases_per_group, path_audit_dir=args.path_audit_dir,
                                        check_path_audit_dir=args.check_path_audit_dir, path_endpoint=args.path_endpoint)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    receipt = {"protocol": EFFECT_PROTOCOL, "output": str(args.output) if args.output else None,
               "primary_status": summary["primary"]["status"]}
    if args.check_casebook_dir is not None:
        endpoint = (summary["primary"], *summary["diagnostics"])[args.case_endpoint]
        receipt.update(casebook_status="VERIFIED", casebook_endpoint=args.case_endpoint, casebook_endpoint_status=endpoint["status"])
    if args.check_path_audit_dir is not None:
        receipt.update(path_audit_status="VERIFIED", path_endpoint=args.path_endpoint)
        if args.path_endpoint == "all":
            receipt["path_endpoints_checked"] = 1 + len(summary["diagnostics"])
        else:
            endpoint = (summary["primary"], *summary["diagnostics"])[args.path_endpoint]
            receipt["path_endpoint_status"] = endpoint["status"]
    print(json_line(receipt))


if __name__ == "__main__":
    main()
