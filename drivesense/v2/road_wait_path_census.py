"""Aggregate observable identity paths in the registered road wait population."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256

from ..datasets.common import json_line
from .road_wait_cases import GROUPS
from .road_wait_intervention import POLICIES
from .road_wait_path import ORIGIN_CROPS, PREFIX_INPUTS, TERMINAL_STATES, TRAJECTORIES, summarize_pair_paths
from .road_wait_witness import ANNOTATION_PAIR_FIELD


PROTOCOL = "drivesense-road-wait-path-audit-v1"
INDEX_PROTOCOL = "drivesense-road-wait-path-audit-index-v1"
TERMINAL_GROUPS = GROUPS[:4]
DIFFERENCE_ORDERS = ("crop_first", "same_offset", "identity_first", "crop_only_observed", "identity_only_observed", "neither_observed")
EFFECT_GROUPS = dict(zip(TERMINAL_GROUPS, ("gained", "lost", "kept_in_both", "lost_in_both"), strict=True))
EFFECT_CROPS = {"gained_crop": ("gained",), "lost_crop": ("lost",),
                "unchanged_crop": ("both", "neither"), "no_trusted_origin_link": ("no_unique_link",)}


def _ordered_counts(counter, keys):
    return {key: counter[key] for key in keys}


def _verify_groups(observed, effect):
    if _ordered_counts(observed, TERMINAL_GROUPS) != {key: effect[name] for key, name in EFFECT_GROUPS.items()}:
        raise ValueError("Road wait path census does not match the verified paired identity counts")


@dataclass
class _Support:
    groups: Counter = field(default_factory=Counter)
    sequences: set = field(default_factory=set)

    def add(self, sequence, group):
        self.groups[group] += 1
        self.sequences.add(sequence)

    def report(self):
        return {"pairs": sum(self.groups.values()), "sequences": len(self.sequences),
                "groups": _ordered_counts(self.groups, TERMINAL_GROUPS)}


@dataclass
class _ArmPaths:
    terminal_states: Counter = field(default_factory=Counter)
    trajectories: Counter = field(default_factory=Counter)
    first_same_id_offsets: Counter = field(default_factory=Counter)
    prior_id_on_other_pair: int = 0
    unobserved_after_first_same_id: int = 0

    def add(self, summary):
        self.terminal_states[summary["terminal_state"]] += 1
        self.trajectories[summary["same_id_trajectory"]] += 1
        self.first_same_id_offsets[_offset_key(summary["first_same_id_offset"])] += 1
        self.prior_id_on_other_pair += summary["prior_id_on_other_pair"]
        self.unobserved_after_first_same_id += summary["unobserved_after_first_same_id"]

    def report(self, offsets):
        return {
            "terminal_states": _ordered_counts(self.terminal_states, TERMINAL_STATES),
            "trajectories": _ordered_counts(self.trajectories, TRAJECTORIES),
            "first_same_id_offsets": _ordered_counts(self.first_same_id_offsets, offsets),
            "prior_id_on_other_pair": self.prior_id_on_other_pair,
            "unobserved_after_first_same_id": self.unobserved_after_first_same_id,
        }


def _offset_key(offset):
    return "not_observed" if offset is None else str(offset)


def _difference_order(crop_offset, identity_offset):
    if crop_offset is None:
        return "neither_observed" if identity_offset is None else "identity_only_observed"
    if identity_offset is None:
        return "crop_only_observed"
    if crop_offset == identity_offset:
        return "same_offset"
    return "crop_first" if crop_offset < identity_offset else "identity_first"


class _IdentityRecurrence:
    """Count repeated windows while retaining identity counts for only one video."""

    def __init__(self):
        self.sequence = None
        self.active = defaultdict(Counter)
        self.completed_windows = Counter()
        self.completed_opposite = 0

    def _active_counts(self):
        windows = Counter(sum(groups.values()) for groups in self.active.values())
        opposite = sum(bool(groups["gained_same_id"] and groups["lost_same_id"]) for groups in self.active.values())
        return windows, opposite

    def add(self, sequence, token, group):
        if sequence != self.sequence:
            windows, opposite = self._active_counts()
            self.completed_windows.update(windows)
            self.completed_opposite += opposite
            self.active.clear()
            self.sequence = sequence
        self.active[token][group] += 1

    def report(self, pairs):
        active_windows, active_opposite = self._active_counts()
        windows = self.completed_windows + active_windows
        if sum(count * identities for count, identities in windows.items()) != pairs:
            raise ValueError("Road wait identity recurrence does not match the verified path denominator")
        distinct = sum(windows.values())
        return {
            "distinct_sequence_identities": distinct,
            "repeated_sequence_identities": distinct - windows[1],
            "opposite_direction_identities": self.completed_opposite + active_opposite,
            "max_windows_per_identity": max(windows, default=0),
            "windows_per_identity": {str(count): identities for count, identities in sorted(windows.items())},
        }


class PathCensus:
    """Consume the exact pairs already selected for the parent effect estimate."""

    def __init__(self, endpoint_offset, sequences):
        self.endpoint_offset = endpoint_offset
        self.overall = _Support()
        self.by_sequence = {sequence: Counter() for sequence in sequences}
        self.by_origin_crop = {crop: _Support() for crop in ORIGIN_CROPS}
        self.by_prefix_input = {status: _Support() for status in PREFIX_INPUTS}
        self.by_first_difference_order = {order: _Support() for order in DIFFERENCE_ORDERS}
        self.recurrence = _IdentityRecurrence()
        self.first_crop_difference = Counter()
        self.first_same_id_difference = Counter()
        self.terminal_transitions = Counter()
        self.arms = {policy: _ArmPaths() for policy in POLICIES}

    def observe(self, origin, pairs, *, window=None):
        sequence = origin["sequence"]
        if window is not None and window.origin is not origin:
            raise ValueError("Road wait path indexes belong to a different intervention origin")
        # For an eligible origin the recorded branch input through the
        # endpoint is cross-checked against independent native rows by the
        # witness verifier before any report is published.
        paths = (summarize_pair_paths(origin, origin["steps"], pairs=pairs, endpoint_offset=self.endpoint_offset)
                 if window is None else window.summarize(pairs, self.endpoint_offset))
        for pair, path in zip(pairs, paths, strict=True):
            group = path["group"]
            self.overall.add(sequence, group)
            self.by_sequence[sequence][group] += 1
            self.recurrence.add(sequence, pair[ANNOTATION_PAIR_FIELD], group)
            self.by_origin_crop[path["origin_crop"]].add(sequence, group)
            self.by_prefix_input[path["prefix_input"]].add(sequence, group)
            crop_offset = path["first_crop_difference_offset"]
            identity_offset = path["first_same_id_difference_offset"]
            self.first_crop_difference[_offset_key(crop_offset)] += 1
            self.first_same_id_difference[_offset_key(identity_offset)] += 1
            self.by_first_difference_order[_difference_order(crop_offset, identity_offset)].add(sequence, group)
            states = []
            for policy, arm in self.arms.items():
                outcome = path["arms"][policy]
                arm.add(outcome)
                states.append(outcome["terminal_state"])
            self.terminal_transitions["->".join(states)] += 1

    def report(self, effect, endpoint_index, bindings):
        endpoint = (effect["primary"], *effect["diagnostics"])[endpoint_index]
        support = endpoint["annotation_support"]["changed_equal_work"]
        overall = self.overall.report()
        if (overall["pairs"] != support["anchored_endpoint_pairs"] or overall["sequences"] != endpoint["contributing_sequences"]
                or dict(self.terminal_transitions) != endpoint["identity_transitions"]):
            raise ValueError("Road wait path census does not match the verified effect denominator and transitions")
        _verify_groups(self.overall.groups, endpoint["identity"])
        by_sequence = {}
        for sequence, counts in self.by_sequence.items():
            _verify_groups(counts, endpoint["by_sequence"][sequence]["identity"])
            by_sequence[sequence] = {"pairs": sum(counts.values()), "groups": _ordered_counts(counts, TERMINAL_GROUPS)}
        for effect_name, path_names in EFFECT_CROPS.items():
            counts = sum((self.by_origin_crop[name].groups for name in path_names), Counter())
            _verify_groups(counts, endpoint["by_origin_crop_transition"][effect_name])

        offsets = (*map(str, range(self.endpoint_offset + 1)), "not_observed")
        return {
            "protocol": PROTOCOL, "scope": effect["scope"], "evidence_status": effect["evidence_status"],
            "server_validation": effect["server_validation"], "reference_policy": effect["comparison"]["reference_policy"],
            "endpoint_index": endpoint_index, "endpoint": endpoint["endpoint"], "bindings": bindings,
            "annotation_support": endpoint["annotation_support"], "origins": endpoint["origins"], "identity_status": endpoint["status"],
            "overall": overall, "by_sequence": by_sequence,
            "identity_recurrence": self.recurrence.report(overall["pairs"]),
            "by_origin_crop": {key: value.report() for key, value in self.by_origin_crop.items()},
            "by_prefix_input": {key: value.report() for key, value in self.by_prefix_input.items()},
            "by_first_difference_order": {key: value.report() for key, value in self.by_first_difference_order.items()},
            "arms": {key: value.report(offsets) for key, value in self.arms.items()},
            "first_crop_difference_offsets": _ordered_counts(self.first_crop_difference, offsets),
            "first_same_id_difference_offsets": _ordered_counts(self.first_same_id_difference, offsets),
            "terminal_transitions": dict(self.terminal_transitions),
        }


def path_audit_index(reports, effect, bindings):
    """Bind separately interpreted endpoint reports to one verified source."""
    endpoints = []
    for report, markdown in reports:
        endpoints.append({
            "endpoint_index": report["endpoint_index"], "endpoint": report["endpoint"],
            "pairs": report["overall"]["pairs"], "sequences": report["overall"]["sequences"],
            "identity_status": report["identity_status"],
            "report_content_sha256": sha256(json_line(report).encode("utf-8")).hexdigest(),
            "markdown_sha256": sha256(markdown.encode("utf-8")).hexdigest(),
        })
    index = {"protocol": INDEX_PROTOCOL, "scope": effect["scope"], "bindings": bindings,
             "evidence_status": effect["evidence_status"], "server_validation": effect["server_validation"],
             "endpoints": endpoints}
    lines = ["# 登记终点的身份轨迹统计", "", f"{index['evidence_status']} · {index['server_validation']}", "",
             "同一份已核对的见证生成以下报告。不同登记终点可能共享目标和窗口，请逐项读取分母。", "",
             "| 登记终点 | 原生帧偏移 | 合格配对 | 视频序列 |",
             "| --- | ---: | ---: | ---: |"]
    for row in endpoints:
        number = row["endpoint_index"]
        name = "主终点" if number == 0 else f"诊断 {number}"
        lines.append(f"| [{name}](endpoint-{number}/path-audit.md) | {row['endpoint']['offset']} | {row['pairs']} | {row['sequences']} |")
    lines.extend(["", "[索引 JSON](index.json)", ""])
    return index, "\n".join(lines)
