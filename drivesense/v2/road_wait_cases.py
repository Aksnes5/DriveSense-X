"""Select reproducible explanatory cases from verified road wait windows."""

from dataclasses import dataclass, field
from hashlib import sha256

from ..datasets.common import json_line
from .road_wait_context import annotation_population


GROUPS = (
    "gained_same_id", "lost_same_id", "kept_same_id_in_both", "lost_same_id_in_both",
    "visible_without_trusted_detector", "trusted_without_anchored_pair",
)
MAX_CASES_PER_GROUP = 8
SELECTION_POLICY = "sequence_first_sha256_v1"
_PAIR_GROUP = dict(zip(((False, True), (True, False), (True, True), (False, False)), GROUPS[:4], strict=True))


def identity_case_group(static, wait):
    return _PAIR_GROUP[static == "same_id", wait == "same_id"]


def identity_state(pair, policy):
    state = pair[policy]
    if state == "different_id":
        return "confirmed_new_id" if pair["tracker_outcomes"][policy]["assignment"] == "new" else "different_existing_id"
    return state


@dataclass(frozen=True)
class CaseCandidate:
    group: str
    sequence: str
    origin_frame_index: int
    target_frame_index: int
    identity_sha256: str
    origin: dict = field(repr=False, compare=False)
    native_steps: tuple = field(repr=False, compare=False)

    @property
    def key(self):
        return self.sequence, self.origin_frame_index, self.target_frame_index, self.identity_sha256


def _rank(domain, *parts):
    return sha256(json_line([domain, *parts]).encode("utf-8")).hexdigest(), *parts


def _keep_best(entries, rank, candidate, limit):
    if len(entries) < limit or rank < entries[-1][0]:
        entries.append((rank, candidate))
        entries.sort(key=lambda item: item[0])
        del entries[limit:]


class _GroupSelection:
    def __init__(self, limit):
        self.limit = limit
        self.eligible = 0
        self.supporting_sequences = 0
        self.sequence_rank = None
        self.current_best = None
        self.best_per_sequence = []
        self.best_overall = []

    def add(self, candidate):
        rank = _rank("road-wait-case-v1", candidate.group, *candidate.key)
        self.eligible += 1
        if self.current_best is None or self.current_best[1].sequence != candidate.sequence:
            if self.current_best is not None:
                _keep_best(self.best_per_sequence, self.sequence_rank, self.current_best[1], self.limit)
            self.supporting_sequences += 1
            self.sequence_rank = _rank("road-wait-case-sequence-v1", candidate.group, candidate.sequence)
            self.current_best = rank, candidate
        elif rank < self.current_best[0]:
            self.current_best = rank, candidate
        _keep_best(self.best_overall, rank, candidate, self.limit)

    def selected(self):
        distinct = self.best_per_sequence.copy()
        if self.current_best is not None:
            _keep_best(distinct, self.sequence_rank, self.current_best[1], self.limit)
        selected = {candidate.key: candidate for _, candidate in distinct}
        for _, candidate in self.best_overall:
            if len(selected) >= self.limit:
                break
            selected.setdefault(candidate.key, candidate)
        return tuple(selected.values())


class CaseSelector:
    """Count all eligible cases and retain at most two shortlists per group.

    `observe` receives verified witness windows in contiguous sequence blocks.
    Ranks use SHA-256 of the repository's UTF-8 JSON line representation, then
    the ordered fields as a tie-break. The sequence key contains the group
    and sequence. The case key additionally contains origin, target and
    annotation identity digest. Take the best case from each retained sequence
    first, then fill remaining slots by overall case rank.
    """

    def __init__(self, endpoint, limit=1):
        if type(limit) is not int or not 1 <= limit <= MAX_CASES_PER_GROUP:
            raise ValueError(f"Choose 1 to {MAX_CASES_PER_GROUP} road wait cases per group")
        self.endpoint = endpoint
        self.limit = limit
        self._groups = {group: _GroupSelection(limit) for group in GROUPS}
        self._outside_cohort = 0

    def observe(self, origin, native_steps):
        offset = self.endpoint.offset
        if offset >= len(native_steps):
            return
        native = native_steps[offset]
        visible, trusted, _ = annotation_population(native, self.endpoint.category, self.endpoint.annotation_slice)
        if visible is None:
            return

        def add(group, token):
            self._groups[group].add(CaseCandidate(group, origin["sequence"], origin["frame_index"],
                                                  native["frame_index"], token, origin, native_steps))

        for token in visible - trusted:
            add("visible_without_trusted_detector", token)

        if not origin["current_effective_input_changed"] or not origin["steps"][offset]["equal_work_so_far"]:
            return
        pairs = {pair["annotation_identity_sha256"]: pair for pair in origin["steps"][offset]["identity_pairs"]}
        for token in trusted:
            pair = pairs.get(token)
            if pair is None:
                add("trusted_without_anchored_pair", token)
            elif not self.endpoint.matches(pair):
                self._outside_cohort += 1
            else:
                add(identity_case_group(pair["static"], pair["bounded-wait"]), token)

    def selected(self):
        return tuple(candidate for group in self._groups.values() for candidate in group.selected())

    def report(self):
        return {
            "endpoint": self.endpoint.report(), "cases_per_group": self.limit, "selection_policy": SELECTION_POLICY,
            "groups": {name: {"eligible_cases": group.eligible, "supporting_sequences": group.supporting_sequences,
                              "selected_cases": len(group.selected())} for name, group in self._groups.items()},
            "diagnostics": {"trusted_in_pair_outside_endpoint_cohort": self._outside_cohort},
        }
