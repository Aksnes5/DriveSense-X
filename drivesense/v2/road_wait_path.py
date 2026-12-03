"""Summarize observed original-ID trajectories through a verified road wait intervention."""

from dataclasses import dataclass

from .road_wait_cases import identity_case_group, identity_state
from .road_wait_intervention import POLICIES
from .road_wait_witness import ANNOTATION_PAIR_FIELD


_ORIGIN_CROP = {(False, True): "gained", (True, False): "lost", (True, True): "both", (False, False): "neither"}
_KNOWN_PREFIX = {(False, False): "all_trusted", (True, False): "coverage_gap", (False, True): "visibility_gap",
                 (True, True): "both_known_gaps"}
ORIGIN_CROPS = (*_ORIGIN_CROP.values(), "no_unique_link")
PREFIX_INPUTS = ("endpoint_only", *_KNOWN_PREFIX.values(), "annotation_unknown")
TERMINAL_STATES = ("same_id", "confirmed_new_id", "different_existing_id", "tentative", "unassigned", "below_tracker_threshold")
TRAJECTORIES = ("never_confirmed", "terminal_only", "preserved_after_first", "confirmed_then_lost", "confirmed_again_at_terminal")


@dataclass(frozen=True)
class _Step:
    """Lookup tables shared by all eligible identities in one window."""

    annotation_known: bool
    visible: set[str]
    detections: dict[str, int]
    pairs: dict[str, dict]
    assigned_to: dict[str, dict[int, str]]
    crops: dict[str, set[int]]

    @classmethod
    def index(cls, source, branch):
        context = source["annotation_context"]
        trusted = set(source["trusted_annotation_identities"])
        detections = {token: index for index, (token, status) in enumerate(source["annotation_supervision"])
                      if status == "matched" and token in trusted}
        pairs = {pair[ANNOTATION_PAIR_FIELD]: pair for pair in branch["identity_pairs"]}
        assigned_to = {policy: {track: token for token, pair in pairs.items()
                                if (track := pair["tracker_outcomes"][policy].get("track_id")) is not None}
                       for policy in POLICIES}
        return cls(context["status"] == "known", {item["identity_sha256"] for item in context["objects"]},
                   detections, pairs, assigned_to, {policy: set(branch["arms"][policy]["encoded_crops"]) for policy in POLICIES})

    def assigned_to_other_pair(self, policy, token, predecessor):
        return self.assigned_to[policy].get(predecessor) not in (None, token)


def _prefix_input(prefix, token):
    if not prefix:
        return "endpoint_only"
    if any(not frame.annotation_known for frame in prefix):
        return "annotation_unknown"
    coverage_gap = any(token in frame.visible and token not in frame.detections for frame in prefix)
    visibility_gap = any(token not in frame.visible for frame in prefix)
    return _KNOWN_PREFIX[coverage_gap, visibility_gap]


def _arm(frames, pairs, policy, token, predecessor):
    states = [pair[policy] if pair is not None else None for pair in pairs]
    first = next((offset for offset, state in enumerate(states) if state == "same_id"), None)
    after_first = states[first + 1:] if first is not None else ()
    lost_at_endpoint = first is not None and states[-1] != "same_id"
    if first is None:
        trajectory = "never_confirmed"
    elif first == len(states) - 1:
        trajectory = "terminal_only"
    elif lost_at_endpoint:
        trajectory = "confirmed_then_lost"
    elif any(state not in (None, "same_id") for state in after_first):
        trajectory = "confirmed_again_at_terminal"
    else:
        trajectory = "preserved_after_first"
    return {"terminal_state": identity_state(pairs[-1], policy), "first_same_id_offset": first,
            "reconnected_then_lost": lost_at_endpoint, "same_id_trajectory": trajectory,
            "unobserved_after_first_same_id": None in after_first,
            "prior_id_on_other_pair": any(frame.assigned_to_other_pair(policy, token, predecessor) for frame in frames)}


def _pair_summary(frames, pair):
    token, predecessor = pair[ANNOTATION_PAIR_FIELD], pair["predecessor"]
    terminal = frames[-1]
    if not terminal.annotation_known or token not in terminal.visible or token not in terminal.detections:
        raise ValueError("Road wait path requires a visible and trusted terminal identity pair")

    pairs, crop_membership = [], []
    for frame in frames:
        index, observed = frame.detections.get(token), frame.pairs.get(token)
        if ((index is None) != (observed is None) or observed is not None
                and (observed["predecessor"] != predecessor or observed["detection_index"] != index)):
            raise ValueError("Road wait path trusted links disagree with the frozen predecessor receipts")
        pairs.append(observed)
        crop_membership.append(tuple(index in frame.crops[policy] for policy in POLICIES) if index is not None else None)

    first_crop_difference = next((offset for offset, crops in enumerate(crop_membership)
                                  if crops is not None and crops[0] != crops[1]), None)
    first_same_id_difference = next((offset for offset, observed in enumerate(pairs)
                                     if observed is not None and (observed[POLICIES[0]] == "same_id")
                                     != (observed[POLICIES[1]] == "same_id")), None)
    return {
        "group": identity_case_group(*(pair[policy] for policy in POLICIES)),
        "origin_crop": _ORIGIN_CROP.get(crop_membership[0], "no_unique_link"),
        "prefix_input": _prefix_input(frames[:-1], token),
        "first_crop_difference_offset": first_crop_difference,
        "first_same_id_difference_offset": first_same_id_difference,
        "arms": {policy: _arm(frames, pairs, policy, token, predecessor) for policy in POLICIES},
    }


class PairPathWindow:
    """Share frame indexes and pair summaries between endpoints of one origin."""

    def __init__(self, origin, native_steps):
        self.origin, self.native_steps = origin, native_steps
        self._frames, self._summaries = [], {}

    def summarize(self, pairs, endpoint_offset):
        steps = self.origin["steps"]
        if (type(endpoint_offset) is not int or endpoint_offset < 0 or endpoint_offset >= len(self.native_steps)
                or endpoint_offset >= len(steps) or self.origin["current_effective_input_changed"] is not True
                or steps[endpoint_offset]["equal_work_so_far"] is not True):
            raise ValueError("Road wait paths require a materialized, changed-input and equal-work window through the endpoint")
        count = endpoint_offset + 1
        for index in range(len(self._frames), count):
            self._frames.append(_Step.index(self.native_steps[index], steps[index]))
        frames = self._frames[:count]
        summaries = self._summaries.setdefault(endpoint_offset, {})
        for pair in pairs:
            token = pair[ANNOTATION_PAIR_FIELD]
            if frames[-1].pairs.get(token) != pair:
                raise ValueError("Road wait path requires a visible and trusted terminal identity pair")
            if token not in summaries:
                summaries[token] = _pair_summary(frames, pair)
            yield summaries[token]


def summarize_pair_paths(origin, native_steps, *, pairs, endpoint_offset):
    """Yield summaries for the caller's registered endpoint pairs."""
    return PairPathWindow(origin, native_steps).summarize(pairs, endpoint_offset)


def summarize_pair_path(origin, native_steps, *, pair, endpoint_offset):
    """Describe recorded confirmations without imputing losses across missing pairs."""
    return next(summarize_pair_paths(origin, native_steps, pairs=(pair,), endpoint_offset=endpoint_offset))
