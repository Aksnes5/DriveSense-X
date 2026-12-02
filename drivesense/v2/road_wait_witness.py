"""Verify the native frame and identity receipts behind a road wait intervention."""

import json
from collections import defaultdict, deque
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import file_name, json_line
from ..learning.contract import sha256_string
from .road_wait_intervention import POLICIES, PROTOCOL, InterventionTotals
from .temporal import MISSING_REASONS


CONTROL_FIELDS = ("budgets", "rollout_frames", "reserve_ms", "vru_reserve", "vru_wait_cap",
                  "vru_wait_max_gap_seconds", "seed", "optimizer", "expansion_limit")
REPLAY_HASH_FIELDS = ("detection_cache_sha256", "cache_pin_sha256", "index_sha256")
REPLAY_THRESHOLD_FIELDS = ("minimum_iou", "identity_margin")
SYNTHETIC = "SYNTHETIC_CONTRACT_ONLY"


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Road wait evidence contains duplicate JSON keys")
    return obj


def _invalid_number(value):
    raise ValueError(f"Road wait evidence contains a nonfinite number: {value}")


def _parse_float(token):
    value = float(token)
    if not isfinite(value):
        _invalid_number(token)
    return value


def json_object(raw):
    result = json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number, parse_float=_parse_float)
    if not isinstance(result, dict):
        raise ValueError("Road wait evidence requires JSON objects")
    return result


def whole_number(value, minimum=0):
    return type(value) is int and value >= minimum


def finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


def validate_scope(scope):
    if (not isinstance(scope, dict) or scope.keys() != {"role", "sequences", "policy_sha256"}
            or scope["role"] not in ("development", "synthetic") or not sha256_string(scope["policy_sha256"])
            or not isinstance(scope["sequences"], list) or not scope["sequences"]):
        raise ValueError("Register a development sequence scope or an explicitly synthetic one")
    names = [file_name(name, "road wait sequence") for name in scope["sequences"]]
    if names != sorted(names) or len({name.casefold() for name in names}) != len(names):
        raise ValueError("Road wait scope requires a sorted unique sequence list")


def comparison_contract(metadata):
    controls, replay = metadata["controls"], metadata["replay"]
    context = metadata.get("road_context")
    return {**{key: controls[key] for key in CONTROL_FIELDS}, "max_features": controls["tracker"]["max_features"],
            "reference_policy": metadata["reference_policy"],
            **{key: replay[key] for key in (*REPLAY_HASH_FIELDS, *REPLAY_THRESHOLD_FIELDS)},
            "appearance_sha256": replay["input_contract"]["appearance_sha256"],
            "checkpoint_sha256": metadata["checkpoint"]["sha256"], "cost_profile_sha256": metadata["cost_profile"]["sha256"],
            "road_context_sha256": sha256(json_line(context).encode("utf-8")).hexdigest() if context is not None else None}


def _indices(value, bound):
    if (not isinstance(value, list) or not all(whole_number(index) and index < bound for index in value)
            or len(set(value)) != len(value)):
        raise ValueError("Road wait actions require unique current detector indices")
    return set(value)


def _endpoint(outcome, predecessor):
    state = outcome["state"]
    if state in ("confirmed", "tentative"):
        if (outcome["assignment"] not in ("new", "matched") or not whole_number(outcome["track_id"], 1)
                or outcome["assignment"] == "new" and outcome["track_id"] == predecessor):
            raise ValueError("Road wait assignment is missing the assigned track")
        if state == "confirmed":
            return "same_id" if outcome["track_id"] == predecessor else "different_id"
    elif state not in ("unassigned", "below_tracker_threshold") or set(outcome) != {"state"}:
        raise ValueError("Invalid road wait assignment state")
    return state


def _verify_steps(record, controls):
    steps = record["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("Road wait origin is missing its current frame")
    anchors = record["confirmed_unique_predecessors"]
    if (not whole_number(anchors) or not whole_number(record["ambiguous_predecessor_identities"])
            or not sha256_string(record["pre_intervention_state_sha256"])
            or not sha256_string(record["identity_supervision_sha256"])
            or set(record["current_branch_state_sha256"]) != set(POLICIES)
            or not all(sha256_string(value) for value in record["current_branch_state_sha256"].values())
            or not all(type(record[key]) is bool for key in ("current_effective_input_changed", "current_crop_set_changed",
                                                             "current_missing_reason_changed"))):
        raise ValueError("Invalid pre-intervention identity or tracker state digest")
    previous = set()
    anchor_gaps = {}
    equal = True
    for offset, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError("Each road wait step must carry a structured frame receipt")
        frame = step["frame_index"]
        budget = step["crop_budget"]
        if (not whole_number(step["offset"]) or step["offset"] != offset or not whole_number(frame)
                or not finite_number(step["timestamp"]) or step["timestamp"] < 0
                or not all(sha256_string(step[key]) for key in ("detector_input_sha256", "identity_supervision_sha256"))
                or budget != controls["budgets"][frame % len(controls["budgets"])]
                or not all(finite_number(value) for value in budget.values())):
            raise ValueError("Invalid native frame identity, budget or offset in road wait witness")
        coverage = step["identity_coverage"]
        if not isinstance(coverage, dict) or not all(whole_number(value) for value in coverage.values()):
            raise ValueError("Road wait identity counts must be nonnegative integers")
        detector_count, trusted, common = (coverage[key] for key in ("detector_rows", "trusted_unique_detector_rows",
                                                                     "common_anchored_opportunities"))
        pairs = step["identity_pairs"]
        if (not isinstance(pairs, list) or not all(isinstance(item, dict) for item in pairs)
                or sum(value for key, value in coverage.items() if key.startswith("proposal_")) != detector_count
                or trusted + 2 * coverage["duplicate_trusted_identities"] > coverage.get("proposal_matched", 0)
                or common != len(pairs) or common + coverage["trusted_detector_rows_without_anchor"] != trusted
                or common + coverage["predecessors_without_trusted_detection"] != anchors):
            raise ValueError("Road wait detector and common identity denominators disagree")
        arms = step["arms"]
        if not isinstance(arms, dict) or arms.keys() != set(POLICIES) or not all(isinstance(arm, dict) for arm in arms.values()):
            raise ValueError("Road wait witness requires exactly the two registered policies")
        encoded = {}
        for policy, arm in arms.items():
            encoded[policy] = _indices(arm["encoded_crops"], detector_count)
            revoked = _indices(arm["revoked_at_dispatch"], detector_count)
            omitted = _indices(arm["budget_omissions"], detector_count)
            advanced = _indices(arm["wait_promotions"], detector_count)
            if (encoded[policy] & (revoked | omitted) or not advanced <= encoded[policy]
                    or len(encoded[policy]) > controls["max_features"] or arm["planner_reason"].startswith("fallback_")):
                raise ValueError("Road wait dispatch does not match the recorded workload")
            for track, index, reason in arm["scorer_missing_reasons"]:
                if (not whole_number(track, 1) or not whole_number(index) or index >= detector_count
                        or index in encoded[policy] or reason not in MISSING_REASONS[1:]):
                    raise ValueError("Invalid omitted appearance input to the road wait scorer")
        same_count = len(encoded["static"]) == len(encoded["bounded-wait"])
        equal = equal and same_count
        if step["equal_work_this_frame"] is not same_count or step["equal_work_so_far"] is not equal:
            raise ValueError("Road wait equal-work flag disagrees with actual dispatched crop counts")
        if offset == 0:
            crop_change = encoded["static"] != encoded["bounded-wait"]
            changed = crop_change or arms["static"]["scorer_missing_reasons"] != arms["bounded-wait"]["scorer_missing_reasons"]
            if (record["current_crop_set_changed"] is not crop_change or record["current_effective_input_changed"] is not changed
                    or not changed and len(set(record["current_branch_state_sha256"].values())) != 1):
                raise ValueError("Road wait exposure disagrees with the recorded first actions")
        _indices([item["detection_index"] for item in pairs], detector_count)
        predecessors = {item["predecessor"] for item in pairs}
        if len(predecessors) != len(pairs) or not all(whole_number(value, 1) for value in predecessors):
            raise ValueError("Duplicate or invalid pre-intervention identity anchor")
        assigned_tracks = {policy: set() for policy in POLICIES}
        for item in pairs:
            anchor, outcomes = item["predecessor"], item["tracker_outcomes"]
            if (item["class"] not in TRACK_CLASSES or type(item["prior_tracker_gap"]) is not bool
                    or anchor_gaps.setdefault(anchor, item["prior_tracker_gap"]) != item["prior_tracker_gap"]
                    or item["previous_shared_input_without_trusted_detection"] is not (offset > 0 and anchor not in previous)
                    or not isinstance(outcomes, dict) or outcomes.keys() != set(POLICIES)
                    or any(not isinstance(outcomes[policy], dict) or item[policy] != _endpoint(outcomes[policy], anchor) for policy in POLICIES)
                    or not changed and outcomes["static"] != outcomes["bounded-wait"]):
                raise ValueError("Road wait identity attribution disagrees with the tracker receipts")
            for policy, outcome in outcomes.items():
                if (track := outcome.get("track_id")) is not None:
                    if track in assigned_tracks[policy]:
                        raise ValueError("Road wait branch assigned the same track twice on one frame")
                    assigned_tracks[policy].add(track)
        if len(anchor_gaps) > anchors:
            raise ValueError("Road wait follow-up refers to more identities than the frozen anchor set")
        previous = predecessors


def _verify_window(pending, comparison):
    record, *following = pending
    horizon = comparison["rollout_frames"]
    current = record["steps"][0]
    native = [current]
    boundary = "complete" if len(following) == horizon else "sequence_tail"
    for next_record in following:
        new, prior = next_record["steps"][0], native[-1]
        dt = new["timestamp"] - prior["timestamp"]
        if new["frame_index"] != prior["frame_index"] + 1 or dt > comparison["vru_wait_max_gap_seconds"] + 1e-9:
            boundary = "native_gap"
            break
        native.append(new)
    expected = native if record["current_effective_input_changed"] else native[:1]
    if (record["requested_future_frames"] != horizon or type(record["requested_future_frames"]) is not int
            or record["available_future_frames"] != len(native) - 1 or type(record["available_future_frames"]) is not int
            or record["native_window_boundary"] != boundary or len(record["steps"]) != len(expected)):
        raise ValueError("Road wait follow-up or censoring disagrees with the common native timeline")
    fields = ("frame_index", "timestamp", "detector_input_sha256", "identity_supervision_sha256", "crop_budget")
    for step, source in zip(record["steps"], expected, strict=True):
        if any(step[key] != source[key] for key in fields):
            raise ValueError("Road wait continuation did not use the matching shared native input")


def verify_witness(path, report, comparison, consume):
    """Stream a bound witness. Publish downstream results only after this returns."""
    scope = report["scope"]
    validate_scope(scope)
    reported = comparison_contract(report)
    if (report["protocol"] != PROTOCOL or reported != comparison
            or any(type(reported[key]) is not int for key in ("rollout_frames", "max_features", "vru_reserve", "vru_wait_cap",
                                                               "seed", "expansion_limit"))
            or not all(finite_number(reported[key]) for key in ("reserve_ms", "vru_wait_max_gap_seconds", *REPLAY_THRESHOLD_FIELDS))
            or any(not all(finite_number(value) for value in budget.values()) for budget in reported["budgets"])
            or report["common_continuation_policy"] != comparison["reference_policy"]
            or report["control"] != "same_preintervention_tracker_state"
            or report["budget_mode"] != "declared_remaining_ms_by_native_index_modulo_schedule"
            or report["appearance_mode"] != "memoized_fixed_rgb_single_crop_no_latency_measurement"
            or (scope["role"] == "synthetic") != (report.get("evidence_status") == SYNTHETIC)
            or report["replay"]["role"] != scope["role"] or report["replay"]["split_policy_sha256"] != scope["policy_sha256"]
            or report["replay"]["observation_policy"] != "selective"
            or not sha256_string(report["frame_witness_sha256"])):
        raise ValueError("Road wait report lacks the registered replay contract or a bound frame witness")
    manifest = {k: v for k, v in report.items() if k not in ("summary", "by_sequence", "reference_anchor_audit", "frame_witness_sha256")}
    digest = sha256()
    total, sequences = InterventionTotals(), defaultdict(InterventionTotals)
    horizon = comparison["rollout_frames"]
    pending = deque()
    sequence, native, footer = None, None, None

    def flush_one():
        _verify_window(pending, comparison)
        pending.popleft()

    with Path(path).open("rb") as witness:
        raw = witness.readline()
        digest.update(raw)
        if json_line(json_object(raw)) != json_line({"kind": "manifest", **manifest}):
            raise ValueError("Road wait report and witness manifest differ")
        for raw in witness:
            digest.update(raw)
            row = json_object(raw)
            if footer is not None:
                raise ValueError("Unexpected records after road wait witness completion")
            if row["kind"] == "complete":
                footer = row
                continue
            if row["kind"] != "origin" or not whole_number(row["frame_index"]) or row["sequence"] not in scope["sequences"]:
                raise ValueError("Unexpected or out-of-scope road wait origin")
            if row["sequence"] != sequence:
                while pending:
                    flush_one()
                sequence, native = row["sequence"], None
                if sequence in sequences:
                    raise ValueError("Road wait witness returned to a completed sequence")
            _verify_steps(row, comparison)
            current = row["steps"][0]
            if (current["frame_index"] != row["frame_index"] or native is not None
                    and (current["frame_index"] <= native["frame_index"] or current["timestamp"] <= native["timestamp"])):
                raise ValueError("Road wait origins must follow native frame order exactly once")
            native = current
            pending.append(row)
            if len(pending) > horizon:
                flush_one()
            total.add(row)
            sequences[sequence].add(row)
            consume(row)
    while pending:
        flush_one()
    if digest.hexdigest() != report["frame_witness_sha256"]:
        raise ValueError("Road wait witness bytes differ from the recorded SHA-256")
    if (set(sequences) != set(scope["sequences"]) or json_line(footer) != json_line({"kind": "complete", **total.report()})
            or json_line(report["summary"]) != json_line(total.report())
            or json_line(report["by_sequence"]) != json_line({seq: ledger.report() for seq, ledger in sequences.items()})):
        raise ValueError("Road wait witness is incomplete or its aggregate counts disagree")
