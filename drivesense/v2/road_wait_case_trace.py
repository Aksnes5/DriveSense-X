"""Project verified road-wait receipts into one selected identity's native timeline."""

from hashlib import sha256

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import file_name, json_line
from ..detectors import COCO_TO_BDD
from ..learning.contract import sha256_string
from .road_wait_cases import GROUPS, identity_case_group
from .road_wait_context import METADATA_FIELDS
from .road_wait_intervention import POLICIES
from .road_wait_witness import ANNOTATION_PAIR_FIELD


TRACE_LIMITS = (
    "not_in_visible_population_does_not_resolve_occlusion_or_absence",
    "no_trusted_match_does_not_establish_detector_miss",
    "native_source_rows_do_not_supply_unmaterialized_branch_actions",
    "linked_crop_and_memory_receipts_do_not_establish_causal_mechanism",
    "memory_events_are_witness_receipts_not_independently_replayed",
    "absence_of_recorded_other_pairs_does_not_exclude_cross_target_assignment",
    "crop_budgets_and_native_timestamps_are_not_measured_latency",
    "tracker_ids_are_local_to_the_comparison",
)
_TRACK_MEMORY_ACTIONS = frozenset(("pending_track_deleted", "pending_expired", "pending_missed"))
_DETECTION_MEMORY_ACTIONS = frozenset((
    "direct_write", "pending_conflict", "write_rejected", "pending_superseded", "pending_staged", "pending_committed",
    "pending_admission_rejected", "initial_write",
))
_SOURCE_FIELDS = ("annotation_context", "annotation_supervision", "trusted_annotation_identities", "crop_budget",
                  "frame_index", "timestamp", "detector_input_sha256", "identity_supervision_sha256", "cache_frame_sha256")


def _locator(*fields):
    return sha256(json_line(["drivesense-road-wait-case-location-v1", *fields]).encode("utf-8")).hexdigest()


def _visible(step, token):
    return next((item for item in step["annotation_context"]["objects"] if item["identity_sha256"] == token), None)


def _pair(step, token):
    return next((item for item in step["identity_pairs"] if item[ANNOTATION_PAIR_FIELD] == token), None) if step else None


def _detector(step, token, ground_truth, mapping):
    supervision = step["annotation_supervision"]
    rows = [index for index, (identity, status) in enumerate(supervision) if identity == token and status == "matched"]
    unique = len(rows) == 1
    if (unique != (token in step["trusted_annotation_identities"])
            or rows and (mapping == "outside_configured_class_space" or ground_truth == "unknown")):
        raise ValueError("Selected road identity disagrees with detector trust or the verified class mapping")
    if ground_truth == "unknown":
        state = "unknown_ground_truth"
    elif unique:
        state = "trusted_unique"
    elif rows:
        state = "duplicate_matches"
    elif ground_truth == "not_in_visible_population":
        state = "not_in_visible_population"
    else:
        state = "outside_configured_class_space" if mapping == "outside_configured_class_space" else "no_trusted_match"
    return {"state": state, "rows": len(supervision), "category_mapping": mapping,
            "detection_index": rows[0] if unique else None, "matched_indices": rows}


def _memory_events(arm, index, anchor, tracker_outcome):
    events = []
    for event in arm["memory_events"]:
        if not isinstance(event, dict):
            raise ValueError("Invalid road wait memory event receipt")
        row = event.get("detection_index")
        track = event.get("track_id")
        if index is not None and row == index:
            if tracker_outcome is not None and tracker_outcome.get("track_id") != track:
                raise ValueError("Road wait memory receipt disagrees with the paired detection assignment")
            link = "trusted_detection"
            actions = _DETECTION_MEMORY_ACTIONS
        elif anchor is not None and track == anchor and row is None:
            link = "frozen_predecessor"
            actions = _TRACK_MEMORY_ACTIONS
        else:
            continue
        action = event.get("action")
        if (type(track) is not int or track < 1 or "detection_index" not in event or row is not None and type(row) is not int
                or not isinstance(action, str) or action not in actions):
            raise ValueError("Selected road identity has an invalid memory event receipt")
        events.append({"track_id": track, "detection_index": row, "action": action, "link": link})
    return events


def _frozen_id_at_other_pair(pairs, policy, token, anchor):
    if anchor is None:
        return None
    for pair in pairs:
        other = pair[ANNOTATION_PAIR_FIELD]
        outcome = pair["tracker_outcomes"][policy]
        if other != token and outcome.get("track_id") == anchor:
            return {"identity_sha256": other, "category": pair["class"], "detection_index": pair["detection_index"],
                    "state": outcome["state"], "assignment": outcome["assignment"]}
    return None


def _arm(arm, policy, index, pair, anchor, other_pair):
    tracker_outcome = pair["tracker_outcomes"][policy] if pair is not None else None
    return {
        "encoded_crop_count": len(arm["encoded_crops"]),
        "crop_encoded": index in arm["encoded_crops"] if index is not None else None,
        "budget_omission": index in arm["budget_omissions"] if index is not None else None,
        "wait_promotion": index in arm["wait_promotions"] if index is not None else None,
        "revoked_at_dispatch": index in arm["revoked_at_dispatch"] if index is not None else None,
        "identity_endpoint": pair[policy] if pair is not None else None,
        "tracker_outcome": {key: tracker_outcome[key] for key in ("state", "track_id", "assignment") if key in tracker_outcome}
        if tracker_outcome is not None else None,
        "frozen_id_at_other_pair": other_pair,
        "memory_events": _memory_events(arm, index, anchor, tracker_outcome),
        "scorer_missing_reasons": [reason for track, row, reason in arm["scorer_missing_reasons"]
                                   if track == anchor and row == index and anchor is not None and index is not None],
    }


def _frame(sequence_token, offset, source, branch, token, pair, anchor, mapping):
    context = source["annotation_context"]
    frame_index = source["frame_index"]
    name = file_name(context["frame_name"], "road wait case frame")
    item = _visible(source, token)
    visibility = "unknown" if context["status"] == "unknown" else "visible" if item else "not_in_visible_population"
    truth = {"state": visibility, "strata": list(item["strata"]) if item else None,
             "attributes": {key: context["attributes"][key] for key in METADATA_FIELDS if key in context["attributes"]}}
    detector = _detector(source, token, visibility, mapping)
    index = detector["detection_index"]
    if branch is not None and anchor is not None and index is not None and pair is None:
        raise ValueError("Selected road identity is missing its frozen predecessor comparison")
    source_budget = source["crop_budget"]
    trace = {"state": "not_materialized", "equal_work_this_frame": None, "equal_work_so_far": None,
             "crop_budget": {key: source_budget[key] for key in ("planning_ms", "dispatch_ms")},
             "anchored_pair": None, "previous_shared_input_without_trusted_detection": None, "arms": None}
    if branch is not None:
        arms = {policy: _arm(branch["arms"][policy], policy, index, pair, anchor,
                             _frozen_id_at_other_pair(branch["identity_pairs"], policy, token, anchor)) for policy in POLICIES}
        trace.update(state="origin_intervention" if offset == 0 else "common_policy_continuation",
                     equal_work_this_frame=branch["equal_work_this_frame"], equal_work_so_far=branch["equal_work_so_far"],
                     anchored_pair=pair is not None,
                     previous_shared_input_without_trusted_detection=pair["previous_shared_input_without_trusted_detection"]
                     if pair is not None else None,
                     arms=arms)
    return {"offset": offset, "frame_index": frame_index, "frame_name": name,
            "frame_sha256": _locator(sequence_token, frame_index, name), "timestamp": source["timestamp"],
            **{key: source[key] for key in ("detector_input_sha256", "identity_supervision_sha256", "cache_frame_sha256")},
            "ground_truth": truth, "detector": detector, "branch": trace}


def _observed_differences(frames):
    first_crop = first_identity = None
    first_encoded = dict.fromkeys(POLICIES)
    for frame in frames:
        arms = frame["branch"]["arms"]
        if arms is None:
            continue
        offset = frame["offset"]
        crop = [arms[policy]["crop_encoded"] for policy in POLICIES]
        identity = [arms[policy]["identity_endpoint"] for policy in POLICIES]
        if first_crop is None and None not in crop and crop[0] != crop[1]:
            first_crop = offset
        if first_identity is None and None not in identity and (identity[0] == "same_id") != (identity[1] == "same_id"):
            first_identity = offset
        for policy, encoded in zip(POLICIES, crop, strict=True):
            if encoded and first_encoded[policy] is None:
                first_encoded[policy] = offset
    return {"first_linked_crop_difference_offset": first_crop, "first_same_predecessor_difference_offset": first_identity,
            "first_linked_encoded_crop_offset": first_encoded}


def _endpoint_group(target, changed):
    if target["detector"]["state"] != "trusted_unique":
        return "visible_without_trusted_detector"
    branch = target["branch"]
    if not changed or branch["equal_work_so_far"] is not True:
        return None
    if not branch["anchored_pair"]:
        return "trusted_without_anchored_pair"
    return identity_case_group(*(branch["arms"][policy]["identity_endpoint"] for policy in POLICIES))


def build_case_trace(origin, native_steps, *, token, offset, group, detector_class_space=None):
    """Build one explanation through the endpoint using the verified native callback inputs.

    A native row at a later offset is the input to a *different* intervention. Its
    actions and tracker labels are never used here. The optional class space must
    come from the checked detection cache; the receipt alone lacks that contract.
    Frame hashes identify scoped locations, while cache-frame hashes bind inputs.
    An other-pair assignment appears only when this arm records the frozen ID on
    a different verified pair. It does not enumerate assignments outside pairs.
    """
    if not sha256_string(token) or type(offset) is not int or offset < 0:
        raise ValueError("A road wait case needs a hashed identity and a nonnegative native offset")
    if group not in GROUPS:
        raise ValueError("Unknown road wait case group")
    if detector_class_space not in (None, "bdd", "coco"):
        raise ValueError("Unknown verified detector class space for road wait case")
    changed, branch_steps = origin["current_effective_input_changed"], origin["steps"]
    if (offset >= len(native_steps) or len(native_steps) != origin["available_future_frames"] + 1
            or len(branch_steps) != (len(native_steps) if changed else 1)):
        raise ValueError("Road wait case has no complete native chronology with the selected endpoint")
    sequence = file_name(origin["sequence"], "road wait case sequence")
    sequence_token = _locator(sequence)
    selected = _visible(native_steps[offset], token)
    if selected is None:
        raise ValueError("A road wait case must end at a selected visible ground-truth identity")
    category = selected["category"]
    if category not in TRACK_CLASSES:
        raise ValueError("Road wait case category is outside the tracking label space")
    mapping = "unknown"
    if detector_class_space is not None:
        mapping = ("mapped" if detector_class_space == "bdd" or category in COCO_TO_BDD.values()
                   else "outside_configured_class_space")

    pairs = [_pair(step, token) for step in branch_steps[:offset + 1]]
    predecessor = anchor = None
    recorded = next(((at, pair) for at, pair in enumerate(pairs) if pair is not None), None)
    if recorded is not None:
        at, pair = recorded
        anchor = pair["predecessor"]
        predecessor = {"track_id": anchor, "prior_tracker_gap": pair["prior_tracker_gap"], "first_recorded_offset": at}
    frames = []
    for at, source in enumerate(native_steps[:offset + 1]):
        if (source["frame_index"] != origin["frame_index"] + at
                or (frames and source["timestamp"] <= frames[-1]["timestamp"])):
            raise ValueError("Road wait case native chronology has an unordered or omitted frame")
        branch, pair = (branch_steps[at], pairs[at]) if at < len(pairs) else (None, None)
        if (branch is not None and (branch["offset"] != at or any(branch[key] != source[key] for key in _SOURCE_FIELDS))
                or pair is not None and pair["predecessor"] != anchor):
            raise ValueError("Road wait case branch differs from its native input or frozen predecessor")
        frames.append(_frame(sequence_token, at, source, branch, token, pair, anchor, mapping))
    if group != _endpoint_group(frames[-1], changed):
        raise ValueError("Road wait case endpoint evidence disagrees with its selection group")
    return {"group": group, "sequence": sequence, "sequence_sha256": sequence_token, "identity_sha256": token,
            "category": category, "origin_frame_index": origin["frame_index"], "target_frame_index": frames[-1]["frame_index"],
            "target_offset": offset, "current_effective_input_changed": changed,
            "native_window_boundary": origin["native_window_boundary"], "frozen_predecessor": predecessor,
            "observed_differences": _observed_differences(frames), "evidence_limits": list(TRACE_LIMITS), "frames": frames}
