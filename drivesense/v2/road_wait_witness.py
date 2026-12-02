"""Verify the native frame and identity receipts behind a road wait intervention."""

import json
from collections import Counter, defaultdict, deque
from contextlib import closing, nullcontext
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ..cache_contract import validate_header
from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import file_name, json_line
from ..learning.contract import sha256_string
from ..learning.data import parse_sample
from ..learning.detector_supervision import identify_proposals, ignored_regions, proposal_frame_sha256, verify_frame_samples
from ..tracking import Detection
from .road_wait_context import METADATA_FIELDS, valid_annotation_stratum
from .road_wait_intervention import POLICIES, PROTOCOL, InterventionTotals
from .temporal import MISSING_REASONS


CONTROL_FIELDS = ("budgets", "rollout_frames", "reserve_ms", "vru_reserve", "vru_wait_cap",
                  "vru_wait_max_gap_seconds", "seed", "optimizer", "expansion_limit")
REPLAY_HASH_FIELDS = ("detection_cache_sha256", "cache_pin_sha256", "index_sha256")
REPLAY_THRESHOLD_FIELDS = ("minimum_iou", "identity_margin")
SYNTHETIC = "SYNTHETIC_CONTRACT_ONLY"
ANNOTATION_STEP_FIELDS = frozenset(("annotation_context", "annotation_supervision", "trusted_annotation_identities", "cache_frame_sha256"))
ANNOTATION_PAIR_FIELD = "annotation_identity_sha256"
SUPERVISION_STATUSES = frozenset(("matched", "ignored", "uncertain", "wrong_class", "false_positive"))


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
    contract = {**{key: controls[key] for key in CONTROL_FIELDS}, "max_features": controls["tracker"]["max_features"],
                "reference_policy": metadata["reference_policy"],
                **{key: replay[key] for key in (*REPLAY_HASH_FIELDS, *REPLAY_THRESHOLD_FIELDS)},
                "appearance_sha256": replay["input_contract"]["appearance_sha256"],
                "checkpoint_sha256": metadata["checkpoint"]["sha256"], "cost_profile_sha256": metadata["cost_profile"]["sha256"],
                "road_context_sha256": sha256(json_line(context).encode("utf-8")).hexdigest() if context is not None else None}
    if "annotation_context" in metadata:
        contract["annotation_context_sha256"] = sha256(json_line(metadata["annotation_context"]).encode("utf-8")).hexdigest()
    return contract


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


def _verify_annotation_step(step, *, annotated, coverage, pairs, anchor_to_token, token_to_anchor):
    fields = ANNOTATION_STEP_FIELDS & step.keys()
    pair_fields = [ANNOTATION_PAIR_FIELD in item for item in pairs]
    if not annotated:
        if fields or any(pair_fields):
            raise ValueError("Road wait annotation fields require a registered annotation context")
        return
    if fields != ANNOTATION_STEP_FIELDS or not all(pair_fields):
        raise ValueError("Road wait annotation evidence is incomplete")
    if step["cache_frame_sha256"] is not None and not sha256_string(step["cache_frame_sha256"]):
        raise ValueError("Invalid original cache frame fingerprint in the road wait witness")

    context = step["annotation_context"]
    if (not isinstance(context, dict) or context.keys() != {"frame_name", "width", "height", "status", "attributes", "objects"}
            or not whole_number(context["width"], 1) or not whole_number(context["height"], 1)
            or context["status"] not in ("known", "unknown") or not isinstance(context["objects"], list)
            or not isinstance(context["attributes"], dict)
            or any(key not in METADATA_FIELDS or not isinstance(value, str) or not valid_annotation_stratum(f"{key}:{value}")
                   for key, value in context["attributes"].items())
            or context["status"] == "unknown" and (context["objects"] or context["attributes"])):
        raise ValueError("Invalid road wait annotation population")
    file_name(context["frame_name"], "annotated road wait frame")
    population = {}
    for item in context["objects"]:
        if (not isinstance(item, dict) or item.keys() != {"identity_sha256", "category", "strata"}
                or not sha256_string(item["identity_sha256"]) or item["category"] not in TRACK_CLASSES
                or not isinstance(item["strata"], list) or not all(isinstance(tag, str) and tag for tag in item["strata"])
                or len(set(item["strata"])) != len(item["strata"]) or item["identity_sha256"] in population):
            raise ValueError("Invalid or duplicate object in the road wait annotation population")
        population[item["identity_sha256"]] = item["category"]

    supervision = step["annotation_supervision"]
    if not isinstance(supervision, list) or len(supervision) != coverage["detector_rows"]:
        raise ValueError("Annotation supervision must cover all current detector rows in order")
    frequencies, statuses = Counter(), Counter()
    for entry in supervision:
        if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], str) or entry[1] not in SUPERVISION_STATUSES:
            raise ValueError("Invalid annotation supervision receipt")
        token, status = entry
        if status == "matched":
            if not sha256_string(token) or context["status"] == "unknown":
                raise ValueError("Matched annotation supervision requires a token and a known label frame")
            frequencies[token] += 1
        elif token is not None:
            raise ValueError("Only matched annotation supervision may carry an identity token")
        statuses[status] += 1
    trusted = sorted(token for token, count in frequencies.items() if count == 1)
    if (step["trusted_annotation_identities"] != trusted or len(trusted) != coverage["trusted_unique_detector_rows"]
            or sum(count > 1 for count in frequencies.values()) != coverage["duplicate_trusted_identities"]
            or {f"proposal_{status}": count for status, count in statuses.items()}
            != {key: count for key, count in coverage.items() if key.startswith("proposal_")}
            or sha256(json_line(supervision).encode("utf-8")).hexdigest() != step["identity_supervision_sha256"]):
        raise ValueError("Annotation supervision disagrees with the detector counts or digest")
    for item in pairs:
        token, anchor = item[ANNOTATION_PAIR_FIELD], item["predecessor"]
        if (not sha256_string(token) or frequencies[token] != 1 or supervision[item["detection_index"]] != [token, "matched"]
                or token in population and population[token] != item["class"]
                or anchor_to_token.setdefault(anchor, token) != token or token_to_anchor.setdefault(token, anchor) != anchor):
            raise ValueError("Annotation pair disagrees with the matched detection, category or frozen identity anchor")


def _verify_steps(record, controls, *, annotated=False):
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
    anchor_to_token, token_to_anchor = {}, {}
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
        _verify_annotation_step(step, annotated=annotated, coverage=coverage, pairs=pairs,
                                anchor_to_token=anchor_to_token, token_to_anchor=token_to_anchor)
        previous = predecessors


def _verify_window(pending, comparison, annotation_classes=None):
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
    if annotation_classes is not None:
        fields += tuple(sorted(ANNOTATION_STEP_FIELDS))
    for step, source in zip(record["steps"], expected, strict=True):
        if any(step[key] != source[key] for key in fields):
            raise ValueError("Road wait continuation did not use the matching shared native input")
        if annotation_classes is not None:
            labels = annotation_classes[step["frame_index"]]
            if any(labels.get(item[ANNOTATION_PAIR_FIELD]) != item["class"] for item in step["identity_pairs"]):
                raise ValueError("Road wait annotation pair category disagrees with the original MOT label")
    return tuple(native)


def _open_annotations(report, ground_truth):
    if "annotation_context" not in report:
        if ground_truth is not None:
            raise ValueError("An original annotation directory requires an annotated road wait witness")
        return None
    from .road_wait_context import AnnotationContext

    if ground_truth is None or not Path(ground_truth).is_dir():
        raise ValueError("Annotated road wait evidence requires the original MOT annotation directory")
    annotations = AnnotationContext.from_directory(ground_truth, report["scope"]["sequences"])
    if annotations.manifest != report["annotation_context"]:
        raise ValueError("Original MOT annotation digests differ from the registered road wait context")
    return annotations


def _selected_cache_frames(path, sequences, expected_sha256):
    """Hash the original cache exactly once and expose rows only from the registered scope."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        header = handle.readline()
        digest.update(header)
        contract, _ = validate_header(json_object(header))
        for raw in handle:
            digest.update(raw)
            row = json_object(raw)
            frame = row.get("frame")
            if not isinstance(frame, dict) or not isinstance(frame.get("sequence"), str):
                raise ValueError("Original detection cache row is missing its native frame")
            if frame["sequence"] not in sequences:
                continue
            detections = []
            if not isinstance(row.get("detections"), list):
                raise ValueError("Original detection cache row is missing detections")
            for detection in row["detections"]:
                if not isinstance(detection, dict) or not whole_number(detection.get("class_id")):
                    raise ValueError("Original detection cache contains an invalid detector class")
                if detection["class_id"] < len(TRACK_CLASSES):
                    detections.append(detection)
            yield frame, detections, row.get("rgb_sha256")
    if digest.hexdigest() != expected_sha256:
        raise ValueError("Original detection cache bytes differ from the registered SHA-256")
    return contract


def _verify_cached_annotation(cache, sequence, step, labels):
    original = next(cache, None)
    context = step["annotation_context"]
    expected = {"sequence": sequence, "index": step["frame_index"], "time_seconds": step["timestamp"],
                "name": context["frame_name"], "width": context["width"], "height": context["height"]}
    if original is None or json_line(original[0]) != json_line(expected):
        raise ValueError("Road wait annotation frame geometry or order disagrees with the original detection cache")
    detections = original[1]
    if len(detections) != step["identity_coverage"]["detector_rows"]:
        raise ValueError("Road wait detector count disagrees with the original MOT-filtered detection cache")
    if any(status == "matched" and labels[token] != TRACK_CLASSES[detection["class_id"]]
           for detection, (token, status) in zip(detections, step["annotation_supervision"], strict=True)):
        raise ValueError("Road wait annotation supervision class disagrees with the original detection cache")
    return original


def _indexed_proposals(path, scope, comparison, development_sequences):
    """Read the exact appearance index in its original proposal tie-breaking order."""
    digest = sha256()
    selected = set(scope["sequences"])
    by_frame = defaultdict(list)
    with Path(path).open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            sample = parse_sample(json_object(raw), "val")
            if development_sequences is not None and sample.sequence not in development_sequences:
                raise ValueError("The original appearance index contains a sequence outside development")
            if sample.sequence in selected:
                by_frame[sample.sequence, Path(sample.image).name].append(sample)
    if digest.hexdigest() != comparison["index_sha256"]:
        raise ValueError("Original appearance index bytes differ from the registered SHA-256")
    if not by_frame:
        raise ValueError("The original appearance index has no samples in the registered road wait scope")
    return by_frame


def _verify_cached_proposals(index, cache_frame, sequence, step, original, comparison, *, require_fingerprint):
    from .road_wait_context import identity_token

    context = step["annotation_context"]
    frame_name, width, height = (context[key] for key in ("frame_name", "width", "height"))
    samples = index.pop((sequence, frame_name), [])
    verify_frame_samples(original, samples, width, height, location=f"{sequence}/{frame_name}")
    signature, detections, rgb_sha256 = cache_frame
    try:
        current = [Detection(tuple(item["bbox"]), item["confidence"], item["class_id"]) for item in detections]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Original detection cache contains invalid proposal geometry") from exc
    fingerprint = step["cache_frame_sha256"]
    if (require_fingerprint or fingerprint is not None) and (
        not sha256_string(rgb_sha256) or fingerprint != proposal_frame_sha256(signature, rgb_sha256, current)
    ):
        raise ValueError("Road wait frame fingerprint disagrees with the original cache image and ordered proposals")
    ignored = ignored_regions(original, width, height)
    identities, dispositions, _ = identify_proposals(current, samples, ignored, comparison["minimum_iou"],
                                                      comparison["identity_margin"])
    expected = [[identity_token(identity) if status == "matched" else None, status]
                for identity, status in zip(identities, dispositions, strict=True)]
    if expected != step["annotation_supervision"]:
        raise ValueError("Road wait annotation supervision disagrees with independently matched cache proposals")


def verify_witness(path, report, comparison, consume, *, ground_truth=None, consume_native=None, detection_cache=None,
                   appearance_index=None, development_sequences=None):
    """Stream a bound witness and return the original cache contract if supplied."""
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
    annotations = _open_annotations(report, ground_truth)
    if annotations is not None and scope["role"] == "development" and detection_cache is None:
        raise ValueError("Annotated development evidence requires the original registered detection cache")
    if annotations is not None and scope["role"] == "development" and appearance_index is None:
        raise ValueError("Annotated development evidence requires the original registered appearance index")
    if annotations is None and detection_cache is not None:
        raise ValueError("Original detection-cache verification requires an annotated road wait witness")
    if appearance_index is not None and detection_cache is None:
        raise ValueError("Independent proposal verification requires the original detection cache and appearance index")
    cache = (_selected_cache_frames(detection_cache, set(scope["sequences"]), comparison["detection_cache_sha256"])
             if detection_cache is not None else None)
    proposal_index = (_indexed_proposals(appearance_index, scope, comparison, development_sequences)
                      if appearance_index is not None else None)
    manifest = {k: v for k, v in report.items() if k not in ("summary", "by_sequence", "reference_anchor_audit", "frame_witness_sha256")}
    digest = sha256()
    total, sequences = InterventionTotals(), defaultdict(InterventionTotals)
    horizon = comparison["rollout_frames"]
    pending = deque()
    annotation_classes = {} if annotations is not None else None
    sequence, native, footer, cache_contract = None, None, None, None

    def flush_one():
        source_steps = _verify_window(pending, comparison, annotation_classes)
        origin = pending.popleft()
        if consume_native is not None:
            consume_native(origin, source_steps)
        if annotation_classes is not None:
            del annotation_classes[origin["frame_index"]]

    with (closing(cache) if cache is not None else nullcontext()), Path(path).open("rb") as witness:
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
            _verify_steps(row, comparison, annotated=annotations is not None)
            current = row["steps"][0]
            if (current["frame_index"] != row["frame_index"] or native is not None
                    and (current["frame_index"] <= native["frame_index"] or current["timestamp"] <= native["timestamp"])):
                raise ValueError("Road wait origins must follow native frame order exactly once")
            if annotations is not None:
                context = current["annotation_context"]
                if current["cache_frame_sha256"] is not None and proposal_index is None:
                    raise ValueError("A cache frame fingerprint requires the original detector and appearance index inputs")
                original = annotations.frame(sequence, current["frame_index"], context["width"], context["height"],
                                             frame_name=context["frame_name"])
                if json_line(original) != json_line(context):
                    raise ValueError("Road wait annotation population disagrees with the original MOT label frame")
                labels = annotations.current_supervised_identities
                if any(token not in labels for token, status in current["annotation_supervision"] if status == "matched"):
                    raise ValueError("Road wait annotation supervision refers to an identity absent from the original MOT label")
                if cache is not None:
                    cache_frame = _verify_cached_annotation(cache, sequence, current, labels)
                    if proposal_index is not None:
                        _verify_cached_proposals(proposal_index, cache_frame, sequence, current, annotations.current_annotation,
                                                 comparison, require_fingerprint=scope["role"] == "development")
                annotation_classes[current["frame_index"]] = labels
            native = current
            pending.append(row)
            if len(pending) > horizon:
                flush_one()
            total.add(row)
            sequences[sequence].add(row)
            consume(row)
        if cache is not None:
            try:
                next(cache)
            except StopIteration as complete:
                cache_contract = complete.value
            else:
                raise ValueError("Road wait witness omitted scoped native frames from the original detection cache")
    while pending:
        flush_one()
    if annotations is not None:
        annotations.require_complete()
    if proposal_index:
        raise ValueError("The original appearance index contains scoped observations outside the witness")
    if digest.hexdigest() != report["frame_witness_sha256"]:
        raise ValueError("Road wait witness bytes differ from the recorded SHA-256")
    if (set(sequences) != set(scope["sequences"]) or json_line(footer) != json_line({"kind": "complete", **total.report()})
            or json_line(report["summary"]) != json_line(total.report())
            or json_line(report["by_sequence"]) != json_line({seq: ledger.report() for seq, ledger in sequences.items()})):
        raise ValueError("Road wait witness is incomplete or its aggregate counts disagree")
    return cache_contract
