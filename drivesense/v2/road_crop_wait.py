"""Compare fresh crop exposure and observable waits on paired BDD road windows."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import digest_file, json_line, write_json
from ..learning.contract import sha256_string
from .config import ARTIFACT_FIELDS, parse_options
from .observability import REAPPEARANCE, synthetic_evidence
from .road_compare import _detected, _fixed_contract, _frame_status, _track_stream
from .road_crop_audit import audit_road_crops
from .tracker import VULNERABLE_CLASSES


PROTOCOL = "drivesense-v2-paired-road-crop-wait-v1"
CONTINUOUS = "continuous_visible_reference"
PROTECTED = frozenset(TRACK_CLASSES[index] for index in VULNERABLE_CLASSES)
ELIGIBLE = frozenset(("encoded", "eligible_not_encoded"))
UNOBSERVED = frozenset((
    "dropped_before_crop_work", "detector_evidence_missing", "detector_attribution_ambiguous", "crop_evidence_missing",
))


def _wait_control(manifests):
    """Pin the two policy arms after removing only the reservation ordering switch."""
    controls = []
    for manifest, expected in zip(manifests, ("static", "bounded-wait"), strict=True):
        cfg = deepcopy(manifest["config"])
        options = parse_options(cfg.get("v2", {}))
        if options is None or not options.trace or not options.vru_reserve or options.vru_reserve_policy != expected:
            raise ValueError("The matched wait comparison needs traced static and bounded-wait reservations")
        v2 = asdict(options)
        del v2["vru_reserve_policy"]
        cfg["v2"] = v2
        models = {role: record.get("sha256") for role, record in manifest.get("models", {}).items()}
        if any(not sha256_string(digest) for digest in models.values()):
            raise ValueError("The matched wait comparison needs identified shared model and cost artifacts")

        def replace_path(section, key, role):
            if section.get(key):
                if role not in models:
                    raise ValueError(f"Matched wait comparison lacks a fixed digest for {role}")
                section[key] = models[role]

        # The detector path can be absent with a trusted pinned cache, already validated separately.
        cfg["detector"].pop("weights", None)
        for key, role in (("encoder_checkpoint", "encoder"), ("association_checkpoint", "association"),
                          ("baseline_weights", "baseline_encoder")):
            replace_path(cfg, key, role)
        replace_path(cfg.get("forecast", {}), "checkpoint", "forecast")
        for key in ARTIFACT_FIELDS:
            replace_path(v2, key, f"v2_{key}")
        controls.append((cfg, models))
    if controls[0] != controls[1]:
        raise ValueError("Matched wait comparison differs in more than reservation ordering")
    return {"static_vs_bounded_wait": True,
            "fixed_settings_and_artifacts_sha256": sha256(json_line(controls[0]).encode("utf-8")).hexdigest()}


def _paired_source(paths, *, require_wait_only_change):
    """Check the actual offered rows without requiring complete crop action evidence."""
    with ExitStack() as stack:
        (left, left_rows), (right, right_rows) = [stack.enter_context(_track_stream(path)) for path in paths]
        synthetic = synthetic_evidence(left)
        if synthetic != synthetic_evidence(right):
            raise ValueError("Crop wait comparison requires matching synthetic provenance or two ordinary results")
        contract = _fixed_contract(left)
        if contract != _fixed_contract(right):
            raise ValueError("Crop wait comparison needs the same fixed detector, encoder, replay clock and held-out scope")
        if not sha256_string(contract["encoder_sha256"]):
            raise ValueError("Crop wait comparison needs a recorded encoder digest")
        if require_wait_only_change:
            contract["wait_only_control"] = _wait_control((left, right))
        if contract["mode"] == "paced_replay":
            hardware = left.get("paced_hardware")
            if hardware != right.get("paced_hardware"):
                raise ValueError("Crop wait paced runs report different device or timing hardware")
            contract["paced_hardware"] = hardware
        digest = sha256()
        deadline = contract["processing"]["replay_deadline_ms"]
        offered = detector_checked = 0
        for a, b in zip_longest(left_rows, right_rows):
            if a is None or b is None or a["frame"] != b["frame"]:
                raise ValueError("Crop wait runs must offer the same ordered native frames")
            rgb = a.get("rgb_sha256")
            if not sha256_string(rgb) or b.get("rgb_sha256") != rgb:
                raise ValueError("Crop wait runs need identical RGB identities for every offer")
            detector_rows = [
                _detected(row, contract) if _frame_status(row, deadline) != "dropped" and row.get("detections") is not None
                else None for row in (a, b)
            ]
            if all(items is not None for items in detector_rows):
                if detector_rows[0] != detector_rows[1]:
                    raise ValueError("Crop wait runs differ in their completed detector boxes, scores or classes")
                detector_checked += 1
            digest.update((json_line([a["frame"], rgb]) + "\n").encode("utf-8"))
            offered += 1
    return contract, digest.hexdigest(), offered, detector_checked, synthetic


@dataclass(frozen=True)
class _Window:
    sequence: str
    identity: str
    category: str
    cohort: str
    start: int
    pairs: tuple


def _receipt_key(row):
    return row["sequence"], row["gt_id"], row["frame"]


def _receipt_pairs(reports, field):
    indices = [{_receipt_key(row): row for row in report[field]} for report in reports]
    left, right = indices
    if left.keys() != right.keys() or any(len(index) != len(report[field]) for index, report in zip(indices, reports)):
        raise ValueError("Crop reports disagree on native GT object-frame receipts")
    for key in sorted(left):
        a, b = left[key], right[key]
        if any(a.get(name) != b.get(name) for name in ("category", "supported", "kind", "episode_start", "phase")):
            raise ValueError("Crop reports disagree on GT window membership")
        yield a, b


def _windows(reports, length):
    episodes, references = defaultdict(list), defaultdict(list)
    for a, b in _receipt_pairs(reports, "object_frames"):
        if a["supported"] and a["category"] in PROTECTED and a["kind"] in REAPPEARANCE:
            episodes[a["sequence"], a["gt_id"], a["category"], a["kind"], a["episode_start"]].append((a, b))
    for keys, pairs in sorted(episodes.items()):
        start = keys[-1]
        if len(pairs) > length or any(pair[0]["frame"] != start + offset for offset, pair in enumerate(pairs)):
            raise ValueError("A reappearance crop window violates native contiguous visibility")
        yield _Window(*keys, tuple(pairs))

    for a, b in _receipt_pairs(reports, "reference_object_frames"):
        if a["supported"] and a["category"] in PROTECTED:
            references[a["sequence"], a["gt_id"], a["category"]].append((a, b))
    for keys, pairs in sorted(references.items()):
        current = []
        for pair in pairs:
            if current and (len(current) == length or pair[0]["frame"] != current[-1][0]["frame"] + 1):
                yield _Window(*keys, CONTINUOUS, current[0][0]["frame"], tuple(current))
                current = []
            current.append(pair)
        if current:
            yield _Window(*keys, CONTINUOUS, current[0][0]["frame"], tuple(current))


@dataclass(frozen=True)
class _Wait:
    status: str
    verified_crop_offset: int | None
    first_recorded_crop_offset: int | None
    contiguous_known_frames: int
    censor_reason: str | None
    longest_observed_eligible_skip_run: int
    eligible_skips_before_verified_crop: int | None


def _wait(rows, length):
    slots = [row["allocation"] for row in rows]
    first = next((offset for offset, status in enumerate(slots) if status == "encoded"), None)
    gap = next((offset for offset, status in enumerate(slots) if status in UNOBSERVED), None)
    known = len(rows) if gap is None else gap
    observed = first is not None and first < known
    longest = run = 0
    for status in slots:
        run = run + 1 if status == "eligible_not_encoded" else 0
        longest = max(longest, run)
    if observed:
        return _Wait("verified_crop", first, first, known, None, longest, slots[:first].count("eligible_not_encoded"))
    if gap is not None:
        return _Wait("right_censored", None, first, known, slots[gap], longest, None)
    if len(rows) < length:
        return _Wait("right_censored", None, None, known, "gt_window_end", longest, None)
    return _Wait("no_crop_through_horizon", None, None, known, None, longest, None)


def _by_offset(outcome, offset):
    if outcome.verified_crop_offset is not None and outcome.verified_crop_offset <= offset:
        return "verified_crop"
    return "known_no_crop" if offset < outcome.contiguous_known_frames else "censored"


def _counts(rows):
    counts = Counter()
    for row in rows:
        allocation, delivery = row["allocation"], row["delivery"]
        counts["gt_object_frames"] += 1
        counts[f"delivery:{delivery}"] += 1
        counts[f"allocation:{allocation}"] += 1
        counts["eligible"] += allocation in ELIGIBLE
        counts["encoded"] += allocation == "encoded"
        counts["encoded_on_timely_frames"] += allocation == "encoded" and delivery == "timely"
        counts["encoded_on_late_frames"] += allocation == "encoded" and delivery == "late"
        counts["road_reserved_encoded"] += allocation == "encoded" and row["planner_step"] == "road_reserved"
    return counts


def _coverage(encoded, denominator):
    return {"encoded": encoded, "denominator": denominator, "fraction": encoded / denominator if denominator else None}


def _arm(pairs, index):
    counts, waits, reasons, verified, skipped, skips_before_crop = (Counter() for _ in range(6))
    for window, outcomes in pairs:
        counts.update(_counts(rows[index] for rows in window.pairs))
        wait = outcomes[index]
        waits[wait.status] += 1
        if wait.censor_reason is not None:
            reasons[wait.censor_reason] += 1
        if wait.verified_crop_offset is not None:
            verified[wait.verified_crop_offset] += 1
            skips_before_crop[wait.eligible_skips_before_verified_crop] += 1
        skipped[wait.longest_observed_eligible_skip_run] += 1
    return {
        "counts": dict(counts),
        "coverage_per_gt_object_frame": _coverage(counts["encoded"], counts["gt_object_frames"]),
        "coverage_per_own_auditable_eligible": _coverage(counts["encoded"], counts["eligible"]),
        "first_crop_status": dict(waits), "first_crop_censor_reasons": dict(reasons),
        "verified_first_crop_offset_distribution": dict(verified),
        "eligible_skips_before_verified_crop_distribution": dict(skips_before_crop),
        "longest_observed_eligible_skip_run_distribution": dict(skipped),
    }


def _summary(pairs, length):
    eligible, encoded_a, encoded_b = 0, 0, 0
    first_differences, horizon_outcomes, observed_skip_differences = Counter(), defaultdict(Counter), Counter()
    for window, (a, b) in pairs:
        for left, right in window.pairs:
            if left["allocation"] in ELIGIBLE and right["allocation"] in ELIGIBLE:
                eligible += 1
                encoded_a += left["allocation"] == "encoded"
                encoded_b += right["allocation"] == "encoded"
        if a.verified_crop_offset is not None and b.verified_crop_offset is not None:
            first_differences[b.verified_crop_offset - a.verified_crop_offset] += 1
        if not any(row["allocation"] in UNOBSERVED for pair in window.pairs for row in pair):
            observed_skip_differences[b.longest_observed_eligible_skip_run - a.longest_observed_eligible_skip_run] += 1
        for offset in range(length):
            horizon_outcomes[offset][f"{_by_offset(a, offset)}|{_by_offset(b, offset)}"] += 1
    return {
        "windows": len(pairs), "sequences": len({item.sequence for item, _ in pairs}),
        "baseline": _arm(pairs, 0), "candidate": _arm(pairs, 1),
        "paired_jointly_auditable_eligible": {
            "baseline": _coverage(encoded_a, eligible), "candidate": _coverage(encoded_b, eligible),
            "candidate_minus_baseline_fraction": (encoded_b - encoded_a) / eligible if eligible else None,
        },
        "paired_first_crop_by_frame_offset": {key: dict(value) for key, value in horizon_outcomes.items()},
        "paired_exact_first_crop_offset_difference": {
            "windows_with_two_verified_first_crops": first_differences.total(),
            "candidate_minus_baseline_distribution": dict(first_differences),
        },
        "paired_observed_skip_run_difference": {
            "windows_without_evidence_gaps": observed_skip_differences.total(),
            "candidate_minus_baseline_distribution": dict(observed_skip_differences),
        },
    }


def audit_road_crop_wait(baseline, candidate, ground_truth, output=None, *, role="development", horizon_frames=5,
                         include_windows=False, require_wait_only_change=False):
    """Compare strictly symmetric GT windows using physical crop receipts and delivery status."""
    if role not in ("development", "final") or type(horizon_frames) is not int or not 0 <= horizon_frames <= 30:
        raise ValueError("Crop wait requires a development/final role and a horizon from 0 to 30 native frames")
    paths = (Path(baseline).resolve(), Path(candidate).resolve())
    if paths[0] == paths[1]:
        raise ValueError("Crop wait comparison needs two independently recorded result artifacts")
    before = [digest_file(path)["sha256"] for path in paths]
    contract, source_sha, offered, detector_checked, synthetic = _paired_source(paths, require_wait_only_change=require_wait_only_change)
    if contract["role"] != role:
        raise ValueError("Crop wait input role differs from the requested held-out role")
    reports = [audit_road_crops(path, ground_truth, role=role, horizon_frames=horizon_frames,
                                include_objects=True, include_reference_objects=True) for path in paths]
    left, right = reports
    if before != [report["input"]["tracks_sha256"] for report in reports]:
        raise ValueError("A track result changed during crop wait verification")
    for key in ("annotation_population_sha256", "labels_sha256"):
        if left["input"][key] != right["input"][key]:
            raise ValueError("Crop wait reports disagree on GT annotation populations")
    if left["scope"] != right["scope"] or any(report["crop_work"]["offered_frames"] != offered for report in reports):
        raise ValueError("Crop wait reports disagree on the audit scope or native frame population")

    length = horizon_frames + 1
    windows = [(window, tuple(_wait([pair[index] for pair in window.pairs], length) for index in (0, 1)))
               for window in _windows(reports, length)]
    groups = defaultdict(list)
    for window, outcomes in windows:
        groups[window.cohort, "all"].append((window, outcomes))
        groups[window.cohort, f"class:{window.category}"].append((window, outcomes))
    cohorts = {}
    for (cohort, stratum), pairs in sorted(groups.items()):
        cohorts.setdefault(cohort, {})[stratum] = _summary(pairs, length)
    supported = set(left["scope"]["supported_classes"])
    result = {
        "protocol": PROTOCOL, "evidence_level": "paired_held_out_observational_diagnostic",
        "measurement_mode": contract["mode"], "evaluation_scope": left["evaluation_scope"],
        "scope": {
            "protected_classes": sorted(PROTECTED), "supported_protected_classes": sorted(PROTECTED & supported),
            "excluded_unsupported_protected_classes": sorted(PROTECTED - supported),
            "frame_offset_horizon": horizon_frames, "offset_unit": "native_frame_index",
            "wait": "first_uniquely_attributable_fresh_crop_from_an_uninterrupted_observable_prefix",
            "skip_run": "consecutive_auditable_eligible_not_encoded_frames_within_an_observed_window",
            "reference": "nonoverlapping_consecutive_visible_windows_outside_gt_onset_windows",
            "unobservable": sorted(UNOBSERVED), "causal_estimate": False,
            "visible_coverage": "verified_encoded_crop_count_per_gt_object_frame_with_unknowns_retained",
            "delivery": "frame_service_status_separate_from_physical_crop_execution",
        },
        "input": {
            "baseline": left["input"], "candidate": right["input"], "offered_frames": offered,
            "frames_with_ordered_detector_rows_verified_in_both": detector_checked,
            "frames_without_both_detector_rows": offered - detector_checked,
            "offered_frame_rgb_sha256": source_sha, "crop_audit_protocol": left["protocol"],
            "base_attribution_protocol": left["base_attribution_protocol"], "fixed_comparison_contract": contract,
        },
        "cohorts": cohorts,
    }
    result.update(synthetic)
    if include_windows:
        result["windows"] = [
            {"sequence": item.sequence, "gt_id": item.identity, "category": item.category,
             "cohort": item.cohort, "start_frame": item.start, "visible_frames": len(item.pairs),
             "baseline": asdict(waits[0]), "candidate": asdict(waits[1])}
            for item, waits in windows
        ]
    if output is not None:
        write_json(Path(output), result)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "ground-truth", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--role", choices=("development", "final"), default="development")
    parser.add_argument("--horizon-frames", type=int, default=5)
    parser.add_argument("--include-windows", action="store_true")
    parser.add_argument("--require-wait-only-change", action="store_true", help="Bind identical settings except static versus bounded-wait")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        result = audit_road_crop_wait(args.baseline, args.candidate, args.ground_truth, args.output, role=args.role,
                                      horizon_frames=args.horizon_frames, include_windows=args.include_windows,
                                      require_wait_only_change=args.require_wait_only_change)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json_line({"output": str(args.output), "protocol": PROTOCOL, "cohorts": sorted(result["cohorts"])}))


if __name__ == "__main__":
    main()
