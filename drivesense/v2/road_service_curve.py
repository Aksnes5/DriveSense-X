"""Compare bounded road-service curves from a verified common episode population."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isclose, isfinite
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import file_name, json_line, write_json
from ..learning.contract import sha256_string
from .observability import REAPPEARANCE, synthetic_evidence
from .road_compare import PROTOCOL as PAIR_PROTOCOL
from .road_episodes import COHORTS, EPISODE_PROTOCOL, METRICS, first_unobserved_offer


CURVE_PROTOCOL = "drivesense-paired-road-service-curve-v1"
PAIRED_MODES = ("cache_replay", "offline", "paced_replay")
CLOSE_REASONS = ("visibility_ended", "annotation_unknown", "sequence_end")
EPSILON_MS = 1e-4
HORIZON_TOLERANCE = 1e-7


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _read_evidence(path):
    payload = path.read_bytes()
    return json.loads(payload.decode("utf-8")), sha256(payload).hexdigest()


def _validate_artifacts(baseline, candidate, paired):
    if not all(isinstance(report, dict) for report in (baseline, candidate, paired)):
        raise ValueError("Road service curves require three JSON object artifacts")
    if paired.get("protocol") != PAIR_PROTOCOL or not sha256_string(paired.get("source_frames_sha256")):
        raise ValueError("Road service curves require a verified road_compare artifact")
    comparison = paired.get("service_episodes")
    if not isinstance(comparison, dict) or comparison.get("protocol") != EPISODE_PROTOCOL:
        raise ValueError("Regenerate the road_compare artifact with --service-episodes")
    contract = paired["contract"]
    mode = contract.get("mode")
    counts = baseline.get("annotation_frames_by_sequence")
    labels = paired.get("labels_sha256")
    population = comparison.get("cohort_population_sha256")
    if (mode not in PAIRED_MODES or not isinstance(counts, dict) or not counts
            or set(counts) != set(contract["sequences"]) or not isinstance(labels, dict) or set(labels) != set(counts)
            or any(type(size) is not int or size < 1 for size in counts.values())
            or any(not sha256_string(digest) for digest in labels.values())
            or not sha256_string(population) or not sha256_string(paired.get("annotation_population_sha256"))
            or sum(counts.values()) != paired.get("planned_frames")):
        raise ValueError("Road service curve provenance does not close the paired input population")
    if (contract.get("role") not in ("development", "final") or not sha256_string(contract.get("split_policy_sha256"))
            or contract["role"] == "final" and not sha256_string(contract.get("final_seal_sha256"))):
        raise ValueError("Road service curve input lacks its registered evaluation scope")
    period_hz = contract["processing"].get("replay_fps")
    deadline = contract["processing"].get("replay_deadline_ms")
    if mode == "paced_replay":
        if not all(_number(value) and value > 0 for value in (period_hz, deadline)):
            raise ValueError("Paced road-service curves require the recorded playback clock")
        period = 1000. / period_hz
    else:
        if period_hz is not None or deadline is not None:
            raise ValueError("Unpaced road-service curves may not inherit service milliseconds")
        period = None

    for arm, report in (("baseline", baseline), ("candidate", candidate)):
        scope = report.get("evaluation_scope") or {}
        if not isinstance(report.get("episodes"), list):
            raise ValueError("Generate both detailed road_episodes artifacts with --include-episodes")
        if (report.get("protocol") != EPISODE_PROTOCOL or report.get("measurement_mode") != mode
                or not sha256_string(report.get("tracks_sha256"))
                or report["tracks_sha256"] != paired.get(f"{arm}_tracks_sha256")
                or report.get("road_audit_protocol") != paired.get("road_audit_protocol")
                or report.get("annotation_population_sha256") != paired["annotation_population_sha256"]
                or report.get("cohort_population_sha256") != population or report.get("deadline_ms") != deadline
                or report.get("labels_sha256") != labels or report.get("annotation_frames_by_sequence") != counts
                or report.get("accounting", {}).get("planned") != paired["planned_frames"]
                or scope.get("role") != contract["role"] or scope.get("policy_sha256") != contract["split_policy_sha256"]
                or scope.get("final_seal_sha256") != contract.get("final_seal_sha256")
                or sorted(scope.get("sequences", ())) != sorted(counts)):
            raise ValueError(f"The {arm} detailed ledger disagrees with the verified paired artifact")
    excluded = baseline.get("excluded_starts")
    if (baseline.get("stratum_contract") != candidate.get("stratum_contract")
            or not isinstance(excluded, dict) or excluded != candidate.get("excluded_starts")
            or "excluded_starts" in comparison and excluded != comparison["excluded_starts"]
            or any(synthetic_evidence(report) != synthetic_evidence(contract) for report in (baseline, candidate))
            or baseline.get("base_attribution_protocol") != candidate.get("base_attribution_protocol")):
        raise ValueError("Detailed road reports differ in their annotation or attribution rules")
    return mode, counts, period, deadline


def _validate_offsets(offsets, metrics, followup_frames, period, deadline):
    if not isinstance(offsets, dict) or not set(offsets) <= set(metrics):
        raise ValueError("Road episode ledger contains unknown first-outcome metrics")
    for offset in offsets.values():
        if (not isinstance(offset, dict) or set(offset) != {"frames", "service_ms"}
                or type(offset["frames"]) is not int or not 0 <= offset["frames"] <= followup_frames):
            raise ValueError("Road episode has an outcome outside observed native frames")
        delay = offset["service_ms"]
        if period is None:
            if delay is not None:
                raise ValueError("Frame-only episode evidence contains service milliseconds")
        elif (not _number(delay) or delay < 0 or not (
                -EPSILON_MS <= delay - offset["frames"] * period <= deadline + EPSILON_MS)):
            raise ValueError("Road episode timing is outside a timely frame's delivery window")


def _validate_details(report, cohort_counts, frame_counts, period, deadline):
    rows = {}
    checksum = sha256()
    groups = Counter()
    supported = report["stratum_contract"]["supported_classes"]
    if not isinstance(supported, list) or not set(supported) <= set(TRACK_CLASSES):
        raise ValueError("Detailed road reports lack a valid detector class contract")
    for row in report["episodes"]:
        sequence = file_name(row["sequence"], "service episode sequence")
        gt_id, category, kind = row["gt_id"], row["category"], row["kind"]
        first, last, reason = row["start_frame"], row["last_visible_frame"], row["close_reason"]
        strata = row["strata"]
        key = sequence, gt_id, kind, first
        if (sequence not in frame_counts or not isinstance(gt_id, str) or not gt_id or category not in TRACK_CLASSES
                or kind not in COHORTS or type(first) is not int or type(last) is not int
                or not 0 < first <= last < frame_counts[sequence] or reason not in CLOSE_REASONS
                or not isinstance(strata, list) or not all(isinstance(value, str) and value for value in strata)
                or len(set(strata)) != len(strata) or "all" not in strata or key in rows):
            raise ValueError("Invalid or duplicate detailed GT road service episode")
        has_class = row["supported_category"]
        if type(has_class) is not bool or has_class != (category in supported):
            raise ValueError("Road episode category support disagrees with the scoped detector")
        if (reason == "sequence_end") != (last == frame_counts[sequence] - 1):
            raise ValueError("Road episode closure disagrees with annotated sequence completion")
        followup = row["followup_service_ms"]
        if ((period is None and followup is not None)
                or period is not None and (not _number(followup) or not isclose(
                    followup, (last - first) * period + deadline, abs_tol=EPSILON_MS, rel_tol=0.,
                ))):
            raise ValueError("Road episode observed follow-up disagrees with the registered clock")
        anchor = row["prior_track_id"]
        if anchor is not None and (kind not in REAPPEARANCE or type(anchor) is not int or anchor < 0):
            raise ValueError("Road episode has an incompatible prior audited identity")
        metrics = METRICS if kind in REAPPEARANCE else METRICS[:-1]
        observed, ambiguous = row["first_verified"], row["first_ambiguous"]
        _validate_offsets(observed, metrics, last - first, period, deadline)
        # The original ledger can record identity ambiguity at a first visibility start.
        # It does not make same-ID recovery a metric for that kind of start.
        _validate_offsets(ambiguous, METRICS, last - first, period, deadline)
        if not has_class and (observed or ambiguous or anchor is not None):
            raise ValueError("Road episode claims class-specific evidence for a class outside the output contract")
        if anchor is None and "same_id_recovery" in observed:
            raise ValueError("Same-ID recovery requires a prior audited identity")
        for earlier, later in zip(metrics, metrics[1:]):
            if later in observed and (earlier not in observed or observed[earlier]["frames"] > observed[later]["frames"]
                                      or period is not None and observed[earlier]["service_ms"] > observed[later]["service_ms"]):
                raise ValueError("Road episode service evidence is out of order")
        checksum.update((json_line([sequence, gt_id, category, kind, first, last, reason,
                                    sorted(strata), has_class]) + "\n").encode("utf-8"))
        groups.update((kind, stratum) for stratum in strata)
        rows[key] = row
    if checksum.hexdigest() != report["cohort_population_sha256"] or dict(groups) != cohort_counts:
        raise ValueError("Detailed episodes differ from the verified common annotation cohort")
    return rows


@dataclass(frozen=True)
class _Bounds:
    status: str
    delay_lower: float
    delay_upper: float

    @property
    def verified(self):
        return self.status == "verified"

    @property
    def possible(self):
        return self.verified or self.status == "ambiguous" or self.status.startswith("right_censored_")


def _bounds(episode, metric, unit, horizon, period, deadline):
    if not episode["supported_category"]:
        return _Bounds("unsupported_class", horizon, horizon)
    if metric == "same_id_recovery" and episode["prior_track_id"] is None:
        return _Bounds("no_prior_id", horizon, horizon)

    first = episode["first_verified"].get(metric, {}).get(unit, float("inf"))
    ambiguous = episode["first_ambiguous"].get(metric, {}).get(unit, float("inf"))
    # Before the next unobserved frame is offered, neither a longer last-frame
    # deadline nor an idle gap between frames creates an extra opportunity.
    next_offer = first_unobserved_offer(episode, unit, period=period, deadline=deadline)
    if first <= horizon + HORIZON_TOLERANCE:
        status = "verified"
    elif ambiguous <= horizon + HORIZON_TOLERANCE:
        status = "ambiguous"
    elif next_offer <= horizon + HORIZON_TOLERANCE:
        status = "right_censored_" + episode["close_reason"]
    else:
        status = "known_miss"
    return _Bounds(status, min(horizon, first, ambiguous, next_offer), min(horizon, first))


def _describe(bounds):
    total = len(bounds)
    verified = sum(item.verified for item in bounds)
    possible = sum(item.possible for item in bounds)
    return {
        "counts": dict(sorted(Counter(item.status for item in bounds).items())),
        "verified_by_horizon_fraction": verified / total,
        "possible_by_horizon_fraction": possible / total,
        "clipped_delay_mean": {"lower": fsum(item.delay_lower for item in bounds) / total,
                               "upper": fsum(item.delay_upper for item in bounds) / total},
    }


def _compare_at(base, candidate, metric, unit, horizon, period, deadline):
    a, b = ([_bounds(item, metric, unit, horizon, period, deadline) for item in arm] for arm in (base, candidate))
    n = len(a)
    a_summary, b_summary = _describe(a), _describe(b)
    a_mean, b_mean = a_summary["clipped_delay_mean"], b_summary["clipped_delay_mean"]
    definite_wins = sum(right.verified and not left.possible for left, right in zip(a, b, strict=True))
    possible_wins = sum(right.possible and not left.verified for left, right in zip(a, b, strict=True))
    definite_losses = sum(left.verified and not right.possible for left, right in zip(a, b, strict=True))
    possible_losses = sum(left.possible and not right.verified for left, right in zip(a, b, strict=True))
    return {
        "horizon": horizon, "baseline": a_summary, "candidate": b_summary,
        "paired": {
            "verified_fraction_difference": b_summary["verified_by_horizon_fraction"] - a_summary["verified_by_horizon_fraction"],
            "timely_fraction_difference_bounds": {"lower": (definite_wins - possible_losses) / n,
                                                   "upper": (possible_wins - definite_losses) / n},
            "clipped_delay_mean_difference_bounds": {"lower": b_mean["lower"] - a_mean["upper"],
                                                     "upper": b_mean["upper"] - a_mean["lower"]},
            "episode_wins": {"definite": definite_wins, "possible": possible_wins},
            "episode_losses": {"definite": definite_losses, "possible": possible_losses},
        },
    }


def _curve_horizons(unit, chosen, baseline, candidate):
    key = "frame_horizons" if unit == "frames" else "service_horizons_ms"
    if chosen is None and baseline.get(key) != candidate.get(key):
        raise ValueError("Choose explicit common curve horizons for the two different ledger grids")
    values = tuple(baseline[key] if chosen is None else chosen)
    if (not values or any(not _number(value) or value < 0 for value in values)
            or tuple(sorted(set(values))) != values or unit == "frames" and any(int(value) != value for value in values)):
        raise ValueError("Curve horizons must be unique increasing nonnegative values, integral for native frames")
    return tuple(int(value) for value in values) if unit == "frames" else values


def _check_published_hits(published, unit, metrics):
    for horizon, published_metrics in published.get("within_horizon", {}).get(unit, {}).items():
        for metric, points in metrics.items():
            selected = next((point for point in points if point["horizon"] == float(horizon)), None)
            if selected is None:
                continue
            for arm in ("baseline", "candidate"):
                if selected[arm]["counts"].get("verified", 0) != published_metrics[metric]["hit"][f"{arm}_count"]:
                    raise ValueError("Detailed episode hits disagree with the paired road report")


def _prior_anchor_counts(baseline, candidate):
    counts = Counter((a["prior_track_id"] is not None, b["prior_track_id"] is not None)
                     for a, b in zip(baseline, candidate, strict=True))
    return {"both": counts[True, True], "baseline_only": counts[True, False],
            "candidate_only": counts[False, True], "neither": counts[False, False]}


def compare_service_curves(baseline_path, candidate_path, paired_path, output=None, *, unit=None, horizons=None,
                           kinds=None, strata=("all",)):
    """Compare common episode starts without imputing missing service outcomes."""
    baseline_path, candidate_path, paired_path = map(Path, (baseline_path, candidate_path, paired_path))
    if baseline_path.resolve() == candidate_path.resolve():
        raise ValueError("Use the two separate detailed road episode artifacts")
    if output is not None and Path(output).exists():
        raise ValueError("Choose a fresh road-service curve output path")
    (baseline, baseline_digest), (candidate, candidate_digest), (paired, pair_digest) = (
        _read_evidence(path) for path in (baseline_path, candidate_path, paired_path)
    )
    mode, frame_counts, period, deadline = _validate_artifacts(baseline, candidate, paired)
    if unit is None:
        unit = "service_ms" if mode == "paced_replay" else "frames"
    if unit not in ("frames", "service_ms") or unit == "service_ms" and mode != "paced_replay":
        raise ValueError("Road-service milliseconds require a matched paced replay")
    points = _curve_horizons(unit, horizons, baseline, candidate)
    wanted_kinds = set(COHORTS if kinds is None else kinds)
    wanted_strata = set(strata)
    if not wanted_kinds or not wanted_kinds <= COHORTS or not wanted_strata:
        raise ValueError("Choose known road-service cohorts and at least one stratum")
    published_groups = {(kind, name): group
                        for kind, rows in paired["service_episodes"]["cohorts"].items() for name, group in rows.items()}
    cohort_counts = {key: group["episodes"] for key, group in published_groups.items()}
    a, b = (_validate_details(report, cohort_counts, frame_counts, period, deadline) for report in (baseline, candidate))
    if a.keys() != b.keys():
        raise ValueError("Pairs require the same annotated road service opportunities")

    groups = defaultdict(lambda: ([], []))
    for identity, first in a.items():
        second = b[identity]
        if first["kind"] not in wanted_kinds:
            continue
        for name in wanted_strata.intersection(first["strata"]):
            arms = groups[first["kind"], name]
            arms[0].append(first)
            arms[1].append(second)
    if kinds is not None and wanted_kinds - {kind for kind, _ in groups}:
        raise ValueError("A requested road-service cohort has no selected annotated episodes")
    if wanted_strata != {"all"} and wanted_strata - {name for _, name in groups}:
        raise ValueError("A requested road-service stratum has no selected annotated episodes")
    result = {
        "protocol": CURVE_PROTOCOL, "episode_protocol": EPISODE_PROTOCOL, "measurement_mode": mode,
        **synthetic_evidence(paired["contract"]),
        "unit": unit, "horizons": list(points), "configured_frame_deadline_ms": deadline,
        "offered_fps": paired["contract"]["processing"].get("replay_fps"),
        "annotation_population_sha256": paired["annotation_population_sha256"],
        "cohort_population_sha256": baseline["cohort_population_sha256"],
        "source_frames_sha256": paired["source_frames_sha256"],
        "scope": baseline["evaluation_scope"],
        "excluded_starts": baseline["excluded_starts"],
        "artifact_sha256": {"baseline_detailed_episodes": baseline_digest, "candidate_detailed_episodes": candidate_digest,
                            "verified_pair": pair_digest},
        "denominator": "matched annotated episode starts including unsupported classes and missing anchors",
        "interval_semantics": "conservative finite-cohort bounds under complete follow-up, allowing each arm's unresolved outcomes separately",
        "censoring_rule": "first_unobserved_native_frame_offer",
        "timely_estimand": "verified timely outcomes form the lower curve; unresolved attribution or follow-up may raise the upper curve",
        "same_id_estimand": "recovery of each arm's last uniquely audited prior ID; availability of prior IDs can differ between arms",
        "horizon_origin": "first annotated visible frame of the episode, before processing begins",
        "delay_estimand": "mean time to the event clipped at each horizon; negative candidate-minus-baseline is faster",
        "curves": {},
    }
    for (kind, name), (base, other) in sorted(groups.items()):
        metrics = METRICS if kind in REAPPEARANCE else METRICS[:-1]
        curves = {metric: [_compare_at(base, other, metric, unit, horizon, period, deadline) for horizon in points]
                  for metric in metrics}
        _check_published_hits(published_groups[kind, name], unit, curves)
        summary = {
            "episodes": len(base), "supported_episodes": sum(row["supported_category"] for row in base),
            "sequences": len({row["sequence"] for row in base}),
            "metrics": curves,
        }
        if kind in REAPPEARANCE:
            summary["prior_anchor_episodes"] = _prior_anchor_counts(base, other)
        result["curves"].setdefault(kind, {})[name] = summary
    if output is not None:
        write_json(Path(output), result)
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "paired-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--unit", choices=("frames", "service_ms"))
    parser.add_argument("--horizon", type=float, action="append", help="Repeat in increasing order to override the ledger grid")
    parser.add_argument("--kind", choices=sorted(COHORTS), action="append")
    parser.add_argument("--stratum", action="append", help="Ledger population tag, such as all or class:pedestrian")
    args = parser.parse_args(argv)
    try:
        result = compare_service_curves(args.baseline, args.candidate, args.paired_report, args.output, unit=args.unit,
                                        horizons=args.horizon, kinds=args.kind, strata=args.stratum or ("all",))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json_line({"output": str(args.output), "protocol": result["protocol"], "unit": result["unit"]}))


if __name__ == "__main__":
    main()
