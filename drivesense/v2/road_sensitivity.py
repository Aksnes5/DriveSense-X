"""Audit a declared road service decision under censoring and sequence omission."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path

from ..datasets.common import json_line, write_json
from ..learning.contract import sha256_string
from .observability import REAPPEARANCE, synthetic_evidence
from .road_episodes import COHORTS, EPISODE_PROTOCOL, METRICS
from .road_service_curve import (
    CURVE_PROTOCOL, _bounds, _check_published_hits, _read_evidence, _validate_artifacts, _validate_details,
)


PLAN_PROTOCOL = "drivesense-road-service-sensitivity-plan-v1"
AUDIT_PROTOCOL = "drivesense-road-service-sensitivity-v1"
ENDPOINT_FIELDS = frozenset(("cohort", "stratum", "metric", "horizon", "max_loss_pp",
                             "min_informative_episodes", "min_sequences"))
DEFINITE_SUPPORTED_OUTCOMES = frozenset(("verified", "known_miss"))


def _finite_number(value):
    try:
        return type(value) in (int, float) and isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class _Endpoint:
    cohort: str
    stratum: str
    metric: str
    horizon: int | float
    max_loss_pp: int | float
    min_informative_episodes: int
    min_sequences: int

    @property
    def identity(self):
        return self.cohort, self.stratum, self.metric, self.horizon

    @classmethod
    def read(cls, value, unit):
        if not isinstance(value, dict) or value.keys() != ENDPOINT_FIELDS:
            raise ValueError("Each sensitivity endpoint requires the declared horizon, stratum, margin and support gates")
        cohort, metric = value["cohort"], value["metric"]
        stratum, horizon, margin = (value[key] for key in ("stratum", "horizon", "max_loss_pp"))
        if (not isinstance(cohort, str) or cohort not in COHORTS or not isinstance(metric, str) or metric not in METRICS
                or metric == "same_id_recovery" and cohort not in REAPPEARANCE):
            raise ValueError("Endpoint metric must be available for its declared road cohort")
        if not isinstance(stratum, str) or not stratum.strip() or stratum != stratum.strip():
            raise ValueError("Road endpoint requires an exact nonempty stratum name")
        if not _finite_number(horizon) or horizon < 0 or unit == "frames" and int(horizon) != horizon:
            raise ValueError("Road sensitivity horizons must be nonnegative and integral for frames")
        if not _finite_number(margin) or not 0 <= margin <= 100:
            raise ValueError("Register a maximum loss in percentage points between zero and 100")
        if any(type(value[key]) is not int or value[key] < 1 for key in ("min_informative_episodes", "min_sequences")):
            raise ValueError("Register positive minimum informative episode and sequence counts")
        return cls(**value)


def _unique_entries(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Sensitivity plan contains duplicate JSON keys")
    return result


def _read_plan(path, digest):
    if not sha256_string(digest):
        raise ValueError("Provide the previously recorded sensitivity plan SHA-256")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("Sensitivity plan digest differs from the registered SHA-256")
    raw = json.loads(payload, object_pairs_hook=_unique_entries)
    if (not isinstance(raw, dict) or raw.keys() != {"protocol", "scope", "unit", "primary", "sensitivity"}
            or raw["protocol"] != PLAN_PROTOCOL or raw["unit"] not in ("frames", "service_ms")):
        raise ValueError("Unsupported or incomplete road sensitivity plan")
    scope = raw["scope"]
    if not isinstance(scope, dict) or scope.get("role") not in ("development", "final"):
        raise ValueError("Register a development or final sensitivity scope")
    scope_fields = {"role", "split_policy_sha256"}
    if scope["role"] == "final":
        scope_fields.add("final_seal_sha256")
    if scope.keys() != scope_fields or any(not sha256_string(scope[key]) for key in scope_fields - {"role"}):
        raise ValueError("Sensitivity scope requires the split-policy digest and, for final, the final seal digest")
    grid = raw["sensitivity"]
    if not isinstance(grid, list) or not grid:
        raise ValueError("Register a nonempty sensitivity grid separately from the primary endpoint")
    primary = _Endpoint.read(raw["primary"], raw["unit"])
    sensitivity = [_Endpoint.read(row, raw["unit"]) for row in grid]
    if len({endpoint.identity for endpoint in (primary, *sensitivity)}) != 1 + len(sensitivity):
        raise ValueError("Register the primary endpoint and each sensitivity cell exactly once")
    return raw["unit"], scope, primary, sensitivity


def _sequence_counts(episodes, endpoint, unit, period, deadline):
    counts = defaultdict(Counter)
    for baseline, candidate in episodes:
        sequence = counts[baseline["sequence"]]
        a = _bounds(baseline, endpoint.metric, unit, endpoint.horizon, period, deadline)
        b = _bounds(candidate, endpoint.metric, unit, endpoint.horizon, period, deadline)
        sequence["episode_starts"] += 1
        sequence["detector_supported"] += baseline["supported_category"]
        sequence["joint_definite_supported"] += a.status in DEFINITE_SUPPORTED_OUTCOMES and b.status in DEFINITE_SUPPORTED_OUTCOMES
        for arm, bound in (("baseline", a), ("candidate", b)):
            sequence[f"{arm}.verified"] += bound.verified
            sequence[f"{arm}.possible"] += bound.possible
            sequence[f"{arm}.status.{bound.status}"] += 1
    return counts


def _arm_counts(counts, arm):
    prefix = f"{arm}.status."
    return {"verified": counts[f"{arm}.verified"], "possible": counts[f"{arm}.possible"],
            "statuses": {key[len(prefix):]: count for key, count in sorted(counts.items()) if key.startswith(prefix) and count}}


def _estimate(counts, contributing, informative, endpoint):
    total = counts["episode_starts"]
    baseline, candidate = (_arm_counts(counts, arm) for arm in ("baseline", "candidate"))
    result = {"episode_starts": total, "detector_supported_episode_starts": counts["detector_supported"],
              "joint_definite_supported_episodes": counts["joint_definite_supported"],
              "contributing_sequences": contributing, "informative_sequences": informative,
              "baseline": baseline, "candidate": candidate, "verified_difference_pp": None,
              "identification_bounds_pp": None}
    if not total:
        result["decision"] = "insufficient_evidence"
        return result
    lower = Fraction(100 * (candidate["verified"] - baseline["possible"]), total)
    upper = Fraction(100 * (candidate["possible"] - baseline["verified"]), total)
    margin_floor = -Fraction(str(endpoint.max_loss_pp))
    result["verified_difference_pp"] = float(Fraction(100 * (candidate["verified"] - baseline["verified"]), total))
    result["identification_bounds_pp"] = {"lower": float(lower), "upper": float(upper)}
    if counts["joint_definite_supported"] < endpoint.min_informative_episodes or informative < endpoint.min_sequences:
        result["decision"] = "insufficient_evidence"
    elif lower >= margin_floor:
        result["decision"] = "noninferior_under_bounds"
    elif upper < margin_floor:
        result["decision"] = "material_loss_under_bounds"
    else:
        result["decision"] = "unresolved_under_bounds"
    return result


def _audit_cell(episodes, endpoint, published, unit, period, deadline):
    sequences = _sequence_counts(episodes, endpoint, unit, period, deadline)
    total = sum(sequences.values(), Counter())
    informative = sum(item["joint_definite_supported"] > 0 for item in sequences.values())
    full = _estimate(total, len(sequences), informative, endpoint)
    if published is not None:
        point = {"horizon": endpoint.horizon, **{
            arm: {"counts": {"verified": full[arm]["verified"]}} for arm in ("baseline", "candidate")
        }}
        _check_published_hits(published, unit, {endpoint.metric: [point]})
    omissions = []
    sequence_counts = {}
    for sequence, counts in sorted(sequences.items()):
        informative_retained = informative - (counts["joint_definite_supported"] > 0)
        omissions.append({"omitted_sequence": sequence, **_estimate(
            total - counts, len(sequences) - 1, informative_retained, endpoint,
        )})
        sequence_counts[sequence] = {"episode_starts": counts["episode_starts"],
                                     "detector_supported_episode_starts": counts["detector_supported"],
                                     "joint_definite_supported_episodes": counts["joint_definite_supported"],
                                     **{arm: _arm_counts(counts, arm) for arm in ("baseline", "candidate")}}
    return {"endpoint": asdict(endpoint), "pooled": full, "by_sequence": sequence_counts, "leave_one_sequence_out": omissions,
            "stable_under_omission": bool(omissions) and all(
                item["decision"] == "noninferior_under_bounds" for item in (full, *omissions)
            )}


def audit_road_sensitivity(plan, plan_sha256, baseline_path, candidate_path, paired_path, output=None):
    """Read the pinned analysis grid and verify it against both detailed road ledgers."""
    unit, scope, primary, sensitivity = _read_plan(Path(plan), plan_sha256)
    baseline_path, candidate_path, paired_path = map(Path, (baseline_path, candidate_path, paired_path))
    if baseline_path.resolve() == candidate_path.resolve():
        raise ValueError("Use independent detailed episode reports for the two arms")
    if output is not None and Path(output).exists():
        raise ValueError("Choose a fresh road sensitivity output path")
    (baseline, baseline_digest), (candidate, candidate_digest), (paired, paired_digest) = (
        _read_evidence(path) for path in (baseline_path, candidate_path, paired_path)
    )
    mode, frame_counts, period, deadline = _validate_artifacts(baseline, candidate, paired)
    if any(paired["contract"].get(key) != value for key, value in scope.items()):
        raise ValueError("Road sensitivity evidence differs from the registered sequence scope")
    if unit == "service_ms" and mode != "paced_replay":
        raise ValueError("Road sensitivity milliseconds require matched paced replay")
    published = {(kind, stratum): row for kind, strata in paired["service_episodes"]["cohorts"].items()
                 for stratum, row in strata.items()}
    group_sizes = {group: row["episodes"] for group, row in published.items()}
    left, right = (_validate_details(arm, group_sizes, frame_counts, period, deadline) for arm in (baseline, candidate))
    if left.keys() != right.keys():
        raise ValueError("Road sensitivity requires the same annotated service episode starts")

    wanted = defaultdict(set)
    for endpoint in (primary, *sensitivity):
        wanted[endpoint.cohort].add(endpoint.stratum)
    groups = defaultdict(list)
    for identity, start in left.items():
        for stratum in wanted[start["kind"]].intersection(start["strata"]):
            groups[start["kind"], stratum].append((start, right[identity]))

    audited = []
    for endpoint in (primary, *sensitivity):
        key = endpoint.cohort, endpoint.stratum
        audited.append(_audit_cell(groups[key], endpoint, published.get(key), unit, period, deadline))
    main, *grid = audited
    result = {
        "protocol": AUDIT_PROTOCOL, "plan_protocol": PLAN_PROTOCOL, "plan_sha256": plan_sha256,
        **synthetic_evidence(paired["contract"]),
        "supporting_protocols": {"episodes": EPISODE_PROTOCOL, "service_curve": CURVE_PROTOCOL, "paired": paired["protocol"]},
        "unit": unit, "scope": scope, "scoped_sequences": sorted(frame_counts), "measurement_mode": mode,
        "offered_fps": paired["contract"]["processing"]["replay_fps"],
        "configured_frame_deadline_ms": deadline, "source_frames_sha256": paired["source_frames_sha256"],
        "annotation_population_sha256": paired["annotation_population_sha256"],
        "cohort_population_sha256": baseline["cohort_population_sha256"], "excluded_starts": baseline["excluded_starts"],
        "artifact_sha256": {"baseline_detailed_episodes": baseline_digest, "candidate_detailed_episodes": candidate_digest,
                            "verified_pair": paired_digest, "baseline_tracks": baseline["tracks_sha256"],
                            "candidate_tracks": candidate["tracks_sha256"]},
        "fixed_model_sha256": {"detector": paired["contract"]["detector_sha256"],
                               "encoder": paired["contract"]["encoder_sha256"], "cache": paired["contract"]["cache_sha256"]},
        "estimand": "candidate_minus_baseline_endpoint_rate_per_all_annotated_episode_starts_in_percentage_points",
        "censoring_rule": "first_unobserved_native_frame_offer",
        "support_rule": "both_arms_definite_with_detector_support_in_each_pooled_or_omitted_population",
        "inference_scope": "finite_cohort_identification_bounds_and_contributing_sequence_omission_diagnostics",
        "registration_scope": "content_digest_and_evaluation_scope_verified_registration_time_external",
        "primary": main, "sensitivity": grid,
        "stability": {"primary_pooled_decision": main["pooled"]["decision"],
                      "primary_stable_under_omission": main["stable_under_omission"],
                      "sensitivity_cells_stable_under_omission": sum(row["stable_under_omission"] for row in grid),
                      "sensitivity_cells_declared": len(grid),
                      "all_declared_cells_support_noninferiority": all(row["stable_under_omission"] for row in audited)},
    }
    if output is not None:
        write_json(Path(output), result)
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "baseline", "candidate", "paired-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True, help="Digest recorded before evaluating the registered grid")
    args = parser.parse_args(argv)
    try:
        result = audit_road_sensitivity(args.plan, args.plan_sha256, args.baseline, args.candidate, args.paired_report, args.output)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json_line({"output": str(args.output), "protocol": result["protocol"], "stability": result["stability"]}))


if __name__ == "__main__":
    main()
