"""Paired development-set MOT comparisons with explicit replay scope."""

import argparse
import math
from pathlib import Path

from drivesense.datasets.common import read_json
from drivesense.datasets.partitions import load_policy
from scripts.v4_core_gpu_campaign.resume_guard import fingerprint

METRICS = ("HUMAN_HOTA", "HUMAN_AssA", "VEHICLE_HOTA", "HUMAN_IDSW", "encoded_crops", "P95_ms")
ARCHIVE_PAIRS = (
    ("Selective vs full", "e02-selective-ambiguity-heuristic", "e02-full-heuristic"),
    ("Selective vs no appearance", "e02-selective-ambiguity-heuristic", "e02-no-appearance-heuristic"),
    ("IoU vs heuristic without appearance", "e02-no-appearance-iou", "e02-no-appearance-heuristic"),
    ("Motion recovery with uncertainty", "e05-uncertainty-motion-recovery", "e05-uncertainty-kalman"),
    ("Motion recovery with ambiguity", "e05-ambiguity-motion-recovery", "e05-ambiguity-kalman"),
    ("Selective BCE logit correction", "e03-d1-bce-selective-corrected", "e03-d1-bce-selective-raw"),
)


def recovery_pairs(appearance):
    for family, baseline in (("no_appearance", "heuristic_no_appearance_iou55"),
                             ("ambiguity", "drivesense_ambiguity_selective")):
        if family == "ambiguity" and not appearance:
            continue
        for gate in (45, 35):
            yield (f"{family.replace('_', ' ')} 0.{gate} vs 0.55",
                   f"heuristic_{family}_iou{gate}", baseline)


def _scope(runtime):
    counts = runtime["frame_counts"]
    source = runtime["source_contract"]
    evaluation = runtime["evaluation_scope"]
    latency = runtime["per_frame_excluding_acquisition_latency"]
    n = counts["processed"]
    sequences = evaluation["sequences"]
    if (runtime["measurement_mode"] != "cache_replay" or evaluation["role"] != "development"
            or source["source_kind"] != "mot" or not source["frames_sha256"]
            or not evaluation["policy_sha256"] or not sequences or len(set(sequences)) != len(sequences)
            or type(n) is not int or n <= 0 or n != counts["planned"]
            or counts["dropped"] != 0 or n != latency["count"]):
        raise ValueError("Expected complete development MOT cache replay")
    return {"frames": n, "sequences": len(sequences), "source": source,
            "policy_sha256": evaluation["policy_sha256"], "sequence_digest": fingerprint(sorted(sequences))}


def compare(rows, pairs, *, archive=None):
    """Check all supplied arms, then compute candidate minus reference at full precision."""
    values = {}
    scope = None
    for row in rows:
        arm = row["arm"]
        if arm in values:
            raise ValueError(f"Duplicate arm {arm}")
        path = (archive / "metrics" / "arms" / arm / f"{arm}.tracks.runtime.json"
                if archive else Path(row["runtime_path"]))
        runtime = read_json(path)
        current = _scope(runtime)
        if scope is not None and scope != current:
            raise ValueError(f"Incompatible replay scope for {arm}")
        scope = current
        p95 = runtime["per_frame_excluding_acquisition_latency"]["p95_ms"]
        if row.get("P95_ms") not in (None, p95) or row["encoded_crops"] != runtime["encoded_crops"]:
            raise ValueError(f"Inconsistent runtime metrics for {arm}")
        metrics = {k: row.get(k) for k in METRICS}
        metrics["P95_ms"] = p95
        for key, value in metrics.items():
            if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
                    or (key in METRICS[:3] and value > 1)
                    or (key in ("encoded_crops", "HUMAN_IDSW") and not float(value).is_integer())):
                raise ValueError(f"Invalid {arm} {key}")
        values[arm] = metrics

    comparisons = []
    for label, candidate, reference in pairs:
        if candidate not in values or reference not in values:
            raise ValueError(f"Missing comparison arm for {label}")
        delta = {k: values[candidate][k] - values[reference][k] for k in METRICS}
        comparisons.append(dict(label=label, candidate=candidate, reference=reference, delta=delta))
    if not comparisons:
        raise ValueError("No comparisons specified")
    return dict(scope=scope, metrics=values, comparisons=comparisons)


def compare_sweep(rows, *, appearance, policy, inputs, weights, cache):
    """Use the S6 input manifest to bind the comparison to its detector and cache."""
    result = compare(rows, recovery_pairs(appearance))
    scope = result["scope"]
    expected = sorted(load_policy(policy)["development"])
    if (scope["sequence_digest"] != fingerprint(expected)
            or scope["policy_sha256"] != inputs[str(policy.resolve())]):
        raise ValueError("Replay does not match the requested development split")
    result["detector_sha256"] = inputs[str(weights.resolve())]
    result["cache_sha256"] = inputs[str(cache.resolve())]
    return result


def archived(root):
    rows = read_json(root / "exports/ARMS_28.json")
    if len(rows) != 28 or any(r["status"] != "passed" for r in rows):
        raise ValueError("Expected all 28 successful archived runs")
    detectors = {r["detector_sha256"] for r in rows}
    if len(detectors) != 1 or not all(detectors):
        raise ValueError("Different or missing detector checkpoints")
    result = compare(rows, ARCHIVE_PAIRS, archive=root)
    result["detector_sha256"] = detectors.pop()
    return result


def markdown(title, result):
    scope = result["scope"]
    lines = [f"# {title}", "",
             f"{len(result['metrics'])} arms · {scope['sequences']} sequences · {scope['frames']:,} frames",
             "", "Development cache replay. P95 excludes acquisition and live detection. "
             "Deltas are candidate minus reference. Lower ID switches, crop count and latency are preferable. "
             "HOTA and AssA use the 0–1 scale. These aggregate differences do not establish significance.", ""]
    for pair in result["comparisons"]:
        a, b = pair["candidate"], pair["reference"]
        lines.extend([f"## {pair['label']}", "", f"Candidate `{a}`", "", f"Reference `{b}`", "",
                      "| Metric | Ref | Candidate | Δ |", "|---|---:|---:|---:|"])
        for key, name, fmt in zip(METRICS, ("Human HOTA", "Human AssA", "Vehicle HOTA", "Human IDSW",
                                           "Crops", "P95 ms"), (".6f", ".6f", ".6f", ",.0f", ",.0f", ".2f")):
            lines.append(f"| {name} | {result['metrics'][b][key]:{fmt}} | "
                         f"{result['metrics'][a][key]:{fmt}} | {pair['delta'][key]:+{fmt}} |")
        lines.append("")
    lines += ["## Input identity", "", f"Frames `{scope['source']['frames_sha256']}`", "",
              f"Split `{scope['policy_sha256']}`", ""]
    for key in ("detector_sha256", "cache_sha256"):
        if key in result:
            lines += [f"{key} `{result[key]}`", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("research_handoff/v2_1_phase0b_20261204"))
    args = parser.parse_args()
    print(markdown("DriveSense-X · BDD100K paired comparisons", archived(args.archive)), end="")
