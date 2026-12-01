"""Compare matched road observation and deadline evidence from two recorded runs."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
from math import isfinite
from pathlib import Path
from re import fullmatch

import numpy as np

from ..cache_contract import validate_header
from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import json_line, write_json
from ..detectors import COCO_TO_BDD
from .observability import evaluate_road_files, synthetic_evidence


PROTOCOL = "drivesense-paired-road-evidence-v1"
ROAD_METRICS = (
    "localized_delivery", "confirmed", "detector_miss", "association_failure", "confirmation_pending",
    "below_tracker_threshold", "track_localization_failure", "coverage_ambiguous", "identity_ambiguous",
    "stage_ambiguous", "attribution_ambiguous", "identity_discontinuous", "identity_restored",
    "gt_with_prior_track_anchor", "late_frame", "dropped_frame",
)


@dataclass
class FrameEvidence:
    planned: int = 0
    timely: int = 0
    late: int = 0
    dropped: int = 0
    crops: int = 0

    def record(self, row, status, uses_appearance):
        self.planned += 1
        if status != "complete":
            setattr(self, status, getattr(self, status) + 1)
        if status != "dropped" and uses_appearance:
            work = row.get("appearance_work")
            if not isinstance(work, dict):
                raise ValueError("Appearance comparison requires a crop ledger on every processed frame")
            encoded, eligible = work.get("encoded_crops"), work.get("eligible_crops")
            if type(encoded) is not int or type(eligible) is not int or not 0 <= encoded <= eligible:
                raise ValueError("Invalid executed crop or eligibility count")
            self.crops += encoded


def _sha(value):
    return isinstance(value, str) and fullmatch(r"[0-9a-f]{64}", value) is not None


@contextmanager
def _track_stream(path):
    with path.open(encoding="utf-8") as handle:
        header = json.loads(next(handle, "{}"))
        if header.get("type") != "tracks" or header.get("version") != 1 or not isinstance(header.get("manifest"), dict):
            raise ValueError("Comparison requires a DriveSense tracks stream with a manifest")
        yield header["manifest"], (json.loads(line) for line in handle)


def _fixed_contract(manifest):
    cfg = manifest["config"]
    detector = cfg["detector"]
    source = manifest["source"]
    mode = manifest.get("measurement_mode")
    models = manifest.get("models", {})
    if mode not in ("cache_replay", "offline", "paced_replay") or source.get("kind") != "mot":
        raise ValueError("Comparison requires two BDD MOT runs using the same recorded measurement mode")
    if (cfg.get("routing") or cfg.get("refresh_interval") or cfg.get("refresh_encoder_checkpoint")
            or detector.get("strong_weights") or detector.get("adaptive_resolution")):
        raise ValueError("Comparison requires a fixed detector and a single appearance space")
    if (cfg.get("tracker_kind") != "adaptive" or cfg.get("frame_stride") != 1
            or cfg.get("fps") not in (None, 5) or cfg.get("perturbation")):
        raise ValueError("Comparison requires native BDD frames and an adaptive tracker audit")
    scope = manifest.get("evaluation_scope") or {}
    if scope.get("role") not in ("development", "final") or not _sha(scope.get("policy_sha256")):
        raise ValueError("Comparison requires an explicit development or final sequence policy")
    names = scope.get("sequences")
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("Comparison requires a unique nonempty sequence list")
    if scope["role"] == "final" and not _sha(scope.get("final_seal_sha256")):
        raise ValueError("Final comparison requires the registered common final seal")
    if mode == "cache_replay":
        input_contract, cache_models = validate_header(manifest.get("detection_cache"))
        cache_digest = manifest.get("detection_cache_sha256")
        if set(cache_models) != {"detector"} or not _sha(cache_digest):
            raise ValueError("Cache comparison needs the same pinned fixed detector cache")
        weights = cache_models["detector"]["sha256"]
    else:
        input_contract, cache_digest = None, None
        weights = models.get("detector", {}).get("sha256")
        if not _sha(weights):
            raise ValueError("Live comparison needs the recorded detector weight digest")
    appearance = models.get("encoder", {}).get("sha256")
    if (cfg.get("encoder_checkpoint") and not _sha(appearance)) or (appearance is not None and not _sha(appearance)):
        raise ValueError("Appearance comparison needs the recorded encoder artifact digest")
    appearance_sidecar = models.get("encoder_contract", {}).get("sha256")
    if cfg.get("encoder_checkpoint", "") and str(cfg["encoder_checkpoint"]).lower().endswith(".onnx") and not _sha(appearance_sidecar):
        raise ValueError("ONNX appearance lacks its recorded input contract")
    period, deadline = cfg.get("replay_fps"), cfg.get("replay_deadline_ms")
    if mode == "paced_replay" and not all(type(item) in (int, float) and isfinite(item) and item > 0
                                         for item in (period, deadline)):
        raise ValueError("Paced comparison requires a recorded offered frame rate and deadline")
    if mode != "paced_replay" and (period is not None or deadline is not None or mode == "offline" and manifest.get("detection_cache")):
        raise ValueError("Measurement mode conflicts with its replay inputs")
    class_space = detector.get("class_space")
    if class_space not in ("bdd", "coco"):
        raise ValueError("Unknown detector class space")
    return {
        "mode": mode, "source_kind": source["kind"], "sequences": sorted(names),
        "role": scope["role"], "split_policy_sha256": scope["policy_sha256"],
        "final_seal_sha256": scope.get("final_seal_sha256"),
        "detector": {key: val for key, val in detector.items() if key not in ("weights", "strong_weights")},
        "detector_sha256": weights, "encoder_sha256": appearance, "encoder_contract_sha256": appearance_sidecar,
        "cache_sha256": cache_digest, "cache_contract": input_contract,
        "processing": {key: cfg.get(key) for key in (
            "batch_size", "fps", "precision", "device", "frame_stride", "replay_fps", "replay_deadline_ms",
        )},
        "environment": {key: manifest.get(key) for key in ("python", "platform", "dependencies")},
        **synthetic_evidence(manifest),
    }


def _timestamp(value):
    return type(value) in (int, float) and isfinite(value)


def _frame_status(row, deadline_ms):
    replay = row.get("replay")
    if deadline_ms is None:
        if replay is not None:
            raise ValueError("Unpaced observations cannot carry paced completion status")
        return "complete"
    if not isinstance(replay, dict):
        raise ValueError("Paced comparison requires one status for every offered frame")
    status, scheduled, finished = (replay.get(key) for key in ("status", "scheduled_ms", "finished_ms"))
    if not _timestamp(scheduled) or status not in ("timely", "late", "dropped"):
        raise ValueError("Invalid paced frame status or clock")
    if status == "dropped":
        if finished is not None or row.get("detector") is not None or row.get("tracks") or row.get("detections"):
            raise ValueError("Dropped frames cannot carry completed tracking results")
    else:
        if not _timestamp(finished) or finished < scheduled:
            raise ValueError("Paced completion requires a valid finished time")
        latency = finished - scheduled
        if abs(latency - deadline_ms) > 1e-7 and (latency <= deadline_ms) != (status == "timely"):
            raise ValueError("Paced completion status disagrees with the deadline clock")
    return status


def _detected(row, contract):
    detector = row.get("detector")
    fixed = contract["detector"]
    if (not isinstance(detector, dict) or detector.get("name") != "base"
            or detector.get("resolution") != fixed.get("resolution") or detector.get("kind") != fixed.get("kind")):
        raise ValueError("A completed frame differs from the fixed detector configuration")
    actual = detector.get("model_sha256")
    if (actual is not None or contract["mode"] != "cache_replay") and actual != contract["detector_sha256"]:
        raise ValueError("A completed frame lacks the registered detector identity")
    detections = row.get("detections")
    if not isinstance(detections, list):
        raise ValueError("Comparison needs detector-stage audits from both runs")
    return [(record["class_id"], record["bbox"], record["confidence"]) for record in detections]


def _consume_pairs(left_rows, right_rows, contract):
    deadlines = contract["processing"]["replay_deadline_ms"]
    offered_period = 1000 / contract["processing"]["replay_fps"] if deadlines is not None else None
    allowed = set(contract["sequences"])
    digest = sha256()
    frames = defaultdict(lambda: (FrameEvidence(), FrameEvidence()))
    for offered_index, (left, right) in enumerate(zip_longest(left_rows, right_rows)):
        if left is None or right is None or left["frame"] != right["frame"]:
            raise ValueError("Runs disagree on the planned ordered frame list")
        frame, rgb = left["frame"], left.get("rgb_sha256")
        if not _sha(rgb) or rgb != right.get("rgb_sha256"):
            raise ValueError("Runs lack identical RGB evidence for an offered frame")
        sequence = frame["sequence"]
        source_time = frame.get("time_seconds")
        if (sequence not in allowed or frame["index"] != frames[sequence][0].planned
                or not _timestamp(source_time) or abs(source_time - frame["index"] / 5) > 1e-7):
            raise ValueError("Runs omit, repeat, or reorder an official sequence frame")
        left_status, right_status = [_frame_status(row, deadlines) for row in (left, right)]
        if offered_period is not None and any(
            abs(row["replay"]["scheduled_ms"] - offered_index * offered_period) > 1e-5 for row in (left, right)
        ):
            raise ValueError("Runs assign different planned arrival times or violate the offered cadence")
        detector_rows = [_detected(row, contract) if status != "dropped" else None
                         for row, status in ((left, left_status), (right, right_status))]
        if all(row is not None for row in detector_rows) and detector_rows[0] != detector_rows[1]:
            raise ValueError("Completed frames contain different ordered detector boxes, scores or classes")
        for ledger, status, row in zip(frames[sequence], (left_status, right_status), (left, right), strict=True):
            ledger.record(row, status, uses_appearance=contract["encoder_sha256"] is not None)
        digest.update(json_line([frame, rgb]).encode("utf-8") + b"\n")
    if set(frames) != allowed:
        raise ValueError("An evaluation sequence is missing from the planned input")
    return dict(frames), digest.hexdigest()


def _estimate(numerators_a, numerators_b, exposure, seed, samples):
    counts = np.asarray((numerators_a, numerators_b, exposure), dtype=np.float64)
    total = counts.sum(axis=1)
    if total[2] == 0:
        return None
    point = total[:2] / total[2]
    active = counts[2] > 0
    clusters = int(active.sum())
    interval = None
    if clusters >= 2 and samples:
        counts = counts[:, active]
        differences = counts[1] - counts[0]
        interval = [0., 0.]
        if differences.any():
            rng = np.random.default_rng(seed)
            ratios = []
            for start in range(0, samples, 256):
                draw = rng.integers(clusters, size=(min(256, samples - start), clusters))
                ratios.extend((differences[draw].sum(axis=1) / counts[2][draw].sum(axis=1)).tolist())
            interval = np.quantile(ratios, [.025, .975]).tolist()
    return {"baseline": float(point[0]), "candidate": float(point[1]), "difference": float(point[1] - point[0]),
            "paired_sequence_bootstrap_95": interval, "supporting_sequences": clusters,
            "denominator": int(total[2]), "baseline_count": int(total[0]), "candidate_count": int(total[1])}


def _compare_strata(first, second, sequences, seed, samples):
    populations = first.get("annotation_population_sha256"), second.get("annotation_population_sha256")
    if (first.get("gt_missing_frames") or second.get("gt_missing_frames") or first["protocol"] != second["protocol"]
            or first["labels_sha256"] != second["labels_sha256"] or set(first["labels_sha256"]) != set(sequences)
            or not _sha(populations[0]) or populations[0] != populations[1]
            or first["stratum_contract"] != second["stratum_contract"]):
        raise ValueError("GT coverage, annotation identity or road stratification protocol differs")
    baseline, candidate = first["by_sequence"], second["by_sequence"]
    strata = sorted(set(first["strata"]) | set(second["strata"]))
    result = {}
    for name in strata:
        left = [baseline.get(seq, {}).get(name, {}) for seq in sequences]
        right = [candidate.get(seq, {}).get(name, {}) for seq in sequences]
        population = [row.get("eligible_gt", 0) for row in left]
        support = [row.get("supported_gt", 0) for row in left]
        if (population != [row.get("eligible_gt", 0) for row in right]
                or support != [row.get("supported_gt", 0) for row in right]):
            raise ValueError(f"Different GT denominator for road stratum {name!r}")
        row = {"eligible_gt": sum(population), "supported_gt": sum(support)}
        for metric in ROAD_METRICS:
            row[metric] = _estimate([item.get(metric, 0) for item in left],
                                    [item.get(metric, 0) for item in right], population, seed, samples)
        result[name] = row
    return result


def _compare_episode_groups(first, second, sequences, seed, samples):
    for field in ("protocol", "cohort_population_sha256", "frame_horizons", "service_horizons_ms", "excluded_starts"):
        if first[field] != second[field]:
            raise ValueError("Road service episode populations or horizons differ")
    baseline, candidate = first["by_sequence"], second["by_sequence"]
    reports = {}
    for kind, strata in first["cohorts"].items():
        reports[kind] = {}
        for stratum, group in strata.items():
            left = [baseline[seq].get(kind, {}).get(stratum, {}) for seq in sequences]
            right = [candidate[seq].get(kind, {}).get(stratum, {}) for seq in sequences]
            population = [row.get("episodes", 0) for row in left]
            coverage = [row.get("supported_episodes", 0) for row in left]
            if (population != [row.get("episodes", 0) for row in right]
                    or coverage != [row.get("supported_episodes", 0) for row in right]):
                raise ValueError("Paired road service cohort denominator differs")
            horizons = reports[kind].setdefault(stratum, {
                "episodes": sum(population), "supported_episodes": sum(coverage),
                "sequences_with_support": sum(value > 0 for value in coverage), "within_horizon": {},
                "supported_informative_within_horizon": {},
            })
            for unit, times in group["within_horizon"].items():
                horizons["within_horizon"][unit] = {}
                horizons["supported_informative_within_horizon"][unit] = {}
                for time, measures in times.items():
                    results = horizons["within_horizon"][unit].setdefault(time, {})
                    informative = horizons["supported_informative_within_horizon"][unit].setdefault(time, {})
                    for metric in measures:
                        a, b = [[row.get("within_horizon", {}).get(unit, {}).get(time, {}).get(metric, {}) for row in arm]
                                for arm in (left, right)]
                        if any(population != [sum(row.values()) for row in arm] for arm in (a, b)):
                            raise ValueError("Road service dispositions did not close their common denominator")
                        keys = {"hit", "ambiguous", "unmet_with_observed_followup"}.union(*(row.keys() for row in (*a, *b)))
                        results[metric] = {
                            key: _estimate([row.get(key, 0) for row in a], [row.get(key, 0) for row in b],
                                           population, seed, samples)
                            for key in sorted(keys)
                        }
                        informative[metric] = {
                            label: sum(row.get("supported_informative_within_horizon", {}).get(unit, {})
                                       .get(time, {}).get(metric, 0) for row in arm)
                            for label, arm in (("baseline", left), ("candidate", right))
                        }
    return {"protocol": first["protocol"], "cohort_population_sha256": first["cohort_population_sha256"],
            "denominator": "all_annotated_episode_starts_with_explicit_censoring",
            "excluded_starts": first["excluded_starts"], "cohorts": reports}


def compare_roads(baseline, candidate, ground_truth, *, seed=19, samples=2000, service_episodes=False,
                  service_horizons_ms=None, episode_sinks=None):
    """Validate pairing before computing candidate-minus-baseline effects."""
    if type(seed) is not int or not 0 <= seed < 2**32 or type(samples) is not int or not 0 <= samples <= 20_000:
        raise ValueError("Choose a nonnegative seed and between 0 and 20000 bootstrap replicates")
    if (service_horizons_ms is not None or episode_sinks is not None) and not service_episodes:
        raise ValueError("Custom road service horizons or sinks require service episode evaluation")
    baseline, candidate = Path(baseline).resolve(), Path(candidate).resolve()
    if baseline == candidate:
        raise ValueError("Comparison needs two independently recorded result artifacts")
    with _track_stream(baseline) as (first, source_a), _track_stream(candidate) as (second, source_b):
        contract, other = _fixed_contract(first), _fixed_contract(second)
        if contract != other:
            different = sorted(key for key in contract if contract[key] != other[key])
            raise ValueError("Fixed comparison contract differs: " + ", ".join(different))
        frames, identity = _consume_pairs(source_a, source_b, contract)
    if service_episodes:
        from .road_episodes import road_episode_reports

        horizons = {} if service_horizons_ms is None else {"service_horizons_ms": tuple(service_horizons_ms)}
        sink_a, sink_b = (None, None) if episode_sinks is None else episode_sinks
        episode_a, road_a = road_episode_reports(baseline, ground_truth, episode_sink=sink_a, **horizons)
        episode_b, road_b = road_episode_reports(candidate, ground_truth, episode_sink=sink_b, **horizons)
    else:
        supported = set(TRACK_CLASSES)
        if contract["detector"]["class_space"] == "coco":
            supported &= set(COCO_TO_BDD.values())
        road_a = evaluate_road_files(baseline, ground_truth, supported_classes=supported, include_events=False)
        road_b = evaluate_road_files(candidate, ground_truth, supported_classes=supported, include_events=False)
    sequences = contract["sequences"]
    seen = {key: pair[0].planned for key, pair in frames.items()}
    if seen != road_a.get("annotation_frames_by_sequence") or seen != road_b.get("annotation_frames_by_sequence"):
        raise ValueError("Paired comparison requires complete annotated sequence workloads")
    strata = _compare_strata(road_a, road_b, sequences, seed, samples)
    frame_counts = [frames[sequence] for sequence in sequences]
    planned = [left.planned for left, _ in frame_counts]

    def by_planned_frame(metric):
        return _estimate([getattr(left, metric) for left, _ in frame_counts],
                         [getattr(right, metric) for _, right in frame_counts], planned, seed, samples)

    paced = {}
    if contract["mode"] == "paced_replay":
        paced = {outcome: by_planned_frame(outcome) for outcome in ("timely", "late", "dropped")}
    report = {
        "protocol": PROTOCOL, "road_audit_protocol": road_a["protocol"], "source_frames_sha256": identity,
        **synthetic_evidence(contract),
        "contract": contract, "annotation_population_sha256": road_a["annotation_population_sha256"],
        "labels_sha256": road_a["labels_sha256"], "baseline_tracks_sha256": road_a["tracks_sha256"],
        "candidate_tracks_sha256": road_b["tracks_sha256"], "bootstrap": {"seed": seed, "replicates": samples},
        "planned_frames": sum(planned), "unlabeled_frames": road_a.get("gt_unlabeled_frames", 0),
        "deadline_outcomes": paced,
        "crops_per_offered_frame": by_planned_frame("crops") if contract["encoder_sha256"] else None,
        "strata": strata,
    }
    if service_episodes:
        report["service_episodes"] = _compare_episode_groups(episode_a, episode_b, sequences, seed, samples)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "ground-truth", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--service-episodes", action="store_true", help="Compare aligned first and returning visibility episodes")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output path")
    try:
        report = compare_roads(args.baseline, args.candidate, args.ground_truth, seed=args.seed, samples=args.samples,
                               service_episodes=args.service_episodes)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    write_json(args.output, report)
    print(json_line({"output": str(args.output), "protocol": PROTOCOL, "planned_frames": report["planned_frames"]}))


if __name__ == "__main__":
    main()
