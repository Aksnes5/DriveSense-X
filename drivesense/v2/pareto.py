"""Automated multi-metric Pareto frontier analysis for DriveSense-X arms."""

from argparse import ArgumentParser
import csv
from math import isfinite
from pathlib import Path
from typing import Any

from ..datasets.common import atomic_file, read_json, write_json


PARETO_PROTOCOL = "drivesense-v2_1-pareto-v1"
CAUSAL_ONLINE = "causal_online"
OFFLINE_DIAGNOSTIC = "offline_diagnostic_replay"

DEFAULT_OBJECTIVES = (
    ("HOTA_HUMAN", "max"),
    ("encoded_crops", "min"),
)

EXPORT_COLUMNS = (
    "arm_id",
    "arm_category",
    "run_profile",
    "association",
    "feature_policy",
    "calibration_mode",
    "HOTA_HUMAN",
    "HOTA_VEHICLE",
    "HOTA_BIKE",
    "HOTA_DETECTION_WEIGHTED",
    "HOTA_CLASS_MACRO",
    "AssA_HUMAN",
    "DetA_HUMAN",
    "IDF1_HUMAN",
    "IDSW_HUMAN",
    "encoded_crops",
    "encoder_calls",
    "p95_ms",
    "p99_ms",
    "road_service_400ms",
    "pareto_status",
    "dominated_by",
    "causal_pareto_status",
    "causal_dominated_by",
)


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if isfinite(numeric) else None


def _integer(value: Any) -> int | None:
    numeric = _finite(value)
    return int(round(numeric)) if numeric is not None else None


def _dominates(left: dict[str, Any], right: dict[str, Any], objectives: tuple[tuple[str, str], ...],
               *, eps: float = 1e-12) -> bool:
    """Return True if ``left`` is at least as good on all objectives and strictly better on at least one."""
    strictly_better = False
    for metric, direction in objectives:
        lv = _finite(left.get(metric))
        rv = _finite(right.get(metric))
        if lv is None or rv is None:
            return False
        if direction == "max":
            if lv + eps < rv:
                return False
            if lv > rv + eps:
                strictly_better = True
        elif direction == "min":
            if lv > rv + eps:
                return False
            if lv + eps < rv:
                strictly_better = True
        else:
            raise ValueError(f"Unsupported Pareto objective direction: {direction}")
    return strictly_better


def compute_pareto_status(
    arms: list[dict[str, Any]],
    objectives: tuple[tuple[str, str], ...] = DEFAULT_OBJECTIVES,
    *,
    eps: float = 1e-12,
) -> dict[str, dict[str, Any]]:
    """Compute Pareto dominance across ``arms`` for the requested ``objectives``."""
    statuses: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_id = str(arm["arm_id"])
        missing = [metric for metric, _ in objectives if _finite(arm.get(metric)) is None]
        if missing:
            statuses[arm_id] = {
                "status": "INCOMPLETE_METRICS",
                "dominated_by": [],
                "missing_objectives": missing,
            }
            continue
        dominators = sorted(
            str(other["arm_id"])
            for other in arms
            if str(other["arm_id"]) != arm_id and _dominates(other, arm, objectives, eps=eps)
        )
        statuses[arm_id] = {
            "status": f"DOMINATED_BY:{','.join(dominators)}" if dominators else "PARETO_FRONTIER",
            "dominated_by": dominators,
            "missing_objectives": [],
        }
    return statuses


def extract_mot_summary(mot_payload: dict[str, Any]) -> dict[str, Any]:
    """Read normalized TrackEval summary metrics from either v2 or v2.1 ``.mot.json`` files."""
    if not isinstance(mot_payload, dict):
        return {}
    if isinstance(mot_payload.get("summary"), dict):
        return dict(mot_payload["summary"])
    metrics = mot_payload.get("metrics") or {}
    human = metrics.get("HUMAN") or {}
    vehicle = metrics.get("VEHICLE") or {}
    bike = metrics.get("BIKE") or {}
    class_entries = {
        key: value for key, value in metrics.items()
        if isinstance(value, dict) and key not in ("COMBINED", "CLS_AVERAGED", "DET_AVERAGED", "HUMAN", "VEHICLE", "BIKE")
    }
    macro_hotas = [_finite(entry.get("HOTA")) for entry in class_entries.values()]
    macro_hotas = [value for value in macro_hotas if value is not None]
    cls_avg = metrics.get("CLS_AVERAGED") or {}
    det_avg = metrics.get("DET_AVERAGED") or {}
    return {
        "HOTA_HUMAN": _finite(human.get("HOTA")),
        "HOTA_VEHICLE": _finite(vehicle.get("HOTA")),
        "HOTA_BIKE": _finite(bike.get("HOTA")),
        "HOTA_CLASS_MACRO": _finite(cls_avg.get("HOTA")) if cls_avg else (
            float(sum(macro_hotas) / len(macro_hotas)) if macro_hotas else None
        ),
        "HOTA_DETECTION_WEIGHTED": _finite(det_avg.get("HOTA")),
        "AssA_HUMAN": _finite(human.get("AssA")),
        "DetA_HUMAN": _finite(human.get("DetA")),
        "IDF1_HUMAN": _finite(human.get("IDF1")),
        "IDSW_HUMAN": _integer(human.get("IDSW")),
    }


def load_arm_record(
    arm_id: str,
    *,
    runtime_path: Path | None = None,
    mot_path: Path | None = None,
    road_service_path: Path | None = None,
    arm_category: str = CAUSAL_ONLINE,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one standardized arm row from runtime, MOT, and road-service JSON artifacts."""
    if arm_category not in (CAUSAL_ONLINE, OFFLINE_DIAGNOSTIC):
        raise ValueError(f"Unsupported arm_category: {arm_category}")
    runtime = read_json(runtime_path) if runtime_path is not None and Path(runtime_path).is_file() else {}
    mot = read_json(mot_path) if mot_path is not None and Path(mot_path).is_file() else {}
    road_service = read_json(road_service_path) if road_service_path is not None and Path(road_service_path).is_file() else {}
    mot_summary = extract_mot_summary(mot)
    modules = runtime.get("effective_modules") or {}
    per_frame = runtime.get("per_frame_latency") or {}
    road_400 = None
    if isinstance(road_service, dict):
        # Support multiple road-service summary schemas without silently fabricating zeros.
        for candidate_key in ("road_service_400ms", "first_confirm_within_400ms", "confirm_400ms_rate"):
            if candidate_key in road_service:
                road_400 = _finite(road_service.get(candidate_key))
                break
        if road_400 is None and isinstance(road_service.get("summary"), dict):
            for candidate_key in ("road_service_400ms", "first_confirm_within_400ms", "confirm_400ms_rate"):
                if candidate_key in road_service["summary"]:
                    road_400 = _finite(road_service["summary"].get(candidate_key))
                    break
    record = {
        "arm_id": arm_id,
        "arm_category": arm_category,
        "run_profile": runtime.get("run_profile"),
        "association": modules.get("association"),
        "feature_policy": modules.get("scheduler") or modules.get("feature_policy"),
        "calibration_mode": (runtime.get("association_calibration") or {}).get("mode")
        or modules.get("v2_temporal_calibration")
        or modules.get("association_calibration_mode")
        or "legacy_raw",
        "HOTA_HUMAN": mot_summary.get("HOTA_HUMAN"),
        "HOTA_VEHICLE": mot_summary.get("HOTA_VEHICLE"),
        "HOTA_BIKE": mot_summary.get("HOTA_BIKE"),
        "HOTA_DETECTION_WEIGHTED": mot_summary.get("HOTA_DETECTION_WEIGHTED"),
        "HOTA_CLASS_MACRO": mot_summary.get("HOTA_CLASS_MACRO"),
        "AssA_HUMAN": mot_summary.get("AssA_HUMAN"),
        "DetA_HUMAN": mot_summary.get("DetA_HUMAN"),
        "IDF1_HUMAN": mot_summary.get("IDF1_HUMAN"),
        "IDSW_HUMAN": mot_summary.get("IDSW_HUMAN"),
        "encoded_crops": _integer(runtime.get("encoded_crops")),
        "encoder_calls": _integer(runtime.get("encoder_calls")),
        "p95_ms": _finite(per_frame.get("p95")),
        "p99_ms": _finite(per_frame.get("p99")),
        "road_service_400ms": road_400,
    }
    if overrides:
        record.update(overrides)
    return record


def analyze_pareto(
    arms: list[dict[str, Any]],
    *,
    objectives: tuple[tuple[str, str], ...] = DEFAULT_OBJECTIVES,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate all arms jointly and causal-online arms separately."""
    ids = [str(arm["arm_id"]) for arm in arms]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate arm_id values in Pareto analysis")
    all_status = compute_pareto_status(arms, objectives, eps=eps)
    causal_arms = [arm for arm in arms if arm.get("arm_category", CAUSAL_ONLINE) == CAUSAL_ONLINE]
    causal_status = compute_pareto_status(causal_arms, objectives, eps=eps)
    enriched = []
    for arm in arms:
        arm_id = str(arm["arm_id"])
        category = arm.get("arm_category", CAUSAL_ONLINE)
        overall = all_status[arm_id]
        causal = causal_status.get(arm_id)
        row = {
            **arm,
            "arm_category": category,
            "pareto_status": overall["status"],
            "dominated_by": overall["dominated_by"],
            "causal_pareto_status": causal["status"] if causal is not None else "OFFLINE_DIAGNOSTIC_EXCLUDED",
            "causal_dominated_by": causal["dominated_by"] if causal is not None else [],
        }
        enriched.append(row)
    return {
        "protocol": PARETO_PROTOCOL,
        "objectives": [{"metric": metric, "direction": direction} for metric, direction in objectives],
        "arm_count": len(enriched),
        "causal_arm_count": len(causal_arms),
        "offline_diagnostic_count": len(enriched) - len(causal_arms),
        "frontier_all": [row["arm_id"] for row in enriched if row["pareto_status"] == "PARETO_FRONTIER"],
        "frontier_causal_online": [
            row["arm_id"] for row in enriched if row["causal_pareto_status"] == "PARETO_FRONTIER"
        ],
        "arms": enriched,
    }


def write_pareto_report(report: dict[str, Any], *, json_path: Path | None = None, csv_path: Path | None = None) -> None:
    if json_path is not None:
        write_json(Path(json_path), report)
    if csv_path is not None:
        with atomic_file(Path(csv_path)) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(EXPORT_COLUMNS), lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            for row in report["arms"]:
                flat = dict(row)
                flat["dominated_by"] = ";".join(flat.get("dominated_by") or ())
                flat["causal_dominated_by"] = ";".join(flat.get("causal_dominated_by") or ())
                writer.writerow(flat)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of arm descriptors")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument(
        "--objective", action="append", default=None,
        help="Objective formatted as metric:max or metric:min (repeatable; defaults to HOTA_HUMAN:max, encoded_crops:min)",
    )
    args = parser.parse_args(argv)
    spec = read_json(args.manifest)
    entries = spec["arms"] if isinstance(spec, dict) and "arms" in spec else spec
    root = args.manifest.resolve().parent
    arms = []
    for entry in entries:
        if "metrics" in entry and not entry.get("runtime_path") and not entry.get("mot_path"):
            arms.append({"arm_id": entry["arm_id"], "arm_category": entry.get("arm_category", CAUSAL_ONLINE), **entry["metrics"]})
            continue
        arms.append(load_arm_record(
            entry["arm_id"],
            runtime_path=(root / entry["runtime_path"]) if entry.get("runtime_path") else None,
            mot_path=(root / entry["mot_path"]) if entry.get("mot_path") else None,
            road_service_path=(root / entry["road_service_path"]) if entry.get("road_service_path") else None,
            arm_category=entry.get("arm_category", CAUSAL_ONLINE),
            overrides=entry.get("overrides"),
        ))
    objectives = DEFAULT_OBJECTIVES
    if args.objective:
        parsed = []
        for raw in args.objective:
            metric, _, direction = raw.partition(":")
            if direction not in ("max", "min"):
                parser.error(f"Invalid --objective '{raw}'; expected metric:max or metric:min")
            parsed.append((metric, direction))
        objectives = tuple(parsed)
    report = analyze_pareto(arms, objectives=objectives)
    write_pareto_report(report, json_path=args.output_json, csv_path=args.output_csv)


if __name__ == "__main__":
    main()
