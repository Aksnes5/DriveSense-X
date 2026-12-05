"""Automated multi-metric Pareto frontier analysis for DriveSense-X arms."""

from argparse import ArgumentParser
import csv
from math import isfinite
from pathlib import Path
from typing import Any

from ..datasets.common import atomic_file, read_json, write_json


PARETO_PROTOCOL = "drivesense-v2_1-pareto-v2"
CAUSAL_ONLINE = "causal_online"
OFFLINE_DIAGNOSTIC = "offline_diagnostic_replay"

DEFAULT_OBJECTIVES = (
    ("HOTA_HUMAN", "max"),
    ("HOTA_VEHICLE", "max"),
    ("encoded_crops", "min"),
)

EXPORT_COLUMNS = (
    "arm_id", "arm_category", "budget_tier", "measurement_mode", "run_profile",
    "association", "feature_policy", "calibration_mode",
    "HOTA_HUMAN", "HOTA_VEHICLE", "HOTA_BIKE", "HOTA_DETECTION_WEIGHTED", "HOTA_CLASS_MACRO",
    "AssA_HUMAN", "DetA_HUMAN", "IDF1_HUMAN", "IDSW_HUMAN",
    "FP_ALL_CLASSES", "FN_ALL_CLASSES", "IDSW_ALL_CLASSES",
    "encoded_crops", "encoder_calls", "p95_ms", "p99_ms", "road_service_400ms",
    "pareto_status", "dominated_by", "causal_pareto_status", "causal_dominated_by",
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
               *, eps: float = 1e-12, tolerance: float = 0.0) -> bool:
    strictly_better = False
    for metric, direction in objectives:
        lv, rv = _finite(left.get(metric)), _finite(right.get(metric))
        if lv is None or rv is None:
            return False
        tol = tolerance if metric.startswith(("HOTA", "AssA", "DetA", "IDF1", "road_service")) else 0.0
        if direction == "max":
            if lv + eps + tol < rv:
                return False
            if lv > rv + eps + tol:
                strictly_better = True
        elif direction == "min":
            if lv > rv + eps + tol:
                return False
            if lv + eps + tol < rv:
                strictly_better = True
        else:
            raise ValueError(f"Unsupported Pareto objective direction: {direction}")
    return strictly_better


def compute_pareto_status(arms: list[dict[str, Any]], objectives: tuple[tuple[str, str], ...] = DEFAULT_OBJECTIVES, *,
                          eps: float = 1e-12, tolerance: float = 0.0) -> dict[str, dict[str, Any]]:
    latency_used = any(metric in ("p95_ms", "p99_ms") for metric, _ in objectives)
    if latency_used:
        modes = {str(a.get("measurement_mode")) for a in arms if a.get("measurement_mode")}
        if len(modes) > 1:
            raise ValueError(
                f"Cannot compare latency across mixed measurement modes {sorted(modes)} "
                "(cache_replay compute latency is not comparable to paced_replay wall latency)"
            )
    statuses: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_id = str(arm["arm_id"])
        missing = [metric for metric, _ in objectives if _finite(arm.get(metric)) is None]
        if missing:
            statuses[arm_id] = {"status": "INCOMPLETE_METRICS", "dominated_by": [], "missing_objectives": missing}
            continue
        dominators = sorted(
            str(other["arm_id"]) for other in arms
            if str(other["arm_id"]) != arm_id and _dominates(other, arm, objectives, eps=eps, tolerance=tolerance)
        )
        statuses[arm_id] = {
            "status": f"DOMINATED_BY:{','.join(dominators)}" if dominators else "PARETO_FRONTIER",
            "dominated_by": dominators,
            "missing_objectives": [],
        }
    return statuses


def extract_mot_summary(mot_payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(mot_payload, dict):
        return {}
    from ..evaluation import MOT_SUMMARY_SCHEMA_VERSION, build_mot_summary

    existing = mot_payload.get("summary")
    if isinstance(existing, dict):
        if existing.get("schema") == MOT_SUMMARY_SCHEMA_VERSION or not mot_payload.get("metrics"):
            return dict(existing)
    return build_mot_summary(mot_payload.get("metrics") or {})


def load_arm_record(
    arm_id: str,
    *,
    runtime_data: dict[str, Any] | None = None,
    runtime_path: Path | None = None,
    mot_path: Path | None = None,
    use_embedded_mot: bool = False,
    road_service_path: Path | None = None,
    arm_category: str = CAUSAL_ONLINE,
    budget_tier: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if arm_category not in (CAUSAL_ONLINE, OFFLINE_DIAGNOSTIC):
        raise ValueError(f"Unsupported arm_category: {arm_category}")
    runtime = dict(runtime_data) if runtime_data is not None else (
        read_json(runtime_path) if runtime_path is not None and Path(runtime_path).is_file() else {}
    )
    mot = read_json(mot_path) if mot_path is not None and Path(mot_path).is_file() else (
        {"metrics": runtime.get("mot")} if use_embedded_mot else {}
    )
    road_service = read_json(road_service_path) if road_service_path is not None and Path(road_service_path).is_file() else {}
    mot_summary = extract_mot_summary(mot)
    modules = runtime.get("effective_modules") or {}
    per_frame = runtime.get("per_frame_excluding_acquisition_latency") or runtime.get("per_frame_latency") or {}
    raw_calls = runtime.get("feature_extraction_calls")
    if raw_calls is None:
        raw_calls = runtime.get("encoder_calls")
    road_400 = None
    if isinstance(road_service, dict):
        for container in (road_service, road_service.get("summary") if isinstance(road_service.get("summary"), dict) else {}):
            for key in ("road_service_400ms", "first_confirm_within_400ms", "confirm_400ms_rate"):
                if key in container:
                    road_400 = _finite(container.get(key))
                    break
            if road_400 is not None:
                break
    record = {
        "arm_id": arm_id,
        "arm_category": arm_category,
        "budget_tier": budget_tier,
        "measurement_mode": runtime.get("measurement_mode"),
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
        "DetA_DETECTION_WEIGHTED": mot_summary.get("DetA_DETECTION_WEIGHTED"),
        "MOTA_DETECTION_WEIGHTED": mot_summary.get("MOTA_DETECTION_WEIGHTED"),
        "IDF1_HUMAN": mot_summary.get("IDF1_HUMAN"),
        "IDSW_HUMAN": mot_summary.get("IDSW_HUMAN"),
        "TP_HUMAN": mot_summary.get("TP_HUMAN"),
        "FP_HUMAN": mot_summary.get("FP_HUMAN"),
        "FN_HUMAN": mot_summary.get("FN_HUMAN"),
        "GT_Dets_HUMAN": mot_summary.get("GT_Dets_HUMAN"),
        "GT_Dets_VEHICLE": mot_summary.get("GT_Dets_VEHICLE"),
        "TP_ALL_CLASSES": mot_summary.get("TP_ALL_CLASSES"),
        "FP_ALL_CLASSES": mot_summary.get("FP_ALL_CLASSES"),
        "FN_ALL_CLASSES": mot_summary.get("FN_ALL_CLASSES"),
        "IDSW_ALL_CLASSES": mot_summary.get("IDSW_ALL_CLASSES"),
        "encoded_crops": _integer(runtime.get("encoded_crops")),
        "encoder_calls": _integer(raw_calls),
        "feature_extraction_calls": _integer(raw_calls),
        "p95_ms": _finite(per_frame.get("p95")),
        "p99_ms": _finite(per_frame.get("p99")),
        "road_service_400ms": road_400,
    }
    if overrides:
        record.update(overrides)
    return record


def load_arms_from_run_dir(run_dir: Path) -> list[dict[str, Any]]:
    """Load arms from ``results.json`` (written by ``drivesense run-experiments``) and/or standalone ``*.runtime.json``."""
    root = Path(run_dir).resolve()
    arms: dict[str, dict[str, Any]] = {}
    declared_cases: set[str] = set()
    results_file = root / "results.json"
    if results_file.is_file():
        for entry in read_json(results_file):
            arm_id = str(entry["case"])
            if arm_id in declared_cases:
                raise ValueError(f"Duplicate case {arm_id!r} in {results_file}")
            declared_cases.add(arm_id)
            if entry.get("status") != "passed":
                continue
            category = OFFLINE_DIAGNOSTIC if ("offline" in arm_id or "random" in arm_id or "oracle" in arm_id) else CAUSAL_ONLINE
            mot_file = root / f"{arm_id}.mot.json"
            road_file = root / f"{arm_id}.road.json"
            arms[arm_id] = load_arm_record(
                arm_id, runtime_data=entry.get("result") or {},
                mot_path=mot_file if mot_file.is_file() else None,
                use_embedded_mot=True,
                road_service_path=road_file if road_file.is_file() else None,
                arm_category=category,
            )
    standalone: dict[str, Path] = {}
    for runtime_file in sorted(root.glob("*.runtime.json")):
        suffix = ".tracks.runtime.json" if runtime_file.name.endswith(".tracks.runtime.json") else ".runtime.json"
        arm_id = runtime_file.name[:-len(suffix)]
        if arm_id in declared_cases:
            continue
        if arm_id in standalone:
            if read_json(standalone[arm_id]) != read_json(runtime_file):
                raise ValueError(f"Conflicting runtime files for case {arm_id!r}")
            continue
        standalone[arm_id] = runtime_file
    for arm_id, runtime_file in standalone.items():
        category = OFFLINE_DIAGNOSTIC if ("offline" in arm_id or "random" in arm_id or "oracle" in arm_id) else CAUSAL_ONLINE
        mot_file = root / f"{arm_id}.mot.json"
        road_file = root / f"{arm_id}.road.json"
        if not road_file.is_file():
            road_file = root / f"{arm_id}.road_service.json"
        arms[arm_id] = load_arm_record(
            arm_id, runtime_path=runtime_file,
            mot_path=mot_file if mot_file.is_file() else None,
            road_service_path=road_file if road_file.is_file() else None,
            arm_category=category,
        )
    return [arms[key] for key in sorted(arms)]


def analyze_pareto(arms: list[dict[str, Any]], *, objectives: tuple[tuple[str, str], ...] = DEFAULT_OBJECTIVES,
                   eps: float = 1e-12, tolerance: float = 0.0) -> dict[str, Any]:
    ids = [str(arm["arm_id"]) for arm in arms]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate arm_id values in Pareto analysis")
    # Automatically degrade default objectives if HOTA_VEHICLE is absent across all arms (backward compatibility)
    if objectives == DEFAULT_OBJECTIVES and all(_finite(a.get("HOTA_VEHICLE")) is None for a in arms):
        objectives = (("HOTA_HUMAN", "max"), ("encoded_crops", "min"))
    all_status = compute_pareto_status(arms, objectives, eps=eps, tolerance=tolerance)
    causal_arms = [arm for arm in arms if arm.get("arm_category", CAUSAL_ONLINE) == CAUSAL_ONLINE]
    causal_status = compute_pareto_status(causal_arms, objectives, eps=eps, tolerance=tolerance)
    enriched = []
    for arm in arms:
        arm_id = str(arm["arm_id"])
        category = arm.get("arm_category", CAUSAL_ONLINE)
        overall, causal = all_status[arm_id], causal_status.get(arm_id)
        enriched.append({
            **arm, "arm_category": category,
            "pareto_status": overall["status"], "dominated_by": overall["dominated_by"],
            "causal_pareto_status": causal["status"] if causal is not None else "OFFLINE_DIAGNOSTIC_EXCLUDED",
            "causal_dominated_by": causal["dominated_by"] if causal is not None else [],
        })
    return {
        "protocol": PARETO_PROTOCOL,
        "objectives": [{"metric": metric, "direction": direction} for metric, direction in objectives],
        "tolerance": float(tolerance),
        "arm_count": len(enriched),
        "causal_arm_count": len(causal_arms),
        "offline_diagnostic_count": len(enriched) - len(causal_arms),
        "frontier_all": [row["arm_id"] for row in enriched if row["pareto_status"] == "PARETO_FRONTIER"],
        "frontier_causal_online": [row["arm_id"] for row in enriched if row["causal_pareto_status"] == "PARETO_FRONTIER"],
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


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="JSON list of arm descriptors")
    src.add_argument("--run-dir", type=Path, action="append", help="One or more run-experiments output directories")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--objective", action="append", default=None, help="metric:max or metric:min")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    arms = []
    if args.run_dir:
        for directory in args.run_dir:
            arms.extend(load_arms_from_run_dir(directory))
    else:
        spec = read_json(args.manifest)
        entries = spec["arms"] if isinstance(spec, dict) and "arms" in spec else spec
        root = args.manifest.resolve().parent
        for entry in entries:
            if "metrics" in entry and not entry.get("runtime_path") and not entry.get("mot_path"):
                arms.append({"arm_id": entry["arm_id"], "arm_category": entry.get("arm_category", CAUSAL_ONLINE), **entry["metrics"]})
            else:
                arms.append(load_arm_record(
                    entry["arm_id"],
                    runtime_path=(root / entry["runtime_path"]) if entry.get("runtime_path") else None,
                    mot_path=(root / entry["mot_path"]) if entry.get("mot_path") else None,
                    road_service_path=(root / entry["road_service_path"]) if entry.get("road_service_path") else None,
                    arm_category=entry.get("arm_category", CAUSAL_ONLINE), overrides=entry.get("overrides"),
                ))
    objectives = DEFAULT_OBJECTIVES
    if args.objective:
        parsed = []
        for raw in args.objective:
            metric, _, direction = raw.partition(":")
            if direction not in ("max", "min"):
                raise ValueError(f"Invalid --objective '{raw}'")
            parsed.append((metric, direction))
        objectives = tuple(parsed)
    report = analyze_pareto(arms, objectives=objectives, tolerance=args.tolerance)
    write_pareto_report(report, json_path=args.output_json, csv_path=args.output_csv)


if __name__ == "__main__":
    main()
