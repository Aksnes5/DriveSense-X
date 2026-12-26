"""Resolve controlled JSON configuration overrides and run reproducible tracking cases."""

from argparse import Namespace
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

from .core import load_config, runtime_manifest
from .datasets.common import digest_file, file_name, json_line, read_json, write_json
from .gates import require_tracking_inputs

CORE_PROTOCOL = "drivesense-frozen-core-v1"


def core_evidence(args, policy):
    """Bind the selected final RGB files, raw annotations and implemented event protocol."""
    from .datasets.acquisition import IMAGE_SUFFIXES
    from .datasets.partitions import verified_membership
    from .events import EVENT_PROTOCOL

    if not getattr(args, "source", None) or not getattr(args, "ground_truth", None):
        raise ValueError("The core final seal requires --source and --ground-truth")
    source = Path(args.source).resolve()
    if source.name != "val" or source.parent.name != "track":
        raise ValueError("The core final seal uses the official images/track/val directory")
    verified_membership(source, policy, "val")
    image_identity = sha256()
    labels, counts = {}, {}
    for name in sorted(policy["final"]):
        images = sorted(path for path in (source / name).iterdir()
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not images:
            raise ValueError(f"No final input images in {name}")
        counts[name] = len(images)
        for path in images:
            image_identity.update(json_line([name, path.name, digest_file(path)["sha256"]]).encode())
        labels[name] = digest_file(args.ground_truth / f"{name}.json")["sha256"]
    package = Path(__file__).resolve().parent
    implementation = sha256()
    for path in sorted(package.rglob("*.py")):
        implementation.update(json_line([path.relative_to(package).as_posix(), digest_file(path)["sha256"]]).encode())
    return {
        "images_sha256": image_identity.hexdigest(), "frames_per_sequence": counts, "labels_sha256": labels,
        "event_protocol": EVENT_PROTOCOL, "implementation_sha256": implementation.hexdigest(),
    }


def merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def resolve(matrix: Path, base_config: Path, selected: list[str] | None) -> list[dict]:
    definitions = read_json(matrix)
    if definitions.get("version") != 1 or not isinstance(definitions.get("cases"), dict):
        raise ValueError("Expected an experiment matrix with version 1 and a cases object")
    protocol = definitions.get("protocol")
    from .v2 import PROTOCOL as V2_PROTOCOL

    if protocol not in (None, CORE_PROTOCOL, V2_PROTOCOL):
        raise ValueError("Unknown experiment matrix protocol")
    cases = definitions["cases"]
    names = list(dict.fromkeys(selected)) if selected else list(cases)
    missing = set(names) - cases.keys()
    if missing:
        raise ValueError(f"Unknown experiment cases: {', '.join(sorted(missing))}")
    base = asdict(load_config(base_config.resolve()))
    outputs = []
    for name in names:
        file_name(name, "experiment name")
        item = cases[name]
        overrides = item.get("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{name}: overrides must be an object")
        from .v2.config import ARTIFACT_FIELDS

        paths = {
            "detector": ("weights", "strong_weights"),
            "forecast": ("checkpoint",),
            "association_calibration": ("sidecar",),
            "v2": ARTIFACT_FIELDS,
        }
        for group, keys in paths.items():
            values = overrides.get(group, {})
            for key in keys:
                if values.get(key):
                    values[key] = str((matrix.parent / values[key]).resolve())
        router = overrides.get("routing", {})
        for owner, key in ((router, "checkpoint"), (router.get("heavy", {}), "weights")):
            if owner.get(key):
                owner[key] = str((matrix.parent / owner[key]).resolve())
        for key in ("encoder_checkpoint", "association_checkpoint", "baseline_weights", "refresh_encoder_checkpoint"):
            if overrides.get(key):
                overrides[key] = str((matrix.parent / overrides[key]).resolve())
        config = merge(base, overrides)
        if not config.get("v2"):
            config.pop("v2", None)
        if not config.get("deadline_controller"):
            config.pop("deadline_controller", None)
        case = {"case": name, "label": item["label"], "cache": item.get("cache", True), "config": config}
        if protocol:
            case["protocol"] = protocol
        # Preserve the sealed identity of legacy cases.
        for key in ("expect", "unavailable"):
            if key in item:
                case[key] = item[key]
        outputs.append(case)
    return outputs


def case_identity(case, cfg, args):
    if case.get("unavailable"):
        raise ValueError(case["unavailable"])
    require_tracking_inputs(cfg)
    if cfg.run_profile == "demo":
        raise ValueError("Formal matrices require an explicit non-demo run_profile")
    cache = args.cache if case["cache"] else None
    if case["cache"] and not cache:
        raise ValueError("This controlled case requires a shared --cache")
    artifacts = runtime_manifest(cfg)["models"]
    if not cache and "detector" not in artifacts:
        raise ValueError("Live formal inference requires a local detector artifact")
    if cache and "detector" not in artifacts and not args.cache_pin:
        raise ValueError("A trusted --cache-pin is required for sealing without local detector weights")
    canonical = dict(case)
    config = dict(case["config"])
    detector = dict(config["detector"])
    if detector.get("rf_variant") is None:
        detector.pop("rf_variant", None)
    config["detector"] = detector
    if not config.get("routing"):
        config.pop("routing", None)
    if not config.get("refresh_interval") and not config.get("refresh_encoder_checkpoint"):
        for key in ("refresh_encoder_checkpoint", "refresh_interval", "refresh_uncertainty", "refresh_budget"):
            config.pop(key, None)
    for key, default in (("event_audit", False), ("association_memory_probe", False),
                         ("replay_fps", None), ("replay_deadline_ms", None)):
        if config.get(key, default) == default:
            config.pop(key, None)
    if not config.get("association_calibration"):
        config.pop("association_calibration", None)
    if not config.get("v2"):
        config.pop("v2", None)
    else:
        v2_clean = dict(config["v2"])
        for key, default in (
            ("temporal_calibration", "legacy_raw"),
            ("temporal_calibration_sidecar", None),
            ("conditional_motion_checkpoint", None),
            ("crop_random_count", None),
        ):
            if v2_clean.get(key, default) == default:
                v2_clean.pop(key, None)
        config["v2"] = v2_clean
    canonical["config"] = config
    return {
        "case_sha256": sha256(json_line(canonical).encode()).hexdigest(),
        "models": {name: item["sha256"] for name, item in artifacts.items()},
        "detection_cache_sha256": digest_file(cache)["sha256"] if cache else None,
        "cache_pin_sha256": digest_file(args.cache_pin)["sha256"] if cache and args.cache_pin else None,
    }


def execute(args):
    plan = resolve(args.matrix.resolve(), args.config.resolve(), args.case)
    from .v2 import EVIDENCE_PROTOCOL, PROTOCOL as V2_PROTOCOL

    is_core = any(case.get("protocol") in (CORE_PROTOCOL, V2_PROTOCOL) for case in plan)
    is_v2 = any(case.get("protocol") == V2_PROTOCOL for case in plan)
    if is_v2:
        from .v2.road_episodes import EPISODE_PROTOCOL
        from .v2.observability import ROAD_AUDIT_PROTOCOL

        v2_protocol = {"matrix": V2_PROTOCOL, "evidence": EVIDENCE_PROTOCOL,
                       "road_audit": ROAD_AUDIT_PROTOCOL, "road_service_episodes": EPISODE_PROTOCOL}
    if args.command == "run-experiments" and (args.output / "results.json").exists():
        raise ValueError("Use a new output directory for a new attempt; previous results are preserved")
    if getattr(args, "seal_final", False) and (args.output / "final-seal.json").exists():
        raise ValueError("Choose a new directory for a final seal")
    args.output.mkdir(parents=True, exist_ok=True)
    for case in plan:
        path = args.output / f"{case['case']}.config.json"
        write_json(path, case["config"])
    write_json(args.output / "plan.json", plan)
    if args.command == "experiment-plan":
        configs = {
            case["case"]: load_config((args.output / f"{case['case']}.config.json").resolve()) for case in plan
        }
        result = {"cases": [case["case"] for case in plan], "plan": str(args.output / "plan.json")}
        if getattr(args, "seal_final", False):
            from .datasets.partitions import load_policy

            if not args.split_policy:
                raise ValueError("A final seal requires --split-policy")
            policy = load_policy(args.split_policy)
            seal = {
                "version": 1, "policy_sha256": digest_file(args.split_policy)["sha256"],
                "cases": {
                    case["case"]: case_identity(case, configs[case["case"]], args) for case in plan
                },
            }
            if is_core:
                seal["core_evidence"] = core_evidence(args, policy)
            if is_v2:
                seal["v2_protocol"] = v2_protocol
            seal_path = args.output / "final-seal.json"
            write_json(seal_path, seal)
            result.update({"final_seal": str(seal_path), "final_seal_sha256": digest_file(seal_path)["sha256"]})
        return result

    from .evaluation import evaluate_mot
    from .runtime import infer

    if args.ground_truth and args.source_kind != "mot":
        raise ValueError("Tracking metrics require --source-kind mot")
    if getattr(args, "cache_pin", None) and not args.cache:
        raise ValueError("--cache-pin requires --cache")
    if is_core and (args.source_kind != "mot" or not args.ground_truth
                    or getattr(args, "evaluation_role", None) not in ("development", "final")):
        raise ValueError("Core cases require official BDD MOT annotations and a development or final scope")
    scope = None
    seal = None
    if args.source_kind == "mot":
        from .datasets.partitions import load_policy, verified_membership

        if not getattr(args, "split_policy", None) or not getattr(args, "evaluation_role", None):
            raise ValueError("Formal BDD100K MOT runs require --split-policy and --evaluation-role")
        source = Path(args.source).resolve()
        split = "train" if args.evaluation_role == "train" else "val"
        if source.name != split or source.parent.name != "track":
            raise ValueError(f"Formal BDD100K evaluation requires the official images/track/{split} directory")
        policy = load_policy(args.split_policy)
        verified_membership(source, policy, split)
        scope = {
            "role": args.evaluation_role, "sequences": sorted(policy[args.evaluation_role]),
            "policy_sha256": digest_file(args.split_policy)["sha256"],
        }
        if scope["role"] == "final":
            if not getattr(args, "final_seal", None):
                raise ValueError("Final evaluation requires a frozen --final-seal produced before inspecting final metrics")
            seal = read_json(args.final_seal)
            if seal.get("version") != 1 or seal.get("policy_sha256") != scope["policy_sha256"]:
                raise ValueError("Final seal does not match the selected sequence policy")
            scope["final_seal_sha256"] = digest_file(args.final_seal)["sha256"]
            if is_core:
                evidence = core_evidence(args, policy)
                if seal.get("core_evidence") != evidence:
                    raise ValueError("Core final inputs, implementation or event protocol changed after sealing")
                if is_v2 and seal.get("v2_protocol") != v2_protocol:
                    raise ValueError("Final seal does not identify the V2 protocol")
                scope["core_evidence"] = evidence
    records = []
    for case in plan:
        name = case["case"]
        prediction = args.output / f"{name}.tracks.jsonl"
        record = {"case": name, "label": case["label"], "started": datetime.now(timezone.utc).isoformat()}
        try:
            if case.get("unavailable"):
                raise ValueError(case["unavailable"])
            cfg = load_config((args.output / f"{name}.config.json").resolve())
            if scope and scope["role"] == "train" and cfg.routing.get("strategy") not in ("fixed-light", "fixed-heavy"):
                raise ValueError("Training-scope captures are reserved for the two fixed router training controls")
            if cfg.run_profile == "demo":
                raise ValueError("Formal matrices require an explicit non-demo run_profile")
            if case["cache"] and not args.cache:
                raise ValueError("This controlled case requires a shared --cache")
            if seal is not None and seal["cases"].get(name) != case_identity(case, cfg, args):
                raise ValueError("Case config, checkpoint or cache changed after the final seal")
            use_cache = args.cache if case["cache"] else None
            if getattr(args, "capture_mot_detections", False) and (
                not scope or scope["role"] != "development" or use_cache or cfg.replay_fps is not None
            ):
                raise ValueError("Detector output capture requires a live offline development MOT run")
            options = Namespace(
                source=args.source, source_kind=args.source_kind, output=prediction, cache=use_cache,
                cache_pin=getattr(args, "cache_pin", None) if use_cache else None,
                evaluation_scope=scope, video=None, debug=False,
                expected_switches=case.get("expect", {}).get("require_switches", False),
                expected_modules=case.get("expect", {}),
                measure_source_identity="expect" in case,
                capture_detector_input=getattr(args, "capture_detector_input", False),
                capture_mot_detections=getattr(args, "capture_mot_detections", False),
            )
            metrics = infer(options, cfg)
            if args.ground_truth:
                metrics["mot"] = evaluate_mot(Namespace(
                    ground_truth=args.ground_truth, predictions=prediction, output=args.output / f"{name}.mot.json",
                ))["metrics"]
                if cfg.event_audit:
                    from .events import evaluate_events

                    event_file = args.output / f"{name}.events.json"
                    events = evaluate_events(Namespace(
                        ground_truth=args.ground_truth, predictions=prediction, output=event_file,
                    ))
                    metrics["events"] = {
                        "output": str(event_file), "protocol": events["protocol"],
                        "by_class": events["by_class"], "detector_coverage": events["detector_coverage"],
                    }
                if cfg.v2.get("events"):
                    from .datasets.bdd100k import TRACK_CLASSES
                    from .detectors import COCO_TO_BDD
                    from .v2.observability import evaluate_road_files

                    supported = set(TRACK_CLASSES)
                    if cfg.detector.class_space == "coco":
                        supported &= set(COCO_TO_BDD.values())
                    metrics["v2_road"] = evaluate_road_files(
                        prediction, args.ground_truth, args.output / f"{name}.road.json",
                        supported_classes=supported,
                    )
            record.update({"status": "passed", "result": metrics})
        except Exception as exc:
            # Separate process-level stage jobs can retry a failed case without invalidating successful siblings.
            record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        record["finished"] = datetime.now(timezone.utc).isoformat()
        records.append(record)
        write_json(args.output / "results.json", records)
    failed = [entry["case"] for entry in records if entry["status"] == "failed"]
    return {"cases": len(records), "failed": failed, "results": str(args.output / "results.json")}
