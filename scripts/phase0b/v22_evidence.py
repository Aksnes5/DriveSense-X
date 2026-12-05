"""Production artifact contracts for the registered V2.2 detector comparison."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from drivesense.cache_contract import detector_contract, read_cache_pin, validate_header
from drivesense.core import load_config, read_lines, runtime_manifest
from drivesense.datasets.bdd100k import DET_CLASSES
from drivesense.datasets.common import digest_file, json_line, read_json
from drivesense.detectors import COCO_TO_BDD
from drivesense.evaluation import MOT_EVAL_SCHEMA_VERSION, MOT_SUMMARY_SCHEMA_VERSION
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap


def file_sha(path):
    return digest_file(path)["sha256"]


def strict_read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path.name}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def inspect_frames(path, expected, cfg, weight_sha, *, cache=False):
    digest, counts, seen = sha256(), {}, set()
    sample = None
    rows = read_lines(path)
    try:
        header = next(rows)
        for row in rows:
            frame, choice = row["frame"], row["detector"]
            identity = (frame["sequence"], frame["name"])
            require(identity not in seen, f"Duplicate frame {identity}")
            seen.add(identity)
            require(choice["resolution"] == cfg.detector.resolution and choice["name"] == "base"
                    and choice["kind"] == "yolo" and choice["model_sha256"] == weight_sha,
                    "Executed detector disagrees with the fixed detector arm")
            if "input_sample" in choice:
                require(sample is None, "Multiple first-detector input samples")
                sample = choice["input_sample"]
                require(sample["frames"][0]["original_hw"] == [frame["height"], frame["width"]],
                        "Detector input sample is not from the receipted source frame")
            counts[frame["sequence"]] = counts.get(frame["sequence"], 0) + 1
            digest.update(json_line([frame, row["rgb_sha256"]]).encode())
    finally:
        rows.close()
    require({"frames_sha256": digest.hexdigest(), "counts": counts} == expected,
            "Decoded frame pixels, order, timestamps or counts differ from the initial binding")
    size = cfg.detector.resolution
    require(sample is not None and sample["tensor_bchw"] == [1, 3, size, size]
            and sample["requested_resolution"] == size and sample["checked_imgsz"] == [size, size]
            and sample["stride"] > 0 and size % sample["stride"] == 0 and sample["rect"] is False
            and sample["device"] == cfg.device and sample["dtype"] == "torch.float32"
            and sample["confidence"] == cfg.detector.confidence and sample["nms_iou"] == cfg.detector.iou
            and sample["max_detections"] == cfg.detector.max_detections
            and set(sample["source_to_bdd_class_indices"].values()) == {
                DET_CLASSES.index(cat) for cat in COCO_TO_BDD.values()
            }, "YOLO forward input, fixed predictor arguments or class mapping were not verified")
    return header, sample, {name for _, name in seen} if cache else None


def inspect_mot(task, assets):
    result_path, mot_path, event_path, tracks_path, runtime_path, config_path = map(Path, task["expected_outputs"])
    arm = task["acceptance_spec"]["arm_id"]
    result, = strict_read(result_path)
    runtime, mot, events = map(strict_read, (runtime_path, mot_path, event_path))
    cfg = load_config(config_path)
    modules = runtime["effective_modules"]
    frames = assets["decoded_mot"]
    scope = {"role": "development", "sequences": assets["sequences"], "policy_sha256": assets["pins"]["split_policy_sha256"]}
    require(result["case"] == arm and result["status"] == "passed"
            and {k: v for k, v in result["result"].items() if k not in ("mot", "events")} == runtime
            and result["result"]["mot"] == mot["metrics"]
            and all(result["result"]["events"][key] == events[key]
                    for key in ("protocol", "by_class", "detector_coverage")),
            "Standalone MOT, runtime or events disagree with the experiment record")
    require(runtime["measurement_mode"] == "offline" and runtime["cache_replay_fps"] is None
            and runtime["replayed_detections"] is False and runtime["evaluation_scope"] == scope
            and runtime["frame_counts"]["processed"] == sum(frames["counts"].values())
            and runtime["frame_counts"]["dropped"] == 0
            and runtime["source_contract"]["frames_sha256"] == frames["frames_sha256"]
            and modules["tracker"] == "adaptive" and modules["association"] == "iou"
            and modules["appearance_encoder"] is None and modules["appearance_provenance"] is None
            and not modules.get("v2_motion") and modules["camera_motion"] == cfg.camera_motion == "none"
            and runtime["encoded_crops"] == runtime["feature_extraction_calls"] == 0,
            "Expected a complete, live, offline AdaptiveTracker IoU run without appearance")
    weight = assets["pins"]["detector_weights_sha256"]
    header, sample, _ = inspect_frames(tracks_path, frames, cfg, weight)
    manifest = header["manifest"]
    require(mot["evaluator_schema_version"] == MOT_EVAL_SCHEMA_VERSION
            and mot["summary"]["schema"] == MOT_SUMMARY_SCHEMA_VERSION
            and mot["predictions_sha256"] == {tracks_path.name: file_sha(tracks_path)}
            and mot["annotation_sha256"] == assets["mot_development_annotations_sha256"]
            and mot["evaluator"]["module_file"] == assets["trackeval_module"]
            and mot["frames_per_sequence"] == frames["counts"]
            and mot["run_provenance"] == manifest
            and manifest["config"] == runtime_manifest(cfg, include_models=False)["config"]
            and manifest["models"]["detector"]["sha256"] == weight,
            "TrackEval schema, frames, labels, configuration or model provenance mismatch")
    require(set(mot["per_sequence"]) == set(assets["sequences"]), "Incomplete TrackEval sequence scope")
    for name, groups in mot["per_sequence"].items():
        for group in ("HUMAN", "VEHICLE", "BIKE", "cls_comb_cls_av", "cls_comb_det_av"):
            values = groups[group]
            require(finite(values["HOTA"]) and all(type(values[k]) is int and values[k] >= 0
                    for k in ("TP", "FP", "FN", "IDSW", "GT_Dets")), f"Invalid {name}/{group} MOT statistics")
    summary = mot["summary"]
    require(all(finite(summary[k]) for k in ("HOTA_CLASS_MACRO", "HOTA_DETECTION_WEIGHTED", "HOTA_HUMAN",
                                             "HOTA_VEHICLE", "FP_HUMAN", "GT_Dets_HUMAN")),
            "Incomplete official MOT aggregate")
    for key in ("ready_to_result_latency", "detector_batch_latency"):
        require(finite(runtime[key].get("p95_ms")), f"Missing offline timing {key}")
    if cfg.device.startswith("cuda:"):
        require(finite(runtime["peak_torch_vram_mb"]) and runtime["peak_torch_vram_mb"] > 0,
                "CUDA process peak allocation not reported")
    return mot, runtime, sample, result["result"]["events"]


def inspect_cache(task, assets):
    from argparse import Namespace

    cache, pin_path = map(Path, task["expected_outputs"])
    config = Path(task["argv"][task["argv"].index("--config") + 1])
    cfg = load_config(config)
    require(cfg.detector.confidence == 0.001, "DET cache is not low-threshold AP input")
    weight_sha = assets["pins"]["detector_weights_sha256"]
    header, sample, names = inspect_frames(cache, assets["decoded_det"], cfg, weight_sha, cache=True)
    pin = read_cache_pin(pin_path, cache)
    contract, models = validate_header(header, pin)
    source = Namespace(source=Path(assets["inputs"]["det_subset"]) / "images", source_kind="sequence")
    require(contract == detector_contract(cfg, source) and models == {
        "detector": {"backend": "pytorch", "sha256": weight_sha}
    } and names == set(assets["det_keyframes"]), "DET cache differs from the bound detector or keyframe set")
    return sample


def inspect_ap(task, assets):
    path = Path(task["expected_outputs"][0])
    suffix = task["acceptance_spec"]
    expected = {"pedestrian"} if suffix["pedestrian_only"] else set(DET_CLASSES)
    ap = strict_read(path)
    provenance = ap["provenance"]
    cache = path.parent / f"{suffix['arm_id']}.jsonl"
    official = ap["pycocotools_cross_check"]["pycocotools_official"]
    require(ap["evaluation_engine"] == "pycocotools_official" and ap["official_pycocotools_used"] is True
            and ap["FILTERED_CACHE_NOT_STANDARD_AP"] is False and ap["detector_cache_confidence"] == 0.001
            and ap["operating_point"] == {"confidence": 0.45, "iou": 0.5}
            and set(ap["per_class"]) == expected and ap["frames_evaluated"] == len(assets["det_keyframes"])
            and ap["evaluation_image_names"] == assets["det_keyframes"]
            and ap["unsupported_classes"] == sorted(expected - set(COCO_TO_BDD.values()))
            and provenance == {"ground_truth_sha256": assets["det_development_annotations_sha256"],
                               "split_policy_sha256": assets["pins"]["split_policy_sha256"],
                               "predictions_sha256": file_sha(cache), "final_split_excluded": True}
            and all(finite(official[key]) and official[key] == ap["overall"][key] for key in ("AP50", "mAP50_95")),
            "Incomplete or unbound official DET AP")
    return ap


def screen_pair(arms, per_sequence, expected, spec):
    """Keep TrackEval's aggregate and the sequence-weighted estimate separate."""
    a0, a1 = arms
    values = ("HOTA_HUMAN", "HOTA_VEHICLE", "FP_HUMAN", "GT_Dets_HUMAN")
    old, new = a0["official_mot"], a1["official_mot"]
    valid = all(finite(metrics.get(key)) for metrics in (old, new) for key in values)
    ap0, ap1 = a0["official_pedestrian_ap50"], a1["official_pedestrian_ap50"]
    output = {"status": "INCONCLUSIVE", "screen_condition_results": {}}
    if (not valid or not finite(ap0) or not finite(ap1) or old["GT_Dets_HUMAN"] <= 0
            or old["GT_Dets_HUMAN"] != new["GT_Dets_HUMAN"]):
        output["screen_unavailable"] = "Missing finite official primary endpoints or compatible nonzero HUMAN support"
        return output
    official = {k: new[k] - v for k, v in old.items() if finite(v) and finite(new.get(k))}
    bootstrap = paired_sequence_bootstrap(*per_sequence, expected_sequences=set(expected),
                                          trackeval_aggregate_delta=official["HOTA_HUMAN"], **spec["bootstrap"])
    output.update(official_aggregate_delta=official, sequence_equal_bootstrap=bootstrap, pedestrian_ap50_delta=ap1-ap0)
    if (not bootstrap["statistically_valid_for_gate"]
            or any(set(rows) != set(expected) or any(
                type(groups.get("HUMAN", {}).get("GT_Dets")) is not int for groups in rows.values()
            ) for rows in per_sequence)):
        output["screen_unavailable"] = "Incomplete or invalid paired sequence statistics"
        return output
    threshold = spec["screen"]
    checks = {
        "pedestrian_ap50_increased": ap1-ap0 > threshold["minimum_pedestrian_ap50_delta_exclusive"],
        "human_aggregate_hota_increased": official["HOTA_HUMAN"] > threshold["minimum_aggregate_human_hota_delta_exclusive"],
        "human_sequence_equal_ci_lower_positive": bootstrap["ci95_low"] > threshold["minimum_sequence_equal_ci95_lower_exclusive"],
        "vehicle_aggregate_hota_within_limit": official["HOTA_VEHICLE"] >= -threshold["maximum_vehicle_hota_drop"],
        "human_fp_within_limit": new["FP_HUMAN"] <= old["FP_HUMAN"] * (1 + threshold["maximum_human_fp_relative_increase"]),
    }
    output["screen_condition_results"] = checks
    output["status"] = "PROMISING_DEVELOPMENT_SIGNAL" if all(checks.values()) else "RETAIN_A0_ON_DEVELOPMENT"
    return output


def validate_v22_task(task):
    spec = task["acceptance_spec"]
    assets = read_json(Path(spec["v22_root"]) / "resolved_assets.json")
    if spec["validator"] == "tracking_arm":
        inspect_mot(task, assets)
    elif spec["det_stage"] == "cache":
        inspect_cache(task, assets)
    else:
        inspect_ap(task, assets)
