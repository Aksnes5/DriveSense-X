"""Bind learned association to the observations and state that produced its inputs."""

from dataclasses import asdict
from math import isfinite
from re import fullmatch

from ..cache_contract import CACHE_VERSION
from ..tracking import ASSOCIATION_FEATURE_NAMES, TrackerConfig
from ..tracking.association import ASSOCIATION_FEATURE_SCHEMA
from ..tracking.temporal import TOKEN_FIELDS


CONTRACT_VERSION = 1
OBJECTIVES = {"mlp": ("weighted-bce-batch-margin-v1",),
              "temporal-cross-attention": ("weighted-bce-v1", "bidirectional-competition-v1"),
              "temporal-transformer": ("weighted-bce-v1", "bidirectional-competition-v1")}


def sha256_string(value):
    return isinstance(value, str) and fullmatch(r"[a-f0-9]{64}", value) is not None


def tracker_signature(config):
    values = asdict(config)
    # These are deliberate experimental factors or tracing knobs.
    for name in ("association", "scheduler", "max_features", "record_candidates", "random_crop_rate", "random_seed"):
        values.pop(name, None)
    return values


def detector_signature(contract, models):
    options = contract["detector"]
    if (set(models) != {"detector"} or options["kind"] not in ("yolo", "rfdetr")
            or options["adaptive_resolution"] is not None):
        raise ValueError("Learned association requires a single fixed YOLO or RF-DETR detector")
    return {
        "cache_version": CACHE_VERSION, "model": models["detector"], "options": options,
        "precision": contract["precision"], "preprocessing": contract["preprocessing"],
        "frame_stride": contract["frame_stride"], "fps": contract["fps_override"] or 5,
        "batch_size": contract["batch_size"], "perturbation": contract["perturbation"],
    }


def operational_contract(cfg, detector, appearance_sha256):
    return {
        "detector": detector, "appearance_sha256": appearance_sha256, "appearance_precision": cfg.precision,
        "tracker": tracker_signature(TrackerConfig(**cfg.tracker)), "camera_motion": cfg.camera_motion,
    }


def validate_contract(contract, *, formal=True):
    if (not isinstance(contract, dict) or contract.get("version") != CONTRACT_VERSION
            or contract.get("feature_schema") != ASSOCIATION_FEATURE_SCHEMA
            or contract.get("features") != list(ASSOCIATION_FEATURE_NAMES)
            or contract.get("token_fields") != list(TOKEN_FIELDS)
            or type(contract.get("slots")) is not int or not 0 <= contract["slots"] <= 16):
        raise ValueError("Incompatible association feature schema or temporal metadata contract")
    inputs, mining = contract.get("inputs"), contract.get("mining")
    if not isinstance(inputs, dict) or not isinstance(mining, dict):
        raise ValueError("Association contract is missing observation or mining details")
    tracker = inputs.get("tracker")
    if (not sha256_string(inputs.get("appearance_sha256"))
            or inputs.get("appearance_precision") not in ("fp32", "fp16", "amp")
            or inputs.get("camera_motion") not in ("none", "phase")
            or not isinstance(tracker, dict) or set(tracker) != set(tracker_signature(TrackerConfig()))
            or mining.get("tracker_policy") != "heuristic-full-v1"):
        raise ValueError("Invalid association appearance, tracker or mining contract")
    TrackerConfig(**tracker)
    detector = inputs.get("detector")
    if detector is None and not formal and mining.get("source") == "jittered-ground-truth":
        return
    if not isinstance(detector, dict) or detector.get("cache_version") != CACHE_VERSION:
        raise ValueError("Formal association requires fixed-detector Cache V2 observations")
    model, options = detector.get("model", {}), detector.get("options", {})
    if (not isinstance(model, dict) or not isinstance(options, dict)
            or not sha256_string(model.get("sha256"))
            or model.get("backend") not in ("pytorch", "onnxruntime", "tensorrt")
            or options.get("kind") not in ("rfdetr", "yolo")
            or mining.get("source") != f"{options['kind']}-cache"
            or options.get("class_space") not in ("coco", "bdd")
            or not all(type(options.get(key)) in (float, int) and isfinite(options[key])
                       for key in ("confidence", "iou", "resolution"))
            or not detector.get("preprocessing") or detector.get("frame_stride") != 1
            or detector.get("fps") != 5 or detector.get("perturbation")
            or detector.get("precision") != inputs["appearance_precision"]
            or type(detector.get("batch_size")) is not int or detector["batch_size"] < 1
            or not all(type(mining.get(key)) in (int, float) for key in ("minimum_iou", "identity_margin"))
            or not 0 <= mining["identity_margin"] < mining["minimum_iou"] <= 1
            or type(mining.get("seed")) is not int):
        raise ValueError("Invalid fixed detector or appearance precision contract")
    if contract["slots"] and (
        any(type(mining.get(key)) is not int for key in ("component_edge_limit", "edge_capacity"))
        or not 1 <= mining["component_edge_limit"] <= mining["edge_capacity"]
    ):
        raise ValueError("Invalid temporal component and edge capacity contract")


def validate_checkpoint_contract(state):
    validate_contract(state.get("input_contract"))
    contract = state["input_contract"]
    architecture = state.get("architecture", "mlp")
    slots = state.get("slots", 0)
    training = state.get("training_protocol")
    if (state.get("training_objective") not in OBJECTIVES.get(architecture, ())
            or state.get("feature_schema") != ASSOCIATION_FEATURE_SCHEMA
            or state.get("features") != contract["features"]
            or state.get("appearance_sha256") != contract["inputs"]["appearance_sha256"]
            or type(slots) is not int or slots != contract["slots"] or bool(slots) != (architecture != "mlp")
            or (slots and (type(state.get("embedding_dimension")) is not int or state["embedding_dimension"] < 1))
            or state.get("data_role") != "train" or not state.get("sequences")
            or not sha256_string(state.get("data_sha256"))
            or not sha256_string(state.get("split_policy_sha256"))
            or not sha256_string(state.get("detection_cache_sha256"))
            or not isinstance(training, dict)
            or any(type(training.get(key)) is not int for key in ("batch_size", "accumulate", "seed"))
            or training["batch_size"] < 2 or training["accumulate"] < 1
            or training.get("nominal_effective_batch") != training["batch_size"] * training["accumulate"]
            or not training.get("sampling")):
        raise ValueError("Invalid association checkpoint objective, features or provenance")
    if slots and (training["sampling"] != contract["mining"]["sampling"]
                  or type(training.get("ranking_weight")) not in (int, float)
                  or not isfinite(training["ranking_weight"]) or training["ranking_weight"] < 0
                  or bool(training["ranking_weight"]) != (state["training_objective"] == "bidirectional-competition-v1")):
        raise ValueError("Temporal checkpoint objective does not match its ranking configuration")


def require_same_inputs(expected, actual, *, compare_memory_write=False):
    expected = dict(expected)
    actual = dict(actual)
    if compare_memory_write:
        tracker = dict(actual["tracker"])
        # Only the declared write rule and its 5/6-slot controls differ in this development probe.
        if not {tracker["memory_capacity"], expected["tracker"]["memory_capacity"]} <= {5, 6}:
            raise ValueError("Association memory probe supports only the controlled five/six-slot capacities")
        tracker["memory_write"] = expected["tracker"]["memory_write"]
        tracker["memory_capacity"] = expected["tracker"]["memory_capacity"]
        actual["tracker"] = tracker
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    if changed:
        raise ValueError("Association input contract mismatch: " + ", ".join(changed))
