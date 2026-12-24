"""Bind V2 artifacts to exact detector, appearance space and evaluation policy."""
import platform
from hashlib import sha256
from pathlib import Path

from ..cache_contract import configured_identities, detector_contract, read_cache_pin
from ..datasets.common import digest_file, json_line, read_json
from ..learning.contract import detector_signature, operational_contract
from ..tracking import TrackerConfig
from . import PROTOCOL
from .config import check_profile, parse_options


def appearance_identity(cfg):
    if not cfg.encoder_checkpoint:
        return None
    appearance = Path(cfg.encoder_checkpoint)
    if appearance.suffix.lower() == ".onnx":
        return read_json(appearance.with_suffix(".onnx.json"))["checkpoint_sha256"]
    return digest_file(appearance)["sha256"]


def operational_inputs(cfg, cache_contract, models, appearance_sha):
    return {"protocol": PROTOCOL, **operational_contract(
        cfg, detector_signature(cache_contract, models), appearance_sha,
    )}


def deployment_inputs(cfg, args):
    models = configured_identities(cfg)
    if not models:
        pin = getattr(args, "cache_pin", None)
        cache = getattr(args, "cache", None)
        if not pin or not cache:
            raise ValueError("V2 without local detector weights requires a trusted Cache V2 pin")
        models = read_cache_pin(pin, cache)["detector_models"]
    return operational_inputs(cfg, detector_contract(cfg, args), models, appearance_identity(cfg))


def motion_inputs(cfg, inputs):
    result = dict(inputs)
    if getattr(cfg, "v2", {}).get("road_feedback"):
        from .road import RoadReplay

        result["road_model_sha256"] = (digest_file(Path(cfg.v2["road_head"]))["sha256"]
                                       if cfg.v2.get("road_head") else RoadReplay.load(cfg.v2["road_replay"]).model_sha256)
    return result


def value_signature(cfg, inputs):
    """Changing the matcher, memory or feedback requires reminting value labels."""
    raw = cfg.v2
    roles = ("temporal_checkpoint", "motion_checkpoint")
    artifacts = {role: digest_file(Path(raw[role]))["sha256"] for role in roles if raw.get(role)}
    if cfg.association_checkpoint:
        artifacts["v1_association"] = digest_file(Path(cfg.association_checkpoint))["sha256"]
    if raw.get("road_feedback"):
        artifacts["road_model"] = motion_inputs(cfg, inputs)["road_model_sha256"]
    feedback = {key: raw.get(key, default) for key, default in (
        ("temporal", "off"), ("relations", False), ("motion", "off"), ("road_feedback", False),
    )}
    return sha256(json_line({
        "inputs": inputs, "association": cfg.tracker.get("association", "heuristic"),
        "feedback": feedback, "weights": artifacts,
    }).encode()).hexdigest()


def cost_signature(cfg, hardware=None):
    """Include software/device/encoder and batching in the exact profiling identity."""
    from ..core import engine_versions

    if hardware is None:
        hardware = platform.processor() or platform.machine()
        if cfg.device.startswith("cuda"):
            import torch

            device = torch.device(cfg.device)
            hardware = {"name": torch.cuda.get_device_name(device), "cuda": torch.version.cuda}
    return sha256(json_line({
        "protocol": PROTOCOL, "hardware": hardware, "platform": platform.platform(), "device": cfg.device,
        "dependencies": engine_versions(), "precision": cfg.precision,
        "feature_batch_size": TrackerConfig(**cfg.tracker).feature_batch_size,
        "encoder": digest_file(Path(cfg.encoder_checkpoint))["sha256"] if cfg.encoder_checkpoint else None,
    }).encode()).hexdigest()


def make_tracker(cfg, *, args=None, inputs=None, legacy_scorer=None):
    from .tracker import V2Tracker

    options = parse_options(cfg.v2)
    check_profile(cfg, options)
    require_inputs = options.temporal != "off" or options.motion_checkpoint or options.crop_policy == "value"
    if require_inputs and inputs is None:
        if args is None:
            raise ValueError("V2 model artifacts require resolved input identities")
        inputs = deployment_inputs(cfg, args)
    scorer = legacy_scorer
    if options.temporal != "off":
        from .temporal import load_temporal_scorer

        scorer = load_temporal_scorer(
            options.temporal_checkpoint,
            expected_contract=inputs,
            device=cfg.device,
            calibration_mode=options.temporal_calibration,
            calibration_sidecar=options.temporal_calibration_sidecar,
        )
        if scorer.appearance_sha256 != inputs["appearance_sha256"] or (
            scorer.mask_mode != options.temporal.split("-")[0] or scorer.local_relations != options.relations
        ):
            raise ValueError("V2 checkpoint mask, relations or appearance differ from configuration")
    motion = None
    if options.motion_checkpoint:
        from .motion import ConditionalProbabilityMotion, ProbabilityMotion

        base_motion = ProbabilityMotion.load(options.motion_checkpoint, expected_contract=motion_inputs(cfg, inputs))
        if options.conditional_motion_checkpoint:
            motion = ConditionalProbabilityMotion.load(
                options.conditional_motion_checkpoint,
                base_model=base_motion,
                expected_base_sha256=base_motion.provenance["checkpoint_sha256"],
            )
        else:
            motion = base_motion
    elif options.motion not in ("off", "shadow"):
        raise ValueError("Motion feedback requires a trained motion checkpoint")
    value, cost = None, None
    if options.cost_profile:
        from .value import CostProfile

        cost = CostProfile.from_dict(read_json(Path(options.cost_profile)))
    if options.value_checkpoint:
        from .value import CropValueModel

        data = read_json(Path(options.value_checkpoint))
        value = CropValueModel.from_dict(data)
        value_provenance = data.get("provenance")
    else:
        value_provenance = None
    tracker = V2Tracker(TrackerConfig(**cfg.tracker), scorer, options=options, motion=motion, value=value, cost=cost,
                        allow_heuristic_fallback=cfg.run_profile == "demo" and options.temporal == "off")
    tracker.expected_value_signature = value_signature(cfg, inputs) if value is not None else None
    tracker.expected_cost_signature = cost_signature(cfg) if cost is not None else None
    tracker.v2_inputs = inputs
    tracker.value_provenance = value_provenance
    return tracker


def verify_scope(tracker, scope, *, formal):
    models = []
    if tracker.v2_options.temporal != "off":
        scorer = tracker.scorer
        models.append(("temporal", scorer.split_policy_sha256, scorer.training_sequences))
    motion_obj = tracker.motion_model
    motion = getattr(motion_obj, "provenance", None)
    if motion:
        if "training_sequences" in motion:
            models.append(("motion", motion["split_policy_sha256"],
                           motion["training_sequences"] + motion.get("calibration_sequences", [])))
        else:
            base_prov = getattr(getattr(motion_obj, "base_model", None), "provenance", None)
            if base_prov:
                models.append(("motion", base_prov["split_policy_sha256"],
                               base_prov["training_sequences"] + base_prov.get("calibration_sequences", [])))
            models.append(("conditional motion", motion["split_policy_sha256"],
                           list(motion.get("calibration_sequences", []))))
    if formal and tracker.v2_options.crop_policy != "baseline":
        from .value import ENCODER_COST_SCOPE

        if (tracker.cost_profile is None or tracker.cost_profile.kind != "measured"
                or tracker.cost_profile.signature != tracker.expected_cost_signature):
            raise ValueError("Formal crop policies require a measured device- and encoder-matched cost table")
        if tracker.cost_profile.scope == ENCODER_COST_SCOPE and tracker.v2_options.reserve_ms <= 0:
            raise ValueError("Encoder-only cost profiles require a positive external time reserve")
    if tracker.value_model is not None:
        from ..learning.contract import sha256_string

        value = tracker.value_provenance
        if (value or {}).get("value_target", "immediate") != tracker.v2_options.value_target:
            raise ValueError("Crop value checkpoint target differs from the declared scheduling arm")
        if formal and tracker.value_model.signature != tracker.expected_value_signature:
            raise ValueError("Crop value checkpoint does not match the active matcher, feedback and appearance settings")
        if formal and (
            not isinstance(value, dict) or value.get("role") != "train"
            or not all(sha256_string(value.get(field)) for field in (
                "split_policy_sha256", "dataset_sha256", "detection_cache_sha256",
            ))
            or not isinstance(value.get("training_sequences"), list) or not value["training_sequences"]
        ):
            raise ValueError("A formal crop value experiment requires a gated training artifact")
        if value:
            models.append(("crop value", value["split_policy_sha256"], value["training_sequences"]))
    if models and formal and (not scope or scope.get("role") not in ("development", "final")):
        raise ValueError("Formal V2 trained models require a non-training evaluation scope")
    if scope:
        for label, digest, sequences in models:
            if digest != scope["policy_sha256"] or set(sequences) & set(scope["sequences"]):
                raise ValueError(f"V2 {label} checkpoint violates the evaluation partition")
