"""Fail-closed model contracts shared by formal tracking runs."""

from pathlib import Path

from .core import local_file


VISUAL_PROFILES = {"trained-appearance", "learned-association", "full-system"}


def require_tracking_inputs(cfg):
    association = cfg.tracker.get("association", "heuristic")
    appearance_required = cfg.run_profile in VISUAL_PROFILES
    learned = association == "learned" and cfg.tracker_kind == "adaptive"
    if cfg.event_audit and cfg.tracker_kind != "adaptive":
        raise ValueError("Detection-stage attribution requires the adaptive tracker")
    if (type(cfg.refresh_interval) is not int or cfg.refresh_interval < 0
            or not 0 <= cfg.refresh_uncertainty <= 1 or type(cfg.refresh_budget) is not int or cfg.refresh_budget < 1):
        raise ValueError("Invalid active appearance refresh schedule")
    if cfg.refresh_interval and (cfg.tracker_kind != "adaptive" or not cfg.encoder_checkpoint or association == "iou"):
        raise ValueError("Active appearance refresh requires an adaptive visual tracker")
    if cfg.refresh_encoder_checkpoint and (not cfg.refresh_interval or learned):
        raise ValueError("A distinct refresh space requires active scheduling and a scorer without a fixed checkpoint space")
    if cfg.refresh_encoder_checkpoint:
        local_file(cfg.refresh_encoder_checkpoint, "refresh encoder")
    if appearance_required and cfg.tracker_kind != "adaptive":
        raise ValueError(f"{cfg.run_profile} requires the adaptive tracker")
    if cfg.run_profile in ("geometry-smoke", "detector-control", "no-appearance") and (
        cfg.encoder_checkpoint or cfg.association_checkpoint or cfg.baseline_weights
    ):
        raise ValueError(f"{cfg.run_profile} cannot load appearance or association weights")
    if cfg.run_profile != "demo" and cfg.association_checkpoint and not learned:
        raise ValueError("Association checkpoint is unused unless the adaptive tracker uses learned association")
    if cfg.run_profile == "learned-association" and not learned:
        raise ValueError("learned-association requires tracker.association=learned")
    if cfg.run_profile in ("geometry-smoke", "detector-control") and association != "iou":
        raise ValueError(f"{cfg.run_profile} requires the explicit IoU geometry control")
    if cfg.run_profile == "no-appearance" and (cfg.tracker_kind != "adaptive" or association not in ("iou", "heuristic")):
        raise ValueError("no-appearance requires adaptive tracker with heuristic or iou association")
    if cfg.run_profile == "baseline" and cfg.tracker_kind == "adaptive":
        raise ValueError("baseline requires an explicitly selected upstream tracker")
    if cfg.run_profile == "full-system" and (
        association not in ("heuristic", "learned")
        or cfg.tracker.get("memory_policy", "diversity") != "diversity"
        or cfg.tracker.get("scheduler", "ambiguity") not in ("ambiguity", "budget", "uncertainty")
    ):
        raise ValueError("full-system requires adaptive association, diversity memory and selective feature scheduling")
    if appearance_required or learned and cfg.run_profile != "demo":
        encoder = local_file(cfg.encoder_checkpoint, "required appearance encoder")
        if encoder.suffix.lower() not in (".pt", ".onnx"):
            raise ValueError("Formal appearance encoder must be a .pt checkpoint or .onnx export")
    if learned and cfg.run_profile != "demo":
        checkpoint = local_file(
            cfg.v2.get("temporal_checkpoint") or cfg.association_checkpoint, "required association checkpoint",
        )
        if checkpoint.suffix.lower() != ".pt":
            raise ValueError("Learned association requires a .pt checkpoint")
    return appearance_required, learned


def tracking_modules(cfg, tracker, encoder, forecast):
    association = getattr(getattr(tracker, "config", None), "association", None)
    tracking = getattr(tracker, "config", None)
    scorer = getattr(tracker, "scorer", None)
    if association == "learned" and getattr(tracker, "scorer", None) is None:
        association = "heuristic"
    return {
        "tracker": cfg.tracker_kind, "association": association,
        "association_architecture": getattr(scorer, "architecture", None),
        "association_training_objective": getattr(scorer, "training_objective", None),
        "association_calibration_mode": getattr(scorer, "calibration_mode", None),
        "appearance_encoder": type(encoder).__name__ if encoder is not None else None,
        "baseline_reid_weights": Path(cfg.baseline_weights).suffix if cfg.baseline_weights else None,
        "memory_policy": getattr(tracking, "memory_policy", None) if encoder is not None else None,
        "memory_write": getattr(tracking, "memory_write", None) if encoder is not None else None,
        "memory_capacity": getattr(tracking, "memory_capacity", None) if encoder is not None else None,
        "scheduler": getattr(tracking, "scheduler", None) if encoder is not None else None,
        "camera_motion": cfg.camera_motion if cfg.tracker_kind == "adaptive" else "upstream",
        "forecast": cfg.forecast if forecast is not None else None,
    }


def validate_modules(expect, result, *, metadata_only=False):
    effective = result["effective_modules"]
    appearance = effective.get("appearance_provenance") or {}
    actual = {
        "appearance_backbone": appearance.get("backbone"),
        "appearance_mode": appearance.get("mode"),
        "association_architecture": effective.get("association_architecture"),
        "association_training_objective": effective.get("association_training_objective"),
        "association_calibration_mode": effective.get("association_calibration_mode"),
        "routing": effective.get("routing"),
        "scheduler": effective.get("scheduler"),
        "memory_write": effective.get("memory_write"),
        "memory_capacity": effective.get("memory_capacity"),
        "association": effective.get("association"),
    }
    diagnostics = result.get("temporal_diagnostics") or {}
    measured = {
        "require_switches": bool(result.get("model_switches")),
        "rf_calls": bool(result.get("foundation_detector_calls")),
        "refresh": bool(result.get("appearance_refresh_crops")),
        "require_missing_queries": bool(diagnostics.get("missing_query_pairs", 0) > 0),
        "v2_missing_query_activated": bool(diagnostics.get("missing_query_pairs", 0) > 0),
        "require_zero_appearance": (
            result.get("encoded_crops", 0) == 0 and result.get("feature_extraction_calls", 0) == 0
        ),
    }
    for name in ("v2_protocol", "v2_temporal", "v2_temporal_calibration", "v2_relations", "v2_motion", "v2_crops",
                 "v2_events", "v2_road_feedback", "v2_vru_reserve", "v2_vru_reserve_policy", "v2_crop_optimizer",
                 "v2_value_target"):
        actual[name] = effective.get(name)
    measured["v2_value_applied"] = bool(result.get("v2_crop_plans", {}).get("value"))
    measured["v2_random_applied"] = bool(result.get("v2_crop_plans", {}).get("random"))
    measured["v2_beam_applied"] = bool(result.get("v2_crop_actions", {}).get("searched_value"))
    measured["v2_factorized_applied"] = bool(result.get("v2_crop_actions", {}).get("factorized_value"))
    measured["v2_factorized_certified"] = bool(result.get("v2_factorized_search", {}).get("certified_and_dispatched"))
    measured["v2_wait_priority_applied"] = bool(result.get("v2_road_wait", {}).get("advanced_dispatches"))
    measured["v2_road_aligned"] = bool(result.get("v2_aligned_context_frames"))
    if not metadata_only:
        actual.update(measured)
    for key, value in expect.items():
        if metadata_only and key in measured:
            continue
        if key in ("require_missing_queries", "v2_missing_query_activated") and value is True and not actual.get(key):
            raise ValueError(
                f"MECHANISM_NOT_ACTIVATED: missing-appearance experiment observed 0 missing-query pairs "
                f"(scheduler={effective.get('scheduler')!r}, scored_pairs={diagnostics.get('scored_pairs', 0)})"
            )
        if key not in actual or actual[key] != value:
            raise ValueError(f"Required effective experiment module {key}={value!r}, observed {actual.get(key)!r}")
