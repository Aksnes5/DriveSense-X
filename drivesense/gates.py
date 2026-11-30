"""Fail-closed model contracts shared by formal tracking runs."""

from pathlib import Path

from .core import local_file


VISUAL_PROFILES = {"trained-appearance", "learned-association", "full-system"}


def require_tracking_inputs(cfg):
    association = cfg.tracker.get("association", "heuristic")
    appearance_required = cfg.run_profile in VISUAL_PROFILES
    learned = association == "learned" and cfg.tracker_kind == "adaptive"
    if appearance_required and cfg.tracker_kind != "adaptive":
        raise ValueError(f"{cfg.run_profile} requires the adaptive tracker")
    if cfg.run_profile in ("geometry-smoke", "detector-control") and (
        cfg.encoder_checkpoint or cfg.association_checkpoint or cfg.baseline_weights
    ):
        raise ValueError(f"{cfg.run_profile} cannot load appearance or association weights")
    if cfg.run_profile != "demo" and cfg.association_checkpoint and not learned:
        raise ValueError("Association checkpoint is unused unless the adaptive tracker uses learned association")
    if cfg.run_profile == "learned-association" and not learned:
        raise ValueError("learned-association requires tracker.association=learned")
    if cfg.run_profile in ("geometry-smoke", "detector-control") and association != "iou":
        raise ValueError(f"{cfg.run_profile} requires the explicit IoU geometry control")
    if cfg.run_profile == "baseline" and cfg.tracker_kind == "adaptive":
        raise ValueError("baseline requires an explicitly selected upstream tracker")
    if cfg.run_profile == "full-system" and (
        association not in ("heuristic", "learned")
        or cfg.tracker.get("memory_policy", "diversity") != "diversity"
        or cfg.tracker.get("scheduler", "ambiguity") not in ("ambiguity", "budget")
    ):
        raise ValueError("full-system requires adaptive association, diversity memory and selective feature scheduling")
    if appearance_required or learned and cfg.run_profile != "demo":
        encoder = local_file(cfg.encoder_checkpoint, "required appearance encoder")
        if encoder.suffix.lower() not in (".pt", ".onnx"):
            raise ValueError("Formal appearance encoder must be a .pt checkpoint or .onnx export")
    if learned and cfg.run_profile != "demo":
        checkpoint = local_file(cfg.association_checkpoint, "required association checkpoint")
        if checkpoint.suffix.lower() != ".pt":
            raise ValueError("Learned association requires a .pt checkpoint")
    return appearance_required, learned


def tracking_modules(cfg, tracker, encoder, forecast):
    association = getattr(getattr(tracker, "config", None), "association", None)
    if association == "learned" and getattr(tracker, "scorer", None) is None:
        association = "heuristic"
    return {
        "tracker": cfg.tracker_kind, "association": association,
        "appearance_encoder": type(encoder).__name__ if encoder is not None else None,
        "baseline_reid_weights": Path(cfg.baseline_weights).suffix if cfg.baseline_weights else None,
        "memory_policy": getattr(getattr(tracker, "config", None), "memory_policy", None) if encoder is not None else None,
        "scheduler": getattr(getattr(tracker, "config", None), "scheduler", None) if encoder is not None else None,
        "camera_motion": cfg.camera_motion if cfg.tracker_kind == "adaptive" else "upstream",
        "forecast": cfg.forecast if forecast is not None else None,
    }
