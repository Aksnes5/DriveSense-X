"""Explicit probability calibration and weighted-BCE prior-shift correction for association scorers."""

from dataclasses import asdict, dataclass
from math import isfinite, log
from pathlib import Path
from typing import Any

import numpy as np

from ..datasets.common import digest_file, read_json, write_json
from .contract import sha256_string


CALIBRATION_PROTOCOL = "drivesense-association-calibration-v1"
CALIBRATION_MODES = (
    "legacy_raw",
    "weighted_bce_prior_correction",
    "temperature_scaling",
    "affine_logit_calibration",
)
ALLOWED_FIT_ROLES = frozenset({"train_analytic", "development", "calibration"})
_LOGIT_CLIP = 60.0


def safe_sigmoid(logits) -> np.ndarray:
    """Numerically stable sigmoid over arbitrary finite float arrays."""
    array = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("Association logits must be finite")
    clipped = np.clip(array, -_LOGIT_CLIP, _LOGIT_CLIP)
    positive = clipped >= 0
    result = np.empty_like(clipped, dtype=np.float64)
    result[positive] = 1.0 / (1.0 + np.exp(-clipped[positive]))
    exp_val = np.exp(clipped[~positive])
    result[~positive] = exp_val / (1.0 + exp_val)
    return result.astype(np.float32)


def safe_logit(probabilities, eps: float = 1e-7) -> np.ndarray:
    """Numerically stable inverse sigmoid for probabilities in [0, 1]."""
    array = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(array).all() or np.any((array < 0.0) | (array > 1.0)):
        raise ValueError("Association probabilities must be finite and within [0, 1]")
    clamped = np.clip(array, eps, 1.0 - eps)
    return np.log(clamped / (1.0 - clamped))


@dataclass(frozen=True)
class CalibrationSpec:
    """Immutable, contract-checked logit calibration specification."""

    mode: str = "legacy_raw"
    positive_weight: float | None = None
    temperature: float | None = None
    scale: float | None = None
    bias: float | None = None
    checkpoint_sha256: str | None = None
    fit_role: str = "train_analytic"
    source: str = "default"
    training_objective: str | None = None
    has_auxiliary_losses: bool = False
    exact_posterior_guarantee: bool = False
    training_data_sha256: str | None = None
    source_manifest_sha256: str | None = None
    positive_pairs: int | None = None
    negative_pairs: int | None = None

    def __post_init__(self):
        if self.mode not in CALIBRATION_MODES:
            raise ValueError(f"Unknown association calibration mode: {self.mode!r}")
        if self.fit_role == "final" or self.fit_role not in ALLOWED_FIT_ROLES:
            raise ValueError(f"Illegal calibration fit role: {self.fit_role!r} (final split is strictly forbidden)")
        if self.checkpoint_sha256 is not None and not sha256_string(self.checkpoint_sha256):
            raise ValueError("Calibration checkpoint_sha256 must be a lowercase 64-char SHA-256 digest")
        if self.training_data_sha256 is not None and not sha256_string(self.training_data_sha256):
            raise ValueError("Calibration training_data_sha256 must be a valid SHA-256 digest")
        if self.source_manifest_sha256 is not None and not sha256_string(self.source_manifest_sha256):
            raise ValueError("Calibration source_manifest_sha256 must be a valid SHA-256 digest")
        if self.mode == "weighted_bce_prior_correction":
            if (self.positive_weight is None or type(self.positive_weight) not in (int, float)
                    or not isfinite(self.positive_weight) or self.positive_weight <= 0.0):
                raise ValueError("weighted_bce_prior_correction requires a verified finite positive_weight > 0")
        elif self.mode == "temperature_scaling":
            if (self.temperature is None or type(self.temperature) not in (int, float)
                    or not isfinite(self.temperature) or self.temperature <= 0.0):
                raise ValueError("temperature_scaling requires a finite temperature > 0")
            if self.fit_role not in ("development", "calibration"):
                raise ValueError("temperature_scaling must be fitted on development or calibration data")
        elif self.mode == "affine_logit_calibration":
            if (self.scale is None or self.bias is None
                    or type(self.scale) not in (int, float) or type(self.bias) not in (int, float)
                    or not isfinite(self.scale) or not isfinite(self.bias) or self.scale <= 0.0):
                raise ValueError("affine_logit_calibration requires finite scale > 0 and finite bias")
            if self.fit_role not in ("development", "calibration"):
                raise ValueError("affine_logit_calibration must be fitted on development or calibration data")

    def transform_logits(self, logits) -> np.ndarray:
        """Apply calibrated logit transformation while preserving finite numerical stability."""
        array = np.asarray(logits, dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError("Association logits must be finite before calibration")
        if self.mode == "legacy_raw":
            return array
        if self.mode == "weighted_bce_prior_correction":
            return array - log(float(self.positive_weight))
        if self.mode == "temperature_scaling":
            return array / float(self.temperature)
        return float(self.scale) * array + float(self.bias)

    def transform_probabilities_from_logits(self, logits) -> np.ndarray:
        return safe_sigmoid(self.transform_logits(logits))

    def to_dict(self) -> dict[str, Any]:
        return {"protocol": CALIBRATION_PROTOCOL, **asdict(self)}


def extract_checkpoint_calibration_metadata(state: dict) -> dict | None:
    """Extract verified positive-weight metadata directly from a checkpoint state dict if present."""
    meta = state.get("calibration_metadata")
    if isinstance(meta, dict):
        pw = meta.get("positive_weight")
        if type(pw) in (int, float) and isfinite(pw) and pw > 0.0:
            return dict(meta)
    # Historical D1 checkpoints stored top-level retained_positive_pairs / retained_negative_pairs
    # from the training manifest merged into state! Verify exact presence without guessing.
    pos = state.get("retained_positive_pairs")
    neg = state.get("retained_negative_pairs")
    if type(pos) is int and type(neg) is int and pos > 0 and neg > 0:
        protocol = state.get("training_protocol") or {}
        has_rank = bool(protocol.get("ranking_weight") or protocol.get("rank_weight"))
        has_win = bool(protocol.get("window_weight"))
        return {
            "positive_weight": float(neg / pos),
            "positive_pairs": pos,
            "negative_pairs": neg,
            "training_objective": state.get("training_objective"),
            "training_data_sha256": state.get("data_sha256"),
            "has_auxiliary_losses": has_rank or has_win,
            "exact_posterior_guarantee": not (has_rank or has_win),
            "source": "checkpoint_embedded_counts",
        }
    return None


def load_calibration_sidecar(path: Path, expected_checkpoint_sha256: str) -> CalibrationSpec:
    """Load and cryptographically verify a calibration sidecar bound to an unmodified checkpoint."""
    if not sha256_string(expected_checkpoint_sha256):
        raise ValueError("Expected a valid checkpoint SHA-256 when loading a calibration sidecar")
    data = read_json(Path(path))
    if not isinstance(data, dict) or data.get("protocol") != CALIBRATION_PROTOCOL:
        raise ValueError(f"Unsupported association calibration sidecar protocol at {path}")
    if data.get("checkpoint_sha256") != expected_checkpoint_sha256:
        raise ValueError(
            f"Calibration sidecar checkpoint_sha256 mismatch: expected {expected_checkpoint_sha256}, "
            f"got {data.get('checkpoint_sha256')}"
        )
    fields = {key: value for key, value in data.items() if key != "protocol"}
    return CalibrationSpec(**fields)


def resolve_calibration_spec(
    *,
    mode: str = "legacy_raw",
    checkpoint_path: Path | None = None,
    checkpoint_state: dict | None = None,
    sidecar_path: Path | None = None,
    checkpoint_sha256: str | None = None,
) -> CalibrationSpec:
    """Resolve and validate the calibration specification for a checkpoint.

    Never guesses weights from model names and refuses to enable prior correction
    when verified training-weight metadata or a SHA-bound sidecar is absent.
    """
    if mode not in CALIBRATION_MODES:
        raise ValueError(f"Unknown association calibration mode: {mode!r}")
    actual_sha = checkpoint_sha256
    if actual_sha is None and checkpoint_path is not None:
        actual_sha = digest_file(Path(checkpoint_path))["sha256"]

    if mode == "legacy_raw":
        if sidecar_path is not None:
            raise ValueError("legacy_raw calibration cannot be paired with a calibration sidecar")
        return CalibrationSpec(mode="legacy_raw", checkpoint_sha256=actual_sha, source="legacy_raw")

    if sidecar_path is not None:
        if actual_sha is None:
            raise ValueError("Cannot verify calibration sidecar without a checkpoint SHA-256")
        spec = load_calibration_sidecar(Path(sidecar_path), actual_sha)
        if spec.mode != mode:
            raise ValueError(f"Calibration sidecar mode {spec.mode!r} differs from configured mode {mode!r}")
        if checkpoint_state is not None and spec.training_data_sha256:
            ckpt_data_sha = checkpoint_state.get("data_sha256")
            if ckpt_data_sha and ckpt_data_sha != spec.training_data_sha256:
                raise ValueError("Calibration sidecar training_data_sha256 differs from checkpoint data_sha256")
        return spec

    if mode in ("temperature_scaling", "affine_logit_calibration"):
        raise ValueError(f"{mode} requires a verified SHA-bound calibration sidecar fitted on development/calibration data")

    # mode == "weighted_bce_prior_correction" without external sidecar: must exist in checkpoint state!
    meta = extract_checkpoint_calibration_metadata(checkpoint_state or {})
    if meta is None:
        raise ValueError(
            "weighted_bce_prior_correction requires verified positive_weight metadata in the checkpoint "
            "or an explicit SHA-bound calibration sidecar; refusing to guess"
        )
    has_aux = bool(meta.get("has_auxiliary_losses", False))
    return CalibrationSpec(
        mode="weighted_bce_prior_correction",
        positive_weight=float(meta["positive_weight"]),
        checkpoint_sha256=actual_sha,
        fit_role="train_analytic",
        source=str(meta.get("source", "checkpoint_metadata")),
        training_objective=meta.get("training_objective"),
        has_auxiliary_losses=has_aux,
        exact_posterior_guarantee=not has_aux,
        training_data_sha256=meta.get("training_data_sha256"),
        positive_pairs=meta.get("positive_pairs"),
        negative_pairs=meta.get("negative_pairs"),
    )


def build_prior_sidecar(
    *,
    checkpoint_path: Path,
    output_path: Path,
    positive_pairs: int,
    negative_pairs: int,
    training_objective: str | None = None,
    has_auxiliary_losses: bool = False,
    training_data_sha256: str | None = None,
    source_manifest_path: Path | None = None,
) -> CalibrationSpec:
    """Create a SHA-bound prior-correction sidecar for a historical checkpoint without modifying the .pt file."""
    if type(positive_pairs) is not int or type(negative_pairs) is not int or positive_pairs < 1 or negative_pairs < 1:
        raise ValueError("Prior calibration sidecar requires positive integer positive_pairs and negative_pairs")
    ckpt_sha = digest_file(Path(checkpoint_path))["sha256"]
    manifest_sha = digest_file(Path(source_manifest_path))["sha256"] if source_manifest_path else None
    spec = CalibrationSpec(
        mode="weighted_bce_prior_correction",
        positive_weight=float(negative_pairs / positive_pairs),
        checkpoint_sha256=ckpt_sha,
        fit_role="train_analytic",
        source="verified_training_manifest_sidecar",
        training_objective=training_objective,
        has_auxiliary_losses=bool(has_auxiliary_losses),
        exact_posterior_guarantee=not bool(has_auxiliary_losses),
        training_data_sha256=training_data_sha256,
        source_manifest_sha256=manifest_sha,
        positive_pairs=positive_pairs,
        negative_pairs=negative_pairs,
    )
    write_json(Path(output_path), spec.to_dict())
    return spec


def fit_temperature_scaling(
    logits,
    labels,
    *,
    role: str,
    checkpoint_sha256: str,
    training_objective: str | None = None,
    has_auxiliary_losses: bool = False,
    training_data_sha256: str | None = None,
) -> CalibrationSpec:
    """Fit post-hoc temperature scaling strictly on development or calibration splits (never final)."""
    from scipy.optimize import minimize

    if role not in ("development", "calibration"):
        raise ValueError("Temperature scaling may only be fitted on 'development' or 'calibration' splits")
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(z) < 2 or z.shape != y.shape or not np.isfinite(z).all() or set(np.unique(y).tolist()) != {0.0, 1.0}:
        raise ValueError("Temperature scaling requires finite logits and binary labels with both classes")

    def nll(params):
        log_t = float(params[0])
        temp = float(np.exp(log_t))
        scaled = np.clip(z / temp, -_LOGIT_CLIP, _LOGIT_CLIP)
        # Stable BCE from logits: max(x, 0) - x*y + log(1 + exp(-|x|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    opt = minimize(nll, np.array([0.0]), method="L-BFGS-B", bounds=[(-4.0, 4.0)])
    if not opt.success or not np.isfinite(opt.x[0]):
        raise ValueError(f"Temperature scaling optimization failed: {opt.message}")
    temperature = float(np.exp(opt.x[0]))
    return CalibrationSpec(
        mode="temperature_scaling",
        temperature=temperature,
        checkpoint_sha256=checkpoint_sha256,
        fit_role=role,
        source=f"fitted_{role}_temperature_scaling",
        training_objective=training_objective,
        has_auxiliary_losses=bool(has_auxiliary_losses),
        exact_posterior_guarantee=False,
        training_data_sha256=training_data_sha256,
    )


def fit_affine_calibration(
    logits,
    labels,
    *,
    role: str,
    checkpoint_sha256: str,
    training_objective: str | None = None,
    has_auxiliary_losses: bool = False,
    training_data_sha256: str | None = None,
) -> CalibrationSpec:
    """Fit post-hoc Platt/affine logit calibration strictly on development or calibration splits (never final)."""
    from scipy.optimize import minimize

    if role not in ("development", "calibration"):
        raise ValueError("Affine logit calibration may only be fitted on 'development' or 'calibration' splits")
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(z) < 2 or z.shape != y.shape or not np.isfinite(z).all() or set(np.unique(y).tolist()) != {0.0, 1.0}:
        raise ValueError("Affine calibration requires finite logits and binary labels with both classes")

    def nll(params):
        log_a, b = float(params[0]), float(params[1])
        a = float(np.exp(log_a))
        scaled = np.clip(a * z + b, -_LOGIT_CLIP, _LOGIT_CLIP)
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean() + 1e-4 * (log_a**2 + b**2))

    opt = minimize(nll, np.array([0.0, 0.0]), method="L-BFGS-B", bounds=[(-4.0, 4.0), (-20.0, 20.0)])
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError(f"Affine logit calibration optimization failed: {opt.message}")
    scale = float(np.exp(opt.x[0]))
    bias = float(opt.x[1])
    return CalibrationSpec(
        mode="affine_logit_calibration",
        scale=scale,
        bias=bias,
        checkpoint_sha256=checkpoint_sha256,
        fit_role=role,
        source=f"fitted_{role}_affine_calibration",
        training_objective=training_objective,
        has_auxiliary_losses=bool(has_auxiliary_losses),
        exact_posterior_guarantee=False,
        training_data_sha256=training_data_sha256,
    )


def wrap_logit_scorer(logit_fn, spec: CalibrationSpec):
    """Wrap a raw-logit scorer with a CalibrationSpec and double-calibration protection."""
    if getattr(logit_fn, "_calibration_applied", False):
        raise ValueError("Association scorer is already calibrated; refusing double calibration")

    def calibrated(*args, **kwargs):
        logits = logit_fn(*args, **kwargs)
        return spec.transform_probabilities_from_logits(logits)

    calibrated._calibration_applied = True
    calibrated.calibration_spec = spec
    calibrated.calibration_mode = spec.mode
    calibrated.raw_logit_fn = logit_fn
    return calibrated
