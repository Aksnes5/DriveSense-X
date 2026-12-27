"""Bounded probabilistic image-plane motion and pre/post-crop recovery gates."""

from dataclasses import dataclass
import json
from math import isfinite, log
from pathlib import Path

import numpy as np

from ..datasets.common import digest_file, write_json
from ..tracking.types import validated_box


MOTION_PROTOCOL = "drivesense-v2-motion-center-v1"
MOTION_FEATURES = (
    "last_observation_age", "predict_dt", "kf_vx", "kf_vy", "kf_vw", "kf_vh",
    "observed_vx", "observed_vy", "previous_observation_dt", "log_relative_sigma_x",
    "log_relative_sigma_y", "occlusion_proxy", "road_probability", "road_known",
)
_RESIDUAL_LIMIT = .75  # units of the predicted box width/height
_LOG_SCALE_LIMIT = log(2.)
_VARIANCE_FLOOR = .0025  # normalized coordinates


def _center(box):
    return (.5 * (box[0] + box[2]), .5 * (box[1] + box[3]))


def _array(value, shape, label):
    array = np.array(value, dtype=np.float64, copy=True)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid finite {label} of shape {shape}")
    array.setflags(write=False)
    return array


def _covariance(value):
    covariance = _array(value, (2, 2), "two-dimensional covariance")
    if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=1e-10):
        raise ValueError("Motion covariance must be symmetric")
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Motion covariance must be positive definite") from exc
    return covariance


@dataclass(frozen=True)
class MotionExample:
    """KF already predicted to timestamp; features only use observations available then."""

    features: np.ndarray
    center: np.ndarray
    covariance: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "features", _array(self.features, (len(MOTION_FEATURES),), "motion features"))
        object.__setattr__(self, "center", _array(self.center, (2,), "center"))
        object.__setattr__(self, "covariance", _covariance(self.covariance))
        scale = _array(self.scale, (2,), "pixel scale")
        if np.any(scale <= 0):
            raise ValueError("Motion scale must be positive")
        object.__setattr__(self, "scale", scale)


@dataclass(frozen=True)
class CenterDistribution:
    """Two-dimensional center distribution in pixels, independent of the KF 4-D gate."""

    mean: np.ndarray
    covariance: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "mean", _array(self.mean, (2,), "predicted mean"))
        object.__setattr__(self, "covariance", _covariance(self.covariance))
        scale = _array(self.scale, (2,), "predicted scale")
        if np.any(scale <= 0):
            raise ValueError("Predicted scale must be positive")
        object.__setattr__(self, "scale", scale)

    def distance(self, bbox):
        offset = np.asarray(_center(validated_box(bbox))) - self.mean
        return float(offset @ np.linalg.solve(self.covariance, offset))

    @property
    def uncertainty(self):
        return float(np.clip(np.mean(np.sqrt(np.diag(self.covariance)) / self.scale), 0., 1.))

    def soft_cost(self, bbox, gate=5.991):
        if not isfinite(gate) or gate <= 0:
            raise ValueError("Center gate must be finite and positive")
        return min(1., self.distance(bbox) / gate)


def motion_example(state, history, timestamp, *, last_observed, dt=0., occlusion=0., road_probability=None):
    """Pack causal offsets from a predicted KF state and committed observation history."""
    if (
        not all(map(isfinite, (timestamp, last_observed, dt, occlusion)))
        or last_observed > timestamp or dt < 0 or not 0 <= occlusion <= 1
        or (road_probability is not None and not 0 <= road_probability <= 1)
    ):
        raise ValueError("Invalid causal motion timestamp or context")
    samples = [(time, box) for time, box in history if time <= last_observed]
    samples.sort(key=lambda item: item[0])
    scale = np.maximum(np.asarray(state.mean[2:4]), 2.)
    covariance = state.covariance[:2, :2]
    observed_v = np.zeros(2)
    observed_dt = 0.
    if samples:
        current_t, current = samples[-1]
        earlier = [(time, box) for time, box in samples if time < current_t]
        if earlier:
            prior_t, prior = earlier[-1]
            observed_dt = current_t - prior_t
            observed_v = (np.asarray(_center(current)) - _center(prior)) / scale / max(.01, observed_dt)
    features = np.r_[
        min(timestamp - last_observed, 5.), min(dt, 5.),
        np.clip(state.mean[4:8] / np.tile(scale, 2), -5., 5.),
        np.clip(observed_v, -5., 5.), min(observed_dt, 5.),
        np.clip(np.log(np.sqrt(np.diag(covariance)) / scale), -8., 4.),
        occlusion, .0 if road_probability is None else road_probability, road_probability is not None,
    ]
    return MotionExample(features, state.mean[:2], covariance, scale)


class ProbabilityMotion:
    """Learned affine residuals and covariance scale after a bounded nonlinear map."""

    def __init__(self, weights, *, calibration_scale=1.):
        self.weights = _array(weights, (4, len(MOTION_FEATURES) + 1), "motion weights")
        if not isfinite(calibration_scale) or not .5 <= calibration_scale <= 2.:
            raise ValueError("Calibration scale must be in [0.5, 2]")
        self.calibration_scale = float(calibration_scale)

    def predict(self, example):
        raw = np.tanh(self.weights @ np.r_[example.features, 1.])
        delta = _RESIDUAL_LIMIT * example.scale * raw[:2]
        spread = np.exp(_LOG_SCALE_LIMIT * raw[2:]) * self.calibration_scale
        learned = example.covariance * np.outer(spread, spread) + np.diag(_VARIANCE_FLOOR * example.scale**2)
        return CenterDistribution(example.center + delta, learned, example.scale)

    def save(self, path, *, contract, data_sha256, training_sequences, split_policy_sha256,
             calibration_sequences=(), calibration_data_sha256=None):
        state = {
            "protocol": MOTION_PROTOCOL, "feature_order": list(MOTION_FEATURES),
            "weights": self.weights.tolist(), "calibration_scale": self.calibration_scale,
            "contract": contract, "data_sha256": data_sha256, "training_sequences": list(training_sequences),
            "split_policy_sha256": split_policy_sha256, "calibration_sequences": list(calibration_sequences),
            "calibration_data_sha256": calibration_data_sha256,
        }
        _validate_checkpoint(state, contract)
        write_json(Path(path), state)

    @classmethod
    def load(cls, path, *, expected_contract):
        with Path(path).open(encoding="utf-8") as stream:
            state = json.load(stream)
        _validate_checkpoint(state, expected_contract)
        model = cls(state["weights"], calibration_scale=state["calibration_scale"])
        model.provenance = {key: value for key, value in state.items() if key != "weights"}
        model.provenance["checkpoint_sha256"] = digest_file(Path(path))["sha256"]
        return model


def _validate_checkpoint(state, expected):
    from ..learning.contract import sha256_string

    sequences = state.get("training_sequences")
    calibration = state.get("calibration_sequences")
    if (
        state.get("protocol") != MOTION_PROTOCOL or state.get("feature_order") != list(MOTION_FEATURES)
        or not isinstance(expected, dict) or not expected or state.get("contract") != expected
        or not all(sha256_string(state.get(key)) for key in ("split_policy_sha256", "data_sha256"))
        or not isinstance(sequences, list) or not sequences
        or not isinstance(calibration, list)
        or any(not isinstance(sequence, str) or not sequence for sequence in sequences + calibration)
        or len(set(sequences + calibration)) != len(sequences) + len(calibration)
        or bool(calibration) != sha256_string(state.get("calibration_data_sha256"))
        or (state.get("calibration_scale") != 1. and not calibration)
    ):
        raise ValueError("Motion checkpoint protocol, provenance or operating contract mismatch")


def fit_probability_motion(examples, target_centers, *, regularization=.01, max_iterations=150):
    """Fit on a caller-verified training split using normalized Gaussian NLL."""
    from scipy.optimize import minimize

    if not examples or not isfinite(regularization) or regularization <= 0 or max_iterations < 1:
        raise ValueError("Motion fit expects examples, positive regularization and iterations")
    center = np.stack([item.center for item in examples])
    scale = np.stack([item.scale for item in examples])
    covariances = np.stack([item.covariance for item in examples]) / (scale[:, :, None] * scale[:, None, :])
    targets = (_array(target_centers, center.shape, "training targets") - center) / scale
    matrix = np.column_stack((np.stack([item.features for item in examples]), np.ones(len(center))))
    shape = (4, matrix.shape[1])
    eye = np.eye(2) * _VARIANCE_FLOOR

    def objective(flat):
        weights = flat.reshape(shape)
        bounded = np.tanh(matrix @ weights.T)
        spread = np.exp(_LOG_SCALE_LIMIT * bounded[:, 2:])
        scaled = covariances * spread[:, :, None] * spread[:, None, :]
        covariance = scaled + eye
        error = targets - _RESIDUAL_LIMIT * bounded[:, :2]
        inverse = np.linalg.inv(covariance)
        solved = np.einsum("nij,nj->ni", inverse, error)
        nll = .5 * (np.sum(error * solved, axis=1) + np.linalg.slogdet(covariance)[1])
        grad_covariance = .5 * (inverse - solved[:, :, None] * solved[:, None, :])
        grad_raw = np.column_stack((
            -_RESIDUAL_LIMIT * solved,
            2. * _LOG_SCALE_LIMIT * (grad_covariance * scaled).sum(axis=-1),
        )) * (1. - bounded**2)
        gradient = grad_raw.T @ matrix / len(matrix) + 2. * regularization * weights
        return float(nll.mean() + regularization * np.square(weights).sum()), gradient.ravel()

    init_x = np.zeros(np.prod(shape))
    init_fun = float(objective(init_x)[0])
    fit = minimize(
        objective,
        init_x,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iterations, "maxfun": max(15000, max_iterations * 25)},
    )
    finite_ok = bool(np.isfinite(fit.fun) and np.all(np.isfinite(fit.x)))
    grad_inf = (
        float(np.max(np.abs(fit.jac)))
        if finite_ok and np.all(np.isfinite(fit.jac))
        else float("inf")
    )
    iter_limit_converged = bool(
        fit.status == 1
        and max_iterations >= 500
        and finite_ok
        and float(fit.fun) < init_fun
        and grad_inf < 1e-2
    )
    if not ((fit.success and finite_ok) or iter_limit_converged):
        raise ValueError(f"Motion fit failed: {fit.message}")
    return ProbabilityMotion(fit.x.reshape(shape))


def calibrate_probability_motion(model, examples, target_centers, *, coverage=.90, max_scale=2.):
    """Bounded global scale from held-out calibration rows; fail if coverage needs a larger ellipse."""
    if not examples or not 0 < coverage < 1 or not .5 <= max_scale <= 2.:
        raise ValueError("Invalid calibration rows, coverage or covariance bound")
    centers = _array(target_centers, (len(examples), 2), "calibration centers")
    gate = -2. * log(1. - coverage)  # chi-square with 2 degrees of freedom

    def reaches(scale):
        predictor = ProbabilityMotion(model.weights, calibration_scale=scale)
        distances = []
        for example, target in zip(examples, centers):
            prediction = predictor.predict(example)
            residual = target - prediction.mean
            distances.append(residual @ np.linalg.solve(prediction.covariance, residual))
        return np.mean(np.asarray(distances) <= gate) >= coverage

    if not reaches(max_scale):
        raise ValueError("Requested empirical coverage exceeds the motion covariance bound")
    low, high = .5, max_scale
    for _ in range(18):
        middle = (low + high) / 2
        if reaches(middle):
            high = middle
        else:
            low = middle
    return ProbabilityMotion(model.weights, calibration_scale=high)


CONDITIONAL_MOTION_PROTOCOL = "drivesense-v2_1-conditional-motion-calibration-v1"
DEFAULT_AGE_EDGES = (0.0, 0.25, 0.65, float("inf"))
DEFAULT_SCALE_EDGES = (0.0, 48.0, 128.0, float("inf"))


def _stratum_key(example: MotionExample, age_edges=DEFAULT_AGE_EDGES, scale_edges=DEFAULT_SCALE_EDGES) -> str:
    age = float(example.features[0])
    scale_px = float(np.sqrt(float(example.scale[0]) * float(example.scale[1])))
    age_idx = int(np.searchsorted(age_edges[1:], age, side="right"))
    scale_idx = int(np.searchsorted(scale_edges[1:], scale_px, side="right"))
    return f"age{age_idx}_scale{scale_idx}"


def _ellipse_area(covariance: np.ndarray, gate: float) -> float:
    det = float(np.linalg.det(covariance))
    return float(np.pi * np.sqrt(max(det, 0.0)) * gate)


@dataclass(frozen=True)
class ConditionalCalibrationReport:
    protocol: str
    target_coverage: float
    global_scale: float
    stratum_scales: dict[str, float]
    stratum_stats: dict[str, dict]
    overall_coverage: float
    global_only_coverage: float
    mean_ellipse_area: float
    global_only_mean_ellipse_area: float
    min_stratum_samples: int
    exchangeability_caveats: tuple[str, ...]


class ConditionalProbabilityMotion:
    """Stratum-conditioned conformal scale wrapper over a fixed ``ProbabilityMotion`` model."""

    def __init__(self, base_model: ProbabilityMotion, *, global_scale: float,
                 stratum_scales: dict[str, float],
                 age_edges: tuple[float, ...] = DEFAULT_AGE_EDGES,
                 scale_edges: tuple[float, ...] = DEFAULT_SCALE_EDGES):
        if not isfinite(global_scale) or not 0.5 <= global_scale <= 4.0:
            raise ValueError("Conditional motion global_scale must be finite in [0.5, 4.0]")
        for name, scale in stratum_scales.items():
            if not isfinite(scale) or not 0.5 <= scale <= 4.0:
                raise ValueError(f"Invalid conditional scale for stratum {name}: {scale}")
        self.base_model = base_model
        self.global_scale = float(global_scale)
        self.stratum_scales = {str(k): float(v) for k, v in stratum_scales.items()}
        self.age_edges = tuple(age_edges)
        self.scale_edges = tuple(scale_edges)

    def scale_for(self, example: MotionExample) -> float:
        key = _stratum_key(example, self.age_edges, self.scale_edges)
        return self.stratum_scales.get(key, self.global_scale)

    def predict(self, example: MotionExample) -> CenterDistribution:
        scale = self.scale_for(example)
        raw = np.tanh(self.base_model.weights @ np.r_[example.features, 1.])
        delta = _RESIDUAL_LIMIT * example.scale * raw[:2]
        spread = np.exp(_LOG_SCALE_LIMIT * raw[2:]) * scale
        learned = example.covariance * np.outer(spread, spread) + np.diag(_VARIANCE_FLOOR * example.scale**2)
        return CenterDistribution(example.center + delta, learned, example.scale)

    def save(self, path: Path, *, base_checkpoint_sha256: str, calibration_role: str,
             calibration_sequences: list[str], split_policy_sha256: str,
             calibration_data_sha256: str, target_coverage: float, min_stratum_samples: int,
             report: ConditionalCalibrationReport | None = None):
        from ..learning.contract import sha256_string

        if calibration_role not in ("train", "development", "calibration"):
            raise ValueError(f"Illegal conditional motion calibration role: {calibration_role!r} (final forbidden)")
        if not all(sha256_string(v) for v in (base_checkpoint_sha256, split_policy_sha256, calibration_data_sha256)):
            raise ValueError("Conditional motion save requires valid SHA-256 digests")
        payload = {
            "protocol": CONDITIONAL_MOTION_PROTOCOL,
            "base_checkpoint_sha256": base_checkpoint_sha256,
            "calibration_role": calibration_role,
            "calibration_sequences": sorted(set(calibration_sequences)),
            "split_policy_sha256": split_policy_sha256,
            "calibration_data_sha256": calibration_data_sha256,
            "target_coverage": float(target_coverage),
            "min_stratum_samples": int(min_stratum_samples),
            "global_scale": float(self.global_scale),
            "stratum_scales": dict(self.stratum_scales),
            "age_edges": [None if not isfinite(v) else float(v) for v in self.age_edges],
            "scale_edges": [None if not isfinite(v) else float(v) for v in self.scale_edges],
            "stratum_stats": report.stratum_stats if report is not None else {},
            "exchangeability_caveats": list(report.exchangeability_caveats) if report is not None else [],
        }
        write_json(Path(path), payload)

    @classmethod
    def load(cls, path: Path, *, base_model: ProbabilityMotion, expected_base_sha256: str | None = None):
        with Path(path).open(encoding="utf-8") as handle:
            state = json.load(handle)
        if state.get("protocol") != CONDITIONAL_MOTION_PROTOCOL:
            raise ValueError("Conditional motion calibration protocol mismatch")
        if state.get("calibration_role") == "final" or state.get("calibration_role") not in ("train", "development", "calibration"):
            raise ValueError("Illegal conditional motion calibration role (final forbidden)")
        if expected_base_sha256 is not None and state.get("base_checkpoint_sha256") != expected_base_sha256:
            raise ValueError("Conditional motion artifact does not match base motion checkpoint SHA-256")
        age_edges = tuple(float("inf") if v is None else float(v) for v in state["age_edges"])
        scale_edges = tuple(float("inf") if v is None else float(v) for v in state["scale_edges"])
        obj = cls(
            base_model,
            global_scale=float(state["global_scale"]),
            stratum_scales={k: float(v) for k, v in state["stratum_scales"].items()},
            age_edges=age_edges,
            scale_edges=scale_edges,
        )
        obj.provenance = state
        return obj


def _solve_scale(model: ProbabilityMotion, examples: list[MotionExample], centers: np.ndarray,
                 *, coverage: float, min_scale: float = 0.5, max_scale: float = 4.0) -> tuple[float, bool]:
    gate = -2. * log(1. - coverage)

    def _eval(scale: float) -> float:
        raw_hits = 0
        for example, target in zip(examples, centers):
            raw = np.tanh(model.weights @ np.r_[example.features, 1.])
            delta = _RESIDUAL_LIMIT * example.scale * raw[:2]
            spread = np.exp(_LOG_SCALE_LIMIT * raw[2:]) * scale
            cov = example.covariance * np.outer(spread, spread) + np.diag(_VARIANCE_FLOOR * example.scale**2)
            residual = target - (example.center + delta)
            if float(residual @ np.linalg.solve(cov, residual)) <= gate:
                raw_hits += 1
        # Finite-sample conformal quantile ceiling: ceil((n+1)*coverage)/n clipped to 1.0
        n = len(examples)
        target_hits = min(n, int(np.ceil((n + 1) * coverage)))
        return raw_hits >= target_hits

    if not _eval(max_scale):
        return float(max_scale), False
    low, high = min_scale, max_scale
    for _ in range(20):
        mid = 0.5 * (low + high)
        if _eval(mid):
            high = mid
        else:
            low = mid
    return float(high), True


def calibrate_conditional_motion(
    model: ProbabilityMotion,
    examples: list[MotionExample],
    target_centers,
    *,
    coverage: float = 0.90,
    min_stratum_samples: int = 30,
    max_scale: float = 4.0,
    age_edges: tuple[float, ...] = DEFAULT_AGE_EDGES,
    scale_edges: tuple[float, ...] = DEFAULT_SCALE_EDGES,
) -> tuple[ConditionalProbabilityMotion, ConditionalCalibrationReport]:
    """Fit stratum-conditioned finite-sample scales with fallback to global scale for low-support strata.

    Note: Frame-level residuals within a video sequence are temporally correlated, so exact
    exchangeability does not hold at the frame level. Confirm empirical coverage at the
    sequence-block level on held-out development sequences before promoting to deployment.
    """
    if not examples or not 0 < coverage < 1 or min_stratum_samples < 1 or not 0.5 <= max_scale <= 4.0:
        raise ValueError("Invalid conditional motion calibration arguments")
    centers = _array(target_centers, (len(examples), 2), "calibration centers")
    gate = -2. * log(1. - coverage)
    global_scale, global_ok = _solve_scale(model, examples, centers, coverage=coverage, max_scale=max_scale)

    grouped: dict[str, list[int]] = {}
    for idx, ex in enumerate(examples):
        grouped.setdefault(_stratum_key(ex, age_edges, scale_edges), []).append(idx)

    stratum_scales: dict[str, float] = {}
    stratum_stats: dict[str, dict] = {}
    for key, indices in sorted(grouped.items()):
        sub_ex = [examples[i] for i in indices]
        sub_c = centers[indices]
        if len(indices) >= min_stratum_samples:
            scale, reached = _solve_scale(model, sub_ex, sub_c, coverage=coverage, max_scale=max_scale)
            fallback = False
        else:
            scale, reached = global_scale, global_ok
            fallback = True
        stratum_scales[key] = scale
        predictor = ConditionalProbabilityMotion(
            model, global_scale=global_scale, stratum_scales={key: scale},
            age_edges=age_edges, scale_edges=scale_edges,
        )
        hits = []
        areas = []
        for ex, target in zip(sub_ex, sub_c):
            dist = predictor.predict(ex)
            residual = target - dist.mean
            d2 = float(residual @ np.linalg.solve(dist.covariance, residual))
            hits.append(d2 <= gate)
            areas.append(_ellipse_area(dist.covariance, gate))
        stratum_stats[key] = {
            "samples": len(indices),
            "scale": scale,
            "used_global_fallback": fallback,
            "target_reached_within_bound": reached,
            "empirical_coverage": float(np.mean(hits)),
            "mean_ellipse_area_px2": float(np.mean(areas)),
        }

    conditional = ConditionalProbabilityMotion(
        model, global_scale=global_scale, stratum_scales=stratum_scales,
        age_edges=age_edges, scale_edges=scale_edges,
    )
    global_only = ConditionalProbabilityMotion(
        model, global_scale=global_scale, stratum_scales={},
        age_edges=age_edges, scale_edges=scale_edges,
    )
    cond_hits, cond_areas = [], []
    glob_hits, glob_areas = [], []
    for ex, target in zip(examples, centers):
        cd = conditional.predict(ex)
        gd = global_only.predict(ex)
        cr = target - cd.mean
        gr = target - gd.mean
        cond_hits.append(float(cr @ np.linalg.solve(cd.covariance, cr)) <= gate)
        glob_hits.append(float(gr @ np.linalg.solve(gd.covariance, gr)) <= gate)
        cond_areas.append(_ellipse_area(cd.covariance, gate))
        glob_areas.append(_ellipse_area(gd.covariance, gate))

    report = ConditionalCalibrationReport(
        protocol=CONDITIONAL_MOTION_PROTOCOL,
        target_coverage=float(coverage),
        global_scale=float(global_scale),
        stratum_scales=stratum_scales,
        stratum_stats=stratum_stats,
        overall_coverage=float(np.mean(cond_hits)),
        global_only_coverage=float(np.mean(glob_hits)),
        mean_ellipse_area=float(np.mean(cond_areas)),
        global_only_mean_ellipse_area=float(np.mean(glob_areas)),
        min_stratum_samples=int(min_stratum_samples),
        exchangeability_caveats=(
            "Frame-level motion residuals within the same video sequence are temporally correlated.",
            "Finite-sample split conformal guarantees assume exchangeability; confirm coverage by sequence block.",
            "Coverage gains must be evaluated jointly with ellipse area (mean_ellipse_area_px2) to prevent gate inflation.",
        ),
    )
    return conditional, report


def auxiliary_candidates(tracks, detections, predictions, base_pairs, *, timestamp,
                         max_age=.8, top_k=2, gate=5.991, min_confidence=.45, radius=2.):
    """Return bounded proposals before crop, with no dependency on current appearance."""
    if not (
        isfinite(timestamp) and 0 < max_age <= 2. and type(top_k) is int and 1 <= top_k <= 4
        and 0 < gate <= 9.211 and 0 <= min_confidence <= 1 and 0 < radius <= 3.
    ):
        raise ValueError("Auxiliary motion requires bounded gates and a finite timestamp")
    ranked = []
    for track in tracks:
        age = timestamp - track.observed_at
        if track.track_id not in predictions or track.hits < 2 or track.misses < 1 or not 0 < age <= max_age:
            continue
        prediction = predictions[track.track_id]
        for index, detection in enumerate(detections):
            key = (track.track_id, index)
            if key in base_pairs or track.class_id != detection.class_id or detection.confidence < min_confidence:
                continue
            center = np.asarray(_center(detection.bbox))
            if np.linalg.norm((center - prediction.mean) / prediction.scale) > radius:
                continue
            distance = prediction.distance(detection.bbox)
            if distance <= gate:
                ranked.append((distance, track.track_id, index))
    accepted, rows, columns = {}, {}, {}
    for distance, track_id, index in sorted(ranked):
        if rows.get(track_id, 0) < top_k and columns.get(index, 0) < top_k:
            accepted[(track_id, index)] = distance
            rows[track_id] = rows.get(track_id, 0) + 1
            columns[index] = columns.get(index, 0) + 1
    return accepted


def verify_auxiliary(track, detection, embedding, timestamp, *, min_similarity=.75, min_reliability=.40):
    """An auxiliary proposal stays out of matching without independent current appearance."""
    if not .5 <= min_similarity <= 1 or not 0 <= min_reliability <= 1:
        raise ValueError("Invalid auxiliary appearance verification thresholds")
    if embedding is None or track.class_id != detection.class_id:
        return False
    evidence = track.memory.compare(embedding, timestamp)
    return bool(evidence and evidence.similarity >= min_similarity and evidence.reliability >= min_reliability)

def save_motion_replay(path, rows, manifest):
    """Write causal priors and offline ground-truth centers without pickle."""
    from ..datasets.common import atomic_file, json_line

    if not rows or manifest.get("protocol") != MOTION_PROTOCOL:
        raise ValueError("No usable causal motion examples or incorrect protocol")
    sequence, examples, centers = zip(*rows)
    with atomic_file(Path(path), binary=True) as handle:
        np.savez_compressed(
            handle, features=np.stack([row.features for row in examples]),
            center=np.stack([row.center for row in examples]),
            scale=np.stack([row.scale for row in examples]),
            covariance=np.stack([row.covariance for row in examples]), target=np.asarray(centers, dtype=np.float64),
            sequences=np.asarray(sequence), metadata=np.array(json_line(manifest)),
        )


def read_motion_replay(path, policy_path, *, role="train"):
    from ..datasets.partitions import load_policy
    from ..learning.contract import sha256_string

    if role not in ("train", "development"):
        raise ValueError("Motion replay accepts only train or development sequences")
    with np.load(path, allow_pickle=False) as artifact:
        state = json.loads(artifact["metadata"].item())
        features, centers, covariance, scale, targets, sequences = (
            artifact[key] for key in ("features", "center", "covariance", "scale", "target", "sequences"))
    policy = load_policy(Path(policy_path))
    policy_sha = digest_file(Path(policy_path))["sha256"]
    n = len(features)
    if (
        not n or state.get("protocol") != MOTION_PROTOCOL or state.get("feature_order") != list(MOTION_FEATURES)
        or state.get("role") != role or policy_sha != state.get("split_policy_sha256")
        or not isinstance(state.get("input_contract"), dict) or not state["input_contract"]
        or not sha256_string(state.get("detection_cache_sha256"))
        or features.shape != (n, len(MOTION_FEATURES)) or centers.shape != (n, 2)
        or covariance.shape != (n, 2, 2) or scale.shape != (n, 2) or targets.shape != (n, 2)
        or sequences.shape != (n,) or sequences.dtype.kind != "U" or not np.isfinite(targets).all()
        or set(sequences) - policy[role] or state.get("sequences") != sorted(set(sequences))
    ):
        raise ValueError("Motion replay shape, provenance, protocol or partition differs")
    return [MotionExample(*row) for row in zip(features, centers, covariance, scale, strict=True)], targets, state


def train_motion_replay(args):
    """Fit first; optionally calibrate a held-out artifact from a separate sequence subset."""
    train, target, state = read_motion_replay(args.input, args.policy)
    model = fit_probability_motion(train, target, regularization=args.regularization,
                                   max_iterations=args.max_iterations)
    calibration_sequences, calibration_data_sha256 = (), None
    if args.calibration:
        examples, labels, calibration = read_motion_replay(
            args.calibration, args.policy, role=getattr(args, "calibration_role", "train"),
        )
        if set(calibration["sequences"]) & set(state["sequences"]):
            raise ValueError("Motion fitting and calibration sequences overlap")
        if calibration["input_contract"] != state["input_contract"]:
            raise ValueError("Motion calibration operational inputs differ from training")
        model = calibrate_probability_motion(model, examples, labels, coverage=args.coverage)
        calibration_sequences = calibration["sequences"]
        calibration_data_sha256 = digest_file(Path(args.calibration))["sha256"]
    model.save(
        args.output, contract=state["input_contract"], data_sha256=digest_file(Path(args.input))["sha256"],
        split_policy_sha256=state["split_policy_sha256"], training_sequences=state["sequences"],
        calibration_sequences=calibration_sequences, calibration_data_sha256=calibration_data_sha256,
    )
    return {"checkpoint": str(args.output), "training_rows": len(train),
            "calibration_sequences": list(calibration_sequences)}


def evaluate_conditional_motion(model: ConditionalProbabilityMotion, examples: list[MotionExample],
                                target_centers, *, coverage: float = 0.90) -> dict:
    """Evaluate empirical coverage AND ellipse area jointly per stratum and overall."""
    centers = _array(target_centers, (len(examples), 2), "evaluation centers")
    gate = -2. * log(1. - coverage)
    global_only = ConditionalProbabilityMotion(
        model.base_model, global_scale=model.global_scale, stratum_scales={},
        age_edges=model.age_edges, scale_edges=model.scale_edges,
    )
    by_stratum: dict[str, list[tuple[bool, float, bool, float]]] = {}
    all_rows = []
    for ex, target in zip(examples, centers):
        cd = model.predict(ex)
        gd = global_only.predict(ex)
        c_hit = float((target - cd.mean) @ np.linalg.solve(cd.covariance, target - cd.mean)) <= gate
        g_hit = float((target - gd.mean) @ np.linalg.solve(gd.covariance, target - gd.mean)) <= gate
        c_area = _ellipse_area(cd.covariance, gate)
        g_area = _ellipse_area(gd.covariance, gate)
        row = (c_hit, c_area, g_hit, g_area)
        all_rows.append(row)
        by_stratum.setdefault(_stratum_key(ex, model.age_edges, model.scale_edges), []).append(row)

    def _agg(rows):
        ch = [r[0] for r in rows]
        ca = [r[1] for r in rows]
        gh = [r[2] for r in rows]
        ga = [r[3] for r in rows]
        mean_ca = float(np.mean(ca))
        mean_ga = float(np.mean(ga))
        return {
            "samples": len(rows),
            "conditional_coverage": float(np.mean(ch)),
            "global_only_coverage": float(np.mean(gh)),
            "conditional_mean_ellipse_area_px2": mean_ca,
            "global_only_mean_ellipse_area_px2": mean_ga,
            "ellipse_area_ratio_vs_global": float(mean_ca / mean_ga) if mean_ga > 0 else None,
        }

    return {
        "protocol": CONDITIONAL_MOTION_PROTOCOL,
        "target_coverage": float(coverage),
        "overall": _agg(all_rows),
        "by_stratum": {k: _agg(v) for k, v in sorted(by_stratum.items())},
    }


def build_parser():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cal = sub.add_parser("calibrate-conditional", help="Fit and save stratum-conditioned motion calibration")
    cal.add_argument("--checkpoint", type=Path, required=True)
    cal.add_argument("--calibration", type=Path, required=True)
    cal.add_argument("--policy", type=Path, required=True)
    cal.add_argument("--calibration-role", choices=("train", "development"), required=True)
    cal.add_argument("--coverage", type=float, default=0.90)
    cal.add_argument("--min-stratum-samples", type=int, default=30)
    cal.add_argument("--max-scale", type=float, default=4.0)
    cal.add_argument("--output", type=Path, required=True)

    ev = sub.add_parser("evaluate-conditional", help="Evaluate saved conditional motion calibration on disjoint dev replay")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--conditional", type=Path, required=True)
    ev.add_argument("--input", type=Path, required=True)
    ev.add_argument("--policy", type=Path, required=True)
    ev.add_argument("--role", choices=("train", "development"), default="development")
    ev.add_argument("--coverage", type=float, default=0.90)
    ev.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "calibrate-conditional":
        examples, targets, cal_state = read_motion_replay(args.calibration, args.policy, role=args.calibration_role)
        base = ProbabilityMotion.load(args.checkpoint, expected_contract=cal_state["input_contract"])
        if set(base.provenance["training_sequences"]) & set(cal_state["sequences"]):
            raise ValueError("Conditional motion calibration sequences overlap base model training sequences")
        cond, report = calibrate_conditional_motion(
            base, examples, targets, coverage=args.coverage,
            min_stratum_samples=args.min_stratum_samples, max_scale=args.max_scale,
        )
        cond.save(
            args.output,
            base_checkpoint_sha256=base.provenance["checkpoint_sha256"],
            calibration_role=args.calibration_role,
            calibration_sequences=cal_state["sequences"],
            split_policy_sha256=cal_state["split_policy_sha256"],
            calibration_data_sha256=digest_file(args.calibration)["sha256"],
            target_coverage=args.coverage,
            min_stratum_samples=args.min_stratum_samples,
            report=report,
        )
        print(json.dumps({"output": str(args.output), "overall_coverage": report.overall_coverage,
                          "mean_ellipse_area": report.mean_ellipse_area}))
    else:
        examples, targets, eval_state = read_motion_replay(args.input, args.policy, role=args.role)
        base = ProbabilityMotion.load(args.checkpoint, expected_contract=eval_state["input_contract"])
        cond = ConditionalProbabilityMotion.load(
            args.conditional, base_model=base, expected_base_sha256=base.provenance["checkpoint_sha256"],
        )
        if set(cond.provenance["calibration_sequences"]) & set(eval_state["sequences"]):
            raise ValueError("Conditional motion evaluation sequences overlap calibration sequences")
        summary = evaluate_conditional_motion(cond, examples, targets, coverage=args.coverage)
        summary["provenance"] = {
            "base_checkpoint_sha256": base.provenance["checkpoint_sha256"],
            "conditional_sha256": digest_file(args.conditional)["sha256"],
            "eval_data_sha256": digest_file(args.input)["sha256"],
            "eval_sequences": eval_state["sequences"],
        }
        write_json(args.output, summary)
        print(json.dumps({"output": str(args.output), **summary["overall"]}))


if __name__ == "__main__":
    main()
