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

    fit = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                   options={"maxiter": max_iterations})
    if not fit.success or not np.isfinite(fit.fun):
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
