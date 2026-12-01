"""Score held-out one-step image-plane motion distributions on identical visible centers."""

import argparse
from math import log, log1p, pi
from pathlib import Path

import numpy as np

from ..datasets.common import digest_file, write_json
from ..datasets.partitions import load_policy
from .motion import MOTION_FEATURES, ProbabilityMotion, read_motion_replay


MOTION_AUDIT_PROTOCOL = "drivesense-v2-held-out-motion-audit-v1"
COVERAGE_LEVELS = (.50, .90, .95)


def _validate_scope(provenance, replay, policy_path, replay_sha):
    policy = load_policy(policy_path)
    fit = set(provenance["training_sequences"])
    calibration = set(provenance["calibration_sequences"])
    if provenance["split_policy_sha256"] != replay["split_policy_sha256"]:
        raise ValueError("Motion checkpoint and audit replay use different sequence policies")
    if not fit <= policy["train"] or not calibration <= (policy["train"] | policy["development"]):
        raise ValueError("Motion checkpoint declares fit or calibration outside the permitted roles")
    if (fit | calibration).intersection(replay["sequences"]) or replay_sha in (
        provenance["data_sha256"], provenance["calibration_data_sha256"],
    ):
        raise ValueError("Motion audit replay overlaps checkpoint fit or calibration data")


def _components(center, covariance, scale, target):
    """Compute the common scoring inputs without treating correlated rows as independent."""
    residual = target - center
    whitened = np.linalg.solve(np.linalg.cholesky(covariance), residual[..., None]).squeeze(-1)
    squared_mahalanobis = np.square(whitened).sum(axis=1)
    log_det = np.linalg.slogdet(covariance)[1]
    log_scale = np.log(scale).sum(axis=1)
    nll = log(2. * pi) + .5 * (squared_mahalanobis + log_det - 2. * log_scale)
    return (
        np.linalg.norm(residual, axis=1),
        np.linalg.norm(residual / scale, axis=1),
        squared_mahalanobis,
        nll,
        np.exp(.5 * log_det),
    )


def _summarize(parts, mask):
    error, scaled_error, distances, nll, determinant_root = (part[mask] for part in parts)
    count = len(error)
    if not count:
        return {"rows": 0, "scores": None}
    coverage = {}
    for nominal in COVERAGE_LEVELS:
        gate = -2. * log1p(-nominal)
        inside = int(np.count_nonzero(distances <= gate))
        coverage[str(nominal)] = {
            "nominal": nominal,
            "inside_rows": inside,
            "outside_rows": count - inside,
            "empirical_coverage": inside / count,
            "mean_ellipse_area_px2": float(pi * gate * determinant_root.mean()),
        }
    return {"rows": count, "scores": {
        "mean_center_error_px": float(error.mean()),
        "rmse_center_px": float(np.sqrt(np.square(error).mean())),
        "mean_center_error_box_scaled": float(scaled_error.mean()),
        "mean_box_scaled_gaussian_nll": float(nll.mean()),
        "ellipses": coverage,
    }}


def _slices(examples):
    features = np.stack([example.features for example in examples])
    age = features[:, MOTION_FEATURES.index("last_observation_age")]
    occlusion = features[:, MOTION_FEATURES.index("occlusion_proxy")]
    return {
        "all": np.ones(len(features), dtype=bool),
        "observation_age_le_0_25s": age <= .25,
        "observation_age_above_0_25s_le_0_60s": (age > .25) & (age <= .60),
        "observation_age_above_0_60s": age > .60,
        "occlusion_proxy_lt_0_50": occlusion < .50,
        "occlusion_proxy_ge_0_50": occlusion >= .50,
    }


def _score_prediction(model, examples, scale, targets):
    predictions = [model.predict(example) for example in examples]
    return _components(
        np.stack([prediction.mean for prediction in predictions]),
        np.stack([prediction.covariance for prediction in predictions]),
        scale, targets,
    )


def evaluate_motion_checkpoint(input_path: Path, policy_path: Path, checkpoint_path: Path) -> dict:
    """Compare the delivered checkpoint to the unmodified Kalman on development rows only."""
    examples, targets, replay = read_motion_replay(input_path, policy_path, role="development")
    model = ProbabilityMotion.load(checkpoint_path, expected_contract=replay["input_contract"])
    provenance = model.provenance
    replay_sha = digest_file(input_path)["sha256"]
    _validate_scope(provenance, replay, policy_path, replay_sha)

    scale = np.stack([example.scale for example in examples])
    components = {
        "kalman": _components(
            np.stack([example.center for example in examples]),
            np.stack([example.covariance for example in examples]),
            scale, targets,
        ),
        "checkpoint": _score_prediction(model, examples, scale, targets),
    }
    if provenance["calibration_sequences"]:
        uncalibrated = ProbabilityMotion(model.weights)
        components["residual_before_calibration"] = _score_prediction(uncalibrated, examples, scale, targets)
    if not all(np.isfinite(part).all() for prediction in components.values() for part in prediction):
        raise ValueError("Held-out motion replay produced non-finite diagnostic scores")

    mine_counts = replay.get("audit", {})
    return {
        "protocol": MOTION_AUDIT_PROTOCOL,
        "scope": {
            "role": "development",
            "sequences": replay["sequences"],
            "prediction": "one_step_pre_association_image_plane_center",
            "label": "retained_visible_annotated_center_with_trusted_identity",
            "retained_rows": len(examples),
            "mined_targets": mine_counts.get("motion_targets"),
            "censored_targets": mine_counts.get("motion_target_censored"),
            "observation_policy": replay.get("observation_policy"),
            "occlusion_slice_source": "causal_overlap_proxy",
        },
        "input_identity": {
            "motion_replay_sha256": replay_sha,
            "split_policy_sha256": replay["split_policy_sha256"],
            "detector_cache_sha256": replay["detection_cache_sha256"],
            "input_contract": replay["input_contract"],
        },
        "checkpoint": provenance,
        "slices": {
            label: {variant: _summarize(prediction, mask) for variant, prediction in components.items()}
            for label, mask in _slices(examples).items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Development NPZ from mine-motion")
    parser.add_argument("--policy", type=Path, required=True, help="Pinned BDD100K sequence policy")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Existing train-motion checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="A new JSON report path")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("--output must not overwrite an existing artifact")
    write_json(args.output, evaluate_motion_checkpoint(args.input, args.policy, args.checkpoint))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
