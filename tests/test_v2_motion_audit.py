import numpy as np
import pytest

from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.v2.motion import MOTION_FEATURES, MOTION_PROTOCOL, MotionExample, ProbabilityMotion, save_motion_replay
from drivesense.v2.motion_audit import MOTION_AUDIT_PROTOCOL, evaluate_motion_checkpoint, main


@pytest.fixture
def motion_artifacts(tmp_path):
    policy_path = tmp_path / "policy.json"
    input_path = tmp_path / "motion-development.npz"
    model_path = tmp_path / "motion-checkpoint.json"
    write_json(policy_path, {"version": 1, "train": ["fit", "cal"], "development": ["dev1", "dev2"], "final": ["test"]})
    contract = {"motion_road_role": "disabled", "detector": {"sha256": "a" * 64}}
    policy_sha = digest_file(policy_path)["sha256"]
    rows = []
    for sequence, age, occlusion in (("dev1", .2, .1), ("dev2", .8, .6)):
        features = np.zeros(len(MOTION_FEATURES))
        features[MOTION_FEATURES.index("last_observation_age")] = age
        features[MOTION_FEATURES.index("occlusion_proxy")] = occlusion
        example = MotionExample(features, (120., 100.), np.eye(2), (10., 16.))
        rows.append((sequence, example, (123., 100.)))
    replay = {
        "protocol": MOTION_PROTOCOL,
        "feature_order": list(MOTION_FEATURES),
        "split_policy_sha256": policy_sha,
        "input_contract": contract,
        "role": "development",
        "sequences": ["dev1", "dev2"],
        "detection_cache_sha256": "b" * 64,
        "observation_policy": "selective",
        "audit": {"motion_targets": 4, "motion_target_censored": 3},
    }
    save_motion_replay(input_path, rows, replay)
    weights = np.zeros((4, len(MOTION_FEATURES) + 1))
    weights[0, -1] = np.arctanh(.4)  # Move the bounded normalized mean three pixels right.
    ProbabilityMotion(weights, calibration_scale=1.5).save(
        model_path, contract=contract, data_sha256="c" * 64, training_sequences=("fit",),
        split_policy_sha256=policy_sha, calibration_sequences=("cal",), calibration_data_sha256="d" * 64,
    )
    return input_path, policy_path, model_path, rows, replay


def test_motion_audit_uses_identical_visible_rows_and_measures_covariance_tradeoff(motion_artifacts):
    input_path, policy_path, checkpoint_path, _, _ = motion_artifacts
    report = evaluate_motion_checkpoint(input_path, policy_path, checkpoint_path)
    assert report["protocol"] == MOTION_AUDIT_PROTOCOL
    assert report["scope"]["retained_rows"] == 2
    assert report["scope"]["mined_targets"] == 4
    assert report["scope"]["censored_targets"] == 3
    assert report["input_identity"]["motion_replay_sha256"] == digest_file(input_path)["sha256"]
    assert report["checkpoint"]["checkpoint_sha256"] == digest_file(checkpoint_path)["sha256"]
    metrics = {key: value["scores"] for key, value in report["slices"]["all"].items()}
    assert metrics["kalman"]["mean_center_error_px"] == pytest.approx(3.)
    assert metrics["kalman"]["mean_center_error_box_scaled"] == pytest.approx(.3)
    assert metrics["kalman"]["mean_box_scaled_gaussian_nll"] == pytest.approx(
        np.log(2. * np.pi) + 4.5 - np.log(160.),
    )
    assert metrics["checkpoint"]["rmse_center_px"] == pytest.approx(0.)
    baseline = metrics["kalman"]["ellipses"]["0.9"]
    calibrated = metrics["checkpoint"]["ellipses"]["0.9"]
    head = metrics["residual_before_calibration"]["ellipses"]["0.9"]
    assert baseline["outside_rows"] == 2
    assert calibrated["inside_rows"] == 2
    assert baseline["mean_ellipse_area_px2"] == pytest.approx(-2. * np.log(.1) * np.pi)
    assert calibrated["mean_ellipse_area_px2"] > head["mean_ellipse_area_px2"]
    assert report["slices"]["occlusion_proxy_ge_0_50"]["checkpoint"]["rows"] == 1
    assert report["slices"]["observation_age_above_0_60s"]["kalman"]["rows"] == 1
    assert report["slices"]["observation_age_above_0_25s_le_0_60s"]["kalman"] == {"rows": 0, "scores": None}


@pytest.mark.parametrize(("field", "value", "message"), [
    ("training_sequences", ["dev2"], "permitted roles"),
    ("calibration_sequences", ["dev1"], "overlaps"),
    ("calibration_sequences", ["test"], "permitted roles"),
    ("split_policy_sha256", "4" * 64, "different sequence policies"),
    ("contract", {"detector": {"sha256": "4" * 64}}, "operating contract mismatch"),
])
def test_motion_audit_rejects_checkpoint_scope_or_contract(motion_artifacts, field, value, message):
    input_path, policy_path, model_path, _, _ = motion_artifacts
    write_json(model_path, {**read_json(model_path), field: value})
    with pytest.raises(ValueError, match=message):
        evaluate_motion_checkpoint(input_path, policy_path, model_path)


def test_motion_audit_rejects_calibration_data_digest_collision(motion_artifacts):
    input_path, policy_path, model_path, _, _ = motion_artifacts
    write_json(model_path, {**read_json(model_path), "calibration_data_sha256": digest_file(input_path)["sha256"]})
    with pytest.raises(ValueError, match="overlaps"):
        evaluate_motion_checkpoint(input_path, policy_path, model_path)


def test_motion_audit_cli_requires_development_input_and_a_fresh_report(motion_artifacts, tmp_path):
    input_path, policy_path, model_path, rows, replay = motion_artifacts
    output_path = tmp_path / "audit.json"
    command = [
        "--input", str(input_path), "--policy", str(policy_path),
        "--checkpoint", str(model_path), "--output", str(output_path),
    ]
    assert main(command) == 0
    assert read_json(output_path)["scope"]["role"] == "development"
    with pytest.raises(SystemExit, match="2"):
        main(command)
    save_motion_replay(
        input_path, [("fit", rows[0][1], rows[0][2])], {**replay, "role": "train", "sequences": ["fit"]},
    )
    with pytest.raises(ValueError, match="partition differs"):
        evaluate_motion_checkpoint(input_path, policy_path, model_path)
