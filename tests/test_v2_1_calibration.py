"""Unit & regression tests for P0-1 weighted-BCE association probability calibration."""

from math import isclose, log
from types import SimpleNamespace
import numpy as np
import pytest

from drivesense.core import ExperimentConfig
from drivesense.datasets.common import digest_file, write_json
from drivesense.experiments import case_identity
from drivesense.learning.calibration import (
    CALIBRATION_MODES,
    CALIBRATION_PROTOCOL,
    build_prior_sidecar,
    extract_checkpoint_calibration_metadata,
    fit_affine_calibration,
    fit_temperature_scaling,
    load_calibration_sidecar,
    resolve_calibration_spec,
    safe_logit,
    safe_sigmoid,
    wrap_logit_scorer,
)
from drivesense.tracking.association import assign


def test_pos_weight_one_matches_legacy_raw():
    logits = np.array([-4.0, -1.0, 0.0, 1.5, 4.0], dtype=np.float64)
    state = {
        "calibration_metadata": {
            "positive_pairs": 500,
            "negative_pairs": 500,
            "positive_weight": 1.0,
            "training_objective": "bce_only",
            "has_auxiliary_losses": False,
        }
    }
    raw_spec = resolve_calibration_spec(mode="legacy_raw", checkpoint_state=state)
    prior_spec = resolve_calibration_spec(mode="weighted_bce_prior_correction", checkpoint_state=state)
    assert np.allclose(
        raw_spec.transform_probabilities_from_logits(logits),
        prior_spec.transform_probabilities_from_logits(logits),
    )
    assert prior_spec.exact_posterior_guarantee is True


@pytest.mark.parametrize("pos_weight", [0.068, 0.061, 0.25, 2.5])
def test_different_pos_weights_exact_inverse_transform(pos_weight):
    true_probs = np.array([0.05, 0.2, 0.5, 0.72, 0.95], dtype=np.float64)
    posterior_logits = safe_logit(true_probs)
    weighted_logits = posterior_logits + log(pos_weight)
    state = {
        "calibration_metadata": {
            "positive_pairs": 1000,
            "negative_pairs": int(round(1000 * pos_weight)),
            "positive_weight": pos_weight,
            "training_objective": "bce_only",
            "has_auxiliary_losses": False,
        }
    }
    spec = resolve_calibration_spec(mode="weighted_bce_prior_correction", checkpoint_state=state)
    recovered = spec.transform_probabilities_from_logits(weighted_logits)
    assert np.allclose(recovered, true_probs, atol=1e-6)
    assert np.all((recovered >= 0.0) & (recovered <= 1.0))


def test_extreme_logits_numerical_stability():
    extreme = np.array([-1e5, -800.0, -80.0, 0.0, 80.0, 800.0, 1e5], dtype=np.float64)
    probs = safe_sigmoid(extreme)
    assert np.isfinite(probs).all()
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    state = {"calibration_metadata": {"positive_weight": 0.061, "has_auxiliary_losses": False}}
    spec = resolve_calibration_spec(mode="weighted_bce_prior_correction", checkpoint_state=state)
    corrected = spec.transform_probabilities_from_logits(extreme)
    assert np.isfinite(corrected).all()
    assert np.all((corrected >= 0.0) & (corrected <= 1.0))


def test_missing_metadata_rejects_prior_correction_never_guesses():
    with pytest.raises(ValueError, match="weighted_bce_prior_correction"):
        resolve_calibration_spec(
            mode="weighted_bce_prior_correction",
            checkpoint_state={"name": "v2-temporal-0.061"},
        )


def test_historical_sidecar_sha_binding_and_tamper_rejection(tmp_path):
    ckpt = tmp_path / "historical_v2.pt"
    ckpt.write_bytes(b"fake-historical-checkpoint-bytes")
    sidecar_path = tmp_path / "historical_v2.cal.json"
    build_prior_sidecar(
        checkpoint_path=ckpt,
        output_path=sidecar_path,
        positive_pairs=37704,
        negative_pairs=2296,
        training_objective="weighted_bce_plus_ranking_window",
        has_auxiliary_losses=True,
    )
    loaded = load_calibration_sidecar(sidecar_path, expected_checkpoint_sha256=digest_file(ckpt)["sha256"])
    assert loaded.mode == "weighted_bce_prior_correction"
    assert isclose(loaded.positive_weight, 2296 / 37704, rel_tol=1e-9)

    spec = resolve_calibration_spec(
        mode="weighted_bce_prior_correction",
        checkpoint_state={},
        checkpoint_sha256=digest_file(ckpt)["sha256"],
        sidecar_path=sidecar_path,
    )
    assert spec.exact_posterior_guarantee is False
    assert spec.has_auxiliary_losses is True

    # Tamper checkpoint -> SHA mismatch must fail closed.
    ckpt.write_bytes(b"tampered-checkpoint-bytes")
    with pytest.raises(ValueError, match="checkpoint_sha256 mismatch"):
        resolve_calibration_spec(
            mode="weighted_bce_prior_correction",
            checkpoint_state={},
            checkpoint_sha256=digest_file(ckpt)["sha256"],
            sidecar_path=sidecar_path,
        )


def test_post_hoc_calibration_rejects_final_role_and_preserves_rank(tmp_path):
    rng = np.random.default_rng(7)
    logits = np.linspace(-3.0, 3.0, 200)
    labels = (rng.uniform(size=200) < safe_sigmoid(0.8 * logits + 0.5)).astype(np.float64)
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"ckpt")
    sha = digest_file(ckpt)["sha256"]

    with pytest.raises(ValueError, match="development"):
        fit_temperature_scaling(logits, labels, role="final", checkpoint_sha256=sha)
    with pytest.raises(ValueError, match="development"):
        fit_affine_calibration(logits, labels, role="final", checkpoint_sha256=sha)

    temp_spec = fit_temperature_scaling(logits, labels, role="development", checkpoint_sha256=sha)
    aff_spec = fit_affine_calibration(logits, labels, role="calibration", checkpoint_sha256=sha)
    assert temp_spec.temperature > 0
    assert aff_spec.scale > 0

    # Reject loading a sidecar claiming fit_role == "final"
    bad_sidecar = tmp_path / "bad.cal.json"
    write_json(bad_sidecar, {
        "protocol": CALIBRATION_PROTOCOL,
        "checkpoint_sha256": sha,
        "mode": "temperature_scaling",
        "temperature": 1.2,
        "fit_role": "final",
    })
    with pytest.raises(ValueError, match="final"):
        resolve_calibration_spec(mode="temperature_scaling", checkpoint_sha256=sha, sidecar_path=bad_sidecar)

    # Valid sidecar preserves strict rank order on monotonic logits.
    good_sidecar = tmp_path / "good.cal.json"
    write_json(good_sidecar, temp_spec.to_dict())
    spec = resolve_calibration_spec(mode="temperature_scaling", checkpoint_sha256=sha, sidecar_path=good_sidecar)
    probs = spec.transform_probabilities_from_logits(logits)
    assert np.all(np.diff(probs) >= 0)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_minimal_counterexample_biased_logit_rejects_true_match_prior_correction_rescues():
    """Demonstrate the exact mechanism found in V2 audit:

    A true match has true posterior p = 0.72 -> cost = 0.28 <= 0.65 (should be ACCEPTED).
    Trained with pos_weight = 0.061 (V2 temporal), its weighted logit is shifted by log(0.061) = -2.797,
    yielding raw sigmoid p_raw = 0.136 -> cost = 0.864 > 0.65 (FALSELY REJECTED under legacy_raw).
    Prior correction restores p_corr = 0.72 -> cost = 0.28 <= 0.65 (RESCUED).
    """
    pos_weight = 0.061
    reject_cost_limit = 0.65
    true_posterior = 0.72
    biased_logit = np.array([safe_logit(np.array([true_posterior]))[0] + log(pos_weight)], dtype=np.float64)

    state = {"calibration_metadata": {"positive_weight": pos_weight, "has_auxiliary_losses": False}}
    raw_spec = resolve_calibration_spec(mode="legacy_raw", checkpoint_state=state)
    corr_spec = resolve_calibration_spec(mode="weighted_bce_prior_correction", checkpoint_state=state)

    p_raw = float(raw_spec.transform_probabilities_from_logits(biased_logit)[0])
    p_corr = float(corr_spec.transform_probabilities_from_logits(biased_logit)[0])
    cost_raw = np.array([[1.0 - p_raw]])
    cost_corr = np.array([[1.0 - p_corr]])

    assert p_raw < 0.20
    assert assign(cost_raw, reject_cost_limit) == []  # Falsely rejected!
    assert isclose(p_corr, true_posterior, abs_tol=1e-6)
    assert assign(cost_corr, reject_cost_limit) == [(0, 0)]  # Rescued!


def test_double_calibration_guard_and_checkpoint_metadata_extraction():
    meta = extract_checkpoint_calibration_metadata({
        "retained_positive_pairs": 1000,
        "retained_negative_pairs": 68,
        "training_objective": "bce_only",
    })
    assert isclose(meta["positive_weight"], 68 / 1000, rel_tol=1e-9)
    assert meta["has_auxiliary_losses"] is False

    spec = resolve_calibration_spec(
        mode="weighted_bce_prior_correction",
        checkpoint_state={"calibration_metadata": meta},
    )
    wrapped = wrap_logit_scorer(lambda x: np.asarray(x, dtype=np.float64), spec)
    out = wrapped(np.array([0.0]))
    assert out.shape == (1,) and 0.0 <= float(out[0]) <= 1.0
    with pytest.raises(ValueError, match="already calibrated"):
        wrap_logit_scorer(wrapped, spec)


def test_case_identity_backward_compatible_with_new_default_fields(tmp_path):
    cache = tmp_path / "cache.jsonl"
    cache.write_text('{"type":"detection_cache"}\n', encoding="utf-8")
    pin = tmp_path / "cache.jsonl.pin.json"
    pin.write_text('{"sha256":"' + ("0" * 64) + '"}\n', encoding="utf-8")
    args = SimpleNamespace(cache=cache, cache_pin=pin)

    legacy_case = {
        "name": "e01-baseline",
        "cache": True,
        "config": {"detector": {}, "run_profile": "no-appearance", "tracker": {"association": "iou"}, "v2": {"temporal": "off"}},
    }
    extended_default_case = {
        "name": "e01-baseline",
        "cache": True,
        "config": {
            "detector": {},
            "run_profile": "no-appearance",
            "tracker": {"association": "iou"},
            "association_calibration": {},
            "v2": {
                "temporal": "off",
                "temporal_calibration": "legacy_raw",
                "temporal_calibration_sidecar": None,
                "crop_random_count": None,
            },
        },
    }
    cfg_legacy = ExperimentConfig(run_profile="no-appearance", tracker={"association": "iou"}, v2={"temporal": "off"})
    cfg_ext = ExperimentConfig(
        run_profile="no-appearance",
        tracker={"association": "iou"},
        association_calibration={},
        v2={
            "temporal": "off",
            "temporal_calibration": "legacy_raw",
            "temporal_calibration_sidecar": None,
            "crop_random_count": None,
        },
    )
    assert case_identity(legacy_case, cfg_legacy, args) == case_identity(extended_default_case, cfg_ext, args)
    assert set(CALIBRATION_MODES) == {
        "legacy_raw",
        "weighted_bce_prior_correction",
        "temperature_scaling",
        "affine_logit_calibration",
    }
