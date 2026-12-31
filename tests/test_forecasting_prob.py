"""Unit and statistical calibration tests for 3-mode IMM forecasting & conformal calibration."""

from __future__ import annotations

import numpy as np
import pytest

from drivesense.forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    benchmark_maneuver_forecasting,
    collision_probability_horizon,
    evaluate_probabilistic_forecaster,
)


def test_imm_forecast_invariants_and_non_reversing_braking():
    imm = IMMForecaster(meas_noise_std=0.20)
    dt = 0.2
    ts = np.arange(8, dtype=np.float64) * dt

    # Vehicle braking strongly from 9 m/s toward zero
    pos = np.zeros((8, 2), dtype=np.float64)
    v = 9.0
    for k in range(1, 8):
        v_next = max(0.0, v - 4.8 * dt)
        pos[k, 0] = pos[k - 1, 0] + 0.5 * (v + v_next) * dt
        v = v_next

    fc = imm.forecast(ts, pos, horizon=10, dt_s=dt)
    assert fc.horizon == 10
    assert len(fc.modes) == 3
    assert np.isclose(sum(m.probability for m in fc.modes), 1.0, atol=1e-6)
    assert all(m.probability > 0.0 for m in fc.modes)

    # Non-reversing physical braking check: x(t+h) must never move backward below last observed x
    ca_mode = next(m for m in fc.modes if m.mode == "constant_acceleration")
    assert float(np.min(ca_mode.means[:, 0])) >= pos[-1, 0] - 0.15

    # Every covariance matrix across modes and combined mixture must be symmetric positive definite
    for h in range(fc.horizon):
        c = fc.combined_covariances[h]
        assert np.allclose(c, c.T, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(c) > 0.0)


def test_imm_turns_and_collision_probability_monotonicity():
    imm = IMMForecaster(meas_noise_std=0.15)
    dt = 0.2
    ts = np.arange(8, dtype=np.float64) * dt

    # Vehicle moving along +x at 6 m/s
    veh_hist = np.column_stack((6.0 * ts, np.zeros_like(ts)))
    fc_veh = imm.forecast(ts, veh_hist, horizon=10, dt_s=dt)

    # Crossing pedestrian intersecting right at x = 14.4m around t + 1.0s
    vru_conflict = np.column_stack((np.full_like(ts, 14.4), -3.2 + 1.4 * ts))
    fc_vru_hit = imm.forecast(ts, vru_conflict, horizon=10, dt_s=dt)

    # Far pedestrian 30m away in another lane
    vru_safe = np.column_stack((np.full_like(ts, 14.4), np.full_like(ts, 30.0)))
    fc_vru_safe = imm.forecast(ts, vru_safe, horizon=10, dt_s=dt)

    risk_hit_small = collision_probability_horizon(fc_veh, fc_vru_hit, collision_radius_m=1.5)
    risk_hit_large = collision_probability_horizon(fc_veh, fc_vru_hit, collision_radius_m=3.0)
    risk_safe = collision_probability_horizon(fc_veh, fc_vru_safe, collision_radius_m=2.5)

    assert risk_safe["max_collision_probability"] < 1e-4
    assert risk_hit_small["max_collision_probability"] > 0.05
    # Monotonicity in collision disk radius
    assert risk_hit_large["max_collision_probability"] >= risk_hit_small["max_collision_probability"] - 1e-6
    assert 0.0 <= risk_hit_large["cumulative_collision_risk"] <= 1.0


def test_split_conformal_calibrator_preserves_means_and_improves_coverage():
    bench = benchmark_maneuver_forecasting(seed=19)
    cv = bench["cv_baseline"]
    raw = bench["imm_raw"]
    cal = bench["imm_conformal"]

    # Conformal scaling preserves point predictions identically
    assert cal["ADE_m"] == pytest.approx(raw["ADE_m"], abs=1e-9)
    assert cal["FDE_m"] == pytest.approx(raw["FDE_m"], abs=1e-9)
    # IMM strictly beats single-mode CV on ADE, minADE_3, NLL, and empirical coverage
    assert cal["ADE_m"] < cv["ADE_m"]
    assert cal["minADE_K_m"] < cv["minADE_K_m"]
    assert cal["gaussian_nll"] < cv["gaussian_nll"]
    assert cal["empirical_coverage"] > raw["empirical_coverage"]
    assert 0.80 <= cal["empirical_coverage"] <= 0.98


def test_braking_integrates_to_stop_even_inside_a_long_step(monkeypatch):
    imm = IMMForecaster()
    state = {
        "means": [np.array([5., 2., 1., 0., -4., 0.]) for _ in range(3)],
        "covs": [np.eye(6) for _ in range(3)],
        "mode_probs": np.ones(3) / 3,
        "turn_rate": 0.,
    }
    monkeypatch.setattr(imm, "filter_history", lambda *_: state)
    forecast = imm.forecast([], [], horizon=3, dt_s=1.)
    braking = next(m for m in forecast.modes if m.mode == "constant_acceleration")
    # v=1, a=-4, so stop at t=.25 s after moving .125 m.
    np.testing.assert_allclose(braking.means, [[5.125, 2.]] * 3)


def test_direct_scaling_matches_posthoc_calibration_even_when_modes_diverge():
    imm = IMMForecaster()
    ts = np.arange(8) * .2
    pos = np.column_stack([np.sin(ts), np.cos(ts)]) * 5
    raw = imm.forecast(ts, pos, horizon=5)
    calibrator = ConformalHorizonCalibrator()
    scales = calibrator.fit([raw] * 10, [raw.combined_means + 2.] * 10)
    expected = calibrator.apply(raw)
    actual = imm.forecast(ts, pos, horizon=5, horizon_scales=scales)
    np.testing.assert_allclose(actual.combined_covariances, expected.combined_covariances)
    for a, b in zip(actual.modes, expected.modes):
        np.testing.assert_allclose(a.covariances, b.covariances)


def test_forecast_rejects_bad_grids_and_broadcast_targets():
    imm = IMMForecaster()
    ts = [0., .1, .2]
    pos = [[0., 0.], [1., 0.], [2., 0.]]
    fc = imm.forecast(ts, pos, horizon=3)
    for bad in (np.ones((3, 1)), np.zeros((4, 2)), np.full((3, 2), np.nan)):
        with pytest.raises(ValueError):
            evaluate_probabilistic_forecaster([fc], [bad])
        with pytest.raises(ValueError):
            ConformalHorizonCalibrator().fit([fc], [bad])
    with pytest.raises(ValueError):
        collision_probability_horizon(fc, imm.forecast(ts, pos, dt_s=.1))
    for invalid in (0., -1., np.inf, np.nan):
        with pytest.raises(ValueError):
            imm.forecast(ts, pos, horizon=3, horizon_scales=[1., 1., invalid])
        with pytest.raises(ValueError):
            collision_probability_horizon(fc, fc, collision_radius_m=invalid)
        with pytest.raises(ValueError):
            evaluate_probabilistic_forecaster([fc], [np.ones((3, 2))], coverage_level=invalid)
    with pytest.raises(ValueError):
        imm.forecast([0., np.nan, .2], pos)
