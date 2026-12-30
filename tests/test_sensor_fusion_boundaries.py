"""Regression checks for sensor validation and pre-gate diagnostics."""

import math

import numpy as np
import pytest

from drivesense.tracking.ctra_ekf_tracker import (
    CTRAExtendedKalmanFilter, CTRAUnscentedKalmanFilter,
    ctra_predict_state_and_jacobian, run_ctra_ekf_sensor_fusion_benchmark,
)

FILTERS = (CTRAExtendedKalmanFilter, CTRAUnscentedKalmanFilter)


def tracker(cls):
    return cls(np.array([10., 5., 3., math.pi-.01, .1]), np.eye(5)*.01)


@pytest.mark.parametrize("cls", FILTERS)
@pytest.mark.parametrize("method,z,R", [
    ("update_lidar", [float("nan"), 3.], np.eye(2)),
    ("update_lidar", [10.], np.eye(2)),
    ("update_lidar", [10., 5.], np.array([[1., 2.], [2., 1.]])),
    ("update_lidar", [10., 5.], np.eye(1)),
    ("update_camera_yaw", float("inf"), np.eye(1)),
    ("update_radar", [1., float("nan"), 2.], np.eye(3)),
    ("update_radar", [2., 1.], np.eye(3)),
])
def test_bad_packet_is_atomic(cls, method, z, R):
    f = tracker(cls)
    before = f.x.copy(), f.P.copy()
    with pytest.raises(ValueError):
        getattr(f, method)(z, R)
    np.testing.assert_array_equal(before[0], f.x)
    np.testing.assert_array_equal(before[1], f.P)
    assert f.rejected_outliers == f.accepted_updates == 0
    assert not any(f.nis_history.values())
    assert f.update_lidar([10., 5.], np.eye(2, dtype=int))[0]


@pytest.mark.parametrize("cls", FILTERS)
def test_rejected_samples_count_in_innovation_statistics(cls):
    f = tracker(cls)
    before = f.x.copy(), f.P.copy()
    ok, nis = f.update_lidar([100., 500.], np.eye(2))
    assert not ok and nis > 10
    assert f.nis_history["lidar"] == [nis]
    np.testing.assert_array_equal(before[0], f.x)
    np.testing.assert_array_equal(before[1], f.P)
    assert f.update_camera_yaw(-math.pi+.01, np.array([[.01]]))[0]
    assert f.accepted_updates == f.rejected_outliers == 1


@pytest.mark.parametrize("cls", FILTERS)
def test_predict_does_not_move_backwards_or_inflate_at_zero(cls):
    f = tracker(cls)
    before = f.x.copy(), f.P.copy()
    with pytest.raises(ValueError):
        f.predict(-.05)
    f.predict(0)
    np.testing.assert_array_equal(before[0], f.x)
    np.testing.assert_array_equal(before[1], f.P)


@pytest.mark.parametrize("omega", [0., .000099, .0001, -.000101, .3])
def test_turn_jacobian_near_straight_motion(omega):
    x = np.array([1., 2., 22., .25, omega])
    delta = np.array([0., 0., 0., 0., 1e-6])
    def predict(state):
        return ctra_predict_state_and_jacobian(state, 1.5)
    derivative = (predict(x+delta)[0] - predict(x-delta)[0]) / 2e-6
    np.testing.assert_allclose(predict(x)[1][:, 4], derivative, atol=1e-7)


def test_benchmark_retains_all_innovations_with_outliers():
    out = run_ctra_ekf_sensor_fusion_benchmark(n_steps=40, outlier_rate=.5)
    assert len(out["series"]["gated_lidar_nis"]) == 40
    assert len(out["series"]["gated_radar_nis"]) == 20
    for key in ("ctra_ekf_chi2_gated_ours", "ctra_ukf_chi2_gated_ours"):
        row = out["methods"][key]
        assert 0 <= row["false_rejection_count"] <= 70
        assert row["lidar_nis_within_95_pct"] < 95.
