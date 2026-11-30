"""Variable-timestep constant velocity Kalman filter in image coordinates."""

from math import isfinite

import numpy as np

from .types import Box, validated_box


def _measurement(bbox: Box) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=np.float64)


def _scale(width: float, height: float) -> np.ndarray:
    return np.array([max(2.0, width), max(2.0, height)] * 2)


class MotionState:
    """State [cx, cy, width, height, vx, vy, vw, vh] with covariance."""

    def __init__(self, bbox: Box):
        observed = _measurement(validated_box(bbox))
        self.mean = np.r_[observed, np.zeros(4)]
        scale = _scale(*observed[2:4])
        self.covariance = np.diag(np.r_[np.square(scale * .05), np.square(scale * .50)])

    @property
    def bbox(self) -> Box:
        x, y, width, height = self.mean[:4]
        width, height = max(.1, width), max(.1, height)
        return (x - width / 2, y - height / 2, x + width / 2, y + height / 2)

    def translate(self, dx: float, dy: float) -> None:
        self.mean[:2] += (dx, dy)

    def predict(self, dt: float) -> None:
        if not isfinite(dt) or dt < 0:
            raise ValueError("Motion delta must be finite and nonnegative")
        transition = np.eye(8)
        transition[:4, 4:] = np.eye(4) * dt
        acceleration = np.vstack((np.eye(4) * dt**2 / 2, np.eye(4) * dt))
        variance = np.square(_scale(*self.mean[2:4]) * .75)
        self.mean = transition @ self.mean
        self.mean[2:4] = np.maximum(.1, self.mean[2:4])
        self.covariance = transition @ self.covariance @ transition.T + (acceleration * variance) @ acceleration.T

    def _measurement_noise(self) -> np.ndarray:
        return np.diag(np.square(_scale(*self.mean[2:4]) * .08))

    def distance(self, bbox: Box) -> float:
        return float(self.distances([bbox])[0])

    def distances(self, boxes) -> np.ndarray:
        rectangles = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        centers = .5 * rectangles[:, :2] + .5 * rectangles[:, 2:]
        sizes = rectangles[:, 2:] - rectangles[:, :2]
        residuals = np.column_stack((centers, sizes)) - self.mean[:4]
        projected = self.covariance[:4, :4] + self._measurement_noise()
        solved = np.linalg.solve(projected, residuals.T)
        return np.maximum(0, np.einsum("ij,ji->i", residuals, solved))

    def update(self, bbox: Box) -> None:
        noise = self._measurement_noise()
        projected = self.covariance[:4, :4] + noise
        gain = np.linalg.solve(projected, self.covariance[:, :4].T).T
        self.mean += gain @ (_measurement(bbox) - self.mean[:4])
        self.mean[2:4] = np.maximum(.1, self.mean[2:4])
        posterior = np.eye(8)
        posterior[:, :4] -= gain
        covariance = posterior @ self.covariance @ posterior.T + gain @ noise @ gain.T
        self.covariance = (covariance + covariance.T) * .5

    @property
    def uncertainty(self) -> float:
        relative_std = np.sqrt(self.covariance.diagonal()[:2]) / _scale(*self.mean[2:4])[:2]
        return float(np.clip(relative_std.mean(), 0, 1))
