"""Causal, ID-free association of metric ego and roadside vehicle observations.

Inputs share a calibrated road coordinate frame and synchronized clock. One
batch per source per tick. Local or simulator object IDs are never required.
"""

from dataclasses import dataclass, replace
from math import hypot, isfinite

import numpy as np
from scipy.optimize import linear_sum_assignment

from .traffic_flow import TrajectorySample


@dataclass(frozen=True)
class Observation:
    timestamp: float
    class_id: int
    x: float
    y: float
    vx: float
    vy: float
    sigma_m: float

    def __post_init__(self):
        if self.sigma_m <= 0 or not all(map(isfinite, (
            self.timestamp, self.x, self.y, self.vx, self.vy, self.sigma_m,
        ))):
            raise ValueError("Expected finite metric observation and positive standard deviation")

    def predict(self, now):
        dt = now - self.timestamp
        if dt < 0:
            raise ValueError("Future observation")
        return replace(self, timestamp=now, x=self.x + self.vx * dt, y=self.y + self.vy * dt,
                       sigma_m=hypot(self.sigma_m, .25 * dt, .75 * dt ** 2))


def _pairs(left, right):
    """Maximize feasible pair count, then minimize normalized residuals."""
    if not left or not right:
        return []
    # Each feasible cost <= 2. One forbidden edge costs more than all feasible edges.
    penalty = 2 * min(len(left), len(right)) + 1
    costs = np.full((len(left), len(right)), float(penalty))
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if a.class_id != b.class_id:
                continue
            distance = hypot(a.x - b.x, a.y - b.y)
            speed_gap = hypot(a.vx - b.vx, a.vy - b.vy)
            gate = min(2.8, 3.5 * hypot(a.sigma_m, b.sigma_m))
            if distance <= gate and speed_gap <= 3.0:
                costs[i, j] = (distance / gate) ** 2 + (speed_gap / 3.0) ** 2
    return [(int(i), int(j)) for i, j in zip(*linear_sum_assignment(costs)) if costs[i, j] < penalty]


def _combine(a, b):
    # Fixed-weight covariance intersection for isotropic position covariances.
    wa, wb = 1 / a.sigma_m ** 2, 1 / b.sigma_m ** 2
    w = wa / (wa + wb)
    return replace(a, x=w*a.x + (1-w)*b.x, y=w*a.y + (1-w)*b.y,
                   vx=(a.vx+b.vx)/2, vy=(a.vy+b.vy)/2, sigma_m=(2/(wa+wb)) ** .5)


class CooperativeFlowTracker:
    """One-to-one cross-sensor fusion followed by one-to-one temporal assignment."""

    def __init__(self, *, max_age_s=.6, max_gap_s=.6, compensate=True):
        if not (isfinite(max_age_s) and max_age_s >= 0 and isfinite(max_gap_s) and max_gap_s > 0):
            raise ValueError("Invalid timing bounds")
        self.max_age_s = max_age_s
        self.max_gap_s = max_gap_s
        self.compensate = compensate
        self._tracks = {}
        self._next_id = 1
        self._last_tick = self._last_packet = float("-inf")
        self.merged = self.rejected = 0
        self.last_pairs = []

    def update(self, now: float, ego: list[Observation], roadside: list[Observation]):
        """Consume current ego observations and at most one delayed roadside batch."""
        if not isfinite(now) or now <= self._last_tick or any(o.timestamp != now for o in ego):
            raise ValueError("Expected increasing ticks and current ego observations")
        if len({o.timestamp for o in roadside}) > 1 or any(o.timestamp > now for o in roadside):
            raise ValueError("Expected a single nonfuture roadside timestamp")
        remote = []
        if roadside:
            sent = roadside[0].timestamp
            if sent <= self._last_packet or now - sent > self.max_age_s + 1e-9:
                self.rejected += len(roadside)
            else:
                self._last_packet = sent
                remote = [o.predict(now) if self.compensate else replace(o, timestamp=now)
                          for o in roadside]

        self.last_pairs = _pairs(ego, remote)
        self.merged += len(self.last_pairs)
        used = {j for _, j in self.last_pairs}
        observations = list(ego)
        for i, j in self.last_pairs:
            observations[i] = _combine(ego[i], remote[j])
        observations.extend(o for j, o in enumerate(remote) if j not in used)

        active = {k: v for k, v in self._tracks.items() if now - v.timestamp <= self.max_gap_s + 1e-9}
        ids = list(active)
        predicted = [v.predict(now) for v in active.values()]
        matches = {j: ids[i] for i, j in _pairs(predicted, observations)}
        samples = []
        for j, obs in enumerate(observations):
            tid = matches.get(j)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            else:
                # Filter position jitter to reduce spurious distance in queues.
                prior = active[tid].predict(now)
                obs = replace(obs, x=.65*prior.x + .35*obs.x, y=.65*prior.y + .35*obs.y)
            active[tid] = obs
            samples.append(TrajectorySample(tid, obs.class_id, now, obs.x, obs.y, hypot(obs.vx, obs.vy)))
        self._tracks = active
        self._last_tick = now
        return samples
