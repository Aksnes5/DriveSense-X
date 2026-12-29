"""Synthetic stopped-vehicle observations for the two-phase intersection simulator."""

from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .cooperative_flow import CooperativeFlowTracker, Observation


@dataclass(frozen=True)
class QueueChannel:
    delay_s: float = .5
    loss: float = .1
    max_age_s: float = .6
    visible_slots: int = 4

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.delay_s, self.max_age_s)):
            raise ValueError("Invalid delay or packet age bound")
        if not 0 <= self.loss <= 1 or type(self.visible_slots) is not int or self.visible_slots < 0:
            raise ValueError("Invalid loss or visibility")


class IntersectionSensor:
    """Generate aligned observations, then estimate each approach independently.

    Queue slots are synthetic, 6.5 m apart. They encode no persistent vehicle
    identity. A delayed packet can describe a slot already vacated by discharge.
    """

    def __init__(self, mode, *, seed, channel=QueueChannel()):
        if mode not in ("ego", "stacked", "fused", "exact"):
            raise ValueError("Unknown intersection sensor")
        self.mode = mode
        self.seed = seed
        self.channel = channel
        self.pending = deque()
        self.trackers = [CooperativeFlowTracker(max_age_s=channel.max_age_s) for _ in range(2)]
        self.step = 0
        self.last = -1.
        self.expired_batches = 0

    def _sample(self, t, approach, size):
        # Per-tick, per-approach draws stay paired even after queues diverge.
        rng = np.random.default_rng([self.seed, self.step, approach, 7927])
        ego, roadside = [], []
        for slot, (visible, delivered, dx, dy, rx, ry) in enumerate(rng.random((size, 6))):
            x = 3 + 6.5 * slot
            if slot < self.channel.visible_slots and visible < .94:
                ego.append(Observation(t, 2, x + dx - .5, dy - .5, 0., 0., .30))
            if delivered >= self.channel.loss:
                roadside.append(Observation(t, 2, x + .7*(rx-.5), .7*(ry-.5), 0., 0., .21))
        rng.shuffle(roadside)
        return ego, roadside

    def __call__(self, t, ns, ew):
        if not isfinite(t) or t < 0 or t <= self.last:
            raise ValueError("Expected increasing, nonnegative simulation time")
        self.last = t
        if self.mode == "exact":
            return ns, ew
        samples = [self._sample(t, i, q) for i, q in enumerate((ns, ew))]
        self.step += 1
        if self.mode == "ego":
            return tuple(len(e) for e, _ in samples)

        self.pending.append((t, [r for _, r in samples]))
        remote = [[], []]
        # Use only the freshest received batch. Never replay held measurements.
        while self.pending and self.pending[0][0] + self.channel.delay_s <= t + 1e-9:
            sent, batch = self.pending.popleft()
            if t - sent > self.channel.max_age_s + 1e-9:
                self.expired_batches += 1
            else:
                remote = batch
        if self.mode == "stacked":
            return tuple(len(e) + len(r) for (e, _), r in zip(samples, remote))
        return tuple(len(tracker.update(t, e, r)) for tracker, (e, _), r
                     in zip(self.trackers, samples, remote))
