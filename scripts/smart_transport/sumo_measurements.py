"""Stopped-position observation adapter for the optional libsumo benchmark."""

from collections import deque
from math import isfinite

import numpy as np

from drivesense.smart_transport.cooperative_flow import CooperativeFlowTracker, Observation


def stopped_positions(sim, lane):
    """Distance to stop line, using SUMO vehicle identifiers only to query state."""
    length = sim.lane.getLength(lane)
    distances = [length - sim.vehicle.getLanePosition(vid)
                 for vid in sim.lane.getLastStepVehicleIDs(lane)
                 if sim.vehicle.getSpeed(vid) < .1]
    if not all(isfinite(x) for x in distances):
        raise ValueError("Nonfinite SUMO lane position")
    return sorted(distances)


class StoppedPositionSensor:
    """Replicate queue-sensor noise and timing on actual simulated positions."""

    def __init__(self, mode, seed, channel):
        if mode not in ("ego", "exact", "fused"):
            raise ValueError("Unknown measurement mode")
        self.mode = mode
        self.seed = seed
        self.channel = channel
        self.last = -1.
        self.frame = 0
        self.pending = deque()
        self.trackers = [CooperativeFlowTracker(max_age_s=channel.max_age_s) for _ in range(2)]

    def _sample(self, t, direction, positions):
        rng = np.random.default_rng([self.seed, self.frame, direction, 7927])
        local, remote = [], []
        for i, (x, noise) in enumerate(zip(positions, rng.random((len(positions), 6)))):
            visible, delivered, dx, dy, rx, ry = noise
            if i < self.channel.visible_slots and visible < .94:
                local.append(Observation(t, 2, x + dx - .5, dy - .5, 0., 0., .30))
            if delivered >= self.channel.loss:
                remote.append(Observation(t, 2, x + .7*(rx-.5), .7*(ry-.5), 0., 0., .21))
        rng.shuffle(remote)
        return local, remote

    def read(self, t, positions):
        if not isfinite(t) or t < 0 or t <= self.last:
            raise ValueError("Expected increasing, nonnegative simulation time")
        self.last = t
        if self.mode == "exact":
            return tuple(map(len, positions))
        batches = [self._sample(t, i, p) for i, p in enumerate(positions)]
        self.frame += 1
        if self.mode == "ego":
            return tuple(len(a) for a, _ in batches)
        self.pending.append((t, [b for _, b in batches]))
        remote = [[], []]
        while self.pending and self.pending[0][0] + self.channel.delay_s <= t + 1e-9:
            sent, batch = self.pending.popleft()
            if t - sent <= self.channel.max_age_s + 1e-9:
                remote = batch
        return tuple(len(tr.update(t, local, delivered)) for tr, (local, _), delivered
                     in zip(self.trackers, batches, remote))
