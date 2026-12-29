"""Optional gap-out extension for the two-approach simulation.

A local presence detector supplies a bit, never vehicle identities, arrival
schedules, velocities, or true queue lengths. The independent phase clock
still enforces all clearance intervals and the maximum green.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PassageSettings:
    zone_m: float = 25.
    gap_s: float = 1.

    def __post_init__(self):
        if not all(isfinite(x) and x >= 0 for x in (self.zone_m, self.gap_s)):
            raise ValueError("Expected a finite nonnegative zone and gap")


class PassageMemory:
    """Keep a green through brief gaps in a discharging stream.

    A missing local detector sample (None) immediately releases the hold.
    A zero-length zone provides a queue-only debounce control. Its only
    input is whether the measured green queue is still nonempty.
    """

    def __init__(self, settings, dt_s):
        if not isfinite(dt_s) or dt_s <= 0:
            raise ValueError("Invalid tick length")
        self.settings = settings
        self.dt_s = dt_s
        self.reset()

    def reset(self):
        self.quiet_s = 0.

    def hold(self, count, presence):
        if not isfinite(count) or count < 0:
            raise ValueError("Invalid green count")
        if self.settings.zone_m:
            if presence is None:
                self.reset()
                return False
            if type(presence) is not bool:
                raise ValueError("Expected a presence bit or missing sample")
        busy = count >= .8 or (self.settings.zone_m > 0 and presence is True)
        self.quiet_s = 0. if busy else self.quiet_s + self.dt_s
        return busy or self.quiet_s + 1e-9 < self.settings.gap_s
