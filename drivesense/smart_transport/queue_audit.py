"""Offline FIFO wait accounting from post-service queue traces.

No inferred waiting time or simulated ground truth is fed back to the controller.
"""

from math import isfinite

import numpy as np


def _counts(raw):
    data = np.asarray(raw)
    if (data.ndim != 1 or data.dtype.kind not in "iuf" or not np.isfinite(data).all()
            or (data < 0).any() or (data != np.floor(data)).any()):
        raise ValueError("Expected a vector of finite nonnegative counts")
    return data.astype(np.int64)


def _fifo(arrivals, queue, phase, name, dt):
    """A departure occurs on tick i after that tick's new arrivals join."""
    arrivals, queue = _counts(arrivals), _counts(queue)
    boundary = len(arrivals)
    if not boundary or len(queue) < boundary or len(queue) != len(phase):
        raise ValueError("Queue, demand and signal lengths disagree")
    entries = np.pad(arrivals, (0, len(queue) - boundary))
    exits = entries - np.diff(queue, prepend=0)
    if (exits < 0).any() or (exits[phase != name] > 0).any():
        raise ValueError(f"Impossible {name} queue change or departure outside green")
    start = np.repeat(np.arange(boundary), arrivals)
    end = np.repeat(np.arange(len(queue)), exits)
    # Right-censor residual vehicles at the simulation boundary, never at their
    # last observation. The drained benchmark requires this count to be zero.
    end = np.pad(end, (0, int(queue[-1])), constant_values=len(queue))
    if len(start) != len(end) or (end < start).any():
        raise ValueError(f"{name} failed FIFO conservation")
    durations = end - start
    accrued = np.minimum(end, boundary) - start
    if durations.sum() != queue.sum() or accrued.sum() != queue[:boundary].sum():
        raise ValueError(f"{name} queue integral disagrees with FIFO waits")
    waits = durations * dt
    result = {
        "arrivals": len(start),
        "left_at_cut": int(queue[boundary-1]),
        "unserved": int(queue[-1]),
        "accrued_s": float(accrued.mean()*dt) if len(start) else None,
        "mean_s": float(waits.mean()) if len(start) else None,
        "p95_s": float(np.percentile(waits, 95)) if len(start) else None,
        "max_s": float(waits.max()) if len(start) else None,
        "over_60s": int((waits > 60).sum()),
    }
    return result, waits


def audit_queues(demand, result, dt_s):
    """Compare all-arrival delay with delay observed before the demand cutoff.

    Empty approaches have undefined waits. For incomplete drains, means and
    percentiles are lower bounds; inspect 'cleared' before interpreting them.
    """
    if not isfinite(dt_s) or dt_s <= 0:
        raise ValueError("Positive finite tick required")
    phase = np.asarray(result["phase_trace"])
    boundary = demand["n_steps"]
    if (phase.ndim != 1 or not np.isin(phase, ("NS", "EW", "YELLOW", "ALL_RED")).all()
            or len(phase) < boundary or not boundary):
        raise ValueError("Invalid signal trace or demand horizon")
    total = _counts(result["queue_total_trace"])
    if len(total) != len(phase):
        raise ValueError("Inconsistent queue and phase lengths")
    approaches = {}
    waits = []
    combined = np.zeros_like(total)
    for direction in ("NS", "EW"):
        key = direction.lower()
        arrivals = demand["arrivals_" + key]
        trace = result["queue_" + key + "_trace"]
        if len(arrivals) != boundary:
            raise ValueError("Inconsistent arrival length")
        approaches[direction], values = _fifo(arrivals, trace, phase, direction, dt_s)
        combined += _counts(trace)
        waits.append(values)
    if not np.array_equal(total, combined):
        raise ValueError("Approach queues do not sum to the reported queue")
    all_waits = np.concatenate(waits)
    n = len(all_waits)
    means = [a["mean_s"] for a in approaches.values() if a["mean_s"] is not None]
    events = [e["reason"] for e in result["green_ends"] if e["step"] < boundary]
    return {
        "approaches": approaches,
        "arrivals": n,
        "left_at_cut": int(total[boundary-1]),
        "cleared": bool(total[-1] == 0),
        "drain_s": float((len(phase)-boundary) * dt_s),
        "accrued_s": float(total[:boundary].sum()*dt_s/n) if n else None,
        "mean_s": float(all_waits.mean()) if n else None,
        "p95_s": float(np.percentile(all_waits, 95)) if n else None,
        "over_60_pct": float(100 * np.mean(all_waits > 60)) if n else None,
        "worst_approach_s": max(means, default=None),
        "clearance_s": float(np.isin(phase[:boundary], ("YELLOW", "ALL_RED")).sum()*dt_s),
        "pressure_ends": events.count("pressure"),
        "empty_ends": events.count("empty"),
        "limit_ends": events.count("limit"),
        "green_ends": len(events),
    }
