"""Deterministic RTOS Scheduler (RMS/EDF + Exact RTA + Priority Inheritance) & DDS Ring-Buffer.

Implements core real-time systems theory and middleware verification for safety-critical
autonomous driving Electronic Control Units (ECUs):
  1. Exact Joseph-Pandya / Lehoczky Response-Time Analysis (RTA) fixed-point solver
     with bounded blocking terms B_i and Liu-Layland utilization bound checking.
  2. Discrete-tick (1 ms) deterministic RTOS kernel simulator supporting:
     - Fixed-Priority Rate-Monotonic Scheduling without mutex protection (`rms_no_pip`),
       authentically reproducing Mars-Pathfinder-style unbounded Priority Inversion
       when a low-priority map logger holds a shared `WorldStateMutex` needed by
       high-priority Autonomous Emergency Braking (AEB).
     - Rate-Monotonic Scheduling with Priority Inheritance Protocol (`rms_pip`;
       Sha, Rajkumar & Lehoczky, IEEE TC 1990), dynamically elevating mutex owners
       to the highest blocked waiter's priority and eliminating AEB deadline misses.
     - Earliest-Deadline-First with Priority Inheritance (`edf_pip`; optimal up to
       100% CPU utilization on uniprocessors).
  3. Zero-allocation fixed-capacity QoS Ring-Buffer Pub-Sub Middleware (`RingBufferTopic`)
     enforcing `KEEP_LAST(depth)`, `DEADLINE_MS` freshness monitoring, and
     `LIFESPAN_MS` stale-frame rejection.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class RTOSTaskSpec:
    """Periodic hard real-time ECU task specification (all times in integer ms)."""

    task_id: str
    period_ms: int
    deadline_ms: int
    wcet_ms: int
    base_priority: int  # Higher number = higher priority
    release_offset_ms: int = 0
    mutex_name: Optional[str] = None
    cs_start_exec_ms: int = 0  # Execution tick inside job when mutex is acquired
    cs_len_ms: int = 0  # Duration of critical section in ms


@dataclass
class _JobState:
    spec: RTOSTaskSpec
    job_idx: int
    release_ms: int
    abs_deadline_ms: int
    exec_done_ms: int = 0
    holds_mutex: Optional[str] = None
    blocked_on: Optional[str] = None
    finish_ms: Optional[int] = None
    missed_deadline: bool = False
    priority_inversion_ticks: int = 0


def liu_layland_bound(n_tasks: int) -> float:
    """Classical RMS sufficient utilization bound n * (2^(1/n) - 1)."""
    if n_tasks <= 0:
        return 1.0
    return float(n_tasks * (2.0 ** (1.0 / float(n_tasks)) - 1.0))


def exact_response_time_analysis(
    tasks: Sequence[RTOSTaskSpec],
    with_pip_blocking: bool = True,
) -> Dict[str, Any]:
    """Exact Joseph-Pandya Response-Time Analysis (RTA) fixed-point recurrence.

    R_i^(k+1) = C_i + B_i + sum_{j in hp(i)} ceil(R_i^(k) / T_j) * C_j
    Under PIP/PCP, B_i is the longest critical section of any lower-priority task
    sharing a resource with task i or any task of priority >= priority(i).
    """
    ordered = sorted(tasks, key=lambda t: t.base_priority, reverse=True)
    total_u = sum(t.wcet_ms / float(t.period_ms) for t in ordered)
    ll_bound = liu_layland_bound(len(ordered))

    per_task: Dict[str, Any] = {}
    all_schedulable = True

    for idx, ti in enumerate(ordered):
        hp = ordered[:idx]
        lp = ordered[idx + 1 :]
        # Resources used by task i or any higher-priority task (ceiling blocking)
        relevant_mutexes = {t.mutex_name for t in ordered[: idx + 1] if t.mutex_name and t.cs_len_ms > 0}
        b_i = 0
        if with_pip_blocking and relevant_mutexes:
            lp_cs = [t.cs_len_ms for t in lp if t.mutex_name in relevant_mutexes]
            b_i = max(lp_cs) if lp_cs else 0

        r_prev = ti.wcet_ms + b_i
        converged = False
        for _ in range(200):
            interf = sum(math.ceil(r_prev / float(tj.period_ms)) * tj.wcet_ms for tj in hp)
            r_next = ti.wcet_ms + b_i + interf
            if r_next == r_prev:
                converged = True
                break
            if r_next > ti.deadline_ms * 4:
                r_prev = r_next
                break
            r_prev = r_next

        sched = converged and (r_prev <= ti.deadline_ms)
        if not sched:
            all_schedulable = False
        per_task[ti.task_id] = {
            "period_ms": ti.period_ms,
            "deadline_ms": ti.deadline_ms,
            "wcet_ms": ti.wcet_ms,
            "blocking_bound_ms": int(b_i),
            "wcrt_ms": int(r_prev),
            "schedulable": bool(sched),
        }

    return {
        "total_utilization": round(total_u, 4),
        "liu_layland_rms_bound": round(ll_bound, 4),
        "exceeds_liu_layland_but_exact_rta_needed": bool(total_u > ll_bound),
        "all_tasks_rta_schedulable": bool(all_schedulable),
        "per_task_rta": per_task,
    }


def default_automotive_ecu_taskset() -> List[RTOSTaskSpec]:
    """5-task autonomous driving ECU stack (U = 0.87) with shared WorldStateMutex."""
    return [
        RTOSTaskSpec(
            task_id="AEB_Safety_Braking",
            period_ms=20,
            deadline_ms=20,
            wcet_ms=3,
            base_priority=5,
            release_offset_ms=3,
            mutex_name="WorldStateMutex",
            cs_start_exec_ms=1,
            cs_len_ms=1,
        ),
        RTOSTaskSpec(
            task_id="LiDAR_Camera_Fusion",
            period_ms=40,
            deadline_ms=40,
            wcet_ms=10,
            base_priority=4,
            release_offset_ms=4,
        ),
        RTOSTaskSpec(
            task_id="MPC_Trajectory_Planner",
            period_ms=50,
            deadline_ms=50,
            wcet_ms=12,
            base_priority=3,
            release_offset_ms=4,
        ),
        RTOSTaskSpec(
            task_id="V2X_BSM_Stack",
            period_ms=100,
            deadline_ms=100,
            wcet_ms=14,
            base_priority=2,
            release_offset_ms=5,
        ),
        RTOSTaskSpec(
            task_id="HDMap_Telemetry_Logger",
            period_ms=200,
            deadline_ms=200,
            wcet_ms=18,
            base_priority=1,
            release_offset_ms=0,
            mutex_name="WorldStateMutex",
            cs_start_exec_ms=1,
            cs_len_ms=6,
        ),
    ]


def simulate_rtos_schedule(
    tasks: Sequence[RTOSTaskSpec],
    policy: str = "rms_pip",
    horizon_ms: int = 600,
) -> Dict[str, Any]:
    """Deterministic 1 ms tick RTOS simulator with mutex locking & Priority Inheritance.

    Supported policies:
      - `rms_no_pip`: Fixed-priority RMS without priority inheritance (vulnerable to inversion)
      - `rms_pip`: Fixed-priority RMS with Sha-Rajkumar-Lehoczky Priority Inheritance
      - `edf_pip`: Earliest-Deadline-First with Dynamic Priority Inheritance
    """
    if policy not in ("rms_no_pip", "rms_pip", "edf_pip"):
        raise ValueError(f"Unsupported RTOS policy: {policy}")

    active_jobs: List[_JobState] = []
    completed_jobs: List[_JobState] = []
    mutex_owner: Dict[str, Optional[_JobState]] = {}
    job_counters: Dict[str, int] = {t.task_id: 0 for t in tasks}
    timeline_trace: List[Dict[str, Any]] = []

    def _effective_key(job: _JobState, owner_map: Dict[str, Optional[_JobState]]) -> Tuple[int, int]:
        """Higher tuple = higher scheduling urgency."""
        if policy == "edf_pip":
            base_key = (-job.abs_deadline_ms, job.spec.base_priority)
            if job.holds_mutex is not None:
                waiters = [w for w in active_jobs if w.blocked_on == job.holds_mutex]
                for w in waiters:
                    wk = (-w.abs_deadline_ms, w.spec.base_priority)
                    if wk > base_key:
                        base_key = wk
            return base_key

        base_p = job.spec.base_priority
        if policy == "rms_pip" and job.holds_mutex is not None:
            waiters = [w for w in active_jobs if w.blocked_on == job.holds_mutex]
            if waiters:
                base_p = max(base_p, max(w.spec.base_priority for w in waiters))
        return (base_p, -job.release_ms)

    busy_ticks = 0
    total_pi_ticks = 0

    for t in range(horizon_ms):
        # 1. Release periodic jobs
        for spec in tasks:
            if t >= spec.release_offset_ms and ((t - spec.release_offset_ms) % spec.period_ms == 0):
                j_idx = job_counters[spec.task_id]
                job_counters[spec.task_id] += 1
                active_jobs.append(
                    _JobState(
                        spec=spec,
                        job_idx=j_idx,
                        release_ms=t,
                        abs_deadline_ms=t + spec.deadline_ms,
                    )
                )

        # 2. Check mutex acquisition attempts before dispatch (resolve blocking chains)
        # Repeat until no ready job transitions to blocked
        changed = True
        while changed:
            changed = False
            ready = [j for j in active_jobs if j.blocked_on is None]
            if not ready:
                break
            chosen = max(ready, key=lambda j: _effective_key(j, mutex_owner))
            sp = chosen.spec
            if (
                sp.mutex_name is not None
                and sp.cs_len_ms > 0
                and chosen.exec_done_ms == sp.cs_start_exec_ms
                and chosen.holds_mutex is None
            ):
                cur_owner = mutex_owner.get(sp.mutex_name)
                if cur_owner is None:
                    mutex_owner[sp.mutex_name] = chosen
                    chosen.holds_mutex = sp.mutex_name
                elif cur_owner is not chosen:
                    chosen.blocked_on = sp.mutex_name
                    changed = True

        ready = [j for j in active_jobs if j.blocked_on is None]
        running: Optional[_JobState] = None
        if ready:
            running = max(ready, key=lambda j: _effective_key(j, mutex_owner))
            busy_ticks += 1

            # Detect authentic priority inversion: a blocked higher-priority task waits on a
            # mutex owner while an unrelated medium-priority task executes on CPU!
            for blocked_j in active_jobs:
                if blocked_j.blocked_on is not None:
                    owner = mutex_owner.get(blocked_j.blocked_on)
                    if (
                        owner is not None
                        and running is not owner
                        and running.spec.base_priority < blocked_j.spec.base_priority
                        and running.spec.base_priority > owner.spec.base_priority
                    ):
                        blocked_j.priority_inversion_ticks += 1
                        total_pi_ticks += 1

            running.exec_done_ms += 1

            # Check mutex release after executing critical section tick
            sp = running.spec
            if (
                running.holds_mutex is not None
                and running.exec_done_ms >= sp.cs_start_exec_ms + sp.cs_len_ms
            ):
                m_name = running.holds_mutex
                running.holds_mutex = None
                mutex_owner[m_name] = None
                # Unblock waiting jobs so highest-urgency waiter can acquire on next tick
                for w in active_jobs:
                    if w.blocked_on == m_name:
                        w.blocked_on = None

            if running.exec_done_ms >= sp.wcet_ms:
                running.finish_ms = t + 1
                running.missed_deadline = running.finish_ms > running.abs_deadline_ms
                active_jobs.remove(running)
                completed_jobs.append(running)

        if t < 60:
            timeline_trace.append(
                {
                    "t_ms": t,
                    "running": running.spec.task_id if running else "IDLE",
                    "aeb_blocked": any(
                        j.spec.task_id == "AEB_Safety_Braking" and j.blocked_on is not None
                        for j in active_jobs
                    ),
                }
            )

    # Also mark any unfinished jobs past deadline at horizon end
    for j in active_jobs:
        if horizon_ms > j.abs_deadline_ms:
            j.missed_deadline = True

    per_task_stats: Dict[str, Any] = {}
    total_jobs = 0
    total_misses = 0
    for spec in tasks:
        t_jobs = [j for j in completed_jobs if j.spec.task_id == spec.task_id]
        t_active_late = [
            j for j in active_jobs if j.spec.task_id == spec.task_id and j.missed_deadline
        ]
        r_times = [j.finish_ms - j.release_ms for j in t_jobs if j.finish_ms is not None]
        misses = sum(1 for j in t_jobs if j.missed_deadline) + len(t_active_late)
        pi_ms = sum(j.priority_inversion_ticks for j in t_jobs) + sum(
            j.priority_inversion_ticks for j in active_jobs if j.spec.task_id == spec.task_id
        )
        n_j = len(t_jobs) + len(t_active_late)
        total_jobs += n_j
        total_misses += misses
        per_task_stats[spec.task_id] = {
            "jobs_evaluated": int(n_j),
            "deadline_misses": int(misses),
            "miss_rate": round(misses / float(max(1, n_j)), 4),
            "max_response_ms": int(max(r_times)) if r_times else 0,
            "mean_response_ms": round(float(np.mean(r_times)), 2) if r_times else 0.0,
            "priority_inversion_ms": int(pi_ms),
        }

    return {
        "policy": policy,
        "horizon_ms": int(horizon_ms),
        "cpu_utilization_observed": round(busy_ticks / float(max(1, horizon_ms)), 4),
        "total_jobs_completed": int(len(completed_jobs)),
        "total_deadline_misses": int(total_misses),
        "aeb_deadline_misses": int(per_task_stats["AEB_Safety_Braking"]["deadline_misses"]),
        "aeb_max_response_ms": int(per_task_stats["AEB_Safety_Braking"]["max_response_ms"]),
        "total_priority_inversion_ms": int(total_pi_ticks),
        "per_task": per_task_stats,
        "first_60ms_trace": timeline_trace,
    }


@dataclass(frozen=True)
class TopicMessage:
    seq: int
    publish_ms: float
    payload: Dict[str, Any]


class RingBufferTopic:
    """Bounded zero-grow QoS Ring-Buffer Pub-Sub Topic (ROS2/DDS KEEP_LAST + LIFESPAN + DEADLINE)."""

    def __init__(
        self,
        name: str,
        depth: int = 8,
        deadline_ms: float = 50.0,
        lifespan_ms: float = 120.0,
    ) -> None:
        if depth <= 0:
            raise ValueError("depth must be positive")
        self.name = name
        self.depth = depth
        self.deadline_ms = deadline_ms
        self.lifespan_ms = lifespan_ms
        self._buf: Deque[TopicMessage] = deque(maxlen=depth)
        self._last_pub_ms: Optional[float] = None
        self.published_count = 0
        self.overwritten_count = 0
        self.expired_count = 0
        self.deadline_violations = 0

    def publish(self, now_ms: float, payload: Dict[str, Any]) -> TopicMessage:
        if self._last_pub_ms is not None and (now_ms - self._last_pub_ms) > self.deadline_ms:
            self.deadline_violations += 1
        self._last_pub_ms = now_ms
        if len(self._buf) == self.depth:
            self.overwritten_count += 1
        msg = TopicMessage(seq=self.published_count, publish_ms=now_ms, payload=payload)
        self._buf.append(msg)
        self.published_count += 1
        return msg

    def take_fresh(self, now_ms: float) -> Optional[TopicMessage]:
        """Pop oldest non-expired message respecting DDS LIFESPAN QoS."""
        while self._buf:
            msg = self._buf.popleft()
            if (now_ms - msg.publish_ms) > self.lifespan_ms:
                self.expired_count += 1
                continue
            return msg
        return None


def run_rtos_pip_scheduler_benchmark(horizon_ms: int = 600) -> Dict[str, Any]:
    """Run Exact RTA + Priority Inversion RTOS simulation + QoS Ring-Buffer stress test."""
    t0 = time.perf_counter()
    tasks = default_automotive_ecu_taskset()
    rta = exact_response_time_analysis(tasks, with_pip_blocking=True)

    sim_no_pip = simulate_rtos_schedule(tasks, policy="rms_no_pip", horizon_ms=horizon_ms)
    sim_pip = simulate_rtos_schedule(tasks, policy="rms_pip", horizon_ms=horizon_ms)
    sim_edf = simulate_rtos_schedule(tasks, policy="edf_pip", horizon_ms=horizon_ms)

    # Verify Exact RTA soundness: simulated max_response_ms <= theoretical wcrt_ms under RMS-PIP
    rta_sound = all(
        sim_pip["per_task"][tid]["max_response_ms"] <= rta["per_task_rta"][tid]["wcrt_ms"]
        for tid in rta["per_task_rta"]
    )

    # QoS Ring-Buffer Middleware stress audit
    topic = RingBufferTopic("v2x/perceived_objects", depth=5, deadline_ms=50.0, lifespan_ms=100.0)
    pub_times = [0.0, 40.0, 80.0, 120.0, 195.0, 220.0, 260.0, 280.0, 300.0]
    for pt in pub_times:
        topic.publish(pt, {"t": pt})
    fresh_consumed = 0
    while topic.take_fresh(now_ms=310.0) is not None:
        fresh_consumed += 1

    return {
        "exact_rta": rta,
        "rta_upper_bound_verified_empirically": bool(rta_sound),
        "schedulers": {
            "rms_no_pip": sim_no_pip,
            "rms_pip": sim_pip,
            "edf_pip": sim_edf,
        },
        "dds_ring_buffer_qos": {
            "depth": topic.depth,
            "published": topic.published_count,
            "overwritten_keep_last": topic.overwritten_count,
            "expired_lifespan": topic.expired_count,
            "deadline_violations_detected": topic.deadline_violations,
            "fresh_consumed": fresh_consumed,
        },
        "improvements": {
            "aeb_misses_eliminated_by_pip": int(
                sim_no_pip["aeb_deadline_misses"] - sim_pip["aeb_deadline_misses"]
            ),
            "aeb_max_response_reduction_ms": int(
                sim_no_pip["aeb_max_response_ms"] - sim_pip["aeb_max_response_ms"]
            ),
            "priority_inversion_eliminated_pct": round(
                100.0
                * (
                    sim_no_pip["total_priority_inversion_ms"]
                    - sim_pip["total_priority_inversion_ms"]
                )
                / max(1, sim_no_pip["total_priority_inversion_ms"]),
                2,
            ),
        },
        "runtime_ms": round(1000.0 * (time.perf_counter() - t0), 2),
    }


__all__ = [
    "RTOSTaskSpec",
    "TopicMessage",
    "RingBufferTopic",
    "liu_layland_bound",
    "exact_response_time_analysis",
    "default_automotive_ecu_taskset",
    "simulate_rtos_schedule",
    "run_rtos_pip_scheduler_benchmark",
]
