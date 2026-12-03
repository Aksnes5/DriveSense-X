#!/usr/bin/env python3
"""Non-destructive, multi-signal DAG Watchdog with state persistence, bounded retry, and fault isolation.

Design invariants (Phase 0A Section 15):
  - Full inspection cycle every 1800s (30 min); lightweight health check every 300s (5 min).
  - NO uniform 30-minute hard kill timeout for healthy long-running tasks.
  - Multi-signal stall diagnosis (process liveness + log/output byte/mtime activity + optional resource probe);
    never kills a live compute process solely because one log file was quiet.
  - Abnormal exit detected immediately; bounded retries with exponential backoff.
  - External blocker / single-task failure isolates ONLY downstream dependents; all independent READY
    CPU and GPU tasks continue cleanly.
  - Resumable from ``watchdog_state.json``; previously blocked tasks automatically re-enable once
    dependencies pass.
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, read_json, write_json


WATCHDOG_PROTOCOL = "drivesense-v2_1-watchdog-v1"
TERMINAL_OK = "PASSED"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_gpu_probe(gpu_index: int = 0, min_free_mib: int = 0) -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        out = subprocess.run(
            [smi, "-i", str(gpu_index), "--query-gpu=name,memory.total,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode != 0:
            return {"available": False, "reason": out.stderr.strip() or "nvidia-smi error"}
        name, total, free, util = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
        free_mib = int(free)
        return {
            "available": free_mib >= min_free_mib,
            "name": name, "total_mib": int(total), "free_mib": free_mib, "utilization_pct": int(util),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _output_activity_signature(log_path: Path, expected_outputs: list[str]) -> tuple[tuple[str, int, float], ...]:
    sig = []
    for raw in [str(log_path), *expected_outputs]:
        p = Path(raw)
        if p.exists():
            st = p.stat()
            sig.append((str(p), int(st.st_size), round(st.st_mtime, 2)))
        else:
            sig.append((str(p), -1, 0.0))
    return tuple(sig)


class WatchdogDAGRunner:
    def __init__(
        self,
        dag_path: Path,
        state_dir: Path,
        *,
        health_check_seconds: float = 300.0,
        full_inspection_seconds: float = 1800.0,
        stall_diagnosis_seconds: float = 300.0,
        max_retries: int = 2,
        backoff_seconds: float = 10.0,
        poll_sleep_seconds: float = 1.0,
        gpu_probe: Callable[[], dict[str, Any]] | None = None,
        python_executable: str = sys.executable,
    ):
        self.dag_path = Path(dag_path).resolve()
        self.dag = read_json(self.dag_path)
        self.dag_sha256 = digest_file(self.dag_path)["sha256"]
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.state_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "watchdog_state.json"
        self.health_check_seconds = float(health_check_seconds)
        self.full_inspection_seconds = float(full_inspection_seconds)
        self.stall_diagnosis_seconds = float(stall_diagnosis_seconds)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.poll_sleep_seconds = float(poll_sleep_seconds)
        self.gpu_probe = gpu_probe or default_gpu_probe
        self.python_executable = python_executable
        self.tasks = {t["id"]: t for t in self.dag.get("tasks") or []}
        self._load_or_init_state()

    def _load_or_init_state(self):
        if self.state_file.is_file():
            data = read_json(self.state_file)
            if data.get("protocol") != WATCHDOG_PROTOCOL:
                raise ValueError("Incompatible watchdog_state.json protocol")
            self.state = data
            # Ensure any newly added tasks exist in state; reset interrupted RUNNING tasks to PENDING for safe resume
            for tid, task in self.tasks.items():
                entry = self.state["tasks"].setdefault(tid, {"status": "PENDING", "attempts": 0, "history": []})
                if entry["status"] == "RUNNING":
                    entry["status"] = "PENDING"
                    entry["resume_note"] = "Recovered from interrupted RUNNING state"
                elif entry["status"] == "BLOCKED_BY_DEPENDENCY":
                    entry["status"] = "PENDING"
        else:
            self.state = {
                "protocol": WATCHDOG_PROTOCOL,
                "dag_path": str(self.dag_path),
                "dag_sha256": self.dag_sha256,
                "created_at": _utc_now(),
                "watchdog_policy": {
                    "health_check_seconds": self.health_check_seconds,
                    "full_inspection_seconds": self.full_inspection_seconds,
                    "stall_diagnosis_seconds": self.stall_diagnosis_seconds,
                    "uniform_hard_timeout_seconds": None,
                    "max_retries": self.max_retries,
                    "backoff_seconds": self.backoff_seconds,
                },
                "inspections": [],
                "tasks": {tid: {"status": "PENDING", "attempts": 0, "history": []} for tid in self.tasks},
            }
        self._save_state()

    def _save_state(self):
        self.state["updated_at"] = _utc_now()
        write_json(self.state_file, self.state)

    def _record_inspection(self, kind: str, detail: dict[str, Any]):
        self.state["inspections"].append({"at": _utc_now(), "kind": kind, **detail})
        # Keep inspection log bounded
        if len(self.state["inspections"]) > 200:
            self.state["inspections"] = self.state["inspections"][-200:]
        self._save_state()

    def _run_single_task(self, task: dict[str, Any], retry_failed: bool) -> str:
        tid = task["id"]
        rec = self.state["tasks"][tid]
        max_attempts = 1 + self.max_retries
        if retry_failed and rec["status"] in ("FAILED", "EXTERNAL_BLOCKED"):
            rec["attempts"] = 0
            rec["status"] = "PENDING"

        while rec["attempts"] < max_attempts:
            attempt = rec["attempts"] + 1
            rec["attempts"] = attempt
            log_path = self.logs_dir / f"{tid}.attempt{attempt}.log"
            cmd = [self.python_executable, *task["argv"]]
            rec["status"] = "RUNNING"
            rec["current_log"] = str(log_path)
            rec["started_at"] = _utc_now()
            self._save_state()

            start_mono = time.monotonic()
            last_activity_mono = start_mono
            last_health_mono = start_mono
            last_full_mono = start_mono
            expected_outputs = list(task.get("expected_outputs") or [])
            prev_sig = _output_activity_signature(log_path, expected_outputs)
            stall_warnings = 0

            with log_path.open("w", encoding="utf-8") as log_handle:
                proc = subprocess.Popen(
                    cmd, stdout=log_handle, stderr=subprocess.STDOUT,
                    cwd=str(Path(__file__).resolve().parents[2]),
                    env=os.environ.copy(),
                )
                rec["pid"] = proc.pid
                self._save_state()

                while proc.poll() is None:
                    time.sleep(min(self.poll_sleep_seconds, max(0.05, self.health_check_seconds)))
                    now_mono = time.monotonic()
                    cur_sig = _output_activity_signature(log_path, expected_outputs)
                    if cur_sig != prev_sig:
                        prev_sig = cur_sig
                        last_activity_mono = now_mono
                    if now_mono - last_health_mono >= self.health_check_seconds:
                        last_health_mono = now_mono
                        quiet_sec = now_mono - last_activity_mono
                        gpu_info = self.gpu_probe() if task.get("resource") == "gpu" else None
                        # Multi-signal check: only flag stall if BOTH file activity is quiet AND GPU util is 0 (for GPU tasks)
                        gpu_active = bool(gpu_info and gpu_info.get("utilization_pct", 0) > 0)
                        stalled = quiet_sec >= self.stall_diagnosis_seconds and not gpu_active
                        if stalled:
                            stall_warnings += 1
                        self._record_inspection("health_check", {
                            "task_id": tid, "pid": proc.pid, "quiet_seconds": round(quiet_sec, 1),
                            "gpu_active": gpu_active, "stall_suspected": stalled,
                            "action": "DIAGNOSTIC_WARNING_NO_BLIND_KILL" if stalled else "HEALTHY",
                        })
                    if now_mono - last_full_mono >= self.full_inspection_seconds:
                        last_full_mono = now_mono
                        self._record_inspection("full_inspection_1800s", {
                            "task_id": tid, "pid": proc.pid,
                            "elapsed_seconds": round(now_mono - start_mono, 1),
                            "stall_warnings": stall_warnings,
                        })

            rc = int(proc.returncode)
            elapsed = round(time.monotonic() - start_mono, 2)
            missing_outputs = [p for p in expected_outputs if not Path(p).exists()]
            ok = rc == 0 and not missing_outputs
            rec["history"].append({
                "attempt": attempt, "exit_code": rc, "elapsed_seconds": elapsed,
                "log": str(log_path), "missing_outputs": missing_outputs,
                "stall_warnings": stall_warnings, "finished_at": _utc_now(),
            })
            if ok:
                rec["status"] = TERMINAL_OK
                rec["finished_at"] = _utc_now()
                self._save_state()
                return TERMINAL_OK

            rec["last_error"] = f"exit_code={rc}, missing_outputs={missing_outputs}"
            if attempt < max_attempts:
                rec["status"] = "RETRY_BACKOFF"
                self._save_state()
                time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
            else:
                rec["status"] = "FAILED"
                rec["finished_at"] = _utc_now()
                self._save_state()
                return "FAILED"
        return rec["status"]

    def execute(self, *, only_stages: set[str] | None = None, retry_failed: bool = False) -> dict[str, Any]:
        selected = [
            task for task in self.dag.get("tasks") or []
            if only_stages is None or task["stage"] in only_stages
        ]
        # Clear BLOCKED_BY_DEPENDENCY / EXTERNAL_BLOCKED so recovered dependencies auto-re-enable tasks
        for task in selected:
            tid = task["id"]
            st = self.state["tasks"][tid]["status"]
            if st in ("BLOCKED_BY_DEPENDENCY", "EXTERNAL_BLOCKED") or (retry_failed and st == "FAILED"):
                self.state["tasks"][tid]["status"] = "PENDING"
                self.state["tasks"][tid]["attempts"] = 0
        self._save_state()

        progressed = True
        while progressed:
            progressed = False
            for task in selected:
                tid = task["id"]
                rec = self.state["tasks"][tid]
                if rec["status"] in (TERMINAL_OK, "FAILED", "EXTERNAL_BLOCKED", "BLOCKED_BY_DEPENDENCY"):
                    continue
                needs = task.get("needs") or []
                failed_deps = [d for d in needs if self.state["tasks"].get(d, {}).get("status") in ("FAILED", "EXTERNAL_BLOCKED", "BLOCKED_BY_DEPENDENCY")]
                if failed_deps:
                    rec["status"] = "BLOCKED_BY_DEPENDENCY"
                    rec["blocked_by"] = failed_deps
                    self._save_state()
                    continue
                unmet = [d for d in needs if self.state["tasks"].get(d, {}).get("status") != TERMINAL_OK]
                if unmet:
                    continue
                if task.get("resource") == "gpu":
                    gpu_info = self.gpu_probe()
                    if not gpu_info.get("available", False):
                        rec["status"] = "EXTERNAL_BLOCKED"
                        rec["external_blocker"] = gpu_info
                        self._save_state()
                        # Do NOT stop — independent CPU tasks in the loop still run!
                        continue
                before_status = rec["status"]
                after_status = self._run_single_task(task, retry_failed=retry_failed)
                if after_status != before_status:
                    progressed = True

        summary_counts: dict[str, int] = {}
        for task in selected:
            st = self.state["tasks"][task["id"]]["status"]
            summary_counts[st] = summary_counts.get(st, 0) + 1
        self._record_inspection("run_complete", {"counts": summary_counts})
        return {
            "protocol": WATCHDOG_PROTOCOL,
            "state_file": str(self.state_file),
            "counts": summary_counts,
            "tasks": {task["id"]: self.state["tasks"][task["id"]]["status"] for task in selected},
        }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dag", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--health-check-seconds", type=float, default=300.0)
    parser.add_argument("--full-inspection-seconds", type=float, default=1800.0)
    parser.add_argument("--stall-diagnosis-seconds", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--backoff-seconds", type=float, default=10.0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--stage", action="append", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    runner = WatchdogDAGRunner(
        args.dag, args.state_dir,
        health_check_seconds=args.health_check_seconds,
        full_inspection_seconds=args.full_inspection_seconds,
        stall_diagnosis_seconds=args.stall_diagnosis_seconds,
        max_retries=args.max_retries,
        backoff_seconds=args.backoff_seconds,
    )
    res = runner.execute(only_stages=set(args.stage) if args.stage else None, retry_failed=args.retry_failed)
    print(json.dumps(res, indent=2))
    if any(st != TERMINAL_OK for st in res["tasks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
