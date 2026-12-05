#!/usr/bin/env python3
"""Production-grade Watchdog DAG Runner with GPU ownership protection, single-lifecycle
external-blocker auto-recovery, multi-signal stall teardown, content-addressed receipts,
and single-instance PID+start-time locking (Phase 0A Sections 1, 2, 3, 4, 5, 12).
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.phase0b.acceptance import (
    BLOCKED_EXTERNAL,
    ENGINEERING_VALIDATED,
    INCONCLUSIVE,
    INVALIDATED,
    SCIENTIFIC_FAIL,
    SCIENTIFIC_PASS,
    validate_task_acceptance,
)


WATCHDOG_PROTOCOL = "drivesense-v2_1-watchdog-v2"
TERMINAL_ENGINEERING_OK = frozenset({"PASSED", SCIENTIFIC_PASS, SCIENTIFIC_FAIL, INCONCLUSIVE})
DISPLAY_PROCESS_NAMES = frozenset({"xorg", "xwayland", "gnome-shell", "kwin", "dwm.exe", "csrss.exe", "explorer.exe"})
REPO_ROOT = Path(__file__).resolve().parents[2]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Section 5: Process liveness, start-time & process-tree helpers (Windows/Linux)
# ---------------------------------------------------------------------------


def get_process_identity(pid: int) -> dict[str, Any]:
    """Return {alive, pid, start_time, cpu_seconds, io_bytes, children} without external deps."""
    if not isinstance(pid, int) or pid <= 0:
        return {"alive": False, "pid": pid, "start_time": None, "cpu_seconds": 0.0, "io_bytes": 0, "children": []}
    if platform.system() == "Linux":
        stat_file = Path(f"/proc/{pid}/stat")
        if not stat_file.is_file():
            return {"alive": False, "pid": pid, "start_time": None, "cpu_seconds": 0.0, "io_bytes": 0, "children": []}
        try:
            parts = stat_file.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
            ticks = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
            cpu_sec = (int(parts[11]) + int(parts[12])) / float(ticks)
            start_ticks = parts[19]
            io_bytes = 0
            io_file = Path(f"/proc/{pid}/io")
            if io_file.is_file():
                for line in io_file.read_text(encoding="utf-8").splitlines():
                    if line.startswith(("read_bytes:", "write_bytes:")):
                        io_bytes += int(line.split(":")[1].strip())
            children = []
            children_file = Path(f"/proc/{pid}/task/{pid}/children")
            if children_file.is_file():
                children = [int(x) for x in children_file.read_text(encoding="utf-8").split() if x.isdigit()]
            return {"alive": True, "pid": pid, "start_time": f"linux:{start_ticks}",
                    "cpu_seconds": float(cpu_sec), "io_bytes": int(io_bytes), "children": children}
        except OSError:
            return {"alive": False, "pid": pid, "start_time": None, "cpu_seconds": 0.0, "io_bytes": 0, "children": []}

    # Windows native kernel32 query (zero third-party deps, fast & exact!)
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259

    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64), ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64), ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64), ("OtherTransferCount", ctypes.c_uint64),
        ]

    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return {"alive": False, "pid": pid, "start_time": None, "cpu_seconds": 0.0, "io_bytes": 0, "children": []}
    try:
        exit_code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) or exit_code.value != STILL_ACTIVE:
            return {"alive": False, "pid": pid, "start_time": None, "cpu_seconds": 0.0, "io_bytes": 0, "children": []}
        c_t, e_t, k_t, u_t = FILETIME(), FILETIME(), FILETIME(), FILETIME()
        start_str = None
        cpu_sec = 0.0
        if k32.GetProcessTimes(handle, ctypes.byref(c_t), ctypes.byref(e_t), ctypes.byref(k_t), ctypes.byref(u_t)):
            c64 = (c_t.dwHighDateTime << 32) | c_t.dwLowDateTime
            k64 = (k_t.dwHighDateTime << 32) | k_t.dwLowDateTime
            u64 = (u_t.dwHighDateTime << 32) | u_t.dwLowDateTime
            start_str = f"win:{c64}"
            cpu_sec = (k64 + u64) * 1e-7
        io_c = IO_COUNTERS()
        io_bytes = 0
        if k32.GetProcessIoCounters(handle, ctypes.byref(io_c)):
            io_bytes = int(io_c.ReadTransferCount + io_c.WriteTransferCount)
        return {"alive": True, "pid": pid, "start_time": start_str,
                "cpu_seconds": float(cpu_sec), "io_bytes": io_bytes, "children": []}
    finally:
        k32.CloseHandle(handle)


def is_same_live_process(pid: int | None, expected_start_time: str | None,
                         inspector: Callable[[int], dict[str, Any]] = get_process_identity) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    info = inspector(pid)
    if not info.get("alive"):
        return False
    if expected_start_time is not None and info.get("start_time") is not None:
        return info["start_time"] == expected_start_time
    return True


def kill_own_process_tree(pid: int) -> None:
    """Safely terminate ONLY our own stalled child process tree (never foreign processes)."""
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False, timeout=15)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(0.5)
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Section 1: GPU Ownership & Resource Protection
# ---------------------------------------------------------------------------


def _process_cmdline(pid: int) -> str:
    if platform.system() == "Linux":
        p = Path(f"/proc/{pid}/cmdline")
        if p.is_file():
            try:
                return p.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
            except OSError:
                return ""
    return ""


def classify_gpu_process(proc: dict[str, Any], *, own_pids: set[int]) -> str:
    """Classify a GPU compute process into OWN_PROJECT, DISPLAY_PROCESS, OTHER_RESEARCH_PROJECT, or UNKNOWN_CONSERVATIVE."""
    pid = int(proc.get("pid", -1))
    name = str(proc.get("process_name") or "").strip().lower()
    cmdline = str(proc.get("cmdline") or _process_cmdline(pid)).strip().lower()
    if pid in own_pids:
        return "OWN_PROJECT"
    if Path(name).name in DISPLAY_PROCESS_NAMES:
        return "DISPLAY_PROCESS"
    if "drivesense" in cmdline or "phase0b" in cmdline:
        return "OWN_CONCURRENT_EXECUTOR"
    if any(tok in cmdline or tok in name for tok in ("videollama", "python", "torch", "vllm", "train", "infer", "llama")):
        return "OTHER_RESEARCH_PROJECT"
    if not name and not cmdline:
        return "UNKNOWN_CONSERVATIVE"
    return "UNKNOWN_CONSERVATIVE"


def validate_device_gpu_consistency(device: str, gpu_index: int) -> tuple[bool, str | None]:
    dev = str(device).strip().lower()
    if dev == "cpu":
        return True, None
    if dev == "cuda":
        return (gpu_index == 0), (None if gpu_index == 0 else f"device='cuda' implies index 0, got gpu_index={gpu_index}")
    if dev.startswith("cuda:"):
        idx_str = dev.split(":", 1)[1]
        if idx_str.isdigit() and int(idx_str) == int(gpu_index):
            return True, None
        return False, f"device={device!r} inconsistent with gpu_index={gpu_index}"
    return False, f"Unsupported GPU device specifier: {device!r}"


def evaluate_gpu_guard(
    gpu_snapshot: dict[str, Any],
    *,
    min_free_mib: int = 4096,
    require_exclusive: bool = True,
    device: str = "cuda:0",
    gpu_index: int = 0,
    own_pids: set[int] | None = None,
) -> dict[str, Any]:
    """Apply conservative GPU admission policy on a snapshot (usable both live and in unit tests)."""
    ok_dev, dev_err = validate_device_gpu_consistency(device, gpu_index)
    if not ok_dev:
        return {"available": False, "permanent": True, "reason": f"GPU_DEVICE_MISMATCH: {dev_err}"}
    if gpu_snapshot.get("query_error"):
        return {"available": False, "permanent": False, "reason": f"GPU_QUERY_ERROR: {gpu_snapshot['query_error']}"}
    if not gpu_snapshot.get("present", True):
        return {"available": False, "permanent": False, "reason": "GPU_NOT_DETECTED"}

    free_mib = int(gpu_snapshot.get("free_mib", 0))
    total_mib = int(gpu_snapshot.get("total_mib", 0))
    util_pct = int(gpu_snapshot.get("utilization_pct", 0))
    own = set(own_pids or ())
    classified = []
    blocking_foreign = []
    blocking_concurrent = []
    for proc in gpu_snapshot.get("processes") or []:
        role = classify_gpu_process(proc, own_pids=own)
        used = int(proc.get("used_mib", 0))
        entry = {"pid": int(proc.get("pid", -1)), "used_mib": used, "process_name": proc.get("process_name"), "role": role}
        classified.append(entry)
        if role == "OWN_CONCURRENT_EXECUTOR":
            blocking_concurrent.append(entry)
        elif role in ("OTHER_RESEARCH_PROJECT", "UNKNOWN_CONSERVATIVE"):
            # Even if utilization is 0%, holding VRAM or being an active compute app blocks admission!
            blocking_foreign.append(entry)

    if blocking_concurrent:
        return {
            "available": False, "permanent": False,
            "reason": "OWN_CONCURRENT_EXECUTOR_DETECTED",
            "free_mib": free_mib, "total_mib": total_mib, "utilization_pct": util_pct, "processes": classified,
        }
    if require_exclusive and blocking_foreign:
        return {
            "available": False, "permanent": False,
            "reason": f"GPU_OCCUPIED_BY_FOREIGN_PROCESSES ({len(blocking_foreign)} process(es), util={util_pct}%)",
            "free_mib": free_mib, "total_mib": total_mib, "utilization_pct": util_pct, "processes": classified,
        }
    if free_mib < int(min_free_mib):
        return {
            "available": False, "permanent": False,
            "reason": f"INSUFFICIENT_GPU_MEMORY: free={free_mib}MiB < required={min_free_mib}MiB",
            "free_mib": free_mib, "total_mib": total_mib, "utilization_pct": util_pct, "processes": classified,
        }
    return {
        "available": True, "permanent": False, "reason": "GPU_READY",
        "free_mib": free_mib, "total_mib": total_mib, "utilization_pct": util_pct, "processes": classified,
    }


def query_nvidia_smi_snapshot(gpu_index: int = 0) -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": False, "query_error": "nvidia-smi not found"}
    try:
        gpu_out = subprocess.run(
            [smi, "-i", str(gpu_index), "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if gpu_out.returncode != 0 or not gpu_out.stdout.strip():
            return {"present": False, "query_error": gpu_out.stderr.strip() or "nvidia-smi gpu query failed"}
        idx, uuid, name, total, free, util = [p.strip() for p in gpu_out.stdout.strip().splitlines()[0].split(",")]
        proc_out = subprocess.run(
            [smi, "-i", str(gpu_index), "--query-compute-apps=pid,used_memory,process_name",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if proc_out.returncode != 0:
            return {"present": True, "query_error": proc_out.stderr.strip() or "nvidia-smi process query failed"}
        processes = []
        for line in proc_out.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0].isdigit():
                processes.append({"pid": int(parts[0]), "used_mib": int(parts[1]) if parts[1].isdigit() else 0, "process_name": parts[2]})
        return {
            "present": True, "index": int(idx), "uuid": uuid, "name": name,
            "total_mib": int(total), "free_mib": int(free), "utilization_pct": int(util), "processes": processes,
        }
    except Exception as exc:
        return {"present": False, "query_error": str(exc)}


# ---------------------------------------------------------------------------
# Section 4: Scientific Run Identity & Task Fingerprinting
# ---------------------------------------------------------------------------


def compute_code_sha256(repo_root: Path = REPO_ROOT) -> str:
    h = sha256()
    for folder in ("drivesense", "scripts/phase0b"):
        base = repo_root / folder
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            h.update(f"{p.relative_to(repo_root).as_posix()}:{digest_file(p)['sha256']}\n".encode())
    return h.hexdigest()


def compute_task_input_digests(task: dict[str, Any]) -> dict[str, str | None]:
    digests: dict[str, str | None] = {}
    for raw in sorted(set(task.get("input_files") or [])):
        p = Path(raw)
        digests[raw] = digest_file(p)["sha256"] if p.is_file() else None
    return digests


def compute_task_fingerprint(
    task: dict[str, Any],
    *,
    code_sha256: str,
    upstream_fps: dict[str, str],
    receipts_dir: Path | None = None,
) -> str:
    all_term_receipts: dict[str, str | None] = {}
    for dep in sorted(task.get("all_terminal_needs") or []):
        rpath = (receipts_dir / f"{dep}.receipt.json") if receipts_dir is not None else None
        all_term_receipts[dep] = digest_file(rpath)["sha256"] if (rpath is not None and rpath.is_file()) else None
    payload = {
        "id": task["id"],
        "argv": task["argv"],
        "code_sha256": code_sha256,
        "input_digests": compute_task_input_digests(task),
        "upstream": {dep: upstream_fps.get(dep) for dep in sorted(task.get("needs") or [])},
        "all_terminal_upstream_fps": {dep: upstream_fps.get(dep) for dep in sorted(task.get("all_terminal_needs") or [])},
        "all_terminal_upstream_receipts": all_term_receipts,
        "acceptance_spec": task.get("acceptance_spec") or {},
    }
    if task.get("reuse_binding"):
        payload["reuse_binding"] = task["reuse_binding"]
    if task.get("v24_binding"):
        payload["v24_binding"] = task["v24_binding"]
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_task_receipt(task, receipt, fingerprint, code_sha256):
    """Check a receipt against the current DAG task, inputs and all declared outputs."""
    if (receipt.get("protocol") != "drivesense-v2_1-task-receipt-v1"
            or receipt.get("task_id") != task["id"] or receipt.get("argv") != task["argv"]
            or receipt.get("exit_code") != 0):
        return False, "receipt_task_or_command_mismatch"
    if receipt.get("task_fingerprint") != fingerprint:
        return False, "task_fingerprint_changed_on_resume"
    if receipt.get("code_sha256") != code_sha256:
        return False, "code_sha256_changed_on_resume"
    if receipt.get("input_digests") != compute_task_input_digests(task):
        return False, "task_inputs_changed_on_resume"
    if not (receipt.get("acceptance_verdict") or {}).get("engineering_ok"):
        return False, "prior_acceptance_not_engineering_ok"
    outputs = receipt.get("output_digests") or {}
    for expected in task.get("expected_outputs") or []:
        if expected not in outputs:
            return False, f"expected_output_not_in_receipt:{expected}"
    for output, expected_sha in outputs.items():
        path = Path(output)
        if not path.is_file():
            return False, f"output_deleted:{output}"
        if digest_file(path)["sha256"] != expected_sha:
            return False, f"output_tampered:{output}"
    return True, "verified"


def _output_activity_signature(log_path: Path, expected_outputs: list[str], heartbeat_path: Path) -> tuple[tuple[str, int, float], ...]:
    sig = []
    for raw in [str(log_path), str(heartbeat_path), *expected_outputs]:
        p = Path(raw)
        if p.exists():
            st = p.stat()
            sig.append((str(p), int(st.st_size), round(st.st_mtime, 2)))
        else:
            sig.append((str(p), -1, 0.0))
    return tuple(sig)


# ---------------------------------------------------------------------------
# Section 5: Atomic Exclusive Output-Directory Single-Instance Lock
# ---------------------------------------------------------------------------


class SingleInstanceLock:
    def __init__(self, state_dir: Path, *, inspector: Callable[[int], dict[str, Any]] = get_process_identity):
        self.lock_path = Path(state_dir).resolve() / ".phase0b.lock.json"
        self.inspector = inspector
        self._acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        my_info = self.inspector(os.getpid())
        payload = json.dumps({
            "pid": os.getpid(),
            "start_time": my_info.get("start_time"),
            "hostname": platform.node(),
            "started_at": _utc_now(),
        }, indent=2) + "\n"
        for _ in range(2):
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, payload.encode("utf-8"))
                finally:
                    os.close(fd)
                self._acquired = True
                return
            except FileExistsError:
                try:
                    existing = read_json(self.lock_path)
                except Exception:
                    existing = {}
                if is_same_live_process(existing.get("pid"), existing.get("start_time"), self.inspector):
                    raise RuntimeError(
                        f"DUPLICATE_INSTANCE_RUNNING: lock {self.lock_path} held by live PID={existing.get('pid')} "
                        f"(start_time={existing.get('start_time')})"
                    )
                # Stale lock from dead process -> safely remove and retry atomic create once
                try:
                    self.lock_path.unlink()
                except FileNotFoundError:
                    pass
        raise RuntimeError(f"Failed to acquire exclusive lock at {self.lock_path}")

    def release(self) -> None:
        if self._acquired:
            try:
                self.lock_path.unlink()
            except FileNotFoundError:
                pass
            self._acquired = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


# ---------------------------------------------------------------------------
# Deterministic System Resource & Failure Diagnostics (Zero AI Agent Tokens)
# ---------------------------------------------------------------------------


def get_system_resources(path: Path) -> dict[str, Any]:
    """Read-only stdlib disk and RAM snapshot (Linux /proc/meminfo or Windows GlobalMemoryStatusEx)."""
    target = path if path.exists() else path.parent
    disk = {}
    try:
        u = shutil.disk_usage(target)
        disk = {"path": str(target.resolve()), "total_gb": round(u.total / (1024 ** 3), 2), "free_gb": round(u.free / (1024 ** 3), 2)}
    except OSError:
        disk = {"path": str(target), "total_gb": None, "free_gb": None}

    ram: dict[str, float | None] = {"total_gb": None, "available_gb": None}
    if platform.system() == "Linux":
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    parts = v.strip().split()
                    if parts and parts[0].isdigit():
                        info[k] = int(parts[0])
            if "MemTotal" in info:
                ram["total_gb"] = round(info["MemTotal"] / (1024 ** 2), 2)
            if "MemAvailable" in info:
                ram["available_gb"] = round(info["MemAvailable"] / (1024 ** 2), 2)
        except OSError:
            pass
    elif platform.system() == "Windows":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatusEx(dwLength=ctypes.sizeof(_MemStatusEx))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                ram["total_gb"] = round(ms.ullTotalPhys / (1024 ** 3), 2)
                ram["available_gb"] = round(ms.ullAvailPhys / (1024 ** 3), 2)
        except Exception:
            pass
    return {"disk": disk, "ram": ram}


def classify_failure(log_text: str, exit_code: int, verdict: dict[str, Any]) -> tuple[str, bool, str]:
    """Deterministically classify task failure without calling any LLM.

    Returns ``(failure_category, local_source_fix_required, deterministic_recommendation)``.
    """
    combined = f"{log_text}\n{' '.join(verdict.get('reasons') or [])}"
    low = combined.lower()
    eng = str(verdict.get("engineering_status") or "")
    sci = str(verdict.get("scientific_status") or "")

    if sci == SCIENTIFIC_FAIL and verdict.get("engineering_ok"):
        return "SCIENTIFIC_GATE_FAIL", False, "Valid scientific negative outcome; review E08 adjudication on Windows laptop."
    if "cuda out of memory" in low or "out of memory" in low and "cuda" in low:
        return "CUDA_OOM", False, "Check competing GPU VRAM usage via nvidia-smi; wait for GPU free memory >= min_free_mib and resume with --retry-failed."
    if "external_gpu_occupied" in low or "timing_contaminated_by_external_gpu_load" in low:
        return "EXTERNAL_GPU_OCCUPIED", False, "External GPU workload active; Watchdog waits unattended and auto-resumes when GPU is free."
    if "asset_sha_mismatch" in low or "sha256" in low and "mismatch" in low:
        return "ASSET_SHA_MISMATCH", False, "Verify server file against configs/phase0b/historical_asset_digests.json; supply correct path via --overrides."
    if "asset_missing" in low or "insufficient_verified_det_dev_coverage" in low:
        return "ASSET_MISSING", False, "Provide missing asset or verified --overrides map; independent stages remain unblocked."
    if "modulenotfounderror" in low or "importerror" in low or "no module named" in low:
        return "MISSING_DEPENDENCY", False, "Verify server .venv activation and pinned dependencies via scripts/phase0b/server_preflight.sh."
    if "filenotfounderror" in low or "notadirectoryerror" in low or "no such file or directory" in low:
        return "PATH_ERROR", False, "Check --asset-root and --overrides paths in resolved_assets.json."
    if any(k in low for k in ("urlerror", "connectionreseterror", "temporary failure in name resolution", "remote disconnected", "connection refused")):
        return "TRANSIENT_NETWORK", False, "Transient network error; re-run with --retry-failed."
    if any(k in low for k in ("trackeval", "stale or missing mot summary schema", "insufficient_trackeval_internal_stats")):
        return "EVALUATOR_ERROR", True, "Pull failure_diagnostics/*.failure.json to Windows laptop for evaluator diagnosis."
    if any(tok in combined for tok in ("TypeError:", "AttributeError:", "KeyError:", "NameError:", "SyntaxError:", "IndexError:", "ZeroDivisionError:", "AssertionError:")):
        return "LOCAL_SOURCE_FIX_REQUIRED", True, "Source defect detected; pull failure_diagnostics/*.failure.json to Windows laptop, patch locally, push, then resume."
    if eng == "STALL_TERMINATED" or exit_code < 0:
        return "ABNORMAL_PROCESS_EXIT", False, "Process terminated abnormally or stalled; inspect stall_diagnostics/ and task log before resuming with --retry-failed."
    return "UNKNOWN_ERROR", True, "Inspect failure_diagnostics/*.failure.json and log tail on Windows laptop before resuming."


def _git_head_sha(repo_root: Path = REPO_ROOT) -> str | None:
    try:
        cp = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return cp.stdout.strip() if cp.returncode == 0 else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Core Watchdog DAG Runner (Sections 1, 2, 3, 4, 5, 12)
# ---------------------------------------------------------------------------


class WatchdogDAGRunner:
    def __init__(
        self,
        dag_path: Path,
        state_dir: Path,
        *,
        run_identity: dict[str, str | None] | None = None,
        health_check_seconds: float = 300.0,
        full_inspection_seconds: float = 1800.0,
        external_recheck_seconds: float = 1800.0,
        stall_diagnosis_seconds: float = 300.0,
        stall_confirm_checks: int = 2,
        max_retries: int = 2,
        backoff_seconds: float = 10.0,
        poll_sleep_seconds: float = 1.0,
        max_external_wait_cycles: int | None = None,
        gpu_index: int = 0,
        device: str = "cuda:0",
        default_min_free_mib: int = 4096,
        gpu_snapshot_fn: Callable[[int], dict[str, Any]] | None = None,
        process_inspector: Callable[[int], dict[str, Any]] | None = None,
        python_executable: str = sys.executable,
    ):
        self.dag_path = Path(dag_path).resolve()
        self.dag = read_json(self.dag_path)
        self.dag_sha256 = digest_file(self.dag_path)["sha256"]
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = self.state_dir / "logs"
        self.receipts_dir = self.state_dir / "receipts"
        self.stall_dir = self.state_dir / "stall_diagnostics"
        self.failure_dir = self.state_dir / "failure_diagnostics"
        for d in (self.logs_dir, self.receipts_dir, self.stall_dir, self.failure_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.state_file = self.state_dir / "watchdog_state.json"

        self.health_check_seconds = float(health_check_seconds)
        self.full_inspection_seconds = float(full_inspection_seconds)
        self.external_recheck_seconds = float(external_recheck_seconds)
        self.stall_diagnosis_seconds = float(stall_diagnosis_seconds)
        self.stall_confirm_checks = max(1, int(stall_confirm_checks))
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.poll_sleep_seconds = float(poll_sleep_seconds)
        self.max_external_wait_cycles = max_external_wait_cycles
        self.gpu_index = int(gpu_index)
        self.device = str(device)
        self.default_min_free_mib = int(default_min_free_mib)
        self.gpu_snapshot_fn = gpu_snapshot_fn or query_nvidia_smi_snapshot
        self.process_inspector = process_inspector or get_process_identity
        self.python_executable = python_executable

        self.code_sha256 = (run_identity or {}).get("code_sha256") or compute_code_sha256()
        self.run_identity = {
            "code_sha256": self.code_sha256,
            "dag_sha256": self.dag_sha256,
            **(run_identity or {}),
        }
        self.tasks = {t["id"]: t for t in self.dag.get("tasks") or []}
        self.fingerprints: dict[str, str] = {}
        self._refresh_fingerprints()

    def _refresh_fingerprints(self) -> None:
        self.fingerprints = {}
        for task in self.dag.get("tasks") or []:
            self.fingerprints[task["id"]] = compute_task_fingerprint(
                task, code_sha256=self.code_sha256, upstream_fps=self.fingerprints, receipts_dir=self.receipts_dir,
            )

    def _receipt_path(self, tid: str) -> Path:
        return self.receipts_dir / f"{tid}.receipt.json"

    def _verify_cached_receipt(self, tid: str) -> tuple[bool, str]:
        """Verify atomic receipt matches current fingerprint AND every output digest on disk matches."""
        rpath = self._receipt_path(tid)
        if not rpath.is_file():
            return False, "missing_atomic_receipt"
        try:
            receipt = read_json(rpath)
        except Exception:
            return False, "corrupt_atomic_receipt"
        return verify_task_receipt(self.tasks[tid], receipt, self.fingerprints[tid], self.code_sha256)

    def _load_or_init_state(self) -> None:
        if self.state_file.is_file():
            data = read_json(self.state_file)
            if data.get("protocol") != WATCHDOG_PROTOCOL:
                raise ValueError("Incompatible watchdog_state.json protocol; use a fresh output directory")
            self.state = data
            self.state["run_identity_current"] = self.run_identity
            self.state["resumed_at"] = _utc_now()
        else:
            self.state = {
                "protocol": WATCHDOG_PROTOCOL,
                "dag_path": str(self.dag_path),
                "run_identity": self.run_identity,
                "run_identity_current": self.run_identity,
                "created_at": _utc_now(),
                "watchdog_policy": {
                    "health_check_seconds": self.health_check_seconds,
                    "full_inspection_seconds": self.full_inspection_seconds,
                    "external_recheck_seconds": self.external_recheck_seconds,
                    "stall_diagnosis_seconds": self.stall_diagnosis_seconds,
                    "stall_confirm_checks": self.stall_confirm_checks,
                    "uniform_hard_timeout_seconds": None,
                    "max_retries": self.max_retries,
                    "backoff_seconds": self.backoff_seconds,
                },
                "inspections": [],
                "tasks": {},
            }

        # Reconcile every task in the current DAG against receipts and live PIDs (Sections 4 & 5)
        invalidated_set: set[str] = set()
        for task in self.dag.get("tasks") or []:
            tid = task["id"]
            rec = self.state["tasks"].setdefault(tid, {"status": "PENDING", "attempts": 0, "history": []})

            # Permanent asset blocker encoded directly in DAG task definition
            if task.get("permanent_block_reason"):
                rec["status"] = "PERMANENT_BLOCKED"
                rec["permanent_block_reason"] = task["permanent_block_reason"]
                continue

            # Section 5: Check if a previously RUNNING task's OS process is STILL alive!
            if rec["status"] == "RUNNING":
                if is_same_live_process(rec.get("pid"), rec.get("process_start_time"), self.process_inspector):
                    raise RuntimeError(
                        f"ORPHAN_TASK_STILL_RUNNING: task {tid} (PID={rec.get('pid')}) is still alive; "
                        "refusing to spawn a duplicate copy."
                    )
                rec["status"] = "PENDING"
                rec["resume_note"] = "Prior RUNNING process no longer alive; queued for new attempt without overwriting logs"

            # Section 4: Content-addressed invalidation cascade (including all_terminal_needs!)
            upstream_invalid = any(
                dep in invalidated_set
                for dep in (*(task.get("needs") or []), *(task.get("all_terminal_needs") or []))
            )
            if rec["status"] in TERMINAL_ENGINEERING_OK:
                ok_receipt, reason = self._verify_cached_receipt(tid)
                if upstream_invalid or not ok_receipt:
                    rec["status"] = INVALIDATED
                    rec["invalidation_reason"] = "upstream_invalidated" if upstream_invalid else reason
                    rec["attempts"] = 0
                    invalidated_set.add(tid)
            elif rec["status"] in ("BLOCKED_BY_DEPENDENCY", "EXTERNAL_BLOCKED_TRANSIENT", "EXTERNAL_BLOCKED", INVALIDATED):
                rec["status"] = "PENDING"
        self._save_state()

    def _save_state(self) -> None:
        self.state["updated_at"] = _utc_now()
        write_json(self.state_file, self.state)

    def _record_inspection(self, kind: str, detail: dict[str, Any]) -> None:
        self.state["inspections"].append({"at": _utc_now(), "kind": kind, **detail})
        if len(self.state["inspections"]) > 300:
            self.state["inspections"] = self.state["inspections"][-300:]
        self._save_state()

    def _build_full_inspection_snapshot(self, current_tid: str | None, pid: int | None, elapsed_seconds: float | None) -> dict[str, Any]:
        """Rich 1800s inspection snapshot covering tasks, GPU, RAM, disk, and handoff state (zero AI tokens)."""
        counts: dict[str, int] = {}
        ready_independent: list[str] = []
        for tid, rec in self.state.get("tasks", {}).items():
            st = str(rec.get("status", "UNKNOWN"))
            counts[st] = counts.get(st, 0) + 1
            if st == "PENDING":
                needs = self.tasks.get(tid, {}).get("needs") or []
                if all(self.state["tasks"].get(d, {}).get("status") in TERMINAL_ENGINEERING_OK for d in needs):
                    ready_independent.append(tid)
        gpu_snap = self.gpu_snapshot_fn(self.gpu_index) if self.device != "cpu" else {"present": False, "cpu_mode": True}
        sys_res = get_system_resources(self.state_dir)
        out_root = self.state_dir.parent
        return {
            "task_id": current_tid,
            "pid": pid,
            "scheduler_pid": os.getpid(),
            "elapsed_seconds": elapsed_seconds,
            "task_status_counts": counts,
            "ready_independent_tasks": ready_independent[:20],
            "completed_receipts_count": len(list(self.receipts_dir.glob("*.receipt.json"))),
            "failure_diagnostics_count": len(list(self.failure_dir.glob("*.failure.json"))),
            "gpu_snapshot": gpu_snap,
            "system_resources": sys_res,
            "handoff_manifest_present": (out_root / "handoff_phase0b/HANDOFF_MANIFEST.json").is_file(),
        }

    def _write_failure_diagnostic(
        self,
        task: dict[str, Any],
        rec: dict[str, Any],
        attempt: int,
        rc: int,
        log_path: Path,
        verdict: dict[str, Any],
    ) -> tuple[Path, str]:
        """Emit structured deterministic failure report for zero-token Windows-side diagnosis."""
        tid = task["id"]
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        lines = log_text.splitlines()
        tb_start = next((i for i in range(len(lines) - 1, -1, -1) if "Traceback (most recent call last):" in lines[i]), None)
        traceback_tail = "\n".join(lines[tb_start:][-80:]) if tb_start is not None else "\n".join(lines[-40:])
        category, local_fix_required, recommendation = classify_failure(log_text, rc, verdict)
        downstream = sorted(
            other["id"] for other in (self.dag.get("tasks") or [])
            if tid in (other.get("needs") or [])
        )
        out_root = self.state_dir.parent
        resolved_assets_path = out_root / "resolved_assets.json"
        related_assets = {}
        if resolved_assets_path.is_file():
            try:
                all_assets = (read_json(resolved_assets_path).get("assets") or {})
                for key in task.get("required_assets") or []:
                    if key in all_assets:
                        related_assets[key] = {
                            "status": all_assets[key].get("status"),
                            "path": all_assets[key].get("path"),
                            "sha256": all_assets[key].get("sha256"),
                        }
            except Exception:
                pass

        diag = {
            "protocol": "drivesense-v2_1-failure-diagnostic-v1",
            "recorded_at": _utc_now(),
            "task_id": tid,
            "stage": task.get("stage"),
            "git_sha": _git_head_sha(REPO_ROOT),
            "command": [self.python_executable, *task["argv"]],
            "cwd": str(REPO_ROOT),
            "python_executable": self.python_executable,
            "exit_code": rc,
            "attempts": attempt,
            "failure_category": category,
            "local_source_fix_required": local_fix_required,
            "verdict": verdict,
            "traceback_or_log_tail": traceback_tail,
            "log_path": str(log_path),
            "gpu_snapshot": self.gpu_snapshot_fn(self.gpu_index) if self.device != "cpu" else {"present": False, "cpu_mode": True},
            "system_resources": get_system_resources(self.state_dir),
            "related_assets": related_assets,
            "recovery_actions_taken": [
                {"attempt": h.get("attempt"), "exit_code": h.get("exit_code"), "stalled_terminated": h.get("stalled_terminated")}
                for h in (rec.get("history") or [])
            ],
            "affected_downstream_tasks": downstream,
            "independent_tasks_continue": True,
            "recommended_action": recommendation,
            "recommended_recovery_command": (
                f"bash scripts/phase0b/launch_phase0b_linux.sh <ASSET_ROOT> {out_root} --retry-failed"
                if not local_fix_required
                else "Pull handoff_phase0b/ (incl. watchdog/failure_diagnostics/) to Windows laptop, fix locally, push SHA, then resume with --retry-failed."
            ),
        }
        diag_path = self.failure_dir / f"{tid}.failure.json"
        write_json(diag_path, diag)
        return diag_path, category

    def _cleanup_invalid_outputs(self, task: dict[str, Any]) -> None:
        for raw in task.get("expected_outputs") or []:
            p = Path(raw)
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass

    def _write_atomic_receipt(self, task: dict[str, Any], attempt: int, rc: int, verdict: dict[str, Any]) -> Path:
        tid = task["id"]
        out_digests = {
            raw: digest_file(Path(raw))["sha256"]
            for raw in (task.get("expected_outputs") or [])
            if Path(raw).is_file()
        }
        receipt = {
            "protocol": "drivesense-v2_1-task-receipt-v1",
            "task_id": tid,
            "attempt": attempt,
            "argv": task["argv"],
            "code_sha256": self.code_sha256,
            "task_fingerprint": self.fingerprints[tid],
            "input_digests": compute_task_input_digests(task),
            "output_digests": out_digests,
            "exit_code": rc,
            "acceptance_verdict": verdict,
            "recorded_at": _utc_now(),
        }
        if task.get("reuse_binding"):
            receipt["producer_git_sha"] = _git_head_sha(REPO_ROOT)
        if task.get("v24_binding"):
            from scripts.phase0b.v24_reuse import authenticate

            receipt["producer_git_sha"] = _git_head_sha(REPO_ROOT)
            receipt["v24_binding_sha256"] = digest_file(Path(task["v24_binding"]))["sha256"]
            receipt["v24_authentication"] = authenticate(receipt, self.v24_origin_key)
        rpath = self._receipt_path(tid)
        write_json(rpath, receipt)
        return rpath

    def _check_gpu_for_task(self, task: dict[str, Any], own_pids: set[int]) -> dict[str, Any]:
        snap = self.gpu_snapshot_fn(self.gpu_index)
        return evaluate_gpu_guard(
            snap,
            min_free_mib=int(task.get("min_free_mib", self.default_min_free_mib)),
            require_exclusive=bool(task.get("exclusive_gpu", True)),
            device=self.device,
            gpu_index=self.gpu_index,
            own_pids=own_pids,
        )

    def _run_single_task(self, task: dict[str, Any]) -> str:
        tid = task["id"]
        if declaration := task.get("reuse_binding"):
            from scripts.phase0b.v23_reuse import validate_producer

            validate_producer(task, Path(declaration), REPO_ROOT)
        rec = self.state["tasks"][tid]
        if task.get("v24_binding"):
            from scripts.phase0b.v24_reuse import validate_binding

            try:
                if not getattr(self, "v24_origin_key", None):
                    raise ValueError("V2.4 task requires its authenticated catalog controller")
                validate_binding(task)
            except (ValueError, OSError, KeyError) as exc:
                rec.update(status="FAILED", last_error=str(exc))
                self._save_state()
                return "FAILED"
        max_attempts = 1 + self.max_retries
        heartbeat_file = self.logs_dir / f"{tid}.heartbeat"
        expected_outputs = list(task.get("expected_outputs") or [])

        while rec["attempts"] < max_attempts:
            attempt = rec["attempts"] + 1
            rec["attempts"] = attempt
            log_path = self.logs_dir / f"{tid}.attempt{attempt}.log"
            # Remove stale expected outputs from a failed prior run before starting clean attempt
            self._cleanup_invalid_outputs(task)
            input_digests = compute_task_input_digests(task)
            self.fingerprints[tid] = compute_task_fingerprint(
                task, code_sha256=self.code_sha256, upstream_fps=self.fingerprints, receipts_dir=self.receipts_dir,
            )

            cmd = [self.python_executable, *task["argv"]]
            env = os.environ.copy()
            env["DRIVESENSE_TASK_HEARTBEAT"] = str(heartbeat_file)
            rec["status"] = "RUNNING"
            rec["current_log"] = str(log_path)
            rec["started_at"] = _utc_now()
            self._save_state()

            start_mono = time.monotonic()
            last_activity_mono = start_mono
            last_health_mono = start_mono
            last_full_mono = start_mono
            prev_sig = _output_activity_signature(log_path, expected_outputs, heartbeat_file)
            prev_cpu = 0.0
            prev_io = 0
            consecutive_stalls = 0
            stalled_terminated = False
            external_gpu_contamination = False

            popen_kwargs: dict[str, Any] = {
                "stdout": None, "stderr": subprocess.STDOUT,
                "cwd": str(REPO_ROOT), "env": env,
            }
            if platform.system() != "Windows":
                popen_kwargs["start_new_session"] = True

            with log_path.open("w", encoding="utf-8") as log_handle:
                popen_kwargs["stdout"] = log_handle
                proc = subprocess.Popen(cmd, **popen_kwargs)
                pinfo = self.process_inspector(proc.pid)
                rec["pid"] = proc.pid
                rec["process_start_time"] = pinfo.get("start_time")
                prev_cpu = float(pinfo.get("cpu_seconds", 0.0))
                prev_io = int(pinfo.get("io_bytes", 0))
                self._save_state()

                while proc.poll() is None:
                    time.sleep(min(self.poll_sleep_seconds, max(0.02, self.health_check_seconds)))
                    now_mono = time.monotonic()
                    cur_sig = _output_activity_signature(log_path, expected_outputs, heartbeat_file)
                    if cur_sig != prev_sig:
                        prev_sig = cur_sig
                        last_activity_mono = now_mono

                    if now_mono - last_health_mono >= self.health_check_seconds:
                        last_health_mono = now_mono
                        cur_info = self.process_inspector(proc.pid)
                        cpu_delta = float(cur_info.get("cpu_seconds", 0.0)) - prev_cpu
                        io_delta = int(cur_info.get("io_bytes", 0)) - prev_io
                        prev_cpu = float(cur_info.get("cpu_seconds", 0.0))
                        prev_io = int(cur_info.get("io_bytes", 0))

                        # Check task-owned GPU activity (and detect foreign interference during exclusive timing tasks!)
                        own_pids = {os.getpid(), proc.pid, *cur_info.get("children", ())}
                        task_gpu_active = False
                        if task.get("resource") == "gpu":
                            snap = self.gpu_snapshot_fn(self.gpu_index)
                            for gproc in snap.get("processes") or []:
                                gpid = int(gproc.get("pid", -1))
                                if gpid in own_pids:
                                    task_gpu_active = True
                                else:
                                    role = classify_gpu_process(gproc, own_pids=own_pids)
                                    if task.get("exclusive_timing") and role in ("OTHER_RESEARCH_PROJECT", "UNKNOWN_CONSERVATIVE"):
                                        external_gpu_contamination = True

                        cpu_active = cpu_delta > 1e-4
                        io_active = io_delta > 0
                        if cpu_active or io_active or task_gpu_active:
                            last_activity_mono = now_mono
                            consecutive_stalls = 0
                            self._record_inspection("health_check", {
                                "task_id": tid, "pid": proc.pid,
                                "cpu_delta_s": round(cpu_delta, 4), "io_delta_bytes": io_delta,
                                "task_gpu_active": task_gpu_active, "status": "HEALTHY_ACTIVE",
                            })
                        else:
                            quiet_sec = now_mono - last_activity_mono
                            if quiet_sec >= self.stall_diagnosis_seconds:
                                consecutive_stalls += 1
                            self._record_inspection("health_check", {
                                "task_id": tid, "pid": proc.pid, "quiet_seconds": round(quiet_sec, 2),
                                "cpu_delta_s": round(cpu_delta, 4), "io_delta_bytes": io_delta,
                                "consecutive_stalls": consecutive_stalls,
                                "status": "STALL_CONFIRMED_TEARDOWN" if consecutive_stalls >= self.stall_confirm_checks else "STALL_SUSPECTED",
                            })
                            if consecutive_stalls >= self.stall_confirm_checks:
                                diag_path = self.stall_dir / f"{tid}.attempt{attempt}.stall.json"
                                write_json(diag_path, {
                                    "task_id": tid, "attempt": attempt, "pid": proc.pid,
                                    "quiet_seconds": round(quiet_sec, 2), "consecutive_stalls": consecutive_stalls,
                                    "process_info": cur_info, "action": "SAFE_OWN_TREE_TEARDOWN", "at": _utc_now(),
                                })
                                kill_own_process_tree(proc.pid)
                                stalled_terminated = True
                                break

                        if external_gpu_contamination:
                            # Timing run contaminated by external GPU load -> safely stop our own job, never foreign!
                            kill_own_process_tree(proc.pid)
                            break

                    if now_mono - last_full_mono >= self.full_inspection_seconds:
                        last_full_mono = now_mono
                        self._record_inspection(
                            "full_inspection_1800s",
                            self._build_full_inspection_snapshot(tid, proc.pid, round(now_mono - start_mono, 2)),
                        )

                proc.wait(timeout=10)

            rc = int(proc.returncode)
            elapsed = round(time.monotonic() - start_mono, 2)
            if external_gpu_contamination:
                self._cleanup_invalid_outputs(task)
                rec["status"] = "EXTERNAL_BLOCKED_TRANSIENT"
                rec["external_blocker"] = {"reason": "TIMING_CONTAMINATED_BY_EXTERNAL_GPU_LOAD"}
                rec["history"].append({"attempt": attempt, "exit_code": rc, "elapsed_seconds": elapsed,
                                       "log": str(log_path), "reason": "external_gpu_contamination", "finished_at": _utc_now()})
                self._save_state()
                return "EXTERNAL_BLOCKED_TRANSIENT"

            if stalled_terminated or rc != 0:
                verdict = {"engineering_ok": False, "engineering_status": "STALL_TERMINATED" if stalled_terminated else "EXECUTION_FAILED",
                           "scientific_status": INCONCLUSIVE,
                           "reasons": ["Confirmed stall teardown" if stalled_terminated else f"Non-zero exit code {rc}"]}
            else:
                try:
                    if task.get("v24_binding"):
                        validate_binding(task)
                    verdict = validate_task_acceptance(task)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
                    verdict = {"engineering_ok": False, "engineering_status": "ENGINEERING_FAILED",
                               "scientific_status": INCONCLUSIVE, "reasons": [f"Invalid task artifact: {exc}"]}
            if input_digests != compute_task_input_digests(task):
                verdict = {"engineering_ok": False, "engineering_status": "ENGINEERING_FAILED",
                           "scientific_status": INCONCLUSIVE, "reasons": ["Task inputs changed during execution"]}
            rec["history"].append({
                "attempt": attempt, "exit_code": rc, "elapsed_seconds": elapsed,
                "log": str(log_path), "stalled_terminated": stalled_terminated,
                "verdict": verdict, "finished_at": _utc_now(),
            })

            if verdict["engineering_ok"]:
                receipt_path = self._write_atomic_receipt(task, attempt, rc, verdict)
                sci = verdict["scientific_status"]
                # Section 12: SCIENTIFIC_FAIL and INCONCLUSIVE are valid terminal completed outcomes (NO retry!)
                rec["status"] = sci if sci in (SCIENTIFIC_PASS, SCIENTIFIC_FAIL, INCONCLUSIVE) else "PASSED"
                rec["engineering_status"] = ENGINEERING_VALIDATED
                rec["scientific_status"] = sci
                rec["receipt"] = str(receipt_path)
                rec["finished_at"] = _utc_now()
                self._save_state()
                return rec["status"]

            # Engineering or execution failure -> clean partial outputs and retry up to max_attempts
            self._cleanup_invalid_outputs(task)
            rec["last_error"] = "; ".join(verdict["reasons"])
            if attempt < max_attempts:
                rec["status"] = "RETRY_BACKOFF"
                self._save_state()
                time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
            else:
                rec["status"] = "FAILED"
                rec["engineering_status"] = verdict["engineering_status"]
                rec["finished_at"] = _utc_now()
                diag_file, diag_cat = self._write_failure_diagnostic(task, rec, attempt, rc, log_path, verdict)
                rec["failure_category"] = diag_cat
                rec["failure_diagnostic"] = str(diag_file)
                self._save_state()
                return "FAILED"
        return rec["status"]

    def execute(self, *, only_stages: set[str] | None = None, retry_failed: bool = False) -> dict[str, Any]:
        with SingleInstanceLock(self.state_dir, inspector=self.process_inspector):
            self._load_or_init_state()
            selected = [
                task for task in self.dag.get("tasks") or []
                if only_stages is None or task["stage"] in only_stages
            ]
            for task in selected:
                tid = task["id"]
                rec = self.state["tasks"][tid]
                if retry_failed and rec["status"] == "FAILED":
                    rec["status"] = "PENDING"
                    rec["attempts"] = 0
                elif rec["status"] == INVALIDATED:
                    rec["status"] = "PENDING"
                    rec["attempts"] = 0
            self._save_state()

            external_wait_cycles = 0
            while True:
                progressed = False
                transient_blocked: list[str] = []

                for task in selected:
                    tid = task["id"]
                    rec = self.state["tasks"][tid]
                    if task.get("all_terminal_needs") and rec["status"] in TERMINAL_ENGINEERING_OK:
                        self._refresh_fingerprints()
                        ok_r, reason_r = self._verify_cached_receipt(tid)
                        if not ok_r:
                            rec["status"] = "PENDING"
                            rec["invalidation_reason"] = reason_r
                            rec["attempts"] = 0
                            self._save_state()
                    if rec["status"] in (*TERMINAL_ENGINEERING_OK, "FAILED", "PERMANENT_BLOCKED", "BLOCKED_BY_DEPENDENCY"):
                        continue

                    needs = task.get("needs") or []
                    hard_failed_deps = [
                        d for d in needs
                        if self.state["tasks"].get(d, {}).get("status") in ("FAILED", "PERMANENT_BLOCKED", "BLOCKED_BY_DEPENDENCY")
                    ]
                    if hard_failed_deps:
                        rec["status"] = "BLOCKED_BY_DEPENDENCY"
                        rec["blocked_by"] = hard_failed_deps
                        self._save_state()
                        continue

                    # Any upstream task completed with ENGINEERING_VALIDATED (including SCIENTIFIC_FAIL / INCONCLUSIVE) satisfies dependency!
                    unmet = [d for d in needs if self.state["tasks"].get(d, {}).get("status") not in TERMINAL_ENGINEERING_OK]
                    if unmet:
                        continue

                    # Section 3: all_terminal_needs (e.g. E08 synthesis) MUST wait until ALL evidence producers reach a terminal state,
                    # without blocking synthesis if a producer permanently failed or was blocked!
                    all_term = task.get("all_terminal_needs") or []
                    all_term_states = (*TERMINAL_ENGINEERING_OK, "FAILED", "PERMANENT_BLOCKED", "BLOCKED_BY_DEPENDENCY")
                    unsettled = [
                        d for d in all_term
                        if d in self.state["tasks"] and self.state["tasks"][d].get("status") not in all_term_states
                    ]
                    if unsettled:
                        continue
                    if all_term:
                        self._refresh_fingerprints()

                    if task.get("resource") == "gpu":
                        guard = self._check_gpu_for_task(task, own_pids={os.getpid()})
                        if not guard["available"]:
                            if guard.get("permanent"):
                                rec["status"] = "PERMANENT_BLOCKED"
                                rec["permanent_block_reason"] = guard["reason"]
                                self._save_state()
                            else:
                                rec["status"] = "EXTERNAL_BLOCKED_TRANSIENT"
                                rec["external_blocker"] = guard
                                transient_blocked.append(tid)
                                self._save_state()
                            continue

                    # Ready to run!
                    after = self._run_single_task(task)
                    if after == "EXTERNAL_BLOCKED_TRANSIENT":
                        transient_blocked.append(tid)
                    else:
                        progressed = True

                if progressed:
                    external_wait_cycles = 0
                    continue

                # Section 2: True single-lifecycle unattended external-blocker auto-recovery!
                if transient_blocked:
                    external_wait_cycles += 1
                    self._record_inspection("external_blocker_recheck_wait", {
                        "cycle": external_wait_cycles,
                        "blocked_tasks": sorted(set(transient_blocked)),
                        "sleep_seconds": self.external_recheck_seconds,
                    })
                    if self.max_external_wait_cycles is not None and external_wait_cycles > self.max_external_wait_cycles:
                        for tid in transient_blocked:
                            rec = self.state["tasks"][tid]
                            rec["status"] = "PERMANENT_BLOCKED"
                            rec["permanent_block_reason"] = f"Exceeded max_external_wait_cycles={self.max_external_wait_cycles}"
                        self._save_state()
                        # One more pass to propagate BLOCKED_BY_DEPENDENCY cleanly
                        continue
                    time.sleep(self.external_recheck_seconds)
                    # Re-open transient blocked tasks for re-evaluation in the SAME execute() lifecycle!
                    for tid in transient_blocked:
                        if self.state["tasks"][tid]["status"] == "EXTERNAL_BLOCKED_TRANSIENT":
                            self.state["tasks"][tid]["status"] = "PENDING"
                    self._save_state()
                    continue

                # Check if any PENDING task still remains whose dep just became PERMANENT_BLOCKED
                still_pending = [t["id"] for t in selected if self.state["tasks"][t["id"]]["status"] == "PENDING"]
                if not still_pending:
                    break
                # Propagate remaining blocked deps cleanly and exit
                any_marked = False
                for tid in still_pending:
                    needs = self.tasks[tid].get("needs") or []
                    bad = [d for d in needs if self.state["tasks"].get(d, {}).get("status") not in TERMINAL_ENGINEERING_OK]
                    if bad:
                        self.state["tasks"][tid]["status"] = "BLOCKED_BY_DEPENDENCY"
                        self.state["tasks"][tid]["blocked_by"] = bad
                        any_marked = True
                self._save_state()
                if not any_marked:
                    break

            counts: dict[str, int] = {}
            for task in selected:
                st = self.state["tasks"][task["id"]]["status"]
                counts[st] = counts.get(st, 0) + 1
            self._record_inspection("run_complete", {"counts": counts})
            return {
                "protocol": WATCHDOG_PROTOCOL,
                "state_file": str(self.state_file),
                "run_identity": self.run_identity,
                "counts": counts,
                "tasks": {task["id"]: self.state["tasks"][task["id"]]["status"] for task in selected},
            }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dag", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=4096)
    parser.add_argument("--health-check-seconds", type=float, default=300.0)
    parser.add_argument("--full-inspection-seconds", type=float, default=1800.0)
    parser.add_argument("--external-recheck-seconds", type=float, default=1800.0)
    parser.add_argument("--stall-diagnosis-seconds", type=float, default=300.0)
    parser.add_argument("--stall-confirm-checks", type=int, default=2)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--backoff-seconds", type=float, default=10.0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--stage", action="append", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    runner = WatchdogDAGRunner(
        args.dag, args.state_dir,
        device=args.device, gpu_index=args.gpu_index, default_min_free_mib=args.min_free_mib,
        health_check_seconds=args.health_check_seconds,
        full_inspection_seconds=args.full_inspection_seconds,
        external_recheck_seconds=args.external_recheck_seconds,
        stall_diagnosis_seconds=args.stall_diagnosis_seconds,
        stall_confirm_checks=args.stall_confirm_checks,
        max_retries=args.max_retries, backoff_seconds=args.backoff_seconds,
    )
    res = runner.execute(only_stages=set(args.stage) if args.stage else None, retry_failed=args.retry_failed)
    print(json.dumps(res, indent=2))
    if any(st not in TERMINAL_ENGINEERING_OK for st in res["tasks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
