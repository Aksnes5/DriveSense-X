"""Resumable, dependency-aware execution of the explicitly authorized server plan."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .datasets.common import archive_lock, digest_file, file_name, read_json, write_json


STAGES = ("S0", "S1", "S2", "S3", "S4", "S5")
MODULES = {"drivesense", "drivesense.datasets", "drivesense.learning",
           "drivesense.baselines", "drivesense.validation", "drivesense.rf_detr", "drivesense.routing_fit",
           "drivesense.prototypes"}


def now():
    return datetime.now(timezone.utc).isoformat()


def limited_python(argv):
    return (
        isinstance(argv, list) and len(argv) >= 3 and all(isinstance(item, str) and item for item in argv)
        and argv[0] == "-m"
        and (argv[1] in MODULES or argv == ["-m", "pip", "check"])
    )


def load_jobs(path):
    plan = read_json(path)
    if plan.get("version") != 1 or not isinstance(plan.get("jobs"), list) or not plan["jobs"]:
        raise ValueError("Expected a version 1 server plan with jobs")
    jobs = {}
    for job in plan["jobs"]:
        name = file_name(job.get("id"), "server job ID")
        if name in jobs or job.get("stage") not in STAGES or not limited_python(job.get("argv")):
            raise ValueError(f"Invalid or duplicate server job: {name}")
        for field in ("gpu",):
            if type(job.get(field, False)) is not bool:
                raise ValueError(f"Invalid {field} flag in {name}")
        if "resume_argv" in job and (not limited_python(job["resume_argv"]) or not job.get("resume_if")):
            raise ValueError(f"A resume command in {name} requires a checkpoint path")
        needs = job.get("needs", [])
        if not isinstance(needs, list) or any(
            item not in jobs or STAGES.index(jobs[item]["stage"]) > STAGES.index(job["stage"]) for item in needs
        ):
            raise ValueError(f"{name} dependencies must appear earlier in the plan at the same or an earlier stage")
        jobs[name] = job
    return jobs


def resources(gpu_index):
    smi = shutil.which("nvidia-smi")
    report = {"captured_at": now(), "disk_free_mib": shutil.disk_usage(Path.cwd()).free // 2**20,
              "gpu": None, "compute_processes": []}
    if not smi:
        return report
    gpu = subprocess.run(
        [smi, "-i", str(gpu_index), "--query-gpu=index,uuid,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15,
    )
    if gpu.returncode:
        return report | {"gpu_query_error": gpu.stderr.strip()}
    index, uuid, name, total, free = (part.strip() for part in gpu.stdout.strip().split(","))
    processes = subprocess.run(
        [smi, "-i", str(gpu_index), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    if processes.returncode:
        return report | {"gpu_query_error": processes.stderr.strip()}
    report["gpu"] = {"index": index, "uuid": uuid, "name": name, "total_mib": int(total), "free_mib": int(free)}
    report["compute_processes"] = [part for part in processes.stdout.splitlines() if part.strip()]
    return report


def run(args, *, launch=subprocess.run, inspect=resources):
    jobs = load_jobs(args.plan)
    selected = [name for name, job in jobs.items() if not args.stage or job["stage"] in args.stage]
    if not args.execute:
        return {"status": "planned", "jobs": [jobs[name] for name in selected]}
    if args.gpu_index < 0 or args.min_free_mib < 0:
        raise ValueError("GPU index and minimum free memory must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "state.json"
    sha = digest_file(args.plan)["sha256"]
    with archive_lock(args.output):
        state = read_json(state_path) if state_path.exists() else {"version": 1, "plan_sha256": sha, "jobs": {}}
        if state.get("version") != 1 or state.get("plan_sha256") != sha:
            raise ValueError("A changed server plan requires a new state directory")
        complete = state["jobs"]
        for name in selected:
            job = jobs[name]
            current = complete.get(name, {})
            if current.get("status") == "passed":
                continue
            if current.get("status") in ("failed", "running") and not args.retry_failed:
                continue
            blocked = [item for item in job.get("needs", []) if complete.get(item, {}).get("status") != "passed"]
            if blocked:
                complete[name] = current | {"status": "blocked", "dependencies": blocked}
                write_json(state_path, state)
                continue
            try:
                resource = inspect(args.gpu_index)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                resource = {"gpu": None, "compute_processes": [], "gpu_query_error": str(exc)}
            gpu = resource["gpu"]
            if job.get("gpu", False) and (
                gpu is None or resource["compute_processes"] or gpu["free_mib"] < args.min_free_mib
            ):
                complete[name] = current | {"status": "blocked", "reason": "GPU resources unavailable", "resources": resource}
                write_json(state_path, state)
                continue
            attempt = current.get("attempt", 0) + 1
            argv = job["argv"]
            if current.get("attempt") and job.get("resume_if") and Path(job["resume_if"]).is_file():
                argv = job["resume_argv"]
            argv = [value.replace("{attempt}", str(attempt)) for value in argv]
            child_env = os.environ.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"] if job.get("gpu", False) else ""
            log_path = args.output / f"{name}.{attempt}.log"
            record = {"status": "running", "stage": job["stage"], "attempt": attempt,
                      "started": now(), "argv": argv, "resources": resource, "log": str(log_path)}
            complete[name] = record
            write_json(state_path, state)
            try:
                with log_path.open("x", encoding="utf-8") as log:
                    result = launch(
                        [sys.executable, "-B", *argv], stdout=log, stderr=subprocess.STDOUT, check=False, env=child_env,
                    )
                record.update({"status": "passed" if result.returncode == 0 else "failed", "exit_code": result.returncode})
            except (OSError, subprocess.SubprocessError) as exc:
                record.update({"status": "failed", "error": str(exc)})
            record["finished"] = now()
            write_json(state_path, state)
        incomplete = [name for name in selected if complete.get(name, {}).get("status") != "passed"]
    return {"status": "incomplete" if incomplete else "passed", "incomplete": incomplete, "state": str(state_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, action="append")
    parser.add_argument("--execute", action="store_true", help="Explicitly authorize these jobs on this server")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=0)
    args = parser.parse_args()
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=True))
        return int(result["status"] == "incomplete")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"server stages: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
