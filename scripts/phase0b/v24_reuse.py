"""Immutable stage enrollment and minimal Watchdog waves for V2.4 research."""

from hashlib import sha256
import hmac
from importlib import metadata
from importlib.util import find_spec
import os
from pathlib import Path
import platform
from secrets import token_bytes
import subprocess
import sys
from tempfile import mkdtemp

from drivesense.datasets.common import atomic_file, file_name, json_line, read_json, write_json
from scripts.phase0b.v23_reuse import digest, hash_value, verify_file
from scripts.phase0b.watchdog import (
    SingleInstanceLock, WatchdogDAGRunner, compute_task_fingerprint, is_same_live_process, verify_task_receipt,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "drivesense-v2.4-watchdog-stage-v1"
STAGES = ("detect", "appearance", "track", "evaluate", "statistics", "report", "diagnostic")
ORIGIN_KEY_BYTES = 32


def environment():
    packages = {dist.metadata["Name"].lower(): dist.version for dist in metadata.distributions()
                if dist.metadata.get("Name")}
    modules = {}
    for name in ("numpy", "scipy", "PIL", "trackeval", "pycocotools", "torch", "ultralytics"):
        spec = find_spec(name)
        if spec is not None and spec.origin and Path(spec.origin).is_file():
            modules[name] = digest(spec.origin)
    return {"python_binary_sha256": digest(sys.executable), "python": platform.python_version(),
            "platform": platform.platform(), "machine": platform.machine(), "packages": packages,
            "critical_module_entry_sha256": modules,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "import_path": os.environ.get("PYTHONPATH")}


def git_head():
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def clean_producer():
    if subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip():
        raise ValueError("V2.4 execution requires a clean producer checkout")
    return git_head()


def source(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": digest(path)}


def stage_key(job, dependencies):
    return hash_value({"protocol": PROTOCOL, "stage": job["stage"], "producer": job["producer"],
                       "environment": job["environment"], "scope": job["scope"],
                       "parameters": job["parameters"], "command": job["command"],
                       "outputs": job["outputs"], "resource": job["resource"],
                       "acceptance": job.get("acceptance_spec"),
                       "source_sha256": {key: value["sha256"] for key, value in job["inputs"].items()},
                       "dependency_outputs": {key: value["sha256"] for key, value in dependencies.items()}})


def render(job, dependencies, output_dir):
    inputs = {**job["inputs"], **dependencies}
    outputs = {name: str((output_dir / file_name(name, "artifact file")).resolve()) for name in job["outputs"]}
    tokens = {**{f"in:{key}": val["path"] for key, val in inputs.items()},
              **{f"out:{name}": path for name, path in outputs.items()}}
    argv = [tokens[arg[1:-1]] if arg.startswith("{") and arg.endswith("}") else arg for arg in job["command"]]
    required = set(inputs) - {"environment", "scope"}
    referenced = {arg[4:-1] for arg in job["command"] if arg.startswith("{in:")}
    if not required <= referenced or set(outputs.values()) - set(argv):
        raise ValueError(f"Declared artifacts do not match command inputs/outputs for {job['id']}")
    return argv, inputs, outputs


def task_for(job, dependencies, output_dir, control):
    argv, inputs, outputs = render(job, dependencies, output_dir)
    accept = job.get("acceptance_spec") or {"validator": "default"}
    binding = {"protocol": PROTOCOL, "key": stage_key(job, dependencies), "job": job,
               "dependencies": dependencies, "output_dir": str(output_dir), "argv": argv,
               "input_files": sorted({item["path"] for item in inputs.values()}),
               "outputs": outputs, "acceptance_spec": accept}
    return binding, {"id": job["id"], "argv": argv, "stage": "V24", "resource": job["resource"],
                     "exclusive_gpu": job["resource"] == "gpu", "acceptance_spec": accept,
                     "input_files": [*binding["input_files"], str(control)], "expected_outputs": list(outputs.values()),
                     "v24_binding": str(control)}


def validate_binding(task, *, require_runtime=True):
    control = Path(task["v24_binding"])
    binding = read_json(control)
    job = binding["job"]
    expected, expected_task = task_for(job, binding["dependencies"], Path(binding["output_dir"]), control)
    if (binding != expected or task != expected_task or job["scope"]["role"] != "development"
            or job["stage"] not in STAGES or not job["scope"].get("sha256")):
        raise ValueError("Actual Watchdog task differs from its stage declaration")
    for item in (*job["inputs"].values(), *binding["dependencies"].values()):
        verify_file(item["path"], item["sha256"])
    if job["inputs"]["scope"]["sha256"] != job["scope"]["sha256"]:
        raise ValueError("Scope file differs from the stage scope declaration")
    if read_json(Path(job["inputs"]["scope"]["path"])).get("role") != "development":
        raise ValueError("Registered stage scope must be development")
    if job["inputs"]["environment"]["sha256"] != job["environment"]:
        raise ValueError("Environment file differs from the stage identity")
    if require_runtime and (clean_producer() != job["producer"]
                            or read_json(Path(job["inputs"]["environment"]["path"])) != environment()):
        raise ValueError("Actual checkout or environment differs from the approved stage producer")
    return binding


def authenticate(receipt, key):
    payload = {k: v for k, v in receipt.items() if k != "v24_authentication"}
    return hmac.new(key, json_line(payload).encode(), sha256).hexdigest()


def enroll(task, receipt_path, origin_key):
    """Admit only an authenticated original Watchdog receipt and verified files."""
    receipt = read_json(receipt_path)
    expected = authenticate(receipt, origin_key)
    if not hmac.compare_digest(receipt.get("v24_authentication", ""), expected):
        raise ValueError("Receipt was not emitted by the trusted Watchdog")
    binding = validate_binding(task, require_runtime=False)
    fp = compute_task_fingerprint(task, code_sha256=receipt["code_sha256"], upstream_fps={})
    ok, reason = verify_task_receipt(task, receipt, fp, receipt["code_sha256"])
    if not ok or receipt.get("producer_git_sha") != binding["job"]["producer"]:
        raise ValueError(f"Cannot enroll receipt: {reason}")
    if receipt.get("v24_binding_sha256") != digest(task["v24_binding"]):
        raise ValueError("Receipt refers to another stage declaration")
    return {"original_task": task, "original_receipt": source(receipt_path), "key": binding["key"],
            "producer": binding["job"]["producer"], "code_sha256": receipt["code_sha256"],
            "scientific_status": receipt["acceptance_verdict"]["scientific_status"],
            "outputs": {name: source(path) for name, path in binding["outputs"].items()}}


def verify_enrolled(entry, key):
    if entry["key"] != key:
        raise ValueError("No artifact matches this stage identity")
    verify_file(entry["original_receipt"]["path"], entry["original_receipt"]["sha256"])
    for item in entry["outputs"].values():
        verify_file(item["path"], item["sha256"])
    return entry["outputs"]


def wave(request, catalog):
    statuses = {}
    for job in request["tasks"]:
        tid = file_name(job["id"], "task")
        needs = job.get("dependencies", {})
        if tid in statuses or any(ref[0] not in statuses for ref in needs.values()):
            raise ValueError("Stage graph must be unique and topologically ordered")
        waiting = [ref[0] for ref in needs.values() if statuses[ref[0]]["action"] != "REUSE"]
        if waiting:
            statuses[tid] = {"action": "WAIT_FOR_VERIFIED_UPSTREAM", "upstream": waiting}
            continue
        dependencies = {name: statuses[ref[0]]["outputs"][ref[1]] for name, ref in needs.items()}
        key = stage_key(job, dependencies)
        try:
            for item in job["inputs"].values():
                verify_file(item["path"], item["sha256"])
        except (ValueError, OSError) as exc:
            statuses[tid] = {"action": "BLOCKED_INPUT", "reason": str(exc), "key": key}
            continue
        try:
            outputs = verify_enrolled(catalog[key], key)
            statuses[tid] = {"action": "REUSE", "key": key, "outputs": outputs,
                             "original_receipt": catalog[key]["original_receipt"],
                             "scientific_status": catalog[key]["scientific_status"]}
        except (KeyError, ValueError, OSError) as exc:
            statuses[tid] = {"action": "GPU" if job["resource"] == "gpu" else f"CPU_{job['stage'].upper()}",
                             "key": key, "dependencies": dependencies,
                             "reason": str(exc) if not isinstance(exc, KeyError) else "No admitted artifact"}
    return statuses


class Registry:
    """Private catalog owned by the local operator. SHA/HMAC are not a remote signature."""

    def __init__(self, root):
        self.root = root.resolve()
        self.catalog_file = self.root / "catalog.json"
        self.key_file = self.root / ".watchdog-origin.key"

    def origin_key(self):
        key = self.key_file.read_bytes()
        if len(key) != ORIGIN_KEY_BYTES:
            raise ValueError("Incomplete Watchdog key; restore the original key")
        return key

    def read(self):
        if not self.catalog_file.exists():
            return {}
        wrapper = read_json(self.catalog_file)
        if not hmac.compare_digest(wrapper["v24_authentication"], authenticate(wrapper, self.origin_key())):
            raise ValueError("Catalog authentication failed")
        return wrapper["entries"]

    def initialize(self):
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not self.key_file.exists():
            if self.catalog_file.exists():
                raise ValueError("An existing catalog requires its original Watchdog key")
            with atomic_file(self.key_file, binary=True) as file:
                file.write(token_bytes(ORIGIN_KEY_BYTES))

    def write(self, entries):
        wrapper = {"protocol": PROTOCOL, "entries": entries}
        wrapper["v24_authentication"] = authenticate(wrapper, self.origin_key())
        write_json(self.catalog_file, wrapper)

    def relocate(self, stage, outputs, original_receipt=None):
        """Repoint an authenticated entry to copies with identical bytes."""
        with SingleInstanceLock(self.root):
            entries = self.read()
            entry = entries[stage]
            if set(outputs) != set(entry["outputs"]):
                raise ValueError("Relocation must name the exact enrolled output set")
            for name, path in outputs.items():
                verify_file(path, entry["outputs"][name]["sha256"])
            if original_receipt is not None:
                verify_file(original_receipt, entry["original_receipt"]["sha256"])
                entry["original_receipt"]["path"] = str(Path(original_receipt).resolve())
            for name, path in outputs.items():
                entry["outputs"][name]["path"] = str(Path(path).resolve())
            self.write(entries)


def recover_waves(run_root, registry, catalog, origin_key):
    """Re-enroll authenticated receipts written before a controller interruption."""
    recovered = []
    for attempt in sorted(run_root.glob("wave-*")):
        if not attempt.is_dir() or attempt.is_symlink():
            continue
        dag_path = attempt / "dag.json"
        if not dag_path.is_file():
            continue  # Preparation stopped before Watchdog could start.
        dag = read_json(dag_path)
        if dag.get("protocol") != PROTOCOL:
            continue
        state_path = attempt / "watchdog" / "watchdog_state.json"
        if state_path.is_file():
            for tid, row in read_json(state_path)["tasks"].items():
                if row["status"] == "RUNNING" and is_same_live_process(row.get("pid"), row.get("process_start_time")):
                    raise RuntimeError(f"Previous Watchdog task is still running: {tid}. Retry after it exits.")
        for task in dag["tasks"]:
            try:
                tid = file_name(task["id"], "task")
                control = Path(task["v24_binding"]).resolve()
                if control != (attempt / f"{tid}.binding.json").resolve() or not control.is_relative_to(attempt.resolve()):
                    continue
                key = read_json(control)["key"]
                if key in catalog:
                    try:
                        verify_enrolled(catalog[key], key)
                    except (ValueError, OSError, KeyError):
                        pass  # Try to recover the original representation of this stage.
                    else:
                        continue
                receipt = attempt / "watchdog" / "receipts" / f"{tid}.receipt.json"
                if not receipt.is_file():
                    continue
                entry = enroll(task, receipt, origin_key)
            except (ValueError, OSError, KeyError, TypeError):
                continue  # Incomplete, changed or unauthenticated evidence stays on disk.
            catalog[entry["key"]] = entry
            registry.write(catalog)
            recovered.append(tid)
    return recovered


def execute(request, registry, run_root, *, watchdog_options=None, allow_gpu=False):
    """Schedule one ready wave at a time. Successful outputs survive sibling failures."""
    registry.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    run_root.mkdir(parents=True, exist_ok=True)
    failed = set()
    producer = clean_producer()
    with SingleInstanceLock(registry.root):
        registry.initialize()
        catalog = registry.read()
        origin_key = registry.origin_key()
        recovered = recover_waves(run_root, registry, catalog, origin_key)
        while True:
            statuses = wave(request, catalog)
            jobs, scheduled = [], set()
            for job in request["tasks"]:
                tid = job["id"]
                decision = statuses[tid]
                permitted = decision["action"].startswith("CPU_") or (allow_gpu and decision["action"] == "GPU")
                if tid not in failed and permitted and decision["key"] not in scheduled and job["producer"] == producer:
                    scheduled.add(decision["key"])
                    jobs.append(job)
            if not jobs:
                break
            attempt = Path(mkdtemp(prefix="wave-", dir=run_root)).resolve()
            tasks = []
            for job in jobs:
                status = statuses[job["id"]]
                control = attempt / f"{job['id']}.binding.json"
                binding, task = task_for(job, status["dependencies"], attempt / job["id"], control)
                write_json(control, binding)
                tasks.append(task)
            dag = attempt / "dag.json"
            write_json(dag, {"protocol": PROTOCOL, "tasks": tasks})
            runner = WatchdogDAGRunner(dag, attempt / "watchdog", **(watchdog_options or {}))
            runner.v24_origin_key = origin_key
            result = runner.execute()
            for task in tasks:
                tid = task["id"]
                path = attempt / "watchdog" / "receipts" / f"{tid}.receipt.json"
                try:
                    entry = enroll(task, path, runner.v24_origin_key)
                except (ValueError, OSError, KeyError):
                    failed.add(tid)
                    statuses[tid]["failure"] = result["tasks"].get(tid)
                    continue
                catalog[entry["key"]] = entry
                registry.write(catalog)
    statuses = wave(request, registry.read())
    for job in request["tasks"]:
        status = statuses[job["id"]]
        if status["action"] not in ("REUSE", "BLOCKED_INPUT", "WAIT_FOR_VERIFIED_UPSTREAM") and job["producer"] != producer:
            status.update(action="BLOCKED_PRODUCER_CHECKOUT", required_producer=job["producer"])
    report = {"tasks": statuses, "failed_this_session": sorted(failed)}
    if recovered:
        report["recovered_from_prior_waves"] = recovered
    return report
