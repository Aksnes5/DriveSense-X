"""Read-only, content-addressed reuse planning over immutable stage producers."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, file_name, json_line, read_json, write_json


SCHEMA = "drivesense-v2.3-stage-v1"
FIELDS = {
    "detect": {"model", "detector", "ordered_frames", "preprocessing", "output_schema"},
    "appearance": {"encoder", "ordered_crops", "preprocessing", "normalization", "dimension", "output_schema"},
    "track": {"tracker", "ordered_frames", "appearance_mode", "output_schema"},
    "evaluate": {"ground_truth", "evaluator", "aggregation", "output_schema"},
    "statistics": {"estimands", "bootstrap", "screen", "contrast"},
    "report": {"layout", "metrics"},
}
ACTIONS = {"detect": "GPU_DETECT", "appearance": "GPU_APPEARANCE", "track": "CPU_REPLAY",
           "evaluate": "CPU_EVALUATE", "statistics": "CPU_STATISTICS", "report": "CPU_REPARSE"}


def digest(path):
    return digest_file(Path(path))["sha256"]


def hash_value(value):
    return sha256(json_line(value).encode()).hexdigest()


def verify_file(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Missing trusted SHA-256")
    if not Path(path).is_file():
        raise ValueError(f"File unavailable: {Path(path).name}")
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {Path(path).name}")


def stage_identity(task, upstream):
    kind = task["stage"]
    fields = task["parameters"]
    if kind not in FIELDS or not FIELDS[kind] <= fields.keys() or any(fields[k] is None for k in FIELDS[kind]):
        raise ValueError("Incomplete phase-specific parameters")
    if (not re.fullmatch(r"[0-9a-f]{40}", task["producer_git_sha"])
            or not re.fullmatch(r"[0-9a-f]{64}", task["environment_sha256"])
            or task["scope"]["role"] != "development" or not task["scope"]["sha256"]):
        raise ValueError("Use an immutable producer, environment and a development-only scope")
    command = task["command_contract"]
    if not isinstance(command, list) or not command or any(not isinstance(arg, str) for arg in command):
        raise ValueError("A pinned logical command is required")
    return hash_value({
        "schema": SCHEMA, "stage": kind, "producer_git_sha": task["producer_git_sha"],
        "environment_sha256": task["environment_sha256"], "command_contract": command,
        "scope": task["scope"], "parameters": fields, "dependency_keys": upstream,
        "input_sha256": {key: item["sha256"] for key, item in task["inputs"].items()},
    })


def verify_stage(task, key, entry, upstream):
    """A caller pins the originating catalog. No historical success file is changed."""
    if entry["stage_key"] != key:
        raise ValueError("Pinned producer, environment, command, scope, parameters or dependencies changed")
    reference = entry["original_receipt"]
    verify_file(reference["path"], reference["sha256"])
    receipt = read_json(Path(reference["path"]))
    if (receipt["protocol"] != "drivesense-v2_1-task-receipt-v1" or not receipt["task_fingerprint"]
            or receipt["task_id"] != entry["original_task_id"]
            or receipt["argv"] != entry["original_argv"] or receipt["exit_code"] != 0
            or receipt["producer_git_sha"] != task["producer_git_sha"]
            or receipt["code_sha256"] != entry["original_code_sha256"]
            or not receipt["acceptance_verdict"]["engineering_ok"]):
        raise ValueError("Original Watchdog receipt is untrusted or mismatched")
    if entry["producer_git_sha"] != task["producer_git_sha"]:
        raise ValueError("Original producer SHA differs")
    declaration = entry["stage_binding"]
    verify_file(declaration["path"], declaration["sha256"])
    if (receipt["input_digests"].get(declaration["original_path"]) != declaration["sha256"]
            or read_json(Path(declaration["path"])) != stage_binding(task, key)):
        raise ValueError("Original execution lacks a bound declaration of the stage identity")
    actual_inputs = {name: item["sha256"] for name, item in task["inputs"].items()}
    if (set(entry["original_inputs"]) != set(actual_inputs)
            or any(receipt["input_digests"].get(path) != actual_inputs[name]
                   for name, path in entry["original_inputs"].items())):
        raise ValueError("Original receipt does not bind all declared source inputs")
    if entry["upstream_outputs"] != upstream:
        raise ValueError("The consumed dependency bytes differ from the original execution")
    for name, output in entry["outputs"].items():
        if receipt["output_digests"].get(output["original_path"]) != output["sha256"]:
            raise ValueError(f"Original receipt does not bind output {name}")
        verify_file(output["path"], output["sha256"])
    if not entry["outputs"] or set(entry["outputs"]) != set(task["outputs"]):
        raise ValueError("Missing declared outputs")
    return {
        "producer_git_sha": entry["producer_git_sha"], "original_receipt_sha256": reference["sha256"],
        "original_task_fingerprint": receipt["task_fingerprint"],
        "original_code_sha256": receipt["code_sha256"],
        "scientific_status": receipt["acceptance_verdict"]["scientific_status"],
        "outputs": entry["outputs"],
    }


def stage_binding(task, key):
    return {"protocol": SCHEMA, "id": task["id"], "stage_key": key,
            "producer_git_sha": task["producer_git_sha"], "environment_sha256": task["environment_sha256"]}


def validate_producer(task, declaration, repo):
    bound = read_json(declaration)
    if (str(declaration) not in task.get("input_files", []) or bound["id"] != task["id"]
            or bound["protocol"] != SCHEMA
            or subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            != bound["producer_git_sha"]
            or subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()):
        raise ValueError("Use the exact clean stage producer checkout and receipt-bound declaration")


def plan(request, catalog):
    results, by_id = [], {}
    for task in request["tasks"]:
        tid = file_name(task["id"], "task ID")
        dependencies = task.get("needs", [])
        if tid in by_id or len(dependencies) != len(set(dependencies)) or any(dep not in by_id for dep in dependencies):
            raise ValueError(f"Task DAG must be unique and listed in topological order: {tid}")
        upstream = {dep: by_id[dep]["stage_key"] for dep in dependencies}
        status = {"id": tid, "stage": task["stage"], "stage_key": stage_identity(task, upstream)}
        by_id[tid] = status
        results.append(status)
        try:
            inputs = task["inputs"]
            if inputs["environment"]["sha256"] != task["environment_sha256"]:
                raise ValueError("Environment receipt differs from the pinned producer environment")
            for item in inputs.values():
                verify_file(item["path"], item["sha256"])
        except (KeyError, ValueError, OSError) as exc:
            status.update(action="BLOCKED_MISSING_INPUT", reason=str(exc))
            continue
        if any(by_id[dep]["action"] == "BLOCKED_MISSING_INPUT" for dep in dependencies):
            status.update(action="BLOCKED_MISSING_INPUT", reason="A necessary upstream input is missing")
            continue
        try:
            if any(by_id[dep]["action"] != "REUSE" for dep in dependencies):
                raise ValueError("Upstream output must be computed and its bytes rechecked")
            upstream_outputs = {dep: {name: value["sha256"] for name, value in by_id[dep]["consumption"]["outputs"].items()}
                                for dep in dependencies}
            if tid not in catalog:
                raise ValueError("No trusted catalog entry")
            status.update(action="REUSE", consumption=verify_stage(task, status["stage_key"], catalog[tid], upstream_outputs))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            status.update(action=ACTIONS[task["stage"]], reason=str(exc))
    return {"protocol": SCHEMA, "dry_run": True, "execution_authorized": False, "tasks": results}


def verify_private_inventory(inventory, root):
    result = {}
    for row in inventory["assets"]:
        if row["byte_verification"] != "SERVER_VERIFICATION_PENDING":
            continue
        path = (root / row["expected_location"]).resolve()
        if not path.is_relative_to(root):
            result[row["id"]] = "REFUSED_PATH_ESCAPE"
        elif not path.is_file():
            result[row["id"]] = "MISSING"
        elif not row["sha256"]:
            result[row["id"]] = "PRESENT_WITHOUT_TRUSTED_DIGEST"
        else:
            result[row["id"]] = "BYTE_MATCH_ONLY" if digest(path) == row["sha256"] else "INCOMPATIBLE_BYTES"
    return result


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--catalog-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--emit-bindings", type=Path, help="Fresh directory for prospective Watchdog input declarations")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--asset-root", type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Use a new plan path")
    try:
        catalog = {}
        if args.catalog:
            verify_file(args.catalog, args.catalog_sha256)
            catalog = read_json(args.catalog)["entries"]
        request = read_json(args.request)
        report = plan(request, catalog)
        if bool(args.inventory) != bool(args.asset_root):
            raise ValueError("Use --inventory and --asset-root together")
        if args.inventory:
            report["private_asset_byte_check"] = verify_private_inventory(read_json(args.inventory),
                                                                         args.asset_root.resolve())
        if args.emit_bindings:
            args.emit_bindings.mkdir(parents=True, exist_ok=False)
            for task, row in zip(request["tasks"], report["tasks"], strict=True):
                if row["action"] not in ("REUSE", "BLOCKED_MISSING_INPUT"):
                    write_json(args.emit_bindings / f"{row['id']}.json", stage_binding(task, row["stage_key"]))
        report.update(request_sha256=digest(args.request), trusted_catalog_sha256=args.catalog_sha256)
        write_json(args.output, report)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json_line({"output": str(args.output), "tasks": len(report["tasks"]), "dry_run": True}))


if __name__ == "__main__":
    main()
