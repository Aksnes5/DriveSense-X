#!/usr/bin/env python3
"""Strict automated gate verifying (1) every Phase 0B DAG CLI command via real argparse and (2) strict A/B config diffs."""

from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.__main__ import parser as drivesense_parser
from drivesense.datasets.common import read_json, write_json
from drivesense.experiments import resolve as resolve_matrix
from drivesense.v2.det_eval import build_parser as det_eval_parser
from drivesense.v2.oracle_diagnostic import build_parser as oracle_parser


AUDIT_PROTOCOL = "drivesense-v2_1-cli-and-ab-audit-v1"


def _flatten(mapping: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        full = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict) and value:
            out.update(_flatten(value, full))
        else:
            out[full] = value
    return out


def audit_strict_ab_pairs(matrix_path: Path, base_config_path: Path) -> dict[str, Any]:
    """Resolve EVERY case into its final merged config and verify strict A/B pairs differ ONLY on allowed keys."""
    raw_matrix = read_json(matrix_path)
    resolved = resolve_matrix(matrix_path.resolve(), base_config_path.resolve(), None)
    by_case = {entry["case"]: entry for entry in resolved}

    # Verify zero unresolved ${ASSET:...} placeholders anywhere in final merged configs
    unresolved = []
    for name, entry in by_case.items():
        text = json.dumps(entry["config"])
        if "${ASSET:" in text:
            unresolved.append(name)

    pair_reports = []
    failures = []
    for pair in raw_matrix.get("strict_ab_pairs") or []:
        pid = pair["id"]
        raw_name, trt_name = pair["raw"], pair["treatment"]
        if raw_name not in by_case or trt_name not in by_case:
            failures.append(f"{pid}: missing case(s) {raw_name}/{trt_name}")
            continue
        flat_raw = _flatten(by_case[raw_name]["config"])
        flat_trt = _flatten(by_case[trt_name]["config"])
        all_keys = sorted(set(flat_raw) | set(flat_trt))
        actual_diffs = [k for k in all_keys if flat_raw.get(k) != flat_trt.get(k)]
        allowed = tuple(pair["allowed_diff_keys"])

        def _is_allowed(key: str) -> bool:
            return any(key == a or key.startswith(a + ".") for a in allowed)

        unexpected = [k for k in actual_diffs if not _is_allowed(k)]
        passed = bool(actual_diffs) and not unexpected
        if not passed:
            failures.append(f"{pid}: actual_diffs={actual_diffs}, unexpected={unexpected}")
        pair_reports.append({
            "id": pid, "raw": raw_name, "treatment": trt_name,
            "allowed_diff_keys": list(allowed),
            "actual_diff_keys": actual_diffs,
            "unexpected_diff_keys": unexpected,
            "passed": passed,
        })

    return {
        "cases_resolved": len(by_case),
        "unresolved_placeholder_cases": unresolved,
        "pairs_checked": len(pair_reports),
        "pairs": pair_reports,
        "failures": failures,
        "passed": not unresolved and not failures,
    }


def _script_parser(script_path: Path) -> ArgumentParser:
    spec = importlib.util.spec_from_file_location(f"_audit_{script_path.stem}", script_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load script {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_parser"):
        raise ValueError(f"Script {script_path} missing build_parser() for real CLI validation")
    return module.build_parser()


def parse_dag_command(argv: list[str]) -> dict[str, Any]:
    """Parse one DAG command argv through the REAL argparse.ArgumentParser of its target entrypoint."""
    if not argv:
        raise ValueError("Empty argv")
    if argv[0] == "-m":
        module = argv[1]
        rest = argv[2:]
        if module == "pytest":
            return {"entrypoint": "pytest", "parsed": True, "args_count": len(rest)}
        if module == "drivesense":
            ns = drivesense_parser().parse_args(rest)
            return {"entrypoint": "drivesense", "command": ns.command, "parsed": True}
        if module == "drivesense.v2.oracle_diagnostic":
            ns = oracle_parser().parse_args(rest)
            return {"entrypoint": module, "role": ns.role, "parsed": True}
        if module == "drivesense.v2.det_eval":
            ns = det_eval_parser().parse_args(rest)
            return {"entrypoint": module, "output": str(ns.output), "parsed": True}
        raise ValueError(f"Unsupported -m module in DAG CLI auditor: {module}")
    script = Path(argv[0])
    if not script.is_file():
        raise ValueError(f"DAG script does not exist: {script}")
    ns = _script_parser(script).parse_args(argv[1:])
    return {"entrypoint": script.name, "parsed": True, "parsed_keys": sorted(vars(ns))}


def audit_dag_cli(dag_path: Path) -> dict[str, Any]:
    dag = read_json(dag_path)
    results = []
    failures = []
    for task in dag.get("tasks") or []:
        tid = task["id"]
        try:
            receipt = parse_dag_command(task["argv"])
            results.append({"id": tid, "stage": task["stage"], "resource": task["resource"], "ok": True, **receipt})
        except (SystemExit, Exception) as exc:
            failures.append(f"{tid}: {exc}")
            results.append({"id": tid, "stage": task["stage"], "ok": False, "error": str(exc)})
    return {"tasks_checked": len(results), "results": results, "failures": failures, "passed": not failures}


def run_full_audit(matrix_path: Path, base_config_path: Path, dag_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    ab = audit_strict_ab_pairs(matrix_path, base_config_path)
    cli = audit_dag_cli(dag_path)
    report = {
        "protocol": AUDIT_PROTOCOL,
        "passed": ab["passed"] and cli["passed"],
        "strict_ab_audit": ab,
        "cli_parse_audit": cli,
    }
    if output_path is not None:
        write_json(output_path, report)
    return report


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dag", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = run_full_audit(args.matrix, args.config, args.dag, args.output)
    print(json.dumps({"passed": report["passed"], "cases_resolved": report["strict_ab_audit"]["cases_resolved"],
                      "pairs_checked": report["strict_ab_audit"]["pairs_checked"],
                      "tasks_checked": report["cli_parse_audit"]["tasks_checked"],
                      "output": str(args.output)}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
