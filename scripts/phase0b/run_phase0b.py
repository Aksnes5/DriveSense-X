#!/usr/bin/env python3
"""Single-command Phase 0B automatic server execution, preflight, DAG orchestration, and handoff packager."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.phase0b.audit_matrix_and_cli import run_full_audit
from scripts.phase0b.resolve_server_assets import resolve_server_assets
from scripts.phase0b.watchdog import TERMINAL_OK, WatchdogDAGRunner


HANDOFF_EXTENSIONS = frozenset({".json", ".csv", ".xml", ".md"})


def package_handoff(output_dir: Path, handoff_dir: Path) -> dict[str, Any]:
    """Copy compact JSON/CSV/XML/MD scientific receipts (never .pt/.npz/.jsonl) and compute SHA-256 manifest."""
    out = Path(output_dir).resolve()
    dest = Path(handoff_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}
    for path in sorted(out.rglob("*")):
        if not path.is_file() or dest in path.parents:
            continue
        if path.suffix.lower() not in HANDOFF_EXTENSIONS:
            continue
        rel = path.relative_to(out)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        manifest[rel.as_posix()] = {"bytes": target.stat().st_size, "sha256": digest_file(target)["sha256"]}
    receipt = {
        "protocol": "drivesense-v2_1-phase0b-handoff-v1",
        "file_count": len(manifest),
        "files": manifest,
    }
    write_json(dest / "HANDOFF_MANIFEST.json", receipt)
    return receipt


def run_phase0b_pipeline(
    *,
    asset_root: Path,
    output_dir: Path,
    expected_digests: Path | None = None,
    overrides: Path | None = None,
    device: str = "cuda:0",
    only_stages: set[str] | None = None,
    retry_failed: bool = False,
    dry_run: bool = False,
    health_check_seconds: float = 300.0,
    full_inspection_seconds: float = 1800.0,
    max_retries: int = 2,
    backoff_seconds: float = 10.0,
    gpu_probe=None,
) -> dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: Resolve server assets & generate bound configs + DAG
    assets = resolve_server_assets(
        asset_root=asset_root, output_dir=out,
        expected_digests_path=expected_digests, overrides_path=overrides, device=device,
    )
    if assets["status"] != "READY":
        return {"status": "ASSET_BLOCKED", "assets": assets}

    gen = assets["generated_files"]
    # Step 2: Strict CLI parse + A/B config diff preflight gate
    audit = run_full_audit(
        Path(gen["matrix"]), Path(gen["base_config"]), Path(gen["dag"]),
        output_path=out / "audits/preflight_cli_and_ab_audit.json",
    )
    if not audit["passed"]:
        return {"status": "PREFLIGHT_FAILED", "assets": assets, "audit": audit}

    if dry_run:
        return {"status": "DRY_RUN_READY", "assets": assets, "audit": audit}

    # Step 3: Supervised DAG execution via non-destructive Watchdog
    runner = WatchdogDAGRunner(
        Path(gen["dag"]), out / "watchdog",
        health_check_seconds=health_check_seconds,
        full_inspection_seconds=full_inspection_seconds,
        max_retries=max_retries,
        backoff_seconds=backoff_seconds,
        gpu_probe=gpu_probe,
    )
    exec_report = runner.execute(only_stages=only_stages, retry_failed=retry_failed)

    # Step 4: Package compact handoff bundle
    handoff = package_handoff(out, out / "handoff_phase0b")
    all_passed = all(st == TERMINAL_OK for st in exec_report["tasks"].values())
    final_summary = {
        "status": "PASSED" if all_passed else "PARTIAL_OR_BLOCKED",
        "assets_status": assets["status"],
        "preflight_passed": audit["passed"],
        "execution": exec_report,
        "handoff_files": handoff["file_count"],
        "handoff_manifest": str((out / "handoff_phase0b/HANDOFF_MANIFEST.json").resolve()),
    }
    write_json(out / "phase0b_run_summary.json", final_summary)
    return final_summary


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True, help="Server drivesense root containing weights/runs/artifacts/data")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh Phase 0B output directory")
    parser.add_argument("--expected-digests", type=Path, default=None)
    parser.add_argument("--overrides", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stage", action="append", default=None, help="Optional subset of stages (e.g. E00, E01A, E02)")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve assets and run CLI + A/B preflight without launching tasks")
    parser.add_argument("--health-check-seconds", type=float, default=300.0)
    parser.add_argument("--full-inspection-seconds", type=float, default=1800.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--backoff-seconds", type=float, default=10.0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    summary = run_phase0b_pipeline(
        asset_root=args.asset_root,
        output_dir=args.output_dir,
        expected_digests=args.expected_digests,
        overrides=args.overrides,
        device=args.device,
        only_stages=set(args.stage) if args.stage else None,
        retry_failed=args.retry_failed,
        dry_run=args.dry_run,
        health_check_seconds=args.health_check_seconds,
        full_inspection_seconds=args.full_inspection_seconds,
        max_retries=args.max_retries,
        backoff_seconds=args.backoff_seconds,
    )
    print(json.dumps(summary, indent=2))
    if summary["status"] not in ("PASSED", "DRY_RUN_READY"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
