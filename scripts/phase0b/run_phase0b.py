#!/usr/bin/env python3
"""Single-command Phase 0B automatic server execution, preflight, supervised DAG, and verified atomic handoff (Section 14)."""

from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.phase0b.audit_matrix_and_cli import run_full_audit
from scripts.phase0b.resolve_server_assets import resolve_server_assets
from scripts.phase0b.watchdog import TERMINAL_ENGINEERING_OK, WatchdogDAGRunner, compute_code_sha256


REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_HANDOFF_EXTENSIONS = frozenset({".json", ".csv", ".xml", ".md"})
MAX_HANDOFF_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB cap; large/per-frame artifacts go to UNUPLOADED_LARGE_ASSETS.json
SENSITIVE_PATTERNS = (
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
REQUIRED_HANDOFF_FILES = (
    "resolved_assets.json",
    "phase0b_run_summary.json",
    "audits/preflight_cli_and_ab_audit.json",
)


def _scan_sensitive(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    hits = []
    for pat in SENSITIVE_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def package_handoff(
    output_dir: Path,
    handoff_dir: Path,
    *,
    max_file_bytes: int = MAX_HANDOFF_FILE_BYTES,
    required_files: tuple[str, ...] = REQUIRED_HANDOFF_FILES,
    exclude_file=None,
    replace_existing: bool = True,
    required_file_sha256=None,
) -> dict[str, Any]:
    """Atomically assemble verified compact handoff bundle AFTER final summaries exist (Section 14)."""
    out = Path(output_dir).resolve()
    dest = Path(handoff_dir).resolve()
    if (out.is_relative_to(dest) or (not replace_existing and dest.is_relative_to(out))):
        raise ValueError("Handoff and run paths must be disjoint")
    if dest.exists() and not replace_existing:
        raise ValueError("Handoff destination already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)

    missing_required = [rel for rel in required_files if not (out / rel).is_file()]
    if missing_required:
        raise ValueError(f"HANDOFF_MISSING_REQUIRED_FILES: {missing_required}")

    manifest: dict[str, dict[str, Any]] = {}
    unuploaded: list[dict[str, Any]] = []
    sensitive_hits: dict[str, list[str]] = {}

    with TemporaryDirectory(prefix=".handoff-stage-", dir=dest.parent) as staging_str:
        staging = Path(staging_str) / "bundle"
        staging.mkdir(parents=True, exist_ok=True)

        for path in sorted(out.rglob("*")):
            if not path.is_file() or dest in path.parents:
                continue
            rel = path.relative_to(out).as_posix()
            # Exclude lock files, temporary staging, raw .tracks.jsonl, checkpoints, caches, and oversized files
            size = path.stat().st_size
            excluded_ext = path.suffix.lower() not in ALLOWED_HANDOFF_EXTENSIONS
            is_private_or_large = (
                excluded_ext
                or size > max_file_bytes
                or rel.endswith(".tracks.jsonl")
                or rel.startswith("e07_det/dev_subset/images/")
                or ".lock" in path.name
                or (exclude_file is not None and exclude_file(rel))
            )
            if is_private_or_large:
                unuploaded.append({
                    "relative_path": rel,
                    "server_path": str(path),
                    "bytes": size,
                    "sha256": digest_file(path)["sha256"] if size <= 256 * 1024 * 1024 else None,
                    "reason": "large_or_non_public_artifact",
                    "license_and_retrieval": "Derived from BDD100K/server workspace; authorized private retrieval only.",
                })
                continue

            hits = _scan_sensitive(path)
            if hits:
                sensitive_hits[rel] = hits
                continue

            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            manifest[rel] = {"bytes": target.stat().st_size, "sha256": digest_file(target)["sha256"]}

        if sensitive_hits:
            raise ValueError(f"HANDOFF_SENSITIVE_CONTENT_BLOCKED: {sensitive_hits}")
        missing_staged = [rel for rel in required_files if rel not in manifest]
        if missing_staged:
            raise ValueError(f"HANDOFF_REQUIRED_FILES_EXCLUDED: {missing_staged}")
        for rel, expected in (required_file_sha256 or {}).items():
            if manifest.get(rel, {}).get("sha256") != expected:
                raise ValueError(f"HANDOFF_STAGED_SHA_MISMATCH: {rel}")

        write_json(staging / "UNUPLOADED_LARGE_ASSETS.json", {
            "protocol": "drivesense-v2_1-unuploaded-assets-v1",
            "count": len(unuploaded),
            "assets": unuploaded,
        })
        manifest["UNUPLOADED_LARGE_ASSETS.json"] = {
            "bytes": (staging / "UNUPLOADED_LARGE_ASSETS.json").stat().st_size,
            "sha256": digest_file(staging / "UNUPLOADED_LARGE_ASSETS.json")["sha256"],
        }

        receipt = {
            "protocol": "drivesense-v2_1-phase0b-handoff-v2",
            "required_files_verified": list(required_files),
            "sensitive_scan_clean": True,
            "license_notice": "No BDD100K raw images, videos, or restricted weights are included; summary receipts only.",
            "file_count": len(manifest),
            "unuploaded_large_asset_count": len(unuploaded),
            "files": manifest,
        }
        write_json(staging / "HANDOFF_MANIFEST.json", receipt)

        # Atomic swap into final destination
        if dest.exists():
            if not replace_existing:
                raise ValueError("Handoff destination already exists")
            shutil.rmtree(dest)
        staging.rename(dest)

    # Independent read-back verification of every file in HANDOFF_MANIFEST.json!
    readback = read_json(dest / "HANDOFF_MANIFEST.json")
    for rel, info in readback["files"].items():
        fp = dest / rel
        if not fp.is_file() or digest_file(fp)["sha256"] != info["sha256"]:
            raise ValueError(f"HANDOFF_READBACK_SHA_MISMATCH: {rel}")
    return readback


def run_phase0b_pipeline(
    *,
    asset_root: Path,
    output_dir: Path,
    expected_digests: Path | None = None,
    overrides: Path | None = None,
    allow_unpinned_synthetic: bool = False,
    device: str = "cuda:0",
    gpu_index: int = 0,
    min_free_mib: int = 4096,
    only_stages: set[str] | None = None,
    retry_failed: bool = False,
    dry_run: bool = False,
    health_check_seconds: float = 300.0,
    full_inspection_seconds: float = 1800.0,
    external_recheck_seconds: float = 1800.0,
    stall_diagnosis_seconds: float = 300.0,
    max_retries: int = 2,
    backoff_seconds: float = 10.0,
    max_external_wait_cycles: int | None = None,
    gpu_snapshot_fn=None,
    process_inspector=None,
) -> dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Step 1: Historical-SHA-pinned asset binding + per-task gated DAG
    assets = resolve_server_assets(
        asset_root=asset_root, output_dir=out,
        expected_digests_path=expected_digests, overrides_path=overrides,
        allow_unpinned_synthetic=allow_unpinned_synthetic, device=device,
    )
    if assets["status"] == "BLOCKED":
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

    # Step 3: Build full scientific run_identity & execute supervised DAG
    gate_doc = REPO_ROOT / "review/v2_1_phase0_recovery/UNCERTAINTY_DRIVEN_RESEARCH_GATES.md"
    run_identity = {
        "code_sha256": compute_code_sha256(REPO_ROOT),
        "bound_config_sha256": digest_file(Path(gen["base_config"]))["sha256"],
        "matrix_sha256": digest_file(Path(gen["matrix"]))["sha256"],
        "asset_manifest_sha256": digest_file(out / "resolved_assets.json")["sha256"],
        "scientific_gate_sha256": digest_file(gate_doc)["sha256"] if gate_doc.is_file() else None,
    }
    runner = WatchdogDAGRunner(
        Path(gen["dag"]), out / "watchdog",
        run_identity=run_identity,
        device=device, gpu_index=gpu_index, default_min_free_mib=min_free_mib,
        health_check_seconds=health_check_seconds,
        full_inspection_seconds=full_inspection_seconds,
        external_recheck_seconds=external_recheck_seconds,
        stall_diagnosis_seconds=stall_diagnosis_seconds,
        max_retries=max_retries, backoff_seconds=backoff_seconds,
        max_external_wait_cycles=max_external_wait_cycles,
        gpu_snapshot_fn=gpu_snapshot_fn,
        process_inspector=process_inspector,
    )
    exec_report = runner.execute(only_stages=only_stages, retry_failed=retry_failed)

    # Step 4: Write phase0b_run_summary.json FIRST, THEN atomically build & verify handoff_phase0b!
    all_ok = all(st in TERMINAL_ENGINEERING_OK for st in exec_report["tasks"].values())
    final_summary = {
        "status": "PASSED" if all_ok else "PARTIAL_OR_BLOCKED",
        "assets_status": assets["status"],
        "preflight_passed": audit["passed"],
        "run_identity": run_identity,
        "execution": exec_report,
    }
    write_json(out / "phase0b_run_summary.json", final_summary)
    handoff = package_handoff(out, out / "handoff_phase0b")
    final_summary["handoff_files"] = handoff["file_count"]
    final_summary["handoff_manifest"] = str((out / "handoff_phase0b/HANDOFF_MANIFEST.json").resolve())
    return final_summary


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-digests", type=Path, default=None)
    parser.add_argument("--overrides", type=Path, default=None)
    parser.add_argument("--allow-unpinned-synthetic", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=4096)
    parser.add_argument("--stage", action="append", default=None)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--package-only", action="store_true",
                        help="Package existing output-dir into verified handoff_phase0b/ without executing tasks")
    parser.add_argument("--health-check-seconds", type=float, default=300.0)
    parser.add_argument("--full-inspection-seconds", type=float, default=1800.0)
    parser.add_argument("--external-recheck-seconds", type=float, default=1800.0)
    parser.add_argument("--stall-diagnosis-seconds", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--backoff-seconds", type=float, default=10.0)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.package_only:
        out = args.output_dir.resolve()
        if not (out / "phase0b_run_summary.json").is_file():
            write_json(out / "phase0b_run_summary.json", {
                "status": "MANUAL_OR_PARTIAL_PACKAGE",
                "note": "Packaged via --package-only before full pipeline exit",
            })
        handoff = package_handoff(out, out / "handoff_phase0b")
        print(json.dumps({"status": "PACKAGED", "handoff_files": handoff["file_count"],
                          "handoff_manifest": str((out / "handoff_phase0b/HANDOFF_MANIFEST.json").resolve())}, indent=2))
        return
    if args.asset_root is None:
        raise SystemExit("--asset-root is required unless --package-only is set")
    summary = run_phase0b_pipeline(
        asset_root=args.asset_root, output_dir=args.output_dir,
        expected_digests=args.expected_digests, overrides=args.overrides,
        allow_unpinned_synthetic=args.allow_unpinned_synthetic,
        device=args.device, gpu_index=args.gpu_index, min_free_mib=args.min_free_mib,
        only_stages=set(args.stage) if args.stage else None,
        retry_failed=args.retry_failed, dry_run=args.dry_run,
        health_check_seconds=args.health_check_seconds,
        full_inspection_seconds=args.full_inspection_seconds,
        external_recheck_seconds=args.external_recheck_seconds,
        stall_diagnosis_seconds=args.stall_diagnosis_seconds,
        max_retries=args.max_retries, backoff_seconds=args.backoff_seconds,
    )
    print(json.dumps(summary, indent=2))
    if summary["status"] not in ("PASSED", "DRY_RUN_READY"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
