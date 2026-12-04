#!/usr/bin/env python3
"""Read-only deterministic server environment, Git SHA, disk, GPU, and dependency preflight checker.

Requires ZERO AI Agent tokens and ZERO sudo privileges; never modifies or reinstalls any venv.
"""

from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import read_json, write_json
from scripts.phase0b.watchdog import evaluate_gpu_guard, query_nvidia_smi_snapshot


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_CHECK_PROTOCOL = "drivesense-v2_1-server-env-preflight-v1"


def _git_info(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            cp = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=10)
            return cp.stdout.strip() if cp.returncode == 0 else None
        except Exception:
            return None

    return {
        "head_sha": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty_files": [ln for ln in (_run(["status", "--short"]) or "").splitlines() if ln.strip()],
    }


def _check_dependency(module_name: str) -> dict[str, Any]:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return {"installed": False, "version": None, "location": None}
    version = None
    extra: dict[str, Any] = {}
    try:
        mod = __import__(module_name)
        version = getattr(mod, "__version__", None)
        if module_name == "torch":
            extra["cuda_available"] = bool(mod.cuda.is_available())
            extra["device_count"] = int(mod.cuda.device_count()) if mod.cuda.is_available() else 0
            if mod.cuda.is_available():
                extra["device_0_name"] = str(mod.cuda.get_device_name(0))
        elif module_name == "trackeval":
            src_receipt = Path(mod.__file__).resolve().parents[1] / ".source.json"
            if src_receipt.is_file():
                extra["source_receipt"] = read_json(src_receipt)
    except Exception as exc:
        extra["import_error"] = str(exc)
    return {"installed": True, "version": version, "location": getattr(spec, "origin", None), **extra}


def _check_disk(path: Path, min_free_gb: float) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    free_gb = round(usage.free / (1024 ** 3), 2)
    total_gb = round(usage.total / (1024 ** 3), 2)
    return {
        "path": str(target.resolve()),
        "total_gb": total_gb,
        "free_gb": free_gb,
        "min_required_gb": float(min_free_gb),
        "sufficient": free_gb >= float(min_free_gb),
    }


def run_env_preflight(
    *,
    repo_root: Path = REPO_ROOT,
    asset_root: Path | None = None,
    output_dir: Path | None = None,
    expected_sha: str | None = None,
    device: str = "cuda:0",
    gpu_index: int = 0,
    min_free_mib: int = 4096,
    min_free_disk_gb: float = 20.0,
    require_gpu_deps: bool = False,
    output_json: Path | None = None,
    gpu_snapshot_fn=query_nvidia_smi_snapshot,
) -> dict[str, Any]:
    git = _git_info(repo_root)
    sha_ok = (expected_sha is None) or (git["head_sha"] == expected_sha)

    deps = {
        name: _check_dependency(name)
        for name in ("numpy", "scipy", "PIL", "pytest", "torch", "trackeval", "pycocotools")
    }
    disk = _check_disk(output_dir or repo_root, min_free_disk_gb)
    gpu_snap = gpu_snapshot_fn(gpu_index) if device != "cpu" else {"present": False, "skipped_cpu_mode": True}
    gpu_guard = (
        evaluate_gpu_guard(gpu_snap, min_free_mib=min_free_mib, require_exclusive=True, device=device, gpu_index=gpu_index)
        if device != "cpu"
        else {"available": True, "reason": "CPU_MODE"}
    )

    blockers: list[str] = []
    warnings: list[str] = []
    if not sha_ok:
        blockers.append(f"GIT_SHA_MISMATCH: expected {expected_sha}, got {git['head_sha']}")
    if not disk["sufficient"]:
        blockers.append(f"INSUFFICIENT_DISK_SPACE: {disk['free_gb']} GiB < {min_free_disk_gb} GiB")
    if asset_root is not None and not Path(asset_root).is_dir():
        blockers.append(f"ASSET_ROOT_NOT_FOUND: {asset_root}")
    if require_gpu_deps:
        for req in ("torch", "trackeval"):
            if not deps[req]["installed"]:
                blockers.append(f"MISSING_REQUIRED_DEPENDENCY: {req}")
        if deps["torch"]["installed"] and not deps["torch"].get("cuda_available"):
            blockers.append("CUDA_NOT_AVAILABLE_IN_TORCH")
        if not deps["pycocotools"]["installed"]:
            warnings.append("pycocotools not installed; E07B will use NumPy proxy instead of official COCOeval")
    if device != "cpu" and not gpu_guard["available"]:
        if gpu_guard.get("permanent"):
            blockers.append(f"PERMANENT_GPU_BLOCKER: {gpu_guard['reason']}")
        else:
            warnings.append(f"TRANSIENT_GPU_OCCUPIED: {gpu_guard['reason']} (Watchdog will run CPU tasks & wait unattended)")

    report = {
        "protocol": ENV_CHECK_PROTOCOL,
        "ready": not blockers,
        "status": "READY" if not blockers else "PREFLIGHT_BLOCKED",
        "platform": {"system": platform.system(), "release": platform.release(), "python": sys.version.split()[0], "executable": sys.executable},
        "git": {**git, "expected_sha": expected_sha, "sha_matched": sha_ok},
        "dependencies": deps,
        "disk": disk,
        "gpu_snapshot": gpu_snap,
        "gpu_guard": gpu_guard,
        "blockers": blockers,
        "warnings": warnings,
    }
    if output_json is not None:
        write_json(output_json, report)
    return report


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--expected-sha", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--min-free-mib", type=int, default=4096)
    parser.add_argument("--min-free-disk-gb", type=float, default=20.0)
    parser.add_argument("--require-gpu-deps", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    rep = run_env_preflight(
        repo_root=args.repo_root, asset_root=args.asset_root, output_dir=args.output_dir,
        expected_sha=args.expected_sha, device=args.device, gpu_index=args.gpu_index,
        min_free_mib=args.min_free_mib, min_free_disk_gb=args.min_free_disk_gb,
        require_gpu_deps=args.require_gpu_deps, output_json=args.output,
    )
    print(json.dumps({
        "status": rep["status"],
        "ready": rep["ready"],
        "git_head": rep["git"]["head_sha"],
        "python": rep["platform"]["executable"],
        "disk_free_gb": rep["disk"]["free_gb"],
        "gpu_guard_available": rep["gpu_guard"]["available"],
        "blockers": rep["blockers"],
        "warnings": rep["warnings"],
    }, indent=2))
    if not rep["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
