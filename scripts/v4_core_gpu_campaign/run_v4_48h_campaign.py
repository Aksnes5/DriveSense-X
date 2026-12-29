#!/usr/bin/env python3
"""DriveSense-X V4 — Unattended ~48-Hour Single-RTX-A6000 Deep Training & Benchmark Campaign.

Zero-Agent, stage-isolated, OOM-resilient, auto-resuming GPU orchestrator building directly
on completed V3 Showcase assets (YOLO11m@1280 + leak-free BDD100K 10-class dataset):

  S0_preflight               (<2 min)   GPU guard, disk, packages, leak-free YAML & weight pre-check
  S1_train_yolo11l_1280      (~16-20 h) Heavy CNN detector scaling law (YOLO11l@1280, 55 ep, FP16)
  S2_train_rtdetr_l          (~11-14 h) End-to-end Transformer detector (RT-DETR-L@960, 45 ep, FP16)
  S3_det_ap_and_mot_caches   (~1.5 h)   Official pycocotools DET AP + 20,030-frame MOT dev caches
  S4_train_ood_ensemble      (~5-6 h)   5-Member ResNet-SE Deep Ensemble on real BDD100K crops
                                        (weather shift, unseen class OOD AUROC, Split Conformal)
  S5_train_social_traj       (~2-3 h)   3-Seed GPU Social Attention Transformer vs LSTM/CV on real
                                        BDD100K MOT multi-agent trajectories
  S6_cross_arch_mot_and_edge (~4-5 h)   Identical-cache MOT benchmark on YOLO11l & RT-DETR-L +
                                        real RTX A6000 CUDA/ONNX latency & VRAM profiling
  S7_report_and_handoff      (~5 min)   4 publication figures (PNG+PDF), 4 booktabs LaTeX tables,
                                        SHA-256 manifest & <30 MB v4_compact_handoff/

Total Est. Wall-Clock on Single RTX A6000 (48 GB): ~40-50 hours (~2 full days).
Strict Split Lock: ``--stage all`` NEVER accesses or evaluates the sealed ``final`` split.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.v4_core_gpu_campaign.resume_guard import guard_run
from scripts.v4_core_gpu_campaign.mot_comparison import compare_sweep
from scripts.v3_showcase.run_a6000_suite import (
    _check_gpu_safe,
    _collect_arm_row,
    _ensure_amp_probe,
    _run_matrix_cases,
    _wait_for_gpu,
    build_base_mot_config,
    build_v3_baselines_matrix,
)


ALL_V4_STAGES: tuple[str, ...] = (
    "S0_preflight",
    "S1_train_yolo11l_1280",
    "S2_train_rtdetr_l",
    "S3_det_ap_and_mot_caches",
    "S4_train_ood_ensemble",
    "S5_train_social_traj",
    "S6_cross_arch_mot_and_edge",
    "S7_report_and_handoff",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [v4-48h] {msg}", flush=True)


def _find_first(candidates: list[Path | None]) -> Path | None:
    for item in candidates:
        if item is not None and item.exists():
            return item.resolve()
    return None


def discover_v4_assets(args: argparse.Namespace) -> dict[str, Any]:
    """Auto-discover server assets matching both DriveSense-X A6000 layout and generic paths."""
    assets_root = Path(args.assets_root).resolve() if args.assets_root else None
    out_dir = Path(args.output_dir).resolve()

    # 1. BDD100K raw root (supports data/raw/bdd100k used on primary A6000 server!)
    bdd_root = _find_first([
        args.bdd_root,
        assets_root / "data/raw/bdd100k" if assets_root else None,
        assets_root / "bdd100k" if assets_root else None,
        assets_root / "datasets/bdd100k" if assets_root else None,
        assets_root / "data/bdd100k" if assets_root else None,
    ])

    # 2. Frozen sequence split policy (supports data/prepared/sequence-policy.json!)
    split_policy = _find_first([
        args.split_policy,
        assets_root / "data/prepared/sequence-policy.json" if assets_root else None,
        assets_root / "split_policy.json" if assets_root else None,
        assets_root / "splits/bdd100k_mot_split_policy.json" if assets_root else None,
        assets_root / "prepared/sequence-policy.json" if assets_root else None,
    ])
    if split_policy is None and assets_root is not None:
        for pat in ("*sequence-policy*.json", "*split*policy*.json"):
            matches = [
                p for p in sorted(assets_root.rglob(pat))
                if "minimal_recompute" not in p.name.lower()
            ]
            if matches:
                split_policy = matches[0].resolve()
                break

    # 3. Completed V3 Showcase directory (for reusing leak-free yolo_bdd_10cls & YOLO11m@1280)
    v3_candidates: list[Path | None] = [
        args.v3_run_dir,
        assets_root / "runs/v3_showcase_20261225" if assets_root else None,
        assets_root / "runs/v3_showcase" if assets_root else None,
    ]
    if assets_root is not None and (assets_root / "runs").is_dir():
        for d in sorted((assets_root / "runs").glob("v3_showcase*"), reverse=True):
            if d.is_dir():
                v3_candidates.append(d)
    v3_run_dir = _find_first(v3_candidates)

    # 4. Leak-free BDD100K 10-class YOLO data.yaml (reuse V3 if present)
    yolo_data_yaml = _find_first([
        args.yolo_data_yaml,
        v3_run_dir / "yolo_bdd_10cls/data.yaml" if v3_run_dir else None,
        out_dir / "yolo_bdd_10cls/data.yaml",
    ])

    # 5. Pretrained / V3 detector weights
    yolo11n = _find_first([
        args.yolo11n,
        assets_root / "weights/yolo11n.pt" if assets_root else None,
        v3_run_dir / "weights/yolo11n.pt" if v3_run_dir else None,
        assets_root / "yolo11n.pt" if assets_root else None,
        out_dir / "weights/yolo11n.pt",
        REPO_ROOT / "yolo11n.pt",
    ])
    yolo11m_v3 = _find_first([
        v3_run_dir / "det_yolo11m_1280/weights/best.pt" if v3_run_dir else None,
    ])
    yolo11l = _find_first([
        args.yolo11l,
        assets_root / "weights/yolo11l.pt" if assets_root else None,
        out_dir / "weights/yolo11l.pt",
        assets_root / "yolo11l.pt" if assets_root else None,
    ])
    rtdetr_l = _find_first([
        args.rtdetr_l,
        assets_root / "weights/rtdetr-l.pt" if assets_root else None,
        out_dir / "weights/rtdetr-l.pt",
        assets_root / "rtdetr-l.pt" if assets_root else None,
    ])

    # 6. DINOv2 appearance encoder checkpoint
    dinov2 = _find_first([
        args.dinov2_checkpoint,
        assets_root / "runs/appearance-dinov2-proj/last.pt" if assets_root else None,
        assets_root / "runs/v2/dinov2_appearance.pt" if assets_root else None,
        assets_root / "checkpoints/dinov2_appearance.pt" if assets_root else None,
    ])

    return {
        "assets_root": str(assets_root) if assets_root else None,
        "bdd_root": str(bdd_root) if bdd_root else None,
        "split_policy": str(split_policy) if split_policy else None,
        "v3_run_dir": str(v3_run_dir) if v3_run_dir else None,
        "yolo_data_yaml": str(yolo_data_yaml) if yolo_data_yaml else None,
        "yolo11n": str(yolo11n) if yolo11n else None,
        "yolo11m_v3": str(yolo11m_v3) if yolo11m_v3 else None,
        "yolo11l": str(yolo11l) if yolo11l else None,
        "rtdetr_l": str(rtdetr_l) if rtdetr_l else None,
        "dinov2_checkpoint": str(dinov2) if dinov2 else None,
    }


def _run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    log_file: Path | None = None,
    env_extra: dict[str, str] | None = None,
) -> tuple[int, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if env_extra:
        env.update(env_extra)
    _log("RUN: " + " ".join(str(x) for x in cmd))
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("a", encoding="utf-8") as fh:
            fh.write(f"\n=== {_utc_now()} ===\nCMD: {' '.join(str(x) for x in cmd)}\n")
            fh.flush()
            proc = subprocess.run(cmd, cwd=str(cwd or REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT, check=False)
        tail = ""
        try:
            lines = log_file.read_text(encoding="utf-8", errors="ignore").splitlines()
            tail = "\n".join(lines[-40:])
        except OSError:
            pass
        return proc.returncode, tail
    proc = subprocess.run(cmd, cwd=str(cwd or REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    return proc.returncode, (proc.stdout + "\n" + proc.stderr)[-4000:]


def _recovery_controls(cases):
    """Hold heuristic association fixed while varying the lost-track IoU gate."""
    from copy import deepcopy

    controls = {}
    for source in ("iou_only", "drivesense_ambiguity_selective"):
        if source not in cases:
            continue
        for percent in (55, 45, 35):
            if source != "iou_only" and percent == 55:
                continue  # existing selective arm already uses 0.55
            case = deepcopy(cases[source])
            case["overrides"]["tracker"].update(association="heuristic", recovery_iou=percent / 100)
            name = "no_appearance" if source == "iou_only" else "ambiguity"
            case["label"] = f"Heuristic {name} recovery IoU {percent / 100:.2f}"
            controls[f"heuristic_{name}_iou{percent}"] = case
    return controls


def _receipt_path(out_dir: Path, stage: str) -> Path:
    return out_dir / "receipts" / f"{stage}.receipt.json"


def _is_done(out_dir: Path, stage: str, *, force: bool = False) -> bool:
    if force:
        return False
    rp = _receipt_path(out_dir, stage)
    if not rp.is_file():
        return False
    try:
        receipt = read_json(rp)
        if receipt.get("status") != "COMPLETED" or receipt.get("skipped") or receipt.get("schema") != 2:
            return False
        if stage == ALL_V4_STAGES[3]:
            outputs = [receipt[k] for k in ("yolo11l_1280", "rtdetr_l_960") if k in receipt]
            return bool(outputs) and all(Path(row[key]).is_file() for row in outputs
                                         for key in ("det_ap_json", "mot_cache", "mot_cache_pin"))
        if stage == ALL_V4_STAGES[6]:
            summaries = receipt.get("mot_summaries", {})
            return (bool(summaries) and Path(receipt["edge_profile"]).is_file()
                    and all(Path(path).is_file() for path in summaries.values()))
        if stage == ALL_V4_STAGES[7]:
            return (Path(receipt["compact_handoff"]) / "HANDOFF_SHA256_MANIFEST.json").is_file()
        if stage in ALL_V4_STAGES[1:3]:
            return Path(receipt["best_weights"]).is_file()
        if stage in ALL_V4_STAGES[4:6]:
            return Path(receipt["summary_path"]).is_file()
        return True
    except Exception:
        return False


def _write_receipt(out_dir: Path, stage: str, status: str, payload: dict[str, Any]) -> Path:
    rp = _receipt_path(out_dir, stage)
    rp.parent.mkdir(parents=True, exist_ok=True)
    write_json(rp, {**payload, "schema": 2, "stage": stage, "status": status, "updated_at": _utc_now()})
    return rp


def _update_heartbeat(
    out_dir: Path,
    *,
    t_campaign_start: float,
    current_stage: str,
    completed: list[str],
    warnings: list[str],
    errors: dict[str, str],
) -> None:
    write_json(
        out_dir / "campaign_heartbeat.json",
        {
            "protocol": "drivesense-v4-48h-heartbeat-v1",
            "pid": os.getpid(),
            "updated_at": _utc_now(),
            "elapsed_hours": round((time.perf_counter() - t_campaign_start) / 3600.0, 3),
            "current_stage": current_stage,
            "completed_stages": completed,
            "warnings": warnings,
            "stage_errors": errors,
        },
    )


def _is_resumable_ultralytics_ckpt(last_pt: Path) -> bool:
    """Return True iff last.pt exists and has an unstripped optimizer + valid epoch."""
    if not last_pt.is_file():
        return False
    try:
        import torch

        ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
        return isinstance(ckpt, dict) and ckpt.get("optimizer") is not None and int(ckpt.get("epoch", -1)) >= 0
    except Exception:
        return False


def _ensure_weight_safe(
    weight_name: str,
    kind: str,
    existing: Path | None,
    dest_dir: Path,
    *,
    allow_download: bool,
    log_file: Path,
) -> Path | None:
    if existing is not None and existing.is_file():
        return existing
    target = dest_dir / weight_name
    if target.is_file():
        return target
    if not allow_download:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Acquiring pretrained Ultralytics checkpoint {weight_name} -> {dest_dir}...")
    cls_name = "YOLO" if kind == "yolo" else "RTDETR"
    code = f"from ultralytics import {cls_name}; {cls_name}({weight_name!r})"
    rc, tail = _run_cmd([sys.executable, "-c", code], cwd=dest_dir, log_file=log_file)
    if rc == 0 and target.is_file():
        return target
    _log(f"WARNING: Could not acquire {weight_name} (rc={rc}): {tail[-300:]}")
    return None


def _train_ultralytics_resilient(
    *,
    kind: str,
    pretrained_pt: Path,
    yolo11n_probe: Path,
    data_yaml: Path,
    split_policy: Path,
    run_dir: Path,
    cwd_dir: Path,
    device: str,
    resolution: int,
    batch: int,
    epochs: int,
    workers: int,
    log_file: Path,
) -> dict[str, Any]:
    """Train YOLO11l or RT-DETR-L with unstripped-resume guard, OOM batch backoff, and RT-DETR fallback."""
    guard_run(run_dir.parent / "inputs" / run_dir.name, [kind, resolution, batch, epochs],
              [pretrained_pt, data_yaml, split_policy])
    _ensure_amp_probe(yolo11n_probe, cwd_dir)
    best_pt = run_dir / "weights/best.pt"
    last_pt = run_dir / "weights/last.pt"
    done_marker = run_dir / "drivesense-training.json"

    if best_pt.is_file() and done_marker.is_file():
        _log(f"Detector run already complete -> {best_pt}")
        return {"best_weights": str(best_pt), "run_dir": str(run_dir), "resumed": False}

    # Try nominal batch, then OOM backoff batch if needed
    batch_schedule = [batch, max(4, (batch * 2) // 3)] if batch >= 8 else [batch]
    last_err = ""

    for attempt_idx, cur_batch in enumerate(batch_schedule):
        resumable = _is_resumable_ultralytics_ckpt(last_pt)
        if not resumable and run_dir.exists():
            _log(f"Removing stale non-resumable output directory before clean start: {run_dir}")
            shutil.rmtree(run_dir)

        cmd = [
            sys.executable, "-m", "drivesense", "train-detector",
            "--data", str(data_yaml),
            "--split-policy", str(split_policy),
            "--kind", kind,
            "--resolution", str(resolution),
            "--batch", str(cur_batch),
            "--nominal-batch", "64",
            "--epochs", str(epochs),
            "--workers", str(workers),
            "--amp",
            "--device", device,
            "--seed", "19",
            "--output", str(run_dir),
        ]
        if resumable:
            _log(f"Resuming {kind} training from verified unstripped checkpoint {last_pt}")
            cmd += ["--resume", str(last_pt)]
        else:
            cmd += ["--weights", str(pretrained_pt)]

        rc, tail = _run_cmd(cmd, cwd=cwd_dir, log_file=log_file)
        if rc == 0 and best_pt.is_file():
            return {
                "best_weights": str(best_pt),
                "run_dir": str(run_dir),
                "batch_used": cur_batch,
                "resumed": resumable,
                "fallback_nondet": False,
            }
        last_err = tail

        # Special RT-DETR guard: grid_sampler_2d_backward_cuda deterministic RuntimeError
        if kind == "rtdetr" and any(tok in tail.lower() for tok in ("deterministic", "grid_sampler", "grid_sample")):
            _log("Detected RT-DETR deterministic grid_sample error -> activating leak-checked deterministic=False RT-DETR runner!")
            resumable2 = _is_resumable_ultralytics_ckpt(last_pt)
            if not resumable2 and run_dir.exists():
                shutil.rmtree(run_dir)
            cmd_fb = [
                sys.executable, str(Path(__file__).resolve()),
                "--internal-rtdetr-nondet",
                "--output-dir", str(run_dir),
                "--yolo-data-yaml", str(data_yaml),
                "--split-policy", str(split_policy),
                "--rtdetr-l", str(last_pt if resumable2 else pretrained_pt),
                "--device", device,
                "--rtdetr-resolution", str(resolution),
                "--rtdetr-batch", str(cur_batch),
                "--rtdetr-epochs", str(epochs),
                "--workers", str(workers),
            ]
            if resumable2:
                cmd_fb.append("--internal-resume")
            rc2, tail2 = _run_cmd(cmd_fb, cwd=cwd_dir, log_file=log_file)
            if rc2 == 0 and best_pt.is_file():
                return {
                    "best_weights": str(best_pt),
                    "run_dir": str(run_dir),
                    "batch_used": cur_batch,
                    "resumed": resumable2,
                    "fallback_nondet": True,
                }
            last_err = tail2

        if "out of memory" in last_err.lower() and attempt_idx + 1 < len(batch_schedule):
            _log(f"CUDA OOM at batch={cur_batch}; retrying with reduced batch={batch_schedule[attempt_idx + 1]} (nominal_batch=64 preserved)!")
            continue
        break

    raise RuntimeError(f"Detector training ({kind}) failed after attempts. Tail:\n{last_err[-1200:]}")


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _probe_rtdetr_infer_precision(rtdetr_pt: Path, device: str, resolution: int, log_file: Path) -> str:
    """Run a 1-frame UltralyticsDetector probe on rtdetr-l.pt to verify amp vs fp32 upfront."""
    if not device.startswith("cuda"):
        return "fp32"
    probe_code = (
        "import numpy as np; "
        "from drivesense.core import DetectorConfig, Frame; "
        "from drivesense.detectors import create_detector; "
        f"cfg = DetectorConfig(kind='rtdetr', weights={str(rtdetr_pt)!r}, class_space='coco', resolution={int(resolution)}, confidence=0.1); "
        f"det = create_detector(cfg, {str(rtdetr_pt)!r}, {device!r}, 'amp'); "
        "fr = Frame(sequence='probe', index=0, name='probe.jpg', timestamp=0.0, image=np.zeros((720, 1280, 3), dtype=np.uint8)); "
        f"det.predict([fr], {int(resolution)}); "
        "print('RTDETR_AMP_OK')"
    )
    rc, tail = _run_cmd([sys.executable, "-c", probe_code], log_file=log_file)
    if rc == 0 and "RTDETR_AMP_OK" in tail:
        _log("RT-DETR preflight probe: precision='amp' VERIFIED on this CUDA stack.")
        return "amp"
    _log("RT-DETR preflight probe: precision='amp' fell back cleanly to 'fp32' for caching/MOT.")
    return "fp32"


def _read_rtdetr_precision(out_dir: Path) -> str:
    env_p = out_dir / "env_and_assets.json"
    if env_p.is_file():
        try:
            val = read_json(env_p).get("rtdetr_infer_precision")
            if val in ("amp", "fp32"):
                return str(val)
        except Exception:
            pass
    return "amp"


def _run_internal_rtdetr_nondet(args: argparse.Namespace) -> None:
    """Leak-checked RT-DETR training fallback with deterministic=False for CUDA grid_sample."""
    from ultralytics import RTDETR

    from drivesense.detectors import selected_device, verify_training_yaml

    data = Path(args.yolo_data_yaml).resolve()
    pol = Path(args.split_policy).resolve()
    split_sha = verify_training_yaml(data, pol)
    run_dir = Path(args.output_dir).resolve()
    w = Path(args.rtdetr_l).resolve()
    model = RTDETR(str(w))
    if args.internal_resume:
        opts = {
            "resume": str(w),
            "device": selected_device(args.device),
            "batch": int(args.rtdetr_batch),
            "imgsz": int(args.rtdetr_resolution),
            "deterministic": False,
        }
    else:
        opts = {
            "data": str(data),
            "epochs": int(args.rtdetr_epochs),
            "device": selected_device(args.device),
            "imgsz": int(args.rtdetr_resolution),
            "batch": int(args.rtdetr_batch),
            "nbs": 64,
            "workers": int(args.workers),
            "amp": True,
            "seed": 19,
            "project": str(run_dir.parent),
            "name": run_dir.name,
            "save_period": 1,
            "save": True,
            "deterministic": False,
        }
    model.train(**opts)
    out_d = Path(model.trainer.save_dir)
    write_json(
        out_d / "drivesense-training.json",
        {
            "output": str(out_d),
            "initial_checkpoint_sha256": digest_file(w)["sha256"],
            "data_yaml_sha256": digest_file(data)["sha256"],
            "split_policy_sha256": split_sha,
            "backend": "rtdetr",
            "deterministic": False,
        },
    )


def execute_v4_campaign(args: argparse.Namespace) -> dict[str, Any]:
    t_campaign_start = time.perf_counter()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    selected = list(ALL_V4_STAGES) if args.stage == "all" else [args.stage]
    assets = discover_v4_assets(args)
    # Stage selection and scheduling controls do not change training inputs.
    settings = {k: v for k, v in vars(args).items() if k not in {
        "stage", "force", "workers", "min_free_mib", "allow_shared_gpu", "auto_download_pretrained",
        "skip_rtdetr", "skip_yolo11l",
    }}
    sources = list(Path(__file__).parent.glob("*.py"))
    sources.extend(Path(assets[k]) for k in ("split_policy", "dinov2_checkpoint") if assets[k])
    guard_run(out_dir, [settings, assets["bdd_root"], assets["v3_run_dir"]], sources,
              artifacts=("det_*/weights/*.pt", "caches/*.jsonl", "mot_*/matrix.json", "*/**/best.pt"))
    write_json(out_dir / "discovered_assets.json", assets)
    gpu_index = int(args.device.split(":")[1]) if ":" in args.device else 0

    completed: list[str] = [st for st in ALL_V4_STAGES if _is_done(out_dir, st, force=args.force)]
    warnings: list[str] = []
    errors: dict[str, str] = {}
    results: dict[str, Any] = {"output_dir": str(out_dir), "assets": assets, "stages": {}}

    disabled = set()
    if args.skip_yolo11l:
        disabled.add(ALL_V4_STAGES[1])
    if args.skip_rtdetr:
        disabled.add(ALL_V4_STAGES[2])
    if args.skip_yolo11l and args.skip_rtdetr:
        disabled.update((ALL_V4_STAGES[3], ALL_V4_STAGES[6]))

    for stage in selected:
        index = ALL_V4_STAGES.index(stage)
        if stage in disabled and not args.force and _receipt_path(out_dir, stage).is_file():
            try:
                previous = read_json(_receipt_path(out_dir, stage))
            except (OSError, ValueError):
                previous = {}
            if previous.get("schema") == 2 and previous.get("status") == "SKIPPED":
                results["stages"][stage] = previous
                continue
        if stage not in disabled and stage in completed:
            _log(f"Stage '{stage}' already COMPLETED (receipt present; use --force to rerun)")
            results["stages"][stage] = "SKIPPED_DONE"
            continue

        # Invalidate dependent receipts before work, including forced retries.
        downstream = {0: (1, 2, 3, 4, 5, 6, 7), 1: (3, 6, 7), 2: (3, 6, 7),
                      3: (6, 7), 4: (6, 7), 5: (6, 7), 6: (7,)}
        for i in (index, *downstream.get(index, ())):
            dep = ALL_V4_STAGES[i]
            if dep in completed:
                completed.remove(dep)
            _receipt_path(out_dir, dep).unlink(missing_ok=True)
        if stage in disabled:
            info = {"skipped": True, "reason": "detector disabled by flag"}
            _write_receipt(out_dir, stage, "SKIPPED", info)
            results["stages"][stage] = {"status": "SKIPPED", **info}
            continue
        (out_dir / "receipts" / f"{stage}.error.json").unlink(missing_ok=True)
        if index != 7:  # S7 snapshots the receipts of its inputs.
            _write_receipt(out_dir, stage, "RUNNING", {})
        _log(f"==================== STAGE: {stage} ====================")
        _update_heartbeat(
            out_dir,
            t_campaign_start=t_campaign_start,
            current_stage=stage,
            completed=completed,
            warnings=warnings,
            errors=errors,
        )

        try:
            if index == 7 and any(
                _receipt_path(out_dir, st).is_file()
                and read_json(_receipt_path(out_dir, st)).get("status") in ("FAILED", "RUNNING")
                for st in ALL_V4_STAGES[:-1]
            ):
                raise RuntimeError("Resolve failed or interrupted stages before packaging")
            if (index == 3 and any(st in errors for st in ALL_V4_STAGES[1:3])) or (
                index == 6 and ALL_V4_STAGES[3] in errors
            ) or (index == 7 and errors):
                raise RuntimeError("Upstream failure: refusing to use stale artifacts")
            # ------------------------------------------------------------------
            # S0: Preflight Hardware, Disk, Packages, Leak-Free YAML & Weights
            # ------------------------------------------------------------------
            if stage == "S0_preflight":
                gpu = _check_gpu_safe(gpu_index, min_free_mib=args.min_free_mib, allow_shared=args.allow_shared_gpu)
                disk = shutil.disk_usage(out_dir)
                free_gb = round(disk.free / (1024 ** 3), 2)
                pkg_check: dict[str, bool] = {}
                for mod_name in ("torch", "ultralytics", "pycocotools", "trackeval", "matplotlib", "PIL", "scipy", "yaml", "onnxruntime"):
                    try:
                        __import__(mod_name)
                        pkg_check[mod_name] = True
                    except Exception:
                        pkg_check[mod_name] = False

                blockers: list[str] = []
                if not assets["bdd_root"]:
                    blockers.append("Missing BDD100K root (--bdd-root or --assets-root/data/raw/bdd100k)")
                if not assets["split_policy"]:
                    blockers.append("Missing sequence split policy (--split-policy or --assets-root/data/prepared/sequence-policy.json)")
                if not gpu.get("available"):
                    blockers.append(f"GPU blocked: {gpu.get('reason')}")
                if free_gb < 50.0:
                    blockers.append(f"Insufficient free disk ({free_gb} GB < 50 GB required)")
                for req_pkg in ("torch", "ultralytics", "pycocotools", "trackeval", "matplotlib", "PIL", "scipy", "yaml"):
                    if not pkg_check.get(req_pkg):
                        blockers.append(f"Missing required Python package: {req_pkg}")

                # Ensure leak-free YOLO 10-class data.yaml exists (reuse V3 or convert cleanly)
                yolo_yaml = Path(assets["yolo_data_yaml"]) if assets["yolo_data_yaml"] else (out_dir / "yolo_bdd_10cls/data.yaml")
                if not blockers and not yolo_yaml.is_file():
                    _log("V3 yolo_bdd_10cls/data.yaml not found; converting leak-free BDD100K YOLO dataset now...")
                    rc, tail = _run_cmd([
                        sys.executable, "-m", "drivesense.datasets", "convert-yolo",
                        "--root", str(assets["bdd_root"]),
                        "--output", str(out_dir / "yolo_bdd_10cls"),
                        "--split-policy", str(assets["split_policy"]),
                        "--image-mode", "hardlink",
                    ], log_file=log_dir / "prep_yolo_fallback.log")
                    if rc != 0 or not yolo_yaml.is_file():
                        blockers.append(f"Failed to prepare YOLO dataset: {tail[-300:]}")
                if not blockers:
                    from drivesense.detectors import verify_training_yaml
                    verify_training_yaml(yolo_yaml, Path(assets["split_policy"]))
                    assets["yolo_data_yaml"] = str(yolo_yaml.resolve())

                # Pre-acquire pretrained checkpoints upfront BEFORE detaching 48h run
                weights_cache = out_dir / "weights"
                if not blockers:
                    y11n = _ensure_weight_safe(
                        "yolo11n.pt", "yolo",
                        Path(assets["yolo11n"]) if assets["yolo11n"] else None,
                        weights_cache, allow_download=args.auto_download_pretrained,
                        log_file=log_dir / "preflight_weights.log",
                    )
                    y11l = _ensure_weight_safe(
                        "yolo11l.pt", "yolo",
                        Path(assets["yolo11l"]) if assets["yolo11l"] else None,
                        weights_cache, allow_download=args.auto_download_pretrained,
                        log_file=log_dir / "preflight_weights.log",
                    )
                    rtd = None
                    if not args.skip_rtdetr:
                        rtd = _ensure_weight_safe(
                            "rtdetr-l.pt", "rtdetr",
                            Path(assets["rtdetr_l"]) if assets["rtdetr_l"] else None,
                            weights_cache, allow_download=args.auto_download_pretrained,
                            log_file=log_dir / "preflight_weights.log",
                        )
                    assets["yolo11n"] = str(y11n) if y11n else None
                    assets["yolo11l"] = str(y11l) if y11l else None
                    assets["rtdetr_l"] = str(rtd) if rtd else None
                    if not y11n:
                        blockers.append("Missing yolo11n.pt (required for Ultralytics AMP probe)")
                    if not y11l and not args.skip_yolo11l:
                        blockers.append("Could not find or download yolo11l.pt")
                    if not rtd and not args.skip_rtdetr:
                        warnings.append("rtdetr-l.pt unavailable (offline/download failed); use --skip-rtdetr to omit S2")

                rtdetr_infer_prec = "amp"
                if not blockers and assets.get("rtdetr_l") and not args.skip_rtdetr:
                    rtdetr_infer_prec = _probe_rtdetr_infer_precision(
                        Path(assets["rtdetr_l"]), args.device, args.rtdetr_resolution,
                        log_dir / "preflight_rtdetr_probe.log",
                    )

                info = {
                    "assets": assets,
                    "gpu": gpu,
                    "disk_free_gb": free_gb,
                    "packages": pkg_check,
                    "rtdetr_infer_precision": rtdetr_infer_prec,
                    "blockers": blockers,
                    "warnings": warnings,
                    "device": args.device,
                    "python": sys.executable,
                }
                write_json(out_dir / "env_and_assets.json", info)
                write_json(out_dir / "discovered_assets.json", assets)
                if blockers:
                    raise RuntimeError("S0_preflight BLOCKED:\n  - " + "\n  - ".join(blockers))
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S1: Heavy CNN Detector Scaling Law — YOLO11l@1280 (55 epochs)
            # ------------------------------------------------------------------
            elif stage == "S1_train_yolo11l_1280":
                _wait_for_gpu(gpu_index, args.min_free_mib, allow_shared=args.allow_shared_gpu)
                info = _train_ultralytics_resilient(
                    kind="yolo",
                    pretrained_pt=Path(assets["yolo11l"] or (out_dir / "weights/yolo11l.pt")),
                    yolo11n_probe=Path(assets["yolo11n"] or (out_dir / "weights/yolo11n.pt")),
                    data_yaml=Path(assets["yolo_data_yaml"]),
                    split_policy=Path(assets["split_policy"]),
                    run_dir=out_dir / "det_yolo11l_1280",
                    cwd_dir=out_dir,
                    device=args.device,
                    resolution=args.yolo11l_resolution,
                    batch=args.yolo11l_batch,
                    epochs=args.yolo11l_epochs,
                    workers=args.workers,
                    log_file=log_dir / "S1_train_yolo11l_1280.log",
                )
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S2: Cross-Architecture Vision Transformer Detector — RT-DETR-L@960
            # ------------------------------------------------------------------
            elif stage == "S2_train_rtdetr_l":
                rtd_pt = Path(assets["rtdetr_l"]) if assets.get("rtdetr_l") else (out_dir / "weights/rtdetr-l.pt")
                if not rtd_pt.is_file():
                    raise FileNotFoundError(f"Missing {rtd_pt}. Use --skip-rtdetr to omit this detector.")
                _wait_for_gpu(gpu_index, args.min_free_mib, allow_shared=args.allow_shared_gpu)
                info = _train_ultralytics_resilient(
                    kind="rtdetr",
                    pretrained_pt=rtd_pt,
                    yolo11n_probe=Path(assets["yolo11n"] or (out_dir / "weights/yolo11n.pt")),
                    data_yaml=Path(assets["yolo_data_yaml"]),
                    split_policy=Path(assets["split_policy"]),
                    run_dir=out_dir / "det_rtdetr_l_960",
                    cwd_dir=out_dir,
                    device=args.device,
                    resolution=args.rtdetr_resolution,
                    batch=args.rtdetr_batch,
                    epochs=args.rtdetr_epochs,
                    workers=args.workers,
                    log_file=log_dir / "S2_train_rtdetr_l_960.log",
                )
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S3: Official pycocotools DET AP + 20,030-frame MOT Dev Caches
            # ------------------------------------------------------------------
            elif stage == "S3_det_ap_and_mot_caches":
                _wait_for_gpu(gpu_index, min(args.min_free_mib, 12000), allow_shared=args.allow_shared_gpu)
                bdd = Path(assets["bdd_root"])
                policy = Path(assets["split_policy"])
                det_eval_dir = out_dir / "det_eval"
                cache_dir = out_dir / "caches"
                det_eval_dir.mkdir(parents=True, exist_ok=True)
                cache_dir.mkdir(parents=True, exist_ok=True)

                # Reuse V3 det_dev_subset if both annotation JSON and images/ exist, else prepare cleanly
                v3_subset = Path(assets["v3_run_dir"]) / "det_eval/det_dev_subset" if assets.get("v3_run_dir") else None
                v3_subset_ok = (
                    v3_subset is not None
                    and (v3_subset / "det_val_dev_only.json").is_file()
                    and (v3_subset / "images").is_dir()
                )
                det_subset = v3_subset if v3_subset_ok else (det_eval_dir / "det_dev_subset")
                if not ((det_subset / "det_val_dev_only.json").is_file() and (det_subset / "images").is_dir()):
                    det_ann = bdd / "labels/det_20/det_val.json"
                    if not det_ann.is_file():
                        det_ann = bdd / "labels-20/det/det_val.json"
                    rc, tail = _run_cmd([
                        sys.executable, str(REPO_ROOT / "scripts/phase0b/prepare_det_dev_subset.py"),
                        "--images-dir", str(bdd / "images/100k/val"),
                        "--annotations", str(det_ann),
                        "--split-policy", str(policy),
                        "--output-dir", str(det_subset),
                    ], log_file=log_dir / "S3_prepare_det_dev_subset.log")
                    if rc != 0:
                        raise RuntimeError(f"prepare_det_dev_subset failed: {tail[-500:]}")

                # Evaluate & cache each trained V4 detector (using S0-verified RT-DETR precision)
                rtd_prec = _read_rtdetr_precision(out_dir)
                specs = []
                w_y11l = out_dir / "det_yolo11l_1280/weights/best.pt"
                if not args.skip_yolo11l:
                    specs.append(("yolo11l_1280", w_y11l, "yolo", args.yolo11l_resolution, "fp16"))
                w_rtd = out_dir / "det_rtdetr_l_960/weights/best.pt"
                if not args.skip_rtdetr:
                    specs.append(("rtdetr_l_960", w_rtd, "rtdetr", args.rtdetr_resolution, rtd_prec))

                cached_out: dict[str, Any] = {}
                for tag, w_path, kind, res, prec in specs:
                    guard_run(cache_dir / tag, [kind, res, prec, bdd.resolve(), args.device],
                              [policy, w_path, det_subset / "det_val_dev_only.json"])
                    # A. Official DET AP (conf=0.001)
                    det_cfg_p = det_eval_dir / f"{tag}_det_ap.config.json"
                    det_cache = det_eval_dir / f"{tag}_det_dev.cache.jsonl"
                    det_pin = det_cache.with_suffix(".jsonl.pin.json")
                    det_ap_json = det_eval_dir / f"{tag}_det_ap.json"
                    cfg_det = build_base_mot_config(
                        detector_weights=w_path, class_space="bdd", resolution=res,
                        device=args.device, precision=prec, confidence=0.001,
                    )
                    cfg_det["detector"]["kind"] = kind
                    write_json(det_cfg_p, cfg_det)
                    if not (det_cache.is_file() and det_pin.is_file()):
                        det_ap_json.unlink(missing_ok=True)
                        det_cache.unlink(missing_ok=True)
                        det_pin.unlink(missing_ok=True)
                        rc, tail = _run_cmd([
                            sys.executable, "-m", "drivesense", "cache-detections",
                            "--config", str(det_cfg_p),
                            "--source", str(det_subset / "images"),
                            "--source-kind", "sequence",
                            "--output", str(det_cache),
                        ], log_file=log_dir / f"S3_cache_det_ap_{tag}.log")
                        if rc != 0:
                            raise RuntimeError(f"DET cache failed for {tag}: {tail[-500:]}")
                    if not det_ap_json.is_file():
                        rc, tail = _run_cmd([
                            sys.executable, "-m", "drivesense.v2.det_eval",
                            "--ground-truth", str(det_subset / "det_val_dev_only.json"),
                            "--predictions", str(det_cache),
                            "--cache-pin", str(det_pin),
                            "--split-policy", str(policy),
                            "--require-exact-scope",
                            "--output", str(det_ap_json),
                        ], log_file=log_dir / f"S3_eval_det_ap_{tag}.log")
                        if rc != 0:
                            raise RuntimeError(f"DET AP eval failed for {tag}: {tail[-500:]}")

                    # B. MOT val 20,030-frame cache (conf=0.10)
                    mot_cfg_p = cache_dir / f"{tag}_mot.config.json"
                    mot_cache = cache_dir / f"{tag}_mot_val.cache.jsonl"
                    mot_pin = mot_cache.with_suffix(".jsonl.pin.json")
                    cfg_mot = build_base_mot_config(
                        detector_weights=w_path, class_space="bdd", resolution=res,
                        device=args.device, precision=prec, confidence=0.10,
                    )
                    cfg_mot["detector"]["kind"] = kind
                    write_json(mot_cfg_p, cfg_mot)
                    if not (mot_cache.is_file() and mot_pin.is_file()):
                        mot_cache.unlink(missing_ok=True)
                        mot_pin.unlink(missing_ok=True)
                        rc, tail = _run_cmd([
                            sys.executable, "-m", "drivesense", "cache-detections",
                            "--config", str(mot_cfg_p),
                            "--source", str(bdd / "images/track/val"),
                            "--source-kind", "mot",
                            "--output", str(mot_cache),
                        ], log_file=log_dir / f"S3_cache_mot_{tag}.log")
                        if rc != 0:
                            raise RuntimeError(f"MOT cache failed for {tag}: {tail[-500:]}")
                    if not all(p.is_file() for p in (det_cache, det_pin, det_ap_json, mot_cache, mot_pin)):
                        raise RuntimeError(f"Incomplete cache outputs for {tag}")
                    cached_out[tag] = {
                        "det_ap_json": str(det_ap_json),
                        "mot_cache": str(mot_cache),
                        "mot_cache_pin": str(mot_pin),
                    }

                _write_receipt(out_dir, stage, "COMPLETED", cached_out)
                completed.append(stage)
                results["stages"][stage] = cached_out

            # ------------------------------------------------------------------
            # S4: Real BDD100K 5-Member Deep Ensemble OOD, Weather Shift & Conformal
            # ------------------------------------------------------------------
            elif stage == "S4_train_ood_ensemble":
                _wait_for_gpu(gpu_index, min(args.min_free_mib, 12000), allow_shared=args.allow_shared_gpu)
                ood_dir = out_dir / "ood_ensemble"
                rc, tail = _run_cmd([
                    sys.executable, str(REPO_ROOT / "scripts/v4_core_gpu_campaign/train_bdd_ood_ensemble.py"),
                    "--bdd-root", str(assets["bdd_root"]),
                    "--split-policy", str(assets["split_policy"]),
                    "--output-dir", str(ood_dir),
                    "--device", args.device,
                    "--members", str(args.ood_members),
                    "--epochs", str(args.ood_epochs),
                    "--batch-size", "256",
                    "--workers", str(args.workers),
                ], log_file=log_dir / "S4_train_ood_ensemble.log")
                if rc != 0 or not (ood_dir / "ensemble_ood_summary.json").is_file():
                    raise RuntimeError(f"S4 OOD ensemble failed (rc={rc}): {tail[-800:]}")
                info = read_json(ood_dir / "ensemble_ood_summary.json")["summary"]
                info["summary_path"] = str(ood_dir / "ensemble_ood_summary.json")
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S5: Real BDD100K GPU Multi-Agent Social Attention Transformer
            # ------------------------------------------------------------------
            elif stage == "S5_train_social_traj":
                _wait_for_gpu(gpu_index, min(args.min_free_mib, 8000), allow_shared=args.allow_shared_gpu)
                soc_dir = out_dir / "social_traj"
                rc, tail = _run_cmd([
                    sys.executable, str(REPO_ROOT / "scripts/v4_core_gpu_campaign/train_bdd_social_transformer.py"),
                    "--bdd-root", str(assets["bdd_root"]),
                    "--split-policy", str(assets["split_policy"]),
                    "--output-dir", str(soc_dir),
                    "--device", args.device,
                    "--epochs", str(args.social_epochs),
                    "--batch-size", "512",
                ], log_file=log_dir / "S5_train_social_traj.log")
                if rc != 0 or not (soc_dir / "social_traj_summary.json").is_file():
                    raise RuntimeError(f"S5 Social trajectory trainer failed (rc={rc}): {tail[-800:]}")
                info = read_json(soc_dir / "social_traj_summary.json")["summary"]
                info["summary_path"] = str(soc_dir / "social_traj_summary.json")
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S6: Cross-Arch Identical-Cache MOT Matrix + Real A6000 Edge Profile
            # ------------------------------------------------------------------
            elif stage == "S6_cross_arch_mot_and_edge":
                _wait_for_gpu(gpu_index, min(args.min_free_mib, 10000), allow_shared=args.allow_shared_gpu)
                bdd = Path(assets["bdd_root"])
                policy = Path(assets["split_policy"])
                enc = Path(assets["dinov2_checkpoint"]) if assets.get("dinov2_checkpoint") else None
                mot_summary_paths: dict[str, str] = {}

                rtd_prec = _read_rtdetr_precision(out_dir)
                for tag, w_rel, kind, res, prec in (
                    ("yolo11l_1280", "det_yolo11l_1280/weights/best.pt", "yolo", args.yolo11l_resolution, "fp16"),
                    ("rtdetr_l_960", "det_rtdetr_l_960/weights/best.pt", "rtdetr", args.rtdetr_resolution, rtd_prec),
                ):
                    if (kind == "yolo" and args.skip_yolo11l) or (kind == "rtdetr" and args.skip_rtdetr):
                        continue
                    w_path = out_dir / w_rel
                    cache_p = out_dir / f"caches/{tag}_mot_val.cache.jsonl"
                    pin_p = cache_p.with_suffix(".jsonl.pin.json")
                    if not (w_path.is_file() and cache_p.is_file() and pin_p.is_file()):
                        raise FileNotFoundError(f"Missing S3 inputs for {tag}")
                    base_cfg = build_base_mot_config(
                        detector_weights=w_path, class_space="bdd", resolution=res,
                        device=args.device, precision=prec,
                    )
                    base_cfg["detector"]["kind"] = kind
                    full_cases = build_v3_baselines_matrix(encoder_checkpoint=enc, include_random_sweep=False)["cases"]
                    keep_keys = [
                        k for k in (
                            "iou_only",
                            "native_bytetrack",
                            "native_ocsort",
                            "native_botsort_dinov2",
                            "drivesense_full_dinov2",
                            "drivesense_ambiguity_selective",
                            "drivesense_uncertainty_selective",
                            "drivesense_uncertainty_cap6",
                        )
                        if k in full_cases
                    ]
                    m_dict = {"version": 1, "cases": {k: full_cases[k] for k in keep_keys}}
                    if args.recovery_sweep:
                        m_dict["cases"].update(_recovery_controls(full_cases))
                    work_dir = out_dir / f"mot_{tag}"
                    guard_run(work_dir, [base_cfg, m_dict], [w_path, policy, pin_p, cache_p],
                              artifacts=("matrix.json", "*/*.mot.json"))
                    rows = _run_matrix_cases(
                        matrix_dict=m_dict, base_cfg=base_cfg, work_dir=work_dir,
                        bdd_root=bdd, split_policy=policy, cache_path=cache_p, cache_pin=pin_p, log_dir=log_dir,
                    )
                    # Closed-loop matched equal-rate random check
                    unc = next((r for r in rows if r["arm"] == "drivesense_uncertainty_selective"), None)
                    if enc is not None and unc and unc.get("coverage") is not None:
                        exact_rate = float(unc["coverage"])
                        if not 0 <= exact_rate <= 1:
                            raise ValueError(f"Invalid selective coverage for {tag}")
                        m_rand = {
                            "version": 1,
                            "cases": {
                                "drivesense_random_matched": build_v3_baselines_matrix(
                                    encoder_checkpoint=enc, matched_random_rate=exact_rate, include_random_sweep=False,
                                )["cases"]["drivesense_random_matched"],
                            },
                        }
                        guard_run(work_dir / "matched", m_rand, [pin_p])
                        rows.extend(_run_matrix_cases(
                            matrix_dict=m_rand, base_cfg=base_cfg, work_dir=work_dir / "matched",
                            bdd_root=bdd, split_policy=policy, cache_path=cache_p, cache_pin=pin_p, log_dir=log_dir,
                        ))
                    if not rows or any(r.get(k) is None for r in rows
                                       for k in ("HUMAN_HOTA", "VEHICLE_HOTA", "P95_ms")):
                        raise RuntimeError(f"Incomplete MOT results for {tag}")
                    sum_p = work_dir / "v4_mot_summary.json"
                    summary = {"detector": tag, "kind": kind, "arms": rows}
                    if args.recovery_sweep:
                        summary["recovery"] = compare_sweep(
                            rows, appearance=enc is not None, policy=policy,
                            inputs=read_json(work_dir / "run_inputs.json")["sources"],
                            weights=w_path, cache=cache_p,
                        )
                    write_json(sum_p, summary)
                    mot_summary_paths[tag] = str(sum_p)

                # Real A6000 GPU & ONNX Edge Latency Profiling
                edge_dir = out_dir / "edge_profile"
                cmd_edge = [
                    sys.executable, str(REPO_ROOT / "scripts/v4_core_gpu_campaign/benchmark_gpu_onnx_edge.py"),
                    "--output-dir", str(edge_dir),
                    "--device", args.device,
                ]
                if assets.get("yolo11m_v3") and Path(assets["yolo11m_v3"]).is_file():
                    cmd_edge += ["--yolo11m-weights", str(assets["yolo11m_v3"])]
                if not args.skip_yolo11l and (out_dir / "det_yolo11l_1280/weights/best.pt").is_file():
                    cmd_edge += ["--yolo11l-weights", str(out_dir / "det_yolo11l_1280/weights/best.pt")]
                if not args.skip_rtdetr and (out_dir / "det_rtdetr_l_960/weights/best.pt").is_file():
                    cmd_edge += ["--rtdetr-weights", str(out_dir / "det_rtdetr_l_960/weights/best.pt")]
                if (out_dir / "ood_ensemble/bdd_resnet_se_member0.onnx").is_file():
                    cmd_edge += ["--ood-onnx", str(out_dir / "ood_ensemble/bdd_resnet_se_member0.onnx")]
                if (out_dir / "social_traj/social_attention_transformer.onnx").is_file():
                    cmd_edge += ["--social-onnx", str(out_dir / "social_traj/social_attention_transformer.onnx")]
                rc_e, tail_e = _run_cmd(cmd_edge, log_file=log_dir / "S6_edge_profile.log")
                if rc_e != 0:
                    raise RuntimeError(f"Edge profiling failed (rc={rc_e}): {tail_e[-200:]}")
                if not (edge_dir / "v4_edge_profile_summary.json").is_file():
                    raise RuntimeError("Missing edge profile summary")

                info = {"mot_summaries": mot_summary_paths, "edge_profile": str(edge_dir / "v4_edge_profile_summary.json")}
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

            # ------------------------------------------------------------------
            # S7: Publication Figures, LaTeX Tables & Compact <30 MB Handoff
            # ------------------------------------------------------------------
            elif stage == "S7_report_and_handoff":
                from scripts.v4_core_gpu_campaign.generate_v4_campaign_report import generate_v4_campaign_assets

                v3_d = Path(assets["v3_run_dir"]) if assets.get("v3_run_dir") else None
                info = generate_v4_campaign_assets(v4_dir=out_dir, v3_dir=v3_d)
                _write_receipt(out_dir, stage, "COMPLETED", info)
                completed.append(stage)
                results["stages"][stage] = info

        except Exception as exc:
            err_tb = traceback.format_exc()
            _log(f"ERROR in stage '{stage}': {exc}")
            errors[stage] = str(exc)
            _write_receipt(out_dir, stage, "FAILED", {"error": str(exc)})
            write_json(
                out_dir / "receipts" / f"{stage}.error.json",
                {"stage": stage, "failed_at": _utc_now(), "error": str(exc), "traceback": err_tb},
            )
            results["stages"][stage] = {"status": "FAILED", "error": str(exc)}
            # Fail fast ONLY on S0_preflight (before 48h commit); isolate faults on independent stages!
            if stage == "S0_preflight":
                results.update(status="FAILED", errors=errors, warnings=warnings)
                write_json(out_dir / "v4_campaign_status.json", results)
                _update_heartbeat(
                    out_dir, t_campaign_start=t_campaign_start, current_stage=f"FAILED:{stage}",
                    completed=completed, warnings=warnings, errors=errors,
                )
                raise
            warnings.append(f"Stage {stage} failed cleanly and was isolated so remaining campaign stages continue.")
        finally:
            _release_gpu_memory()

    _update_heartbeat(
        out_dir,
        t_campaign_start=t_campaign_start,
        current_stage="FAILED" if errors else ("ALL_DONE" if args.stage == "all" else "STAGE_DONE"),
        completed=completed,
        warnings=warnings,
        errors=errors,
    )
    results["elapsed_hours"] = round((time.perf_counter() - t_campaign_start) / 3600.0, 3)
    results["warnings"] = warnings
    results["errors"] = errors
    results["status"] = "FAILED" if errors else "COMPLETED"
    write_json(out_dir / "v4_campaign_status.json", results)
    _log(f"DriveSense-X V4 48h Campaign finished in {results['elapsed_hours']} h (completed={len(completed)}/{len(ALL_V4_STAGES)}, errors={len(errors)})")
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=(*ALL_V4_STAGES, "all"), default="all")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--assets-root", type=Path, default=None, help="Server root (e.g. /media/.../xyl/drivesense)")
    p.add_argument("--v3-run-dir", type=Path, default=None, help="Completed V3 showcase run directory")
    p.add_argument("--bdd-root", type=Path, default=None)
    p.add_argument("--split-policy", type=Path, default=None)
    p.add_argument("--yolo-data-yaml", type=Path, default=None)
    p.add_argument("--yolo11n", type=Path, default=None)
    p.add_argument("--yolo11l", type=Path, default=None)
    p.add_argument("--rtdetr-l", type=Path, default=None)
    p.add_argument("--dinov2-checkpoint", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--yolo11l-resolution", type=int, default=1280)
    p.add_argument("--yolo11l-batch", type=int, default=12)
    p.add_argument("--yolo11l-epochs", type=int, default=55)
    p.add_argument("--rtdetr-resolution", type=int, default=960)
    p.add_argument("--rtdetr-batch", type=int, default=12)
    p.add_argument("--rtdetr-epochs", type=int, default=45)
    p.add_argument("--ood-members", type=int, default=5)
    p.add_argument("--ood-epochs", type=int, default=25)
    p.add_argument("--social-epochs", type=int, default=60)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-free-mib", type=int, default=16000)
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument("--skip-yolo11l", action="store_true")
    p.add_argument("--skip-rtdetr", action="store_true")
    p.add_argument("--auto-download-pretrained", action="store_true", default=True)
    p.add_argument("--no-auto-download-pretrained", dest="auto_download_pretrained", action="store_false")
    p.add_argument("--recovery-sweep", action="store_true", help="Add S6 heuristic recovery IoU controls")
    p.add_argument("--force", action="store_true", help="Revisit stages, retaining compatible checkpoints and caches")
    p.add_argument("--internal-rtdetr-nondet", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--internal-resume", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.internal_rtdetr_nondet:
        _run_internal_rtdetr_nondet(args)
        return 0
    return int(bool(execute_v4_campaign(args)["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
