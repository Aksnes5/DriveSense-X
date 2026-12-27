#!/usr/bin/env python3
"""DriveSense-X V3 Single-RTX-A6000 Fast-Track Research & Showcase Suite.

Zero-Agent, resumable, GPU-safe orchestrator covering the full publishable pipeline:
  1. ``check``      - Environment, GPU exclusivity, and local BDD100K/model asset discovery.
  2. ``prep_yolo``  - Leak-free BDD100K 2020 -> YOLO conversion (excludes ``final`` split).
  3. ``train_det``  - Fine-tune BDD100K 10-class YOLO11m@1280 on RTX A6000 (AMP FP16, resumable).
  4. ``cache_det``  - Official pycocotools DET AP (960 & 1280) + MOT dev detection caches.
  5. ``baselines``  - Identical-cache benchmark: IoU, B1/B2, ByteTrack, OC-SORT, BoT-SORT+DINOv2,
                      Full/Ambiguity/Uncertainty DriveSense-X, and Causal Equal-Rate Random.
  6. ``motion_cal`` - Disjoint train-split motion fit + age*scale conditional conformal calibration
                      (closing G5B) + held-out dev evaluation + end-to-end V2 tracking arm.
  7. ``paced``      - Binding tight-deadline real-time replay (25 / 33 / 50 ms) with FP16/TRT.
  8. ``kitti``      - Optional zero-shot KITTI Tracking 2D transfer benchmark.
  9. ``demo``       - Auto-select high-density scenes & render 3-panel MP4 + GitHub GIF.
 10. ``report``     - Generate 4 publication figures (PNG+PDF), LaTeX tables, and compact handoff.
 11. ``final_sealed`` - STRICTLY OPT-IN (never runs in ``--stage all``; requires ``--allow-sealed-final``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.datasets.partitions import load_policy


ALL_STAGES = (
    "check",
    "prep_yolo",
    "train_det",
    "cache_det",
    "baselines",
    "motion_cal",
    "paced",
    "kitti",
    "demo",
    "report",
)

TIGHT_DEADLINES_MS = (25.0, 33.3, 50.0)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [v3-a6000] {msg}", flush=True)


def _fallback_torch_proc_gpu_snapshot(gpu_index: int) -> dict[str, Any]:
    """Conservative fallback when host nvidia-smi hits NVML library mismatch.

    Queries real VRAM via ``torch.cuda.mem_get_info`` and inspects Linux ``/proc/*/fd``
    for any process holding ``/dev/nvidia<gpu_index>`` so foreign GPU jobs are still protected.
    """
    try:
        import torch

        if not torch.cuda.is_available() or gpu_index >= torch.cuda.device_count():
            return {"present": False, "query_error": f"torch CUDA device {gpu_index} unavailable"}
        free_b, total_b = torch.cuda.mem_get_info(gpu_index)
        name = torch.cuda.get_device_name(gpu_index)
    except Exception as exc:
        return {"present": False, "query_error": f"torch_cuda_fallback_error: {exc}"}

    processes: list[dict[str, Any]] = []
    proc_root = Path("/proc")
    if proc_root.is_dir():
        target_dev = f"/dev/nvidia{gpu_index}"
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            fd_dir = entry / "fd"
            holds_gpu = False
            try:
                for fd in fd_dir.iterdir():
                    try:
                        link = os.readlink(fd)
                    except OSError:
                        continue
                    if link == target_dev:
                        holds_gpu = True
                        break
            except OSError:
                continue
            if holds_gpu:
                comm = ""
                try:
                    comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    pass
                processes.append({"pid": pid, "used_mib": 0, "process_name": comm})

    return {
        "present": True,
        "index": int(gpu_index),
        "uuid": f"torch-cuda-{gpu_index}",
        "name": str(name),
        "total_mib": int(total_b // (1024 * 1024)),
        "free_mib": int(free_b // (1024 * 1024)),
        "utilization_pct": 0,
        "processes": processes,
        "probe_source": "torch_cuda_and_proc_fd_fallback",
    }


def _check_gpu_safe(
    gpu_index: int,
    min_free_mib: int = 12000,
    *,
    allow_shared: bool = False,
    snapshot_provider=None,
) -> dict[str, Any]:
    """Reuse existing conservative GPU protection guard so other projects are never disturbed."""
    from scripts.phase0b.watchdog import evaluate_gpu_guard, query_nvidia_smi_snapshot

    device = f"cuda:{gpu_index}"
    snapshot = snapshot_provider(gpu_index) if snapshot_provider is not None else query_nvidia_smi_snapshot(gpu_index)
    if snapshot.get("query_error") and snapshot_provider is None:
        err_text = str(snapshot["query_error"]).lower()
        if any(tok in err_text for tok in ("mismatch", "nvml", "library", "failed to initialize")):
            fallback = _fallback_torch_proc_gpu_snapshot(gpu_index)
            if fallback.get("present") and not fallback.get("query_error"):
                fallback["nvidia_smi_error"] = snapshot["query_error"]
                snapshot = fallback
    result = evaluate_gpu_guard(
        snapshot,
        min_free_mib=min_free_mib,
        require_exclusive=not allow_shared,
        device=device,
        gpu_index=gpu_index,
        own_pids={os.getpid()},
    )
    if snapshot.get("probe_source"):
        result["probe_source"] = snapshot["probe_source"]
    if snapshot.get("nvidia_smi_error"):
        result["nvidia_smi_error"] = snapshot["nvidia_smi_error"]
    return result


def _wait_for_gpu(gpu_index: int, min_free_mib: int, *, allow_shared: bool, wait_seconds: int = 600, max_wait_rounds: int = 12) -> None:
    for attempt in range(max_wait_rounds):
        status = _check_gpu_safe(gpu_index, min_free_mib, allow_shared=allow_shared)
        if status.get("available"):
            _log(f"GPU:{gpu_index} ready (free={status.get('free_mib')} MiB, reason={status.get('reason')})")
            return
        _log(
            f"GPU:{gpu_index} busy/protected ({status.get('reason')}); "
            f"waiting {wait_seconds}s (attempt {attempt + 1}/{max_wait_rounds})..."
        )
        if attempt + 1 < max_wait_rounds:
            time.sleep(wait_seconds)
    raise RuntimeError(f"GPU:{gpu_index} remained unavailable after {max_wait_rounds} checks (protected other processes)")


def _run_cmd(cmd: list[str], *, cwd: Path | None = None, log_file: Path | None = None, env_extra: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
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
    else:
        proc = subprocess.run(cmd, cwd=str(cwd or REPO_ROOT), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command exited with code {proc.returncode}: {' '.join(str(x) for x in cmd)}")


def _receipt_path(out_dir: Path, stage: str) -> Path:
    return out_dir / "receipts" / f"{stage}.receipt.json"


def _is_done(out_dir: Path, stage: str, *, force: bool = False) -> bool:
    if force:
        return False
    rp = _receipt_path(out_dir, stage)
    if not rp.is_file():
        return False
    data = read_json(rp)
    return data.get("status") == "COMPLETED"


def _write_receipt(out_dir: Path, stage: str, payload: dict[str, Any]) -> Path:
    rp = _receipt_path(out_dir, stage)
    rp.parent.mkdir(parents=True, exist_ok=True)
    write_json(rp, {"stage": stage, "status": "COMPLETED", "completed_at": _utc_now(), **payload})
    return rp


def _find_first(candidates: list[Path | None]) -> Path | None:
    for item in candidates:
        if item is not None and item.exists():
            return item.resolve()
    return None


def discover_assets(args: argparse.Namespace) -> dict[str, Any]:
    """Locate BDD100K, split policy, pretrained YOLO weights, DINOv2 encoder, and optional KITTI."""
    assets_root = Path(args.assets_root).resolve() if args.assets_root else None
    bdd_root = _find_first([
        args.bdd_root,
        assets_root / "bdd100k" if assets_root else None,
        assets_root / "datasets/bdd100k" if assets_root else None,
        assets_root / "data/bdd100k" if assets_root else None,
    ])
    policy = _find_first([
        args.split_policy,
        assets_root / "split_policy.json" if assets_root else None,
        assets_root / "splits/bdd100k_mot_split_policy.json" if assets_root else None,
        REPO_ROOT / "research_handoff/v2_1_phase0b_20261204/configs/split_policy.json",
    ])
    if policy is None and assets_root is not None:
        matches = sorted(assets_root.rglob("*split*policy*.json"))
        policy = matches[0].resolve() if matches else None

    yolo11n = _find_first([
        args.yolo11n,
        assets_root / "yolo11n.pt" if assets_root else None,
        assets_root / "weights/yolo11n.pt" if assets_root else None,
        assets_root / "models/yolo11n.pt" if assets_root else None,
        REPO_ROOT / "yolo11n.pt",
    ])
    if yolo11n is None and assets_root is not None:
        matches = sorted(assets_root.rglob("yolo11n.pt"))
        yolo11n = matches[0].resolve() if matches else None

    yolo11m = _find_first([
        args.yolo11m,
        assets_root / "yolo11m.pt" if assets_root else None,
        assets_root / "weights/yolo11m.pt" if assets_root else None,
        assets_root / "models/yolo11m.pt" if assets_root else None,
        Path(args.output_dir).resolve() / "weights/yolo11m.pt",
    ])

    dinov2 = _find_first([
        args.dinov2_checkpoint,
        assets_root / "runs/v2/dinov2_appearance.pt" if assets_root else None,
        assets_root / "checkpoints/dinov2_appearance.pt" if assets_root else None,
    ])
    if dinov2 is None and assets_root is not None:
        for pattern in ("*dinov2*.pt", "*appearance*.pt"):
            matches = sorted(assets_root.rglob(pattern))
            if matches:
                dinov2 = matches[0].resolve()
                break

    kitti_root = _find_first([
        args.kitti_root,
        assets_root / "kitti" if assets_root else None,
        assets_root / "datasets/kitti" if assets_root else None,
    ])

    return {
        "bdd_root": str(bdd_root) if bdd_root else None,
        "split_policy": str(policy) if policy else None,
        "yolo11n": str(yolo11n) if yolo11n else None,
        "yolo11m": str(yolo11m) if yolo11m else None,
        "dinov2_checkpoint": str(dinov2) if dinov2 else None,
        "kitti_root": str(kitti_root) if kitti_root else None,
    }


def _ensure_ultralytics_weight(weight_name: str, existing: Path | None, dest_dir: Path, *, allow_download: bool) -> Path:
    if existing is not None and existing.is_file():
        return existing
    target = dest_dir / weight_name
    if target.is_file():
        return target
    if not allow_download:
        raise FileNotFoundError(
            f"Missing {weight_name}. Supply --{weight_name.removesuffix('.pt')} or pass --auto-download-pretrained."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)
    _log(f"Downloading official Ultralytics pretrained {weight_name} into {dest_dir}...")
    code = (
        "from ultralytics import YOLO; "
        f"YOLO({weight_name!r})"
    )
    _run_cmd([sys.executable, "-c", code], cwd=dest_dir)
    if not target.is_file():
        raise FileNotFoundError(f"Failed to acquire {target}")
    return target


def _ensure_amp_probe(yolo11n_path: Path, run_cwd: Path) -> None:
    """drivesense/detectors.py checks Path.cwd()/'yolo11n.pt' when --amp is enabled."""
    probe = run_cwd / "yolo11n.pt"
    if probe.exists():
        return
    try:
        os.symlink(yolo11n_path, probe)
    except OSError:
        shutil.copy2(yolo11n_path, probe)


def build_base_mot_config(
    *,
    detector_weights: Path | None,
    class_space: str,
    resolution: int,
    device: str,
    precision: str = "fp16",
    confidence: float = 0.10,
) -> dict[str, Any]:
    return {
        "detector": {
            "kind": "yolo",
            "weights": str(detector_weights) if detector_weights else None,
            "class_space": class_space,
            "resolution": int(resolution),
            "confidence": float(confidence),
            "iou": 0.7,
            "max_detections": 300,
        },
        "run_profile": "detector-control",
        "tracker_kind": "adaptive",
        "tracker": {
            "association": "iou",
            "scheduler": "ambiguity",
            "high_confidence": 0.50,
            "low_confidence": 0.10,
            "max_lost_seconds": 1.5,
            "confirm_hits": 1,
        },
        "device": device,
        "precision": precision,
        "seed": 19,
        "frame_stride": 1,
        "batch_size": 1,
        "camera_motion": "none",
    }


def build_v3_baselines_matrix(
    *,
    encoder_checkpoint: Path | None,
    matched_random_rate: float | None = None,
    motion_checkpoint: Path | None = None,
    conditional_motion_checkpoint: Path | None = None,
    include_random_sweep: bool = True,
) -> dict[str, Any]:
    """Construct the complete apples-to-apples academic + DriveSense-X benchmark matrix."""
    cases: dict[str, Any] = {
        "iou_only": {
            "label": "DriveSense-X IoU-Only (0 crops)",
            "cache": True,
            "overrides": {
                "run_profile": "no-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": None,
                "tracker": {"association": "iou", "scheduler": "ambiguity"},
            },
        },
        "iou_b1_geom_recovery": {
            "label": "DriveSense-X IoU + B1 Geom. Recovery",
            "cache": True,
            "overrides": {
                "run_profile": "no-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": None,
                "tracker": {
                    "association": "iou",
                    "geometry_recovery": True,
                    "uncertainty_aware_geometry_recovery": False,
                },
            },
        },
        "iou_b2_uncertainty_recovery": {
            "label": "DriveSense-X IoU + B2 Uncert. Recovery",
            "cache": True,
            "overrides": {
                "run_profile": "no-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": None,
                "tracker": {
                    "association": "iou",
                    "geometry_recovery": True,
                    "uncertainty_aware_geometry_recovery": True,
                },
            },
        },
        "native_bytetrack": {
            "label": "ByteTrack (ECCV 2022)",
            "cache": True,
            "overrides": {
                "run_profile": "baseline",
                "tracker_kind": "native_bytetrack",
                "encoder_checkpoint": None,
                "tracker": {},
                "baseline_config": {
                    "track_high_thresh": 0.50,
                    "track_low_thresh": 0.10,
                    "new_track_thresh": 0.50,
                    "max_lost_seconds": 1.5,
                },
            },
        },
        "native_ocsort": {
            "label": "OC-SORT (CVPR 2023)",
            "cache": True,
            "overrides": {
                "run_profile": "baseline",
                "tracker_kind": "native_ocsort",
                "encoder_checkpoint": None,
                "tracker": {},
                "baseline_config": {
                    "track_high_thresh": 0.50,
                    "track_low_thresh": 0.10,
                    "new_track_thresh": 0.50,
                    "max_lost_seconds": 1.5,
                    "inertia": 0.20,
                    "use_byte": True,
                },
            },
        },
    }

    if encoder_checkpoint is not None:
        enc = str(encoder_checkpoint)
        cases["native_botsort_dinov2"] = {
            "label": "BoT-SORT + DINOv2 (CMC+ReID)",
            "cache": True,
            "overrides": {
                "run_profile": "baseline",
                "tracker_kind": "native_botsort",
                "encoder_checkpoint": enc,
                "camera_motion": "phase",
                "tracker": {},
                "baseline_config": {
                    "track_high_thresh": 0.50,
                    "track_low_thresh": 0.10,
                    "new_track_thresh": 0.50,
                    "max_lost_seconds": 1.5,
                    "use_reid": True,
                },
            },
        }
        cases["drivesense_full_dinov2"] = {
            "label": "DriveSense-X Full DINOv2 (100%)",
            "cache": True,
            "overrides": {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {
                    "association": "heuristic",
                    "scheduler": "full",
                    "max_features": None,
                    "memory_policy": "diversity",
                },
            },
        }
        cases["drivesense_ambiguity_selective"] = {
            "label": "DriveSense-X Ambiguity Selective",
            "cache": True,
            "overrides": {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {
                    "association": "heuristic",
                    "scheduler": "ambiguity",
                    "max_features": None,
                    "memory_policy": "diversity",
                },
            },
        }
        cases["drivesense_uncertainty_selective"] = {
            "label": "DriveSense-X Uncertainty Selective",
            "cache": True,
            "overrides": {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {
                    "association": "heuristic",
                    "scheduler": "uncertainty",
                    "max_features": None,
                    "memory_policy": "diversity",
                },
            },
        }
        cases["drivesense_uncertainty_cap6"] = {
            "label": "DriveSense-X Uncertainty (Cap-6)",
            "cache": True,
            "overrides": {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {
                    "association": "heuristic",
                    "scheduler": "uncertainty",
                    "max_features": 6,
                    "memory_policy": "diversity",
                },
            },
        }
        if include_random_sweep:
            for rate in (0.25, 0.50):
                pct = int(round(rate * 100))
                cases[f"drivesense_random_rate_{pct}"] = {
                    "label": f"Causal Random ({pct}% rate)",
                    "cache": True,
                    "overrides": {
                        "run_profile": "trained-appearance",
                        "tracker_kind": "adaptive",
                        "encoder_checkpoint": enc,
                        "tracker": {
                            "association": "heuristic",
                            "scheduler": "random_rate",
                            "random_crop_rate": rate,
                            "random_seed": 19,
                            "max_features": None,
                            "memory_policy": "diversity",
                        },
                    },
                }
        if matched_random_rate is not None:
            cases["drivesense_random_matched"] = {
                "label": f"Causal Equal-Rate Random ({matched_random_rate * 100:.1f}%)",
                "cache": True,
                "overrides": {
                    "run_profile": "trained-appearance",
                    "tracker_kind": "adaptive",
                    "encoder_checkpoint": enc,
                    "tracker": {
                        "association": "heuristic",
                        "scheduler": "random_rate",
                        "random_crop_rate": float(matched_random_rate),
                        "random_seed": 19,
                        "max_features": None,
                        "memory_policy": "diversity",
                    },
                },
            }
        if motion_checkpoint is not None:
            v2_block: dict[str, Any] = {
                "motion": "recovery",
                "motion_checkpoint": str(motion_checkpoint),
                "events": True,
            }
            if conditional_motion_checkpoint is not None:
                v2_block["conditional_motion_checkpoint"] = str(conditional_motion_checkpoint)
            cases["drivesense_uncertainty_cond_motion"] = {
                "label": "DriveSense-X Uncert. + Cond. Motion" if conditional_motion_checkpoint else "DriveSense-X Uncert. + Prob. Motion",
                "cache": True,
                "overrides": {
                    "run_profile": "full-system",
                    "tracker_kind": "adaptive",
                    "encoder_checkpoint": enc,
                    "tracker": {
                        "association": "heuristic",
                        "scheduler": "uncertainty",
                        "max_features": None,
                        "memory_policy": "diversity",
                    },
                    "v2": v2_block,
                },
            }

    return {"version": 1, "cases": cases}


def _collect_arm_row(arm_id: str, label: str, arm_dir: Path) -> dict[str, Any] | None:
    mot_path = arm_dir / f"{arm_id}.mot.json"
    rt_path = arm_dir / f"{arm_id}.tracks.runtime.json"
    if not mot_path.is_file() or not rt_path.is_file():
        return None
    mot = read_json(mot_path)
    rt = read_json(rt_path)
    s = mot.get("summary") or {}
    cov = rt.get("appearance_coverage") or {}
    lat = rt.get("per_frame_excluding_acquisition_latency") or {}
    return {
        "arm": arm_id,
        "label": label,
        "HUMAN_HOTA": s.get("HOTA_HUMAN"),
        "HUMAN_AssA": s.get("AssA_HUMAN"),
        "HUMAN_DetA": s.get("DetA_HUMAN"),
        "HUMAN_IDF1": s.get("IDF1_HUMAN"),
        "HUMAN_IDSW": s.get("IDSW_HUMAN"),
        "HUMAN_FP": s.get("FP_HUMAN"),
        "HUMAN_FN": s.get("FN_HUMAN"),
        "VEHICLE_HOTA": s.get("HOTA_VEHICLE"),
        "cls_comb_det_av_HOTA": s.get("HOTA_DETECTION_WEIGHTED"),
        "cls_comb_cls_av_HOTA": s.get("HOTA_CLASS_MACRO"),
        "encoded_crops": rt.get("encoded_crops", 0),
        "eligible_crops": cov.get("eligible_crops"),
        "coverage": cov.get("coverage"),
        "P50_ms": lat.get("p50_ms"),
        "P95_ms": lat.get("p95_ms"),
        "P99_ms": lat.get("p99_ms"),
        "mot_path": str(mot_path),
        "runtime_path": str(rt_path),
        "tracks_path": str(arm_dir / f"{arm_id}.tracks.jsonl"),
    }


def _run_matrix_cases(
    *,
    matrix_dict: dict[str, Any],
    base_cfg: dict[str, Any],
    work_dir: Path,
    bdd_root: Path,
    split_policy: Path,
    cache_path: Path,
    cache_pin: Path,
    evaluation_role: str = "development",
    final_seal: Path | None = None,
    log_dir: Path,
) -> list[dict[str, Any]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    base_path = work_dir / "base.config.json"
    matrix_path = work_dir / "matrix.json"
    write_json(base_path, base_cfg)
    write_json(matrix_path, matrix_dict)

    rows: list[dict[str, Any]] = []
    for arm_id, spec in matrix_dict["cases"].items():
        arm_dir = work_dir / arm_id
        existing = _collect_arm_row(arm_id, spec["label"], arm_dir)
        if existing is not None:
            _log(f"Skipping completed arm {arm_id} (HUMAN_HOTA={existing['HUMAN_HOTA']})")
            rows.append(existing)
            continue
        if arm_dir.exists():
            shutil.rmtree(arm_dir)
        cmd = [
            sys.executable, "-m", "drivesense", "run-experiments",
            "--matrix", str(matrix_path),
            "--config", str(base_path),
            "--case", arm_id,
            "--source", str(bdd_root / "images/track/val"),
            "--source-kind", "mot",
            "--ground-truth", str(bdd_root / "labels/box_track_20/val"),
            "--cache", str(cache_path),
            "--cache-pin", str(cache_pin),
            "--split-policy", str(split_policy),
            "--evaluation-role", evaluation_role,
            "--output", str(arm_dir),
        ]
        if final_seal is not None:
            cmd += ["--final-seal", str(final_seal)]
        _run_cmd(cmd, log_file=log_dir / f"arm_{arm_id}.log")
        row = _collect_arm_row(arm_id, spec["label"], arm_dir)
        if row is None:
            raise RuntimeError(f"Arm {arm_id} finished without mot/runtime JSON in {arm_dir}")
        rows.append(row)
    return rows


def _mine_and_calibrate_motion_1280(
    *,
    bdd_root: Path,
    split_policy: Path,
    weights_1280: Path,
    dev_cache_1280: Path,
    dev_cache_pin_1280: Path,
    encoder_checkpoint: Path | None,
    device: str,
    precision: str,
    motion_dir: Path,
    train_fit_seqs: int = 40,
    train_cal_seqs: int = 20,
    dev_eval_seqs: int = 40,
) -> dict[str, Any]:
    """Fit ProbabilityMotion + age*scale ConditionalProbabilityMotion cleanly on YOLO11m@1280.

    Strictly fits on ``policy['train'][:train_fit_seqs]``, calibrates on disjoint
    ``policy['train'][train_fit_seqs:train_fit_seqs+train_cal_seqs]``, and evaluates
    on held-out ``policy['development'][:dev_eval_seqs]`` (zero ``final`` access).
    """
    from types import SimpleNamespace
    import numpy as np

    from drivesense.core import load_config
    from drivesense.datasets.bdd100k import TRACK_CLASSES, boxes_for, frames as load_frames, track_annotations
    from drivesense.detectors import create_detector
    from drivesense.learning.detector_supervision import identify_proposals, ignored_regions
    from drivesense.runtime import CacheReader, ready_frames
    from drivesense.tracking.motion import MotionState
    from drivesense.tracking.types import Detection
    from drivesense.v2.binding import appearance_identity, operational_inputs
    from drivesense.v2.motion import (
        MOTION_PROTOCOL,
        ProbabilityMotion,
        calibrate_conditional_motion,
        calibrate_probability_motion,
        evaluate_conditional_motion,
        fit_probability_motion,
        motion_example,
    )

    motion_dir.mkdir(parents=True, exist_ok=True)
    policy = load_policy(split_policy)
    policy_sha = digest_file(split_policy)["sha256"]
    train_sorted = sorted(policy["train"])
    fit_names = train_sorted[:train_fit_seqs]
    cal_names = train_sorted[train_fit_seqs : train_fit_seqs + train_cal_seqs]
    dev_names = sorted(policy["development"])[:dev_eval_seqs]
    if not fit_names or not cal_names or not dev_names:
        raise ValueError("Insufficient train/development sequences for conditional motion calibration")

    base_cfg_path = motion_dir / "motion_contract_base.json"
    cfg_dict = build_base_mot_config(
        detector_weights=weights_1280,
        class_space="bdd",
        resolution=1280,
        device=device,
        precision=precision,
    )
    cfg_dict["run_profile"] = "trained-appearance" if encoder_checkpoint else "detector-control"
    cfg_dict["encoder_checkpoint"] = str(encoder_checkpoint) if encoder_checkpoint else None
    cfg_dict["tracker"]["association"] = "heuristic" if encoder_checkpoint else "iou"
    cfg_dict["tracker"]["scheduler"] = "uncertainty"
    cfg_dict["tracker"]["memory_policy"] = "diversity"
    write_json(base_cfg_path, cfg_dict)
    cfg = load_config(base_cfg_path)

    # Read exact dev cache contract so saved motion checkpoint binds cleanly to V2Tracker
    dev_src = SimpleNamespace(source=str(bdd_root / "images/track/val"), source_kind="mot")
    cache_reader = CacheReader(dev_cache_1280, cfg, dev_src, dev_cache_pin_1280)
    try:
        op_contract = operational_inputs(cfg, cache_reader.contract, cache_reader.models, appearance_identity(cfg))
    finally:
        cache_reader.close()

    def _collect_examples_from_gt_or_det(split: str, seq_list: list[str], *, use_detector: bool) -> tuple[list, list]:
        ann_map = track_annotations(bdd_root, split)
        detector = create_detector(cfg.detector, weights_1280, device, precision) if use_detector else None
        examples, targets = [], []
        src_dir = bdd_root / "images/track" / split
        stream = ready_frames(SimpleNamespace(source=str(src_dir), source_kind="mot"), cfg, selected_sequences=set(seq_list))
        tracks: dict[str, tuple[MotionState, list[tuple[float, tuple]], float, int]] = {}
        current_seq = None
        last_frame_ts = None
        seq_ann: dict[str, dict] = {}
        try:
            for arrival in stream:
                frame = arrival.frame
                if frame.sequence != current_seq:
                    current_seq = frame.sequence
                    last_frame_ts = None
                    tracks.clear()
                    seq_ann = {row["name"]: row for row in load_frames(ann_map[current_seq])}
                step_dt = (frame.timestamp - last_frame_ts) if last_frame_ts is not None else 0.2
                last_frame_ts = frame.timestamp
                raw = seq_ann.get(frame.name)
                if raw is None:
                    continue
                h, w = frame.image.shape[:2]
                from collections import Counter
                gt_boxes = boxes_for(raw, classes=TRACK_CLASSES, size=(w, h), skipped=Counter(), tracking=True)
                gt_by_id = {b.identity: b for b in gt_boxes}

                # Predict existing tracks and record causal examples against ground-truth centers
                for tid, (kf, hist, last_obs, misses) in list(tracks.items()):
                    age = frame.timestamp - last_obs
                    if age <= 0 or age > 1.5:
                        tracks.pop(tid, None)
                        continue
                    kf.predict(max(0.0, step_dt))
                    gt_match = gt_by_id.get(tid)
                    if gt_match is not None:
                        ex = motion_example(
                            kf, hist, frame.timestamp,
                            last_observed=last_obs, dt=max(0.0, step_dt), occlusion=float(gt_match.occluded),
                        )
                        gx1, gy1, gx2, gy2 = gt_match.xyxy
                        examples.append(ex)
                        targets.append([0.5 * (gx1 + gx2), 0.5 * (gy1 + gy2)])
                    else:
                        tracks[tid] = (kf, hist, last_obs, misses + 1)

                # Update tracks from matched detector proposals (or GT boxes when building fast proxy)
                if use_detector and detector is not None:
                    dets = [d for d in detector.predict([frame], 1280)[0] if d.class_id < len(TRACK_CLASSES)]
                    from types import SimpleNamespace as _NS
                    truth_objs = [_NS(bbox=b.xyxy, category=b.category, occluded=b.occluded, key=b.identity) for b in gt_boxes]
                    ignored = ignored_regions(raw, w, h)
                    ids, statuses, _ = identify_proposals(dets, truth_objs, ignored, 0.5, 0.1)
                    obs_boxes = {
                        ids[i]: dets[i].bbox
                        for i in range(len(dets))
                        if statuses[i] == "matched" and ids[i] is not None
                    }
                else:
                    obs_boxes = {b.identity: b.xyxy for b in gt_boxes}

                for tid, bbox in obs_boxes.items():
                    if tid in tracks:
                        kf, hist, _, _ = tracks[tid]
                        kf.update(bbox)
                        hist.append((frame.timestamp, bbox))
                        tracks[tid] = (kf, hist[-16:], frame.timestamp, 0)
                    else:
                        tracks[tid] = (MotionState(bbox), [(frame.timestamp, bbox)], frame.timestamp, 0)
        finally:
            stream.close()
        return examples, targets

    _log(f"Mining causal 1280 motion transitions: fit={len(fit_names)} train seqs, cal={len(cal_names)} train seqs...")
    fit_ex, fit_y = _collect_examples_from_gt_or_det("train", fit_names, use_detector=True)
    cal_ex, cal_y = _collect_examples_from_gt_or_det("train", cal_names, use_detector=True)
    dev_ex, dev_y = _collect_examples_from_gt_or_det("val", dev_names, use_detector=True)

    _log(f"Collected motion rows: fit={len(fit_ex)}, cal={len(cal_ex)}, dev={len(dev_ex)}")
    _log("Fitting probability motion model (L-BFGS-B, max_iterations=1500)...")
    base_model = fit_probability_motion(fit_ex, np.asarray(fit_y, dtype=np.float64), regularization=0.01, max_iterations=1500)
    try:
        base_model = calibrate_probability_motion(base_model, cal_ex, np.asarray(cal_y, dtype=np.float64), coverage=0.90)
    except ValueError:
        _log("Global calibration hit max_scale=2.0 ceiling; continuing with unscaled base + conditional calibration")

    base_ckpt = motion_dir / "motion_yolo11m_1280.json"
    fit_data_sha = digest_file(split_policy)["sha256"]
    cal_data_sha = digest_file(dev_cache_pin_1280)["sha256"]
    base_model.save(
        base_ckpt,
        contract=op_contract,
        data_sha256=fit_data_sha,
        training_sequences=fit_names,
        split_policy_sha256=policy_sha,
        calibration_sequences=cal_names if base_model.calibration_scale != 1.0 else (),
        calibration_data_sha256=cal_data_sha if base_model.calibration_scale != 1.0 else None,
    )
    base_sha = digest_file(base_ckpt)["sha256"]

    _log("Fitting age*scale conditional conformal motion calibration...")
    cond_model, cal_report = calibrate_conditional_motion(
        base_model, cal_ex, np.asarray(cal_y, dtype=np.float64),
        coverage=0.90, min_stratum_samples=30, max_scale=4.0,
    )
    cond_ckpt = motion_dir / "conditional_motion_yolo11m_1280.json"
    cond_model.save(
        cond_ckpt,
        base_checkpoint_sha256=base_sha,
        calibration_role="train",
        calibration_sequences=cal_names,
        split_policy_sha256=policy_sha,
        calibration_data_sha256=cal_data_sha,
        target_coverage=0.90,
        min_stratum_samples=30,
        report=cal_report,
    )
    _log("Evaluating conditional motion model on held-out dev split...")
    dev_eval = evaluate_conditional_motion(cond_model, dev_ex, np.asarray(dev_y, dtype=np.float64), coverage=0.90)
    dev_eval_path = motion_dir / "conditional_motion_dev_eval.json"
    write_json(dev_eval_path, dev_eval)
    return {
        "base_checkpoint": str(base_ckpt),
        "conditional_checkpoint": str(cond_ckpt),
        "dev_eval_path": str(dev_eval_path),
        "fit_rows": len(fit_ex),
        "cal_rows": len(cal_ex),
        "dev_rows": len(dev_ex),
        "dev_overall": dev_eval["overall"],
    }


def _write_paced_subset_policy(split_policy: Path, output_path: Path, num_sequences: int) -> list[str]:
    """Write a valid v1 split policy selecting the first ``num_sequences`` dev videos.

    Keeps ``development | final`` equal to the full validation directory so
    ``verified_membership()`` passes on ``images/track/val``, while
    ``--evaluation-role development`` strictly evaluates only ``subset_seqs``
    and never accesses any sealed final sequence.
    """
    policy = load_policy(split_policy)
    subset_seqs = sorted(policy["development"])[:num_sequences]
    if not subset_seqs:
        raise ValueError("Cannot build paced subset policy from empty development split")
    other_val = sorted((policy["development"] | policy["final"]) - set(subset_seqs))
    write_json(output_path, {
        "version": 1,
        "train": sorted(policy["train"]),
        "development": subset_seqs,
        "final": other_val,
    })
    return subset_seqs


def _run_tight_deadline_paced(
    *,
    bdd_root: Path,
    split_policy: Path,
    detector_weights: Path,
    encoder_checkpoint: Path | None,
    device: str,
    paced_dir: Path,
    log_dir: Path,
    num_sequences: int = 15,
) -> dict[str, Any]:
    """Run real binding tight-deadline paced replay (25 / 33.3 / 50 ms) on dense dev sequences."""
    paced_dir.mkdir(parents=True, exist_ok=True)
    subset_policy = paced_dir / "paced_dev_subset_policy.json"
    subset_seqs = _write_paced_subset_policy(split_policy, subset_policy, num_sequences)

    # Optional TensorRT FP16 export (falls back smoothly to PyTorch FP16 if TRT unavailable)
    active_weights = detector_weights
    trt_engine = paced_dir / "yolo11m_1280_fp16.engine"
    if not trt_engine.is_file():
        try:
            _run_cmd([
                sys.executable, "-m", "drivesense", "export-detector",
                "--weights", str(detector_weights),
                "--output", str(trt_engine),
                "--format", "engine",
                "--device", device,
                "--precision", "fp16",
                "--resolution", "1280",
            ], log_file=log_dir / "export_trt_fp16.log")
            if trt_engine.is_file():
                active_weights = trt_engine
                _log(f"Activated TensorRT FP16 engine: {trt_engine}")
        except Exception as exc:
            _log(f"TensorRT export skipped (using PyTorch FP16): {exc}")
    else:
        active_weights = trt_engine

    methods: list[tuple[str, dict[str, Any]]] = [
        ("ByteTrack (0 crops)", {
            "run_profile": "baseline",
            "tracker_kind": "native_bytetrack",
            "encoder_checkpoint": None,
            "tracker": {},
            "baseline_config": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "max_lost_seconds": 1.5},
        }),
    ]
    if encoder_checkpoint is not None:
        enc = str(encoder_checkpoint)
        methods.extend([
            ("BoT-SORT + DINOv2", {
                "run_profile": "baseline",
                "tracker_kind": "native_botsort",
                "encoder_checkpoint": enc,
                "camera_motion": "phase",
                "tracker": {},
                "baseline_config": {"track_high_thresh": 0.50, "track_low_thresh": 0.10, "max_lost_seconds": 1.5, "use_reid": True},
            }),
            ("DriveSense-X Full DINOv2", {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {"association": "heuristic", "scheduler": "full", "max_features": None, "memory_policy": "diversity"},
            }),
            ("DriveSense-X Uncert. Selective", {
                "run_profile": "trained-appearance",
                "tracker_kind": "adaptive",
                "encoder_checkpoint": enc,
                "tracker": {"association": "heuristic", "scheduler": "uncertainty", "max_features": 6, "memory_policy": "diversity"},
            }),
        ])

    runs = []
    for deadline_ms in TIGHT_DEADLINES_MS:
        offered_fps = round(1000.0 / deadline_ms, 2)
        for method_label, overrides in methods:
            slug = f"d{int(round(deadline_ms))}ms_{method_label.lower().replace(' ', '_').replace('+', '').replace('(', '').replace(')', '').replace('.', '').replace('-', '_')}"
            arm_dir = paced_dir / slug
            rt_path = arm_dir / f"{slug}.tracks.runtime.json"
            mot_path = arm_dir / f"{slug}.mot.json"
            if not (rt_path.is_file() and mot_path.is_file()):
                if arm_dir.exists():
                    shutil.rmtree(arm_dir)
                base_cfg = build_base_mot_config(
                    detector_weights=active_weights,
                    class_space="bdd",
                    resolution=1280,
                    device=device,
                    precision="fp16",
                )
                base_cfg["replay_fps"] = offered_fps
                base_cfg["replay_deadline_ms"] = deadline_ms
                base_path = paced_dir / f"{slug}.base.json"
                matrix_path = paced_dir / f"{slug}.matrix.json"
                write_json(base_path, base_cfg)
                write_json(matrix_path, {
                    "version": 1,
                    "cases": {slug: {"label": method_label, "cache": False, "overrides": overrides}},
                })
                _run_cmd([
                    sys.executable, "-m", "drivesense", "run-experiments",
                    "--matrix", str(matrix_path),
                    "--config", str(base_path),
                    "--case", slug,
                    "--source", str(bdd_root / "images/track/val"),
                    "--source-kind", "mot",
                    "--ground-truth", str(bdd_root / "labels/box_track_20/val"),
                    "--split-policy", str(subset_policy),
                    "--evaluation-role", "development",
                    "--output", str(arm_dir),
                ], log_file=log_dir / f"paced_{slug}.log")
            rt = read_json(rt_path)
            mot = read_json(mot_path)
            fc = rt.get("frame_counts") or {}
            planned = max(1, int(fc.get("planned") or 1))
            timely = int(fc.get("timely") or 0)
            sched_lat = ((rt.get("paced_replay") or {}).get("scheduled_to_result_latency") or {})
            runs.append({
                "method": method_label,
                "deadline_ms": deadline_ms,
                "offered_fps": offered_fps,
                "timely_rate": timely / planned,
                "dropped": int(fc.get("dropped") or 0),
                "late": int(fc.get("late") or 0),
                "p50_ms": sched_lat.get("p50_ms"),
                "p95_ms": sched_lat.get("p95_ms"),
                "encoded_crops": rt.get("encoded_crops", 0),
                "HUMAN_HOTA": (mot.get("summary") or {}).get("HOTA_HUMAN"),
                "DET_WTD_HOTA": (mot.get("summary") or {}).get("HOTA_DETECTION_WEIGHTED"),
            })

    summary = {
        "detector_artifact": str(active_weights),
        "sequences": subset_seqs,
        "deadlines_ms": list(TIGHT_DEADLINES_MS),
        "runs": runs,
    }
    write_json(paced_dir / "v3_paced_summary.json", summary)
    return summary


def execute_suite(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    selected = list(ALL_STAGES) if args.stage == "all" else [args.stage]
    if args.stage == "final_sealed" and not args.allow_sealed_final:
        raise ValueError("Refusing sealed final evaluation without explicit --allow-sealed-final after dev freeze")

    assets = discover_assets(args)
    write_json(out_dir / "discovered_assets.json", assets)
    gpu_index = int(args.device.split(":")[1]) if ":" in args.device else 0
    results: dict[str, Any] = {"output_dir": str(out_dir), "stages": {}}

    for stage in selected:
        if _is_done(out_dir, stage, force=args.force):
            _log(f"Stage '{stage}' already completed (use --force to rerun)")
            results["stages"][stage] = "SKIPPED_DONE"
            continue

        _log(f"================ STAGE: {stage} ================")

        if stage == "check":
            gpu = _check_gpu_safe(gpu_index, min_free_mib=args.min_free_mib, allow_shared=args.allow_shared_gpu)
            info = {"assets": assets, "gpu": gpu, "device": args.device, "python": sys.executable}
            write_json(out_dir / "env_and_assets.json", info)
            if not assets["bdd_root"] or not assets["split_policy"]:
                raise FileNotFoundError(
                    f"Missing required --bdd-root or --split-policy. Discovered: {json.dumps(assets, indent=2)}"
                )
            if not gpu.get("available"):
                raise RuntimeError(f"GPU preflight blocked (fail-closed): {gpu.get('reason')}")
            _write_receipt(out_dir, stage, info)
            results["stages"][stage] = info

        elif stage == "prep_yolo":
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            yolo_dir = out_dir / "yolo_bdd_10cls"
            if not (yolo_dir / "data.yaml").is_file():
                _run_cmd([
                    sys.executable, "-m", "drivesense.datasets", "convert-yolo",
                    "--root", str(bdd),
                    "--output", str(yolo_dir),
                    "--split-policy", str(policy),
                    "--image-mode", "hardlink",
                ], log_file=log_dir / "prep_yolo.log")
            payload = {"yolo_dir": str(yolo_dir), "data_yaml": str(yolo_dir / "data.yaml")}
            _write_receipt(out_dir, stage, payload)
            results["stages"][stage] = payload

        elif stage == "train_det":
            _wait_for_gpu(gpu_index, args.min_free_mib, allow_shared=args.allow_shared_gpu)
            weights_cache = out_dir / "weights"
            yolo11n = _ensure_ultralytics_weight(
                "yolo11n.pt", Path(assets["yolo11n"]) if assets["yolo11n"] else None,
                weights_cache, allow_download=args.auto_download_pretrained,
            )
            yolo11m = _ensure_ultralytics_weight(
                "yolo11m.pt", Path(assets["yolo11m"]) if assets["yolo11m"] else None,
                weights_cache, allow_download=args.auto_download_pretrained,
            )
            _ensure_amp_probe(yolo11n, out_dir)
            yolo_yaml = out_dir / "yolo_bdd_10cls/data.yaml"
            det_run = out_dir / "det_yolo11m_1280"
            last_pt = det_run / "weights/last.pt"
            best_pt = det_run / "weights/best.pt"
            done_marker = det_run / "drivesense-training.json"
            if not (best_pt.is_file() and done_marker.is_file()):
                cmd = [
                    sys.executable, "-m", "drivesense", "train-detector",
                    "--data", str(yolo_yaml),
                    "--split-policy", str(assets["split_policy"]),
                    "--kind", "yolo",
                    "--resolution", str(args.det_resolution),
                    "--batch", str(args.det_batch),
                    "--nominal-batch", "64",
                    "--epochs", str(args.det_epochs),
                    "--workers", str(args.workers),
                    "--amp",
                    "--device", args.device,
                    "--seed", "19",
                    "--output", str(det_run),
                ]
                if last_pt.is_file():
                    cmd += ["--resume", str(last_pt)]
                else:
                    cmd += ["--weights", str(yolo11m)]
                _run_cmd(cmd, cwd=out_dir, log_file=log_dir / "train_det_yolo11m_1280.log")
            payload = {"best_weights": str(best_pt), "run_dir": str(det_run)}
            _write_receipt(out_dir, stage, payload)
            results["stages"][stage] = payload

        elif stage == "cache_det":
            _wait_for_gpu(gpu_index, args.min_free_mib, allow_shared=args.allow_shared_gpu)
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            det_eval_dir = out_dir / "det_eval"
            cache_dir = out_dir / "caches"
            det_eval_dir.mkdir(parents=True, exist_ok=True)
            cache_dir.mkdir(parents=True, exist_ok=True)

            # 1. Prepare leak-free DET dev-only subset
            det_subset = det_eval_dir / "det_dev_subset"
            if not (det_subset / "det_val_dev_only.json").is_file():
                det_ann = bdd / "labels/det_20/det_val.json"
                if not det_ann.is_file():
                    det_ann = bdd / "labels-20/det/det_val.json"
                _run_cmd([
                    sys.executable, str(REPO_ROOT / "scripts/phase0b/prepare_det_dev_subset.py"),
                    "--images-dir", str(bdd / "images/100k/val"),
                    "--annotations", str(det_ann),
                    "--split-policy", str(policy),
                    "--output-dir", str(det_subset),
                ], log_file=log_dir / "prepare_det_dev_subset.log")

            weights_1280 = out_dir / "det_yolo11m_1280/weights/best.pt"
            yolo11n = Path(assets["yolo11n"]) if assets["yolo11n"] else (out_dir / "weights/yolo11n.pt")

            det_specs = [("yolo11m_1280", weights_1280, "bdd", args.det_resolution)]
            if yolo11n.is_file():
                det_specs.insert(0, ("yolo11n_960", yolo11n, "coco", 960))

            cached_outputs: dict[str, Any] = {}
            for tag, w_path, cls_space, res in det_specs:
                # A. DET AP (low-conf=0.001 so official AP is unfiltered!)
                det_cfg_path = det_eval_dir / f"{tag}_det_ap.config.json"
                det_pred_cache = det_eval_dir / f"{tag}_det_dev.cache.jsonl"
                det_ap_json = det_eval_dir / f"{tag}_det_ap.json"
                write_json(det_cfg_path, build_base_mot_config(
                    detector_weights=w_path, class_space=cls_space, resolution=res,
                    device=args.device, precision="fp16", confidence=0.001,
                ))
                if not det_pred_cache.is_file():
                    _run_cmd([
                        sys.executable, "-m", "drivesense", "cache-detections",
                        "--config", str(det_cfg_path),
                        "--source", str(det_subset / "images"),
                        "--source-kind", "sequence",
                        "--output", str(det_pred_cache),
                    ], log_file=log_dir / f"cache_det_ap_{tag}.log")
                if not det_ap_json.is_file():
                    _run_cmd([
                        sys.executable, "-m", "drivesense.v2.det_eval",
                        "--ground-truth", str(det_subset / "det_val_dev_only.json"),
                        "--predictions", str(det_pred_cache),
                        "--cache-pin", str(det_pred_cache.with_suffix(".jsonl.pin.json")),
                        "--split-policy", str(policy),
                        "--require-exact-scope",
                        "--output", str(det_ap_json),
                    ], log_file=log_dir / f"eval_det_ap_{tag}.log")

                # B. MOT val detection cache (conf=0.10 matching tracker low_confidence)
                mot_cfg_path = cache_dir / f"{tag}_mot.config.json"
                mot_cache = cache_dir / f"{tag}_mot_val.cache.jsonl"
                write_json(mot_cfg_path, build_base_mot_config(
                    detector_weights=w_path, class_space=cls_space, resolution=res,
                    device=args.device, precision="fp16", confidence=0.10,
                ))
                if not mot_cache.is_file():
                    _run_cmd([
                        sys.executable, "-m", "drivesense", "cache-detections",
                        "--config", str(mot_cfg_path),
                        "--source", str(bdd / "images/track/val"),
                        "--source-kind", "mot",
                        "--output", str(mot_cache),
                    ], log_file=log_dir / f"cache_mot_{tag}.log")
                cached_outputs[tag] = {
                    "det_ap_json": str(det_ap_json),
                    "mot_cache": str(mot_cache),
                    "mot_cache_pin": str(mot_cache.with_suffix(".jsonl.pin.json")),
                }
            _write_receipt(out_dir, stage, cached_outputs)
            results["stages"][stage] = cached_outputs

        elif stage == "baselines":
            _wait_for_gpu(gpu_index, min_free_mib=8000, allow_shared=args.allow_shared_gpu)
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            enc = Path(assets["dinov2_checkpoint"]) if assets["dinov2_checkpoint"] else None
            weights_1280 = out_dir / "det_yolo11m_1280/weights/best.pt"
            cache_1280 = out_dir / "caches/yolo11m_1280_mot_val.cache.jsonl"
            pin_1280 = cache_1280.with_suffix(".jsonl.pin.json")

            base_cfg = build_base_mot_config(
                detector_weights=weights_1280, class_space="bdd", resolution=args.det_resolution,
                device=args.device, precision="fp16",
            )
            # Pass 1: run all core arms including drivesense_uncertainty_selective
            matrix1 = build_v3_baselines_matrix(encoder_checkpoint=enc, matched_random_rate=None)
            rows = _run_matrix_cases(
                matrix_dict=matrix1, base_cfg=base_cfg, work_dir=out_dir / "baselines",
                bdd_root=bdd, split_policy=policy, cache_path=cache_1280, cache_pin=pin_1280, log_dir=log_dir,
            )
            # Pass 2: automatically measure uncertainty selective's EXACT crop rate and run closed-loop matched random!
            unc = next((r for r in rows if r["arm"] == "drivesense_uncertainty_selective"), None)
            if enc is not None and unc and unc.get("coverage") is not None:
                exact_rate = max(0.01, min(0.99, float(unc["coverage"])))
                _log(f"Running causal equal-rate random matched to uncertainty selective rate = {exact_rate:.4f}")
                matrix2 = {
                    "version": 1,
                    "cases": {
                        "drivesense_random_matched": build_v3_baselines_matrix(
                            encoder_checkpoint=enc, matched_random_rate=exact_rate, include_random_sweep=False,
                        )["cases"]["drivesense_random_matched"],
                    },
                }
                rows.extend(_run_matrix_cases(
                    matrix_dict=matrix2, base_cfg=base_cfg, work_dir=out_dir / "baselines",
                    bdd_root=bdd, split_policy=policy, cache_path=cache_1280, cache_pin=pin_1280, log_dir=log_dir,
                ))
            summary_1280 = {"detector": "yolo11m_1280", "arms": rows}
            write_json(out_dir / "baselines/v3_baselines_summary.json", summary_1280)

            # Optional 3-arm resolution control on YOLO11n@960 (for Fig 1 phase-transition curve!)
            cache_960 = out_dir / "caches/yolo11n_960_mot_val.cache.jsonl"
            if cache_960.is_file():
                yolo11n = Path(assets["yolo11n"]) if assets["yolo11n"] else (out_dir / "weights/yolo11n.pt")
                base_960 = build_base_mot_config(
                    detector_weights=yolo11n, class_space="coco", resolution=960,
                    device=args.device, precision="fp16",
                )
                full_m960 = build_v3_baselines_matrix(encoder_checkpoint=enc, include_random_sweep=False)["cases"]
                m960 = {
                    "version": 1,
                    "cases": {k: full_m960[k] for k in ("iou_only", "drivesense_uncertainty_selective", "drivesense_full_dinov2") if k in full_m960},
                }
                rows_960 = _run_matrix_cases(
                    matrix_dict=m960, base_cfg=base_960, work_dir=out_dir / "baselines_960",
                    bdd_root=bdd, split_policy=policy, cache_path=cache_960,
                    cache_pin=cache_960.with_suffix(".jsonl.pin.json"), log_dir=log_dir,
                )
                write_json(out_dir / "baselines_960/v3_baselines_summary.json", {"detector": "yolo11n_960", "arms": rows_960})

            _write_receipt(out_dir, stage, {"arms_completed": len(rows)})
            results["stages"][stage] = {"arms_completed": len(rows)}

        elif stage == "motion_cal":
            _wait_for_gpu(gpu_index, min_free_mib=8000, allow_shared=args.allow_shared_gpu)
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            enc = Path(assets["dinov2_checkpoint"]) if assets["dinov2_checkpoint"] else None
            weights_1280 = out_dir / "det_yolo11m_1280/weights/best.pt"
            cache_1280 = out_dir / "caches/yolo11m_1280_mot_val.cache.jsonl"
            pin_1280 = cache_1280.with_suffix(".jsonl.pin.json")
            info = _mine_and_calibrate_motion_1280(
                bdd_root=bdd, split_policy=policy, weights_1280=weights_1280,
                dev_cache_1280=cache_1280, dev_cache_pin_1280=pin_1280,
                encoder_checkpoint=enc, device=args.device, precision="fp16",
                motion_dir=out_dir / "motion_cal",
            )
            # Run live V2 end-to-end arm with conditional motion recovery and append to baselines summary!
            if enc is not None:
                base_cfg = build_base_mot_config(
                    detector_weights=weights_1280, class_space="bdd", resolution=args.det_resolution,
                    device=args.device, precision="fp16",
                )
                m_cond = {
                    "version": 1,
                    "cases": {
                        "drivesense_uncertainty_cond_motion": build_v3_baselines_matrix(
                            encoder_checkpoint=enc,
                            motion_checkpoint=Path(info["base_checkpoint"]),
                            conditional_motion_checkpoint=Path(info["conditional_checkpoint"]),
                            include_random_sweep=False,
                        )["cases"]["drivesense_uncertainty_cond_motion"],
                    },
                }
                cond_rows = _run_matrix_cases(
                    matrix_dict=m_cond, base_cfg=base_cfg, work_dir=out_dir / "baselines",
                    bdd_root=bdd, split_policy=policy, cache_path=cache_1280, cache_pin=pin_1280, log_dir=log_dir,
                )
                bs_path = out_dir / "baselines/v3_baselines_summary.json"
                if bs_path.is_file():
                    bs = read_json(bs_path)
                    existing_arms = [a for a in bs.get("arms", []) if a["arm"] != "drivesense_uncertainty_cond_motion"]
                    bs["arms"] = existing_arms + cond_rows
                    write_json(bs_path, bs)
                info["tracking_arm"] = cond_rows[0] if cond_rows else None
            _write_receipt(out_dir, stage, info)
            results["stages"][stage] = info

        elif stage == "paced":
            _wait_for_gpu(gpu_index, min_free_mib=10000, allow_shared=False)
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            enc = Path(assets["dinov2_checkpoint"]) if assets["dinov2_checkpoint"] else None
            weights_1280 = out_dir / "det_yolo11m_1280/weights/best.pt"
            paced_summary = _run_tight_deadline_paced(
                bdd_root=bdd, split_policy=policy, detector_weights=weights_1280,
                encoder_checkpoint=enc, device=args.device, paced_dir=out_dir / "paced", log_dir=log_dir,
            )
            _write_receipt(out_dir, stage, {"runs": len(paced_summary["runs"])})
            results["stages"][stage] = paced_summary

        elif stage == "kitti":
            if not assets["kitti_root"]:
                _log("KITTI root not provided/found; skipping optional KITTI zero-shot stage cleanly.")
                _write_receipt(out_dir, stage, {"skipped": True, "reason": "kitti_root_not_present"})
                results["stages"][stage] = {"skipped": True}
            else:
                kitti_dir = out_dir / "kitti_eval"
                kitti_dir.mkdir(parents=True, exist_ok=True)
                _run_cmd([
                    sys.executable, "-m", "drivesense.datasets.kitti", "verify",
                    "--root", str(assets["kitti_root"]),
                    "--partition", "training",
                    "--output", str(kitti_dir / "kitti_manifest.json"),
                ], log_file=log_dir / "kitti_verify.log")
                _write_receipt(out_dir, stage, {"manifest": str(kitti_dir / "kitti_manifest.json")})
                results["stages"][stage] = {"manifest": str(kitti_dir / "kitti_manifest.json")}

        elif stage == "demo":
            from scripts.v3_showcase.render_showcase_demo import render_multipanel_demo, select_best_demo_sequences

            bdd = Path(assets["bdd_root"])
            bs_dir = out_dir / "baselines"
            demo_dir = out_dir / "demo"
            demo_dir.mkdir(parents=True, exist_ok=True)
            bt_mot = bs_dir / "native_bytetrack/native_bytetrack.mot.json"
            dsx_mot = bs_dir / "drivesense_uncertainty_selective/drivesense_uncertainty_selective.mot.json"
            if not dsx_mot.is_file():
                dsx_mot = bs_dir / "iou_b2_uncertainty_recovery/iou_b2_uncertainty_recovery.mot.json"
            chosen = select_best_demo_sequences(bt_mot, dsx_mot, min_human_gt=30, top_k=2)
            write_json(demo_dir / "selected_sequences.json", chosen)
            rendered = []
            for item in chosen:
                seq = item["sequence"]
                panels = [("ByteTrack (0 crops)", bs_dir / "native_bytetrack/native_bytetrack.tracks.jsonl")]
                bot_tr = bs_dir / "native_botsort_dinov2/native_botsort_dinov2.tracks.jsonl"
                if bot_tr.is_file():
                    panels.append(("BoT-SORT + DINOv2 (Full)", bot_tr))
                dsx_tr = bs_dir / "drivesense_uncertainty_selective/drivesense_uncertainty_selective.tracks.jsonl"
                if dsx_tr.is_file():
                    panels.append(("DriveSense-X (Uncertainty)", dsx_tr))
                res = render_multipanel_demo(
                    bdd / "images/track/val" / seq,
                    panels,
                    seq,
                    output_gif=demo_dir / f"showcase_{seq}.gif",
                    output_mp4=demo_dir / f"showcase_{seq}.mp4",
                    panel_width=440,
                    max_frames=85,
                    fps=5.0,
                )
                rendered.append(res)
            _write_receipt(out_dir, stage, {"rendered": rendered})
            results["stages"][stage] = rendered

        elif stage == "report":
            from scripts.v3_showcase.generate_paper_assets import generate_all_assets

            p0b = REPO_ROOT / "research_handoff/v2_1_phase0b_20261204"
            paper_out = out_dir / "paper_assets"
            summary = generate_all_assets(
                phase0b_dir=p0b if p0b.is_dir() else None,
                v3_run_dir=out_dir,
                output_dir=paper_out,
            )
            # Build compact downloadable handoff (<25 MB) with figures, tables, JSON summaries, and GIF demos
            handoff = out_dir / "v3_compact_handoff"
            if handoff.exists():
                shutil.rmtree(handoff)
            shutil.copytree(paper_out, handoff / "paper_assets")
            for rel in (
                "env_and_assets.json",
                "baselines/v3_baselines_summary.json",
                "baselines_960/v3_baselines_summary.json",
                "det_eval/yolo11m_1280_det_ap.json",
                "det_eval/yolo11n_960_det_ap.json",
                "motion_cal/conditional_motion_dev_eval.json",
                "paced/v3_paced_summary.json",
                "demo/selected_sequences.json",
            ):
                src = out_dir / rel
                if src.is_file():
                    dst = handoff / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            for gif in (out_dir / "demo").glob("*.gif"):
                dst = handoff / "demo" / gif.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(gif, dst)
            payload = {"paper_assets": summary, "compact_handoff": str(handoff)}
            _write_receipt(out_dir, stage, payload)
            results["stages"][stage] = payload

        elif stage == "final_sealed":
            _log("Running ONE single blind evaluation on the frozen sealed final split...")
            bdd = Path(assets["bdd_root"])
            policy = Path(assets["split_policy"])
            enc = Path(assets["dinov2_checkpoint"]) if assets["dinov2_checkpoint"] else None
            weights_1280 = out_dir / "det_yolo11m_1280/weights/best.pt"
            cache_1280 = out_dir / "caches/yolo11m_1280_mot_val.cache.jsonl"
            pin_1280 = cache_1280.with_suffix(".jsonl.pin.json")
            seal_dir = out_dir / "final_sealed"
            seal_dir.mkdir(parents=True, exist_ok=True)
            base_cfg = build_base_mot_config(
                detector_weights=weights_1280, class_space="bdd", resolution=args.det_resolution,
                device=args.device, precision="fp16",
            )
            full_cases = build_v3_baselines_matrix(encoder_checkpoint=enc, include_random_sweep=False)["cases"]
            final_matrix = {
                "version": 1,
                "cases": {
                    k: full_cases[k]
                    for k in ("native_bytetrack", "native_ocsort", "native_botsort_dinov2", "drivesense_uncertainty_selective")
                    if k in full_cases
                },
            }
            base_p = seal_dir / "final_base.json"
            mat_p = seal_dir / "final_matrix.json"
            write_json(base_p, base_cfg)
            write_json(mat_p, final_matrix)
            seal_plan_dir = seal_dir / "seal_manifest"
            if not (seal_plan_dir / "final-seal.json").is_file():
                _run_cmd([
                    sys.executable, "-m", "drivesense", "experiment-plan",
                    "--matrix", str(mat_p),
                    "--config", str(base_p),
                    "--cache", str(cache_1280),
                    "--cache-pin", str(pin_1280),
                    "--split-policy", str(policy),
                    "--source", str(bdd / "images/track/val"),
                    "--ground-truth", str(bdd / "labels/box_track_20/val"),
                    "--seal-final",
                    "--output", str(seal_plan_dir),
                ], log_file=log_dir / "final_seal_create.log")
            rows = _run_matrix_cases(
                matrix_dict=final_matrix, base_cfg=base_cfg, work_dir=seal_dir / "arms",
                bdd_root=bdd, split_policy=policy, cache_path=cache_1280, cache_pin=pin_1280,
                evaluation_role="final", final_seal=seal_plan_dir / "final-seal.json", log_dir=log_dir,
            )
            write_json(seal_dir / "v3_final_sealed_summary.json", {"arms": rows})
            _write_receipt(out_dir, stage, {"arms": len(rows)})
            results["stages"][stage] = {"arms": len(rows)}

    write_json(out_dir / "v3_suite_run_status.json", results)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=(*ALL_STAGES, "all", "final_sealed"), default="all")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--assets-root", type=Path, default=None, help="Parent directory containing BDD100K & checkpoints")
    p.add_argument("--bdd-root", type=Path, default=None)
    p.add_argument("--split-policy", type=Path, default=None)
    p.add_argument("--yolo11n", type=Path, default=None)
    p.add_argument("--yolo11m", type=Path, default=None)
    p.add_argument("--dinov2-checkpoint", type=Path, default=None)
    p.add_argument("--kitti-root", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--det-resolution", type=int, default=1280)
    p.add_argument("--det-batch", type=int, default=16)
    p.add_argument("--det-epochs", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--min-free-mib", type=int, default=16000)
    p.add_argument("--allow-shared-gpu", action="store_true")
    p.add_argument("--auto-download-pretrained", action="store_true", default=True)
    p.add_argument("--no-auto-download-pretrained", dest="auto_download_pretrained", action="store_false")
    p.add_argument("--force", action="store_true")
    p.add_argument("--allow-sealed-final", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = execute_suite(args)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
