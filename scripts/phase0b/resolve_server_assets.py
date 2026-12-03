#!/usr/bin/env python3
"""Historical-digest-pinned server asset resolver with per-task asset gating and per-arm DAG generation
(Phase 0A Sections 2, 6, 7, 10, 11, 12, 15).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import read_cache_pin
from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.datasets.partitions import load_policy


ASSET_RESOLVER_PROTOCOL = "drivesense-v2_1-asset-binding-v2"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HISTORICAL_DIGESTS = REPO_ROOT / "configs/phase0b/historical_asset_digests.json"

# Strictly pinned canonical candidates — NEVER silently swap different research models (e.g., value.json vs value-rollout-immediate.json)
ASSET_SPECS: dict[str, dict[str, Any]] = {
    "detector_weights": {"kind": "file", "candidates": ("weights/yolo11n.pt",)},
    "encoder_checkpoint": {"kind": "file", "candidates": ("runs/appearance-dinov2-proj/last.pt",)},
    "d1_bce_checkpoint": {"kind": "file", "candidates": ("runs/assoc-bce/last.pt",)},
    "d1_rank_checkpoint": {"kind": "file", "candidates": ("runs/assoc-rank/last.pt",)},
    "v2_window_checkpoint": {"kind": "file", "candidates": ("runs/v2/temporal-window/last.pt",)},
    "motion_checkpoint": {"kind": "file", "candidates": ("runs/v2/motion.json",)},
    "value_checkpoint": {"kind": "file", "candidates": ("runs/v2/value.json",)},
    "cost_profile": {"kind": "file", "candidates": ("artifacts/v2/cost-profile.json",)},
    "mot_val_cache": {"kind": "file", "candidates": ("artifacts/cache/mot-val.cache.jsonl",)},
    "mot_val_cache_pin": {"kind": "file", "candidates": ("artifacts/cache/mot-val.cache.jsonl.pin.json",)},
    "split_policy": {"kind": "file", "candidates": ("configs/sequence-policy.json", "artifacts/sequence-policy.json")},
    "d1_train_npz": {"kind": "file", "candidates": ("artifacts/association/train.npz", "data/prepared/assoc-train.npz", "artifacts/assoc-train.npz")},
    "d1_train_manifest": {"kind": "file", "candidates": ("artifacts/association/train.manifest.json", "runs/assoc-bce/train.manifest.json")},
    "v2_temporal_train_npz": {"kind": "file", "candidates": ("artifacts/v2/temporal-train.npz", "artifacts/temporal/train.npz", "data/prepared/temporal-train.npz")},
    "v2_temporal_train_manifest": {"kind": "file", "candidates": ("artifacts/v2/temporal-train.manifest.json", "artifacts/temporal/train.manifest.json")},
    "bdd_root": {"kind": "dir", "candidates": ("data/raw/bdd100k", "bdd100k")},
    "bdd_mot_val_images": {"kind": "dir", "candidates": ("data/raw/bdd100k/images/track/val", "bdd100k/images/track/val")},
    "bdd_mot_val_gt": {"kind": "dir", "candidates": ("data/raw/bdd100k/labels/box_track_20/val", "bdd100k/labels/box_track_20/val")},
    "bdd_det_val_images": {"kind": "dir", "candidates": ("data/raw/bdd100k/images/100k/val", "bdd100k/images/100k/val")},
    "bdd_det_val_gt": {"kind": "file", "candidates": ("data/raw/bdd100k/labels/det_20/det_val.json", "bdd100k/labels/det_20/det_val.json")},
    "det_video_map": {"kind": "file", "candidates": ("artifacts/det_val_video_map.json", "configs/det_val_video_map.json")},
    "motion_audit_json": {"kind": "file", "candidates": ("runs/v2/motion-audit-dev.json",)},
    "equal_count_random_json": {"kind": "file", "candidates": ("runs/v2/equal-count-random-eval.json",)},
    "historical_v2_tracks": {"kind": "file", "candidates": ("runs/v2/eval/temporal-window.tracks.jsonl",)},
}


def _load_expected_digests(path: Path | None, *, allow_unpinned_synthetic: bool) -> dict[str, dict[str, Any]]:
    if allow_unpinned_synthetic:
        return {}
    src = path or DEFAULT_HISTORICAL_DIGESTS
    data = read_json(src)
    if isinstance(data, dict) and "assets" in data:
        return {k: (v if isinstance(v, dict) else {"sha256": v}) for k, v in data["assets"].items()}
    return {k: {"sha256": v} for k, v in data.items()}


def _resolve_one(root: Path, name: str, spec: dict[str, Any], pin_entry: dict[str, Any] | None,
                 explicit_override: str | None) -> dict[str, Any]:
    kind = spec["kind"]
    expected_sha = (pin_entry or {}).get("sha256")
    unpinned_tag = (pin_entry or {}).get("pin_status") == "UNPINNED_HISTORICAL_ASSET"
    if explicit_override:
        p = Path(explicit_override).resolve()
        exists = p.is_file() if kind == "file" else p.is_dir()
        if not exists:
            return {"name": name, "status": "ASSET_MISSING", "path": str(p), "sha256": None,
                    "historical_pin_verified": False, "reason": f"Explicit override path does not exist: {p}"}
        matches = [p]
    else:
        matches = []
        for rel in spec["candidates"]:
            cand = (root / rel).resolve()
            if (kind == "file" and cand.is_file()) or (kind == "dir" and cand.is_dir()):
                matches.append(cand)
        if not matches and expected_sha and kind == "file":
            ext_set = {Path(c).suffix for c in spec["candidates"]}
            for cand in sorted(root.rglob("*")):
                if cand.is_file() and cand.suffix in ext_set:
                    if digest_file(cand)["sha256"] == expected_sha:
                        matches.append(cand.resolve())

    if not matches:
        return {"name": name, "status": "ASSET_MISSING", "path": None, "sha256": None,
                "historical_pin_verified": False, "reason": f"Not found in canonical paths {spec['candidates']}"}

    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) > 1:
        if expected_sha and kind == "file":
            sha_hits = [m for m in unique_matches if digest_file(m)["sha256"] == expected_sha]
            if len(sha_hits) == 1:
                unique_matches = sha_hits
            else:
                return {"name": name, "status": "ASSET_BLOCKED_AMBIGUOUS", "path": None, "sha256": None,
                        "candidates": [str(m) for m in unique_matches], "historical_pin_verified": False,
                        "reason": "Multiple candidate files found and SHA-256 did not disambiguate uniquely"}
        else:
            return {"name": name, "status": "ASSET_BLOCKED_AMBIGUOUS", "path": None, "sha256": None,
                    "candidates": [str(m) for m in unique_matches], "historical_pin_verified": False,
                    "reason": "Multiple candidate paths exist; pass explicit override or expected SHA-256"}

    chosen = unique_matches[0]
    sha = digest_file(chosen)["sha256"] if kind == "file" else None
    if expected_sha and kind == "file" and sha != expected_sha:
        return {"name": name, "status": "ASSET_SHA_MISMATCH", "path": str(chosen), "sha256": sha,
                "expected_sha256": expected_sha, "historical_pin_verified": False,
                "reason": f"SHA-256 mismatch: observed {sha}, expected {expected_sha}"}
    return {
        "name": name,
        "status": "RESOLVED",
        "path": str(chosen),
        "sha256": sha,
        "historical_pin_verified": bool(expected_sha and sha == expected_sha),
        "pin_status": "PINNED_VERIFIED" if expected_sha else ("UNPINNED_HISTORICAL_ASSET" if unpinned_tag or kind == "file" else "DIRECTORY"),
    }


def _substitute(obj: Any, mapping: dict[str, str | None]) -> Any:
    if isinstance(obj, str):
        if obj.startswith("${ASSET:") and obj.endswith("}"):
            return mapping.get(obj[len("${ASSET:"):-1])
        return obj
    if isinstance(obj, list):
        return [_substitute(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: _substitute(v, mapping) for k, v in obj.items()}
    return obj


def _task_block_reason(required_assets: list[str], records: dict[str, dict[str, Any]], checks: dict[str, Any]) -> str | None:
    bad = []
    for asset in required_assets:
        rec = records.get(asset)
        if not rec or rec["status"] != "RESOLVED":
            bad.append(f"{asset}:{rec['status'] if rec else 'UNKNOWN'}")
        elif asset == "mot_val_cache_pin" and not checks.get("cache_pin_valid"):
            bad.append(f"mot_val_cache_pin:INVALID({checks.get('cache_pin_error')})")
        elif asset == "split_policy" and not checks.get("split_policy_valid"):
            bad.append(f"split_policy:INVALID({checks.get('split_policy_error')})")
    return f"ASSET_BLOCKED({', '.join(bad)})" if bad else None


def _build_dag(records: dict[str, dict[str, Any]], checks: dict[str, Any], bound: dict[str, str],
               output_dir: Path, cfg_dir: Path, matrix_cases: dict[str, Any], *, device: str = "cuda:0") -> dict[str, Any]:
    out = output_dir.resolve()
    base_cfg = str((cfg_dir / "mot.phase0b.bound.json").resolve())
    det_cfg = str((cfg_dir / "mot.det_eval.bound.json").resolve())
    matrix_cfg = str((cfg_dir / "matrix.phase0b.bound.json").resolve())
    sidecar_dir = out / "sidecars"
    audits_dir = out / "audits"
    arms_root = out / "arms"

    def _p(key: str) -> str:
        return bound.get(key) or f"__MISSING_ASSET_{key}__"

    def _input_files(keys: list[str]) -> list[str]:
        return [bound[k] for k in keys if k in bound and bound[k] and Path(bound[k]).is_file()]

    tasks: list[dict[str, Any]] = []

    # E00: Full server pytest (with server torch+trackeval non-skip validator when device != cpu)
    tasks.append({
        "id": "E00_env_pytest", "stage": "E00", "resource": "gpu" if device != "cpu" else "cpu",
        "min_free_mib": 2048, "exclusive_gpu": False, "needs": [],
        "required_assets": [],
        "input_files": [],
        "argv": ["-m", "pytest", "-q", f"--junitxml={str((audits_dir / 'e00_pytest.xml').resolve())}"],
        "expected_outputs": [str((audits_dir / "e00_pytest.xml").resolve())],
        "acceptance_spec": {"validator": "e00_pytest", "require_torch_and_trackeval_not_skipped": device != "cpu"},
    })

    # Optional E00B: Historical dev-only tracks re-evaluation (strictly split-gated before evaluate-mot, Section 10)
    if bound.get("historical_v2_tracks"):
        e00b_req = ["historical_v2_tracks", "bdd_mot_val_gt", "split_policy"]
        e00b_block = _task_block_reason(e00b_req, records, checks)
        tasks.extend([
            {
                "id": "E00B_verify_historical_tracks_dev_only", "stage": "E00B", "resource": "cpu", "needs": [],
                "required_assets": ["historical_v2_tracks", "split_policy"],
                "permanent_block_reason": _task_block_reason(["historical_v2_tracks", "split_policy"], records, checks),
                "input_files": _input_files(["historical_v2_tracks", "split_policy"]),
                "argv": [str((REPO_ROOT / "scripts/phase0b/prepare_det_dev_subset.py").resolve()),
                         "--verify-tracks-jsonl", bound["historical_v2_tracks"],
                         "--split-policy", _p("split_policy"),
                         "--output", str((audits_dir / "e00b_historical_tracks_split_gate.json").resolve())],
                "expected_outputs": [str((audits_dir / "e00b_historical_tracks_split_gate.json").resolve())],
                "acceptance_spec": {"validator": "default"},
            },
            {
                "id": "E00B_historical_tracks_reeval", "stage": "E00B", "resource": "cpu",
                "needs": ["E00_env_pytest", "E00B_verify_historical_tracks_dev_only"],
                "required_assets": e00b_req, "permanent_block_reason": e00b_block,
                "input_files": _input_files(e00b_req),
                "argv": ["-m", "drivesense", "evaluate-mot",
                         "--ground-truth", _p("bdd_mot_val_gt"),
                         "--predictions", bound["historical_v2_tracks"],
                         "--output", str((audits_dir / "e00b_historical_v2_reeval.mot.json").resolve())],
                "expected_outputs": [str((audits_dir / "e00b_historical_v2_reeval.mot.json").resolve())],
                "acceptance_spec": {"validator": "e06_oracle", "oracle_stage": "trackeval"},
            },
        ])

    # E01A: Read-only road schema check (CPU-only, blocked ONLY if bdd_root missing)
    e01a_req = ["bdd_root"]
    tasks.append({
        "id": "E01A_road_schema", "stage": "E01A", "resource": "cpu", "needs": [],
        "required_assets": e01a_req,
        "permanent_block_reason": _task_block_reason(e01a_req, records, checks),
        "input_files": [],
        "argv": [str((REPO_ROOT / "scripts/phase0b/verify_road_masks_readonly.py").resolve()),
                 "--bdd-root", _p("bdd_root"),
                 "--output", str((audits_dir / "e01a_road_mask_audit.json").resolve()), "--sample-limit", "100"],
        "expected_outputs": [str((audits_dir / "e01a_road_mask_audit.json").resolve())],
        "acceptance_spec": {"validator": "e01a_road_schema"},
    })

    # E01B: MOT cache audit (CPU-only, reads thresholds from bound config)
    e01b_req = ["mot_val_cache", "mot_val_cache_pin", "bdd_mot_val_gt", "split_policy"]
    tasks.append({
        "id": "E01B_cache_audit", "stage": "E01B", "resource": "cpu", "needs": [],
        "required_assets": e01b_req,
        "permanent_block_reason": _task_block_reason(e01b_req, records, checks),
        "input_files": [base_cfg, *_input_files(e01b_req)],
        "argv": [str((REPO_ROOT / "scripts/phase0b/run_cache_audit.py").resolve()),
                 "--cache", _p("mot_val_cache"), "--cache-pin", _p("mot_val_cache_pin"),
                 "--config", base_cfg, "--ground-truth", _p("bdd_mot_val_gt"),
                 "--split-policy", _p("split_policy"), "--role", "development",
                 "--output", str((audits_dir / "e01b_cache_audit_dev.json").resolve())],
        "expected_outputs": [str((audits_dir / "e01b_cache_audit_dev.json").resolve())],
        "acceptance_spec": {"validator": "e01b_cache_audit"},
    })

    # E01C: Calibration sidecars for ALL 3 historical models (task-gated per checkpoint!)
    for tid, mkind, ckpt_key, npz_key, man_key, out_name, expect_exact in [
        ("E01C_sidecar_d1_bce", "d1-bce", "d1_bce_checkpoint", "d1_train_npz", "d1_train_manifest", "d1-bce.prior.cal.json", True),
        ("E01C_sidecar_d1_rank", "d1-rank", "d1_rank_checkpoint", "d1_train_npz", "d1_train_manifest", "d1-rank.prior.cal.json", False),
        ("E01C_sidecar_v2_window", "v2-temporal-window", "v2_window_checkpoint", "v2_temporal_train_npz", "v2_temporal_train_manifest", "temporal-window.prior.cal.json", False),
    ]:
        req = [ckpt_key] + ([npz_key] if mkind == "v2-temporal-window" else [])
        argv = [str((REPO_ROOT / "scripts/phase0b/prepare_calibration_sidecars.py").resolve()),
                "--model-kind", mkind, "--checkpoint", _p(ckpt_key),
                "--output", str((sidecar_dir / out_name).resolve())]
        if bound.get(npz_key):
            argv.extend(["--train-npz", bound[npz_key]])
        if bound.get(man_key):
            argv.extend(["--train-manifest", bound[man_key]])
        tasks.append({
            "id": tid, "stage": "E01C", "resource": "cpu", "needs": [],
            "required_assets": req,
            "permanent_block_reason": _task_block_reason(req, records, checks),
            "input_files": _input_files([ckpt_key, npz_key, man_key]),
            "argv": argv,
            "expected_outputs": [str((sidecar_dir / out_name).resolve())],
            "acceptance_spec": {"validator": "e01c_sidecar", "expect_exact_posterior_guarantee": expect_exact},
        })

    # Section 15: Per-arm independent tasks for E02, E03, E04, E05!
    arm_task_ids: list[str] = []
    common_mot_assets = ["mot_val_cache", "mot_val_cache_pin", "bdd_mot_val_images", "bdd_mot_val_gt", "split_policy"]
    for case_name, case_def in matrix_cases.items():
        stage = case_name.split("-", 1)[0].upper()  # E02, E03, E04, E05
        arm_dir = arms_root / case_name
        req = list(common_mot_assets)
        needs = ["E00_env_pytest"]
        expect = case_def.get("expect") or {}
        is_no_app = bool(expect.get("require_zero_appearance"))
        if not is_no_app:
            req.append("encoder_checkpoint")
        if "d1-bce" in case_name:
            req.append("d1_bce_checkpoint")
            if case_name.endswith("-corrected"):
                needs.append("E01C_sidecar_d1_bce")
        elif "d1-rank" in case_name:
            req.append("d1_rank_checkpoint")
            if case_name.endswith("-corrected"):
                needs.append("E01C_sidecar_d1_rank")
        elif "v2-window" in case_name:
            req.append("v2_window_checkpoint")
            if case_name.endswith("-corrected"):
                needs.append("E01C_sidecar_v2_window")
        if "motion-recovery" in case_name:
            req.append("motion_checkpoint")
        if case_name == "e02-historical-value":
            req.extend(["value_checkpoint", "cost_profile"])
        if case_name == "e02-fixed-count4-random":
            req.append("cost_profile")

        acc_spec: dict[str, Any] = {"validator": "tracking_arm", "arm_id": case_name}
        if is_no_app:
            acc_spec["require_zero_appearance"] = True
        if expect.get("association_calibration_mode"):
            acc_spec["expected_calibration_mode"] = expect["association_calibration_mode"]
        if expect.get("v2_temporal_calibration"):
            acc_spec["expected_calibration_mode"] = expect["v2_temporal_calibration"]
        if expect.get("v2_missing_query_activated"):
            acc_spec["require_missing_queries"] = True
        if expect.get("v2_motion") == "recovery":
            acc_spec["check_motion_recovery"] = True

        tid = f"{stage}_arm_{case_name}"
        arm_task_ids.append(tid)
        tasks.append({
            "id": tid, "stage": stage,
            "resource": "cpu" if is_no_app else ("gpu" if device != "cpu" else "cpu"),
            "min_free_mib": 0 if is_no_app else 6000,
            "exclusive_gpu": not is_no_app,
            "needs": needs,
            "required_assets": sorted(set(req)),
            "permanent_block_reason": _task_block_reason(sorted(set(req)), records, checks),
            "input_files": [base_cfg, matrix_cfg, *_input_files(sorted(set(req)))],
            "argv": [
                "-m", "drivesense", "run-experiments",
                "--matrix", matrix_cfg, "--config", base_cfg, "--case", case_name,
                "--source", _p("bdd_mot_val_images"), "--source-kind", "mot",
                "--ground-truth", _p("bdd_mot_val_gt"),
                "--cache", _p("mot_val_cache"), "--cache-pin", _p("mot_val_cache_pin"),
                "--split-policy", _p("split_policy"), "--evaluation-role", "development",
                "--output", str(arm_dir.resolve()),
            ],
            "expected_outputs": [
                str((arm_dir / "results.json").resolve()),
                str((arm_dir / f"{case_name}.mot.json").resolve()),
            ],
            "acceptance_spec": acc_spec,
        })

    # E06: Oracle generation + OFFICIAL TrackEval evaluation for ALL 4 Oracle arms (Section 11)
    e06_req = ["mot_val_cache", "bdd_mot_val_gt", "split_policy"]
    e06_block = _task_block_reason(e06_req, records, checks)
    oracle_dir = out / "e06_oracle"
    tasks.append({
        "id": "E06_oracle_generate", "stage": "E06", "resource": "cpu", "needs": [],
        "required_assets": e06_req, "permanent_block_reason": e06_block,
        "input_files": [base_cfg, *_input_files(e06_req)],
        "argv": ["-m", "drivesense.v2.oracle_diagnostic",
                 "--cache", _p("mot_val_cache"), "--ground-truth", _p("bdd_mot_val_gt"),
                 "--split-policy", _p("split_policy"), "--role", "development",
                 "--config", base_cfg, "--output-dir", str(oracle_dir.resolve())],
        "expected_outputs": [str((oracle_dir / "oracle_summary.json").resolve())],
        "acceptance_spec": {"validator": "e06_oracle", "oracle_stage": "generate"},
    })
    e06_eval_ids = []
    for arm_key in ("A_real_det_real_tracker", "B_gt_boxes_real_tracker", "C1_real_det_oracle_id_keep_fp", "C2_real_det_oracle_id_drop_fp"):
        eid = f"E06_eval_{arm_key}"
        e06_eval_ids.append(eid)
        tasks.append({
            "id": eid, "stage": "E06", "resource": "cpu", "needs": ["E06_oracle_generate"],
            "required_assets": e06_req, "permanent_block_reason": e06_block,
            "input_files": _input_files(["bdd_mot_val_gt"]),
            "argv": ["-m", "drivesense", "evaluate-mot",
                     "--ground-truth", _p("bdd_mot_val_gt"),
                     "--predictions", str((oracle_dir / f"{arm_key}.tracks.jsonl").resolve()),
                     "--output", str((oracle_dir / f"{arm_key}.mot.json").resolve())],
            "expected_outputs": [str((oracle_dir / f"{arm_key}.mot.json").resolve())],
            "acceptance_spec": {"validator": "e06_oracle", "oracle_stage": "trackeval"},
        })

    # E07: Pre-inference strictly verified dev-only DET subset -> YOLO11n raw cache -> Standard BDD DET AP (Section 4)
    # NEVER pass --allow-unmapped-non-final in formal DAG: unverified images are refused rather than silently included!
    e07_req = ["detector_weights", "bdd_det_val_images", "bdd_det_val_gt", "split_policy"]
    e07_block = _task_block_reason(e07_req, records, checks)
    det_dir = out / "e07_det"
    det_subset_dir = det_dir / "dev_subset"
    det_cache = str((det_dir / "det_val_dev_lowconf.cache.jsonl").resolve())
    det_pin = str((det_dir / "det_val_dev_lowconf.cache.jsonl.pin.json").resolve())
    e07_0_argv = [
        str((REPO_ROOT / "scripts/phase0b/prepare_det_dev_subset.py").resolve()),
        "--images-dir", _p("bdd_det_val_images"), "--annotations", _p("bdd_det_val_gt"),
        "--split-policy", _p("split_policy"), "--output-dir", str(det_subset_dir.resolve()),
    ]
    e07_0_inputs = _input_files(["bdd_det_val_gt", "split_policy"])
    if bound.get("det_video_map"):
        e07_0_argv.extend(["--video-map", bound["det_video_map"]])
        e07_0_inputs.append(bound["det_video_map"])
    tasks.extend([
        {
            "id": "E07_0_prepare_det_dev_subset", "stage": "E07", "resource": "cpu", "needs": [],
            "required_assets": ["bdd_det_val_images", "bdd_det_val_gt", "split_policy"],
            "permanent_block_reason": _task_block_reason(["bdd_det_val_images", "bdd_det_val_gt", "split_policy"], records, checks),
            "input_files": e07_0_inputs,
            "argv": e07_0_argv,
            "expected_outputs": [str((det_subset_dir / "det_dev_subset_manifest.json").resolve())],
            "acceptance_spec": {"validator": "e07_det", "det_stage": "subset"},
        },
        {
            "id": "E07A_det_raw_cache", "stage": "E07", "resource": "gpu" if device != "cpu" else "cpu",
            "min_free_mib": 4096, "exclusive_gpu": True,
            "needs": ["E00_env_pytest", "E07_0_prepare_det_dev_subset"],
            "required_assets": e07_req, "permanent_block_reason": e07_block,
            "input_files": [det_cfg, *_input_files(["detector_weights"])],
            "argv": ["-m", "drivesense", "cache-detections",
                     "--config", det_cfg, "--source", str((det_subset_dir / "images").resolve()),
                     "--source-kind", "sequence", "--output", det_cache],
            "expected_outputs": [det_cache, det_pin],
            "acceptance_spec": {"validator": "e07_det", "det_stage": "cache"},
        },
        {
            "id": "E07B_det_standard_ap", "stage": "E07", "resource": "cpu",
            "needs": ["E07A_det_raw_cache"],
            "required_assets": e07_req, "permanent_block_reason": e07_block,
            "input_files": _input_files(["split_policy"]),
            "argv": ["-m", "drivesense.v2.det_eval",
                     "--ground-truth", str((det_subset_dir / "det_val_dev_only.json").resolve()),
                     "--predictions", det_cache, "--cache-pin", det_pin,
                     "--split-policy", _p("split_policy"),
                     "--output", str((audits_dir / "e07_bdd_det_ap.json").resolve())],
            "expected_outputs": [str((audits_dir / "e07_bdd_det_ap.json").resolve())],
            "acceptance_spec": {"validator": "e07_det", "det_stage": "ap"},
        },
    ])

    # E08: Complete Scientific Synthesis with ALL-TERMINAL evidence dependencies (Section 3)
    # Waits until EVERY evidence producer (E01A, E01B, E02-E05 arms, E06, E07) reaches a terminal state,
    # synthesizes ONLY verified receipted outputs, never crashes when a single arm fails/blocks,
    # and automatically invalidates & re-synthesizes if new upstream receipts appear later!
    gate_spec_path = str((REPO_ROOT / "configs/phase0b/scientific_gates.v2_1.json").resolve())
    evidence_producers = [
        "E01A_road_schema", "E01B_cache_audit",
        *arm_task_ids,
        "E06_oracle_generate", *e06_eval_ids,
        "E07_0_prepare_det_dev_subset", "E07A_det_raw_cache", "E07B_det_standard_ap",
    ]
    e08_argv = [
        str((REPO_ROOT / "scripts/phase0b/run_e08_synthesis.py").resolve()),
        "--arms-root", str(arms_root.resolve()),
        "--audits-dir", str(audits_dir.resolve()),
        "--matrix", matrix_cfg,
        "--gate-spec", gate_spec_path,
        "--receipts-dir", str((out / "watchdog/receipts").resolve()),
        "--output-dir", str(audits_dir.resolve()),
    ]
    e08_inputs = [matrix_cfg, gate_spec_path]
    if bound.get("split_policy"):
        e08_argv.extend(["--split-policy", bound["split_policy"]])
        e08_inputs.append(bound["split_policy"])
    if bound.get("motion_audit_json"):
        e08_argv.extend(["--motion-audit", bound["motion_audit_json"]])
        e08_inputs.append(bound["motion_audit_json"])
    if bound.get("equal_count_random_json"):
        e08_argv.extend(["--equal-count-random", bound["equal_count_random_json"]])
        e08_inputs.append(bound["equal_count_random_json"])
    tasks.append({
        "id": "E08_scientific_synthesis", "stage": "E08", "resource": "cpu",
        "needs": [],
        "all_terminal_needs": evidence_producers,
        "required_assets": [],
        "input_files": e08_inputs,
        "argv": e08_argv,
        "expected_outputs": [
            str((audits_dir / "e08_scientific_adjudication.json").resolve()),
            str((audits_dir / "e08_pareto_frontier.json").resolve()),
            str((audits_dir / "e08_pareto_frontier.csv").resolve()),
            str((audits_dir / "PHASE1_GO_NOGO_REPORT.md").resolve()),
            str((audits_dir / "PHASE0B_SUMMARY_ZH.md").resolve()),
            str((audits_dir / "PHASE0B_EXECUTION_INVENTORY.json").resolve()),
        ],
        "acceptance_spec": {"validator": "e08_synthesis"},
    })

    return {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "allowed_evaluation_role": "development",
        "locked_roles": ["final"],
        "per_arm_granularity": True,
        "watchdog": {
            "full_inspection_interval_seconds": 1800,
            "health_check_interval_seconds": 300,
            "external_recheck_interval_seconds": 1800,
            "stall_diagnosis_seconds": 300,
            "stall_confirm_checks": 2,
            "uniform_hard_timeout_seconds": None,
        },
        "tasks": tasks,
    }


def resolve_server_assets(
    *,
    asset_root: Path,
    output_dir: Path,
    expected_digests_path: Path | None = None,
    overrides_path: Path | None = None,
    allow_unpinned_synthetic: bool = False,
    base_template: Path = REPO_ROOT / "configs/phase0b/mot.phase0b.base.json",
    matrix_template: Path = REPO_ROOT / "configs/phase0b/matrix.phase0b.json",
    device: str = "cuda:0",
) -> dict[str, Any]:
    root = Path(asset_root).resolve()
    out = Path(output_dir).resolve()
    cfg_dir = out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    expected = _load_expected_digests(expected_digests_path, allow_unpinned_synthetic=allow_unpinned_synthetic)
    overrides = read_json(overrides_path) if overrides_path else {}

    records: dict[str, dict[str, Any]] = {}
    blocked_assets: list[str] = []
    unpinned_assets: list[str] = []
    for name, spec in ASSET_SPECS.items():
        rec = _resolve_one(root, name, spec, expected.get(name), overrides.get(name))
        records[name] = rec
        if rec["status"] in ("ASSET_MISSING", "ASSET_BLOCKED_AMBIGUOUS", "ASSET_SHA_MISMATCH"):
            blocked_assets.append(name)
        elif rec.get("pin_status") == "UNPINNED_HISTORICAL_ASSET":
            unpinned_assets.append(name)

    checks: dict[str, Any] = {"cache_pin_valid": False, "split_policy_valid": False}
    if records["mot_val_cache"]["status"] == "RESOLVED" and records["mot_val_cache_pin"]["status"] == "RESOLVED":
        try:
            read_cache_pin(Path(records["mot_val_cache_pin"]["path"]), Path(records["mot_val_cache"]["path"]))
            checks["cache_pin_valid"] = True
        except Exception as exc:
            checks["cache_pin_error"] = str(exc)
    if records["split_policy"]["status"] == "RESOLVED":
        try:
            pol = load_policy(Path(records["split_policy"]["path"]))
            checks["split_policy_valid"] = True
            checks["development_sequences"] = len(pol["development"])
            checks["final_sequences_locked"] = len(pol["final"])
        except Exception as exc:
            checks["split_policy_error"] = str(exc)

    # Always materialize bound configs + per-task gated DAG so independent tasks are NEVER globally blocked!
    sidecar_dir = out / "sidecars"
    bound_paths: dict[str, str | None] = {k: v["path"] for k, v in records.items()}
    bound_paths["d1_bce_sidecar"] = str((sidecar_dir / "d1-bce.prior.cal.json").resolve())
    bound_paths["d1_rank_sidecar"] = str((sidecar_dir / "d1-rank.prior.cal.json").resolve())
    bound_paths["v2_window_sidecar"] = str((sidecar_dir / "temporal-window.prior.cal.json").resolve())

    base_cfg = _substitute(read_json(base_template), bound_paths)
    base_cfg["device"] = device
    write_json(cfg_dir / "mot.phase0b.bound.json", base_cfg)

    det_cfg = json.loads(json.dumps(base_cfg))
    det_cfg["detector"]["confidence"] = 0.001
    det_cfg["encoder_checkpoint"] = None
    det_cfg["run_profile"] = "no-appearance"
    det_cfg["tracker"] = {"association": "iou", "scheduler": "ambiguity", "max_features": 0}
    write_json(cfg_dir / "mot.det_eval.bound.json", det_cfg)

    raw_matrix = _substitute(read_json(matrix_template), bound_paths)
    if not bound_paths.get("value_checkpoint") or not bound_paths.get("cost_profile"):
        raw_matrix["cases"].pop("e02-historical-value", None)
    if not bound_paths.get("cost_profile"):
        raw_matrix["cases"].pop("e02-fixed-count4-random", None)
    write_json(cfg_dir / "matrix.phase0b.bound.json", raw_matrix)

    dag = _build_dag(records, checks, {k: v for k, v in bound_paths.items() if v is not None},
                     out, cfg_dir, raw_matrix["cases"], device=device)
    write_json(cfg_dir / "phase0b.dag.bound.json", dag)

    ready_tasks = [t["id"] for t in dag["tasks"] if not t.get("permanent_block_reason")]
    blocked_tasks = {t["id"]: t["permanent_block_reason"] for t in dag["tasks"] if t.get("permanent_block_reason")}
    overall_status = "READY" if not blocked_tasks else ("PARTIAL_READY" if ready_tasks else "BLOCKED")

    result: dict[str, Any] = {
        "protocol": ASSET_RESOLVER_PROTOCOL,
        "status": overall_status,
        "historical_digest_contract_used": not allow_unpinned_synthetic,
        "asset_root": str(root),
        "output_dir": str(out),
        "blocked_assets": sorted(set(blocked_assets)),
        "unpinned_assets": sorted(set(unpinned_assets)),
        "ready_task_count": len(ready_tasks),
        "blocked_task_count": len(blocked_tasks),
        "blocked_tasks": blocked_tasks,
        "compatibility_checks": checks,
        "assets": records,
        "generated_files": {
            "base_config": str((cfg_dir / "mot.phase0b.bound.json").resolve()),
            "det_eval_config": str((cfg_dir / "mot.det_eval.bound.json").resolve()),
            "matrix": str((cfg_dir / "matrix.phase0b.bound.json").resolve()),
            "dag": str((cfg_dir / "phase0b.dag.bound.json").resolve()),
        },
    }
    write_json(out / "resolved_assets.json", result)
    return result


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-digests", type=Path, default=None)
    parser.add_argument("--overrides", type=Path, default=None)
    parser.add_argument("--allow-unpinned-synthetic", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    res = resolve_server_assets(
        asset_root=args.asset_root, output_dir=args.output_dir,
        expected_digests_path=args.expected_digests, overrides_path=args.overrides,
        allow_unpinned_synthetic=args.allow_unpinned_synthetic, device=args.device,
    )
    print(json.dumps({"status": res["status"], "ready_tasks": res["ready_task_count"],
                      "blocked_tasks": res["blocked_task_count"],
                      "resolved_assets": str(args.output_dir / "resolved_assets.json")}, indent=2))
    if res["status"] == "BLOCKED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
