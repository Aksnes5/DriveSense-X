#!/usr/bin/env python3
"""Unified cryptographic server asset resolver and Phase 0B bound-config/DAG materializer.

Given ``--asset-root`` (server drivesense data/runs/artifacts root) and ``--output-dir``:
  1. Resolves every required and optional asset via canonical relative paths or exact SHA-256 verification.
  2. Never chooses a model by fuzzy filename similarity; multiple ambiguous candidates fail closed
     as ``ASSET_BLOCKED_AMBIGUOUS``.
  3. Verifies detection cache pin SHA-256, split policy structure, and optional handoff digest pins.
  4. Writes ``resolved_assets.json`` and materializes:
     - ``configs/mot.phase0b.bound.json``
     - ``configs/mot.det_eval.bound.json`` (confidence=0.001 for standard BDD DET AP)
     - ``configs/matrix.phase0b.bound.json`` (all placeholders substituted with verified absolute paths)
     - ``configs/phase0b.dag.bound.json`` (complete executable DAG using exact ``drivesense run-experiments`` CLI)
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


ASSET_RESOLVER_PROTOCOL = "drivesense-v2_1-asset-binding-v1"
REPO_ROOT = Path(__file__).resolve().parents[2]

# Canonical expected relative locations under --asset-root (checked strictly; never fuzzy-matched)
ASSET_SPECS: dict[str, dict[str, Any]] = {
    "detector_weights": {"kind": "file", "required": True, "candidates": ("weights/yolo11n.pt",)},
    "encoder_checkpoint": {"kind": "file", "required": True, "candidates": ("runs/appearance-dinov2-proj/last.pt",)},
    "d1_bce_checkpoint": {"kind": "file", "required": True, "candidates": ("runs/assoc-bce/last.pt",)},
    "d1_rank_checkpoint": {"kind": "file", "required": True, "candidates": ("runs/assoc-rank/last.pt",)},
    "v2_window_checkpoint": {"kind": "file", "required": True, "candidates": ("runs/v2/temporal-window/last.pt",)},
    "motion_checkpoint": {"kind": "file", "required": True, "candidates": ("runs/v2/motion.json",)},
    "value_checkpoint": {"kind": "file", "required": False, "candidates": ("runs/v2/value.json", "runs/v2/value-rollout-immediate.json")},
    "cost_profile": {"kind": "file", "required": False, "candidates": ("artifacts/v2/cost-profile.json",)},
    "mot_val_cache": {"kind": "file", "required": True, "candidates": ("artifacts/cache/mot-val.cache.jsonl",)},
    "mot_val_cache_pin": {"kind": "file", "required": True, "candidates": ("artifacts/cache/mot-val.cache.jsonl.pin.json",)},
    "split_policy": {"kind": "file", "required": True, "candidates": ("configs/sequence-policy.json", "artifacts/sequence-policy.json")},
    "d1_train_npz": {"kind": "file", "required": False, "candidates": ("artifacts/association/train.npz", "data/prepared/assoc-train.npz", "artifacts/assoc-train.npz")},
    "d1_train_manifest": {"kind": "file", "required": False, "candidates": ("artifacts/association/train.manifest.json", "runs/assoc-bce/train.manifest.json")},
    "v2_temporal_train_npz": {"kind": "file", "required": True, "candidates": ("artifacts/v2/temporal-train.npz", "artifacts/temporal/train.npz", "data/prepared/temporal-train.npz")},
    "v2_temporal_train_manifest": {"kind": "file", "required": False, "candidates": ("artifacts/v2/temporal-train.manifest.json", "artifacts/temporal/train.manifest.json")},
    "bdd_root": {"kind": "dir", "required": True, "candidates": ("data/raw/bdd100k", "bdd100k")},
    "bdd_mot_val_images": {"kind": "dir", "required": True, "candidates": ("data/raw/bdd100k/images/track/val", "bdd100k/images/track/val")},
    "bdd_mot_val_gt": {"kind": "dir", "required": True, "candidates": ("data/raw/bdd100k/labels/box_track_20/val", "bdd100k/labels/box_track_20/val")},
    "bdd_det_val_images": {"kind": "dir", "required": False, "candidates": ("data/raw/bdd100k/images/100k/val", "bdd100k/images/100k/val")},
    "bdd_det_val_gt": {"kind": "file", "required": False, "candidates": ("data/raw/bdd100k/labels/det_20/det_val.json", "bdd100k/labels/det_20/det_val.json")},
    "historical_v2_tracks": {"kind": "file", "required": False, "candidates": ("runs/v2/eval/temporal-window.tracks.jsonl",)},
}


def _resolve_one(root: Path, name: str, spec: dict[str, Any], expected_sha: str | None,
                 explicit_override: str | None) -> dict[str, Any]:
    kind = spec["kind"]
    if explicit_override:
        p = Path(explicit_override).resolve()
        exists = p.is_file() if kind == "file" else p.is_dir()
        if not exists:
            return {"name": name, "status": "ASSET_MISSING", "required": spec["required"],
                    "path": str(p), "sha256": None, "reason": f"Explicit override path does not exist: {p}"}
        matches = [p]
    else:
        matches = []
        for rel in spec["candidates"]:
            cand = (root / rel).resolve()
            if (kind == "file" and cand.is_file()) or (kind == "dir" and cand.is_dir()):
                matches.append(cand)
        if not matches and expected_sha and kind == "file":
            # Exact SHA-256 search under root (never fuzzy filename match!)
            ext_set = {Path(c).suffix for c in spec["candidates"]}
            for cand in sorted(root.rglob("*")):
                if cand.is_file() and cand.suffix in ext_set:
                    if digest_file(cand)["sha256"] == expected_sha:
                        matches.append(cand.resolve())

    if not matches:
        status = "ASSET_MISSING" if spec["required"] else "OPTIONAL_MISSING"
        return {"name": name, "status": status, "required": spec["required"],
                "path": None, "sha256": None, "reason": f"Not found in canonical paths {spec['candidates']}"}

    # Deduplicate resolved paths
    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) > 1:
        if expected_sha and kind == "file":
            sha_hits = [m for m in unique_matches if digest_file(m)["sha256"] == expected_sha]
            if len(sha_hits) == 1:
                unique_matches = sha_hits
            else:
                return {"name": name, "status": "ASSET_BLOCKED_AMBIGUOUS", "required": spec["required"],
                        "candidates": [str(m) for m in unique_matches], "path": None, "sha256": None,
                        "reason": "Multiple candidate files found and SHA-256 disambiguation did not yield a unique match"}
        else:
            return {"name": name, "status": "ASSET_BLOCKED_AMBIGUOUS", "required": spec["required"],
                    "candidates": [str(m) for m in unique_matches], "path": None, "sha256": None,
                    "reason": "Multiple candidate paths exist; pass explicit override or expected SHA-256 to disambiguate"}

    chosen = unique_matches[0]
    sha = digest_file(chosen)["sha256"] if kind == "file" else None
    if expected_sha and kind == "file" and sha != expected_sha:
        return {"name": name, "status": "ASSET_SHA_MISMATCH", "required": spec["required"],
                "path": str(chosen), "sha256": sha, "expected_sha256": expected_sha,
                "reason": f"SHA-256 mismatch: observed {sha}, expected {expected_sha}"}
    return {"name": name, "status": "RESOLVED", "required": spec["required"],
            "path": str(chosen), "sha256": sha}


def _substitute(obj: Any, mapping: dict[str, str | None]) -> Any:
    if isinstance(obj, str):
        if obj.startswith("${ASSET:") and obj.endswith("}"):
            key = obj[len("${ASSET:"):-1]
            return mapping.get(key)
        return obj
    if isinstance(obj, list):
        return [_substitute(v, mapping) for v in obj]
    if isinstance(obj, dict):
        return {k: _substitute(v, mapping) for k, v in obj.items()}
    return obj


def _build_dag(bound: dict[str, str], output_dir: Path, cfg_dir: Path, *, device: str = "cuda:0") -> dict[str, Any]:
    out = output_dir.resolve()
    base_cfg = str((cfg_dir / "mot.phase0b.bound.json").resolve())
    det_cfg = str((cfg_dir / "mot.det_eval.bound.json").resolve())
    matrix_cfg = str((cfg_dir / "matrix.phase0b.bound.json").resolve())
    sidecar_dir = out / "sidecars"
    audits_dir = out / "audits"

    def _run_exp(stage_dir: str, cases: list[str]) -> list[str]:
        argv = [
            "-m", "drivesense", "run-experiments",
            "--matrix", matrix_cfg,
            "--config", base_cfg,
        ]
        for c in cases:
            argv.extend(["--case", c])
        argv.extend([
            "--source", bound["bdd_mot_val_images"],
            "--source-kind", "mot",
            "--ground-truth", bound["bdd_mot_val_gt"],
            "--cache", bound["mot_val_cache"],
            "--cache-pin", bound["mot_val_cache_pin"],
            "--split-policy", bound["split_policy"],
            "--evaluation-role", "development",
            "--output", str((out / stage_dir).resolve()),
        ])
        return argv

    e02_cases = [
        "e02-no-appearance-iou", "e02-no-appearance-heuristic",
        "e02-budget-25pct-uncertainty", "e02-budget-40pct-uncertainty",
        "e02-budget-60pct-uncertainty", "e02-budget-80pct-uncertainty",
        "e02-selective-ambiguity-heuristic", "e02-uncertainty-heuristic", "e02-full-heuristic",
    ]
    if bound.get("value_checkpoint") and bound.get("cost_profile"):
        e02_cases.append("e02-historical-value")
    if bound.get("cost_profile"):
        e02_cases.append("e02-offline-equal-count-random")

    e03_cases = [
        "e03-d1-bce-full-raw", "e03-d1-bce-full-corrected",
        "e03-d1-bce-selective-raw", "e03-d1-bce-selective-corrected",
        "e03-d1-rank-full-raw", "e03-d1-rank-full-corrected",
        "e03-d1-rank-selective-raw", "e03-d1-rank-selective-corrected",
    ]
    e04_cases = [
        "e04-v2-window-full-raw", "e04-v2-window-full-corrected",
        "e04-v2-window-selective-raw", "e04-v2-window-selective-corrected",
    ]
    e05_cases = [
        "e05-ambiguity-kalman", "e05-ambiguity-motion-recovery",
        "e05-uncertainty-kalman", "e05-uncertainty-motion-recovery",
        "e05-full-motion-recovery",
    ]

    e01c_d1_bce = [
        str((REPO_ROOT / "scripts/phase0b/prepare_calibration_sidecars.py").resolve()),
        "--model-kind", "d1-bce",
        "--checkpoint", bound["d1_bce_checkpoint"],
        "--output", str((sidecar_dir / "d1-bce.prior.cal.json").resolve()),
    ]
    e01c_d1_rank = [
        str((REPO_ROOT / "scripts/phase0b/prepare_calibration_sidecars.py").resolve()),
        "--model-kind", "d1-rank",
        "--checkpoint", bound["d1_rank_checkpoint"],
        "--output", str((sidecar_dir / "d1-rank.prior.cal.json").resolve()),
    ]
    if bound.get("d1_train_npz"):
        e01c_d1_bce.extend(["--train-npz", bound["d1_train_npz"]])
        e01c_d1_rank.extend(["--train-npz", bound["d1_train_npz"]])
    elif bound.get("d1_train_manifest"):
        e01c_d1_bce.extend(["--train-manifest", bound["d1_train_manifest"]])
        e01c_d1_rank.extend(["--train-manifest", bound["d1_train_manifest"]])

    e01c_v2_win = [
        str((REPO_ROOT / "scripts/phase0b/prepare_calibration_sidecars.py").resolve()),
        "--model-kind", "v2-temporal-window",
        "--checkpoint", bound["v2_window_checkpoint"],
        "--train-npz", bound["v2_temporal_train_npz"],
        "--output", str((sidecar_dir / "temporal-window.prior.cal.json").resolve()),
    ]
    if bound.get("v2_temporal_train_manifest"):
        e01c_v2_win.extend(["--train-manifest", bound["v2_temporal_train_manifest"]])

    tasks = [
        {
            "id": "E00_env_pytest", "stage": "E00", "resource": "gpu" if device != "cpu" else "cpu", "needs": [],
            "argv": ["-m", "pytest", "-q", f"--junitxml={str((audits_dir / 'e00_pytest.xml').resolve())}"],
            "expected_outputs": [str((audits_dir / "e00_pytest.xml").resolve())],
            "acceptance": "0 failed; torch and trackeval tests executed on server",
        },
        {
            "id": "E01A_road_schema", "stage": "E01A", "resource": "cpu", "needs": [],
            "argv": [str((REPO_ROOT / "scripts/phase0b/verify_road_masks_readonly.py").resolve()),
                     "--bdd-root", bound["bdd_root"],
                     "--output", str((audits_dir / "e01a_road_mask_audit.json").resolve()), "--sample-limit", "100"],
            "expected_outputs": [str((audits_dir / "e01a_road_mask_audit.json").resolve())],
            "acceptance": "Read-only schema evidence & explicit verdict (or ABSTAIN)",
        },
        {
            "id": "E01B_cache_audit", "stage": "E01B", "resource": "cpu", "needs": [],
            "argv": [str((REPO_ROOT / "scripts/phase0b/run_cache_audit.py").resolve()),
                     "--cache", bound["mot_val_cache"], "--cache-pin", bound["mot_val_cache_pin"],
                     "--config", base_cfg, "--ground-truth", bound["bdd_mot_val_gt"],
                     "--split-policy", bound["split_policy"], "--role", "development",
                     "--output", str((audits_dir / "e01b_cache_audit_dev.json").resolve())],
            "expected_outputs": [str((audits_dir / "e01b_cache_audit_dev.json").resolve())],
            "acceptance": "Cache pin verified; true recall separated from count ratio",
        },
        {
            "id": "E01C_sidecar_d1_bce", "stage": "E01C", "resource": "cpu", "needs": [],
            "argv": e01c_d1_bce,
            "expected_outputs": [str((sidecar_dir / "d1-bce.prior.cal.json").resolve())],
            "acceptance": "SHA-bound prior sidecar created without modifying .pt",
        },
        {
            "id": "E01C_sidecar_d1_rank", "stage": "E01C", "resource": "cpu", "needs": [],
            "argv": e01c_d1_rank,
            "expected_outputs": [str((sidecar_dir / "d1-rank.prior.cal.json").resolve())],
            "acceptance": "SHA-bound prior sidecar created with exact_posterior_guarantee=False",
        },
        {
            "id": "E01C_sidecar_v2_window", "stage": "E01C", "resource": "cpu", "needs": [],
            "argv": e01c_v2_win,
            "expected_outputs": [str((sidecar_dir / "temporal-window.prior.cal.json").resolve())],
            "acceptance": "SHA-bound prior sidecar verified against temporal-train.npz SHA-256",
        },
        {
            "id": "E02_matched_baselines", "stage": "E02", "resource": "gpu", "needs": ["E00_env_pytest"],
            "argv": _run_exp("e02_baselines", e02_cases),
            "expected_outputs": [str((out / "e02_baselines/results.json").resolve())],
            "acceptance": "All E02 arms passed; no-appearance arms encoded_crops==0",
        },
        {
            "id": "E03_d1_calibration", "stage": "E03", "resource": "gpu",
            "needs": ["E00_env_pytest", "E01C_sidecar_d1_bce", "E01C_sidecar_d1_rank"],
            "argv": _run_exp("e03_d1_calibration", e03_cases),
            "expected_outputs": [str((out / "e03_d1_calibration/results.json").resolve())],
            "acceptance": "All 8 D1 raw vs corrected strict A/B arms passed",
        },
        {
            "id": "E04_v2_window_calibration", "stage": "E04", "resource": "gpu",
            "needs": ["E00_env_pytest", "E01C_sidecar_v2_window"],
            "argv": _run_exp("e04_v2_window", e04_cases),
            "expected_outputs": [str((out / "e04_v2_window/results.json").resolve())],
            "acceptance": "All 4 V2 Window arms passed; selective arms pass v2_missing_query_activated=True",
        },
        {
            "id": "E05_motion_recovery", "stage": "E05", "resource": "gpu", "needs": ["E00_env_pytest"],
            "argv": _run_exp("e05_motion", e05_cases),
            "expected_outputs": [str((out / "e05_motion/results.json").resolve())],
            "acceptance": "All 5 motion arms passed; v2_motion_recovery diagnostics logged",
        },
        {
            "id": "E06_oracle_diagnostics", "stage": "E06", "resource": "cpu", "needs": [],
            "argv": ["-m", "drivesense.v2.oracle_diagnostic",
                     "--cache", bound["mot_val_cache"], "--ground-truth", bound["bdd_mot_val_gt"],
                     "--split-policy", bound["split_policy"], "--role", "development",
                     "--config", base_cfg, "--output-dir", str((out / "e06_oracle").resolve())],
            "expected_outputs": [str((out / "e06_oracle/oracle_summary.json").resolve())],
            "acceptance": "All 4 DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT oracle tracks exported (A, B, C1 keep-FP, C2 drop-FP)",
        },
    ]

    if bound.get("historical_v2_tracks"):
        tasks.append({
            "id": "E00B_historical_tracks_reeval", "stage": "E00B", "resource": "cpu", "needs": ["E00_env_pytest"],
            "argv": ["-m", "drivesense", "evaluate-mot",
                     "--ground-truth", bound["bdd_mot_val_gt"],
                     "--predictions", bound["historical_v2_tracks"],
                     "--output", str((audits_dir / "e00b_historical_reeval.mot.json").resolve())],
            "expected_outputs": [str((audits_dir / "e00b_historical_reeval.mot.json").resolve())],
            "acceptance": "Separates original historical MOT metrics from v2.1 crowd-ID evaluator",
        })

    if bound.get("bdd_det_val_images") and bound.get("bdd_det_val_gt"):
        det_cache = str((out / "e07_det/det_val_lowconf.cache.jsonl").resolve())
        det_pin = str((out / "e07_det/det_val_lowconf.cache.jsonl.pin.json").resolve())
        tasks.extend([
            {
                "id": "E07A_det_raw_cache", "stage": "E07", "resource": "gpu", "needs": ["E00_env_pytest"],
                "argv": ["-m", "drivesense", "cache-detections",
                         "--config", det_cfg, "--source", bound["bdd_det_val_images"],
                         "--source-kind", "sequence", "--output", det_cache],
                "expected_outputs": [det_cache, det_pin],
                "acceptance": "Raw low-threshold (0.001) BDD DET predictions exported for standard AP",
            },
            {
                "id": "E07B_det_standard_ap", "stage": "E07", "resource": "cpu", "needs": ["E07A_det_raw_cache"],
                "argv": ["-m", "drivesense.v2.det_eval",
                         "--ground-truth", bound["bdd_det_val_gt"], "--predictions", det_cache,
                         "--cache-pin", det_pin, "--split-policy", bound["split_policy"],
                         "--output", str((audits_dir / "e07_bdd_det_ap.json").resolve())],
                "expected_outputs": [str((audits_dir / "e07_bdd_det_ap.json").resolve())],
                "acceptance": "Standard COCO-protocol AP50/AP75/AP50:95/AR100 computed with final excluded",
            },
        ])

    tasks.append({
        "id": "E08_pareto_and_resource_summary", "stage": "E08", "resource": "cpu",
        "needs": ["E02_matched_baselines", "E03_d1_calibration", "E04_v2_window_calibration", "E05_motion_recovery"],
        "argv": [str((REPO_ROOT / "scripts/phase0b/run_pareto_summary.py").resolve()),
                 "--run-dir", str((out / "e02_baselines").resolve()),
                 "--run-dir", str((out / "e03_d1_calibration").resolve()),
                 "--run-dir", str((out / "e04_v2_window").resolve()),
                 "--run-dir", str((out / "e05_motion").resolve()),
                 "--output-json", str((audits_dir / "e08_pareto_frontier.json").resolve()),
                 "--output-csv", str((audits_dir / "e08_pareto_frontier.csv").resolve())],
        "expected_outputs": [str((audits_dir / "e08_pareto_frontier.json").resolve()),
                             str((audits_dir / "e08_pareto_frontier.csv").resolve())],
        "acceptance": "Multi-metric Pareto frontier separates causal_online from offline diagnostics",
    })

    return {
        "protocol": "drivesense-v2_1-phase0b-dag-v2",
        "allowed_evaluation_role": "development",
        "locked_roles": ["final"],
        "watchdog": {
            "full_inspection_interval_seconds": 1800,
            "health_check_interval_seconds": 300,
            "stall_diagnosis_seconds": 300,
            "uniform_hard_timeout_seconds": None,
            "note": "No uniform 30-minute kill timeout on healthy long tasks; multi-signal stall inspection only.",
        },
        "tasks": tasks,
    }


def resolve_server_assets(
    *,
    asset_root: Path,
    output_dir: Path,
    expected_digests_path: Path | None = None,
    overrides_path: Path | None = None,
    base_template: Path = REPO_ROOT / "configs/phase0b/mot.phase0b.base.json",
    matrix_template: Path = REPO_ROOT / "configs/phase0b/matrix.phase0b.json",
    device: str = "cuda:0",
) -> dict[str, Any]:
    root = Path(asset_root).resolve()
    out = Path(output_dir).resolve()
    cfg_dir = out / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    expected = read_json(expected_digests_path) if expected_digests_path else {}
    overrides = read_json(overrides_path) if overrides_path else {}

    records: dict[str, dict[str, Any]] = {}
    blocked: list[str] = []
    for name, spec in ASSET_SPECS.items():
        rec = _resolve_one(root, name, spec, expected.get(name), overrides.get(name))
        records[name] = rec
        if rec["status"] in ("ASSET_MISSING", "ASSET_BLOCKED_AMBIGUOUS", "ASSET_SHA_MISMATCH"):
            blocked.append(name)

    # Extra semantic compatibility checks (cache pin & split policy)
    checks: dict[str, Any] = {"cache_pin_valid": False, "split_policy_valid": False}
    if records["mot_val_cache"]["status"] == "RESOLVED" and records["mot_val_cache_pin"]["status"] == "RESOLVED":
        try:
            read_cache_pin(Path(records["mot_val_cache_pin"]["path"]), Path(records["mot_val_cache"]["path"]))
            checks["cache_pin_valid"] = True
        except Exception as exc:
            checks["cache_pin_error"] = str(exc)
            blocked.append("mot_val_cache_pin")
    if records["split_policy"]["status"] == "RESOLVED":
        try:
            pol = load_policy(Path(records["split_policy"]["path"]))
            checks["split_policy_valid"] = True
            checks["development_sequences"] = len(pol["development"])
            checks["final_sequences_locked"] = len(pol["final"])
        except Exception as exc:
            checks["split_policy_error"] = str(exc)
            blocked.append("split_policy")

    status = "BLOCKED" if blocked else "READY"
    result: dict[str, Any] = {
        "protocol": ASSET_RESOLVER_PROTOCOL,
        "status": status,
        "asset_root": str(root),
        "output_dir": str(out),
        "blocked_assets": sorted(set(blocked)),
        "compatibility_checks": checks,
        "assets": records,
    }

    if status == "READY":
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
        # Drop optional value/random cases cleanly if optional artifacts are absent
        if not bound_paths.get("value_checkpoint") or not bound_paths.get("cost_profile"):
            raw_matrix["cases"].pop("e02-historical-value", None)
        if not bound_paths.get("cost_profile"):
            raw_matrix["cases"].pop("e02-offline-equal-count-random", None)
        write_json(cfg_dir / "matrix.phase0b.bound.json", raw_matrix)

        dag = _build_dag({k: v for k, v in bound_paths.items() if v is not None}, out, cfg_dir, device=device)
        write_json(cfg_dir / "phase0b.dag.bound.json", dag)
        result["generated_files"] = {
            "base_config": str((cfg_dir / "mot.phase0b.bound.json").resolve()),
            "det_eval_config": str((cfg_dir / "mot.det_eval.bound.json").resolve()),
            "matrix": str((cfg_dir / "matrix.phase0b.bound.json").resolve()),
            "dag": str((cfg_dir / "phase0b.dag.bound.json").resolve()),
        }

    write_json(out / "resolved_assets.json", result)
    return result


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-digests", type=Path, default=None, help="Optional JSON mapping asset_name -> expected sha256")
    parser.add_argument("--overrides", type=Path, default=None, help="Optional JSON mapping asset_name -> explicit path")
    parser.add_argument("--device", default="cuda:0")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    res = resolve_server_assets(
        asset_root=args.asset_root,
        output_dir=args.output_dir,
        expected_digests_path=args.expected_digests,
        overrides_path=args.overrides,
        device=args.device,
    )
    print(json.dumps({"status": res["status"], "blocked_assets": res["blocked_assets"],
                      "resolved_assets": str(args.output_dir / "resolved_assets.json")}, indent=2))
    if res["status"] != "READY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
