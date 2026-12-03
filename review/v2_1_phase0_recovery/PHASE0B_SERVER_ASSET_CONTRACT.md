# Phase 0B Server Asset Contract (`drivesense-v2_1-asset-binding-v1`)

## 1. Purpose

Eliminate manual server path patching. The server operator provides **only** `--asset-root <SERVER_ROOT>` and `--output-dir <PHASE0B_OUT>` to [`scripts/phase0b/run_phase0b.py`](file:///D:/Antigravity/worktrees/drivesense-x-v2_1-phase0-recovery/scripts/phase0b/run_phase0b.py) (which invokes [`scripts/phase0b/resolve_server_assets.py`](file:///D:/Antigravity/worktrees/drivesense-x-v2_1-phase0-recovery/scripts/phase0b/resolve_server_assets.py)).

---

## 2. Asset Registry & Fail-Closed Disambiguation Rules

| Asset Key | Kind | Required | Canonical Relative Candidate(s) Under `--asset-root` | Verification Rule |
| :--- | :--- | :---: | :--- | :--- |
| `detector_weights` | File | Yes | `weights/yolo11n.pt` | Exact path or exact SHA-256; never fuzzy filename match. |
| `encoder_checkpoint` | File | Yes | `runs/appearance-dinov2-proj/last.pt` | Exact path or exact SHA-256. |
| `d1_bce_checkpoint` | File | Yes | `runs/assoc-bce/last.pt` | Read-only `.pt`; SHA-256 bound into `d1-bce.prior.cal.json`. |
| `d1_rank_checkpoint` | File | Yes | `runs/assoc-rank/last.pt` | Read-only `.pt`; SHA-256 bound into `d1-rank.prior.cal.json`. |
| `v2_window_checkpoint` | File | Yes | `runs/v2/temporal-window/last.pt` | Read-only `.pt`; SHA-256 bound into `temporal-window.prior.cal.json`. |
| `motion_checkpoint` | File | Yes | `runs/v2/motion.json` | Validated by `ProbabilityMotion.load` contract check. |
| `value_checkpoint` | File | No | `runs/v2/value.json`, `runs/v2/value-rollout-immediate.json` | Optional historical value arm (`e02-historical-value`). |
| `cost_profile` | File | No | `artifacts/v2/cost-profile.json` | Optional for `e02-historical-value` & `e02-offline-equal-count-random`. |
| `mot_val_cache` | File | Yes | `artifacts/cache/mot-val.cache.jsonl` | Verified cryptographically against `mot_val_cache_pin`. |
| `mot_val_cache_pin` | File | Yes | `artifacts/cache/mot-val.cache.jsonl.pin.json` | Verified via `drivesense.cache_contract.read_cache_pin`. |
| `split_policy` | File | Yes | `configs/sequence-policy.json`, `artifacts/sequence-policy.json` | Verified via `drivesense.datasets.partitions.load_policy` (`final` locked). |
| `d1_train_npz` | File | No* | `artifacts/association/train.npz`, `data/prepared/assoc-train.npz`, `artifacts/assoc-train.npz` | Must match checkpoint `data_sha256` if used (*embedded counts in `.pt` also supported). |
| `d1_train_manifest` | File | No | `artifacts/association/train.manifest.json`, `runs/assoc-bce/train.manifest.json` | Auxiliary provenance receipt. |
| `v2_temporal_train_npz` | File | Yes | `artifacts/v2/temporal-train.npz`, `artifacts/temporal/train.npz`, `data/prepared/temporal-train.npz` | **Mandatory exact `data_sha256` match** with `v2_window_checkpoint`. |
| `v2_temporal_train_manifest` | File | No | `artifacts/v2/temporal-train.manifest.json`, `artifacts/temporal/train.manifest.json` | Auxiliary provenance receipt. |
| `bdd_root` | Dir | Yes | `data/raw/bdd100k`, `bdd100k` | Read-only root for drivable mask schema check (`E01A`). |
| `bdd_mot_val_images` | Dir | Yes | `data/raw/bdd100k/images/track/val`, `bdd100k/images/track/val` | Required by `drivesense run-experiments --source`. |
| `bdd_mot_val_gt` | Dir | Yes | `data/raw/bdd100k/labels/box_track_20/val`, `bdd100k/labels/box_track_20/val` | Required by TrackEval, `E01B`, and `E06` Oracle. |
| `bdd_det_val_images` | Dir | No | `data/raw/bdd100k/images/100k/val`, `bdd100k/images/100k/val` | Enables `E07A`/`E07B` standard BDD DET AP (`confidence=0.001`). |
| `bdd_det_val_gt` | File | No | `data/raw/bdd100k/labels/det_20/det_val.json`, `bdd100k/labels/det_20/det_val.json` | Enables `E07B` standard BDD DET AP. |
| `historical_v2_tracks` | File | No | `runs/v2/eval/temporal-window.tracks.jsonl` | Enables `E00B` re-evaluation of unchanged historical tracks under v2.1 crowd-ID evaluator. |

---

## 3. Hard Fail-Closed Status Codes

- `RESOLVED`: Unique file/directory found and all SHA/contract checks passed.
- `ASSET_MISSING`: Required asset absent -> pipeline halts with exit code 2 (`status: "ASSET_BLOCKED"`).
- `ASSET_BLOCKED_AMBIGUOUS`: Multiple candidate paths exist and cannot be uniquely disambiguated by SHA-256 -> **refuses to guess**, requires explicit `--overrides <json>` or `--expected-digests <json>`.
- `ASSET_SHA_MISMATCH`: Observed SHA-256 differs from `--expected-digests` -> halts immediately.

---

## 4. Materialized Bound Outputs (Zero Manual Edits)

When `status == "READY"`, `resolve_server_assets.py` atomically generates:
1. `<OUTPUT_DIR>/resolved_assets.json`
2. `<OUTPUT_DIR>/configs/mot.phase0b.bound.json`
3. `<OUTPUT_DIR>/configs/mot.det_eval.bound.json` (`detector.confidence = 0.001`, `run_profile = "no-appearance"`)
4. `<OUTPUT_DIR>/configs/matrix.phase0b.bound.json` (all `${ASSET:...}` resolved to verified absolute paths)
5. `<OUTPUT_DIR>/configs/phase0b.dag.bound.json` (full executable DAG validated by `audit_matrix_and_cli.py`)
