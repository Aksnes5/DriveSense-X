# Phase 0B CLI & Config-Diff Validation Report (Sections 1 & 4)

**Validation Tool**: `scripts/phase0b/audit_matrix_and_cli.py`  
**Validation Method**: Every command in the generated Phase 0B DAG is parsed directly through the **real `argparse.ArgumentParser`** of its target entrypoint (`drivesense.__main__.parser()`, `drivesense.v2.oracle_diagnostic.build_parser()`, `drivesense.v2.det_eval.build_parser()`, and `build_parser()` on every Phase 0B script) — **NOT** merely `--help`.

---

## 1. Repaired Legacy CLI Errors (Removed Everywhere)

| Deprecated / Invalid CLI (Previous Draft) | Verified Real CLI (Now Enforced by Real Argparse Gate) |
| :--- | :--- |
| `python -m drivesense matrix` | `python -m drivesense run-experiments` |
| `--base <file>` | `--config <file>` |
| `--cases a b c` | `--case a --case b --case c` (`action="append"`) |
| `--role development` | `--evaluation-role development` |
| *(missing required args)* | `--source <images/track/val> --source-kind mot --ground-truth <labels/box_track_20/val>` |

Confirmed negative test (`test_sections_1_2_4_asset_resolver_cli_parse_and_ab_audit`): `parse_dag_command(["-m", "drivesense", "matrix", "--base", "foo.json"])` raises `SystemExit(2)`.

---

## 2. Validated Phase 0B DAG Commands (All Parsed Through Real Argparse)

| Task ID | Stage | Resource | Target Entrypoint | Real Argparse Result |
| :--- | :---: | :---: | :--- | :---: |
| `E00_env_pytest` | E00 | GPU/CPU | `pytest` | PASS |
| `E00B_historical_tracks_reeval` *(optional)* | E00B | CPU | `drivesense evaluate-mot` | PASS |
| `E01A_road_schema` | E01A | CPU | `scripts/phase0b/verify_road_masks_readonly.py` | PASS |
| `E01B_cache_audit` | E01B | CPU | `scripts/phase0b/run_cache_audit.py` | PASS |
| `E01C_sidecar_d1_bce` | E01C | CPU | `scripts/phase0b/prepare_calibration_sidecars.py` | PASS |
| `E01C_sidecar_d1_rank` | E01C | CPU | `scripts/phase0b/prepare_calibration_sidecars.py` | PASS |
| `E01C_sidecar_v2_window` | E01C | CPU | `scripts/phase0b/prepare_calibration_sidecars.py` | PASS |
| `E02_matched_baselines` | E02 | GPU | `drivesense run-experiments` (11 cases) | PASS |
| `E03_d1_calibration` | E03 | GPU | `drivesense run-experiments` (8 cases) | PASS |
| `E04_v2_window_calibration` | E04 | GPU | `drivesense run-experiments` (4 cases) | PASS |
| `E05_motion_recovery` | E05 | GPU | `drivesense run-experiments` (5 cases) | PASS |
| `E06_oracle_diagnostics` | E06 | CPU | `drivesense.v2.oracle_diagnostic` | PASS |
| `E07A_det_raw_cache` *(when DET val present)* | E07 | GPU | `drivesense cache-detections` | PASS |
| `E07B_det_standard_ap` *(when DET val present)* | E07 | CPU | `drivesense.v2.det_eval` | PASS |
| `E08_pareto_and_resource_summary` | E08 | CPU | `scripts/phase0b/run_pareto_summary.py` | PASS |

---

## 3. Strict Final-Merged Config A/B Audit (8/8 Pairs Verified)

`audit_strict_ab_pairs` merges every case through `drivesense.experiments.resolve` and verifies **zero unintended field drift** (identical checkpoint, scheduler, detector, encoder, matcher thresholds, memory, seed) on all 8 formal A/B pairs:

1. `e03_d1_bce_full`: diffs ONLY on `association_calibration.*` — **PASS**
2. `e03_d1_bce_selective`: diffs ONLY on `association_calibration.*` — **PASS**
3. `e03_d1_rank_full`: diffs ONLY on `association_calibration.*` — **PASS**
4. `e03_d1_rank_selective`: diffs ONLY on `association_calibration.*` — **PASS**
5. `e04_v2_window_full`: diffs ONLY on `v2.temporal_calibration*` — **PASS**
6. `e04_v2_window_selective`: diffs ONLY on `v2.temporal_calibration*` — **PASS**
7. `e05_ambiguity_motion`: diffs ONLY on `v2.motion*` — **PASS**
8. `e05_uncertainty_motion`: diffs ONLY on `v2.motion*` — **PASS**

Drift-injection negative test (`seed=999` injected into `e03-d1-bce-full-corrected`) confirmed immediate audit rejection (`passed == False`).
