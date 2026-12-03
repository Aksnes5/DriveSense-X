# DriveSense-X V2.1 — Phase 0A Implementation Report

**Branch**: `research/v2.1-phase0-recovery`  
**Base Commit (Server Effective Code)**: `454f8a4bbf1275e0fa6af3874a6c264409747136`  
**Reference Handoff Commit (Read-Only)**: `62593ec035641135da428b3eae17867e8881fbb4` (`server/v2-final-delivery-20261203`)  
**Original Frozen Baseline**: `2aba0df75d2bc15535af84fb92337dca9423fd35`  
**Local Main (`c7a91c2`) Disposition**: Audited and **deliberately not merged** — `c7a91c2` adds 1,505 lines of `road_wait_path*.py` for the narrow road-wait sub-branch, which is out of scope for Phase 0A recovery and disabled by default in Phase 0B.  
**Environment**: Windows 11, Intel Core Ultra 5 325, Python 3.11.9, `pytest` 9.1.1, `numpy` 2.4.6, `scipy` 1.17.1, `Pillow` 12.3.0, `PyYAML` 6.0.3 (**no local `torch`, no local `trackeval`, no GPU**).

> **Scientific Honesty Notice**: Phase 0A implements and locally unit-tests engineering, calibration, schema, evaluation, and diagnostic repairs on synthetic fixtures and historical JSONs. **No real-data HOTA recovery is claimed in Phase 0A.** All real-data, PyTorch, TrackEval, and A6000 GPU validations are explicitly marked `SERVER_VALIDATION_PENDING` and packaged for Phase 0B.

---

## 1. Summary of Completed Phase 0A Modules & Fixes

| Workstream | Files Added / Modified | Core Capability Implemented | Verification Status |
| :--- | :--- | :--- | :--- |
| **P0-1 Association Calibration Repair** | `drivesense/learning/calibration.py` (new), `drivesense/learning/association.py`, `drivesense/learning/temporal.py`, `drivesense/v2/temporal.py`, `drivesense/core.py`, `drivesense/v2/config.py`, `drivesense/v2/binding.py`, `drivesense/experiments.py` | 4 explicit calibration modes (`legacy_raw`, `weighted_bce_prior_correction`, `temperature_scaling`, `affine_logit_calibration`); exact `log(pos_weight)` prior inverse; SHA-256-bound sidecar without touching `.pt`; rejects missing metadata/guessing and `final`-split fitting; double-calibration guard; `exact_posterior_guarantee=False` whenever ranking/window auxiliary losses exist; 100% `case_identity` hash backward-compatibility. | Local CPU unit tests PASS (12 tests in `tests/test_v2_1_calibration.py`); Torch/real-checkpoint scoring `SERVER_VALIDATION_PENDING`. |
| **P0-2 Real Selective Temporal Diagnostics & Gate** | `drivesense/tracking/tracker.py`, `drivesense/runtime.py`, `drivesense/gates.py`, `drivesense/v2/integration.py` | Online counters across all 4 query/history slices (`missing_with_history`, `missing_without_history`, `present_with_history`, `present_without_history`), accept/reject/new-track rates, low-support slice flag (`<30`), and `MECHANISM_NOT_ACTIVATED` hard gate when V2 temporal runs with 0 missing queries (`v2_missing_query_activated: true`). | Local CPU unit tests PASS; server 2×2 selective vs full activation `SERVER_VALIDATION_PENDING`. |
| **P0-3 Matched-Resource Baselines & Pareto Engine** | `drivesense/core.py`, `drivesense/gates.py`, `drivesense/runtime.py`, `drivesense/tracking/scheduling.py`, `drivesense/v2/config.py`, `drivesense/v2/tracker.py`, `drivesense/v2/pareto.py` (new) | Formal `run_profile="no-appearance"` (zero encoder/association checkpoints, `encoded_crops==0` gate); causal `"uncertainty"` scheduler policy; `v2.crop_random_count` equal-count random diagnostic hook; automated multi-metric Pareto frontier analyzer separating `causal_online` from `offline_diagnostic_replay` and writing LF-only CSV + JSON. | Local CPU unit tests PASS; server Pareto run `SERVER_VALIDATION_PENDING`. |
| **P0-4 Road Label Schema & Channel Permutation** | `drivesense/v2/road.py`, `drivesense/v2/road_semantic_audit.py` | Explicit `CANONICAL_LABEL_SCHEMA=("direct","alternative","background")` and `SOURCE_LABEL_SCHEMAS` (`bdd100k-drivable-2020`, `bdd100k-drivable-2018`); `remap_road_mask` (refuses unknown schema/IDs, preserves `255`); `permute_road_head` + CLI `permute-head`; `remap_confusion_matrix`; CLI requires explicit `--source-label-schema`. | Local CPU unit tests PASS + exact re-derivation on historical `road-semantic-dev.json`; server raw PNG audit `SERVER_VALIDATION_PENDING`. |
| **P0-5 Complete TrackEval Metrics & Re-export** | `drivesense/evaluation.py`, `drivesense/v2/mot_summary.py` (new) | Exports `LocA`, `TP`, `FP`, `FN`, `Frag`, `GT_Dets`, `IDTP`, `IDFP`, `IDFN`, explicit `summary` (`HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_BIKE`, `HOTA_CLASS_MACRO`, `HOTA_DETECTION_WEIGHTED`, etc.) and `per_sequence`; fixes `id=None` crowd/distractor identity collision in `mot_ground_truth`; `mot_summary.py` re-exports historical `.mot.json` preserving `null` for missing fields. | Local CPU unit tests PASS; live TrackEval execution `SERVER_VALIDATION_PENDING`. |
| **P0-6 Detection Cache Audit & Oracle Harnesses** | `drivesense/v2/cache_audit.py` (new), `drivesense/v2/oracle_diagnostic.py` (new) | CPU-only cache auditor strictly separating one-to-one `standard_detector_recall_at_iou`, `proposal_matching_coverage`, `high_conf_true_recall`, `low_conf_recovered_recall_gain`, and `high_conf_count_to_gt_ratio_NOT_RECALL`, stratified by class/group/size/occlusion/confidence/miss-streak; diagnostic-only (`DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT=True`) GT-boxes+real-tracker and real-detections+oracle-identity harnesses. | Local CPU unit tests PASS; full BDD dev cache audit `SERVER_VALIDATION_PENDING`. |
| **P0-7 Conditional Motion Calibration Interface** | `drivesense/v2/motion.py` | Added `ConditionalProbabilityMotion`, `ConditionalCalibrationReport`, and `calibrate_conditional_motion` stratified by `(age, scale)` with minimum-stratum fallback to global scale, joint coverage + ellipse area reporting, and explicit sequence-correlation exchangeability caveats. | Local CPU unit tests PASS; server replay validation `SERVER_VALIDATION_PENDING`. |
| **P1 Road-Wait Full Call-Chain Audit** | `tests/test_v2_1_mechanisms_and_baselines.py` (`test_p1_road_wait_full_call_chain_reaches_promotion_only_under_narrow_contention`) | Traced `V2Tracker` → `RoadReserveWait` → `unique_road_predecessors` → `plan_crops`. Verified road-wait is **NOT** syntactically dead code, but its activation window is extraordinarily narrow (requires confirmed VRU track with empty appearance memory + unique predecessor + contiguous frame + denied same-tier competition; `reobservation_candidate` resets `misses=0` upon match so it cannot carry wait). Disabled in default Phase 0B configs while keeping code/tests intact. | Full synthetic counterexample PASS. |
| **Cross-Platform Test Hygiene** | `tests/test_server_fixes.py` | Fixed pre-existing Windows-only path separator assertion (`str(P("/tmp/x"))` instead of hardcoded POSIX `"/tmp/x"`). | Local Windows PASS (Linux compatible). |
| **Phase 0B Server Package** | `configs/phase0b/*`, `scripts/phase0b/*` | Ready-to-run base config, 16-arm Phase 0B matrix (`E02–E05`), sidecar builder, read-only road-mask verifier, cache auditor wrapper, and Pareto summary wrapper. | AST/JSON/CLI `--help` PASS; server execution `SERVER_VALIDATION_PENDING`. |

---

## 2. Historical Seal & Backward-Compatibility Guarantees

1. **Zero modification to historical assets**: Neither `research_handoff/v2_server_20261203/`, nor any historical `.mot.json` / `.runtime.json` / `final-seal.json`, nor `main` (`c7a91c2`) was modified.
2. **Exact `case_identity` preservation**: `drivesense/experiments.py` strips default-only new fields (`association_calibration == {}`, `v2.temporal_calibration == "legacy_raw"`, `v2.temporal_calibration_sidecar is None`, `v2.crop_random_count is None`) before hashing, verified by `test_case_identity_backward_compatible_with_new_default_fields`.
3. **Default behavior preserved**: All legacy configurations continue to run `legacy_raw` scoring, existing `RoadHead` checkpoints load seamlessly without `label_schema`, and all historical tests remain green.

---

## 3. Local Verification Receipt

- **Full `pytest` suite (`D:\Antigravity\worktrees\drivesense-x-v2_1-phase0-recovery`)**:
  - **572 passed, 0 failed, 4 skipped** (`18 subtests passed`, runtime `42.02s`).
  - The 4 skipped tests are exclusively `torch` (3) and `trackeval` (1) integration tests unavailable on the CPU-only Windows laptop (`SERVER_VALIDATION_PENDING`).
- **Python AST check**: 162/162 `.py` files parsed with 0 syntax errors.
- **JSON configuration check**: 18/18 `.json` files under `configs/` parsed cleanly.
- **CLI `--help` check**: 11/11 CLI entrypoints (`drivesense`, `drivesense.v2`, `pareto`, `mot_summary`, `cache_audit`, `road`, `road_semantic_audit`, and all 4 `scripts/phase0b/*.py`) exited with code `0`.

---

## 4. Items Explicitly Marked `SERVER_VALIDATION_PENDING`

1. Live PyTorch checkpoint loading & inference with `weighted_bce_prior_correction` (`E03` D1 `assoc-bce`/`assoc-rank`, `E04` V2 `temporal-window`).
2. Extracting exact `positive_pairs`/`negative_pairs` from server `temporal-train.npz` via `scripts/phase0b/prepare_calibration_sidecars.py`.
3. Official `TrackEval` execution confirming `summary` (`HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_CLASS_MACRO`, `HOTA_DETECTION_WEIGHTED`) and `TP/FP/FN/Frag` export.
4. Read-only inspection of server native BDD100K drivable PNG masks (`scripts/phase0b/verify_road_masks_readonly.py`).
5. Full BDD100K development detection cache audit (`scripts/phase0b/run_cache_audit.py`) and oracle upper-bound runs (`E01`).
6. Paced A6000 latency checks (only after Phase 0B development Go-gate passes).
