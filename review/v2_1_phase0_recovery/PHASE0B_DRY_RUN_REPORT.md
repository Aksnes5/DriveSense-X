# Phase 0B Synthetic Rehearsal & Adversarial Counterexample Report (V2)

- **Branch**: `research/v2.1-phase0-recovery`
- **Local Verification Suites**:
  - `tests/test_v2_1_blocking_closure.py` (5 comprehensive test groups covering all 18 Section 16 adversarial counterexamples + all 7 Section 1 GPU guard scenarios)
  - `tests/test_v2_1_phase0b_rehearsal.py` (6 end-to-end synthetic rehearsal tests covering asset binding, real `argparse` CLI audit, 3-model sidecars, Oracle A/B/C1/C2, BDD DET AP, Pareto/Motion/Road, Watchdog, and full pipeline dry-run + handoff)
- **Measured Result**: `11 passed in 7.58s` (within full repository suite `583 passed, 4 skipped, 18 subtests passed in 39.95s`).

---

## 1. Single-Lifecycle Unattended External GPU Recovery Receipt (Section 2)

Verified in `tests/test_v2_1_blocking_closure.py::test_section_2_single_lifecycle_unattended_gpu_recovery_without_second_execute`:
- **Setup**: A single `WatchdogDAGRunner.execute()` invocation runs 3 tasks: `T_cpu_independent` (`resource="cpu"`), `T_gpu_main` (`resource="gpu"`, `min_free_mib=4096`), and `T_downstream_cpu` (`needs=["T_gpu_main"]`).
- **Simulated External Blocker**: The injected `gpu_snapshot_fn` reports VideoLLaMA2 occupying 22,000 MiB (only 2,000 MiB free) on polls 1 and 2, then frees the GPU (46,000 MiB free, zero foreign processes) starting on poll 3.
- **Verified Behavior (ONE `execute()` call — NO second `execute()` or new runner)**:
  1. `T_cpu_independent` executes immediately and reaches `SCIENTIFIC_PASS` while GPU is blocked.
  2. `T_gpu_main` transitions to `EXTERNAL_BLOCKED_TRANSIENT` (not terminal exit) and waits cleanly for the `external_recheck_seconds` cadence.
  3. On poll 3, the same `execute()` loop automatically re-checks GPU availability, promotes `T_gpu_main` -> `RUNNING` -> `SCIENTIFIC_PASS`, and immediately runs `T_downstream_cpu` -> `SCIENTIFIC_PASS`.
  4. Verified receipt assertions: `gpu_polls >= 3`, `exec_report["external_wait_cycles"] >= 1`, all 3 tasks terminal `SCIENTIFIC_PASS`.

---

## 2. Multi-Signal Stall Teardown vs Quiet Live CPU Task Receipt (Section 3)

Verified in `tests/test_v2_1_blocking_closure.py::test_section_3_hung_stall_teardown_and_live_quiet_cpu_task_not_killed`:
- **`T_hung`** (silent `time.sleep(30)`): After `stall_confirm_checks=2` consecutive intervals with zero CPU-time increase, zero I/O-byte increase, zero task GPU activity, and zero output-file growth, the Watchdog writes `watchdog/stall_diagnostics/T_hung.attempt1.stall.json`, terminates ONLY its own process tree (`kill_own_process_tree`), cleans invalid partial outputs, preserves logs, and marks `FAILED`.
- **`T_quiet_cpu_busy`** (prints zero stdout/stderr while performing active CPU math before writing its output): OS process CPU time (`GetProcessTimes` on Windows / `/proc/<pid>/stat` on Linux) increases continuously, so the Watchdog classifies it `HEALTHY_ACTIVE` and NEVER kills it. Task completes as `SCIENTIFIC_PASS`.

---

## 3. Complete Section 16 Adversarial Counterexample Checklist (18 / 18 Passed)

| # | Adversarial Counterexample | Expected Fail-Closed / Protection Behavior | Test Location | Result |
|---|---|---|---|---|
| 1 | Checkpoint wrong SHA-256 under default pinned historical contract | Marked `ASSET_SHA_MISMATCH`; dependent tasks permanently blocked | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 2 | Optional checkpoint (`runs/v2/value.json`) missing | Blocks ONLY dependent `e02-historical-value`; `E01A_road_schema` and unrelated tasks stay `READY` | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 3 | GPU occupied by external project (`VideoLLaMA2`, incl. 0% util w/ VRAM held) | GPU task enters `EXTERNAL_BLOCKED_TRANSIENT`; foreign process NEVER killed | `test_v2_1_blocking_closure.py::test_section_1_gpu_protection_all_seven_scenarios` | **PASSED** |
| 4 | GPU occupied then freed during ONE `execute()` call | CPU task runs immediately; GPU task & downstream auto-recover in same lifecycle | `test_v2_1_blocking_closure.py::test_section_2_single_lifecycle_unattended_gpu_recovery_without_second_execute` | **PASSED** |
| 5 | Subprocess truly hangs (`time.sleep`) | Confirmed stall -> `stall.json` saved -> own process tree killed -> partial outputs cleaned | `test_v2_1_blocking_closure.py::test_section_3_hung_stall_teardown_and_live_quiet_cpu_task_not_killed` | **PASSED** |
| 6 | Subprocess prints nothing for long period while actively burning CPU | Classified `HEALTHY_ACTIVE` via OS CPU time -> NOT killed -> succeeds | `test_v2_1_blocking_closure.py::test_section_3_hung_stall_teardown_and_live_quiet_cpu_task_not_killed` | **PASSED** |
| 7 | Duplicate runner launched against same output directory | Refused immediately with `DUPLICATE_INSTANCE_RUNNING` via `O_CREAT\|O_EXCL` lock | `test_v2_1_blocking_closure.py::test_sections_4_5_lock_orphan_and_content_addressed_resume_invalidation` | **PASSED** |
| 8 | Live orphan process PID + `start_time` still active on resume | Refused with `ORPHAN_TASK_STILL_RUNNING` | `test_v2_1_blocking_closure.py::test_sections_4_5_lock_orphan_and_content_addressed_resume_invalidation` | **PASSED** |
| 9 | Input/config edited on resume | Changed task `T_A` + downstream `T_B` invalidated & re-run; unrelated `T_C` safely reused (`attempts == 1`) | `test_v2_1_blocking_closure.py::test_sections_4_5_lock_orphan_and_content_addressed_resume_invalidation` | **PASSED** |
| 10 | Completed output file tampered on disk | Receipt SHA-256 mismatch detected -> invalidated & cleanly regenerated | `test_v2_1_blocking_closure.py::test_sections_4_5_lock_orphan_and_content_addressed_resume_invalidation` | **PASSED** |
| 11 | `E00` pytest exits 0 but JUnit XML shows all tests skipped | Rejected (`engineering_ok == False`) by `e00_pytest` validator | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 12 | Output JSON exists on disk but required metric fields are missing | Rejected (`engineering_ok == False`) by `e01b_cache_audit` validator | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 13 | Equal-count random control vs reference scheduler | Matches exact per-frame reference counts `[2, 1]` (`COMMON_STATE_STRICT_MATCH`), NOT fixed 4 | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 14 | Oracle summary exists but official TrackEval `.mot.json` missing | Rejected (`engineering_ok == False`) by `e06_oracle` trackeval validator | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 15 | `final` split leaked into DET val or E00B historical tracks | Excluded pre-inference in `E07_0`; hard-refused (`SPLIT_LEAKAGE_REFUSED`) in `E00B` | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 16 | Scientific Gate fails (e.g. G4 full appearance gain < +0.010) | `engineering_status == ENGINEERING_VALIDATED`, `scientific_status == SCIENTIFIC_FAIL`, no infinite retry | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 17 | Handoff bundle missing required summary or containing secret token (`ghp_`) | Fail-closed: `HANDOFF_MISSING_REQUIRED_FILES` and `HANDOFF_SENSITIVE_CONTENT_BLOCKED` | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |
| 18 | Single arm missing in E08 paired A/B synthesis | Flagged `INSUFFICIENT_EVIDENCE_MISSING_ARM` without blocking/crashing E08 | `test_v2_1_blocking_closure.py::test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples` | **PASSED** |


---

## 4. Round-2 Scientific Gate Adversarial Counterexamples (18 / 18 Passed) + Valid Positive & Real-Producer Receipts

Verified in `tests/test_v2_1_scientific_gates.py` (within `16 passed in 8.49s` and full suite `588 passed, 4 skipped, 18 subtests passed in 38.85s`):

| # | Adversarial Counterexample / Positive Check | Verified Actual Behavior | Result |
|---|---|---|---|
| 1 | AP50 missing while HUMAN recall >= 0.55 | `G1 == INCONCLUSIVE` (never false `PASS`) | **PASSED** |
| 2 | Only C2 drop-FP Oracle improved | `G1 != PASS`, `c2_drop_fp_excluded_from_gate == True` | **PASSED** |
| 3 | HUMAN improved while `HOTA_VEHICLE` missing | `G2 == INCONCLUSIVE` (`MISSING_GUARDRAIL_EVIDENCE`) | **PASSED** |
| 4 | HUMAN improved while FP exceeds +5% | `G2 == FAIL` | **PASSED** |
| 5 | IDSW reduced (10 -> 1) while TP dropped > 2% | `G2 == FAIL` | **PASSED** |
| 6 | `e02-full-heuristic` missing | `G3 == INCONCLUSIVE` | **PASSED** |
| 7–8 | Missing-query active & on causal Pareto frontier, but CI straddles 0 | `on_causal_online_frontier == True` AND `G3 == INCONCLUSIVE` | **PASSED** |
| 9 | Equal-count random only completed sampling plan (Level A) | `G4 == INCONCLUSIVE` (sub-claims 1 & 2 True, random superiority False) | **PASSED** |
| 10 | Motion AssA improved while FP exceeds +3% | `G5A == FAIL`, `G5 == FAIL` | **PASSED** |
| 11 | Motion coverage improved while mean ellipse area ratio 1.50 > 1.25 | `G5B == FAIL`, `G5 == FAIL` | **PASSED** |
| 12 | Only 1 valid common sequence | `statistically_valid_for_gate == False` (`INSUFFICIENT_SEQUENCES_INCONCLUSIVE`) | **PASSED** |
| 13 | G5 fails while G1–G4 pass | `phase1_decision == OPTION_C_PARTIAL_SUPPORT` (NEVER `OPTION_C_FULL_GO`) | **PASSED** |
| 14 | DET image with unknown video identity | Rejected pre-inference (`INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE`); `--allow-unmapped-non-final` absent from formal DAG | **PASSED** |
| 15 | E06/E07 not yet terminal | `E08` waits until ALL 38 `all_terminal_needs` settle | **PASSED** |
| 16 | One upstream task (`T_E07`) permanently fails | `E08` still executes and outputs honest partial synthesis | **PASSED** |
| 17 | Previously failed `T_E07` later succeeds on resume | Old `E08` auto-invalidated via receipt fingerprint and re-synthesizes fresh evidence | **PASSED** |
| 18 | Missing raw output field (`feature_extraction_calls`) | Rejected (`engineering_ok == False`), never defaulted to `0` | **PASSED** |
| **POS** | Valid positive complete fixture (`G1–G6`) | All `G1–G6 == PASS` and `phase1_decision == OPTION_C_FULL_GO` | **PASSED** |
| **REAL** | Real producer functions (`build_mot_summary`, `audit_frame_pairs`, `evaluate_coco_protocol_numpy`, `run_real_detections_with_oracle_identity`, `events.sequence_metrics`, `run_common_state_random_counterfactual`, `motion_audit._summarize`) | 100% schema compatible with `acceptance.py` and `run_e08_synthesis.py` | **PASSED** |


---

## 5. Round-3 Real TrackEval Interface & Historical Artifact Regression Receipt (20 / 20 Passed)

Verified in `tests/test_trackeval_real_interface.py` + `tests/test_workflow.py::test_pinned_trackeval_on_synthetic_sequence` with **actual SHA-verified official pinned TrackEval (`12c8791b`)** (`594 passed, 3 skipped, 18 subtests passed in 59.58s`):
- **Layer 1 (33/33 real historical dev `.mot.json` files)**: Verified exact recovery of `core-quality-rank-r1/quality-full-heuristic.mot.json` (`HOTA_HUMAN=0.184304`, `HOTA_DETECTION_WEIGHTED=0.327734`, `HOTA_CLASS_MACRO=0.168196`, `IDSW_ALL_CLASSES=8946` without tripling, `unknown_categories_ignored=[]`, `all_class_count_cross_check_mismatches={}`).
- **Layer 2 (Real official pinned TrackEval micro-integration)**: 6-sequence synthetic BDD100K dataset (perfect match, ID switch, FN, imbalanced pedestrian/rider on `seq_00`, `FP_ONLY_NO_GT` on `seq_05`, 6 empty classes) executed through `drivesense.evaluation.evaluate_mot()` producing schema-v2 `.mot.json` with exact official per-sequence `HUMAN` & `VEHICLE`.
- **Layer 3 (Full E08 call chain)**: Real `evaluate_mot()` outputs passed `acceptance.py` (which rejects stale v1 schemas) -> `paired_sequence_bootstrap` (6 sequences including retained `seq_05` `FP_ONLY_NO_GT`) -> `run_e08_synthesis.py` -> `G2 == PASS`.


---

## 6. Round-4 Zero-Server-Agent Ops & Windows Remote/Analysis Receipts

Verified in `tests/test_v2_1_zero_agent_ops.py` (4/4 passed):
- `server_env_check.py`: blocks on Git SHA mismatch / insufficient disk / missing required GPU deps while treating external GPU occupancy as a transient warning (Watchdog waits unattended).
- `watchdog.py`: deterministic 12-class failure diagnosis writes `watchdog/failure_diagnostics/<tid>.failure.json` (incl. `LOCAL_SOURCE_FIX_REQUIRED`, traceback tail, GPU/RAM/disk, affected downstream tasks) while independent sibling tasks continue; rich 1800s snapshot records task counts, resources, receipts, and handoff status.
- `remote_ctl.py` & `analyze_handoff.py`: OpenSSH stdlib-only controller refuses plaintext credentials and enforces `--confirm-remote-exec` on mutating actions; local read-only analyzer produces LF-only `comparison_table.csv`, `ablation_deltas.md`, `local_gate_recheck.json`, and `local_analysis_report.md` without modifying server artifacts.
