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
