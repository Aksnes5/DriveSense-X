# Phase 0B End-to-End Synthetic Rehearsal Report (Section 16)

**Test Suite**: `tests/test_v2_1_phase0b_rehearsal.py` + `tests/test_v2_1_calibration.py` + `tests/test_v2_1_mechanisms_and_baselines.py`  
**Environment**: Windows 11, Intel Core Ultra 5 325, Python 3.11.9 (CPU-only, no `torch`, no `trackeval`, no GPU)

---

## 15-Point Section 16 Rehearsal Verification Matrix

| # | Rehearsal Check (Section 16) | Local Synthetic Result | Verified By |
| :---: | :--- | :---: | :--- |
| 1 | All DAG commands parse via real `argparse` | **PASS** | `test_sections_1_2_4_asset_resolver_cli_parse_and_ab_audit` (`tasks_checked >= 12`, rejects legacy `matrix`) |
| 2 | All bound configs load cleanly (`load_config` / `resolve`) | **PASS** | `audit_strict_ab_pairs` resolves all 28 cases with 0 unresolved `${ASSET:...}` |
| 3 | All input contracts validated (cache pin, split policy, SHA-256) | **PASS** | `resolve_server_assets` (`cache_pin_valid=True`, `split_policy_valid=True`, catches ambiguous duplicates) |
| 4 | All task dependencies & CPU/GPU separation resolve accurately | **PASS** | `test_sections_14_15_16_watchdog_fault_isolation_recovery_and_handoff` (CPU tasks pass while GPU blocked) |
| 5 | `no-appearance` genuinely disables encoder & enforces 0 crops | **PASS** | `test_p03_no_appearance_profile_and_uncertainty_scheduler` |
| 6 | Calibration sidecars bind cleanly for all 3 models & reject tampering/wrong NPZ | **PASS** | `test_sections_3_5_all_three_sidecars_and_calibration_diagnostics` + `test_v2_1_calibration.py` |
| 7 | Selective missing-query mechanism activates & `MECHANISM_NOT_ACTIVATED` gate works | **PASS** | `test_p02_online_stats_slices_and_mechanism_not_activated_gate` |
| 8 | Oracle diagnostic outputs A / B / C1 (keep-FP) / C2 (drop-FP) & TrackEval JSONL | **PASS** | `test_sections_6_7_oracle_keep_vs_drop_fp_and_bdd_det_ap` (`C1 fp=1`, `C2 fp=0`) |
| 9 | Standard BDD DET AP handles perfect/missed/duplicate/wrong-class/crowd & refuses filtered cache | **PASS** | `test_sections_6_7_oracle_keep_vs_drop_fp_and_bdd_det_ap` |
| 10 | Motion recovery reaches aux candidate -> verified -> committed + conditional calibration CLI | **PASS** | `test_sections_9_10_11_pareto_motion_recovery_and_road_abstain` |
| 11 | Road schema verifier confirms manifest+palette, abstains on sky-only, permutes head/CM | **PASS** | `test_p04_*` + `test_sections_9_10_11_pareto_motion_recovery_and_road_abstain` |
| 12 | Pareto frontier checks multi-obj dominance, separates causal vs offline, blocks mixed latency | **PASS** | `test_p03_pareto_*` + `test_sections_9_10_11_pareto_motion_recovery_and_road_abstain` |
| 13 | Single task failure isolates dependents while independent sibling tasks continue | **PASS** | `test_sections_14_15_16_watchdog_fault_isolation_recovery_and_handoff` |
| 14 | Resuming after clearing fault recovers both failed task & previously blocked dependent | **PASS** | `test_sections_14_15_16_watchdog_fault_isolation_recovery_and_handoff` |
| 15 | Full pipeline live CPU execution (`E01A`, `E01B`, `E06`) + compact SHA handoff bundle | **PASS** | `test_section_16_full_pipeline_dry_run_rehearsal` |

---

## Items Explicitly Remaining `SERVER_VALIDATION_PENDING`

1. PyTorch `.pt` checkpoint loading & CUDA inference (`E00` 3 torch tests, `E01C` direct `torch.load` on server `.pt`, `E02–E05`, `E07A` YOLO11n inference).
2. Official `TrackEval` execution (`E00` 1 trackeval test, `E00B` historical tracks re-evaluation, `E02–E05` `.mot.json` generation, optional TrackEval scoring on `E06` Oracle JSONLs).
3. Linux `systemd-run --user` / `setsid nohup` persistence verification of `scripts/phase0b/launch_phase0b_linux.sh` across SSH disconnect.
4. Real BDD100K development-split quantitative measurements against frozen Gates `G1–G6`.
