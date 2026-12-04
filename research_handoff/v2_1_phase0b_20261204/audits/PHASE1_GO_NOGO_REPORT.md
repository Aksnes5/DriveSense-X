# DriveSense-X V2.1 Phase 0B — Phase 1 Go/No-Go Adjudication Report

**Overall Advisory Decision**: `OPTION_C_PARTIAL_SUPPORT` *(research recommendation only; NOT automatic Phase 1 training authorization)*  
**Gate Specification**: `drivesense-v2_1-frozen-scientific-gates-v1`  
**Evaluated Arms**: `56`  
**Causal Online Pareto Frontier**: `['e02-no-appearance-iou']`

## Independent Pillar Decisions
- **DETECTOR_REMEDIATION_REQUIRED**: `False`
- **CALIBRATED_ASSOCIATION_SUPPORTED**: `True`
- **SELECTIVE_TEMPORAL_SUPPORTED**: `False`
- **RESOURCE_SCHEDULING_SUPPORTED**: `False`
- **MOTION_RECOVERY_SUPPORTED**: `True`
- **CONDITIONAL_MOTION_SUPPORTED**: `False`
- **ROAD_SEMANTICS_SCHEMA_CONFIRMED_NON_BLOCKING**: `False`

## Frozen Gate Verdicts (G1–G6)
| Gate | Verdict | Evidence / Reason |
| :---: | :---: | :--- |
| **G1** | `PASS` | Observation headroom confirmed (path_a_pass=False, path_b_pass=True, human_recall=0.40407443682664057, ped_AP50=0.4195120134917897, oracle_C1_gap=0.14727162754143092) |
| **G2** | `PASS` | Calibration improved Attention with all guardrails & CI95>0 on ['e03_d1_bce_full', 'e03_d1_bce_selective', 'e03_d1_rank_full', 'e03_d1_rank_selective', 'e04_v2_window_full', 'e04_v2_window_selective'] (beats_heuristic=[]) |
| **G3** | `FAIL` | Selective temporal failed budget/frontier/CI/guardrail gate (crops_ok=True, on_frontier=False, ci_low=0.0011434189121758433, violations=[]) |
| **G4** | `INCONCLUSIVE` | G4 incomplete: appearance_has_value=True, efficient_winners=['e02-cap12-uncertainty', 'e02-cap6-uncertainty', 'e02-no-appearance-iou', 'e02-selective-ambiguity-heuristic', 'e02-uncertainty-heuristic'], equal_count_random=UNPROVEN_MISSING_EVALUATED_EQUAL_COUNT_RANDOM |
| **G5** | `INCONCLUSIVE` | G5A=PASS; G5B=INCONCLUSIVE (both required for full G5 PASS) |
| **G6** | `INCONCLUSIVE` | Road schema verdict=ABSTAIN (ABSTAIN_AUXILIARY_ONLY_INSUFFICIENT); keep disabled |

## Paced Deadline Service Scope Note
Phase 0B core DAG executes cache_replay (offline frame-level & event diagnostics only). True paced A6000 millisecond deadline service (5 Hz, 150 ms deadline) is explicitly DEFERRED to an independent follow-up stage and is NOT claimed ready in Phase 0B.
