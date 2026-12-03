# Uncertainty-Driven Research Gates — Frozen Pre-Execution Protocol (Option C Go/No-Go)

**Protocol Status**: **FROZEN BEFORE PHASE 0B SERVER EXECUTION.**  
**Machine-Readable Specification**: `configs/phase0b/scientific_gates.v2_1.json` (`drivesense-v2_1-frozen-scientific-gates-v1`) — single source of truth read directly by `scripts/phase0b/run_e08_synthesis.py` and `scripts/phase0b/acceptance.py`.  
**Hard Scientific Rule**: Thresholds, guardrails, and statistical rules below MUST NOT be relaxed or adjusted post-hoc after inspecting Phase 0B server outputs. Any `OPTION_C_FULL_GO` / `OPTION_C_PARTIAL_SUPPORT` output is an **advisory research recommendation only** and does NOT constitute automatic authorization to start Phase 1 training.

---

## 1. Mandatory Statistical & Guardrail Invariants (Apply to EVERY Gate)

No metric gain may be declared a "pass" unless ALL cross-cutting invariants hold simultaneously (missing any required guardrail field NEVER defaults to `0` or `True` and resolves to `INCONCLUSIVE`):

1. **Minimum Effective Sample, Sequence & Class Support**:
   - Mechanism-level diagnostics require **$\ge 200$ total evaluated pairs/events** and **$\ge 30$ samples per reported slice/stratum** (`< 30` flagged `LOW_SUPPORT_INCONCLUSIVE`).
   - Per-class claims require `GT_Dets_HUMAN >= 100` and `GT_Dets_VEHICLE >= 500`, with identical `GT_Dets` denominators between control and treatment.
   - **Pre-Registered Minimum Sequence Support**: `min_paired_sequences >= 5` valid common development sequences (and `>= 80%` coverage of `split_policy["development"]` when policy is supplied), with zero non-finite sequence entries and zero scope mismatch. A 1-sequence positive delta is **`INSUFFICIENT_SEQUENCES_INCONCLUSIVE`** and CANNOT pass any gate.
2. **Sequence-Level Paired Confidence Intervals vs Official Aggregate Delta**:
   - Pairwise comparisons report **both** the sequence-equal-weight paired mean delta $\bar{\Delta}_s$ (with 95% sequence-level paired bootstrap CI, $B = 2{,}000$, seed 19, win/tie/loss counts) **and** the official TrackEval `COMBINED_SEQ` aggregate delta — explicitly noting they are NOT algebraically equivalent.
   - **Pareto non-dominance alone is NOT statistical significance**: An arm on `frontier_causal_online` whose 95% sequence-level bootstrap CI straddles `0` or lacks sufficient sequence support is **`INCONCLUSIVE_WITHIN_NOISE`**.
3. **FP / FN & Track-Lifecycle Guardrails (Anti-Gaming)**:
   - **IDSW / Lifecycle Guardrail**: An IDSW reduction is **INVALID** if `TP_HUMAN` drops by $> 2\%$ or `FN_HUMAN` increases by $> 2\%$ or `DetA_HUMAN` drops by $> 0.005$.
   - **FP Guardrail**: `FP_ALL_CLASSES` must not inflate by $> +5\%$ (`> +3%` for G5) relative to matched control without net positive `MOTA_DETECTION_WEIGHTED` and `HOTA_DETECTION_WEIGHTED` (no override permitted for G5).
   - **Multi-Group Guardrail**: No `HOTA_HUMAN` claim is accepted if `HOTA_VEHICLE` drops by $> 0.005$ (`> 0.003` for G5) or `HOTA_DETECTION_WEIGHTED` regresses.
4. **Measurement-Mode & Scope Honesty**:
   - Phase 0B core DAG runs `cache_replay` (offline frame & event diagnostics only). True paced A6000 millisecond deadline service (5 Hz, 150 ms deadline) is **explicitly deferred** to a follow-up stage.
   - Causal online arms (`causal_online`) are evaluated strictly on `frontier_causal_online`; sampling plans (`A_RANDOM_ACTION_PLAN_ONLY`), fixed-count-4 random (`D_FIXED_COUNT4_RANDOM_CONTROL`), local counterfactuals (`B_COMMON_STATE_COUNTERFACTUAL_REPLAY`), and Oracle arms (`DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT`) are strictly separated from full-sequence closed-loop claims.

---

## 2. Frozen Phase 0B → Phase 1 Quantitative Gates (`G1` – `G6`)

| Gate | Experiment Evidence | Frozen `PASS` Criterion (Development Split) | Guardrails & Sub-Claims | If `FAIL` or `INCONCLUSIVE` |
| :--- | :--- | :--- | :--- | :--- |
| **G1: Observation Ceiling** | **E01B + E06 (Oracle A/C1) + E07 (Dev-Only DET AP)** | **Path A**: `E01B` `HUMAN` `standard_detector_recall_at_iou >= 0.55` **AND** `E07B` `AP50(pedestrian) >= 0.40` (BOTH required); **OR Path B**: `HOTA_HUMAN(C1_keep_fp) - HOTA_HUMAN(A_real_tracker) >= +0.040` on matched sequence scope. | **C2 (`drop_fp`) strictly excluded**. Missing AP50 makes Path A incomplete (never `PASS`). | **FAIL** (both paths complete & failed): `DETECTOR_REMEDIATION_REQUIRED`. **INCONCLUSIVE**: collect missing Path A/B evidence. |
| **G2: Calibration Recovery** | **E03 (8 D1 arms) + E04 (4 V2 Window arms)** | Strict A/B pair improves over `legacy_raw` by `>= +0.015 HOTA_HUMAN` **OR** `>= +0.020 AssA_HUMAN` (TrackEval aggregate AND sequence-level 95% bootstrap `CI95_low > 0`, `>= 5` seqs). | ALL guardrails (`DetA`, `FP <= +5%`, `TP/FN <= 2%`, `VEH <= 0.005`, `DetW >= 0`, class support, matched scope). Separately reports `calibration_improves_attention_over_raw` vs `calibrated_attention_beats_heuristic`. | **FAIL**: inspect auxiliary-loss distortion / simplify Pillar C to uncertainty-gated heuristic fusion. |
| **G3: Real Selective Temporal Activation** | **E04 (`e04-v2-window-selective-corrected`) + `e02-full-heuristic` + `e02-no-appearance-heuristic`** | Valid `e02-full-heuristic` (`crops > 0`) required; `missing_query_pairs >= 200`; `slice_counts.missing_with_history >= 100`; all 4 slices reported (`< 30` flagged); empirical crop ratio `<= 0.65`; on `frontier_causal_online`; beats `e02-no-appearance-heuristic` with `CI95_low > 0` (`>= 5` seqs). | All quality guardrails present & satisfied. Pareto non-dominance with CI crossing 0 -> `INCONCLUSIVE_WITHIN_NOISE`. | **FAIL / INCONCLUSIVE**: do NOT promote V2 missing-query attention head to Phase 1. |
| **G4: Matched-Resource Budget Curve** | **E02 (0%, Protocol-A `cap2/4/6/12-uncertainty`, 100%, `ambiguity`, `historical-value`, `fixed-count4-random`) + optional evaluated equal-count random** | Verified zero-appearance (`encoded_crops == 0` & `feature_extraction_calls == 0`); full gain `>= +0.010 HOTA_HUMAN`; causal arm at `<= 60%` empirical crops reaches `>= 90%` full gain on BOTH `HOTA_HUMAN` & `HOTA_DETECTION_WEIGHTED` (with `CI95_low > 0` & guardrails); **AND** beats evaluated closed-loop equal-count random control (`<= 5%` crop deviation). | Explicitly separates 3 sub-claims: (1) `appearance_has_value`, (2) `causal_selective_has_resource_efficiency`, (3) `selective_beats_evaluated_equal_count_random`. Plan-only (`Level A`) and `fixed-count4-random` (`Level D`) NEVER satisfy (3). | **FAIL** if full appearance gain `< +0.010` or causal arms fail efficiency. **INCONCLUSIVE** if sub-claims (1)–(2) pass while evaluated equal-count random is deferred. |
| **G5: Probabilistic Motion Recovery (G5A) & Area-Bounded Conditional Calibration (G5B)** | **E05 (5 motion arms) + optional held-out conditional motion audit (`drivesense.v2.motion_audit`)** | **G5A**: `aux_candidates_generated >= 50` & `aux_matched_committed >= 20`; `AssA_HUMAN` OR `IDF1_HUMAN` improves over Kalman twin with `CI95_low > 0`; `FP <= +3%`; `HOTA_VEHICLE >= -0.003`; false-revival + `TP/FN/DetA` guardrails. **G5B**: held-out empirical coverage improves while `mean_ellipse_area_ratio <= 1.25`. Full `G5 == PASS` requires **BOTH G5A AND G5B**. | Missing G5B audit -> `G5B == INCONCLUSIVE` (never claimed verified!). Area ratio `> 1.25` -> `G5B == FAIL`. | **FAIL**: keep calibrated motion in shadow/soft-cost mode only. |
| **G6: Road Semantics Schema Confirmation** | **E01A (`verify_road_masks_readonly.py`)** | `verdict.schema_decision != "ABSTAIN"` AND `verdict.evidence_grade == "A_CONFIRMED"`. | **Non-blocking** for Option C core; schema confirmation does NOT imply online tracking gain; road semantics remain disabled. | Keep road semantics strictly disabled in online tracking. |

---

## 3. Granular Phase 1 Advisory Decisions (Requires ALL `G1–G5 == PASS` for `OPTION_C_FULL_GO`)

`scripts/phase0b/run_e08_synthesis.py` outputs independent flags (`DETECTOR_REMEDIATION_REQUIRED`, `CALIBRATED_ASSOCIATION_SUPPORTED`, `SELECTIVE_TEMPORAL_SUPPORTED`, `RESOURCE_SCHEDULING_SUPPORTED`, `MOTION_RECOVERY_SUPPORTED`, `CONDITIONAL_MOTION_SUPPORTED`, `ROAD_SEMANTICS_SCHEMA_CONFIRMED_NON_BLOCKING`) plus an overall advisory recommendation:
- **`OPTION_C_FULL_GO`**: ALL `G1, G2, G3, G4, G5 == PASS` (G5 failing can NEVER yield `OPTION_C_FULL_GO`).
- **`DETECTOR_REMEDIATION_REQUIRED`**: `G1 == FAIL`.
- **`OPTION_C_PARTIAL_SUPPORT`**: `G1 != FAIL`, at least one core pillar passed, and not all `G1–G5 == PASS`.
- **`OPTION_C_NO_GO`**: `G1 != FAIL`, zero core pillars passed, and at least one core gate failed.
- **`INCONCLUSIVE`**: insufficient core evidence.

---

## 4. Explicit Scope Boundary: Core Phase 0B vs Deferred Optional Stages

- **Core Mandatory Phase 0B Tasks (in `dag-v3`)**: `E00` (env/pytest), `E01A` (read-only road schema), `E01B` (MOT cache recall audit), `E01C` (3-model SHA-bound prior sidecars), `E02` (11 matched-resource baseline arms), `E03` (8 D1 calibration A/B arms), `E04` (4 V2 temporal window 2×2 arms), `E05` (5 motion recovery arms), `E06` (Oracle A/B/C1/C2 + 4 official TrackEval runs), `E07` (strict dev-only DET subset + lowconf cache + official AP), `E08` (all-terminal receipt-verified scientific synthesis).
- **Explicitly Deferred Optional Follow-Up Stages (Preserved in Repo, NOT Claimed Complete in Phase 0B Core DAG)**:
  1. **True Paced A6000 Deadline Service Replay** (`5 Hz / 150 ms` wall-clock deadline service): deferred until causal frontier candidates clear Phase 0B.
  2. **Held-Out Conditional Motion Calibration Audit (`G5B`)**: `drivesense.v2.motion_audit` is preserved and wired optionally via `--overrides {"motion_audit_json": ...}`; if unexecuted in Phase 0B, `G5B` honestly reports `INCONCLUSIVE`.
  3. **Full-Sequence Closed-Loop Equal-Count Random Rollout**: Level-A plan and Level-B common-state counterfactual tools are implemented in `drivesense/v2/equal_count_random.py` and Level-C closed-loop results can be wired optionally via `--overrides {"equal_count_random_json": ...}`; if unexecuted in Phase 0B, `G4` honestly separates appearance value & selective efficiency while marking random superiority `UNPROVEN_MISSING_EVALUATED_EQUAL_COUNT_RANDOM`.
  4. **KITTI MOT External Validity**: deferred to Phase 2.
