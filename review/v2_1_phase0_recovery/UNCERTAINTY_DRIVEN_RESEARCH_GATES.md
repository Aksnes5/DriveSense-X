# Uncertainty-Driven Research Gates — Frozen Pre-Execution Protocol (Option C Go/No-Go)

**Protocol Status**: **FROZEN BEFORE PHASE 0B SERVER EXECUTION.**  
**Hard Scientific Rule**: Thresholds, guardrails, and statistical rules below MUST NOT be relaxed or adjusted post-hoc after inspecting Phase 0B server outputs.

**Provisional Research Direction**: Option C — *Uncertainty-Driven Resource-Constrained Road Identity Perception* (Pillars A–D). Full V3 refactoring remains **NOT AUTHORIZED** unless Phase 0B clears the frozen gates below.

---

## 1. Mandatory Statistical & Guardrail Invariants (Apply to EVERY Gate)

No metric gain may be declared a "pass" unless ALL five cross-cutting guardrails hold simultaneously:

1. **Minimum Effective Sample & Class Support**:
   - Mechanism-level diagnostics (e.g., `missing_query_pairs`, `aux_candidates_generated`, per-stratum calibration) require **$\ge 200$ total evaluated pairs/events** and **$\ge 30$ samples per reported slice/stratum**; any slice with `< 30` samples is flagged `LOW_SUPPORT_INCONCLUSIVE` and cannot support a Go decision.
   - Per-class claims require `GT_Dets >= 100` for `HUMAN` (`pedestrian` + `rider`) and `GT_Dets >= 500` for `VEHICLE`.
2. **Sequence-Level Paired Confidence Intervals**:
   - Because frames within a video sequence are temporally correlated, all pairwise comparisons between Treatment $T$ and Control $C$ MUST be evaluated over **per-sequence paired deltas** $\Delta_s = M_s(T) - M_s(C)$ across the $N_{\text{dev}}$ development sequences (`per_sequence` in `.mot.json`), reporting:
     - Mean paired delta $\bar{\Delta}$,
     - **95% sequence-level paired bootstrap CI** ($B = 2{,}000$ resamples over sequences, seed 19),
     - Win / tie / loss sequence counts.
   - **Pareto non-dominance alone is NOT statistical significance**: An arm on `frontier_causal_online` whose 95% sequence-level bootstrap CI straddles `0` is classified **`INCONCLUSIVE_WITHIN_NOISE`**, NOT a confirmed win.
3. **FP / FN & Track-Lifecycle Guardrails (Anti-Gaming)**:
   - **IDSW Guardrail**: An IDSW reduction is **INVALID** if `TP` drops by $> 2\%$ or `FN` increases by $> 2\%$ or `DetA` drops by $> 0.005$ (prevents "fewer IDSW simply because tracks vanished or failed to spawn").
   - **FP Guardrail**: Any Recall / `HOTA` / `AssA` gain must not inflate `FP_ALL_CLASSES` by $> +5\%$ relative to matched control without net positive `MOTA` and `HOTA_DETECTION_WEIGHTED`.
   - **Multi-Group Guardrail**: No `HOTA_HUMAN` claim is accepted if `HOTA_VEHICLE` drops by $> 0.005$ or `HOTA_DETECTION_WEIGHTED` regresses.
4. **Real Compute & Measurement-Mode Guardrail**:
   - `cache_replay` compute latency MUST NEVER be mixed with `paced_replay` wall latency.
   - Causal online arms (`causal_online`) are evaluated strictly on `frontier_causal_online`; offline equal-count random replay (`OFFLINE_DIAGNOSTIC_REPLAY`) and Oracle arms (`DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT`) are strictly diagnostic controls.
5. **Explicit Outcome Tri-State**:
   - Every gate resolves to **`PASS`**, **`FAIL`**, or **`INCONCLUSIVE`** (e.g., low support, CI crosses zero, or upstream asset/mechanism blocker), each with a pre-committed action.

---

## 2. Frozen Phase 0B → Phase 1 Quantitative Gates (`G1` – `G6`)

| Gate | Question & Experiment | Frozen `PASS` Criterion (Development Split) | Guardrails Required | If `FAIL` or `INCONCLUSIVE` |
| :--- | :--- | :--- | :--- | :--- |
| **G1: Observation Ceiling** | **E01B + E06 (Oracle A/B/C1/C2) + E07 (BDD DET AP)** | (a) Standard BDD DET (`confidence=0.001`) `AP50(pedestrian) >= 0.40` AND `E01B` `HUMAN` `standard_detector_recall_at_iou >= 0.55`; **OR** (b) Oracle gap `HOTA_HUMAN(C1_keep_fp) - HOTA_HUMAN(A_real_tracker) >= +0.040` proving substantial recoverable identity headroom even on the fixed detector. | Must use **C1 (`keep_unmatched_fp=True`)**, NOT C2 (`drop_fp`), to avoid conflating FP removal with identity gain. | **FAIL**: Pillar A detector / low-conf recovery remediation is mandatory BEFORE new appearance/value modeling. **INCONCLUSIVE**: Audit per-size/occlusion breakdown in `E01B` before deciding. |
| **G2: Calibration Recovery** | **E03 (8 D1 arms) + E04 (4 V2 Window arms)** | On at least one strict A/B pair (verified zero unintended config diff): prior-corrected arm improves over `legacy_raw` by $\ge +0.015$ `HOTA_HUMAN` (or $\ge +0.020$ `AssA_HUMAN`) with **95% sequence-level bootstrap CI lower bound $> 0$**. | `DetA` drop $\le 0.005$; `FP_ALL_CLASSES` increase $\le +5\%$; `HOTA_VEHICLE` drop $\le 0.005$; `IDSW` drop must not come from `TP` loss $> 2\%$. | **FAIL**: Run dev-disjoint post-hoc `temperature_scaling` / `affine_logit_calibration` (`calibration_diag.py fit-posthoc`) to check auxiliary-loss distortion. If still losing to `heuristic`, simplify Pillar C to uncertainty-gated heuristic fusion. |
| **G3: Real Selective Temporal Activation** | **E04 (`e04-v2-window-selective-*`)** | (a) `missing_query_pairs >= 200` AND `missing_with_history_pairs >= 100` (`mechanism_status == "ACTIVE"`); (b) `encoded_crops <= 0.65 * encoded_crops(e02-full-heuristic)`; (c) `e04-v2-window-selective-corrected` sits on `frontier_causal_online` AND beats `e02-no-appearance-heuristic` with 95% CI $> 0$. | All 4 query/history slices reported; slices $< 30$ flagged; strict `causal_online` frontier only. | **FAIL / INCONCLUSIVE**: Do NOT promote V2 missing-query attention head to Phase 1; retain simpler calibrated memory reuse. |
| **G4: Matched-Resource Budget Curve** | **E02 (0% / 25% / 40% / 60% / 80% / 100% + `uncertainty` + `ambiguity` + `value` + `offline-random`)** | At least one causal selective/uncertainty arm at $\le 60\%$ crops achieves $\ge 90\%$ of the full-appearance gain over `no-appearance-heuristic` on `HOTA_HUMAN` AND `HOTA_DETECTION_WEIGHTED`, AND outperforms `e02-offline-equal-count-random` at matched crop count. | Zero-appearance arms verified `encoded_crops == 0`; `HOTA_VEHICLE` non-regression $\le 0.005$. | **FAIL**: Appearance encoder itself yields marginal value over geometry+motion — inspect `E02 full` vs `no-appearance`; if full gain $< +0.010$ `HOTA_HUMAN`, pivot to Pillar A+B before investing in crop scheduling. |
| **G5: Probabilistic Motion Recovery & Area-Bounded Calibration** | **E05 (5 motion arms) + Conditional Motion Audit** | (a) `v2_motion_recovery.aux_candidates_generated >= 50` AND `aux_matched_committed >= 20` (`mechanism_status == "ACTIVE"`); (b) `e05-*-motion-recovery` improves `AssA_HUMAN` or `IDF1_HUMAN` over its Kalman twin with 95% CI $> 0$; (c) For conditional calibration: coverage improves **while mean ellipse area ratio vs global $\le 1.25$** (explicit anti-inflation cap!). | `FP_ALL_CLASSES` increase $\le +3\%$; `HOTA_VEHICLE` drop $\le 0.003$; false-revival check via FP/IDSW delta. | **FAIL**: Keep calibrated motion in shadow/soft-cost mode only; do not rely on auxiliary recovery gates for Phase 1 headline claims. |
| **G6: Road Semantics Schema Confirmation** | **E01A (`verify_road_masks_readonly.py`)** | `verdict.schema_decision != "ABSTAIN"` AND `verdict.evidence_grade == "A_CONFIRMED"` (primary manifest/palette evidence agrees with spatial evidence without conflict). | Read-only check; never auto-decided from top-row pixels alone. | **ABSTAIN / FAIL**: Keep road semantics strictly disabled in online tracking until archive provenance is manually audited. |

---

## 3. Phase 1 Testable Hypotheses on Uncertainty vs Crop Value (No Premature Axioms)

Global monotonicity between motion uncertainty and appearance crop value is **NOT** assumed as an axiom. Once Gates `G1–G5` clear, Phase 1 will benchmark three explicit causal candidates at identical crop budgets:

1. **Candidate A (Geometry + Motion Uncertainty Rule)**: Causal `scheduler="uncertainty"` baseline.
2. **Candidate B (Calibrated Identity-Risk Rule)**: Ranks candidates by competitive identity entropy/margin computed from **calibrated** association posteriors + calibrated motion-ellipse overlap between competing tracks.
3. **Candidate C (Compact Counterfactual Risk Estimator)**: Lightweight regularized model trained on calibrated risk features — promoted **only** if it dominates both Candidate A and Candidate B on `frontier_causal_online` with 95% sequence-level bootstrap CI $> 0$.

---

## 4. External Validity Roadmap (KITTI MOT / Secondary Benchmark)

Deferred to **Phase 2** (strictly after Option C passes BDD100K Phase 1). KITTI MOT (`Car` & `Pedestrian`, 10 Hz, 21 training sequences) is suitable for **zero-shot transfer or sequence-level k-fold evaluation** (never splitting 21 videos into tiny train/dev/final shards), reinforcing that Option C's core contribution must not depend on BDD-specific drivable masks.
