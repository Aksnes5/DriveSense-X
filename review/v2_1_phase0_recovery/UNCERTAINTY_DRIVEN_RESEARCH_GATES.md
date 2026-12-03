# Uncertainty-Driven Research Gates (Option C Go/No-Go Criteria)

**Approved Provisional Direction**: Option C — *Uncertainty-Driven Resource-Constrained Road Identity Perception*  
**Status**: **Gated behind Phase 0B evidence.** Full V3 architecture redesign is **NOT** authorized until the quantitative gates below are evaluated on real Ubuntu A6000 Phase 0B results.

---

## 1. Quantitative Phase 0B → Phase 1 Go/No-Go Gates

| Gate ID | Research Question | Quantitative Pass Criterion (Dev Split) | Action if Failed (Pivot Rule) |
| :--- | :--- | :--- | :--- |
| **G1 (Pillar A: Observation Ceiling)** | Is the detector cache strong enough that identity association is a primary lever rather than completely masked by missed detections? | `E01B` shows `HUMAN` `standard_detector_recall_at_iou >= 0.45` (or `e02-full-heuristic` beats `e02-no-appearance-heuristic` by `>= +0.015` `HOTA_HUMAN` or `>= +0.020` `AssA_HUMAN`). | Prioritize Pillar A detector/low-conf association remediation (fixed stronger detector or ByteTrack-style low-conf tuning) BEFORE training new appearance/value models. |
| **G2 (Pillar C: Calibration Recovery)** | Did the weighted-BCE prior shift cause the historical collapse of learned association? | `e03-*-prior-corrected` or `e04-v2-selective-prior-corrected` improves over its `legacy_raw` twin by `>= +0.015` `HOTA_HUMAN` (or `>= -15%` `IDSW_HUMAN`) without inflating `FP` or destroying `HOTA_VEHICLE`. | If prior correction alone is insufficient due to ranking/window auxiliary losses, test dev-fitted `temperature_scaling` / `affine_logit_calibration`; if learned scorers still lose to `heuristic`, simplify Pillar C to calibrated uncertainty-gated appearance fusion. |
| **G3 (Pillar C: Selective Mechanism Activation)** | Does V2 missing-query temporal association genuinely work when queries are omitted? | In `E04`, `e04-v2-selective-prior-corrected` runs with `missing_query_pairs > 0` (`ACTIVE`, not `MECHANISM_NOT_ACTIVATED`), uses `<= 65%` of `e02-full-heuristic` crops, and sits on `frontier_causal_online` (non-dominated by `e02-no-appearance-*` and `e02-selective-heuristic`). | Do NOT promote V2 missing-query temporal head; evaluate simpler calibrated geometry+memory reuse. |
| **G4 (Pillar B: Probabilistic Motion Recovery)** | Does calibrated probabilistic motion recovery help occlusion recovery under realistic selective budgets? | `e05-selective-heuristic-motion-recovery` or `e05-uncertainty-heuristic-motion-recovery` improves `AssA_HUMAN` or `IDF1_HUMAN` over `e02-selective-heuristic` / `e02-uncertainty-heuristic` without degrading `HOTA_VEHICLE` by `> 0.003`. | Diagnose via conditional conformal calibration (`drivesense/v2/motion.py::calibrate_conditional_motion`) checking joint coverage vs ellipse area before adding motion complexity. |
| **G5 (Road Semantics Schema Validity)** | Are BDD100K drivable masks 2018-encoded, and is road context worth reactivating? | `E01A` unambiguously confirms mask schema (`bdd100k-drivable-2018` vs `2020`). Even if confirmed, **do NOT re-enable road feedback in tracking** unless corrected road mIoU + causal boundary ablation demonstrates non-trivial gain. | Keep road semantics strictly decoupled as an offline diagnostic/event-audit module rather than an online tracker input. |

---

## 2. Scientific Discipline on Uncertainty vs Crop Value (Testable Hypotheses, Not Axioms)

> **Warning against premature inductive bias**: A naive design might assume that *higher motion uncertainty monotonically implies higher appearance crop value*. That is **NOT** a proven theorem in MOT — e.g., an isolated object with high motion uncertainty but zero nearby competitors may need no crop at all, whereas two closely spaced pedestrians with moderate motion uncertainty have high identity-swap risk!

Therefore, once Phase 0B clears Gates `G1–G4`, Phase 1 will treat the uncertainty-to-crop-value link as a **testable empirical comparison** among three explicit causal candidates on identical crop budgets:

1. **Candidate A (Geometry + Motion Uncertainty Rule)**: The lightweight causal `scheduler="uncertainty"` baseline (`1.20 * ambiguity + 1.00 * motion_uncertainty + 0.60 * (1 - iou)`, prioritizing re-observations and uninitialized tracks). Tests whether simple additive uncertainty+ambiguity already captures most achievable gain.
2. **Candidate B (Calibrated Identity-Risk Rule)**: Computes expected assignment confusion risk directly from **calibrated** association probabilities (e.g., margin/entropy of top-2 calibrated match posteriors + calibrated motion ellipse overlap between competing tracks). Tests whether *competitive identity uncertainty* outperforms raw motion uncertainty.
3. **Candidate C (Lightweight Counterfactual / Risk Model)**: A compact regularized model predicting marginal identity-error reduction per crop conditioned on calibrated posterior entropy, motion uncertainty, competition degree, and remaining deadline budget — **only promoted** if it strictly dominates both Candidate A and Candidate B on `frontier_causal_online`.

---

## 3. Multi-Dataset Generalization Feasibility & Caveats (KITTI / Secondary Benchmark)

To strengthen external validity beyond BDD100K in Phase 2 (after Option C clears BDD100K dev + final gates), **KITTI MOT** (or **DanceTrack / nuScenes 2D**) is a natural secondary benchmark, subject to explicit protocol caveats:

- **KITTI MOT strengths**: Real driving scenes, calibrated camera ego-motion, standard TrackEval HOTA support (`Car` & `Pedestrian`), small enough for fast A6000 iteration.
- **KITTI MOT caveats**:
  1. Only 21 training sequences (tiny sample size for splitting train/dev/final without high variance; sequence-level k-fold or zero-shot transfer from BDD100K is far more honest than splitting 21 videos into 3 tiny partitions).
  2. Higher frame rate (10 Hz vs BDD100K 5 Hz) and sparser pedestrian density than urban BDD100K.
  3. No native BDD-style `direct`/`alternative` drivable-area masks — reinforcing why Option C's core contribution should center on **calibrated uncertainty-driven perception** (Pillars A–D) rather than depending on BDD-specific drivable masks.
- **Authorization boundary**: No secondary dataset downloads or adapters are started in Phase 0A/0B; KITTI zero-shot transfer is gated on Option C winning BDD100K Phase 1.
