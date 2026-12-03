# Phase 0B Server Diagnostic & Recovery Experiment Plan (Ubuntu A6000)

**Target Branch**: `research/v2.1-phase0-recovery`  
**Target Hardware**: Ubuntu server with NVIDIA RTX A6000 GPU (existing pinned BDD100K dataset, caches, and checkpoints under `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense`).  
**Scope**: **Development split ONLY.** Final held-out split (`final`) is **STRICTLY LOCKED** during Phase 0B.  
**Disabled by Default**: `road-wait` (`bounded-wait`), `beam`/`factorized` crop search, `rollout` value model, and `road-semantics` runtime feedback.

---

## 1. Execution Discipline & Watchdog Rules

1. **Read-Only Protection of Historical Assets**:
   - Never overwrite any `.pt` checkpoint, `final-seal.json`, historical `.mot.json`, or `research_handoff/v2_server_20261203/`.
   - Write all Phase 0B outputs into a fresh directory: `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/runs/v2_1_phase0b/`.
2. **Watchdog & Fault-Escalation Policy**:
   - Hard per-step timeout: **1800 seconds (30 minutes)**.
   - Progress heartbeat check every **5 minutes (300 seconds)**: if a step produces no new log/artifact progress for 5 consecutive minutes, inspect `nvidia-smi` / process state, capture stack/log tail, abort cleanly, and record a failure receipt instead of hanging.
   - Stop immediately on any SHA-256 mismatch, split leakage error, or `MECHANISM_NOT_ACTIVATED` failure on an arm that requires missing queries.
3. **No Formal Retraining in Phase 0B**:
   - Phase 0B evaluates existing checkpoints with repaired calibration, real selective activation, matched baselines, and diagnostic audits. Retraining is authorized only in Phase 1 after Phase 0B Go-gates are reviewed.

---

## 2. Ordered Phase 0B Experiment DAG (`E00` → `E06`)

| Step | Name | Compute | Key Inputs | Expected Outputs | Pass / Stop Gate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E00** | Environment & Server Test Verification | CPU + GPU (`~2 min`) | Branch `research/v2.1-phase0-recovery` | `e00_pytest.xml`, `e00_env.json` | `pytest` passes **including** the 4 tests skipped locally (`torch` + `trackeval`). |
| **E01A** | Read-Only Road Mask Schema Verification | CPU (`~30 s`) | `bdd100k/labels/drivable/masks/{train,val}` | `e01a_road_mask_audit.json` | Confirms `bdd100k-drivable-2018` vs `2020` directly from raw PNG mode/palette/sky pixels. |
| **E01B** | MOT Detection Cache Audit (Dev Split) | CPU (`~3 min`) | `mot-val.cache.jsonl`, BDD MOT val GT, `sequence-policy.json` | `e01b_cache_audit_dev.json` | Reports true one-to-one Recall@0.5, high-conf recall, low-conf gain, count-to-GT ratio, and miss streaks stratified by class/size/occlusion. |
| **E01C** | Prepare SHA-Bound Prior Calibration Sidecars | CPU (`~20 s`) | `runs/v2/temporal-window/last.pt`, `temporal-train.npz` (and manifest) | `sidecars/temporal-window.prior.cal.json` | Verified exact `positive_pairs`/`negative_pairs` from `.npz` without modifying `.pt`. |
| **E02** | Matched-Resource Baselines (5 Causal Arms) | GPU/CPU (`~12 min`) | `configs/phase0b/mot.phase0b.base.json`, `matrix.phase0b.json` (`e02-*`) | `<arm>.runtime.json`, `<arm>.mot.json` | `no-appearance` arms confirm `encoded_crops == 0`; TrackEval exports full `summary` (`HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_CLASS_MACRO`, `HOTA_DETECTION_WEIGHTED`, `TP/FP/FN/Frag`). |
| **E03** | D1 Association Prior-Correction A/B (`assoc-bce` & `assoc-rank`) | GPU (`~15 min`) | `matrix.phase0b.json` (`e03-*`) | `<arm>.runtime.json`, `<arm>.mot.json` | Measures exact delta of `weighted_bce_prior_correction` vs `legacy_raw` on `HOTA_HUMAN`, `HOTA_VEHICLE`, `AssA`, `IDF1`, `IDSW`, `accepted_pairs`/`rejected_pairs`. |
| **E04** | V2 Temporal-Window 2×2 Matrix (`{full, selective} × {raw, prior}`) | GPU (`~15 min`) | `matrix.phase0b.json` (`e04-*`) + `E01C` sidecar | `<arm>.runtime.json`, `<arm>.mot.json` | Selective arms MUST pass `v2_missing_query_activated: true` (`missing_query_pairs > 0`); compares full vs selective and raw vs prior-corrected cleanly. |
| **E05** | Motion Recovery + Selective/Uncertainty Heuristic Joint Check | GPU (`~8 min`) | `matrix.phase0b.json` (`e05-*`) + `runs/v2/motion.json` | `<arm>.runtime.json`, `<arm>.mot.json` | Quantifies whether calibrated probabilistic motion recovery improves `AssA`/`IDF1`/re-ID on top of selective and uncertainty heuristic baselines. |
| **E06** | Automated Pareto Frontier & Historical Re-export | CPU (`~30 s`) | All `E02–E05` `.runtime.json`/`.mot.json` | `pareto_frontier.json`, `pareto_frontier.csv`, `phase0b_summary.md` | Separates `causal_online` frontier from diagnostics; confirms which arms dominate `no-appearance` and `selective-heuristic`. |

*(Optional `E01D` CPU/GPU diagnostic if `E01B` shows severe HUMAN recall bottleneck: run `drivesense/v2/oracle_diagnostic.py` on dev split and pass outputs to TrackEval to separate detector ceiling vs association ceiling — strictly tagged `DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT`.)*

---

## 3. Decision Matrix After Phase 0B

- **Outcome 1 (Calibration Recovers Learned Association)**: `e03-*-prior-corrected` or `e04-v2-selective-prior-corrected` clearly beats `legacy_raw` and matches/beats `e02-selective-heuristic` at equal or fewer crops $\Rightarrow$ **GO to Option C Phase 1** (uncertainty-driven selective perception + calibrated temporal association).
- **Outcome 2 (Detector Recall Bottleneck Dominates)**: `E01B` reveals `HUMAN` `high_conf_true_recall < 0.40` while `e02-full-heuristic` barely improves over `e02-no-appearance-heuristic` $\Rightarrow$ **Pillar A Detector Remediation First** (keep fixed improved detector or low-conf ByteTrack-style recovery tuning before investing in complex appearance heads).
- **Outcome 3 (Learned Scorers Still Underperform Heuristic Even After Calibration)**: Prior correction fixes rejection bias but `heuristic` + `motion-recovery` still dominates learned scorers on the Pareto frontier $\Rightarrow$ **Pivot Pillar C** to lightweight uncertainty-gated calibrated appearance scoring / post-hoc affine calibration rather than heavier attention backbones.
