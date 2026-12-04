# DriveSense-X V2.1 — TrackEval Real Interface Closure Report

- **Pinned Official TrackEval**: `https://github.com/JonathonLuiten/TrackEval`, commit `12c8791b303e0a0b50f753af204249e622d0281a` (`version: 1.0.dev1`, archive SHA-256 `d8c191692095d900e781f3be9c11310518808156228f59df2ce01e40c943666c`, MIT)
- **Evaluator Schema Bumped**: `evaluator_schema_version = "drivesense-mot-eval-v2"`, `summary.schema = "drivesense-mot-summary-v2"` (superseding `drivesense-mot-summary-v1`)
- **Verification**: Executed locally with **actual SHA-verified official pinned TrackEval (`12c8791b`)** on synthetic multi-sequence BDD100K data AND verified directly against **all 33 real historical server dev `.mot.json` artifacts** in `research_handoff/v2_server_20261203/metrics/dev/`.

---

## 1. Root Cause of Original Evaluator Defects

1. **Official Combined Keys Misclassified as Ordinary Classes**:
   - Real server TrackEval outputs use lowercase **`cls_comb_cls_av`** and **`cls_comb_det_av`** (in `trackeval/eval.py:130-139`), NOT `CLS_AVERAGED` / `DET_AVERAGED`.
   - Previous `drivesense/evaluation.py:228` used a loose denylist `_GROUP_CATEGORIES = {"HUMAN", "VEHICLE", "BIKE", "COMBINED", "CLS_AVERAGED", "DET_AVERAGED"}`. As a result, `cls_comb_cls_av` and `cls_comb_det_av` were treated as two extra ordinary classes alongside the 8 BDD100K classes — **tripling** `IDSW_ALL_CLASSES` (e.g., `8946 -> 26838`) and all-class `FP`/`FN`/`TP`/`GT_Dets`, while corrupting `HOTA_CLASS_MACRO` and failing to find `HOTA_DETECTION_WEIGHTED`.
2. **Forbidden Scalar GT-Weighting Approximation**:
   - Previous `build_mot_summary()` fell back to weighting scalar per-class `HOTA`/`AssA`/`DetA`/`IDF1`/`MOTA` by `GT_Dets`, which is mathematically NOT equivalent to TrackEval's official `combine_classes_det_averaged` (which pools internal arrays `HOTA_TP/FN/FP` per alpha threshold and weights `AssA` by `HOTA_TP`, not `GT_Dets`).
3. **Missing Per-Sequence `HUMAN` / `VEHICLE` Super-Categories**:
   - In official `trackeval/eval.py:112-161` (`# for combined classes there is no per sequence evaluation`), `HUMAN`, `VEHICLE`, `BIKE`, `cls_comb_cls_av`, and `cls_comb_det_av` are generated **only** inside `COMBINED_SEQ`. Per-sequence dicts contain only the 8 ordinary BDD100K classes.
   - Previous `evaluate_mot()` copied `tracker_results[seq]` verbatim into `per_sequence`, so `paired_sequence_bootstrap(..., category="HUMAN")` would find 0 matching sequences on real server `.mot.json` files!
4. **`Count` vs `CLEAR` Key Mismatch**:
   - Official TrackEval `Count` (`trackeval/metrics/count.py:18-22`) stores predicted detections under `Count["Dets"]` and ground-truth detections under `Count["GT_Dets"]`. Previous `extract_trackeval_stats()` looked up `clear["Dets"]` (which does not exist in `CLEAR`).

---

## 2. Official TrackEval Real Output Structure (`12c8791b`)

- **`COMBINED_SEQ` keys** (13 keys total for BDD100K):
  - 8 ordinary classes (`bdd100k.py:53`): `pedestrian`, `rider`, `car`, `bus`, `truck`, `train`, `motorcycle`, `bicycle`
  - 3 super-categories (`bdd100k.py:59-61`): `HUMAN` (`pedestrian`, `rider`), `VEHICLE` (`car`, `truck`, `bus`, `train`), `BIKE` (`motorcycle`, `bicycle`)
  - 2 multi-class aggregates (`eval.py:130-139`): `cls_comb_cls_av`, `cls_comb_det_av`
- **Per-sequence keys** (`res[seq]`): ONLY the 8 ordinary classes, each containing raw dicts for `HOTA` (19-alpha arrays `HOTA_TP`, `HOTA_FN`, `HOTA_FP`, `AssA`, `AssRe`, `AssPr`, `LocA`, `DetA`, `DetRe`, `DetPr`, `HOTA`), `CLEAR` (`CLR_TP`, `CLR_FP`, `CLR_FN`, `IDSW`, `Frag`, `MT`, `PT`, `ML`, `MOTP_sum`, `MOTA`, ...), `Identity` (`IDTP`, `IDFP`, `IDFN`, `IDF1`, `IDR`, `IDP`), and `Count` (`Dets`, `GT_Dets`, `IDs`, `GT_IDs`, `Frames`).

---

## 3. Official Metric Aggregation Semantics

| Metric Family | `combine_classes_det_averaged` (`cls_comb_det_av`, `HUMAN`, `VEHICLE`, `BIKE`) | `combine_classes_class_averaged` (`cls_comb_cls_av`) |
|---|---|---|
| **HOTA** (`hota.py:153-179`) | Sum `HOTA_TP`, `HOTA_FN`, `HOTA_FP` per alpha; `AssA`/`AssRe`/`AssPr`/`LocA` weighted by `HOTA_TP` per alpha; recompute `DetA`, `HOTA = sqrt(DetA * AssA)`, then average across alphas. | Sum `HOTA_TP/FN/FP`; unweighted arithmetic mean across classes for float/array fields. |
| **CLEAR** (`clear.py:139-186`) | Sum `CLR_TP`, `CLR_FN`, `CLR_FP`, `IDSW`, `Frag`, `MOTP_sum`, etc.; recompute `MOTA = (TP - FP - IDSW) / max(1, TP + FN)`. | Sum integer counts; unweighted mean across classes for float fields. |
| **Identity** (`identity.py:91-135`) | Sum `IDTP`, `IDFP`, `IDFN`; recompute `IDF1 = IDTP / max(1, IDTP + 0.5*IDFP + 0.5*IDFN)`. | Sum integer counts; unweighted mean across classes for float fields. |
| **Count** (`count.py:32-44`) | Sum `Dets`, `GT_Dets`, `IDs`, `GT_IDs`. | Sum `Dets`, `GT_Dets`, `IDs`, `GT_IDs`. |

---

## 4. Strict Category Classification Contract

`drivesense/evaluation.py::classify_trackeval_categories()` uses a **strict allowlist** (`BDD_ORDINARY_CLASSES`) rather than a loose denylist:
- `ordinary`: strictly `pedestrian`, `rider`, `car`, `bus`, `truck`, `train`, `motorcycle`, `bicycle`.
- `super_categories`: `HUMAN`, `VEHICLE`, `BIKE`.
- `class_macro`: `cls_comb_cls_av` (official priority 1), `CLS_AVERAGED` (compatibility alias priority 2).
- `det_weighted`: `cls_comb_det_av` (official priority 1), `DET_AVERAGED` (compatibility alias priority 2). If absent from scalar-only inputs, `*_DETECTION_WEIGHTED` is **`None`** (never reconstructed from scalars!).
- `unknown`: any unrecognized key is quarantined in `summary["category_audit"]["unknown_categories_ignored"]` and NEVER enters `ordinary` or count sums.
- All-class integer counts (`TP_ALL_CLASSES`, `FP_ALL_CLASSES`, `FN_ALL_CLASSES`, `IDSW_ALL_CLASSES`, `Frag_ALL_CLASSES`, `GT_Dets_ALL_CLASSES` / `GT_Dets`) prefer official `cls_comb_det_av` cross-checked against the exact sum over mutually exclusive `ordinary` classes (reporting any mismatch in `all_class_count_cross_check_mismatches`). Missing counts remain `None`, strictly distinct from real `0`.

---

## 5. Per-Sequence `HUMAN` / `VEHICLE` Generation & Empty/FP-Only Handling

Inside `evaluate_mot()`, BEFORE compressing raw per-sequence TrackEval dicts to scalars, `build_per_sequence_metrics()` runs the **exact official TrackEval** `metric.combine_classes_det_averaged()` across `dataset.super_categories` (`HUMAN`, `VEHICLE`, `BIKE`) and `cls_comb_det_av` (plus `combine_classes_class_averaged()` for `cls_comb_cls_av`) on every sequence!
- Every per-sequence category entry records `support_status`: `GT_PRESENT`, `FP_ONLY_NO_GT` (`GT_Dets == 0` with `FP > 0` or `Pred_Dets > 0`), `EMPTY_NO_GT_NO_PRED`, or `UNKNOWN_SUPPORT`.
- `FP_ONLY_NO_GT` sequences are **retained** (never dropped to inflate metrics) and explicitly surfaced in `paired_sequence_bootstrap()["fp_only_no_gt_sequences"]`.
- `combine_raw_trackeval_classes()` raises `INSUFFICIENT_TRACKEVAL_INTERNAL_STATS` if called on compressed scalars (never fabricates super-class metrics).
- Historical `.mot.json` files lacking raw per-sequence stats are explicitly labeled `per_sequence_superclass_status = "UNRECOVERABLE_HISTORICAL_SCALARS_ONLY"`.

---

## 6. Paired Bootstrap Statistic Semantics

`scripts/phase0b/run_e08_synthesis.py::paired_sequence_bootstrap()` explicitly tags:
- `"statistic_type": "sequence_equal_weight_paired_mean_delta"` (95% bootstrap CI over per-sequence deltas $\Delta_s = M_s(T) - M_s(C)$, `B=2000`, `seed=19`, `min_sequences=5`),
- `"trackeval_aggregate_delta"` (official `COMBINED_SEQ` `summary` delta),
- `"sequence_mean_not_equivalent_to_trackeval_aggregate": True`.
Missing per-sequence `HUMAN`/`VEHICLE` categories are listed in `missing_category_sequences` and force `statistically_valid_for_gate = False` (never filled with `0`).

---

## 7. Real Historical Server Artifact Regression Results

Verified directly on **all 33 real historical dev `.mot.json` files** in `research_handoff/v2_server_20261203/metrics/dev/` (`test_layer1_real_historical_dev_artifacts_regression`):
- Reference file `core-quality-rank-r1/quality-full-heuristic.mot.json`:
  - `HOTA_HUMAN`: `0.1843040659348341`
  - `HOTA_DETECTION_WEIGHTED` (from official `cls_comb_det_av`): `0.32773444084523257`
  - `HOTA_CLASS_MACRO` (from official `cls_comb_cls_av`): `0.16819586962973618`
  - `IDSW_ALL_CLASSES`: `8946` (previously tripled to `26838` by v1!)
  - `TP_ALL_CLASSES` / `FP_ALL_CLASSES`: `None` (absent in historical artifact; preserved as `None`, never replaced with `0`)
  - `per_sequence_superclass_status`: `UNRECOVERABLE_HISTORICAL_SCALARS_ONLY`
- Across **33/33 real dev files**: `evaluated_classes == sorted(BDD_ORDINARY_CLASSES)`, `unknown_categories_ignored == []`, `all_class_count_cross_check_mismatches == {}`, `class_macro_source == "official_cls_comb_cls_av"`, `det_weighted_source == "official_cls_comb_det_av"`.

---

## 8. Verified Scientific Gate Call Chain & Cache Invalidation

Verified end-to-end with **actual official pinned TrackEval (`12c8791b`)** (`test_layer2_and_3_official_pinned_trackeval_micro_integration_and_e08_chain`):
`TrackEval BDD100K` -> `drivesense.evaluation.evaluate_mot()` (`v2` schema + per-sequence `HUMAN`/`VEHICLE`) -> `results.json` + `.mot.json` -> `scripts/phase0b/acceptance.py` (rejects stale `v1` schemas & missing per-sequence super-classes) -> `paired_sequence_bootstrap()` -> `scripts/phase0b/run_e08_synthesis.py` (`G2 == PASS`).
Because `WatchdogDAGRunner` hashes `drivesense/evaluation.py` into `code_sha256` AND `acceptance.py` requires `summary.schema == "drivesense-mot-summary-v2"`, stale `v1` receipts/artifacts are automatically invalidated on resume.

---

## 9. Remaining `SERVER_VALIDATION_PENDING` Items

1. Running `E00_env_pytest` (including `tests/test_trackeval_real_interface.py` and `tests/test_workflow.py` + 3 `torch` tests) inside the Ubuntu RTX A6000 `.venv` with its installed `trackeval`, `torch`, and `pycocotools`.
2. Executing real BDD100K development-split GPU inference (`E02–E05`, `E07A`), real asset SHA-256 verification against `configs/phase0b/historical_asset_digests.json`, live `nvidia-smi` GPU guard & Linux SSH persistence (`launch_phase0b_linux.sh`), and quantitative `G1–G6` adjudication.

---

## 10. Source Files & Line Ranges Modified in This Round

- `drivesense/evaluation.py`: lines `136-143` (`trackeval_compatible` safe `hasattr(np)`), lines `188-580` (`evaluate_mot`, `MOT_EVAL_SCHEMA_VERSION`, `MOT_SUMMARY_SCHEMA_VERSION`, `BDD_ORDINARY_CLASSES`, `BDD_SUPER_CATEGORIES`, `classify_trackeval_categories`, `extract_trackeval_stats`, `combine_raw_trackeval_classes`, `build_per_sequence_metrics`, `build_mot_summary`).
- `drivesense/v2/mot_summary.py`: lines `8-15`, `61-86` (re-aggregate legacy v1/summary-less files under schema v2, tag `UNRECOVERABLE_HISTORICAL_SCALARS_ONLY`).
- `drivesense/v2/pareto.py`: lines `100-112` (`extract_mot_summary` refuses stale v1 summaries when raw `metrics` exist).
- `scripts/phase0b/acceptance.py`: lines `168-181` (`validate_tracking_arm` rejects stale v1 summary schema and missing per-sequence `HUMAN`/`VEHICLE`).
- `scripts/phase0b/run_e08_synthesis.py`: lines `35`, `141-235` (`paired_sequence_bootstrap` `statistic_type`, `missing_category_sequences`, `fp_only_no_gt_sequences`), `481-486` (`extract_mot_summary` normalization).
- `tests/test_trackeval_real_interface.py`: lines `1-415` (all 20 adversarial tests + 33-file real historical regression + real official pinned TrackEval micro-integration + E08 chain).
- `tests/test_v2_1_mechanisms_and_baselines.py` (lines `258-285`), `tests/test_v2_1_scientific_gates.py` (lines `72-105`), `tests/test_v2_1_blocking_closure.py` (lines `328-340`): aligned synthetic MOT fixtures to supply official `cls_comb_cls_av`/`cls_comb_det_av`.
