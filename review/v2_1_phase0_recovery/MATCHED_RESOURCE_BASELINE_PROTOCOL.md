# Matched-Resource Baseline & Pareto Evaluation Protocol (P0-3 & P0-5)

## 1. Motivation: Closing the Baseline & Reporting Gaps Found in Round 1

The Round 1 independent audit exposed two structural flaws in V2 comparisons:
1. **Unfair / incomplete baselines**: V2 reported learned appearance/temporal arms without a verified zero-appearance (`no-appearance`) baseline, without a simple causal uncertainty-driven crop scheduler, and without systematically separating causal online policies from offline equal-total-count random replays.
2. **Ambiguous headline metrics**: Summary CSVs reported `HUMAN` group HOTA (`~0.177–0.184`) under the generic label `HOTA`, omitting `HOTA_VEHICLE` (`~0.341`), `HOTA_CLASS_MACRO`, `HOTA_DETECTION_WEIGHTED`, and CLEAR/Identity counts (`TP`, `FP`, `FN`, `Frag`, `GT_Dets`).

---

## 2. Required Matched-Resource Baseline Ladder (`E02`)

Every future algorithm proposal (Option C or otherwise) MUST be evaluated against this exact causal baseline ladder on the identical pinned detection cache and split policy:

| Arm ID | Category | Appearance Encoder | Crops Budget | Association | Purpose |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `e02-no-appearance-iou` | `causal_online` | None (`run_profile="no-appearance"`) | `0` (verified by gate) | `iou` | Zero-appearance geometric floor. |
| `e02-no-appearance-heuristic` | `causal_online` | None (`run_profile="no-appearance"`) | `0` (verified by gate) | `heuristic` (IoU + KF motion) | Zero-appearance motion+geometry floor. |
| `e02-selective-heuristic` | `causal_online` | Trained DINOv2-proj | Selective (`ambiguity`, cap 32) | `heuristic` | Existing causal selective baseline. |
| `e02-uncertainty-heuristic` | `causal_online` | Trained DINOv2-proj | Causal (`uncertainty`, cap 32) | `heuristic` | Simple uncertainty-prioritized causal baseline. |
| `e02-full-heuristic` | `causal_online` | Trained DINOv2-proj | Full (uncapped) | `heuristic` | Unconstrained appearance upper control. |
| `e02-equal-count-random-diagnostic` | `offline_diagnostic_replay` | Trained DINOv2-proj | Matched via `v2.crop_random_count` | `heuristic` | Diagnostic control testing whether selection beats random at equal crop count (excluded from `causal_online` frontier). |

---

## 3. Mandatory Multi-Metric Reporting Contract (`drivesense/evaluation.py` & `drivesense/v2/mot_summary.py`)

Every TrackEval `.mot.json` produced by `evaluate_mot` now emits a top-level `summary` object (`schema: "drivesense-mot-summary-v1"`) plus `per_sequence` breakdowns. Reports and tables MUST NEVER display an unqualified `HOTA` column; they must explicitly distinguish:

- **Group metrics**: `HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_BIKE` (plus corresponding `DetA_*`, `AssA_*`, `IDF1_*`, `MOTA_*`, `IDSW_*`).
- **Aggregate metrics**:
  - `HOTA_CLASS_MACRO`: unweighted mean across the 8 BDD100K MOT classes (`CLS_AVERAGED`).
  - `HOTA_DETECTION_WEIGHTED`: `GT_Dets`-weighted average across the 8 classes (`DET_AVERAGED`).
- **Count diagnostics**: `TP`, `FP`, `FN`, `Frag`, `GT_Dets`, `IDTP`, `IDFP`, `IDFN` (per group and `_ALL_CLASSES`).
- **Historical re-export discipline**: `drivesense/v2/mot_summary.py` re-exports historical V2 `.mot.json` files with `"reinterpreted_from_existing_mot_json": true`, preserving `null` for counts absent from historical exports (never replacing missing counts with `0`).

---

## 4. Automated Pareto Frontier Rules (`drivesense/v2/pareto.py`)

1. **Primary Pareto Objectives (default)**: Maximize `HOTA_HUMAN` (or `HOTA_DETECTION_WEIGHTED` in secondary views) and minimize `encoded_crops`. Secondary multi-objective runs can add `--objective p95_ms:min --objective HOTA_VEHICLE:max --objective road_service_400ms:max`.
2. **Strict Dominance Definition**: Arm $A$ dominates Arm $B$ iff $A$ is at least as good as $B$ on all objectives (within `eps = 1e-12`) and strictly better on at least one.
3. **Frontier Separation**:
   - `pareto_status` / `frontier_all`: includes all arms (for diagnostic visibility).
   - `causal_pareto_status` / `frontier_causal_online`: **excludes** `offline_diagnostic_replay` arms (`equal-count-random`, `oracle_*`). Only arms in `frontier_causal_online` are eligible for deployment claims or Phase 1 promotion.
4. **Cross-Platform Artifact Format**: All exported CSV tables use LF (`\n`) line endings so SHA-256 checksums match identically across Windows and Linux.
