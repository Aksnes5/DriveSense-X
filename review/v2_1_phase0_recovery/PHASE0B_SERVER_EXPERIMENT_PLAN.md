# Phase 0B Server Diagnostic & Recovery Experiment Plan (Final Execution-Ready)

**Target Branch**: `research/v2.1-phase0-recovery`  
**Single Automated Entrypoint**: `python3 scripts/phase0b/run_phase0b.py --asset-root <ASSET_ROOT> --output-dir <PHASE0B_OUT> --device cuda:0`  
**Persistent Linux Launcher**: `bash scripts/phase0b/launch_phase0b_linux.sh <ASSET_ROOT> <PHASE0B_OUT> --device cuda:0`  
**Scope**: **Development split ONLY** (`final` locked). Zero server code development or manual path patching required.

---

## 1. Watchdog & Fault-Isolation Policy (Corrected — Section 15)

- **Full inspection interval**: every **1800 seconds (30 min)**.
- **Lightweight health check & stall diagnosis**: every **300 seconds (5 min)** using multi-signal checks (process exit status, log/output byte/mtime delta, GPU utilization probe).
- **NO uniform 30-minute hard kill timeout**: healthy long-running GPU tasks are never killed simply for taking > 30 minutes or for quiet log periods while GPU utilization is active.
- **Fault isolation & resumability**: bounded retries (`max_retries=2`, exponential backoff), atomic `watchdog_state.json` persistence, independent CPU tasks (`E01A`, `E01B`, `E01C`, `E06`) continue cleanly even if GPU is temporarily unavailable or another branch fails, and resuming with `--retry-failed` automatically re-enables recovered downstream dependents.

---

## 2. Complete Phase 0B DAG (`E00` → `E08`)

All commands are generated automatically from `scripts/phase0b/resolve_server_assets.py` using the verified `drivesense run-experiments` / `evaluate-mot` / `cache-detections` CLIs and pre-validated through real `argparse` + strict final-merged A/B config-diff auditing (`scripts/phase0b/audit_matrix_and_cli.py`):

| Stage | Resource | Dependencies | Objective |
| :--- | :---: | :--- | :--- |
| **E00** | GPU/CPU | None | Run full `pytest` on server verifying 0 failures including the 3 `torch` + 1 `trackeval` tests skipped locally. |
| **E00B** *(opt)* | CPU | `E00` | Re-evaluate unchanged historical V2 `.tracks.jsonl` under v2.1 crowd-ID evaluator (`ground_truth_crowd_id_policy: "unique_per_box_v2_1"`), keeping original, re-exported, and re-evaluated metrics strictly separated. |
| **E01A** | CPU | None | Read-only BDD100K drivable mask schema verification (manifest + PNG palette + filename conventions + abstain on insufficient/conflicting evidence). |
| **E01B** | CPU | None | MOT detection cache audit reading exact `high_conf`/`low_conf` from bound config, verifying `--cache-pin`, separating one-to-one recall, duplicate FPs, proposal coverage, and raw count ratio. |
| **E01C** | CPU | None | Generate SHA-bound prior calibration sidecars for **all 3 historical models** (`d1-bce`, `d1-rank`, `v2-temporal-window`) with exact training `data_sha256` verification and unmodified `.pt`. |
| **E02** | GPU | `E00` | Matched-resource baselines: `no-appearance` (IoU & heuristic), causal uncertainty budget tiers (`25%/40%/60%/80%`), `selective-ambiguity`, `uncertainty`, `full`, `historical-value`, and `offline-equal-count-random` (`OFFLINE_DIAGNOSTIC_REPLAY`). |
| **E03** | GPU | `E00, E01C` | Strict 8-arm A/B calibration test for D1 BCE & D1 Rank (`full` & `selective` × `legacy_raw` & `weighted_bce_prior_correction`). |
| **E04** | GPU | `E00, E01C` | Strict 4-arm 2×2 for V2 Temporal Window (`full` & `selective` × `legacy_raw` & `weighted_bce_prior_correction`; selective arms enforce `v2_missing_query_activated: true`). |
| **E05** | GPU | `E00` | 5-arm motion recovery controls (`ambiguity` & `uncertainty` × `kalman` & `motion-recovery`, plus `full-motion-recovery` reference) with full `v2_motion_recovery` activation counters. |
| **E06** | CPU | None | Oracle diagnostic upper bounds (`DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT`): **A** real-det+real-tracker, **B** GT-boxes+real-tracker, **C1** real-det+oracle-ID (**keep FP**), **C2** real-det+oracle-ID (**drop FP**), exporting official TrackEval-compatible `tracks.jsonl`. |
| **E07** | GPU→CPU | `E00` | Standard BDD100K DET evaluation: export low-threshold (`confidence=0.001`) predictions on `images/100k/val` and compute COCO-protocol `AP50`/`AP75`/`AP50:95`/`AR100`/per-class/per-size/confidence-curve/class-confusion (`final` excluded). |
| **E08** | CPU | `E02–E05` | Multi-metric Pareto frontier (`HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_DETECTION_WEIGHTED`, `encoded_crops`, `FP/FN`, `IDSW`) separating `causal_online` from `offline_diagnostic_replay`, followed by automatic SHA-verified `handoff_phase0b/` packaging. |

---

## 3. Post-Execution Decision Rules

Evaluate returned `handoff_phase0b/` strictly against the **pre-frozen** gates `G1–G6` in `UNCERTAINTY_DRIVEN_RESEARCH_GATES.md` (requiring sequence-level 95% paired bootstrap CIs, minimum sample support, FP/FN & track-lifecycle guardrails, and motion ellipse-area caps).
