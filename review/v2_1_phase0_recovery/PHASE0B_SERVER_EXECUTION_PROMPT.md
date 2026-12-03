# Phase 0B Server Execution Prompt (Copy-Paste Ready for Ubuntu A6000 Agent)

> **Usage**: Copy the block below verbatim and send it to the Ubuntu RTX A6000 server agent after verifying that `origin/research/v2.1-phase0-recovery` has been pushed.

```markdown
# DriveSense-X V2.1 — Phase 0B Server Diagnostic & Recovery Execution

## 0. Authorization & Hard Boundaries
You are executing **Phase 0B (Development-Split Diagnostics & Calibration Recovery)** on the Ubuntu RTX A6000 server.

STRICTLY PROHIBITED:
- Do NOT run on the held-out `final` split (`final` remains locked).
- Do NOT modify or overwrite any historical checkpoint (`.pt`), `final-seal.json`, historical results, or `research_handoff/v2_server_20261203/`.
- Do NOT start full retraining or V3 refactoring.
- Do NOT modify `main` or force-push any branch.
- Do NOT enable `road-wait` (`bounded-wait`), `beam`/`factorized` search, `rollout` value, or `road-semantics` runtime feedback.

WATCHDOG & FAULT ESCALATION:
- Enforce a hard timeout of 1800s per step.
- Monitor every running step at least every 5 minutes (300s). If no log/file progress occurs for 5 minutes, capture `nvidia-smi`, process state, and log tail, stop the stalled job cleanly, and report the exact failure rather than hanging.

## 1. Checkout Exact Code Baseline
1. Fetch latest remote refs and checkout branch `research/v2.1-phase0-recovery` into a clean worktree (do not disturb any existing checkout):
   ```bash
   git fetch origin
   git checkout research/v2.1-phase0-recovery
   git rev-parse HEAD
   ```
2. Record `HEAD` SHA, Python/PyTorch/CUDA/TrackEval versions, and GPU model in `$OUT/e00_env.json`.
   Set:
   ```bash
   export DS_ROOT=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense
   export OUT=$DS_ROOT/runs/v2_1_phase0b
   mkdir -p "$OUT/sidecars" "$OUT/matrix" "$OUT/audits"
   ```

## 2. Step E00 — Full Server Pytest Verification (Including Torch + TrackEval)
```bash
pytest -q --junitxml="$OUT/e00_pytest.xml"
```
Verify **0 failures** and confirm that the 4 tests previously skipped on CPU-only Windows (3 `torch` + 1 `trackeval`) now **PASS**. Stop if any regression fails.

## 3. Step E01A — Read-Only Verification of Native BDD100K Drivable PNG Masks
```bash
python scripts/phase0b/verify_road_masks_readonly.py \
  --bdd-root "$DS_ROOT/data/raw/bdd100k" \
  --output "$OUT/audits/e01a_road_mask_audit.json" \
  --sample-limit 100
```
Inspect and report `image_modes`, `palette_first_4_rgb`, `top_20pct_dominant_id`, and `inferred_schema_from_sky_pixels` for both `train` and `val`.

## 4. Step E01B — CPU Detection Cache Audit on Development Split
```bash
python scripts/phase0b/run_cache_audit.py \
  --cache "$DS_ROOT/artifacts/cache/mot-val.cache.jsonl" \
  --ground-truth "$DS_ROOT/data/raw/bdd100k/labels/box_track_20/val" \
  --split-policy "$DS_ROOT/configs/sequence-policy.json" \
  --role development \
  --output "$OUT/audits/e01b_cache_audit_dev.json"
```
(Adjust `--ground-truth` / `--split-policy` paths if the local server uses slightly different subdirectories; verify exact paths before running and record them in the receipt.)

## 5. Step E01C — Build SHA-Bound Prior Calibration Sidecar for V2 Temporal Checkpoint
Locate the exact V2 temporal training `.npz` used to train `$DS_ROOT/runs/v2/temporal-window/last.pt` (check `training/temporal/train.manifest.json` or `$DS_ROOT/artifacts/v2/`). Do NOT guess `pos_weight`!
```bash
python scripts/phase0b/prepare_calibration_sidecars.py \
  --checkpoint "$DS_ROOT/runs/v2/temporal-window/last.pt" \
  --train-npz "<EXACT_SERVER_PATH_TO_TEMPORAL_TRAIN_NPZ>" \
  --train-manifest "<EXACT_SERVER_PATH_TO_TEMPORAL_TRAIN_MANIFEST_JSON>" \
  --training-objective "weighted_bce_plus_ranking_window" \
  --has-auxiliary-losses \
  --output "$OUT/sidecars/temporal-window.prior.cal.json"
```
Confirm `checkpoint_sha256`, `positive_pairs`, `negative_pairs`, `positive_weight`, and `exact_posterior_guarantee: false`.

## 6. Steps E02, E03, E04, E05 — Run Phase 0B Development Matrix
Run `configs/phase0b/matrix.phase0b.json` with base config `configs/phase0b/mot.phase0b.base.json` on the **development** split using the pinned validation detection cache (`mot-val.cache.jsonl` + `.pin.json`), writing outputs to `$OUT/matrix`.
- Verify E02 `no-appearance` arms report `encoded_crops == 0` and `encoder_calls == 0`.
- Verify E04 selective arms pass `v2_missing_query_activated: true` (`temporal_diagnostics.missing_query_pairs > 0`).
- Evaluate every arm with official `TrackEval` so each `<arm>.mot.json` contains the new `summary` (`HOTA_HUMAN`, `HOTA_VEHICLE`, `HOTA_BIKE`, `HOTA_CLASS_MACRO`, `HOTA_DETECTION_WEIGHTED`, `TP/FP/FN/Frag`, `IDSW`) and `per_sequence`.

## 7. Step E06 — Automated Pareto Frontier & Delivery Handoff
```bash
python scripts/phase0b/run_pareto_summary.py \
  --run-dir "$OUT/matrix" \
  --output-json "$OUT/audits/pareto_frontier.json" \
  --output-csv "$OUT/audits/pareto_frontier.csv"
```
Also run optional post-hoc calibration diagnostics (`temperature_scaling` / `affine_logit_calibration` fitted ONLY on development/calibration, NEVER final) if E03/E04 shows residual logit miscalibration on `assoc-rank` or `temporal-window` due to ranking/window auxiliary losses.

## 8. Required Return Package
Return a compact handoff directory (JSON/CSV/Markdown only — NO large checkpoints or caches) containing:
1. `e00_env.json` & `e00_pytest.xml`
2. `e01a_road_mask_audit.json`
3. `e01b_cache_audit_dev.json`
4. `sidecars/temporal-window.prior.cal.json`
5. All `<arm>.runtime.json` and `<arm>.mot.json` from E02–E05
6. `pareto_frontier.json` and `pareto_frontier.csv`
7. A concise `PHASE0B_RESULTS_SUMMARY.md` comparing every arm against the Go/No-Go gates in `review/v2_1_phase0_recovery/UNCERTAINTY_DRIVEN_RESEARCH_GATES.md`.
```
