# Phase 0B Server Execution Prompt (Final Copy-Paste Ready — Zero Server Code Edits Required)

> **Usage**: Replace `<LATEST_PUSHED_SHA>` with the final pushed SHA on `research/v2.1-phase0-recovery` reported in the final delivery message, then copy the block below verbatim to the Ubuntu RTX A6000 server agent.

```markdown
# DriveSense-X V2.1 — Phase 0B Automated Server Execution (Ubuntu RTX A6000)

## Scope & Hard Boundaries
You are executing **Phase 0B (Development Split Only)** using fully pre-built, pre-audited automation on branch `research/v2.1-phase0-recovery`.

- **DO NOT** write or edit algorithms, CLIs, matrices, Oracle scripts, DET evaluators, calibration sidecar scripts, or Watchdog code. Everything is already implemented and tested in this commit.
- **DO NOT** hand-edit config paths; `scripts/phase0b/run_phase0b.py` resolves and cryptographically verifies all assets automatically.
- **DO NOT** run on the `final` split (`final` remains strictly locked).
- **DO NOT** modify any historical `.pt` checkpoint, `final-seal.json`, historical results, or `main`.

---

## Step 1 — Checkout Exact Commit
```bash
git fetch origin
git checkout research/v2.1-phase0-recovery
git pull --ff-only origin research/v2.1-phase0-recovery
git rev-parse HEAD
```
Confirm `HEAD` matches the exact delivered commit SHA (`<LATEST_PUSHED_SHA>`).

## Step 2 — Set Server Asset Root & Fresh Output Directory
```bash
export ASSET_ROOT=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense
export PHASE0B_OUT="$ASSET_ROOT/runs/v2_1_phase0b"
```
*(If any asset lives outside the canonical relative path under `$ASSET_ROOT`, provide a small JSON map via `--overrides <overrides.json>` rather than editing repository files.)*

## Step 3 — Run Preflight Dry-Run (Asset Binding + Real CLI Parse + Strict A/B Audit)
```bash
python3 scripts/phase0b/run_phase0b.py \
  --asset-root "$ASSET_ROOT" \
  --output-dir "$PHASE0B_OUT" \
  --device cuda:0 \
  --dry-run
```
Confirm `"status": "DRY_RUN_READY"`, `"assets.status": "READY"`, and `"audit.passed": true`.
If `"status": "ASSET_BLOCKED"`, inspect `$PHASE0B_OUT/resolved_assets.json` for the exact missing/ambiguous asset key and supply `--overrides` — never guess or rename historical checkpoints.

## Step 4 — Launch Persistent Supervised Phase 0B Execution (E00 → E08)
```bash
bash scripts/phase0b/launch_phase0b_linux.sh \
  "$ASSET_ROOT" \
  "$PHASE0B_OUT" \
  --device cuda:0 \
  --health-check-seconds 300 \
  --full-inspection-seconds 1800 \
  --max-retries 2
```
This automatically executes:
- `E00` full server `pytest` (including `torch` + `trackeval` tests) & optional `E00B` historical tracks re-evaluation,
- `E01A` read-only road drivable mask schema verification (manifest + palette + abstain),
- `E01B` MOT detection cache audit using bound tracker thresholds & verified cache pin,
- `E01C` SHA-bound prior calibration sidecars for **all 3 historical models** (`d1-bce`, `d1-rank`, `v2-temporal-window`),
- `E02` matched-resource causal baselines (0% / 25% / 40% / 60% / 80% / 100% + `uncertainty` + `ambiguity` + `historical-value` + `offline-equal-count-random`),
- `E03` complete 8-arm strict A/B for D1 BCE & D1 Rank (`full`/`selective` × `raw`/`corrected`),
- `E04` complete 4-arm 2×2 for V2 Temporal Window (`full`/`selective` × `raw`/`corrected`, selective arms enforcing `v2_missing_query_activated=True`),
- `E05` 5-arm motion recovery controls (`ambiguity`/`uncertainty` × `kalman`/`motion-recovery` + `full-motion-recovery`),
- `E06` Oracle diagnostic tracks (`A`, `B`, `C1 keep-FP`, `C2 drop-FP`, all tagged `DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT`),
- `E07` standard low-threshold (`0.001`) BDD DET AP evaluation (`AP50`, `AP75`, `AP50:95`, `AR100`, `final` excluded),
- `E08` multi-metric Pareto frontier (`causal_online` separated from `offline_diagnostic_replay`) + automatic compact handoff packaging.

## Step 5 — Monitor Progress & Resume If Needed
- Inspect live state without killing healthy long jobs (no 30-min hard kill timeout):
  ```bash
  cat "$PHASE0B_OUT/watchdog/watchdog_state.json"
  tail -n 40 "$PHASE0B_OUT/watchdog/launcher.log"
  ```
- If an external GPU/system interruption occurs, simply re-run Step 4 with `--retry-failed` to resume cleanly from checkpointed state.

## Step 6 — Return Compact Handoff Bundle
Once `$PHASE0B_OUT/phase0b_run_summary.json` completes, return `$PHASE0B_OUT/handoff_phase0b/` (contains ONLY compact `.json`/`.csv`/`.xml`/`.md` receipts + `HANDOFF_MANIFEST.json` SHA-256 table; NO `.pt`, `.npz`, or `.jsonl` files).
```
