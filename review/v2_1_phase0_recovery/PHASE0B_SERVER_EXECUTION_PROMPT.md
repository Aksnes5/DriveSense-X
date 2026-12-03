# Phase 0B Server Execution Prompt (Final Copy-Paste Ready — Zero Server Code Edits Required)

> **Usage**: Replace `<LATEST_PUSHED_SHA>` with the final pushed SHA on `research/v2.1-phase0-recovery` reported in the final delivery message, then copy the block below verbatim to the Ubuntu RTX A6000 server agent.

```markdown
# DriveSense-X V2.1 — Phase 0B Automated Server Execution (Ubuntu RTX A6000)

## Scope & Hard Boundaries
You are executing **Phase 0B (Development Split Only)** using fully pre-built, pre-audited, blocking-defect-closed automation on branch `research/v2.1-phase0-recovery`.

- **DO NOT** write or edit algorithms, CLIs, matrices, Oracle scripts, DET evaluators, calibration sidecar scripts, acceptance validators, or Watchdog code. Everything is already implemented and verified in this commit.
- **DO NOT** pass `--allow-unpinned-synthetic` on the server; `scripts/phase0b/run_phase0b.py` enforces the 13 pinned historical SHA-256 digests in `configs/phase0b/historical_asset_digests.json` automatically.
- **DO NOT** hand-edit config paths; supply `--overrides <overrides.json>` only if a file lives outside its canonical path under `$ASSET_ROOT`.
- **DO NOT** kill or disturb any other research process (e.g. VideoLLaMA2) on the GPU. The Watchdog automatically detects occupied GPUs (including 0% util processes holding VRAM), runs independent CPU tasks immediately, waits on an 1800s recheck cadence, and auto-resumes GPU tasks unattended when the GPU frees up.
- **DO NOT** run on the `final` split (`final` remains strictly locked; `E07_0` excludes `final` pre-inference and `E00B` refuses `final` tracks).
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

## Step 3 — Run Preflight Dry-Run (Pinned Historical SHA Binding + Real CLI Parse + Strict A/B Audit)
```bash
python3 scripts/phase0b/run_phase0b.py \
  --asset-root "$ASSET_ROOT" \
  --output-dir "$PHASE0B_OUT" \
  --device cuda:0 \
  --gpu-index 0 \
  --min-free-mib 4096 \
  --dry-run
```
Confirm `"status": "DRY_RUN_READY"`, `"audit.passed": true`, and check `$PHASE0B_OUT/resolved_assets.json`:
- All 13 pinned historical SHA-256s match (`READY`), or if any optional asset is absent, verify only its dependent task is listed in `blocked_tasks` while all other tasks remain ready.
- If a file lives at a non-canonical path, provide `--overrides <overrides.json>` rather than renaming or editing repository files.

## Step 4 — Launch Single-Instance Persistent Supervised Phase 0B Execution (E00 → E08)
```bash
bash scripts/phase0b/launch_phase0b_linux.sh \
  "$ASSET_ROOT" \
  "$PHASE0B_OUT" \
  --device cuda:0 \
  --gpu-index 0 \
  --min-free-mib 4096 \
  --health-check-seconds 300 \
  --full-inspection-seconds 1800 \
  --external-recheck-seconds 1800 \
  --max-retries 2
```
This single-instance persistent launcher (`systemd-run --user` with deterministic directory-hash unit name + `flock -n`, or `setsid nohup flock -n` fallback) survives SSH disconnects and automatically executes the full per-arm `dag-v3` pipeline (43 tasks, or 45 with `E00B`):
- `E00` full server `pytest` with JUnit XML semantic validation (requires `torch` + `trackeval` tests NOT skipped on GPU server),
- `E00B` (optional when `historical_v2_tracks` provided) pre-evaluation dev-only split gate + official `evaluate-mot`,
- `E01A` read-only road drivable mask schema audit (manifest + palette + abstain),
- `E01B` MOT detection cache audit using bound tracker config thresholds & verified cache pin,
- `E01C` SHA-bound prior calibration sidecars for all 3 historical models (`d1-bce`, `d1-rank`, `v2-temporal-window`),
- `E02` (11 independent per-arm tasks) Protocol-A fixed-cap sweep (`cap2/cap4/cap6/cap12-uncertainty`), `0%`, `100%`, `ambiguity`, `historical-value` (strictly `runs/v2/value.json`), and `fixed-count4-random`,
- `E03` (8 independent per-arm tasks) strict A/B for D1 BCE & D1 Rank (`full`/`selective` × `raw`/`corrected`),
- `E04` (4 independent per-arm tasks) strict 2×2 for V2 Temporal Window (`full`/`selective` × `raw`/`corrected`, enforcing `v2_missing_query_activated=True`),
- `E05` (5 independent per-arm tasks) motion recovery joint matrix (`ambiguity`/`uncertainty` × `kalman`/`motion-recovery` + `full-motion-recovery`),
- `E06` (5 tasks) Oracle generation (`A`, `B`, `C1 keep-FP`, `C2 drop-FP`) + 4 official TrackEval `drivesense evaluate-mot` scoring tasks,
- `E07` (3 tasks) pre-inference dev-only DET subset (`E07_0`, zero `final` images) -> YOLO11n low-conf `0.001` cache (`E07A`) -> official `pycocotools` BDD DET AP (`E07B`),
- `E08` complete scientific synthesis (`run_e08_synthesis.py`): Pareto frontier + empirical crop ratios + road-service diagnostic honesty tag + sequence-level paired bootstrap 95% CIs + frozen Gates `G1–G6` + `PHASE1_GO_NOGO_REPORT.md` + `PHASE0B_SUMMARY_ZH.md` + `PHASE0B_EXECUTION_INVENTORY.json` + atomic verified `handoff_phase0b/`.

*(Optional post-E02 common-state random check on a specific reference arm's `tracks.jsonl`)*:
```bash
python3 -m drivesense.v2.equal_count_random \
  --reference-tracks "$PHASE0B_OUT/arms/e02-cap4-uncertainty/e02-cap4-uncertainty.tracks.jsonl" \
  --seed 42 \
  --output "$PHASE0B_OUT/audits/e02_equal_count_random_common_state.json"
```

## Step 5 — Monitor Progress Without Disturbing Healthy Jobs
```bash
cat "$PHASE0B_OUT/watchdog/watchdog_state.json"
tail -n 40 "$PHASE0B_OUT/watchdog/launcher.log"
```
- Healthy long tasks are **never** killed by a 30-minute timer; multi-signal OS CPU/IO/GPU/file inspection confirms real hangs before teardown.
- Do NOT launch a second copy while running (single-instance lock + live orphan PID+start_time check will refuse duplicates).
- If a host reboot occurs, re-run Step 4 with `--retry-failed`; content-addressed receipts safely reuse intact unchanged arms and re-run only invalidated/incomplete arms.

## Step 6 — Return Compact Verified Handoff Bundle
Once `$PHASE0B_OUT/phase0b_run_summary.json` finishes, return `$PHASE0B_OUT/handoff_phase0b/` (atomically built AFTER `phase0b_run_summary.json`, scanned for secrets, 5 MiB per-file cap, independent SHA-256 read-back verified in `HANDOFF_MANIFEST.json`, plus `UNUPLOADED_LARGE_ASSETS.json`).
```
