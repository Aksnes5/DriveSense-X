# Phase 0B Server Execution Prompt (Final Copy-Paste Ready — Zero Server Code Edits Required)

> **Usage**: Replace `<LATEST_PUSHED_SHA>` with the final pushed SHA on `research/v2.1-phase0-recovery` reported in the final delivery message, then copy the block below verbatim to the Ubuntu RTX A6000 server agent.

```markdown
# DriveSense-X V2.1 — Phase 0B Automated Server Execution (Ubuntu RTX A6000)

## Scope & Hard Boundaries
You are executing **Phase 0B (Development Split Only)** using fully pre-built, pre-audited automation on branch `research/v2.1-phase0-recovery`.

- **DO NOT** write or edit algorithms, CLIs, matrices, Oracle scripts, DET evaluators, calibration sidecar scripts, acceptance validators, scientific gate rules (`configs/phase0b/scientific_gates.v2_1.json`), or Watchdog code.
- **DO NOT** pass `--allow-unpinned-synthetic` on the server; `scripts/phase0b/run_phase0b.py` enforces the 13 pinned historical SHA-256 digests in `configs/phase0b/historical_asset_digests.json` automatically.
- **DO NOT** pass `--allow-unmapped-non-final` to DET subset preparation. If BDD DET val keyframes lack verified development video IDs (no `det_video_map`), let `E07` fail closed as `INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE` while all other stages (`E00–E06`, `E08`) continue cleanly.
- **DO NOT** kill or disturb any other research process (e.g. VideoLLaMA2) on the GPU. The Watchdog detects occupied GPUs (including 0% util holding VRAM), runs independent CPU tasks immediately, waits on an 1800s recheck cadence, and auto-resumes GPU tasks unattended when the GPU frees up.
- **DO NOT** run on the `final` split (`final` remains strictly locked) or launch Phase 1 training automatically (E08 decisions are strictly advisory).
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
*(Optional overrides via `--overrides overrides.json` ONLY for non-canonical file paths or optional inputs: `det_video_map`, `historical_v2_tracks`, `motion_audit_json`, `equal_count_random_json`.)*

## Step 3 — Run Preflight Dry-Run (Pinned Historical SHA Binding + 45-Task Real CLI Parse + 8-Pair Strict A/B Audit)
```bash
python3 scripts/phase0b/run_phase0b.py \
  --asset-root "$ASSET_ROOT" \
  --output-dir "$PHASE0B_OUT" \
  --device cuda:0 \
  --gpu-index 0 \
  --min-free-mib 4096 \
  --dry-run
```
Confirm `"status": "DRY_RUN_READY"`, `"audit.passed": true`, and review `$PHASE0B_OUT/resolved_assets.json`.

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
This single-instance persistent launcher survives SSH disconnects and automatically executes the core Phase 0B `dag-v3` pipeline (43 core tasks, or 45 with optional `E00B`):
- `E00`: full server `pytest` + JUnit XML semantic gate (`torch` & `trackeval` — including `tests/test_trackeval_real_interface.py` micro-integration preflight — must NOT skip on GPU server; if `E00` fails, dependent formal tracking tasks are automatically blocked).
- `E01A` (non-blocking): read-only road mask schema verification; online road feedback remains disabled.
- `E01B`: MOT detection cache recall audit using bound tracker config thresholds & verified pin.
- `E01C`: SHA-bound prior calibration sidecars for all 3 historical models (`d1-bce`, `d1-rank`, `v2-temporal-window`).
- `E02` (11 independent per-arm tasks): `0%`, Protocol-A `cap2/cap4/cap6/cap12-uncertainty`, `100%`, `ambiguity`, `historical-value` (strictly `runs/v2/value.json`), and `fixed-count4-random`.
- `E03` (8 independent per-arm tasks): D1 BCE & D1 Rank strict A/B (`full`/`selective` × `raw`/`corrected`).
- `E04` (4 independent per-arm tasks): V2 Temporal Window strict 2×2 (`full`/`selective` × `raw`/`corrected`).
- `E05` (5 independent per-arm tasks): motion recovery joint matrix (`ambiguity`/`uncertainty` × `kalman`/`motion-recovery` + `full-motion-recovery`).
- `E06` (5 tasks): Oracle generation (`A`, `B`, `C1 keep-FP`, `C2 drop-FP`) + 4 official TrackEval `drivesense evaluate-mot` runs.
- `E07` (3 tasks): strictly verified dev-only DET subset (`E07_0`, zero unmapped/final images) -> low-conf `0.001` cache (`E07A`) -> official `pycocotools` BDD DET AP (`E07B`).
- `E08`: waits for ALL 38 upstream evidence producers (`all_terminal_needs`), reads ONLY `engineering_ok` receipt-verified artifacts, executes machine-readable frozen gates `G1–G6` (`configs/phase0b/scientific_gates.v2_1.json`), emits granular advisory Phase 1 decisions, road-event diagnostics (`OFFLINE_FRAME_DIAGNOSTIC_NOT_PACED_DEADLINE_SERVICE`), `PHASE1_GO_NOGO_REPORT.md`, `PHASE0B_SUMMARY_ZH.md`, and atomically packages & verifies `handoff_phase0b/`.

*(Explicitly deferred outside Phase 0B core DAG: live 5 Hz / 150 ms paced deadline replay, optional G5B held-out conditional motion audit, optional full-sequence closed-loop equal-count random rollout, and Phase 2 KITTI external validity.)*

## Step 5 — Monitor Progress & Resume Cleanly If Needed
```bash
cat "$PHASE0B_OUT/watchdog/watchdog_state.json"
tail -n 40 "$PHASE0B_OUT/watchdog/launcher.log"
```
- If a task later completes on `--retry-failed` (e.g., after supplying a `det_video_map` or GPU recovery), `E08` automatically invalidates via receipt fingerprint and re-synthesizes with the new evidence.

## Step 6 — Return Compact Verified Handoff Bundle
Once `$PHASE0B_OUT/phase0b_run_summary.json` completes, return `$PHASE0B_OUT/handoff_phase0b/` (contains ONLY compact `.json`/`.csv`/`.xml`/`.md` receipts + `HANDOFF_MANIFEST.json` independent SHA-256 table + `UNUPLOADED_LARGE_ASSETS.json`; scanned for secrets; 5 MiB per-file cap; NO `.pt`, `.npz`, or `.jsonl` files).
```
