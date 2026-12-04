# DriveSense-X V2.1 Phase 0B — Zero-Server-Agent Minimal Execution Runbook (Ubuntu RTX A6000)

> **Zero Server AI Agent Tokens Required**: The Ubuntu A6000 server runs purely deterministic Bash + Python + systemd/setsid + Watchdog. No Codex, Claude Code, or LLM Agent needs to stay online on the server. All diagnosis, patching, and scientific reporting are performed locally on the Windows laptop using `scripts/phase0b/remote_ctl.py` and `scripts/phase0b/analyze_handoff.py`.

---

## A. Server-Side 3-Step Execution (Copy-Paste Ready — Zero Code Edits)

### Step 1 — Checkout Exact Verified Commit
```bash
git fetch origin
git checkout research/v2.1-phase0-recovery
git pull --ff-only origin research/v2.1-phase0-recovery
export EXPECTED_SHA="$(git rev-parse HEAD)"
echo "HEAD=$EXPECTED_SHA"
```
Confirm `HEAD` matches the exact delivered SHA reported in the final delivery message.

### Step 2 — Set Paths & Run Zero-Sudo Auto-Preflight (Git SHA + `.venv` + Disk + GPU + TrackEval Micro-Integration + Asset SHA Binding + Dry-Run)
```bash
export ASSET_ROOT=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense
export PHASE0B_OUT="$ASSET_ROOT/runs/v2_1_phase0b"

bash scripts/phase0b/server_preflight.sh \
  "$ASSET_ROOT" \
  "$PHASE0B_OUT" \
  "$EXPECTED_SHA" \
  --device cuda:0 --gpu-index 0 --min-free-mib 4096
```
*(Optional: append `--overrides /path/to/overrides.json` only if any asset lives outside its canonical path or to supply optional `det_video_map` / `historical_v2_tracks` / `motion_audit_json` / `equal_count_random_json`.)*

### Step 3 — Launch Single-Instance Persistent Unattended Execution (Survives SSH Disconnect)
```bash
bash scripts/phase0b/launch_phase0b_linux.sh \
  "$ASSET_ROOT" \
  "$PHASE0B_OUT" \
  --device cuda:0 --gpu-index 0 --min-free-mib 4096 \
  --health-check-seconds 300 \
  --full-inspection-seconds 1800 \
  --external-recheck-seconds 1800 \
  --max-retries 2
```
Once launched, **you may disconnect SSH immediately**. Without any AI Agent online, the Watchdog automatically executes:
`E00 (pytest + TrackEval gate)` -> `E01A/B/C` -> `E02–E05` (28 independent per-arm tasks) -> `E06` (Oracle + 4 official TrackEval runs) -> `E07` (strict dev-only DET AP) -> `E08` (all-terminal receipt-verified frozen `G1–G6` synthesis) -> atomic verified `handoff_phase0b/`.
- Foreign GPU jobs (e.g., VideoLLaMA2, UARCap, Legal RAG) are **never** disturbed; Watchdog runs CPU tasks immediately, re-checks GPU every 1800s, and auto-resumes GPU tasks when free VRAM `>= 4096 MiB` and no foreign compute process holds the GPU.
- Any terminal failure writes `watchdog/failure_diagnostics/<task_id>.failure.json` (with failure classification, traceback tail, GPU/RAM/disk state, and `local_source_fix_required` flag) while continuing all independent tasks.

---

## B. Server-Side Operational Commands (All Verified Entrypoints)

```bash
# Status check (launcher state + DAG task status counts)
bash scripts/phase0b/launch_phase0b_linux.sh --status "$PHASE0B_OUT"

# Tail launcher or task logs
tail -n 50 "$PHASE0B_OUT/watchdog/launcher.log"

# Safe stop (stops ONLY DriveSense-X's own unit/PID; never touches foreign GPU projects)
bash scripts/phase0b/launch_phase0b_linux.sh --stop "$PHASE0B_OUT"

# Checkpointed resume / retry failed tasks (content-addressed receipts reuse intact arms)
bash scripts/phase0b/launch_phase0b_linux.sh \
  "$ASSET_ROOT" "$PHASE0B_OUT" \
  --device cuda:0 --gpu-index 0 --min-free-mib 4096 \
  --health-check-seconds 300 --full-inspection-seconds 1800 \
  --external-recheck-seconds 1800 --max-retries 2 --retry-failed

# Package compact handoff bundle manually at any time (even on partial/failure handoff)
python3 scripts/phase0b/run_phase0b.py --output-dir "$PHASE0B_OUT" --package-only
```

---

## C. Windows Laptop Remote Control & Read-Only Local Analysis (Zero Server Tokens)

Use `~/.ssh/config` host alias (e.g., `a6000`) or a local **gitignored** profile JSON (never store plaintext passwords):

```powershell
# Read-only monitoring from Windows (uses system OpenSSH, zero server tokens)
python scripts/phase0b/remote_ctl.py status      --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b
python scripts/phase0b/remote_ctl.py gpu         --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b
python scripts/phase0b/remote_ctl.py tasks       --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b
python scripts/phase0b/remote_ctl.py logs        --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b --tail-lines 60
python scripts/phase0b/remote_ctl.py failures    --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b
python scripts/phase0b/remote_ctl.py inspections --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b
python scripts/phase0b/remote_ctl.py metrics     --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b

# Pull compact handoff bundle (<=5 MiB/file receipts only; NO .pt/.npz/.jsonl)
python scripts/phase0b/remote_ctl.py pull-handoff --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b --local-dest D:\adrive\review\server_handoff

# Run read-only local scientific analysis on Windows (comparison CSV, ablation deltas, frozen gate recheck, MD report)
python scripts/phase0b/analyze_handoff.py --handoff-dir D:\adrive\review\server_handoff\handoff_phase0b --output-dir D:\adrive\review\local_analysis

# Mutating remote actions strictly require explicit --confirm-remote-exec (only after user authorization)
python scripts/phase0b/remote_ctl.py preflight --host a6000 --remote-repo /path/to/repo --remote-asset-root /path/to/drivesense --remote-output-dir /path/to/v2_1_phase0b --confirm-remote-exec
python scripts/phase0b/remote_ctl.py start     --host a6000 --remote-repo /path/to/repo --remote-asset-root /path/to/drivesense --remote-output-dir /path/to/v2_1_phase0b --confirm-remote-exec
python scripts/phase0b/remote_ctl.py resume    --host a6000 --remote-repo /path/to/repo --remote-asset-root /path/to/drivesense --remote-output-dir /path/to/v2_1_phase0b --confirm-remote-exec
python scripts/phase0b/remote_ctl.py stop      --host a6000 --remote-repo /path/to/repo --remote-output-dir /path/to/v2_1_phase0b --confirm-remote-exec
```
