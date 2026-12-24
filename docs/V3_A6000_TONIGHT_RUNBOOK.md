# DriveSense-X V3 — Single RTX A6000 Tonight Launch Runbook

This runbook launches the complete **DriveSense-X V3 Fast-Track Research & Showcase Suite** on a single **Ubuntu RTX A6000 (48 GB)** with **zero AI Agent token cost**.

---

## What Runs Automatically (Est. ~26–36 GPU Hours Total)

| Stage | Task | Est. A6000 Time | Key Deliverable |
| :--- | :--- | :---: | :--- |
| `check` | GPU protection probe + asset/env verification | < 1 min | `env_and_assets.json` |
| `prep_yolo` | Leak-free BDD100K 2020 -> YOLO 10-class hardlink export (excludes `final`) | ~3–5 min | `yolo_bdd_10cls/data.yaml` |
| `train_det` | Fine-tune **BDD100K `YOLO11m@1280`** (50 epochs, bs=16, AMP FP16, auto-resume) | ~12–16 h | `det_yolo11m_1280/weights/best.pt` |
| `cache_det` | Official `pycocotools` DET AP (`960` & `1280`) + MOT dev 20,030-frame caches | ~30 min | `det_eval/*.json`, `caches/*.jsonl` |
| `baselines` | Identical-cache benchmark: `IoU`, `B1`, `B2`, `ByteTrack`, `OC-SORT`, `BoT-SORT+DINOv2`, `Full/Ambiguity/Uncertainty`, **Causal Equal-Rate Random** + `960` phase-transition slice | ~2–3 h | `baselines/v3_baselines_summary.json` |
| `motion_cal` | Disjoint `train` motion fit + `age×scale` Conditional Conformal Calibration (G5B) + held-out `dev` eval + live V2 tracking arm | ~30–45 min | `motion_cal/conditional_motion_dev_eval.json` |
| `paced` | FP16/TensorRT **Binding Tight-Deadline Paced Replay** (`25ms / 33.3ms / 50ms`) | ~45 min | `paced/v3_paced_summary.json` |
| `kitti` | Optional zero-shot KITTI check (auto-skips cleanly if KITTI absent) | ~1 min | `kitti_eval/` |
| `demo` | Auto-select top-2 dense human/rider scenes + render **3-panel MP4 & GitHub GIF** | ~2 min | `demo/showcase_*.{gif,mp4}` |
| `report` | Generate **4 Publication Figures (PNG+PDF)**, **LaTeX Tables**, and `<25 MB` downloadable handoff | ~1 min | `v3_compact_handoff/` |

> **Sealed `final` Split Protection**: `--stage all` **NEVER** evaluates `final`. Only after inspecting `dev` results and locking your final conclusions, run `--stage final_sealed --allow-sealed-final` once.

---

## Step 1 — Pull Branch on the Ubuntu A6000 Server

```bash
cd /path/to/DriveSense-X
git fetch origin
git checkout research/v3-a6000-showcase
git pull --ff-only origin research/v3-a6000-showcase
```

*(Activate or verify your existing `.venv` containing PyTorch CUDA, `ultralytics`, `pycocotools`, `trackeval`, `matplotlib`, `opencv-python`, `Pillow`.)*

---

## Step 2 — Run Fast Preflight Check (< 10 seconds)

Replace `/path/to/assets` and `/path/to/runs/v3_showcase` with your actual server directories (you can also pass `--bdd-root`, `--split-policy`, `--dinov2-checkpoint`, `--yolo11n`, `--yolo11m` explicitly):

```bash
.venv/bin/python scripts/v3_showcase/run_a6000_suite.py \
  --stage check \
  --output-dir /path/to/runs/v3_showcase \
  --assets-root /path/to/assets \
  --device cuda:0
```

Verify `discovered_assets.json` shows valid paths for `bdd_root`, `split_policy`, and `dinov2_checkpoint` (`yolo11m.pt` will auto-download from Ultralytics if absent).

---

## Step 3 — Launch Full Overnight Suite (SSH-Disconnect Safe)

```bash
bash scripts/v3_showcase/launch_a6000.sh \
  --stage all \
  --output-dir /path/to/runs/v3_showcase \
  --assets-root /path/to/assets \
  --device cuda:0 \
  --det-resolution 1280 \
  --det-batch 16 \
  --det-epochs 50
```

### Live Monitoring & Recovery Commands

```bash
# Watch live progress
tail -f /path/to/runs/v3_showcase/logs/v3_suite_master.log

# Check completed stages
ls -la /path/to/runs/v3_showcase/receipts/

# Check GPU memory / utilization
nvidia-smi

# Resume seamlessly after any interruption (already-completed stages & detector epoch auto-resume!)
bash scripts/v3_showcase/launch_a6000.sh \
  --stage all \
  --output-dir /path/to/runs/v3_showcase \
  --assets-root /path/to/assets \
  --device cuda:0
```

---

## Step 4 — Copy Compact Results Back to Windows Laptop (< 25 MB)

Once `receipts/report.receipt.json` appears:

```bash
# On Windows PowerShell:
scp -r <user>@<server>:/path/to/runs/v3_showcase/v3_compact_handoff D:\adrive\v3_results_handoff
```

Copy `v3_compact_handoff/paper_assets/figures/*` and `tables/*` into `docs/paper/` and compile `docs/paper/drivesense_x_v3_paper.tex` (Overleaf or `pdflatex`) to get your **8-page arXiv-ready Technical Report PDF**, plus drop `demo/showcase_*.gif` straight into `README.md`!
