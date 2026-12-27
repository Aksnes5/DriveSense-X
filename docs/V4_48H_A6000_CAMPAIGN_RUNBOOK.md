# DriveSense-X V4 — 48-Hour Single-RTX-A6000 Deep Training Campaign Runbook

This campaign builds directly on the completed V3 Showcase run (`runs/v3_showcase_20261225`, `YOLO11m@1280` + leak-free BDD100K 10-class dataset) to run a **~40–50 hour (~2 full days)** unattended GPU training & benchmark workload on a single **NVIDIA RTX A6000 (48 GB)** with **zero AI Agent token cost**, full **stage-level fault isolation**, **OOM batch backoff**, and **epoch/member auto-resume**.

---

## 8-Stage Pipeline & Estimated RTX A6000 Wall-Clock (~44.6 h Total)

| Stage | Task | Est. A6000 Time | Key Deliverable |
| :--- | :--- | :---: | :--- |
| `S0_preflight` | GPU guard, disk, packages, leak-free `data.yaml`, & pretrained weight pre-acquisition | `< 2 min` | `env_and_assets.json` |
| `S1_train_yolo11l_1280` | Heavy CNN scaling law: **`YOLO11l@1280`** (55 epochs, bs=12, nbs=64, AMP FP16) | `~16–20 h` | `det_yolo11l_1280/weights/best.pt` |
| `S2_train_rtdetr_l` | Cross-architecture Transformer detector: **`RT-DETR-L@960`** (45 epochs, bs=12, AMP FP16, deterministic-safe fallback) | `~11–14 h` | `det_rtdetr_l_960/weights/best.pt` |
| `S3_det_ap_and_mot_caches` | Official `pycocotools` DET AP (`conf=0.001`) + 20,030-frame MOT `dev` caches (`conf=0.10`) for both detectors | `~1.5 h` | `det_eval/*.json`, `caches/*.jsonl` |
| `S4_train_ood_ensemble` | **5-Member ResNet-SE Deep Ensemble** (`25 ep × 5`, pure PyTorch, zero downloads) on real BDD100K 100k crops (`clear_daytime` vs `rain/fog/night` shift vs unseen OOD classes `rider/bicycle/motorcycle/train`) + Temperature Scaling + Epistemic MI + Split Conformal (`α=0.10`) | `~5–6 h` | `ood_ensemble/ensemble_ood_summary.json`, `bdd_resnet_se_member0.onnx` |
| `S5_train_social_traj` | **3-Seed GPU Social Attention Transformer** vs LSTM vs Non-Social Transformer vs Linear CV (`60 ep × 3 seeds × 3 models`) on real BDD100K MOT `train` → `dev` multi-agent trajectories | `~2–3 h` | `social_traj/social_traj_summary.json`, `social_attention_transformer.onnx` |
| `S6_cross_arch_mot_and_edge` | Identical-cache MOT benchmark on **`YOLO11l@1280`** & **`RT-DETR-L@960`** (`ByteTrack`, `OC-SORT`, `BoT-SORT+DINOv2`, `DriveSense-X Selective`, `Equal-Rate Random`) + real RTX A6000 CUDA/ONNX latency & VRAM profile | `~4–5 h` | `mot_*/v4_mot_summary.json`, `edge_profile/v4_edge_profile_summary.json` |
| `S7_report_and_handoff` | 4 publication figures (`fig_v4_1`..`fig_v4_4`, PNG+PDF), 4 `booktabs` LaTeX tables, SHA-256 manifest, & `<30 MB` downloadable handoff | `~5 min` | `v4_compact_handoff/` |

> **Sealed `final` Split Guarantee**: Every stage strictly verifies and excludes `policy["final"]`. The sealed `final` split is NEVER touched during this 48-hour campaign.

---

## One-Shot Launch on Your RTX A6000 Server

### Step 1 — Pull Branch `release/ad-its-core` on the Server

```bash
cd /media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/repo
git fetch origin
git checkout release/ad-its-core
git pull --ff-only origin release/ad-its-core
```

### Step 2 — Launch (Runs 20 s Synchronous Preflight First, Then Detaches Safely)

```bash
ROOT=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense
cd "${ROOT}/repo"

bash scripts/v4_core_gpu_campaign/launch_v4_48h.sh \
  --assets-root "${ROOT}" \
  --v3-run-dir  "${ROOT}/runs/v3_showcase_20261225" \
  --output-dir  "${ROOT}/runs/v4_48h_20261228" \
  --device cuda:0
```

Wait ~20 seconds until you see:
`[OK] S0_preflight PASSED! All assets, leak-free YAML, weights, and GPU verified.`
`STARTED DETACHED 48-HOUR CAMPAIGN (PID=...). Safe to disconnect SSH now.`

You can then disconnect SSH safely and walk away!

---

## Live Monitoring, Auto-Resume & Result Pull

```bash
OUT=/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/runs/v4_48h_20261228

# 1. Watch live progress log
tail -f "${OUT}/logs/v4_48h_master.log"

# 2. Check structured heartbeat & completed stage receipts
cat "${OUT}/campaign_heartbeat.json"
ls -la "${OUT}/receipts/"

# 3. Seamless auto-resume after any power/server interruption (just re-run the exact Step 2 launch command!)
```

Once `receipts/S7_report_and_handoff.receipt.json` appears (~2 days later), pull the compact `<30 MB` handoff back to Windows:

```powershell
scp -r <user>@<server>:/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense/runs/v4_48h_20261228/v4_compact_handoff D:\Antigravity\v4_results_handoff
```
