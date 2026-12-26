# DriveSense-X: Uncertainty-Driven Resource-Constrained Road Multi-Object Tracking

[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-blue.svg)](#quick-start)
[![BDD100K MOT](https://img.shields.io/badge/Benchmark-BDD100K%20MOT%20(100%20Dev%20Seqs)-009E73.svg)](#verified-rtx-a6000-empirical-results)
[![Tests](https://img.shields.io/badge/Tests-725%20Passed-0072B2.svg)](#quick-start)
[![Reproducibility](https://img.shields.io/badge/Audit-SHA--256%20Pinned%20%26%20Split--Sealed-E69F00.svg)](#scientific-rigor--split-governance)

**DriveSense-X** is a reproducible, end-to-end research framework studying **when visual appearance computation actually improves road multi-object tracking (MOT)** and **how calibrated uncertainty can jointly govern occlusion recovery and on-demand visual computation under real-time budgets**.

> **Core Research Question**: *Under what detector quality and real-time latency regimes does selective foundation-model ReID (DINOv2 ViT-B/14) beat pure geometry baselines (ByteTrack, OC-SORT, IoU-only), and how can analytical prior-shift calibration and conditional conformal motion uncertainty eliminate hidden failure modes?*

---

## Key Verified Scientific Findings (RTX A6000 · BDD100K MOT)

All numbers below are measured on **real BDD100K MOT data** (100 locked development sequences, 20,030 frames at 5 Hz) using pinned official **TrackEval (`12c8791b`)** and **`pycocotools` (`2.0.10`)**, with cryptographic `final` split isolation (`140/140` SHA-256 verified artifacts in [`research_handoff/v2_1_phase0b_20261204/`](research_handoff/v2_1_phase0b_20261204/)).

1. **Detector Ceiling & the Appearance Phase Transition**:
   - Under off-the-shelf COCO `YOLO11n@640` (`overall AP50 = 19.67%`, `small AP = 1.21%`, `HUMAN recall = 40.41%`, `rider AP50 = 0.00%`), **zero-appearance IoU tracking (`HUMAN HOTA = 19.17%`, `0 crops`) strictly dominates every appearance-using policy**, including full DINOv2 (`18.43%` at `63,515` crops).
   - This exposes a fundamental failure mode in tracking-by-detection: below a detector-quality threshold, adding heavy ReID increases latency without improving identity continuity. The **V3 Single-A6000 Suite** directly maps this phase boundary from `YOLO11n@640 -> YOLO11n@960 -> BDD100K YOLO11m@1280` against `ByteTrack`, `OC-SORT`, and `BoT-SORT`.
2. **Zero-Retraining Analytical Prior-Shift Calibration (`G2`: 6/6 Strict A/B Pairs Passed)**:
   - Class-reweighted BCE (`pos_weight ≈ 0.061–0.068`) induces an exact logit bias $\Delta\ell = \log w_+$ that silently breaks online Hungarian matching thresholds.
   - Applying the analytical inverse $\ell_{\text{cal}} = \ell_{\text{raw}} - \log w_+$ rescues **6/6 paired attention models with zero retraining** (e.g., `D1 BCE Selective`: `12.52% -> 17.98%` $\text{HOTA}_{\text{H}}$, `+10.88%` $\text{AssA}_{\text{H}}$, all vehicle/FP/FN guardrails passing).
3. **Probabilistic Motion Calibration & Bounded Occlusion Recovery (`G5A` Passed)**:
   - Calibrated probabilistic motion lifts 90% predictive ellipse coverage from **`64.3% -> 89.9%`** overall (**`36.7% -> 81.7%`** under occlusion; 40,556 held-out transitions) and improves online `AssA` (`+1.35% / +1.62%`) while reducing `IDSW` (`-45 / -63`) under a strict `< 3%` FP guardrail.
   - V3 extends this to live **`age × scale` Conditional Conformal Motion** (`v2.conditional_motion_checkpoint`) with joint coverage–ellipse-area auditing.

<p align="center">
  <img src="docs/paper/figures/fig3_calibration_and_motion.png" width="96%" alt="Prior-Shift Calibration Rescue and Motion Uncertainty Calibration"/>
</p>

---

## Verified RTX A6000 Empirical Results

### 1. Identical-Cache BDD100K MOT Development Audit (`COCO YOLO11n@640`, 100 Seqs / 20,030 Frames)

| Policy / Arm | $\text{HOTA}_{\text{HUMAN}}$ | $\text{AssA}_{\text{HUMAN}}$ | $\text{IDF1}_{\text{HUMAN}}$ | $\text{IDSW}_{\text{HUMAN}}$ | $\text{HOTA}_{\text{VEHICLE}}$ | $\text{HOTA}_{\text{Det-Wtd}}$ | Encoded Crops |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`e02-no-appearance-iou` (0 crops)** | **19.17%** | **24.40%** | **18.89%** | **1,529** | **34.96%** | **33.41%** | **0** |
| `e05-uncertainty-motion-recovery` | 19.02% | 23.84% | 18.80% | 1,684 | 34.33% | 32.82% | 31,464 |
| `e05-ambiguity-motion-recovery` | 18.94% | 23.68% | 18.71% | 1,687 | 34.36% | 32.84% | 27,438 |
| `e02-full-heuristic` (Full DINOv2) | 18.43% | 22.33% | 18.03% | 1,744 | 34.32% | 32.77% | 63,515 |
| `e04-v2-window-selective-corrected` | 18.43% | 22.39% | 18.02% | 1,651 | 34.32% | 32.77% | 27,432 |
| `e02-selective-ambiguity-heuristic` | 18.42% | 22.33% | 18.09% | 1,732 | 34.27% | 32.72% | 27,427 |
| `e02-historical-value` (V2 Learned Value) | 18.43% | 22.31% | 18.00% | 1,750 | 34.27% | 32.73% | 41,019 |
| `e02-fixed-count4-random` | 17.98% | 21.31% | 17.38% | 1,763 | 34.17% | 32.60% | 50,812 |

<p align="center">
  <img src="docs/paper/figures/fig2_pareto_frontier.png" width="96%" alt="Pareto Frontier: Accuracy vs Encoded DINOv2 Crops"/>
</p>

### 2. Zero-Retraining Prior-Shift Calibration (`G2`: 6/6 Strict A/B Pairs)

| Attention Model & Scheduler | Raw $\text{HOTA}_{\text{H}}$ | Calibrated $\text{HOTA}_{\text{H}}$ | $\Delta\text{HOTA}_{\text{H}}$ | $\Delta\text{AssA}_{\text{H}}$ | Guardrails |
| :--- | :---: | :---: | :---: | :---: | :---: |
| D1 BCE · Full | 16.77% | **18.20%** | **+1.43%** | +3.37% | PASS |
| D1 BCE · Selective | 12.52% | **17.98%** | **+5.45%** | **+10.88%** | PASS |
| D1 Rank · Full | 15.98% | **17.68%** | **+1.70%** | +3.73% | PASS |
| D1 Rank · Selective | 12.42% | **15.86%** | **+3.44%** | +6.34% | PASS |
| V2 Window · Full | 16.57% | **18.32%** | **+1.75%** | +4.02% | PASS |
| V2 Window · Selective | 16.73% | **18.43%** | **+1.70%** | +3.98% | PASS |

### 3. Real-Time A6000 Appearance & Pacing Cost Profile

<p align="center">
  <img src="docs/paper/figures/fig4_tight_deadline_realtime.png" width="96%" alt="RTX A6000 DINOv2 Crop Latency Scaling and Paced Latency"/>
</p>

- **DINOv2 ViT-B/14 Retrieval Quality (BDD100K dev)**: **84.6% Rank-1 / 91.5% Rank-5 / 40.5% mAP** (107,639 training IDs).
- **Crop Batch Latency Scaling (RTX A6000)**: `1 / 2 / 4 / 8 crops` = **`9.1 / 12.9 / 20.1 / 35.3 ms` p95** — showing why naive full-frame ReID breaks 30–50 Hz frame budgets while uncertainty-driven scheduling stays bounded.

---

<p align="center">
  <img src="docs/paper/figures/demo_zero_oracle_v2i_fusion.gif" width="96%" alt="Zero-Oracle Cooperative V2I Fusion with 90% Covariance Intersection Ellipses"/>
</p>

<p align="center">
  <img src="docs/paper/figures/demo_corridor_bev_diagnostics.gif" width="96%" alt="End-to-End Camera-Plane to Metric BEV and 3-Mode IMM 90% Forecast Ellipses"/>
</p>

---

## Core System Engineering & Algorithmic Modules (V3 Full Stack)

Beyond single-camera BDD100K MOT, DriveSense-X implements an integrated, zero-oracle perception → probabilistic forecasting → real-time control → road intelligence stack (all tested on CPU and wired into the CLI and offline 5-tab interactive workbench):

| Subsystem | Module | Key Verified Result (5-Seed Paired CRN) |
| :--- | :--- | :--- |
| **Zero-Oracle Multi-Sensor Cooperative MOT** | [`drivesense/cooperation/fusion_tracker.py`](drivesense/cooperation/fusion_tracker.py) | Disjoint sensor local IDs, Hungarian Mahalanobis+ReID association, 2D Covariance Intersection & 2-pass bandwidth allocator: **`0.950` MOTA / `91.4%` occluded VRU recall @ `2.0 KB/s`** (vs. `0.525` Ego-Only, `0.785` equal-BW Random, `0.525` Full Broadcast); **Multi-RSU Handoff** cuts IDSW **-90.3%** (`26.8 -> 2.6`) |
| **Online SE(2) Extrinsic Self-Calibration** | [`drivesense/cooperation/calibration_online.py`](drivesense/cooperation/calibration_online.py) | Appearance-guided Huber-IRLS 2D Kabsch SVD recovering unmodeled RSU pole/GPS drift (`+1.25 m, -0.90 m, +3.5°`) online with zero GT: **MOTA `-0.304 -> 0.989`** (oracle `0.990`), residual yaw error **`0.11°`** |
| **RANSAC + Hartley-DLT Homography** | [`drivesense/cooperation/extrinsics.py`](drivesense/cooperation/extrinsics.py) | Outlier-rejecting road-plane calibration + exact projective quotient Jacobian covariance propagation + JSON calibration contract (`calibrate-homography`) |
| **3-Mode IMM Bayesian Forecaster + Split-Conformal** | [`drivesense/forecasting_prob.py`](drivesense/forecasting_prob.py) | CV + non-reversing CA braking + WLS-curvature CT mixture + finite-sample conformal horizon scaling + exact disk collision probability $P_{\text{coll}}(t+h)$: **`ADE 2.30 m`** (-16.2% vs. CV `2.74 m`), **`minADE_3 1.68 m`**, **`NLL 3.63`** (vs. `15.05`), **`87.8%` empirical 90% coverage** (vs. `35.1%`) |
| **Closed-Loop VFF-RLS + PI Deadline Control** | [`drivesense/tracking/deadline_controller.py`](drivesense/tracking/deadline_controller.py) | Online Variable-Forgetting-Factor RLS latency identification + PI tail-miss margin wired directly into `drivesense/runtime.py`: **`99.0%` timely frames** across a `+10.5 ms` thermal shift (`p95 = 31.8 ms < 33.3 ms`, re-converges in ~4 frames) vs. `66.3%` static cap and `59.8%` bang-bang |
| **Road Intelligence, 5-Tracker Bridge & Zero-OpenCV Visualizer** | [`drivesense/analytics/`](drivesense/analytics/) | Range-aware 2D ground-plane Kalman smoother (**8.2×** lower Edie flow bias), multi-zone virtual loop/queue sensors, 5-class anomaly monitor, 5-tracker end-to-end MOT→ITS comparison (`Adaptive`, `ByteTrack`, `OC-SORT`, `BoT-SORT`), and pure-Pillow/matplotlib animated GIF renderer |
| **Perception-Driven Adaptive Signal Control** | [`drivesense/smart_transport/signal_control.py`](drivesense/smart_transport/signal_control.py) | Varaiya Max-Pressure queue control coupled with V2I VRU clearance extension: **-65.7% VRU clearance violations** (`20.4% -> 7.0%`) while still cutting mean vehicle delay **-14.9%** (`41.1s -> 35.0s`) vs. Fixed-Time |

<p align="center">
  <img src="docs/paper/figures/fig5_zero_oracle_cooperative_mot.png" width="96%" alt="Zero-Oracle Cooperative MOT and Multi-RSU Handoff"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig6_imm_probabilistic_forecasting.png" width="96%" alt="3-Mode IMM Probabilistic Forecasting and Split-Conformal Coverage"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig7_adaptive_deadline_controller.png" width="96%" alt="Closed-Loop VFF-RLS + PI Adaptive Deadline Controller"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig9_self_calibration_and_signal_control.png" width="96%" alt="Online SE(2) Extrinsic Self-Calibration and Adaptive Signal Control"/>
</p>

Reproduce all multi-seed benchmarks, figures (`fig5..fig9`), and animated GIFs on CPU, or launch the **zero-dependency 5-tab interactive local Workbench** (`Zero-Oracle V2I`, `VFF-RLS+PI Control & Signal Lab`, `IMM Forecasting & Collision Risk`, `BDD100K & 5-Tracker Comparison`, `Real .tracks.jsonl Road Intelligence & Gallery`):

```bash
python scripts/run_full_system_benchmarks.py
python -m drivesense dashboard --port 8765 --open
python -m drivesense analyze-traffic --predictions <run.tracks.jsonl> --output report.json
python -m drivesense calibrate-homography --correspondences points.json --output calib.json --ransac
python -m drivesense render-bev-gif --predictions <run.tracks.jsonl> --output diag.gif
```

---

## Downstream Intelligent Transportation Systems (ITS): Traffic Flow & V2I Cooperative Sensing

Single-vehicle pixel-plane perception cannot see behind occluding heavy traffic or directly measure upstream corridor congestion waves. [`drivesense/smart_transport/`](drivesense/smart_transport/) extends DriveSense-X trajectories cleanly to traffic engineering and connected-mobility systems:

- **Macroscopic Traffic Flow & Perception Error Propagation** ([`traffic_flow.py`](drivesense/smart_transport/traffic_flow.py)): Projects tracked footpoints to metric road coordinates, computes **Edie's (1963) generalized $(q, k, v_s)$** (verifying $q = k v_s$ and Wardrop's inequality $v_t \ge v_s$), fits **Greenshields & Triangular Newell–Daganzo Fundamental Diagrams** ($R^2 = 0.974$, capacity $1,495$ veh/h, LWR shockwave $u_s = -11.7$ km/h), and quantifies how weak COCO detection (`-77.1%` density bias) or tight 25ms late frame drops (`-56.8%` bias, `1.84×` ID inflation) distort downstream traffic state estimation.
- **Bandwidth- & Latency-Constrained V2I Cooperative Perception** ([`v2i_coop.py`](drivesense/smart_transport/v2i_coop.py), [`safety_surrogates.py`](drivesense/smart_transport/safety_surrogates.py)): Simulates a multi-lane IDM signalized urban corridor with exact 2D line-of-sight bus/truck occlusion cones, crossing VRUs, wireless packet drop, and **Latency-Compensated Covariance Intersection** across 5 independent random seeds (`mean ± 95% CI`).
  - At a tight **`2.0 KB/s` C-V2X channel budget** (`50 ms` latency, `5%` packet drop, paired Common Random Numbers), **DriveSense-X Uncertainty-Driven Selective V2I** achieves **`91.4%` 5-seed mean occluded VRU recall** vs. **`0.0%`** Ego-Only, **`0.0%`** Full-RSU Broadcast (channel saturated by 560B state+ReID packets), and **`50.8%`** Equal-Bandwidth Random RSU (**+40.6 pp gain**, and **+68.0 pp at `1.0 KB/s`**), providing **`> 2 s` early collision-warning lead time** while collapsing Edie density error from `-43.7%` to **`< 2%`**.
  - Under `400 ms` wireless latency, **Latency-Compensated Covariance Intersection** cuts fused position RMSE by **75.6%** (`1.788 m -> 0.436 m`).

<p align="center">
  <img src="docs/smart_transport/figures/fig_smtr1_fundamental_diagram_and_bias.png" width="96%" alt="Fundamental Diagram and Perception Error Propagation"/>
</p>
<p align="center">
  <img src="docs/smart_transport/figures/fig_smtr2_v2i_bandwidth_pareto.png" width="96%" alt="V2I Bandwidth Pareto Frontier for Blind-Spot VRU and Corridor Density"/>
</p>
<p align="center">
  <img src="docs/smart_transport/figures/fig_smtr3_channel_latency_and_safety.png" width="96%" alt="V2X Latency Compensation and Bird's-Eye Occlusion Recovery"/>
</p>
<p align="center">
  <img src="docs/smart_transport/figures/fig_smtr4_spacetime_shockwave.png" width="96%" alt="Time-Space Traffic Diagram with Shockwave and V2I Blind-Spot Recovery"/>
</p>

Reproduce all 4 multi-seed ITS benchmarks & figures on CPU in ~15 seconds, or launch the **zero-dependency interactive local Web Console** (live V2I simulator, interactive prior-shift calibration curve, sortable 28-arm BDD100K explorer, figure gallery, and `.tracks.jsonl` traffic analyzer):
```bash
python scripts/smart_transport/run_smtr_benchmark.py --output-dir docs/smart_transport
python scripts/run_dashboard.py --port 8765 --open
```

---

## System Architecture

```mermaid
flowchart LR
    A[Road Video / BDD100K / KITTI] --> B[Fixed Detector or Verified Cache<br/>YOLO11 / RT-DETR / TensorRT FP16]
    B --> C[Motion & Uncertainty Estimation<br/>Kalman + Conditional Conformal Motion]
    C --> D[Causal On-Demand Crop Scheduler<br/>Uncertainty / Ambiguity / Equal-Rate Random]
    D -->|Selected High-Risk Crops Only| E[DINOv2 ViT-B/14 Appearance Encoder]
    D -->|Stable Tracks| F[Diversity Appearance Memory Reuse]
    E --> G[Prior-Calibrated Association & Hungarian Matching]
    F --> G
    G --> H[Tracks + Official TrackEval + Tight-Deadline Telemetry + 3-Panel Demo]
```

| Layer | Implemented Components |
| :--- | :--- |
| **Detectors & Deployment** | Ultralytics YOLO11 (`640 / 960 / 1280`), RT-DETR, RF-DETR, leak-free BDD100K 10-class training, ONNX & TensorRT FP16 export, SHA-pinned detection caches |
| **Native & Upstream Baselines** | Zero-dependency native **`ByteTrack`**, **`OC-SORT`**, and **`BoT-SORT`** (sharing the exact DINOv2 encoder callback) + pinned BoxMOT v25.0.0 & QDTrack adapters |
| **Uncertainty & Calibration** | Analytical weighted-BCE prior-shift calibration (`legacy_raw`, `weighted_bce_prior_correction`, temperature & affine scaling), global & `age×scale` conditional conformal motion |
| **Scheduling & Budgets** | `full`, `ambiguity`, `uncertainty`, `budget`, and causal fractional-accumulator **`random_rate`** equal-resource controls + binding tight-deadline paced replay (`25 / 33.3 / 50 ms`) |
| **Evaluation, ITS & Visualization** | Official pinned TrackEval (`HUMAN / VEHICLE / CLASS_MACRO / DET_WTD`), official `pycocotools` BDD DET AP, paired sequence bootstrap, Edie traffic flow & V2I cooperative perception, 3-panel GIF/MP4 demo renderer, automatic LaTeX + 300 DPI figure generation, and a zero-dependency local interactive Web Console |

---

## V3 Single-RTX-A6000 Fast-Track Suite (One-Command Overnight Run)

Everything needed to run the upgraded **BDD100K `YOLO11m@1280` + ByteTrack / OC-SORT / BoT-SORT + Conditional Motion Calibration + Binding 25/33/50 ms Real-Time Deadlines + 3-Panel Visual Demo + Paper Figures** is packaged with zero AI-Agent token overhead:

```bash
# 1. Verify environment, GPU exclusivity protection, and assets (< 10s)
python scripts/v3_showcase/run_a6000_suite.py \
  --stage check --output-dir runs/v3_showcase --assets-root /path/to/assets --device cuda:0

# 2. Launch complete resumable overnight pipeline (SSH-disconnect safe)
bash scripts/v3_showcase/launch_a6000.sh \
  --stage all --output-dir runs/v3_showcase --assets-root /path/to/assets --device cuda:0
```

- Full server launch guide: [`docs/V3_A6000_TONIGHT_RUNBOOK.md`](docs/V3_A6000_TONIGHT_RUNBOOK.md)
- Ready-to-compile 8-page technical report LaTeX template: [`docs/paper/drivesense_x_v3_paper.tex`](docs/paper/drivesense_x_v3_paper.tex)

---

## Quick Start (Local CPU Development & Testing)

```bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install -e . pytest matplotlib Pillow
python -m drivesense doctor
python -m pytest -q
```

Generate publication figures and LaTeX tables directly from verified results:

```bash
python scripts/v3_showcase/generate_paper_assets.py --output-dir docs/paper
```

---

## Scientific Rigor & Split Governance

- **Strict `train / development / final` Partitioning**: All detector training, motion fitting, conditional calibration, and hyperparameter selection strictly exclude the 100 sealed `final` validation sequences (`split_policy.json` enforced at data conversion, training, caching, and inference).
- **Transparent Reporting of Negative Results**: Historical negative results (weak-detector appearance dominance, uncalibrated Cross-Attention degradation, road drivable head low boundary F1) are preserved verbatim in [`research_handoff/`](research_handoff/) and [`review/`](review/).
- **Key Protocol Docs**: [Architecture](docs/ARCHITECTURE.md) · [Evaluation Protocol](docs/EVALUATION_PROTOCOL.md) · [Training Protocol](docs/TRAINING_PROTOCOL.md) · [KITTI 2D Protocol](docs/KITTI_PROTOCOL.md) · [V3 A6000 Runbook](docs/V3_A6000_TONIGHT_RUNBOOK.md) · [Thesis & System Mapping](docs/THESIS_OUTLINE_AND_MAPPING.md)
