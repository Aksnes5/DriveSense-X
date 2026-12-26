# DriveSense-X: Uncertainty-Driven Resource-Constrained Road Multi-Object Tracking

[![Python 3.10–3.13](https://img.shields.io/badge/Python-3.10--3.13-blue.svg)](#quick-start)
[![BDD100K MOT](https://img.shields.io/badge/Benchmark-BDD100K%20MOT%20(100%20Dev%20Seqs)-009E73.svg)](#verified-rtx-a6000-empirical-results)
[![Tests](https://img.shields.io/badge/Tests-885%20Passed%20(%2B18%20Subtests)-0072B2.svg)](#quick-start)
[![API](https://img.shields.io/badge/OpenAPI%203.0.3-138%20REST%20%2B%20SSE%20Endpoints-10B981.svg)](#core-system-engineering--algorithmic-modules-v3-full-stack)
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

Beyond single-camera BDD100K MOT, DriveSense-X implements an integrated, zero-oracle perception → 3D LiDAR/Radar/DVS/Epipolar VO/NDT/UWB-IMU/SLAM → scientific ML / diffusion / FOMAML / ST-GAT / Neural ODE / Road-Graph ETA / Energy OOD / Mondrian CRC / offline CQL RL → formal safety (3D HJI PDE / CLF-CBF-QP / Zonotope FRS / ORCA / Informed RRT*) → real-time systems (PBFT RSU / RTOS-PIP / Edge Tensor Compiler / Conformal Martingale Security) → city-scale intelligent transportation (MARL QMIX / ADMM MPC / Bi-Level MPEC / Fisk Logit SUE / Rail Timetable MILP / Ridesharing RTV-ILP / Truck-Drone FSTSP / EV V2G / CVaR-90% Routing / Smart-Parking Bellman MDP / Percolation MILP) stack — all verified on CPU via **885 passed tests (+18 subtests, 0 failures)** (including **13 property-based mathematical invariant fuzz suites**), **69 production CLI subcommands**, **138 REST + SSE + OpenAPI 3.0.3 APIs**, **107 auto-generated `booktabs` LaTeX tables**, **50 publication figures (`fig01..fig50` PNG + vector PDF) + animated GIFs**, a **13-tab zero-dependency interactive local Workbench** (with live HTML5 Canvas visualizers), and an **offline self-contained HTML research dossier**:

| Subsystem | Module | Key Verified Result (Multi-Seed Paired CRN) |
| :--- | :--- | :--- |
| **Unified 5-Layer Smart-City Nexus & Closed-Loop Co-Sim** | [`drivesense/simulation/integrated_smart_corridor_nexus.py`](drivesense/simulation/integrated_smart_corridor_nexus.py) · [`closed_loop_engine.py`](drivesense/simulation/closed_loop_engine.py) | **5-Layer Cross-Pillar Nexus** coupling Mondrian CRC + UWB-IMU ES-EKF + Conformal Martingale + CLF-CBF-QP + CVaR-90% MILP: **`5/5` safety/reliability gates (`90.9%` joint reliability)** beating Unprotected (`0/5`) and every leave-one-out ablation (`4/5`); **Closed-Loop Co-Sim**: **`100%` collision-free (`STL +0.53 m`)**, `0` phantom brakes (`9/9` spoof blocked) |
| **3D LiDAR, Radar, DVS Event-Cam, Epipolar VO, NDT, UWB-IMU & Sparse DCS SLAM** | [`drivesense/cooperation/`](drivesense/cooperation/) (`lidar_3d_detection.py`, `point_cloud_ndt_registration.py`, `visual_odometry_epipolar.py`, `event_camera_optical_flow.py`, `uwb_imu_tight_fusion_ekf.py`, `lidar_camera_extrinsic_calib.py`, `factor_graph_dcs_slam.py`, `radar_doppler_cfar_ego_vel.py`, `occupancy_flow_bev_forecast.py`, `bundle_adjustment_schur.py`) | **3D LiDAR RANSAC + DBSCAN + L-Shape OBB** (`0.994` F1, `3D IoU 0.622`, `-61.1%` yaw err vs PCA); **3D Multi-Res NDT** (`100%` conv, **`4.7 cm`**, `-86.5%` vs ICP); **3D Epipolar VO (8-Pt RANSAC + Cheirality)**: **`0.36°` rot (`-99.4%`)**, `100%` cheirality, `1.6e-15` Demazure res; **DVS Contrast Maximization**: **`-95.5%` EPE** vs 30-FPS LK (`1.5e-10` grad FD); **Tunnel UWB-IMU ES-EKF (24% NLOS)**: **`0.15 m` ATE (`-96.6%`)**, `100%` NLOS rej; **6-DoF LiDAR-Cam `se(3)` GNC** (`0.027°` / `6.8 mm`); **80-Pose GNC-DCS SLAM** (`0.56 m` ATE, `-96.8%` vs L2); **4D Radar OS-CFAR + Doppler** (`100%` vs `0%` masked VRU, `-98.7%` vel err); **BEV Occupancy-Flow CTRV** (`-83.3%` Flow EPE); **SO(3) Schur 3D BA** (`0.907 px`, `1.4e-14 m` Schur parity) |
| **Tracking, SciML, Meta-Learning, GNNs, Diffusion & Calibrated Uncertainty** | [`drivesense/tracking/pmbm_rfs_tracker.py`](drivesense/tracking/pmbm_rfs_tracker.py) · [`drivesense/learning/`](drivesense/learning/) (`conformal_risk_control_decision.py`, `energy_based_ood_trajectory_filter.py`, `meta_maml_traffic_adapt.py`, `graph_neural_eta_transformer.py`, `st_gat_traffic_forecaster.py`, `neural_ode_traffic_surrogate.py`, `bayesian_opt_gp_autotuner.py`, `maxent_irl_driving_style.py`, `diffusion_trajectory_planner.py`, `offline_rl_cql_scheduler.py`) | **PMBM Conjugate RFS + Murty + GOSPA**: `-88.4%` GOSPA vs GNN (`-99.1%` false tracks); **Mondrian CRC (ICLR 2024)**: **`-86.9%` VRU FNR** (`36.2% -> 4.7% <= 5%`); **Energy-Based OOD (NeurIPS 2020)**: **`0.9998` AUROC**, **`-99.0%` FPR95 vs MSP** (`0pp` ID drop); **FOMAML Cross-City Adaptation**: `-26.8%` 5-step RMSE vs Pooled ERM (`-66.7%` vs Scratch); **Supersegment Road-Graph ETA GNN**: **`-65.4%` Route MAE vs MLP** (`3.0%` MAPE); **Multi-Head ST-GAT** (`-19.2%` vs Static GCN); **Neural ODE RK4 Adjoint** (`-83.1%` OOD gap); **Matérn-5/2 GP-BO** (`-99.2%` regret); **MaxEnt IRL** (`-80.1%` transfer regret vs BC); **Guided DDIM Diffusion** (`0%` coll, `3.65×` faster); **Offline CQL(H)** (`99.5%` Oracle) |
| **Formal Reachability, Game-Theoretic Control, ORCA & Risk-Bounded Planning** | [`drivesense/planning/`](drivesense/planning/) (`hji_reachability_game.py`, `clf_cbf_qp_navigation.py`, `multi_robot_orca_crowd_nav.py`, `kinodynamic_rrt_star.py`, `risk_bounded_cvar_route_planning.py`, `zonotope_reachability_shield.py`, `cbf_qp_platoon_safety.py`, `ilqr_trajectory_opt.py`) | **3D HJI ENO2 Reachability Game PDE**: **`100%` safe** outside BRT (`0%` vs `50%` Nominal) & `100%` capture inside BRT; **Multi-Obstacle CLF-CBF-QP**: `100%` safe (`+0.25 m` clr) vs `0%` CLF / `25%` APF; **Exact RVO2 ORCA Half-Plane LP (12-Agent Plaza)**: **`100%` safe & `100%` arrival** (`0` coll vs `41.6` Social Force); **Informed RRT\* + SAT**: `100%` SAT-safe (`-16.5%` len vs RRT); **CVaR-90% Stochastic Routing MILP**: **`-38.9%` tail CVaR**, **`87.3% -> 99.5%` on-time**; **Minkowski Zonotope FRS**: `100%` soundness, `0%` FA (`-45%` area) |
| **Real-Time Systems, Distributed Consensus, Edge Compiler & Cyber-Security** | [`drivesense/cooperation/bft_rsu_consensus.py`](drivesense/cooperation/bft_rsu_consensus.py) · [`drivesense/runtime_rtos_scheduler.py`](drivesense/runtime_rtos_scheduler.py) · [`drivesense/analytics/`](drivesense/analytics/) (`tensor_compiler_operator_fusion.py`, `conformal_telemetry_anomaly_guard.py`, `deterministic_replay_and_contract_validator.py`, `pipeline_profiler.py`) | **HMAC-SHA256 PBFT RSU Consensus + View-Change**: `100%` safety/liveness (`N=4/f=1, N=7/f=2`) under Byzantine equivocation (`0%` naive majority); **RTOS Exact RTA + PIP + DDS QoS**: `9 -> 0` AEB misses (`68 -> 7 ms`, `-100%` priority inversion); **Edge Tensor Compiler (Op Fusion + Liveness Arena)**: **`-81.5%` peak SRAM**, **`-49.8%` DRAM**, **`1.94×` speedup** (`2.2e-15` eq, `0` aliasing); **Graph-Laplacian + Vovk Conformal Martingale**: **`100%` stealthy FDI recall**, **`0%` FAR**, **`100%` RSU localization**; **OTel Resilience** (`-90.7%` p99); **6/6 Bit-Exact SHA-256 Determinism** |
| **City-Scale Smart Transportation, MARL, Distributed MPC, Rail, Logistics & Energy** | [`drivesense/smart_transport/`](drivesense/smart_transport/) (`marl_qmix_corridor.py`, `admm_distributed_mpc_corridor.py`, `bilevel_congestion_pricing.py`, `stochastic_user_equilibrium_logit.py`, `rail_timetable_rescheduling_milp.py`, `ridesharing_rtv_ilp.py`, `drone_truck_last_mile_vrp.py`, `ev_fleet_v2g_dispatch.py`, `stochastic_parking_cruising_mdp.py`, `network_resilience_percolation.py`, `stochastic_signal_robust_opt.py`) | **CTDE MARL QMIX**: **`100%` IGM**, `-22.6%` queue vs Fixed (`-89.9%` vs IQL); **Consensus ADMM MPC**: **`0.0000%` optimality gap** vs Global QP (`216×` smaller, `-19.6%` vs Myopic); **Bi-Level MPEC Pricing**: `98.1%` SO gain recovery; **Fisk Logit SUE**: proves `+16.5%` ATIS Information Paradox & `-16.4%` Pigouvian recovery (`3.7e-7` KKT); **Urban Rail Rescheduling MILP**: **`-71.6%` pax delay (`0 s` Express, `0` violations)**; **Ridesharing RTV-ILP**: `88.2%` served (`+120%` vs Taxi, `-29.5%` VKT/pax); **Truck-Drone FSTSP Exact DP**: **`-30.4%` makespan** (`100%` verified); **EV Fleet V2G LP**: `-63.8%` cost, `-62.1%` peak; **Smart-Parking Bellman MDP**: **`-99.3%` cruising VKT** (`83.5%` occ); **Percolation MILP**: `0% -> 100%` hospital access (`-69.6%` time); **Wasserstein-1 DRO**: `-63.9%` OOD CVaR |

<p align="center">
  <img src="docs/paper/figures/fig50_tensor_compiler_orca_5layer_nexus.png" width="96%" alt="Edge Tensor Compiler Arena Packing, Exact RVO2 ORCA Crowd Nav and Unified 5-Layer Smart-City Nexus"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig46_epipolar_vo_maml_rail_milp.png" width="96%" alt="3D Epipolar Visual Odometry, FOMAML Cross-City Adaptation and Exact Rail Timetable MILP"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig48_uwb_tunnel_cvar_pareto_energy_ood.png" width="96%" alt="GPS-Denied Tunnel UWB-IMU ES-EKF, Exact CVaR-90% Stochastic Routing and Helmholtz Energy OOD Detection"/>
</p>
<p align="center">
  <img src="docs/paper/figures/fig41_hji_game_stgat_bilevel_mpec.png" width="96%" alt="3D Hamilton-Jacobi-Isaacs ENO2 PDE, Multi-Head ST-GAT and Bi-Level MPEC Congestion Pricing"/>
</p>

Reproduce all multi-seed benchmarks, figures (`fig14..fig50` PNG + vector PDF), 107 `booktabs` LaTeX tables, and the self-contained offline HTML dossier ([`docs/paper/drivesense_x_interactive_dossier.html`](docs/paper/drivesense_x_interactive_dossier.html)) on CPU, or launch the **zero-dependency 13-tab interactive local Workbench** (with live HTML5 Canvas visualizers for Zero-Oracle V2I, Closed-Loop Co-Sim, 3D LiDAR L-Shape, Informed RRT\*, 3D HJI BRT, Rail Stringline MILP, Truck-Drone FSTSP, and UWB-IMU Tunnel ES-EKF across 138 OpenAPI 3.0.3 REST/SSE endpoints):

```bash
python scripts/run_master_research_benchmarks.py --only-frontier
python -m drivesense dashboard --port 8765 --open
python -m drivesense run-smart-nexus --seed 42
python -m drivesense detect-lidar-3d --frames 6
python -m drivesense register-ndt-3d --trials 8
python -m drivesense solve-epipolar-vo --frames 12
python -m drivesense estimate-dvs-cmax --trials 8
python -m drivesense localize-uwb-imu --seeds 8
python -m drivesense solve-hji-game --seed 42
python -m drivesense plan-orca-crowd --seeds 5
python -m drivesense plan-cvar-route --scenarios 200
python -m drivesense reschedule-rail-milp --breakdown-s 420
python -m drivesense solve-drone-truck-fstsp --instances 8
python -m drivesense solve-parking-mdp --bays 20
python -m drivesense compile-edge-graph --seed 42
python -m drivesense guard-rsu-martingale --streams 20
python -m drivesense audit-reproducibility
python -m drivesense audit-dossier --output docs/paper/drivesense_x_interactive_dossier.html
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
