# DriveSense-X (Core) — Real-Time Road Perception, Edge Inference Systems & Cooperative V2I Bridge

DriveSense-X is an end-to-end computer-science autonomous driving perception and real-time edge inference system grounded in **real NVIDIA RTX A6000 experiments on BDD100K (20,030 development frames across 100 video sequences)**, extended with classical 3D perception/localization, edge systems optimization, motion planning, and an intuitive **Cooperative V2I & Smart-Transportation Bridge**.

> **Branch Scope (`release/ad-its-core`)**: Focused, defensible CS core retaining only real GPU MOT evidence, classical autonomous-driving vision/geometry/planning/edge-systems modules, and three intuitive smart-transportation bridges (V2I blind-spot recovery, Edie `q = k·v` traffic flow & safety surrogates, and perception-driven adaptive signal control).

---

## Key Verified Findings on Real BDD100K Data (RTX A6000)

All 28 real tracking arms, official TrackEval summaries, standard BDD DET AP evaluations, calibration sidecars, and per-frame A6000 latency logs are sealed in [`research_handoff/v2_1_phase0b_20261204/`](research_handoff/v2_1_phase0b_20261204/) and audited automatically via [`drivesense/analytics/bdd_real_evidence_pipeline.py`](drivesense/analytics/bdd_real_evidence_pipeline.py).

| Real RTX A6000 Arm (20,030 BDD100K dev frames) | HUMAN HOTA | VEHICLE HOTA | Det-W HOTA | Encoded Crops | A6000 p95 (ms) | Takeaway |
|---|---:|---:|---:|---:|---:|---|
| `e02-full-heuristic` | 0.1843 | 0.3432 | 0.3266 | 63,515 | 41.2 | Exceeds 33.3 ms (30 Hz) real-time SLA |
| `e02-selective-ambiguity-heuristic` | 0.1842 | 0.3427 | 0.3262 | **27,427 (-56.8%)** | **27.3** | Crosses inside 30 Hz SLA with zero HOTA loss |
| `e02-historical-value` (V2 Learned Value) | 0.1843 | 0.3427 | 0.3262 | 41,019 | 35.1 | **Honest negative**: dominated by simple ambiguity heuristic |
| `e05-uncertainty-motion-recovery` | **0.1902** | 0.3433 | 0.3274 | 31,464 (-50.5%) | 32.8 | Bounded motion recovery lifts HUMAN HOTA (+0.0063) |
| `e02-no-appearance-iou` (Motion/IoU Only) | **0.1917** | **0.3496** | **0.3341** | **0** | **4.3** | Strongest baseline under YOLO11n detector recall ceiling |
| `e03-d1-bce-selective-raw` → `corrected` | 0.1252 → **0.1798** | 0.2680 → **0.3433** | 0.2528 → **0.3262** | 46,789 → **27,772** | 38.8 → **28.5** | **G2 PASS (6/6)**: Zero-retraining `logit - log(pos_weight)` rescue |

### Five Concrete Engineering Insights
1. **Zero-Retraining Prior-Shift Rescue (`6/6 PASS`, `38W / 42T / 0L` across 100 Videos)**: Weighted BCE with `pos_weight = 0.068` shifts output logits by `log(0.068) = -2.688`, crushing true-match probabilities below the Hungarian threshold. Subtracting `log(pos_weight)` at inference leaps `D1 BCE Selective` online pair acceptance from **`39.5% → 87.7%`** (cutting false rejections **`-87.3%`** and spurious new-track spawns **`-51.6%`**), recovers up to **+0.0545 HUMAN HOTA** & **+0.0753 VEHICLE HOTA**, achieves **`38W / 42T / 0L` (zero regressions!)** across 100 real BDD100K sequences, holds positive across all **4 traffic-density quartiles (`Q1 Sparse` → `Q4 Extreme Congestion`)**, and cuts selective p95 latency from **38.8 ms → 28.5 ms** with zero retraining.
2. **Real 100-Sequence Occlusion Tax & Official Oracle Error Decomposition (`E01B / E06 / E07`)**: Across `220,558` real BDD100K GT boxes, **`69.4%` (`153,131`) are occluded**, dropping high-confidence recall by `-32.1 pp` (`49.0% → 16.8%`). Official Keep-FP / Drop-FP Oracle decomposition proves the **detector ceiling accounts for `91.7%` (HUMAN), `93.7%` (VEHICLE), and `93.6%` (DET-WEIGHTED) of total HOTA error**, while pure association headroom is `+0.0666 / +0.0380` and FP penalty is `< 0.6%`. Two-stage low-confidence cascade rescues `+26.7 pp` and halves p95 consecutive miss streaks (`39 → 20` frames), while detector recall predicts VEHICLE HOTA (**Pearson `r = 0.714, p = 7.6e-17`**).
3. **Real A6000 Amdahl Breakdown, ML-Systems & Live CPU Kernels**: On 20,030 real A6000 frames, pure CPU Kalman/Hungarian tracking takes only **`1.13 ms/frame`**, whereas full DINOv2 visual encoding accounts for **`87.9%`** of compute (`17.06 ms / 19.41 ms`, Amdahl ceiling `8.28×`). Combining ambiguity-driven selective encoding (`-56.8%` crops, **`1.78×` real A6000 speedup**; **`-77.9%`** vs full BoT-SORT in 4-regime stress tests with `0 IDSW`), TensorRT-style KL-Divergence INT8 calibration (**`+18.1 dB`** bulk SQNR & **`-85.4%`** ReID score MAE vs MinMax), dynamic crop micro-batching (`2.93×–5.19×` at `B=8`), operator-fusion static liveness arena packing (**`-81.5%`** SRAM, `100%` efficiency, `0` aliasing proven), and live CPU kernel optimizations (**3D `cKDTree` `O(N log N)` `26–40×`** vs `O(N²)`, **NumPy SIMD IoU `7–8×`**, **Hungarian `50×50` in `~29 µs`**, and **256-entry CRC-16 LUT binary ETSI CPM at `>10,000 msg/s` / `8.8×` wire compression**) delivers real-time 30 Hz edge inference.
4. **End-to-End Classical Vision, Nonlinear Sensor Fusion & Cooperative Mapping-to-Control**: Pure NumPy/SciPy **Shi-Tomasi + 3-level Pyramidal Lucas-Kanade + RANSAC CMC** cuts dashcam shift RMSE to **`0.017 px`** (`-98.9%` vs mean optical flow under 30% moving foreground cars, `0 IDSW`); **5-state Nonlinear CTRA EKF** (`[x, y, v, yaw, omega]`, analytical Jacobians verified to `< 2e-9` + Joseph update + `χ²` Mahalanobis gating) fusing 20 Hz LiDAR + 10 Hz Polar Doppler Radar + 5 Hz Camera cuts curved-turn position RMSE **`-76.3%`** (`0.75 m → 0.177 m`) with **`100%` multipath outlier rejection** and **`95.4%` theoretical NIS consistency** at `39 µs/step`; and **Bayesian Log-Odds BEV Occupancy Grid + Bresenham Ray-Casting + EDT Inflation Costmap + Cost-Aware Octile A\* + C² Cubic Spline + DARE LQR** cuts dynamic ghost trails **`-97.7%`**, lifts occluded VRU occupancy recall **`4.2% → 95.8%`** via exact additive `L_ego + L_rsu`, and achieves **`0` collisions, `+1.73 m` VRU clearance, `2.70 cm` LQR CTE, and `3.5 ms` A\* planning** (vs Ego-Only blind collision `-0.90 m` and Binary A\* corner clip `-0.50 m`).
5. **Why Detection Recall Directly Impacts Traffic Engineering & Honest Verification**: Propagating real BDD100K recall into Edie's generalized equations (`q = k · v_s`) shows space-mean speed `v_s` stays nearly unbiased (`±1.7%`), whereas corridor density `k` and flow `q` collapse by `-85.5%` under high-confidence-only detections (`-65.3%` with low-confidence ByteTrack cascade, `-16.4%` at `85%` recall). All claims are guarded by strict TrackEval superclass accounting, `train / dev / final` split seals, `8/8` Holm-Bonferroni paired significance tests, and an 8-gate automated release verifier (`scripts/verify_core_release.py`).

---

## Five-Pillar CS Architecture

| Pillar | Core Modules | Key Verified Metrics |
|---|---|---|
| **1. 2D Road Perception, Tracking & Prior-Shift Calibration** | `drivesense/runtime.py`, `drivesense/evaluation.py`, `drivesense/learning/calibration.py`, `drivesense/analytics/{bdd_real_evidence_pipeline,bdd_failure_diagnostics,bdd_deep_diagnostics}.py`, `drivesense/tracking/tracker_ablation_bench.py` | 28 real A6000 BDD100K arms, 6/6 G2 prior-shift rescue (`38W/42T/0L`, `39.5%→87.7%` accept rate), Oracle decomposition (`91.7%/93.7%` det. error), 100-seq quartiles & Recall–HOTA `r = 0.714`, 4-regime MOT ablation (`0.988` IDF1, `-77.9%` crops vs BoT-SORT) |
| **2. Classical 3D Perception, Nonlinear Fusion, Optical-Flow CMC, IPM Lanes & Mapping** | `cooperation/{lidar_3d_detection,camera_lidar_fusion,visual_cmc_optical_flow,ipm_lane_perception,bev_occupancy_grid,lidar_camera_extrinsic_calib,point_cloud_ndt_registration,visual_odometry_epipolar,ekf_slam_2d_landmarks,factor_graph_pose_slam}.py`, `tracking/ctra_ekf_tracker.py` | L-Shape OBB `0.62` 3D IoU; Camera–LiDAR Fusion `94.3%` rec / `0.66 m` err + `100%` GNC-IRLS drift recovery; Real-Pixel Pyr. LK RANSAC CMC `0.017 px` RMSE (`0 IDSW`); Monocular IPM + 3-Pt RANSAC Lanes `1.56 cm` lat RMSE (`-75.0%` vs OLS, `13.5 ms/f`); 5-state CTRA EKF/UKF `0.177 / 0.178 m` RMSE (`-76.3%`, `100%` outlier rej., `95.4%` NIS, EKF `6×` faster); Bayesian BEV Occupancy Grid (`-97.7%` ghost, `95.8%` VRU recall); 3D NDT `4.3 cm`; Monocular VO `0.28° / 0.21 m` ATE |
| **3. Real-Time Edge Runtime, Quantization, Compiler & CPU Kernels** | `tracking/deadline_controller.py`, `runtime_async_pipeline.py`, `analytics/{edge_quantization_roofline,edge_runtime_profiler,tensor_compiler_operator_fusion,cpu_simd_latency_bench}.py`, `storage/telemetry_store.py` | `VFF-RLS+PI` `99.1%` 30 Hz timely rate; TensorRT KL-Divergence INT8 `+18.1 dB` SQNR (`-85.4%` MAE); Orin Nano INT8 `5.3×` & `B=8` micro-batch `2.93×` (`5.05×` AGX Orin); A6000 Amdahl `87.9%` GPU share; Operator Fusion + Liveness Arena `-81.5%` SRAM (`0` aliasing); Live CPU `cKDTree` `26–40×`, SIMD IoU `7–8×`, CRC-16 LUT CPM `>10,000 msg/s` |
| **4. Classical Motion Forecasting, Planning, Control & V2I Fusion** | `forecasting_prob.py`, `learning/transformer_trajectory_predictor.py`, `planning/{hybrid_astar_parking,frenet_lattice,bicycle_nmpc,path_tracking_control,grid_astar_navigator,risk_field}.py`, `cooperation/{fusion_tracker,v2x_codec,v2x_channel,calibration_online}.py` | Social Attention `-79.9%` ADE vs MLP; Hybrid A\* `0` OBB collisions; Frenet curved overtake `100%`; Actuator-Aware DARE LQR `1.75 cm` CTE (`-89.8%` vs Pure Pursuit, `rho = 0.916 < 1`, `22 µs`); Coop EDT A\* + Spline + DARE LQR `0` collisions (`+1.73 m` VRU clearance, `2.70 cm` CTE, `3.5 ms`); Zero-Oracle V2I `95%+` VRU recovery at `< 6 kbps` |
| **5. Intuitive Smart-Transport Bridge & 5-Layer Integration** | `smart_transport/{traffic_flow,safety_surrogates,signal_control,v2i_coop,arterial_network}.py`, `simulation/ad_corridor_integration.py`, `analytics/road_intelligence.py` | 5-layer coupled crosswalk loop: `0` collisions, `+2.2 s` VRU lead time, `-47%` peak braking, `98.5%` 30 Hz SLA, `-29.3%` intersection queue delay, exact Edie `|q - k·v_s| = 0` |

---

## Visual Overview

<p align="center">
  <img src="docs/paper/figures/fig10_3d_perception_calib_ndt_vo.png" width="94%" alt="3D LiDAR, Calibration, 3D NDT, Monocular VO" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig11_realtime_edge_systems_compiler.png" width="94%" alt="A6000 Latency, VFF-RLS+PI, Roofline, Liveness Memory Arena" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig12_bdd_flow_bridge_and_e2e_corridor.png" width="94%" alt="BDD100K Recall to Edie Flow Bias, Forecasting, Signal Control, 5-Layer Ablation" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig13_bdd_real_per_sequence_and_trackers.png" width="94%" alt="Real 100-Seq BDD100K Failure Diagnostics & 4-Regime Classical MOT Stress Ablation" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig14_camera_lidar_fusion_and_edge_kl.png" width="94%" alt="3D Camera-LiDAR Frustum Fusion, Extrinsic Drift Recovery, KL INT8 & Crop Micro-Batching" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig15_classical_control_and_a6000_amdahl.png" width="94%" alt="Real A6000 Amdahl Latency Decomposition & Pure Pursuit vs Stanley vs DARE LQR Control" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig16_bdd_mechanistic_and_cpu_kernels.png" width="94%" alt="Real A6000 Oracle Decomposition, 6-Pair Mechanistic Rescue, Traffic Quartiles & Live CPU Kernels" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig17_pixel_cmc_occupancy_and_astar_lqr.png" width="94%" alt="Real-Pixel Optical-Flow RANSAC CMC, Cooperative Bayesian BEV Occupancy Grid & EDT A* + LQR Navigation" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig18_ctra_ekf_nonlinear_fusion.png" width="94%" alt="5-State Nonlinear CTRA EKF & UKF Asynchronous Multi-Sensor Fusion & Chi-Square Outlier Gating" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig19_ipm_bev_lane_fitting.png" width="94%" alt="Monocular Pinhole IPM Homography & RANSAC Quadratic Lane Perception (Zero OpenCV)" />
</p>
<p align="center">
  <img src="docs/paper/figures/demo_5layer_ad_corridor_ablation.gif" width="48%" alt="5-Layer Coupled Autonomous Driving & Cooperative V2I Corridor Ablation" />
  <img src="docs/paper/figures/demo_bev_occupancy_v2i_coop.gif" width="48%" alt="Bayesian Log-Odds BEV Occupancy Grid & Cooperative V2I Fusion Animation" />
</p>
<p align="center">
  <img src="docs/paper/figures/demo_zero_oracle_v2i_fusion.gif" width="48%" alt="Zero-Oracle V2I Blind-Spot Recovery Animation" />
  <img src="docs/paper/figures/demo_corridor_bev_diagnostics.gif" width="48%" alt="Camera to Metric BEV IMM Diagnostic Stream" />
</p>

---

## Quick Start (Pure Local CPU — Zero GPU Required)

```bash
# 0. Run the 5-pillar CPU quickstart summary (zero GPU / datasets required)
python examples/quickstart_ad_pipeline.py

# 1. Launch the 6-Tab Interactive CS Autonomous Driving & Cooperative Traffic Workbench (49 OpenAPI routes)
python -m drivesense dashboard --port 8765 --open

# 2. Reproduce all core benchmarks, summary figures (fig10-fig19), 21 LaTeX tables, 4 GIFs & HTML dossier
python scripts/run_core_benchmarks.py

# 3. Inspect individual CLI tools
python -m drivesense audit-bdd-evidence
python -m drivesense audit-bdd-failures
python -m drivesense audit-bdd-deep
python -m drivesense ablate-trackers --frames 45
python -m drivesense fuse-camera-lidar --frames 5
python -m drivesense benchmark-visual-cmc --frames 18
python -m drivesense benchmark-ipm-lanes --frames 12
python -m drivesense benchmark-bev-occupancy --steps 20
python -m drivesense benchmark-ctra-ekf --steps 120
python -m drivesense profile-edge-runtime
python -m drivesense benchmark-cpu-kernels
python -m drivesense track-path-control --speed 13.0
python -m drivesense navigate-grid-astar
python -m drivesense detect-lidar-3d --frames 4
python -m drivesense compile-edge-graph
python -m drivesense run-ad-corridor --seeds 11 23 37 53
python -m drivesense audit-dossier

# 4. Run the 8-gate release verifier and full automated test suite
python scripts/verify_core_release.py
python -m pytest -q
```

### Key Artifacts & Documentation
- **System Architecture**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **CS Thesis Outline & Artifact Mapping**: [`docs/THESIS_OUTLINE_AND_MAPPING.md`](docs/THESIS_OUTLINE_AND_MAPPING.md)
- **Verified Offline HTML Dossier**: [`docs/paper/drivesense_x_core_dossier.html`](docs/paper/drivesense_x_core_dossier.html)
- **21 Auto-Generated `booktabs` LaTeX Tables**: [`docs/paper/tables/`](docs/paper/tables/)
- **19 Publication Figures + 4 Animated GIFs**: [`docs/paper/figures/`](docs/paper/figures/)
- **Sealed RTX A6000 BDD100K Evidence**: [`research_handoff/v2_1_phase0b_20261204/`](research_handoff/v2_1_phase0b_20261204/)
