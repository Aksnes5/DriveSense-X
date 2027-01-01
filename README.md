# DriveSense-X (Core) — Real-Time Road Perception, Edge Inference Systems & Cooperative V2I Bridge

DriveSense-X is an end-to-end computer-science autonomous driving perception and real-time edge inference system grounded in **real NVIDIA RTX A6000 experiments on BDD100K (20,030 development frames across 100 video sequences)**, extended with classical 3D perception/localization, edge systems optimization, motion planning, and an intuitive **Cooperative V2I & Smart-Transportation Bridge**.

> **Branch Scope (`release/ad-its-core`)**: Focused, defensible CS core retaining only real GPU MOT evidence, classical autonomous-driving vision/geometry/planning/edge-systems modules, and three intuitive smart-transportation bridges (V2I blind-spot recovery, Edie `q = k·v` traffic flow & safety surrogates, and perception-driven adaptive signal control).

---

## Key Verified Findings on Real BDD100K Data (RTX A6000)

All 28 real tracking arms, official TrackEval summaries, standard BDD DET AP evaluations, calibration sidecars, and per-frame A6000 latency logs are sealed in [`research_handoff/v2_1_phase0b_20261204/`](research_handoff/v2_1_phase0b_20261204/) and audited automatically via [`drivesense/analytics/bdd_real_evidence_pipeline.py`](drivesense/analytics/bdd_real_evidence_pipeline.py).

| Real RTX A6000 Arm (20,030 BDD100K dev frames) | HUMAN HOTA | VEHICLE HOTA | Det-W HOTA | Encoded Crops | A6000 p95 (ms) | Takeaway |
|---|---:|---:|---:|---:|---:|---|
| `e02-no-appearance-iou` | 0.1917 | 0.3496 | 0.3341 | 0 | 4.3 | IoU association (different gate and cost) |
| `e02-no-appearance-heuristic` | 0.1713 | 0.3354 | 0.3197 | 0 | 4.6 | Heuristic control without appearance |
| `e02-full-heuristic` | 0.1843 | 0.3432 | 0.3277 | 63,515 | 41.2 | Full appearance reference |
| `e02-selective-ambiguity-heuristic` | 0.1842 | 0.3427 | 0.3272 | 27,427 | 27.3 | 56.8% fewer crops than full |
| `e02-historical-value` | 0.1843 | 0.3427 | 0.3273 | 41,019 | 35.4 | Higher replay latency than ambiguity selection |
| `e05-uncertainty-motion-recovery` | 0.1902 | 0.3433 | 0.3282 | 31,464 | 32.9 | Motion recovery with uncertainty scheduling |
| `e03-d1-bce-selective-raw` | 0.1252 | 0.2680 | 0.2548 | 46,789 | 38.8 | Weighted BCE before correction |
| `e03-d1-bce-selective-corrected` | 0.1798 | 0.3433 | 0.3275 | 27,772 | 28.5 | Same model after logit correction |

**Timing scope.** These p95 values measure cache replay excluding acquisition and live detection. The selective tracker fits a 33.3 ms frame budget in replay. End-to-end 30 Hz requires a separate live benchmark. HUMAN HOTA changes from 0.184304 to 0.184246 (about −0.00006). IoU alone scores highest here, but changes both the gate and the cost. Compare against the no-appearance heuristic to isolate the effect of adding appearance under the same association mode.

## [A moving queue can look empty · SUMO experiment](docs/PASSAGE_RESULTS.md)

[中文手机导读](docs/PASSAGE_LAB_CN.md) · [Offline replay ZIP](https://github.com/Aksnes5/DriveSense-X/actions/runs/52631598705/artifacts/18190832856) · [Rebuild and data](docs/PASSAGE_REBUILD.md)

A vehicle can start moving before it passes the stop line. We tested a local presence signal for the last 25 m before the stop line on the green approach, alongside the fused stopped counts. On 512 paired high-demand seeds, trip loss averaged 39.29 s without the extension, 30.85 s with fixed timing and 22.63 s with the extra sensor. Light demand lost 0.09 s. With unequal flows, the quieter approach lost 3.83 s despite a lower overall mean.

See the [frozen comparison plan](docs/PASSAGE_PROTOCOL.md), [six-profile tables](docs/PASSAGE_VALIDATION.md) and [30-minute follow-up design](docs/PASSAGE_ENDURANCE_PLAN.md). This isolated simulation uses generated sensor inputs and makes no field-performance claim.

A [separate calibrated timing comparison](docs/PASSAGE_TIMING.md) favored the detector under heavy demand and a short fixed cycle under light demand. In the [30-minute runs](docs/PASSAGE_ENDURANCE.md), both directions improved on all 256 high-demand seeds against no extension. With unequal demand, [255 of 256](docs/PASSAGE_SENSITIVITY.md) runs improved overall while one approach lost time. [Local missed detections](docs/PASSAGE_RELIABILITY.md) could reverse the advantage over 30 s fixed timing.

### [Why more accurate queue estimates can increase delay](docs/SIGNAL_REPRODUCTION.md)

A four-vehicle sensor hides a switching condition. With accurate counts, a controller can end green while the current approach is still busy. Each switch consumes four seconds. We isolated this effect with an optional bounded-exhaustive controller and retained the existing defaults.

In the [FIFO study](docs/SIGNAL_STUDY.md), removing that trigger lowered mean tidal waiting by 2.62 s with fusion, but slightly increased waiting under uneven demand. See the [50% object-loss test](docs/SIGNAL_STRESS.md). In [SUMO](docs/SIGNAL_SUMO.md) the tidal effect almost disappeared. On [fresh seeds](docs/SIGNAL_SUMO_CONFIRM.md), high-demand trip loss fell by 4.72 s against the previous fused controller, while fixed timing still beat both. These results are simulations of a single intersection.

### [Closed-loop signal control · validation](docs/SIGNAL_VALIDATION.md)

The [pilot](docs/SIGNAL_PILOT.md) exposed a trade-off. Under 500 ms delay and 10% object loss, better queue counts coincided with more phase changes and longer waits. We added an optional switching margin based on service lost during yellow and all-red, then evaluated it on five different demand seeds. The pilot report includes a retrospective run of the new variants.

At the same channel setting on the validation seeds, mean accrued delay fell from 22.60 to 19.53 s per arrival with the new margin and fused observations. Onboard-only with the same margin averaged 18.45 s. The comparison supports a timing improvement within the fused simulation, not a universal advantage for fusion. This stationary-slot queue model does not replay BDD100K or operate physical signals.

Run `python -m scripts.smart_transport.benchmark_cooperative_signal --output runs/validation.json` and repeat with `--pilot --output runs/pilot.json` for JSON and Markdown results. The existing controller keeps its original settings unless the new options are explicitly enabled.

### [Cooperative traffic estimation · simulation](docs/COOPERATIVE_FLOW.md)

The independent sensor benchmark uses synchronized metric observations without shared vehicle IDs. It pairs vehicle reports by class, distance and velocity, then links fused positions across frames. It compares onboard, stacked, uncompensated and delay-compensated tracks under five channel conditions. The original V2I communication-policy simulation retains its known-ID baseline.

Run `python -m scripts.smart_transport.benchmark_cooperative_flow --output runs/cooperative_flow.json` to generate per-seed JSON and a Markdown report. Run `python -m pytest -q tests/test_cooperative_flow.py tests/test_smart_transport.py` for transport regressions. The virtual loop now averages crossing speeds once per passage. A zero count means no speed measurement is available, even though the numeric fallback is zero.

### [Paired MOT results](docs/MOT_COMPARISONS.md)

The uncertainty-based motion recovery arm reduced human ID switches from 1,747 to 1,684 compared with its Kalman control. HUMAN HOTA rose by 0.006382 while replay p95 increased by 1.68 ms. The separate selective-vs-full comparison saved 36,088 crops with a HUMAN HOTA change of −0.000058. These are aggregate development results.

Regenerate the six comparisons with `python -m scripts.v4_core_gpu_campaign.mot_comparison`. The audit checks all 28 runtime files for consistent frame and sequence identities, split, replay mode, complete processing and crop counts. Each comparison uses a named reference.

### Reproducing the controls

Run `python -m pytest -q tests/test_tracking.py tests/test_v4_48h_gpu_campaign.py` for CPU regression checks. The README test reads the archived TrackEval and runtime JSON files. The synthetic one-frame occlusion test checks ID continuity at IoU 26/54.

For a new V4 campaign, use a fresh output directory. Older checkpoints and caches lack input manifests. Keep the same settings on resume. `--force` revisits stage decisions and can reuse compatible artifacts. Check `v4_campaign_status.json` after the detached process exits. A failed stage prevents report packaging.

Add `--recovery-sweep` from the first invocation to compare S6 heuristic recovery thresholds 0.55, 0.45 and 0.35 on identical detector caches, without appearance and, when DINOv2 is available, with ambiguity selection. Compare HUMAN HOTA, AssA and ID switches together. A more permissive gate can also reconnect the wrong person. These are planned comparisons outside the archived table. S6 writes paired deltas plus detector, cache and split identifiers into each `v4_mot_summary.json`. S7 includes per-detector `mot_*_recovery.md` reports in `v4_compact_handoff/paper_assets/`.

V4 OOD training groups validation crops by image before checkpoint selection, temperature fitting, conformal calibration and evaluation. The nominal 90% target assumes exchangeability. Correlated crops and weather shifts make empirical coverage by domain important. The development evaluation does not use the sealed final split.

### Five Concrete Engineering Insights
1. **Zero-Retraining Prior-Shift Rescue (`6/6 PASS`)**: Weighted BCE with `pos_weight = 0.068` shifts output logits by `log(0.068) = -2.688`, crushing true-match probabilities below the Hungarian threshold. Subtracting `log(pos_weight)` at inference leaps `D1 BCE Selective` online pair acceptance from **`39.5% → 87.7%`** (cutting false rejections **`-87.3%`** and spurious new-track spawns **`-51.6%`**), recovers up to **+0.0545 HUMAN HOTA** & **+0.0753 VEHICLE HOTA**, holds positive across all **4 traffic-density quartiles (`Q1 Sparse` → `Q4 Extreme Congestion`)**, and cuts selective p95 latency from **38.8 ms → 28.5 ms** with zero retraining.
2. **Real 100-Sequence Occlusion Tax & Official Oracle Error Decomposition (`E01B / E06 / E07`)**: Across `220,558` real BDD100K GT boxes, **`69.4%` (`153,131`) are occluded**, dropping high-confidence recall by `-32.1 pp` (`49.0% → 16.8%`). Official Keep-FP / Drop-FP Oracle decomposition proves the **detector ceiling accounts for `91.7%` (HUMAN), `93.7%` (VEHICLE), and `93.6%` (DET-WEIGHTED) of total HOTA error**, while pure association headroom is `+0.0666 / +0.0380` and FP penalty is `< 0.6%`. Two-stage low-confidence cascade rescues `+26.7 pp` and halves p95 consecutive miss streaks (`39 → 20` frames), while detector recall predicts VEHICLE HOTA (**Pearson `r = 0.714, p = 7.6e-17`**).
3. **Real A6000 Amdahl Breakdown, ML-Systems & Live CPU Kernels**: On 20,030 real A6000 frames, pure CPU Kalman/Hungarian tracking takes only **`1.13 ms/frame`**, whereas full DINOv2 visual encoding accounts for **`87.9%`** of compute (`17.06 ms / 19.41 ms`, Amdahl ceiling `8.28×`). Combining ambiguity-driven selective encoding (`-56.8%` crops, **`1.78×` real A6000 speedup**; **`-77.9%`** vs full BoT-SORT in 4-regime stress tests at `0.988` IDF1), TensorRT-style KL-Divergence INT8 calibration (**`+18.1 dB`** bulk SQNR & **`-85.4%`** ReID score MAE vs MinMax), dynamic crop micro-batching (`2.93×–5.19×` at `B=8`), operator-fusion static liveness arena packing (**`-81.5%`** SRAM, `100%` efficiency, `0` aliasing proven), and live CPU kernel optimizations (**3D `cKDTree` `O(N log N)` `26–40×`** vs `O(N²)`, **NumPy SIMD IoU `7–8×`**, **Hungarian `50×50` in `~29 µs`**, and **256-entry CRC-16 LUT binary ETSI CPM at `>10,000 msg/s` / `8.8×` wire compression**) illustrates separate optimization opportunities measured in different benchmarks.
4. **Controlled sensor fusion benchmark.** The five-state turn model tracks position, speed, yaw and yaw rate. In the 120-step synthetic run with seed 42, the gated EKF fused 20 Hz LiDAR, 10 Hz Doppler radar and 5 Hz camera heading. Its position RMSE was **0.1772 m**, compared with **0.7485 m** for the LiDAR-only constant-velocity baseline and **0.5512 m** for the ungated EKF. It rejected all 17 injected outliers and 8 other measurements. Of all LiDAR innovations, **85.8%** fell below the nominal 95% chi-square cutoff. The earlier 95.4% counted accepted updates only. The diagnostic now includes rejected measurements.
5. **Detection recall and traffic estimation.** The Phase 0B audit feeds recorded recall rates into a simulated corridor with 36 vehicles. In the paired run with seed 42, high-confidence detections alone underestimated density by **85.91%** and the low-confidence cascade underestimated it by **63.20%**. Speed errors were −1.40% and −0.31%. A vehicle can disappear from the estimate while the remaining vehicles still travel at similar speeds. The simulated density change depends on the assumed dropout process. The measured BDD100K metrics are unchanged.
6. **Other component benchmarks.** Pure NumPy/SciPy **Shi-Tomasi + 3-level Pyramidal Lucas-Kanade + RANSAC CMC** cuts dashcam shift RMSE to **`0.017 px`** (`-98.9%` vs mean optical flow under 30% moving foreground cars, `0 IDSW`). **Bayesian Log-Odds BEV Occupancy Grid + Bresenham Ray-Casting + EDT Inflation Costmap + Cost-Aware Octile A\* + C² Cubic Spline + DARE LQR** cuts dynamic ghost trails **`-97.7%`**, lifts occluded VRU occupancy recall **`4.2% → 95.8%`** via exact additive `L_ego + L_rsu`, and achieves **`0` collisions, `+1.73 m` VRU clearance, `2.70 cm` LQR CTE, and `3.5 ms` A\* planning** (vs Ego-Only blind collision `-0.90 m` and Binary A\* corner clip `-0.50 m`).

---

## Five-Pillar CS Architecture

| Pillar | Core Modules | Key Verified Metrics |
|---|---|---|
| **1. 2D Road Perception, Tracking, Uncertainty/OOD & Exact Evaluation** | `drivesense/runtime.py`, `drivesense/evaluation.py`, `drivesense/learning/{calibration,detection_postproc_bench,ood_uncertainty_calibration}.py`, `drivesense/analytics/{bdd_real_evidence_pipeline,bdd_failure_diagnostics,bdd_deep_diagnostics,mot_metrics_verifier}.py`, `drivesense/tracking/tracker_ablation_bench.py` | 28 real A6000 BDD100K arms, 6/6 G2 prior-shift rescue (`38W/42T/0L`), Oracle decomposition (`91.7%/93.7%` det. error); Crowded WBF (`87.2%` AP75 `+15.0 pp`), exact-grad CIoU (`0.00→0.969`), Focal (`5.5e-12`) & Prior-Shift ECE (`-84.5%`); **5-Member Deep Ensemble + Temp Scaling + Split Conformal** (`-77.7%` ID ECE, Epistemic MI OOD AUROC **`0.9985` / `0.0%` FPR@95**, Conformal `94.4% >= 90%`); From-scratch 19-α HOTA/CLEAR/IDF1 verifier (`0.0` geom err) |
| **2. Classical & Deep 3D Vision, Surround BEV, VIO/AMCL & Distributed Fusion** | `cooperation/{lidar_3d_detection,camera_lidar_fusion,stereo_depth_perception,surround_bev_stitcher,amcl_particle_localization,imu_preintegration_vio,distributed_consensus_slam,visual_cmc_optical_flow,ipm_lane_perception,bev_occupancy_grid,lidar_camera_extrinsic_calib,point_cloud_ndt_registration,visual_odometry_epipolar,ekf_slam_2d_landmarks,factor_graph_pose_slam}.py`, `learning/bev_transformer_lift.py`, `tracking/ctra_ekf_tracker.py` | **Forster On-Manifold IMU Preintegration VIO** (`<6e-11` bias Jac err, `122×` O(1) update, bridges `2.0 s` tunnel blackout at **`3.0 cm` RMSE `-99.5%`** vs VO); Stereo 5×5 Census+SGM+LRC (`-92.4%` Bad-1px); 4-Cam 360° SE(3) Surround BEV (`-76.1%` seam, IDSW `20→0`); Multi-View BEVFormer 3D-PE Cross-Attention (`+35.3 pp` nom / `+31.1 pp` ±2.5° pitch IoU vs IPM); KLD-Adaptive Augmented AMCL (`0.103 m`, `-71%` particles, `100%` kidnap recovery); Distributed V2X Byzantine-Resilient CI (`100%` spoof det, `-95.2%` attack RMSE, `98–100%` consistency); L-Shape OBB, Camera–LiDAR Fusion, Pyr-LK CMC, IPM Lanes, CTRA EKF/UKF |
| **3. Real-Time Edge ML Runtime, ONNX, RTOS, Computer Architecture & Compiler** | `analytics/{onnx_edge_runtime,realtime_systems_bench,systems_memory_roofline,edge_quantization_roofline,edge_runtime_profiler,tensor_compiler_operator_fusion,cpu_simd_latency_bench}.py`, `tracking/deadline_controller.py`, `runtime_async_pipeline.py`, `storage/telemetry_store.py` | Live **ONNX Runtime** (Protobuf `ir=8/opset=13`: `3.96×` INT8 compression, `+10.4 dB` SQNR, Selective×INT8 `4.10×`); **AoS→SoA SIMD `88.9×`** (`1,348 M pts/s`), **GEMM Roofline `317 GFLOP/s`**, **OS-Threaded SPSC Ring (`0` torn CRC32 frames, `276k f/s`)** & **5-Layer Orin Nano Budget (`940 MB`, `29.7 ms` 30 Hz OK)**; **2D Spatial Hash `17.9×`**, **RTOS EDF+Selective Shedding (`100%` critical timely, exact RTA)**, **Zero-Copy Ring Slab `14.6×`**; `VFF-RLS+PI` `99.1%`, Operator Fusion Arena `-81.5%` SRAM |
| **4. Motion Forecasting, Behavior Decision, Optimization & Control** | `forecasting_prob.py`, `learning/transformer_trajectory_predictor.py`, `planning/{behavior_idm_mobil,mppi_trajectory_planner,spline_qp_trajectory_opt,hybrid_astar_parking,frenet_lattice,bicycle_nmpc,path_tracking_control,grid_astar_navigator,risk_field}.py`, `cooperation/{fusion_tracker,v2x_codec,v2x_channel,calibration_online}.py` | 6-State Behavior FSM + IDM + MOBIL + Quintic + DARE LQR (`+24.0%` overtake speed, `0` collisions, `0` V2I emergency braking, `1.24 cm` CTE); Vectorized **MPPI** (`K=256, H=22`: `0` collisions, `-90%` steer rate & `-90%` jerk vs Greedy, `~1.5 ms` / `560–670 Hz` CPU); **Apollo Piecewise-Jerk Corridor QP (Cholesky-ADMM)** + **Exact Analytical Kamm Friction-Circle DP** (`0` bound/slip violations, `-89.5%` curvature, `-97.0%` jerk, `+138.8%` speed vs polyline DP in `3.4 ms`); Social Attention `-79.9%` ADE; Hybrid A\*, Frenet, NMPC, Coop EDT A\*+LQR (`+1.73 m` VRU clearance) |
| **5. Intuitive Smart-Transport Bridge, 5-Layer Integration & Fault Dependability** | `smart_transport/{traffic_flow,safety_surrogates,signal_control,v2i_coop,arterial_network}.py`, `simulation/{ad_corridor_integration,fault_injection_stress_bench}.py`, `analytics/road_intelligence.py` | 5-layer coupled crosswalk loop: `0` collisions, `+2.2 s` VRU lead time, `-47%` peak braking, `98.5%` 30 Hz SLA, `-29.3%` intersection queue delay, exact Edie `|q - k·v_s| = 0`; **7-Fault Injection & Compound-Fault CTMC Dependability Harness**: `7/7` subsystem SLAs PASS, compound safe survival `24.0%→99.0%` (`+75.0 pp` vs Baseline) & mission completion `+79.2 pp` vs Static MRM Watchdog, peak lateral `|e_y|` cut `-96.3%`, exact CTMC (`||πQ|| = 5.4e-17`) **`151.6×` MTTUF** at `99.69%` availability |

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
  <img src="docs/paper/figures/fig20_onnx_runtime_and_rtos_systems.png" width="94%" alt="Live ONNX Runtime FP32 vs INT8, 2D Spatial Hash/Quadtree, RTOS EDF+Shedding & Zero-Copy Ring Slab" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig21_stereo_sgm_and_surround_bev.png" width="94%" alt="Real-Pixel 5x5 Census + 4-Dir SGM + LRC Stereo Depth & 4-Camera 360 Surround BEV Handover" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig22_ad_behavior_fsm_mobil_lqr.png" width="94%" alt="Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic Spline + DARE LQR Urban Ablation" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig23_crowded_nms_ciou_focal.png" width="94%" alt="Crowded-Occlusion NMS/WBF, Exact-Gradient CIoU & 1:39 Imbalanced Focal/Prior-Shift" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig24_amcl_localization_and_mppi_planner.png" width="94%" alt="KLD-Adaptive Augmented AMCL Kidnapped Recovery & Vectorized Information-Theoretic MPPI Planner" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig25_mot_metrics_sensitivity_and_bdd.png" width="94%" alt="Exact From-Scratch HOTA / CLEAR MOTA / IDF1 Sensitivity Proofs & BDD100K Triangulation" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig26_bev_transformer_and_spline_qp.png" width="94%" alt="Multi-View BEV 3D-PE Cross-Attention vs LSS/IPM & Piecewise-Jerk Corridor QP + Kamm Velocity" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig27_distributed_consensus_and_byzantine.png" width="94%" alt="Distributed V2X Graph Laplacian Spectral Consensus, Covariance Intersection & Byzantine Spoof Defense" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig28_vio_ood_and_arch_roofline.png" width="94%" alt="Forster IMU Preintegration VIO, Deep Ensemble OOD/Conformal & Computer Architecture Roofline" />
</p>
<p align="center">
  <img src="docs/paper/figures/fig29_fault_injection_resilience.png" width="94%" alt="7-Fault Injection Probes, Compound-Fault Mission Stress & Exact CTMC Dependability" />
</p>
<p align="center">
  <img src="docs/paper/figures/demo_surround_bev_multicam.gif" width="48%" alt="4-Camera 360 Surround BEV Feather Stitching & Cross-Camera Handover Animation" />
  <img src="docs/paper/figures/demo_5layer_ad_corridor_ablation.gif" width="48%" alt="5-Layer Coupled Autonomous Driving & Cooperative V2I Corridor Ablation" />
</p>
<p align="center">
  <img src="docs/paper/figures/demo_bev_occupancy_v2i_coop.gif" width="48%" alt="Bayesian Log-Odds BEV Occupancy Grid & Cooperative V2I Fusion Animation" />
  <img src="docs/paper/figures/demo_zero_oracle_v2i_fusion.gif" width="48%" alt="Zero-Oracle V2I Blind-Spot Recovery Animation" />
</p>

---

## Quick Start (Pure Local CPU — Zero GPU Required)

```bash
# 0. Run the 5-pillar CPU quickstart summary (zero GPU / datasets required)
python examples/quickstart_ad_pipeline.py

# 1. Launch the 6-Tab Interactive CS Autonomous Driving & Cooperative Traffic Workbench (66 OpenAPI routes)
python -m drivesense dashboard --port 8765 --open

# 2. Reproduce all core benchmarks, summary figures (fig10-fig29), 37 LaTeX tables, 5 GIFs & HTML dossier
python scripts/run_core_benchmarks.py

# 3. Inspect individual CLI tools
python -m drivesense audit-bdd-evidence
python -m drivesense audit-bdd-failures
python -m drivesense audit-bdd-deep
python -m drivesense benchmark-det-losses
python -m drivesense benchmark-ood-uncertainty
python -m drivesense verify-mot-metrics
python -m drivesense ablate-trackers --frames 45
python -m drivesense fuse-camera-lidar --frames 5
python -m drivesense benchmark-stereo-depth
python -m drivesense benchmark-surround-bev --frames 24
python -m drivesense benchmark-bev-transformer
python -m drivesense benchmark-amcl-localization
python -m drivesense benchmark-imu-vio
python -m drivesense benchmark-distributed-consensus
python -m drivesense benchmark-visual-cmc --frames 18
python -m drivesense benchmark-ipm-lanes --frames 12
python -m drivesense benchmark-bev-occupancy --steps 20
python -m drivesense benchmark-ctra-ekf --steps 120
python -m drivesense benchmark-onnx-edge
python -m drivesense benchmark-rtos-systems
python -m drivesense benchmark-systems-roofline
python -m drivesense profile-edge-runtime
python -m drivesense benchmark-cpu-kernels
python -m drivesense simulate-ad-behavior
python -m drivesense plan-mppi --samples 256
python -m drivesense optimize-spline-qp
python -m drivesense track-path-control --speed 13.0
python -m drivesense navigate-grid-astar
python -m drivesense detect-lidar-3d --frames 4
python -m drivesense compile-edge-graph
python -m drivesense run-ad-corridor --seeds 11 23 37 53
python -m drivesense benchmark-coop-queue --seed 107 --delay-ms 500 --loss 0.1
python -m drivesense fault-resilience --seed 19 --trials 24
python -m drivesense audit-dossier

# 4. Run the 8-gate release verifier and full automated test suite
python scripts/verify_core_release.py
python -m pytest -q
```

### Key Artifacts & Documentation
- **System Architecture**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **CS Thesis Outline & Artifact Mapping**: [`docs/THESIS_OUTLINE_AND_MAPPING.md`](docs/THESIS_OUTLINE_AND_MAPPING.md)
- **Verified Offline HTML Dossier**: [`docs/paper/drivesense_x_core_dossier.html`](docs/paper/drivesense_x_core_dossier.html)
- **37 Auto-Generated `booktabs` LaTeX Tables**: [`docs/paper/tables/`](docs/paper/tables/)
- **29 Publication Figures + 5 Animated GIFs**: [`docs/paper/figures/`](docs/paper/figures/)
- **Sealed RTX A6000 BDD100K Evidence**: [`research_handoff/v2_1_phase0b_20261204/`](research_handoff/v2_1_phase0b_20261204/)
