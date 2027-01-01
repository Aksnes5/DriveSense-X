# DriveSense-X Core Architecture

DriveSense-X is organized as a modular **5-layer Computer Science autonomous driving & cooperative road perception stack** designed so every layer has clean data contracts, zero circular dependencies, deterministic CPU testability, and direct traceability to real GPU experiments.

```mermaid
flowchart TB
    subgraph L1["Layer 1: 2D/3D Perception, Nonlinear Fusion & Prior-Shift Calibration"]
        A1["YOLO11 / Cache Replay + ByteTrack / OC-SORT / BoT-SORT / 4-Regime Stress Bench<br/>drivesense/runtime.py, evaluation.py, tracking/tracker_ablation_bench.py"]
        A2["Weighted-BCE Prior-Shift Rescue · Oracle Decomposition · 100-Seq Failure & Density Quartiles<br/>drivesense/learning/calibration.py, analytics/{bdd_failure,bdd_deep}_diagnostics.py"]
        A3["3D LiDAR L-Shape · Camera-LiDAR Fusion · Pixel Pyr-LK RANSAC CMC · 5-State CTRA EKF · BEV Log-Odds Grid · SE(3) Calib · 3D NDT · VO<br/>drivesense/cooperation/, drivesense/tracking/ctra_ekf_tracker.py"]
    end

    subgraph L2["Layer 2: Real-Time Edge Runtime, Tensor Compiler & CPU Kernels"]
        B1["VFF-RLS + PI 30Hz Deadline Controller<br/>drivesense/tracking/deadline_controller.py"]
        B2["OS-Threaded Bounded Ring-Buffer Pipeline<br/>drivesense/runtime_async_pipeline.py"]
        B3["KL-Divergence INT8 · Crop Micro-Batching · Amdahl Audit · Graph IR · Live CPU Kernels (SIMD/cKDTree/CRC16-LUT)<br/>drivesense/analytics/"]
        B4["SQLite WAL Telemetry Store<br/>drivesense/storage/telemetry_store.py"]
    end

    subgraph L3["Layer 3: Zero-Oracle Cooperative V2I Fusion"]
        C1["Binary ETSI TS 103 324 CPM Codec (256-Entry CRC-16 LUT) & C-V2X Channel<br/>drivesense/cooperation/v2x_codec.py, v2x_channel.py"]
        C2["Hungarian + Covariance Intersection + Additive Log-Odds Grid Fusion (L_ego+L_rsu)<br/>drivesense/cooperation/fusion_tracker.py, bev_occupancy_grid.py, calibration_online.py"]
    end

    subgraph L4["Layer 4: Classical Motion Forecasting, Planning & Control"]
        D1["3-Mode IMM Kalman (CV/CA/CT) & Social Attention Transformer<br/>drivesense/forecasting_prob.py, learning/transformer_trajectory_predictor.py"]
        D2["Hybrid A* Parking · Frenet Lattice · Bicycle NMPC · EDT Costmap A* + Spline + DARE LQR · Pure Pursuit / Stanley · RSS<br/>drivesense/planning/"]
    end

    subgraph L5["Layer 5: Intuitive Smart-Transport Bridge & Workbench"]
        E1["Edie Generalized Flow (q=k*v) · TTC/DRAC · Virtual Road Sensors<br/>drivesense/smart_transport/traffic_flow.py, safety_surrogates.py, analytics/road_intelligence.py"]
        E2["Max-Pressure + Blind-Spot VRU Protection Signal & Arterial Green-Wave<br/>drivesense/smart_transport/signal_control.py, arterial_network.py"]
        E3["5-Layer Closed-Loop Corridor Simulator & 6-Tab Live Workbench<br/>drivesense/simulation/ad_corridor_integration.py, dashboard/"]
    end

    L1 --> L2
    L1 --> L3
    L2 --> L4
    L3 --> L4
    L3 --> L5
    L4 --> L5
```

---

## Core Data Contracts

1. **Detection & Track Stream (`*.tracks.jsonl`)**: Canonical JSONL contract linking GPU BDD100K tracking (`drivesense/runtime.py`), format converters (`KITTI / MOTChallenge / SUMO FCD`), binary ETSI CPM encoding (`v2x_codec.py`), SQLite WAL ingestion (`telemetry_store.py`), and downstream Edie traffic analytics (`traffic_flow.py`, `road_intelligence.py`).
2. **Calibration Sidecar (`*.prior.cal.json`)**: SHA-256 bound JSON sidecar storing verified training `positive_weight`, `positive_pairs`, `negative_pairs`, and objective metadata without mutating original PyTorch checkpoints (`drivesense/learning/calibration.py`).
3. **Evaluation Contract (`drivesense/evaluation.py`)**: Strict fixed-version TrackEval superclass & class-macro / detection-weighted aggregation separating ordinary BDD100K classes from `HUMAN` / `VEHICLE` / `cls_comb_cls_av` / `cls_comb_det_av`, with per-sequence superclass reconstruction for paired bootstrap inference.
4. **Canonical Benchmark & Audit Contract (`docs/paper/system_benchmarks_report.json`)**: Single source of truth consumed by `report_export.py` (37 auto-generated `booktabs` LaTeX tables), `benchmark_verifier.py` (SHA-256 digests + 8-claim Holm-Bonferroni audit + offline HTML dossier), `scripts/verify_core_release.py` (8-gate release verifier), and `dashboard/server.py` (66 OpenAPI 3.0.3 endpoints).
5. **ONNX-Style Fused Graph IR & Formal Arena Contract (`export_fused_graph_ir_and_verify_arena`)**: Portable JSON operator/tensor IR (`18 → 10` fused ops) paired with an independent `O(N^2)` interval disjointness checker formally proving `0` live-tensor byte overlaps and `100.0%` packing efficiency (`1600 KB == theoretical live-set lower bound`).

---

## Directory Layout

| Path | Responsibility |
|---|---|
| `drivesense/runtime.py`, `evaluation.py`, `tracking/` | Core 2D MOT pipeline, official TrackEval evaluator, 4-regime MOT stress bench (`tracker_ablation_bench.py`), 5-state Nonlinear CTRA EKF (`ctra_ekf_tracker.py`), `VFF-RLS+PI` deadline controller |
| `drivesense/learning/` | Appearance embedding, temporal attention, weighted-BCE prior calibration, Crowded-Occlusion NMS/WBF & Exact-Gradient CIoU/Focal (`detection_postproc_bench.py`), Differentiable Multi-View BEV 3D-PE Cross-Attention (`bev_transformer_lift.py`), Deep Ensemble Uncertainty / OOD / Split Conformal (`ood_uncertainty_calibration.py`), Social Attention Transformer |
| `drivesense/cooperation/` | 3D LiDAR L-Shape, 3D Camera–LiDAR Frustum Fusion (`camera_lidar_fusion.py`), Real-Pixel Stereo 5×5 Census + 4-Dir SGM + LRC (`stereo_depth_perception.py`), 4-Camera 360° SE(3) Surround BEV Stitching & Handover (`surround_bev_stitcher.py`), KLD-Adaptive Augmented AMCL Localization (`amcl_particle_localization.py`), Forster On-Manifold IMU Preintegration VIO (`imu_preintegration_vio.py`), Distributed V2X Spectral Consensus & Byzantine-Resilient CI (`distributed_consensus_slam.py`), Real-Pixel Pyr-LK RANSAC CMC (`visual_cmc_optical_flow.py`), Monocular Pinhole IPM + RANSAC Lanes (`ipm_lane_perception.py`), Bayesian Log-Odds BEV Occupancy Grid + EDT (`bev_occupancy_grid.py`), 6-DoF SE(3) GNC-IRLS, 3D Multi-Res NDT, Monocular 3D VO, EKF/Pose-Graph SLAM, Zero-Oracle V2I Fusion, 256-entry CRC-16 LUT ETSI CPM codec |
| `drivesense/planning/` | 6-State Behavior FSM + IDM + MOBIL + Quintic + DARE LQR (`behavior_idm_mobil.py`), Vectorized Information-Theoretic MPPI (`mppi_trajectory_planner.py`), Apollo Piecewise-Jerk Corridor QP (Cholesky-ADMM) + Analytical Kamm Friction-Circle DP (`spline_qp_trajectory_opt.py`), Hybrid A\* curbside parking, Werling Frenet optimal lattice, Kinematic Bicycle NMPC, Pure Pursuit / Stanley / DARE LQR (`path_tracking_control.py`), Closed-Loop Occupancy EDT A\* + Cubic Spline + DARE LQR (`grid_astar_navigator.py`), RSS risk field |
| `drivesense/smart_transport/` | Edie `q = k·v` traffic flow & bias propagation, ID-free cross-sensor cooperative flow & queue sensing (`cooperative_flow.py`, `cooperative_signal.py`), local binary passage extension (`passage.py`), offline FIFO queue wait audit (`queue_audit.py`), TTC/DRAC safety surrogates, V2I blind-spot recovery, Max-Pressure + VRU signal control, arterial coordination |
| `drivesense/analytics/` | Live ONNX Runtime FP32/INT8 & Pure-Python Protobuf Serializer (`onnx_edge_runtime.py`), 2D Quadtree/Spatial Hash + RTOS EDF/RMA Exact RTA + Zero-Copy Ring Slab (`realtime_systems_bench.py`), Computer Architecture AoS→SoA SIMD / GEMM Roofline / SPSC Ring (`systems_memory_roofline.py`), From-Scratch Exact 19-α HOTA/CLEAR/IDF1 Verifier (`mot_metrics_verifier.py`), Real BDD100K evidence, 100-seq failure & Oracle/mechanistic/quartile audits (`bdd_real_evidence_pipeline.py`, `bdd_failure_diagnostics.py`, `bdd_deep_diagnostics.py`), KL INT8 / micro-batching / Amdahl / Graph IR profiler (`edge_runtime_profiler.py`), Live CPU kernel bench (`cpu_simd_latency_bench.py`), PTQ/Roofline, Edge Tensor Compiler, road intelligence, 37-table LaTeX exporter, Holm-Bonferroni verifier |
| `drivesense/simulation/` | 5-layer coupled autonomous driving & cooperative corridor integration simulator + animated GIF renderer (`ad_corridor_integration.py`), End-to-End 7-Fault Injection & Compound-Fault CTMC Dependability Stress Harness (`fault_injection_stress_bench.py`) |
| `drivesense/dashboard/` | Zero-dependency HTTP server (`server.py`, 66 OpenAPI 3.0.3 routes) + 6-Tab interactive Canvas workbench (`ui.html` with live OOD/Roofline/IMU-VIO/Fault-Resilience/Cooperative-Queue canvases) |
| `scripts/v4_core_gpu_campaign/` | Unattended 8-stage single-RTX-A6000 deep training campaign (YOLO11l@1280, RT-DETR-L@960, 5-member real BDD100K OOD/Conformal ensemble, 3-seed Social Attention Transformer, cross-arch MOT + recovery sweeps, paired MOT audit `mot_comparison.py`) |
| `research_handoff/v2_1_phase0b_20261204/` | Immutable RTX A6000 BDD100K experimental artifacts (28 arms, 20,030 frames, sidecars, TrackEval outputs) |
