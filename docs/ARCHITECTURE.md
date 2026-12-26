# DriveSense-X Core Architecture

DriveSense-X is organized as a modular **5-layer Computer Science autonomous driving & cooperative road perception stack** designed so every layer has clean data contracts, zero circular dependencies, deterministic CPU testability, and direct traceability to real GPU experiments.

```mermaid
flowchart TB
    subgraph L1["Layer 1: 2D/3D Perception & Prior-Shift Calibration"]
        A1["YOLO11 / Cache Replay + ByteTrack / OC-SORT / BoT-SORT / 4-Regime Stress Bench<br/>drivesense/runtime.py, evaluation.py, tracking/tracker_ablation_bench.py"]
        A2["Analytical Weighted-BCE Prior-Shift Correction & 100-Seq Root-Cause Diagnostics<br/>drivesense/learning/calibration.py, analytics/bdd_failure_diagnostics.py"]
        A3["3D LiDAR L-Shape · 3D Camera-LiDAR Frustum Fusion · 6-DoF SE(3) Calib · 3D NDT · VO<br/>drivesense/cooperation/"]
    end

    subgraph L2["Layer 2: Real-Time Edge Runtime & Tensor Compiler"]
        B1["VFF-RLS + PI 30Hz Deadline Controller<br/>drivesense/tracking/deadline_controller.py"]
        B2["OS-Threaded Bounded Ring-Buffer Pipeline<br/>drivesense/runtime_async_pipeline.py"]
        B3["KL-Divergence INT8 · Dynamic Crop Micro-Batching · Amdahl Audit · Operator-Fusion Graph IR<br/>drivesense/analytics/"]
        B4["SQLite WAL Telemetry Store<br/>drivesense/storage/telemetry_store.py"]
    end

    subgraph L3["Layer 3: Zero-Oracle Cooperative V2I Fusion"]
        C1["Binary ETSI TS 103 324 CPM Codec (CRC-16) & C-V2X Channel<br/>drivesense/cooperation/v2x_codec.py, v2x_channel.py"]
        C2["Hungarian + Covariance Intersection + Kinematic Latency Comp.<br/>drivesense/cooperation/fusion_tracker.py, calibration_online.py"]
    end

    subgraph L4["Layer 4: Classical Motion Forecasting & Planning"]
        D1["3-Mode IMM Kalman (CV/CA/CT) & Social Attention Transformer<br/>drivesense/forecasting_prob.py, learning/transformer_trajectory_predictor.py"]
        D2["Hybrid A* Parking · Frenet Lattice · Bicycle NMPC · Pure Pursuit / Stanley / DARE LQR · RSS<br/>drivesense/planning/"]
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
4. **Canonical Benchmark & Audit Contract (`docs/paper/system_benchmarks_report.json`)**: Single source of truth consumed by `report_export.py` (16 auto-generated `booktabs` LaTeX tables), `benchmark_verifier.py` (SHA-256 digests + 8-claim Holm-Bonferroni audit + offline HTML dossier), `scripts/verify_core_release.py` (8-gate release verifier), and `dashboard/server.py` (42 OpenAPI 3.0.3 endpoints).
5. **ONNX-Style Fused Graph IR & Formal Arena Contract (`export_fused_graph_ir_and_verify_arena`)**: Portable JSON operator/tensor IR (`18 → 10` fused ops) paired with an independent `O(N^2)` interval disjointness checker formally proving `0` live-tensor byte overlaps and `100.0%` packing efficiency (`1600 KB == theoretical live-set lower bound`).

---

## Directory Layout

| Path | Responsibility |
|---|---|
| `drivesense/runtime.py`, `evaluation.py`, `tracking/` | Core 2D MOT pipeline, official TrackEval evaluator, 4-regime MOT stress bench (`tracker_ablation_bench.py`), `VFF-RLS+PI` deadline controller |
| `drivesense/learning/` | Appearance embedding, temporal attention, weighted-BCE prior calibration, Social Attention Transformer |
| `drivesense/cooperation/` | 3D LiDAR L-Shape, 3D Camera–LiDAR Frustum Fusion (`camera_lidar_fusion.py`), 6-DoF LiDAR–Cam SE(3) GNC-IRLS, 3D Multi-Res NDT, Monocular 3D VO, EKF/Pose-Graph SLAM, Zero-Oracle V2I Fusion, ETSI CPM binary codec |
| `drivesense/planning/` | Hybrid A\* curbside parking, Werling Frenet optimal lattice, Kinematic Bicycle NMPC, Pure Pursuit / Stanley / DARE LQR lateral tracking (`path_tracking_control.py`), RSS risk field |
| `drivesense/smart_transport/` | Edie `q = k·v` traffic flow & bias propagation, TTC/DRAC safety surrogates, V2I blind-spot recovery, Max-Pressure + VRU signal control, arterial coordination |
| `drivesense/analytics/` | Real BDD100K evidence & 100-seq failure audit (`bdd_real_evidence_pipeline.py`, `bdd_failure_diagnostics.py`), KL INT8 / micro-batching / Amdahl / Graph IR profiler (`edge_runtime_profiler.py`), PTQ/Roofline, Edge Tensor Compiler, road intelligence, 16-table LaTeX exporter, Holm-Bonferroni verifier |
| `drivesense/simulation/` | 5-layer coupled autonomous driving & cooperative corridor integration simulator + animated GIF renderer (`ad_corridor_integration.py`) |
| `drivesense/dashboard/` | Zero-dependency HTTP server (`server.py`, 42 OpenAPI 3.0.3 routes) + 6-Tab interactive Canvas workbench (`ui.html`) |
| `research_handoff/v2_1_phase0b_20261204/` | Immutable RTX A6000 BDD100K experimental artifacts (28 arms, 20,030 frames, sidecars, TrackEval outputs) |
