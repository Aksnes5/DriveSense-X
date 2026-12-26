# Architecture

~~~mermaid
flowchart LR
    A[Video or image sequence] --> B[Ordered decoder and bounded prefetch]
    B --> C[Detector policy or verified detection cache]
    C --> D[Motion and sparse appearance scheduling]
    D --> E[Track memory and association]
    E --> F[JSONL results and optional video]
    E --> G[Image-plane forecasting]
    G --> F
    F --> H[TrackEval and experiment reports]
~~~

| Boundary | Contract | Implementation |
| --- | --- | --- |
| Frame | Contiguous host RGB `uint8[H,W,3]`, sequence key, zero-based source position, timestamp in seconds | `drivesense/core.py` and `sources.py` |
| Detection and Track | Host half-open `xyxy` pixel coordinates, zero-based class IDs, confidence in [0,1], optional unit-length float32 embedding, track IDs local to each sequence | `tracking/types.py` |
| Detector | List of frames to one detection list per frame. Ultralytics receives contiguous BGR internally. | `detectors.py` |
| Appearance | Crop boxes and RGB frame to `float32[N,D]` normalized descriptors. Model batches are RGB `float[N,3,H,W]` normalized in the crop adapter. | `learning/appearance.py` and `deployment.py` |
| Motion and association | Constant-velocity state with covariance, time-aware prediction, uncertainty gating, candidate features, optional same-identity probabilities, rectangular assignment with unmatched costs | `tracking/motion.py` and `tracking/association.py` |
| Memory and budget | Bounded per-track descriptors, admission and retrieval by quality/diversity, half-life, extraction counts, and age-based reuse | `tracking/memory.py` and `tracking/scheduling.py` |
| Baselines | BoxMOT adapter and isolated QDTrack subprocess with local checkpoint paths | `baselines/` |
| Outputs | Versioned JSONL, model digests, precision, frame ordering, runtime JSON, optional annotated MP4 and TrackEval-compatible format | `runtime.py` and `evaluation.py` |

The tracker processes high-confidence observations first and uses a stricter second stage for low-confidence observations. Missing features, occlusion, variable time steps and empty frames can all reach the same association entry point. Crop quality scores and the phase-correlation option are based on image observations. Camera compensation updates the prediction before association. Memory and scheduling reset on sequence boundaries.

The detector policy can use fixed-size batches plus bounded asynchronous image preparation. Model switching, adaptive resolution and live timing feedback operate one frame at a time so each decision uses the previous frame. Running two detectors can increase resident memory. The artifact provenance records source options and model hashes.

The appearance and association modules train from MOT annotations. Identities are scoped by video and split. The learned association model consumes the same candidate feature representation as the tracker. Ground-truth-derived perturbed observations provide supervised identity targets.

## V1.2 appearance and detector routing

The detector factory normalizes native YOLO, RT-DETR and RF-DETR into the same source-pixel interface. Online routing selects exactly one backend per frame, independent of forecasting and feature cadence. The temporal tracker keeps motion, IDs and disjoint appearance banks when a refresh encoder changes embedding spaces. The learned association checkpoint binds its appearance SHA and split; its token-level paths share the existing one-to-one assignment and rejection rules. [Routing](CROSS_ARCHITECTURE_ROUTING.md) · [Temporal attention](TEMPORAL_ATTENTION_ASSOCIATION.md)

## V3 Full-Stack Autonomous Perception, Verification & ITS Architecture

DriveSense-X V3 layers six modular, independently tested packages over the core BDD100K MOT engine:

| Package | Core Responsibilities | Entry Points |
| --- | --- | --- |
| `drivesense/cooperation/` | Zero-oracle multi-sensor cooperative MOT, 3D LiDAR RANSAC + DBSCAN + L-Shape OBB, 3D Multi-Res NDT Registration on `se(3)`, 6-DoF LiDAR–Camera `se(3)` GNC extrinsic calibration, 3D Monocular Epipolar VO (Normalized 8-Pt RANSAC + 4-Way Cheirality + Lie refinement), Neuromorphic DVS Event-Camera Contrast Maximization optical flow, 4D mmWave Radar OS-CFAR + Kellner Doppler ego-velocity, GPS-denied tunnel tightly-coupled UWB-IMU ES-EKF with asymmetric NLOS gating, BEV Occupancy-Flow CTRV forecasting, 80-pose Sparse GNC-DCS Pose-Graph SLAM, 8-cam Schur 3D BA, 7-state VIO ES-EKF, PBFT RSU consensus with View-Change, binary ETSI CPM/BSM/SPaT codecs, HMAC-SHA256 PKI + Physics MBD + auto-CRL | `detect-lidar-3d`, `register-ndt-3d`, `solve-epipolar-vo`, `estimate-dvs-cmax`, `localize-uwb-imu`, `calibrate-lidar-cam`, `solve-dcs-slam`, `detect-radar-cfar`, `forecast-bev-occflow`, `verify-pbft-rsu`, `encode-v2x` |
| `drivesense/learning/` | DINOv2 projection & temporal attention, Mondrian Group-Conditional Conformal Risk Control (ICLR 2024), Helmholtz Free-Energy EBM OOD Detection (NeurIPS 2020), First-Order MAML cold-start cross-city traffic adaptation, Supersegment Road-Graph ETA GNN (CIKM 2021), Multi-Head ST-GAT, Continuous-Time Neural ODE (RK4 adjoint), Matérn-5/2 GP Bayesian Optimization, Ziebart MaxEnt IRL, Classifier-Guided Fast DDIM Diffusion, Social Self-Attention Transformer, Viscous PINN-LWR, LinUCB/Thompson bandits, Offline Safe RL CQL(H)+FQE | `calibrate-mondrian-crc`, `detect-energy-ood`, `train-maml-traffic`, `train-eta-gnn`, `train-st-gat`, `train-neural-ode`, `autotune-gp-bo`, `train-maxent-irl`, `plan-diffusion-ddim`, `train-offline-cql` |
| `drivesense/planning/` | 3D Hamilton-Jacobi-Isaacs (HJI) ENO2 differential-game reachability PDE, Multi-Obstacle CLF-CBF-QP navigation, Exact RVO2 ORCA multi-agent half-plane LP crowd avoidance, Informed RRT\* with prolate-ellipse sampling & SAT footprint, Exact Rockafellar-Uryasev CVaR-90% Stochastic Shortest Path MILP, Minkowski-Sum Zonotope FRS shield, Exact KKT CBF-QP platoon, STL verifier & SOTIF falsifier, iLQR, CVaR-MPC, MPPI, UCT-MCTS, POMDP, Frenet lattice, Hybrid A\*, SVO Nash IBR merge game, AIM-CBS | `solve-hji-game`, `plan-clf-cbf-qp`, `plan-orca-crowd`, `plan-informed-rrt`, `plan-cvar-route`, `verify-zonotope-frs`, `verify-stl`, `falsify-sotif` |
| `drivesense/tracking/` & `uncertainty/` | Conjugate PMBM RFS tracker with exact Murty K-best & GOSPA, GM-PHD, JPDA, ByteTrack uncertainty cascade, VFF-RLS+PI deadline controller, AgACI online adaptive conformal inference, CRC, Bernstein ADWIN drift, Byzantine CUSUM fault quarantine | `track-pmbm-rfs`, `/api/aci_shift`, `/api/calibration_crc`, `/api/adwin_drift` |
| `drivesense/smart_transport/` | CTDE MARL QMIX 2×2 traffic grid, Pre-factored Consensus ADMM Distributed MPC, Bi-Level Second-Best Cordon MPEC + Braess pricing, Fisk (1980) Logit SUE & ATIS Information Paradox, Urban Metro/Rail Event-Activity Rescheduling HiGHS MILP, High-Capacity Ridesharing RTV-ILP, Cooperative Truck-and-Drone FSTSP Exact Synchronized DP, EV Fleet Bidirectional V2G Smart-Grid LP, Dynamic Curbside Smart-Parking & Cruising Exact Bellman MDP, Urban Network Percolation & Emergency Retrofit MILP, Wasserstein-1 DRO Signal LP, Edie/CTM-EnKF/ARZ/MFD/HERO/VSL/Bus Holding/CVRPTW/Eco-GLOSA | `train-marl-qmix`, `solve-admm-mpc`, `solve-bilevel-mpec`, `solve-sue-atis`, `reschedule-rail-milp`, `solve-ridesharing-rtv`, `solve-drone-truck-fstsp`, `optimize-ev-v2g`, `solve-parking-mdp`, `optimize-resilience-milp`, `optimize-dro-signal` |
| `drivesense/simulation/`, `storage/`, `analytics/`, `dashboard/` | Unified 5-Layer Cross-Pillar Smart-City Digital Nexus (`integrated_smart_corridor_nexus.py`), Closed-Loop Co-Sim Engine, RTOS Exact RTA + Priority Inheritance + DDS QoS (`runtime_rtos_scheduler.py`), Edge Tensor Compiler (Algebraic Operator Fusion + Liveness Memory-Arena Packing), Graph-Laplacian + Vovk Conformal Power Martingale RSU FDI Guard, Bit-Exact SHA-256 Reproducibility & OpenAPI Contract Auditor, OTel Resilience, Causal DiD + AIPW, 107-table LaTeX exporter, 50-figure benchmark suite, offline HTML dossier, **13-tab zero-dependency Workbench serving 138 OpenAPI 3.0.3 REST/SSE endpoints & 69 CLI subcommands** | `run-smart-nexus`, `run-cosim`, `verify-rtos-pip`, `compile-edge-graph`, `guard-rsu-martingale`, `audit-reproducibility`, `audit-dossier`, `dashboard` |
