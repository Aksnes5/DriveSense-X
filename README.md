# DriveSense-X: Resource-Aware Temporal Perception for Autonomous Driving

DriveSense-X studies resource-aware single-vehicle perception in driving videos. Its core compares fixed full-frame detection with exhaustive or selective appearance extraction, temporal memory and identity association. It measures first-visible detection, track confirmation, identity continuity and latency under the same inputs. Cross-architecture detector routing remains an experimental comparison. [Core protocol](docs/FINAL_SCOPE_IMPLEMENTATION.md)

## V2 research profile

The opt-in V2 profile studies missing-appearance association, calibrated motion feedback, crop-value scheduling, and source-aware road observations. The frozen core remains available as an experimental control. Real data, model and GPU validation is `SERVER_VALIDATION_PENDING`. [Implementation](docs/V2_0_IMPLEMENTATION_REPORT.md) · [Architecture](docs/V2_0_ARCHITECTURE.md) · [Experiment protocol](docs/V2_0_EXPERIMENT_PROTOCOL.md) · [Server handoff](docs/V2_0_SERVER_EXECUTION_PROMPT.md)

Run `python -B -m drivesense.v2.road_demo --format markdown` for a synthetic crossing walkthrough. The road research guide links this demonstration to paired BDD road evidence and held-out motion checks. [Road research guide](docs/V2_ROAD_RESEARCH_GUIDE.md)

Run `python -B -m drivesense.v2.road_lab --study-trials 64` to reproduce delayed identity effects and compare greedy, beam, and groupwise crop allocation against exhaustive synthetic search. The same guide covers paired road service curves, failure attribution, and crop allocation audits. [Road research guide](docs/V2_ROAD_RESEARCH_GUIDE.md)

Run `python -B -m drivesense.v2.road_wait_lab --evidence-dir artifacts/road-wait-demo --with-reports` for a complete synthetic replay of static and waiting-aware road reservations. It includes the tracking receipts, crop exposure, service stability checks, and a Chinese casebook. [Road research guide](docs/V2_ROAD_RESEARCH_GUIDE.md)

The same bundle includes a shared-state replay showing how reallocating one appearance crop can help or hurt a returning pedestrian's identity two frames later. `road_wait_effect` separates visible annotations, trusted detector links, and eligible identity pairs for dense traffic, overlapping and small objects, and explicitly annotated reappearance. Its optional casebook links those counts to frame-level appearance decisions, memory updates, and track outcomes. The synthetic bundle includes [three walkthroughs](docs/V2_ROAD_RESEARCH_GUIDE.md#从场景分母读到逐帧证据) covering reappearance, overlap, and rider coverage. Real BDD100K and paced validation remain `SERVER_VALIDATION_PENDING`. [Server execution plan](docs/V2_0_SERVER_EXECUTION_PROMPT.md)

The optional path audit covers every eligible pair at a registered endpoint. It distinguishes a later new ID from an earlier disruption followed by reconnection, and reports where the shared input has no trustworthy identity observation. [Read the path census](docs/V2_ROAD_RESEARCH_GUIDE.md#看完整配对的身份过程)

## Architecture

~~~mermaid
flowchart LR
    A[Video or image sequence] --> B[Fixed detection or verified detector cache]
    B --> C[Motion prediction and exhaustive or selective appearance encoding]
    C --> D[Temporal memory and heuristic or attention association]
    D --> E[Tracks and optional 2D forecasts]
    E --> F[Evaluation, runtime reports, and annotated video]
~~~

| Module | Function |
| --- | --- |
| Detection | Local YOLO, RT-DETR and RF-DETR adapters, BDD100K fine-tuning, and reproducible fixed-detector caches |
| Appearance | DINOv2, DINOv3 ViT, ResNet, OSNet, ViT and a QDTrack-inspired encoder with contrastive and triplet training |
| Tracking | Quality-aware temporal memory, separate encoder spaces, and cross-attention or temporal Transformer association |
| Scheduling | Budget-aware model routing, active feature refresh, live switching measurements, ordered batching and bounded prefetch |
| Forecasting and deployment | Constant velocity, Kalman, GRU, and Transformer image-plane forecasts, plus PyTorch, ONNX, and optional TensorRT paths |
| Experiments | Detection AP, TrackEval MOT metrics, ReID, association, forecasting, and repeatable ablations |

The detector and baseline adapters use separately installed upstream dependencies. The project-authored work includes the tracker, memory and scheduling policies, appearance training, learned association, and the experiment and data tooling. The crop encoder draws on QDTrack's similarity-learning principles and has a separate training pipeline. The original QDTrack baseline runs in its own environment. [Architecture](docs/ARCHITECTURE.md) · [Upstream audit](docs/UPSTREAM_AUDIT.md) · [Contribution boundaries](docs/CONTRIBUTION_BOUNDARY.md)

## Install

Use Python 3.10–3.13. Run the examples from the checkout root. This setup is sufficient for the data tools and basic CPU tests.

~~~bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m drivesense doctor
python -m pytest -q
~~~

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. For A6000 training, inference, and metrics, use the server dependency profile and fetch the optional upstream versions from `upstream.lock.json`. The fetcher verifies SHA-256 and retains each upstream license. [A6000 server handoff](docs/SERVER_HANDOFF.md) · [Pinned dependency instructions](third_party/README.md)

## Prepare data and train

Use authorized BDD100K Detection 2020 and MOT 2020 archives or an existing extracted copy. A download plan is local-only. The preparation tools verify archive integrity, annotation coverage, and sequence separation, then export YOLO labels and split-specific ReID indexes.

~~~bash
python -m drivesense.datasets plan --profile all --archives data/bdd100k-archives
python -m drivesense.datasets verify --root "$RAW" --task all --output "$PREP/bdd100k.manifest.json"
python -m drivesense.datasets convert-yolo --root "$RAW" --output "$PREP/yolo-bdd100k"
python -m drivesense.datasets export-reid --root "$RAW" --output "$PREP/reid-train.jsonl"
~~~

The training CLI supports local YOLO weights, appearance backbones, the learned matcher, and 2D trajectory models, with separate validation indexes and resumable checkpoints. [Dataset protocol](docs/DATASET_PROTOCOL.md) · [Training commands](docs/TRAINING_PROTOCOL.md) · [KITTI 2D protocol](docs/KITTI_PROTOCOL.md)

## Infer and evaluate

Copy `configs/mot.adaptive.example.json` to `configs/mot.local.json` and set the local checkpoint and device. Leave FPS unset to use the rate reported by a video source.

~~~bash
python -m drivesense infer --config configs/mot.local.json --source-kind video \
  --source /path/to/road-video.mp4 --output artifacts/demo.tracks.jsonl --video artifacts/demo.mp4
python -m drivesense experiment-plan --config configs/mot.local.json \
  --matrix configs/experiments.v1.json --output artifacts/plan
~~~

Use `cache-detections` to hold detection inputs fixed across tracking experiments, and `evaluate-mot` or `evaluate-detection` for the matching metric protocol. The `drivesense.demo compare` command can render a baseline and adaptive tracker side by side. [Evaluation commands](docs/EVALUATION_PROTOCOL.md) · [Experiment matrix](docs/EXPERIMENT_MATRIX.md) · [Performance methodology](docs/PERFORMANCE_ENGINEERING.md)

## Status

V1.2 adds an independent E10–E16 matrix. The original E0–E9 matrix and V1.1 cache V2 remain supported. The V1.2 server plan covers the newer detector, representation, association and routing checks. [V1.2 experiment matrix](docs/V1_2_EXPERIMENT_MATRIX.md) · [A6000 execution prompt](docs/SERVER_EXECUTION_PROMPT.md)

| State | Scope |
| --- | --- |
| Implemented | RF-DETR native adaptation, DINO ViT representation, causal routing, temporal attention, active memory refresh and the original pipeline |
| Development tests passed | Synthetic workflows, detector mocks, cache identity, temporal geometry, route causality and pinned TrackEval on synthetic inputs |
| `SERVER_VALIDATION_PENDING` | Real BDD100K archives and benchmarks, trained checkpoints, CUDA performance, and ONNX/TensorRT deployment parity |
| Technical prototype | Shared RF-DETR ROI features and SAM 2 detector-prompted mask propagation |
| Unimplemented | Shared-feature identity training, integrated mask-assisted recovery, and LoRA |

The forecasts describe image-plane motion for research. See [implementation status](docs/IMPLEMENTATION_STATUS.md), [known limitations](docs/KNOWN_LIMITATIONS.md), and the [server agent prompt](docs/SERVER_EXECUTION_PROMPT.md).

## Acknowledgments and licensing

Thanks to the RF-DETR, DINOv2, DINOv3, SAM 2, MOTIP, BoxMOT, QDTrack, TrackEval, BDD100K and Ultralytics authors and contributors. The repository publishes project source and locked dependency references. Verify applicable terms for separately obtained data and checkpoints. [Attribution and citations](THIRD_PARTY_NOTICES.md) · [Licensing boundaries](docs/LICENSE_AND_ATTRIBUTION.md)
