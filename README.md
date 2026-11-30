# DriveSense-X: Adaptive and Efficient Visual Perception for Autonomous Driving

DriveSense-X is a research framework for visual perception in driving videos. Road scenes change rapidly with lighting, weather, traffic density, camera motion, and occlusion. The framework makes it possible to measure how tracking and computational cost change when visual features are reused, requested selectively, or refreshed for ambiguous detections.

## Architecture

~~~mermaid
flowchart LR
    A[Video or image sequence] --> B[Scheduled detector or verified detection cache]
    B --> C[Motion prediction and selective appearance encoding]
    C --> D[Temporal memory and object association]
    D --> E[Tracks and optional 2D forecasts]
    E --> F[Evaluation, runtime reports, and annotated video]
~~~

| Module | Function |
| --- | --- |
| Detection | Local YOLO and RT-DETR adapters, YOLO fine-tuning, BDD100K class mapping, and reusable detection caches |
| Appearance | ResNet, OSNet, ViT, DINOv2, and a QDTrack-inspired crop encoder with contrastive and triplet training |
| Tracking | Quality- and diversity-aware appearance memory, uncertainty gating, learned association, and configurable BoxMOT baselines |
| Scheduling | Per-frame feature budgets, cache reuse, ordered batching, bounded prefetch, and optional adaptive detector size or resolution |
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

V1.1 adds fail-closed profiles for appearance and learned experiments, detector cache v2, real YOLO proposal supervision and resumable server gates. Existing v1 caches need to be regenerated. [Pre-server engineering audit](docs/PRE_SERVER_AUDIT.md) · [Server validation gates](docs/SERVER_VALIDATION_GATES.md)

| State | Scope |
| --- | --- |
| Implemented | Local data, detection, appearance, tracking, training, forecasting, evaluation, and deployment interfaces |
| Development tests passed | Synthetic dataset and tracking workflows, loopback download resume, runtime batching, and pinned TrackEval on synthetic inputs |
| `SERVER_VALIDATION_PENDING` | Real BDD100K archives and benchmarks, trained checkpoints, CUDA performance, and ONNX/TensorRT deployment parity |
| Unimplemented | Dedicated multi-stream GPU scheduling, a native DriveSense-X C++ runtime, a web dashboard, and LoRA |

The forecasts describe image-plane motion for research. See [implementation status](docs/IMPLEMENTATION_STATUS.md), [known limitations](docs/KNOWN_LIMITATIONS.md), and the [server agent prompt](docs/SERVER_EXECUTION_PROMPT.md).

## Acknowledgments and licensing

Thanks to the BoxMOT, QDTrack, TrackEval, BDD100K, and Ultralytics authors and contributors. The project publishes its own source and dependency references. Third-party archives, model weights, datasets, and a combined runtime distribution are outside this release. See the upstream terms before redistributing or deploying those components. [Attribution and citations](THIRD_PARTY_NOTICES.md) · [Licensing boundaries](docs/LICENSE_AND_ATTRIBUTION.md)
