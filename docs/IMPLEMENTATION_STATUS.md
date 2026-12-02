# Implementation status

| Area | Current evidence | Next validation |
| --- | --- | --- |
| Data acquisition and integrity | Synthetic ZIP import, loopback range resume, checksum and CRC tests. BDD split leakage and annotation checks. | Real authorized archives, official split counts and complete manifests. |
| Pinned upstream | Source archives and lock hashes, source review, isolated QDTrack command construction and mock integration. | Package install, actual GPU-enabled BoxMOT and legacy QDTrack baselines. |
| Detection and demo | Local inference/training/export interfaces, class mapping, format tests, synthetic cache-to-tracking workflow. | Local weights, fine-tuning, ONNX/TensorRT parity, real videos and grouped detection AP. |
| Appearance | Configurable backbones, scoped pairing, crop normalization, training/resume, retrieval and export implementation. | Torch model checks, real training and retrieval benchmark. |
| Tracker | CPU tests on motion, memory, uncertainty, matching, occlusion, batch order and budget behavior. | Real BDD validation and selective ablations. |
| Learned association and forecasting | Verified proposal and jitter controls, contaminated track quarantine, sealed split policy, GRU/LSTM/Transformer entries and CPU motion baselines. | Real proposal mining and training, checkpoint resume, development calibration and final MOT. |
| Evaluation | Real pinned TrackEval invoked on a synthetic sequence in CPU QA. COCO formatting tested on synthetic annotations. | Standard BDD validation protocol and reports on actual tracks. |
| Performance | Batch ordering, bounded prefetch, clock instrumentation and reproducible perturbations exercised on synthetic inputs. | A6000 latency distributions, throughput, VRAM, cache rates and accuracy/cost trade-offs. |
| Optional KITTI Tracking | Offline validation, split isolation and MOT interchange tested with small synthetic fixtures. | Real KITTI text and PNG coverage. |
| Pre-server gates | Regression tests for cache identity, required appearance and learned modules, disjoint sequence roles and independent stage retry. | Execute S0–S5 and the real per-model gates on the authorized A6000. |

Status for model-, data- and GPU-dependent results is `SERVER_VALIDATION_PENDING`. [Server validation gates](SERVER_VALIDATION_GATES.md) · [Audit and fixes](PRE_SERVER_FIX_REPORT.md) · [Known limitations](KNOWN_LIMITATIONS.md)

## V1.2 additions

RF-DETR, a paired-run logistic router, DINO ViT token pooling and fusion, masked temporal attention, and separate refresh spaces have implementation and local static or lightweight test evidence. Real forward and backward passes, BDD accuracy, resume with production artifacts, ONNX/TensorRT parity and GPU efficiency remain `SERVER_VALIDATION_PENDING`. The shared detector ROI probe and SAM 2 clip propagation are technical prototypes. Shared identity training, integrated mask-assisted tracking and LoRA are unimplemented. [Upgrade report](V1_2_UPGRADE_REPORT.md)

## V2 road reservation evidence

The waiting policy has native-frame allocation receipts, paired coverage and service audits, and a development-only replay that isolates one reservation decision from identical tracker state. CPU fixtures verify gains, losses, unchanged identity outcomes, and crop revocations under a declared dispatch cutoff. Real identity estimates, detector class coverage, and paced resource measurements remain `SERVER_VALIDATION_PENDING`. [Road research guide](V2_ROAD_RESEARCH_GUIDE.md)

The sequence effect audit verifies a pinned plan, split policy and frame witness before reporting gains and losses. It reports both opportunity-weighted and sequence-balanced effects along with sequence resampling, leave-one-sequence-out sensitivity and explicit zero-support strata. [Experiment protocol](V2_0_EXPERIMENT_PROTOCOL.md)

The annotation-led extension independently rebuilds raw MOT road strata and distinguishes shared visible object-frames, trusted detector links, and equal-work anchored identity pairs. The synthetic road bundle covers marked occlusion, small objects, overlap, density, and visible riders with no trusted detection links. [Road research guide](V2_ROAD_RESEARCH_GUIDE.md)
