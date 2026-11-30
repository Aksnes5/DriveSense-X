# DriveSense-X V1.2 upgrade report

V1.2 continues from `5adbc716ce2c0432d33aa1c8dbc50e1f1f057385`. The E0–E9 configurations, detector cache V2, final-seal protocol, YOLO and RT-DETR adapters, QDTrack and BoxMOT baselines remain available.

| Area | Delivered | Developer evidence |
| --- | --- | --- |
| RF-DETR | Native batch inference, BDD conversion, train/resume, cache V2 and native export | Official API inspection, mocked output and cache tests |
| Routing | Eight policies, single detection per frame, logistic training, synchronized cost tracking | Causality, split isolation, paired trace and Pareto tests |
| Appearance | Local DINO ViT pooling, fusion and supervised training | Lightweight token geometry, prior pipeline regression |
| Association | Cross-attention and contextual temporal Transformer, causal mining and resume | Temporal token and disjoint bank fixtures |
| Refresh | Bounded uncertainty and interval triggers on live or cached detections | Real encoder callback and memory-space gates |
| Optional research | Shared RF spatial ROI and SAM 2 prompted propagation | Standalone prototypes, no formal MOT metrics |

Windows CPU verification passed 95 tests and 18 subtests with one optional skip. The 49 V1.2 cases, 46 legacy cases and 33 server jobs resolved successfully. The laptop's global `onnxruntime 1.28.0` reports an incompatible installed `protobuf 3.20.3`. The A6000 profile specifies a compatible Protobuf range and uses an isolated environment.

GPU forward/backward, BDD training, backend parity, metric evaluation and routing Pareto results remain `SERVER_VALIDATION_PENDING`. [Validation gates](V1_2_SERVER_VALIDATION_GATES.md)
