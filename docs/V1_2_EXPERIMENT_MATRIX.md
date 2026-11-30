# V1.2 experiment matrix

| Group | Controlled evidence |
| --- | --- |
| E10 | Fixed YOLO, RT-DETR and RF-DETR model sizes and road-tuned variants. Same BDD images and shared detector classes for AP |
| E11 | Same detector cache and tracking controls. QD-Crop, ResNet, OSNet, ViT, DINOv2 and DINOv3. Frozen, projection, partial and adapter modes on DINO |
| E12 | Same cache, DINOv3 checkpoint and crop schedule. Fixed fusion, heuristic, MLP, cross-attention and temporal Transformer |
| E13 | Same live cadence, model candidates and tracker. Fixed CNN/RF, periodic, confidence, scene, uncertainty, budget and learned routing |
| E14 | Independent crop baseline. Shared ROI probe available. Shared training and formal comparisons unavailable |
| E15 | Box-only MOT baseline. Detector-prompted propagation available as a clip probe. Mask-assisted and selective recovery comparisons unavailable |
| E16 | Complete candidate, fixed detector controls, refresh, memory, attention, appearance and crop scheduling ablations |

Use `configs/mot.v1_2.example.json` and `configs/experiments.v1_2.json`. E11–E12 use a frozen detection cache. E10, E13 and E16 time live runs separately. Compare E16 fixed-light with fixed-heavy for detector choice, budget with fixed-heavy for adaptive routing, full crops with no-refresh for scheduling, and no-refresh with the complete candidate for refresh. The QD-Crop control trains a separate compatible attention head. This comparison measures an encoder-space substitution under the same matcher architecture.

Select settings on development only. Final runs use explicit cases and an immutable seal tied to sequence membership, case configuration and model/cache hashes. A missing dependency or unrealized module fails only that case. No benchmark values are available from laptop tests. [E0–E9 protocol](EXPERIMENT_MATRIX.md)
