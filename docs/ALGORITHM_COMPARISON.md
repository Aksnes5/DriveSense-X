# Tracking algorithm comparison

The BoxMOT implementations below are pinned at v25.0.0. Inspect each tracker
under `boxmot/trackers/box/<name>/tracker.py` and its matching configuration
under `boxmot/configs/trackers/`.

| Tracker | Motion and appearance | Association and lifecycle |
| --- | --- | --- |
| ByteTrack | AABB Kalman state and IoU. Appearance is disabled by design | High-confidence score-fused stage, low-confidence IoU recovery and tentative matching, then activation, lost buffer and duplicate removal. |
| BoT-SORT | AABB center and dimensions Kalman state with CMC. Track embedding history and normalized smooth appearance | Proximity and appearance thresholds constrain the fused first stage. It uses geometric recovery for lower-confidence detections, tentative matching and reactivation. |
| OC-SORT | Observation-centric velocity from past measured boxes | First-stage geometry and velocity consistency. Optional Byte-style recovery and re-association with recent observations. |
| Deep OC-SORT | Observation-centric state and CMC. Confidence-sensitive embedding EMA | Association combines IoU, velocity and an adaptive appearance term; appearance separation affects weights. |
| StrongSORT | Camera-motion compensation, noise-aware motion and normalized appearance | Matching cascade, appearance distance and Mahalanobis gating, then geometric fallback for selected tracks. |
| BoostTrack | Kalman covariance, CMC and configurable embeddings | IoU, shape and Mahalanobis signals with DLO/DUO confidence boosting. The default BoxMOT profile enables embeddings, so record options for comparisons to published variants. |
| HybridSORT | Observation-based motion, ECC default, appearance and confidence cues | Hybrid geometry and confidence costs with appearance-assisted assignment and confidence-stratified recovery. |
| OccluBoost | BoostTrack foundation with adaptive update and motion options | Higher-confidence association, ReID-guided recovery, gated low-score pass and optional GTA track resurrection. |
| SFSORT | Geometry, adaptive confidence thresholds and lightweight track state | Two-stage association and lifetime policies for central and marginal lost tracks. |
| QDTrack | Detector backbone and shared RoI embedding branch; main BDD recipe uses appearance-oriented identity matching | Bi-softmax, class mask, confidence ordering, and bounded tracklet/backdrop memory. Original independent baseline combines a different detector with tracker. |

For tracker-only attribution, use the same detector cache, detection threshold,
input order and ground-truth domain. Report original QDTrack in the complete
system comparison with its Faster R-CNN detector. Comparing the confidence
bands, motion residuals or re-identification gates requires matching or
reporting the baseline preset. Motion-age and retention settings have different
units across implementations, particularly with irregular frame timestamps.

[Pinned BoxMOT trackers](https://github.com/mikel-brostrom/boxmot/tree/857628343860db1ea48ea50db7a73c25b7a3be13/boxmot/trackers/box) ·
[QDTrack matcher](https://github.com/SysCV/qdtrack/blob/c5b10472d7bdd3b9ab75255dd10e48e21f48c54f/qdtrack/models/trackers/quasi_dense_embed_tracker.py)
