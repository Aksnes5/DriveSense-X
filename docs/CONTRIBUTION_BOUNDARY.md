# Contribution boundary

DriveSense-X defines the BDD100K preparation and measurement path, an appearance
and motion experiment, and an evaluation harness that can compare their
effects on the same data. Candidate contributions are supported through
controlled comparisons of concrete implementations.

| DriveSense-X work | Related existing implementation | Evidence required |
| --- | --- | --- |
| Multi-prototype memory with explicit admission and eviction policies | BoxMOT already provides EMA, galleries, confidence-aware updates and tracklet recovery. QDTrack retains tracklets and backdrop appearance. | Compare latest, EMA, FIFO, quality and diverse selection at identical feature and capacity settings. Report memory size, identity switches and recovery coverage. |
| Candidate-level motion, appearance and quality association | Multiple baselines already fuse appearance, confidence, overlap and Kalman gating. | Compare IoU, fixed fusion, heuristic and learned scoring against matched detections, with effective gates and matched pairs recorded. |
| Frame-level embedding budget against candidate ambiguity | BoxMOT already supports lazy inference, batched crops and cache reuse. | Hold checkpoint, resolution and detections fixed. Compare crop counts, cache behavior, latency distribution and tracking metrics. |
| Sequence-scoped road ReID and BDD100K benchmarking | Similarity learning, pretrained backbones, proposal matching and benchmark metrics are established. | Record BDD split and identities, sampling and checkpoint setup, metrics and reproduction commands. |
| AABB adapter and complete baseline execution | Detector, original QDTrack, BoxMOT algorithms and TrackEval metric implementations belong to upstream. | Preserve exact revisions, baseline configs, inputs, timing protocol and run provenance. |

A reported improvement needs a dataset-backed run and the relevant ablation.
Local synthetic cases validate contracts, state transitions and input/output
semantics. They do not establish accuracy, real-world robustness, or novelty
relative to the literature.
