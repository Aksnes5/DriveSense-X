# Temporal attention association

The high-confidence matcher can use heuristic fusion, the V1.1 MLP, cross-attention or a lightweight temporal Transformer. An appearance-and-geometry query attends to past track embeddings with relative age, quality, detection confidence, historical motion and memory reliability. The contextual variant lets historical tokens attend to one another. Pair features include IoU, spatial consistency, Kalman uncertainty and ambiguity.

Bounded causal history uses explicit padding and a learned null token for missing observations. Fixed-size chunks bound intermediate memory. One-to-one assignment still uses the common class gate, Hungarian solver and unmatched threshold. Formal attention runs must score pairs with real visual history.

Mine via `build-association --temporal-slots 6` on the split-bound detection cache. Candidate collection retains false-positive handling, hard negatives, MOT identity quarantine, and the jittered GT control. A seeded reservoir bounds disk usage. Train via `train-temporal` and use `--contextual` for the second architecture. Restore from `last.pt` with identical data and architecture. Evaluate using the separately mined development NPZ and `eval-association`. The scorer is bound to its encoder digest. [Training protocol](TRAINING_PROTOCOL.md)
