# Cross-architecture routing

Fixed-light, fixed-heavy, periodic, confidence, scene, uncertainty, budget and learned policies select one detector per frame. The selector uses current cheap RGB statistics and the preceding detection count, confidence, small-object ratio, track ambiguity, loss, motion uncertainty and elapsed compute time. GPU free memory contributes a resource gate. Routing state resets by sequence.

Hysteresis, minimum dwell and switching penalty control oscillation. A resource guard may leave the expensive path early. `both` retains loaded models and `one` evicts inactive models and records reloads. The configuration fixes common classes, per-slot confidence calibration and detector resolution. All modes use one tracker and source-coordinate boxes. Measure detector bias and identity stability with matched-class AP, AssA and ID switches. Compare cold starts, route overhead, end-to-end p95 and allocated memory separately.

The learned logistic policy fits paired fixed-model traces using a class-aware box F1 difference and measured cost delta as the preference target. Source order and RGB digests must match, and policy-bound training sequences must be disjoint from the assessment phase. The checkpoint binds model digests, precision, preprocessing settings, class population and calibration. The target is a per-frame localization proxy.

`drivesense.routing_fit pareto` accepts a measured TrackEval field and rejects differing frame content, cadence, precision, queue or evaluation role. It excludes cache replays. [E13 protocol](V1_2_EXPERIMENT_MATRIX.md)
