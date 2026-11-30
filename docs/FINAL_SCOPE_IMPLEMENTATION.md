# Frozen scope implementation report

**DriveSense-X: Resource-Aware Temporal Perception for Autonomous Driving**

This delivery follows the approved independent review and preserves the V1.2 baseline at `ef7b846c7719f519272686bcb6a790cafaa0b26e`. The main comparison uses fixed full-frame detection, a single appearance encoder, and bounded track memory. Detector routing remains a conditional comparison. The five-stage intersection scenario motivates the tests. The communication stage remains a design boundary. [V2X feasibility](V2X_FEASIBILITY.md)

## Engineering changes

| Finding | Change | Evidence recorded |
| --- | --- | --- |
| The old route damped an already normalized motion uncertainty. Weak competitors could maximize the scene ambiguity. An empty detection was encoded as a good confidence observation. | Use the original uncertainty scale, top-two viable margins and the mean of the best candidate per detection. Encode an observed empty result explicitly, separate from startup and confident observations. | Route feature and reason log. Logistic artifact and capture schema v2 checks. |
| Detector absence, failed association and an unconfirmed track all looked like missing tracks. | Write detector boxes and the actual assignment state. Compare raw, native-stride visible annotations using class-aware one-to-one matches at IoU 0.5. | `evaluate-events` reports stage counts, per-sequence results, first-hit histograms, reappearance ID and censoring. Wrong-ID recovery and output localization errors are separate. |
| A full crop scheduler could still deliver fewer crops due to resource protection. | Keep the same resource protections in both arms. Record eligible crops, actual crop callbacks, skipped-by-cap counts, the effective cap and named constraints. | `appearance_work` per frame and `appearance_coverage` per run. Coverage is conditioned on processed, eligible detections. |
| Unpaced throughput was insufficient for deadline claims. | Schedule recorded image inputs before decode on a fixed wall-clock cadence and keep all input positions. Drop inputs already overdue before starting detection and record outputs that finish late. | Separate offline throughput, cache replay FPS and paced scheduled-to-result latency. Planned, processed, timely, late, dropped and timeout counts. |
| Core final evidence could be ambiguous about raw inputs. | Extend sealing for the core matrix with final image content, selected annotation digests, event protocol and package implementation digest. Legacy case and cache identities remain readable. | Retain the existing model, split, cache and failure gates. Validate final input and implementation digests before the run and annotation identity before scoring. |

An empty observation is a signal of uncertainty. It does not establish whether a road is empty or whether a sudden target was missed. The periodic strategy is still a separate control. No safety guarantee follows from its interval.

## Experiment families

| Cases | Controlled comparison |
| --- | --- |
| `quality-full-heuristic`, `quality-selective-heuristic`, `quality-full-attention`, `quality-selective-attention` | Two-by-two crop and matcher comparison with the same verified fixed-detector cache, appearance checkpoint, images and annotations. Both attention arms use the same trained cross-attention weights. |
| `paced-reference-full`, `paced-reference-selective` | Same actual fixed detector and encoder. Use heuristic association first and compare full with selective crops at the same offered cadence and deadline. |
| `paced-alternate-full` | Alternate fixed detector with the same appearance and association controls. The stronger working detector is chosen from development evidence. |
| Existing E0 and E13 | Reuse ByteTrack as a quality reference. Compare existing periodic or one routed candidate on development only if fixed detection misses the agreed resource constraint. A policy that stays on one detector can be a valid negative outcome. Keep legacy switching gates for capability tests. |

The example offers 5 frames/s with a 200 ms processed-result deadline. This is a replay comparison setting. The source's annotation spacing and wall-clock processing time are reported separately. For paced quality, TrackEval sees no delivered outputs on dropped or late frames. The raw late predictions remain available for diagnostics. The paced deadline starts at planned arrival and includes decode, queueing, detection, association and output preparation. It excludes JSON serialization and filesystem flush. State can propagate from a late, already processed frame to subsequent inputs. Camera/sensor latency and driving safety remain outside the protocol.

Detection misses are measured against the normalized boxes after detector thresholds. A matching input rejected by the tracker confidence threshold has its own count. An eligible unmatched detection is an association failure. A tentative ID lacks sufficient confirmation hits. An emitted ID that differs from the prior visible episode is a reappearance identity failure. Missing labels without an explicit occlusion flag are visibility gaps. Initial-frame identities are left-censored. Follow-up counters at 0, 1 and 2 annotation intervals include hits, observed misses, end-of-visibility and sequence-boundary censoring.

The offline event protocol is now `bdd-mot-visible-events-v2`. It maximizes class-aware coverage at IoU ≥ 0.5 before optimizing total IoU. Equal optima can leave individual coverage, stage or identity unresolved. Those cases have explicit observation and follow-up counters. Per-frame eligible and matched totals aggregate by class across episodes. Late and dropped observations stay in the event denominators and are excluded from that detector coverage total. The final seal binds the event protocol and implementation. Use one protocol per comparison and keep legacy results versioned. [P0 correction and compatibility](P0_EVENT_EVALUATION_CORRECTION.md)

## Acceptance and stopping rules

- Freeze the detector class panel, thresholds, deadline, acceptable onset miss and identity deltas, and minimum worthwhile resource benefit on development. The routed COCO-to-BDD path has no dedicated rider class. Disclose class coverage and compare per-class and per-sequence observations.
- Adopt selective crops only if real coverage and cost improve while the onset and identity metrics stay within the frozen bounds. A run limited by resource guards is a guarded full policy even when configured as `full`. If fixed detection suffices, keep it. Report defensible negative results without increasing model scope.
- Retain DINO adaptation and temporal training. Mine new association candidates after the corrected ambiguity semantics and use one trained cross-attention checkpoint for the two attention arms. The core gate checks that schema and existing checkpoint and split provenance. Old logistic artifacts require current paired captures and refitting if the optional learned router is ever enabled.
- Preserve old model adapters, temporal variants, matrices and diagnostic prototypes. No V2X implementation, new dataset, larger architecture, or new application direction entered this release.

**SERVER_VALIDATION_PENDING** applies to real BDD100K, GPU forward/backward and training, actual routing or appearance accuracy, timing and VRAM, and deployment parity. [Server handoff](SERVER_EXECUTION_PROMPT.md)

Windows acceptance passed 103 lightweight tests and 18 subtests. The optional Torch test was skipped because Torch is absent. The suite includes a localhost-only synthetic ZIP transfer. The seven-case execution plan resolved successfully and the event and model-validation CLIs were inspected. These checks used synthetic data and mock model calls.
