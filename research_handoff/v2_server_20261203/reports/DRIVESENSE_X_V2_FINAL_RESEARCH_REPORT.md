# DriveSense-X V2 — Final Research Report

**Project** DriveSense-X: Resource-Aware Temporal Perception for Autonomous Driving
**Research framing** Observability-Driven Road Temporal Perception under Resource and Deadline Constraints
**Server** Ubuntu 24.04, NVIDIA RTX A6000 48 GB, driver 580.178.04
**Frozen code** `2aba0df75d2bc15535af84fb92337dca9423fd35` (2026-12-02 22:55:40 +0800)
**Effective code** branch `server-fixes-2aba0df`: `9cfdaf7` (digest_file str path), `454f8a4` (V2 CLI Path serialization)
**Server test suite** 554 passed, 0 skipped
**Report date** 2026-12-03

This report contains only results produced on the server with real BDD100K data,
real pretrained weights and the RTX A6000. Synthetic demonstrations are labelled
as implementation evidence and are never used as performance claims.

---

## 1. Research question

Under a fixed detector and a fixed appearance encoder, can a resource-aware,
deadline-constrained perception system:

1. associate identities when the current appearance crop is missing but history
   exists;
2. predict short-horizon motion probabilistically and use it to recover
   candidates;
3. allocate appearance computation per object through learned counterfactual
   value under a measured device cost;
4. preserve road-level service (pedestrian reappearance, same-ID recovery) at the
   native 5 Hz cadence and a 200 ms deadline, and degrade gracefully at 150 ms?

Every comparison holds the detector, cache, encoder, split policy and evaluation
denominator fixed.

## 2. Data, models and split

| Item | Value |
|---|---|
| BDD100K MOT2020 | 1400 train / 200 val sequences; 278,079 train frames, 39,973 val frames |
| Official archives | all 8 image shards + labels, MD5 verified against the official mirror |
| Split policy | seed 19, 0.5: 1400 train / 100 development / 100 final, disjoint |
| Appearance index | 2,735,140 train boxes / 107,639 identities; 220,558 dev boxes |
| Detector | YOLO11n (COCO, 80 classes, no rider class), 640 px, fp32, confidence 0.1 |
| Encoder | DINOv2 ViT-B/14 (`facebook/dinov2-base`, Apache-2.0), 768-d, frozen backbone + trained projection |
| Detection cache | Cache V2, 278,080 train / 39,974 val rows, SHA-bound pins |
| Appearance training | 10 epochs, 6,552 steps/epoch, loss 1.664 → 1.375 |
| Retrieval (dev) | 1,997 queries: rank-1 0.846, rank-5 0.915, mAP 0.405 (gallery 220,558) |

Detector coverage is a first-order limitation: COCO has no rider class, and
small-object recall is low (see §11). This is reported, not tuned away.

## 3. System architecture

Fixed detector → fixed detection cache → Kalman state and short-horizon motion
distribution → bounded crop allocation under measured cost and deadline →
missing-aware association with trusted visual memory → one-to-one assignment and
track output → optional road context. Dual-appearance evidence, waiting rules and
search variants are explicit switches; the final deployed configuration uses the
heuristic matcher and learned crop value, with temporal attention and motion
recovery evaluated as separate mechanisms.

## 4. D1 — competition-aware association (real proposals)

Mining: full train replay, 278,079 frames, 1 h 43 min; 530,753 candidate edges,
40,000 retained (37,453 trusted positives / 2,547 negatives). Development graph:
20,030 frames, 39,464 edges (36,962 / 2,502), no capacity cut.

| Model | AP | F1@.5 | Brier | row top-1 | col top-1 | chosen-edge acc | incorrect |
|---|---|---|---|---|---|---|---|
| BCE control | .99927 | .9744 | .0365 | .8718 | .9806 | .9969 | 109 |
| BCE + ranking λ=.25 | .99921 | .9709 | .0421 | .8564 | .9788 | .9967 | 116 |

**Negative result.** Bidirectional competition ranking does not improve held-out
candidate metrics and slightly lowers row top-1/F1. The graph is extremely
imbalanced (7 % negatives) and AP is saturated. BCE is retained as the control.

## 5. Core tracking quality (100 development sequences)

| Case | HOTA_H | AssA | IDF1 | IDSW | HOTA_V |
|---|---|---|---|---|---|
| full + heuristic | **.184** | **.223** | **.180** | 1744 | .343 |
| selective(32) + heuristic | .184 | .223 | .181 | 1732 | .343 |
| full + attention (BCE) | .168 | .184 | .157 | 2119 | .336 |
| selective(32) + attention (BCE) | .125 | .104 | .108 | 3015 | .268 |
| full + attention (rank) | .160 | .168 | .147 | 2312 | .336 |
| selective(32) + attention (rank) | .124 | .102 | .107 | 3083 | .263 |

**Negative result for the learned matcher on this domain.** The trained
cross-attention matcher degrades identity versus the heuristic. The
`max_features=32` cap never binds (≈18 detections/frame), so "selective" is
identical to full; real on-demand savings come from the V2 crop scheduler.

## 6. V2 missing-appearance temporal learning

Real selective replay (68.3 % of retained edges have no current appearance;
350,270 missing-query edges, 350,180 with valid history). Held-out development
calibration (38,400 edges, identical graph):

| Variant | all Brier | missing+history | current+history | missing/no-history |
|---|---|---|---|---|
| legacy mask | .0763 | .0284 | .1796 | **.2828** |
| independent mask | .0688 | .0206 | .1693 | .3432 |
| + relations | .0635 | .0259 | **.1385** | .3495 |
| + visibility window | **.0617** | **.0171** | .1556 | **.2072** |

Deployment (100 dev sequences):

| Variant | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|
| legacy | .165 | .180 | .153 | 1986 |
| mask | .146 | .140 | .130 | 2449 |
| relations | .150 | .148 | .134 | 2352 |
| window | **.166** | **.181** | **.155** | **1971** |

**Mixed result.** The window variant is best among V2 temporal models and
essentially matches the legacy reference, and it clearly beats the plain
independent mask; calibration improvements translate to tracking only for the
window variant. All learned temporal matchers remain below the heuristic
control. The mechanism is therefore supported at the probability level but not
promoted for deployment.

## 7. Probabilistic motion and recovery

Held-out one-step audit, 38,916 targets (113,232 censored), image plane:

| Slice | Method | center err px | box-scaled NLL | 90 % coverage |
|---|---|---|---|---|
| all | calibrated residual | 50.6 | .618 | **.899** |
| all | Kalman | 53.6 | 9.426 | .643 |
| age ≤ .25 s | residual | 15.1 | -.718 | .961 |
| age > .60 s | residual | 178.4 | 4.851 | .739 |
| age > .60 s | Kalman | 182.3 | 31.790 | .207 |
| occlusion ≥ .5 | residual | 102.8 | 2.336 | .817 |
| occlusion ≥ .5 | Kalman | 107.7 | 20.689 | .367 |

Deployment (100 dev sequences):

| Case | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|
| kf-shadow | .184 | .223 | .180 | 1744 |
| learned-shadow | .184 | .223 | .180 | 1744 |
| soft | .185 | .224 | .181 | 1746 |
| **recovery** | **.189** | **.236** | **.187** | **1684** |

**Positive but bounded.** Calibration fixes Kalman under-coverage (overall 90 %
coverage .899); verified bounded recovery gives a small consistent identity gain
(HOTA +.005, AssA +.013, 60 fewer ID switches). One-step image-plane only; no
multi-step, metric-speed, distance or safety claim.

## 8. Counterfactual crop value

Mining: 24 pre-registered density-stratified train sequences (6 per visible-object
quartile), 4 interventions/supported frame; 4,754 frames, 13,202 interventions,
77 benefited / 9 harmed / 13,116 unchanged. Two-frame rollout: 17,744 labels.
Development audit: 6,532 interventions, 6,426 complete rollouts.

| Model | MAE | RMSE | signed | harmful/positive | missed positive |
|---|---|---|---|---|---|
| immediate | .0124 | .0975 | -.0025 | 4 | 2 |
| rollout (future w=1) | .0134 | .0973 | -.0017 | 4 | 1 |
| zero baseline | .0076 | .0989 | -.0051 | 0 | 45 |

**Negative result for future-aware value learning.** The rollout model does not
improve held-out prediction; both over-predict on a sparse-positive label and
have higher MAE than zero, though they recover 43/45 true gains vs 0. The
deployed scheduling benefit below is a resource outcome, not evidence of better
long-horizon value prediction.

## 9. Crop scheduling and search (100 dev sequences, cache replay)

| Case | coverage | encoded crops | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| full | 1.000 | 63,515 | .184 | .223 | .180 | 1744 |
| random (equal budget) | .987 | 62,693 | .185 | .225 | .181 | 1741 |
| value (greedy) | .646 | 41,014 | .184 | .223 | .180 | 1750 |
| value (beam 8) | .646 | 41,044 | .184 | .223 | .180 | 1750 |
| value (factorized) | .646 | 41,059 | .184 | .223 | .180 | 1750 |

Value scheduling removes **35.4 %** of appearance work at unchanged
HOTA/AssA/IDF1 (+6 ID switches). Beam and groupwise exact search produce the same
dispatch as greedy on this workload; no search-order benefit is claimed.

Seed stability (same cache, detector, encoder and evaluation config; only the
counterfactual mining/fit seed changes):

| Seed | value coverage | encoded | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| 19 | .646 | 41,014 | .184 | .223 | .180 | 1750 |
| 37 | .694 | 44,048 | .184 | .223 | .180 | 1747 |
| 73 | .651 | 41,323 | .184 | .223 | .180 | 1748 |

The saving direction is stable (30.6–35.4 % fewer crops) with unchanged quality;
the magnitude varies by about five points. Seed 73 is registered as the third
stability seed.

## 10. Road reservation waiting — negative mechanism result

- Registered workload (max_features 4, budget 60:60, factorized): the aged arm
  never applied the waiting rule (`v2_wait_priority_applied=False`), while the
  static arm ran with the crop cap binding (3,549 limited frames, 9,663 skipped
  crops).
- Exploratory stress (max_features 2, 40 ms): the flag applied, but the paired
  crop audit shows identical encoded sets (814 vs 814) and coverage.
- Exploratory greedy solver: the aged arm still did not apply the rule.

Conclusion: on this detector/scene distribution the bounded-wait rule does not
alter actual appearance dispatch under any registered solver. Same-state identity
intervention/effect/casebook tasks were therefore marked
`SKIPPED_WITH_REASON`; the synthetic walkthroughs remain implementation evidence
only. This is a substantive negative result, not an infrastructure failure.

## 11. Road service and failure attribution (paced, dev)

1,137 annotated pedestrian occlusion-reappearance episodes:

| horizon | audited detection verified (ref/final) | same-ID recovery (ref/final) | delay mean ref/final |
|---|---|---|---|
| 100 ms | .7414 / .7414 | .2867 / .2867 | 60.3 / 57.8 ms |
| 200 ms | .7414 / .7414 | .2867 / .2867 | 86.2 / 83.7 |
| 400 ms | .7889 / .7889 | .2955 / .2955 | 118.2 / 115.5 |
| 1000 ms | .8206 / .8206 | .2990 / .2990 | 174.0 / 171.2 |

Failure attribution at 400 ms (5,379 episode starts): first-visible all 3,881
starts, 1,896 verified (48.9 %), detector miss 706, association failure 638,
unsupported class 7; reappearance after annotated occlusion 1,137 starts, 651
verified (57.3 %), miss 144, association 179; small objects 14.5 % first-visible
verified; vulnerable road users 23.8 %; rider has zero supported episode
(COCO gap). Reference and final system are identical in every slice.

## 12. Road semantics (held-out development keyframes)

Data: 100,000 official keyframes, 70k/10k DET labels, 80,000 drivable masks;
road index enrolls the official 1400 train / 100 dev / 100 final videos; frozen
DINOv2 patches at 224 px with a linear 3-class head. The backbone manifest
declares LVD-142M pretraining (no BDD videos) and the full 1400 BDD train videos
used for head fitting, disjoint from dev/final (audited source scope).

Head selection on development (both records kept): 4 epochs gave pixel accuracy
.844, drivable IoU .606, top-label ECE .100; 12 epochs gave .848, .618, .097.
The 12-epoch head is selected; it is weak but usable as soft context. 100
held-out development keyframes:

| Metric | Value |
|---|---|
| pixel accuracy | .848 |
| mean IoU, all labelled classes | .492 |
| drivable-class IoU | .618 |
| region IoU: direct / alternative / background / drivable | .901 / .336 / .240 / .872 |
| boundary F1 (3 native px): direct / alternative / background | .114 / .077 / .047 |
| top-label ECE / Brier / NLL | .097 / .239 / .525 |
| drivable-probability ECE / Brier | .109 / .094 |
| selective: conf ≥ .5 / ≥ .7 / ≥ .9 | coverage .989/.926/.834, risk .146/.118/.077 |

Drivable-region IoU is reasonable, but boundary quality and probability
calibration are weak, and the selective risk at useful coverage is high. The
layer is therefore only justified as read-only soft context with abstention, not
as a hard road mask or feedback signal. Original keyframe metadata gave no
time-of-day/weather strata (all `unknown`), so no condition-specific claim is
made. The context sidecar is exported for the development role.

## 13. Real paced evaluation and sealed final results

Development, 5 Hz, live detection, 20,030 frames:

| Run | timely | late | dropped | p95 latency | coverage | HOTA_H |
|---|---|---|---|---|---|---|
| reference full (200 ms) | 20,028 | 2 | 0 | 63.7 ms | 1.0 | .184 |
| reference selective (200 ms) | 20,030 | 0 | 0 | 54.0 | — | .184 |
| final system (200 ms) | 20,029 | 1 | 0 | 59.7 | .646 | .184 |
| final system (150 ms) | 20,029 | 1 | 0 | 60.3 | .646 | .184 |

Sealed final evaluation, 100 held-out final sequences, 19,943 frames, seal
`ec6ed8bf…` created before any final metric:

| Case | HOTA_H | AssA | IDF1 | IDSW | HOTA_V | coverage | encoded |
|---|---|---|---|---|---|---|---|
| crops-value cached | .177 | .202 | .174 | 2594 | .341 | .606 | 39,610 |
| paced-v2-200 live | .177 | .202 | .174 | 2594 | .341 | .606 | 39,609 |

Paced final: 19,942 timely / 1 late / 0 dropped; scheduled→result mean 38.1 ms,
p95 62.0, p99 71.4. The final system reproduces cached quality and meets the
200 ms deadline on held-out sequences.

## 14. Negative results and limitations

- Learned cross-attention association is worse than the heuristic on this
  COCO-YOLO/BDD domain; ranking is worse than BCE.
- Independent temporal masks improve calibration but hurt no-history slices and
  tracking; only the window variant matches the legacy reference, still below
  heuristic.
- Cross-frame rollout value does not improve held-out value prediction.
- Beam/factorized search do not beat greedy on this workload.
- Road-wait is inert: no effective dispatch change in registered, stress or
  greedy variants.
- Detector domain gap: no rider class; low small-object recall; failures are
  dominated by detector miss, then association.
- Motion claims are one-step image-plane; no metric speed/distance/safety claim.
- The 200 ms and even 150 ms deadlines are not stressed by this dataset; the
  interesting deadline regime would need harder scenes or a smaller encoder.
- Road semantics is usable only as soft context: drivable-region IoU is .872 but
  boundary F1 is .05–.11 and calibration is weak; selective risk remains high.
- RF-DETR native weights and DINOv3 (gated) were not available; no alternate
  detector comparison.

## 15. Reproducibility and artifacts

- Frozen SHA + two minimal fixes with regression tests; effective SHA recorded.
- Data manifests, archive MD5s, cache pins, checkpoint SHAs and the final seal
  are in `artifacts/` (`asset-digests.json`, `final/seal-plan/final-seal.json`).
- Persistent DAG: 85 tasks, atomic state, watchdog with fault-injection
  acceptance (24/24), histories and incident reports.
- All figures are generated by `ops/report/make_charts.py` and
  `make_extra_charts.py` from recorded JSONs; charts are in `charts/`.
- Three real side-by-side videos (baseline vs final system) are in `videos/`;
  a 66-case recorded road-service casebook is `ROAD_SERVICE_CASEBOOK.md`.

## 16. Contributions actually demonstrated

1. A complete real-data pipeline from official BDD MOT archives to sealed final
   evaluation on an A6000, with verifiable artifacts and hash-bound caches.
2. A measured A6000 cost table and a value scheduler that cuts appearance work by
   35 % with unchanged HOTA/AssA/IDF1 and preserved road service.
3. Calibrated one-step motion that fixes Kalman under-coverage and yields a
   small, consistent identity gain with verified recovery.
4. Honest negative evidence for learned association, ranking, independent masks,
   cross-frame value and waiting-aware scheduling on this domain, each preserved
   with full denominators.
