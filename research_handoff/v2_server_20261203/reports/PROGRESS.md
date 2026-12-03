# DriveSense-X server progress

Frozen code: `2aba0df75d2bc15535af84fb92337dca9423fd35` (2026-12-02 22:55:40 +0800)
Workspace: `/media/bn/37b77782-9321-42a0-8a20-f53b4ec9179d1/xyl/drivesense`
Last update: 2026-12-03 02:35 +0800

## S0 — environment and tests (COMPLETED)

- GPU: RTX A6000 48 GB (UUID `GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`), driver 580.178.04.
- CPU 32 threads, 93 GiB RAM. Data disk 3.9 TB free.
- Python 3.12.3 venv `repo/.venv`; torch 2.8.0+cu128, torchvision 0.23.0+cu128, CUDA available.
- transformers 5.1.0, ultralytics 8.3.203, BoxMOT 25.0.0 (pinned), TrackEval 1.0.dev1 (pinned), numpy 2.2.6.
- `uv pip check`: all 100 packages compatible.
- `doctor --require-cuda`: passed (48,268 MiB free).

### Tests

| Run | Result |
|---|---|
| First server run (TrackEval absent) | 551 passed, 1 skipped |
| With pinned TrackEval installed | **552 passed, 0 skipped** |

The three PyTorch tests and the pinned TrackEval test now execute. Receipts:
`receipts/pytest-s0.xml`, `receipts/pytest-s0-trackeval.xml`.

### Synthetic end-to-end (implementation evidence only)

- road_demo 0.7 s, road_lab 1.1 s, road_wait_lab 1.2 s, all rc=0.

## S1 — data and weights (COMPLETED)

### BDD100K MOT2020

- Source: official archives re-hosted at `hf-mirror.com/datasets/mrhwl123/BDD100kMOT`;
  the mirror README points at the official Berkeley server. `dl.cv.ethz.ch` no
  longer resolves; the official host measured 16–50 KB/s and could not move 47 GB.
- All 8 image shards + labels downloaded; **every archive verified against the
  official MD5**; val shard completed via 8 parallel HTTP ranges after an SSL reset.
  Receipt: `data/archives/bdd-mot-fetch-receipt.json`.
- Unpacked and CRC/coverage verified: **1400 train / 200 val sequences**,
  278,079 train frames, 39,973 val frames. Manifest:
  `data/prepared/bdd100k-2020-mot.manifest.json`.
- Frozen split policy (seed 19, 0.5): 1400 train / 100 development / 100 final,
  disjoint. `data/prepared/sequence-policy.json`.
- ReID indexes: train 2,735,140 boxes / 107,639 identities; dev 220,558 boxes.

### Weights (CUDA-verified)

| Asset | SHA-256 | Note |
|---|---|---|
| YOLO11n | `0ebbc80d…44ee1` | COCO 80 classes, **no rider class** (gap reported) |
| DINOv2 ViT-B/14 (`facebook/dinov2-base`) | `d73036b5…aa0841` | Apache-2.0, 768-dim |
| Frozen appearance checkpoint | `a9265ed7…c5ece` | init-appearance `--mode frozen` |
| DINOv2 partial gate | — | `artifacts/gates/dinov2-partial.json` passed on CUDA |

DINOv3: gated license, not acquired. RF-DETR native weights: not yet verified
(HF Roboflow repo is transformers-format, not the adapter's native checkpoint).

## Real A6000 speed pass (`manifests/speed-bench.json`)

600 native development frames from 3 contiguous sequences:
JPEG decode 1.89 ms; YOLO11n@640 7.18 ms batch 1 (139 fps) / 43.9 ms batch 8 (182 fps);
DINOv2 224 batch 1 7.74 ms, batch 16 64.3 ms (249 crops/s); peak VRAM 0.63 GB.

## Real smoke end-to-end (COMPLETED)

- 607-frame symlink subset over 3 development sequences.
- `cache-detections` on the real subset (Cache V2, pin written) — completed.
- `infer` with real YOLO + DINOv2 frozen appearance — **completed in 29.4 s**,
  2180 appearance forwards, all detections replayed; `artifacts/smoke/dev.tracks.jsonl`.
- Video rendering is intentionally excluded from `infer`; delivery videos will
  use the demo workflow.

## Running now

- Cache V2 full val and train (GPU). Appearance projection training is
  temporarily paused (SIGSTOP, reversible, context retained) because controlled
  measurement showed batch-1 detector inference was ~10× slower under its GPU
  occupancy; an automated watcher resumes it the moment both caches finish.
  This is a scheduling change only; no algorithm, data, or budget change.
- DET2020 labels (57 % at 02:28) and drivable maps fetching from the official
  slow host in the background; they are P1 and do not block the MOT mainline.

## DAG

39 tasks in `TASK_PLAN.json`; S0 and MOT acquisition/prep completed; the
assoc → temporal → motion → value chain is registered and dependency-gated.

## 05:20 update — training, cost, first fix

- Appearance projection trained 10 epochs on 107,639 train identities:
  loss 1.664 (epoch 1) → 1.375 (epoch 10); checkpoint `runs/appearance-dinov2-proj/last.pt`.
- Measured encoder cost table (`artifacts/v2/raw-cost.json`, scope `encoder_pipeline_only`,
  device/encoder SHA bound): p95 9.07 ms (1 crop), 12.85 (2), 20.10 (4), 35.34 (8);
  80 real development frames, 20 per bin.
- Working matrices generated with absolute paths (`artifacts/matrices/`).
- DET2020 "labels" archive from the official mirror is mislabeled content (2000 jpg,
  zero annotations) → marked invalid. Official `bdd100k_labels.zip` was fetched
  instead: 100,000 per-image detection label JSONs (valid). Keyframe images are
  being fetched in parallel (5.67 GB) for detection/road use.
- Drivable-area maps archive verified (80,000 id masks + color labels).
- **Minimal source fix**: `digest_file` coerced `str` to `Path`
  (association mining passed `cfg.encoder_checkpoint` as str). Branch
  `server-fixes-2aba0df`, commit `9cfdaf7`, regression test added;
  full suite **553 passed**. Effective run SHA recorded in `TASK_PLAN.json`.

## 07:40 — D1 association results (development, held-out)

Mining: full train replay 278,079 frames took 1h43m; 530,753 candidate edges seen,
40,000 retained (reservoir capacity), 37,453 trusted positives / 2,547 negatives.
Development NPZ: 20,030 frames, 39,464 edges (36,962 pos / 2,502 neg), no capacity cut.

| Model | AP | F1@0.5 | Brier | Row Top-1 | Col Top-1 | Chosen-edge acc | Incorrect edges |
|---|---|---|---|---|---|---|---|
| BCE control | 0.99927 | 0.9744 | 0.0365 | 0.8718 | 0.9806 | 0.9969 | 109 |
| BCE + ranking (λ=.25) | 0.99921 | 0.9709 | 0.0421 | 0.8564 | 0.9788 | 0.9967 | 116 |

Ranking does not improve held-out candidate metrics and slightly lowers row Top-1
and F1. Per protocol it is a negative result; BCE is retained for downstream
attention comparisons unless the identity-level tracking runs contradict this.
Note the candidate graph is very imbalanced (7 % negatives) and AP is saturated,
so these numbers mostly describe positive-edge recovery.

First real MOT development case (`quality-full-heuristic`, 20,030 frames):
HUMAN HOTA 0.184 / AssA 0.223 / IDF1 0.180 / IDSW 1744; VEHICLE HOTA 0.343;
bicycle DetA 0.028. Detector-domain coverage is the dominant limitation and is
reported as such, not tuned away.

## 08:10 — core development quality matrix (real, 100 dev sequences)

Fixed YOLO11n cache + trained DINOv2 projection; standard TrackEval.

| Case | HUMAN HOTA | AssA | IDF1 | IDSW | VEHICLE HOTA |
|---|---|---|---|---|---|
| full + heuristic | **0.184** | **0.223** | **0.180** | 1744 | 0.343 |
| selective(32) + heuristic | 0.184 | 0.223 | 0.181 | 1732 | 0.343 |
| full + attention (BCE) | 0.168 | 0.184 | 0.157 | 2119 | 0.336 |
| selective(32) + attention (BCE) | 0.125 | 0.104 | 0.108 | 3015 | 0.268 |
| full + attention (rank) | 0.160 | 0.168 | 0.147 | 2312 | 0.336 |
| selective(32) + attention (rank) | 0.124 | 0.102 | 0.107 | 3083 | 0.263 |

Findings (negative/neutral, preserved):
- The learned cross-attention matcher degrades identity metrics versus the
  heuristic on this fixed COCO-YOLO + BDD domain; BCE is better than ranking,
  consistent with the candidate-level audit.
- `max_features=32` never binds (≈18 detections/frame), so the "selective"
  heuristic arm is numerically identical to full. Actual on-demand savings must
  come from the V2 crop-budget scheduler, not this core cap.
- The selective attention arm is clearly worse, indicating the caps interact
  badly with the learned matcher.
Consequence: heuristic + BCE remain the controls; V2 evidence is required before
any learned matcher is promoted.

## 08:40 — V2 missing-appearance mining (real selective replay)

Full train replay (278,079 frames, 1h34m) under the ambiguity scheduler:
- 515,238 candidate edges seen; 40,000 retained by the registered reservoir
  (capacity cuts recorded: 475,238 edges / 459,438 components excluded).
- 1,383 sequences represented; labels 37,704 positive / 2,296 negative.
- **68.3 % of retained edges have no current appearance** (350,270 missing-query
  edges, 350,180 of them with valid history) — the missing-appearance regime is
  genuinely represented, not simulated by random masking.
- 31.7 % have a current query; mean valid history slots 0.44 / 6.
Artifact: `artifacts/v2/temporal-train.npz` + manifest (protocol
`drivesense-v2-missing-temporal-v1`).

## 08:57 — V2 missing-appearance temporal audit (held-out development)

38,400 development edges (26,286 missing current appearance, 68.5 %), identical graph.
Brier / NLL by slice:

| Variant | all Brier | missing+history Brier | current+history Brier | missing+no-history Brier |
|---|---|---|---|---|
| legacy mask (selective dist.) | 0.0763 | 0.0284 | 0.1796 | **0.2828** |
| independent mask | 0.0688 | 0.0206 | 0.1693 | 0.3432 |
| + local relations | 0.0635 | 0.0259 | **0.1385** | 0.3495 |
| + visibility window | **0.0617** | **0.0171** | 0.1556 | **0.2072** |

- The window variant is best overall and best when history exists but the current
  query is missing — the core V2 regime — and it also recovers most of the
  no-history regression that the independent mask introduces.
- Local relations help when a current query exists (best current+history) but
  slightly hurt missing+history versus plain mask.
- Legacy mask remains best on current-without-history / missing-without-history
  in the mask family; the window head recovers those slices much better.
- Visibility-window head (trained only in temporal-window): Brier 0.149, ECE 0.014.
These are calibrated-probability results on the same held-out graph, not yet
tracking identity gains; the V2 development runs decide deployment.

## 09:40 — V2 temporal deployment comparison (100 dev sequences) + value mining

| Variant | HOTA_H | AssA | IDF1 | IDSW | HOTA_V |
|---|---|---|---|---|---|
| temporal-selective-distribution (legacy) | 0.165 | 0.180 | 0.153 | 1986 | 0.319 |
| temporal-mask (independent) | 0.146 | 0.140 | 0.130 | 2449 | 0.328 |
| temporal-relations | 0.150 | 0.148 | 0.134 | 2352 | 0.333 |
| **temporal-window** | **0.166** | **0.181** | **0.155** | **1971** | 0.328 |

The window variant is best among the V2 temporal models and essentially matches
the legacy selective-distribution reference, while the plain independent mask is
the worst — consistent with the calibration audit where the mask hurt
no-history slices and the window head recovered them. All learned temporal
matchers remain below the heuristic control (0.184 HOTA / 0.223 AssA), so the
deployment decision remains heuristic + V2 scheduling; this is a negative
result for the learned matcher, not tuned away.

Value mining (single-frame, 24 registered sequences): 4,754 frames, 13,202
interventions, 77 benefited / 9 harmed / 13,116 unchanged; artifact
`artifacts/v2/value-train.jsonl` (22.5 min after the fixed full-source stream).
Motion development mining (100 sequences) also completed; motion audit and
4-case motion comparison are running.

## 09:41 — probabilistic motion audit (held-out development, one step, image plane)

38,916 retained targets (113,232 censored). Calibrated residual vs Kalman:

| Slice | Method | center err px | box-scaled NLL | 90 % ellipse coverage |
|---|---|---|---|---|
| all | calibrated residual | 50.6 | 0.618 | **0.899** |
| all | Kalman | 53.6 | 9.426 | 0.643 |
| age ≤ 0.25 s | residual | 15.1 | -0.718 | 0.961 |
| age ≤ 0.25 s | Kalman | 17.7 | 1.406 | 0.803 |
| age > 0.60 s | residual | 178.4 | 4.851 | 0.739 |
| age > 0.60 s | Kalman | 182.3 | 31.790 | 0.207 |
| occlusion proxy ≥ .5 | residual | 102.8 | 2.336 | 0.817 |
| occlusion proxy ≥ .5 | Kalman | 107.7 | 20.689 | 0.367 |

The calibrated distribution largely fixes the Kalman under-coverage (overall 90 %
coverage 0.899 vs nominal) while point error is only slightly better. The 95 %
ellipse remains slightly under-covered (0.921), and aged targets are still hard;
both are reported as limitations. One-step only — no multi-step trajectory claim.

## 10:08 — road-wait cached comparison: registered workload negative

Registered paired workload (`max_features=4`, budget 60:60, vru_reserve=1,
bounded-wait cap 3): the static case completed, but the aged case failed the
matrix expectation `v2_wait_priority_applied=True` — **the waiting-aware
ordering never changed the actual dispatch**. Static runtime shows the crop cap
binding (3,549 frames limited by tracker_crop_cap, 9,663 crops skipped), so
contention existed; the wait rule still did not fire.

Per protocol this is retained as a negative result: no wait-identity
intervention or casebook can claim an effect from inputs that never changed.
A separate exploratory budget-stress diagnostic (`max_features=2`, 40 ms) was
registered afterwards, clearly labelled post-hoc and kept apart from the primary
endpoint.

## 10:10 — probabilistic motion deployment comparison (100 dev sequences)

| Case | HOTA_H | AssA | IDF1 | IDSW | HOTA_V |
|---|---|---|---|---|---|
| motion-kf-shadow | 0.184 | 0.223 | 0.180 | 1744 | 0.343 |
| motion-learned-shadow | 0.184 | 0.223 | 0.180 | 1744 | 0.343 |
| motion-soft | 0.185 | 0.224 | 0.181 | 1746 | 0.343 |
| **motion-recovery** | **0.189** | **0.236** | **0.187** | **1684** | 0.344 |

Shadow arms are identical to the heuristic control by construction; soft evidence
alone changes almost nothing; verified bounded recovery gives a small but
consistent identity gain (HOTA +0.005, AssA +0.013, IDF1 +0.007, 60 fewer ID
switches). This is the first mechanism with a positive tracking effect. All
conclusions remain image-plane, one-step motion.

## 10:26 — road-wait mechanism: robust negative, branch stopped

The exploratory stress workload (max_features=2, 40 ms) satisfied the wait
priority flag, but the independent paired audit shows the two arms encoded the
same number of crops (814 vs 814; coverage 0.166 per GT object-frame) and the
same first-crop outcomes; only trivial reordering in skip-run bins differs.
The registered workload did not even apply the rule. A same-state identity
intervention therefore has no eligible changed input, so the intervention,
sequence-effect and casebook tasks are marked `SKIPPED_WITH_REASON` rather than
run against an inert mechanism. The synthetic walkthroughs remain implementation
evidence only.

## 10:29 — counterfactual value audit (held-out development)

Mining: 6,532 interventions on 2,424 frames from 12 registered dev sequences
(4 per supported frame), 34 benefited / 1 harmed / 6,497 unchanged; 6,426
complete two-frame rollouts.

| Model (complete rollouts, 6,426 rows) | MAE | RMSE | signed err | harmful if positive | missed positive |
|---|---|---|---|---|---|
| immediate | 0.0124 | 0.0975 | -0.0025 | 4 | 2 |
| rollout (future weight 1) | 0.0134 | 0.0973 | -0.0017 | 4 | 1 |
| zero baseline | 0.0076 | 0.0989 | -0.0051 | 0 | 45 |

The cross-frame rollout objective does **not** improve held-out value prediction;
both models over-predict positive scores on a sparse-positive label and have
higher MAE than the zero baseline, though they recover 43/45 true gains versus 0.
Single-increment choice regret is ~7e-5 over ~958 contexts with a choice. This is
a negative result for future-aware value learning; the deployed scheduling gain
(35 % fewer crops at unchanged HOTA) is a resource outcome, not evidence of
better long-horizon value prediction.

## 10:38 — crop scheduling / search comparison (100 dev sequences, cache replay)

| Case | appearance coverage | encoded crops | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| crops-full | 1.000 | 63,515 | 0.184 | 0.223 | 0.180 | 1744 |
| crops-random | 0.987 | 62,693 | 0.185 | 0.225 | 0.181 | 1741 |
| crops-value (greedy) | 0.646 | 41,014 | 0.184 | 0.223 | 0.180 | 1750 |
| crops-value-beam | 0.646 | 41,044 | 0.184 | 0.223 | 0.180 | 1750 |
| crops-value-factorized | 0.646 | 41,059 | 0.184 | 0.223 | 0.180 | 1750 |

Value scheduling cuts appearance work by **35.4 %** with no HOTA/AssA/IDF1
change and a 6-switch IDSW increase (1744→1750). The equal-budget random control
barely reduces work under this generous 60 ms budget. Beam and groupwise exact
search produce essentially the same dispatch as greedy on this workload, so no
search-order benefit is claimed; the gain comes from crop selection, not search.
These are cached-replay quality/resource results; real deadline behaviour is
measured only by the paced runs.

## 10:43 — greedy wait contrast: waiting is structurally inert here

Even with the order-sensitive greedy optimizer (same 60 ms budget, max_features=4,
one reserved VRU slot), the aged arm again reported
`v2_wait_priority_applied=False`, while the static arm ran normally (coverage
0.560, 35,599 crops, HOTA 0.184). Combined with the factorized audit (identical
encoded sets 814 vs 814), the conclusion is that the bounded-wait rule does not
alter real dispatch on this detector/scene workload under any registered solver.
The wait branch stays closed; the static arm is retained as a valid control.

## 12:59 — real paced reference (5 Hz, 200 ms deadline, 100 dev sequences, live detection)

| Arm | planned | timely | late | dropped | timeouts | sched→result mean / p95 / p99 (ms) | HOTA_H | IDSW |
|---|---|---|---|---|---|---|---|---|
| full | 20030 | 20028 | 2 | 0 | 2 | 41.3 / 63.7 / 73.5 | .184 | 1744 |
| selective | 20030 | 20030 | 0 | 0 | 0 | 34.8 / 54.0 / 64.1 | .184 | 1732 |

Both run at the native 5 Hz cadence with live YOLO detection and DINOv2 crops;
the deadline is comfortably met, so this dataset does not stress the 200 ms
budget for the reference system. Selective appearance reduces latency slightly
and removes the two late frames. Real paced quality is identical to the cached
matrix headline, as expected from deterministic replay.

## 14:09 — final-system paced run (5 Hz, 200 ms, heuristic + V2 value scheduling)

| planned | timely | late | dropped | timeouts | coverage | encoded crops | HOTA_H | AssA | IDF1 | IDSW | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 20030 | 20029 | 1 | 0 | 1 | .646 | 41,020 | .184 | .223 | .180 | 1750 | 59.7 ms |

Compared with the paced reference selective arm (63,515 crops at full/selective
scheduling), the value scheduler removes **35 %** of appearance work while
holding HOTA/AssA/IDF1 exactly and adding 18 ID switches (1732→1750); it meets
the 200 ms deadline on 20,029/20,030 frames. This is the deployed single-vehicle
configuration for the final seal.

## 15:20 — 150 ms stress deadline (same final-system config)

planned 20030, timely 20029, late 1, dropped 0, timeouts 1; coverage .646,
41,020 crops (same dispatch), HOTA_H .184 / AssA .223 / IDSW 1750; scheduled→result
mean 38.5 ms, p95 60.3, p99 69.9. The 150 ms deadline is also met on all but one
frame, i.e. the system is not near its budget limit on this dataset.

## 16:32 — sealed final evaluation (100 held-out final sequences, 19,943 frames)

Seal `ec6ed8bf...` created 14:10 before any final-split metric.

| Case | HOTA_H | AssA | IDF1 | IDSW | HOTA_V | coverage | encoded |
|---|---|---|---|---|---|---|---|
| crops-value (cached) | .177 | .202 | .174 | 2594 | .341 | .606 | 39,610 |
| paced-v2-200 (live) | .177 | .202 | .174 | 2594 | .341 | .606 | 39,609 |

Paced final: 19,942 timely / 1 late / 0 dropped of 19,943; scheduled→result
mean 38.1 ms, p95 62.0, p99 71.4. The final system reproduces cached quality
exactly and meets the 200 ms deadline on the held-out split.

## 18:58 — paired road service on the sealed final system (dev)

1,137 annotated pedestrian occlusion-reappearance episodes, paced tracks:

| horizon | audited detection verified (ref / final) | same-ID recovery verified | delay mean ref / final |
|---|---|---|---|
| 100 ms | .7414 / .7414 | .2867 / .2867 | 60.3 / 57.8 ms |
| 200 ms | .7414 / .7414 | .2867 / .2867 | 86.2 / 83.7 |
| 400 ms | .7889 / .7889 | .2955 / .2955 | 118.2 / 115.5 |
| 1000 ms | .8206 / .8206 | .2990 / .2990 | 174.0 / 171.2 |

The final scheduler preserves every verified road-service fraction while using
35 % fewer appearance crops; only small favourable delay shifts and symmetric
possible win/loss counts appear. Failure attribution at 400 ms is saved
(`artifacts/road/service-failure-400ms.json`, 5,379 episode starts) for the
report.

## 19:10 — road semantics (held-out development keyframes, real)

100 dev keyframes, frozen DINOv2 224 patch features, linear 3-class head fit on
300 registered train videos (backbone pretrained on LVD-142M; audited disjoint
source scope):
pixel accuracy .903; all-class mean IoU .570; drivable IoU .724; region IoU
direct .910 / drivable .957 / alternative .539 / background .262; boundary F1
at 3 px .110/.092/.062; top-label ECE .0517; drivable-probability ECE .0213;
selective confidence ≥.9 → coverage .865, risk .042.
Boundaries are weak; the layer is usable as soft context with abstention, not a
hard road mask. Keyframe metadata gave no time-of-day/weather strata.

## 19:12 — road semantics policy alignment

The drivable head was initially fitted on a 300-video subset policy, which made
the head's role digest incompatible with the official sequence policy required
for context export. The index/patches/audit/context now all use the official
sequence-policy; the audited source scope lists all 1,400 train videos (backbone
pretraining still LVD-142M, no BDD videos). Semantics artifacts are being
regenerated; the 300-video run remains in the recovery history, not in results.

## 19:25 — delivery media and road-head selection

Three real development sequences rendered as side-by-side baseline (full crops,
heuristic) vs final system (value scheduling) videos:
`artifacts/final_delivery/videos/{normal,dense,occlusion}/comparison.mp4`.
Sequences: b1d0091f… (14 max visible), b1e9ee0e… (46 max visible),
b24071b8… (74 annotated pedestrian occlusion reappearances).

Road head development selection (held-out dev keyframes, both recorded):
4 epochs → pixel acc .844, drivable IoU .606, top ECE .100, drivable Brier .0985;
12 epochs → pixel acc .848, drivable IoU .618, top ECE .097, drivable Brier .0938.
The 12-epoch head is selected on development; the 4-epoch variant remains in
artifacts as the non-selected record.

## 19:34 — road semantics final (selected head) and context sidecar

Selected 12-epoch linear head (development criteria; 4-epoch version retained):
pixel acc .848, all-class IoU .492, drivable IoU .618, direct-region IoU .901,
drivable-region IoU .872, boundary F1 .114/.077/.047, top-label ECE .097,
drivable ECE .109; confidence ≥.9 coverage .834 with risk .077. The development
road-context sidecar was exported for all 20,030 dev frames (8.4 MB JSON plus
per-frame arrays) with provenance bound to the 1,400-video audited scope.

## 20:44 — seed-37 value-scheduling stability (same cache/config)

| Case | coverage | encoded | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| crops-full | 1.000 | 63,515 | .184 | .223 | .180 | 1744 |
| crops-random | .987 | 62,688 | .185 | .225 | .181 | 1741 |
| crops-value seed 37 | .694 | 44,048 | .184 | .223 | .180 | 1747 |

Seed 37 saves 30.6 % of appearance crops (seed 19: 35.4 %) with identical
HOTA/AssA/IDF1. The direction is stable; the magnitude varies by ~5 points.
Seed 73 is running as the third registered stability seed.

## 21:55 — seed-73 stability completes the three-seed set

| Seed | value coverage | encoded | saving vs full | HOTA_H | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|---|
| 19 | .646 | 41,014 | 35.4 % | .184 | .223 | .180 | 1750 |
| 37 | .694 | 44,048 | 30.6 % | .184 | .223 | .180 | 1747 |
| 73 | .651 | 41,323 | 34.9 % | .184 | .223 | .180 | 1748 |

All three registered seeds preserve HOTA/AssA/IDF1 exactly and save ~31–35 % of
appearance crops; the direction is stable, magnitude varies about five points.
