# DriveSense-X V2 — Final delivery

Delivered: 2026-12-03 (server time, Asia/Shanghai)
Frozen code `2aba0df…` + minimal fixes `9cfdaf7`, `454f8a4`; 554 server tests pass.

## Read first

| Document | Content |
|---|---|
| [DRIVESENSE_X_V2_FINAL_RESEARCH_REPORT.md](DRIVESENSE_X_V2_FINAL_RESEARCH_REPORT.md) | Full research report: data, methods, every real result, negatives and limits |
| [DRIVESENSE_X_V2_EXECUTIVE_SUMMARY.md](DRIVESENSE_X_V2_EXECUTIVE_SUMMARY.md) | 中文执行摘要（申请材料口径） |
| [ROAD_SERVICE_CASEBOOK.md](ROAD_SERVICE_CASEBOOK.md) | 真实有节拍道路服务案例簿（66 个逐事件案例，中文） |
| [engineering/ENVIRONMENT.md](engineering/ENVIRONMENT.md) | Hardware, software, data and model provenance |
| [engineering/PROGRESS.md](engineering/PROGRESS.md) | Chronological evidence log with every fix and negative result |
| [engineering/TASK_PLAN.json](engineering/TASK_PLAN.json) / [TASK_STATE.json](engineering/TASK_STATE.json) | Resumable task DAG and final state |
| [engineering/final-seal.json](engineering/final-seal.json) | Final seal created before any final-split metric |

## Headline real results (RTX A6000, real BDD100K)

- Fixed YOLO11n + trained DINOv2 projection; 1,400/100/100 train/dev/final split.
- Appearance retrieval dev: rank-1 .846, rank-5 .915, mAP .405.
- Value scheduling: appearance crops 63,515 → 41,014 (**−35.4 %**) with identical
  HUMAN HOTA/AssA/IDF1 (.184/.223/.180), IDSW 1744→1750 (cached dev).
- Real 5 Hz paced dev: final system 20,029/20,030 timely at 200 ms (p95 59.7 ms)
  and 20,029/20,030 at 150 ms; reference selective 20,030/20,030 at 200 ms.
- Sealed final split (100 held-out sequences, 19,943 frames): HOTA .177,
  AssA .202, IDF1 .174; paced final 19,942/19,943 timely, p95 62.0 ms.
- Road service: 1,137 pedestrian occlusion-reappearance episodes; verified
  detection fractions and same-ID recovery identical to the reference at
  100/200/400/1000 ms (400 ms: .7889 detection, .2955 same-ID).
- Motion recovery: HOTA .184→.189, AssA .223→.236, IDSW 1744→1684 on dev.
- Road drivable semantics: drivable IoU .872 (direct .901) on 100 dev
  keyframes; boundaries and calibration weak → soft context only.

## Preserved negative results

- Learned cross-attention matcher < heuristic (.168/.160 vs .184 HOTA).
- Competition ranking < BCE on held-out candidates (.856 vs .872 row top-1).
- Independent mask hurts no-history slices; only window matches legacy temporal.
- Cross-frame rollout value does not improve prediction (MAE .0134 vs .0076 zero).
- Beam/factorized search ≈ greedy on this workload.
- Bounded-wait road scheduling never changed actual crops (registered, stress,
  greedy); intervention/effect/casebook branch stopped as a valid negative.
- Detector domain gap: no rider class, small-object first-visible verification
  only 14.5 %.

## Charts and media

`charts/` contains training loss, HOTA/IDF1, temporal Brier, motion calibration,
resource-quality Pareto, paced latency, road service curve, road semantics and
sealed-final bars — all generated from recorded JSONs by
`ops/report/make_charts.py` / `make_extra_charts.py`.

`videos/{normal,dense,occlusion}/comparison.mp4` are real development sequences
(b1d0091f…, b1e9ee0e…, b24071b8…) rendered as baseline (full crops, heuristic)
versus the final value-scheduled system, 5 Hz, same detection weights.

## Not delivered / blocked

- DINOv3 (gated licence) and RF-DETR native weights → no alternate detector arm.
- Wait-identity intervention/casebook for the road-reservation rule: skipped
  because the mechanism never changed inputs; evidence retained.
- Sequence-effect bootstrap and leave-one-sequence-out for the wait rule: not
  applicable after the mechanism was shown inert.
- Multi-seed: seeds 37 and 73 reproduced the value-scheduler saving (30.6 % and 34.9 %
  vs 35.4 % at unchanged HOTA/AssA/IDF1); the primary result and seal use seed 19.

## Reproduce

Environment and data provenance are in `engineering/ENVIRONMENT.md`. Exact
commands per task are in `TASK_PLAN.json`; all state, retries, timings and
incidents are in `artifacts/server_execution/` (outside this bundle).
