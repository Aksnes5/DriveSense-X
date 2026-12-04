# DriveSense-X V2.1 Phase 0B — compact research handoff (2026-12-04)

This tree is the public-safe, compact evidence bundle for the frozen Phase 0B run
on the A6000 server. It is committed on a research handoff branch based on
`3727cce57639c401a827cde60954463ea6835ee3`, never on `main`.

- Protocol: `drivesense-v2_1-phase0b-plan-v5` / DAG `drivesense-v2_1-phase0b-dag-v3`
- Data scope: BDD100K MOT **development** split only — 100 sequences, 20,030 frames
- Final split: **not run**
- Evaluator: TrackEval 1.0.dev1, pinned `12c8791b303e0a0b50f753af204249e622d0281a`
- E08 adjudication: `SCIENTIFIC_FAIL`
- Phase 1 decision: `OPTION_C_PARTIAL_SUPPORT`
- Gates: G1 PASS, G2 PASS, G3 FAIL, G4 INCONCLUSIVE, G5 INCONCLUSIVE, G6 INCONCLUSIVE

## Start here

| File | Purpose |
|---|---|
| `reports/DE_EXPORT.md` | Full A–G scientific export: 28 arms, G1 root cause, G2 calibration, G3 failure root cause, G4 appearance value, G5 motion, strongest arms |
| `exports/ARMS_28.csv` / `.json` | Machine-readable 28-arm matrix (HOTA/AssA/DetA/IDF1/IDSW/FP/FN/VEH/crops) |
| `exports/BEST_ARMS.json` / `PARETO_RESOURCE_QUALITY.json` | Best-arm and Pareto summaries |
| `audits/e08_scientific_adjudication.json` | Frozen gate adjudication, paired bootstrap statistics, road-event diagnostics, Pareto |
| `audits/e07_bdd_det_ap.json` | Official pycocotools BDD DET AP on the 100-frame dev subset |
| `e06_oracle/` | A/B/C1/C2 official TrackEval MOT JSONs and oracle summary |
| `metrics/arms/` | Per-arm results, runtime, config; MOT JSONs for key arms only |
| `watchdog/` | Final task state, E07/E08 receipts, original E07 failure diagnosis |
| `configs/` | Bound configs, frozen gate spec, execution plan, overrides |
| `HANDOFF_MANIFEST.json` / `checksums.sha256` | Integrity of every file here |

## E07 final status

`E07_0_prepare_det_dev_subset`, `E07A_det_raw_cache`, `E07B_det_standard_ap` are
all `SCIENTIFIC_PASS` (attempt 1 after the legacy `det_val.json` container was
normalized to `name/videoName/labels`; the original three
`INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE` receipts are preserved under
`watchdog/failure_diagnostics/`). E07 uses 100 development keyframes and official
pycocotools; overall AP50 = 0.1967, mAP50-95 = 0.1209, pedestrian AP50 = 0.4195,
car AP50 = 0.4894. This is **not** full BDD val and is not leaderboard-comparable.

Normalization record: `audits/det_val_format_normalization.json`
(old SHA `57d86fef…`, new SHA `0824aafe…`). Only the label container changed.

## What is deliberately not in Git

Model weights, BDD100K data, detection caches, mining NPZ/checkpoints, tracks
JSONL, per-frame event JSONL, videos and credentials stay on the server. See
`SERVER_ONLY_LARGE_ASSETS.json`. The full 47 MB bundle remains at
`server:runs/v2_1_phase0b/handoff_phase0b/`.

## Verification

```bash
git checkout <branch-from-handoff-message>
git rev-parse HEAD
cd research_handoff/v2_1_phase0b_20261204
sha256sum -c checksums.sha256
```

## Honesty notes (read before quoting numbers)

- All 28 arms are `cache_replay` offline diagnostics. The 5 Hz / 150 ms paced
  A6000 deadline service is explicitly deferred; no latency claim is made.
- `e02-no-appearance-iou` (zero crops) is the strongest causal online arm and the
  only Pareto point; every appearance-using arm is below it. This is an
  observation, not a proven causal mechanism.
- G4's frozen no-appearance reference is the weaker `e02-no-appearance-heuristic`;
  `appearance_has_value=true` does **not** hold against the strongest
  no-appearance arm.
- G4 is INCONCLUSIVE because an evaluated equal-count random control is missing;
  `fixed-count4-random` is forbidden by the gate as a substitute.
- G5A passes; G5B has no verified held-out conditional motion calibration, so G5
  overall is INCONCLUSIVE.
- G1 passes via path_b (oracle C1−A gap 0.1473), while path_a fails detector
  recall (0.4041 < 0.55). `DETECTOR_REMEDIATION_REQUIRED=false` reflects the
  frozen gate logic, not detector adequacy.
- E08 is advisory only; nothing here authorizes Phase 1 training, gate changes,
  a final rerun, or new algorithm development.
