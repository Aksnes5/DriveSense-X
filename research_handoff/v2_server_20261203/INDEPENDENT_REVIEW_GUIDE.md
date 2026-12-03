# Independent review guide

This file is an entry point, not a verdict. It lists the server's recorded facts,
the artifact that supports each fact, and the checks an independent reviewer
should perform before accepting any interpretation. Server-side observations are
marked **OBSERVED**; they are not the final scientific ruling.

Paths are relative to this handoff directory unless prefixed `server:`, in which
case the asset is on the server and listed in `LARGE_ASSET_MANIFEST.json`.

## 1. What primarily causes HOTA 0.177 on the final split?

**OBSERVED.** Final classes: see `final_seal/crops-value.mot.json` (HUMAN HOTA
.1766, AssA .202, DetA ~.15; VEHICLE .341). Failure attribution at 400 ms:
`diagnostics/road_failure_summary.json` — first-visible detector misses 706 vs
association failures 638 on 3,881 starts; small objects verify at 14.5 %.

**Evidence.** `final_seal/*`, `diagnostics/road_failure_summary.json`,
`metrics/dev/*/*.mot.json` (per class), `diagnostics/speed-bench.json`,
`server:data/archives` + `engineering/bdd-extra-manifest.json` (detector data
available but unused).

**Checks.** Detector-only AP/recall on BDD DET was **not computed**; do not
infer the split. Recompute detection coverage from the cache for the final
sequences (`server:artifacts/cache/mot-val.cache.jsonl`), and separate detector
recall, tracker association and class-mapping losses.

## 2. Is there an evaluation implementation error?

**Evidence.** Each MOT JSON embeds `evaluator` (pinned TrackEval 1.0.dev1,
module path), `annotation_sha256` per sequence, `predictions_sha256`,
`frame_stride`, `method`. Protocol: HOTA/AssA/DetA/IDF1/MOTA/IDSW from the
official TrackEval BDD adapter.

**Checks.** Re-run `evaluate-mot` from the recorded predictions (server tracks)
and compare byte-for-byte metric JSONs; inspect the GT conversion and crowd/ignore
handling in `server:repo/drivesense/evaluation.py`; verify sequence names, frame
order and empty-frame emission.

## 3. Coordinates, frame numbers, class mapping or GT conversion?

**Evidence.** `configurations/sequence-policy.json`,
`engineering/TASK_STATE.json` (verify/unpack), `engineering/bdd-extra-manifest.json`,
`metrics/dev/*/*.mot.json` annotation hashes, `server:data/prepared/reid-*.jsonl`.

**Checks.** Rebuild the MOT label reader and compare frame ordinals, 5 Hz
timestamps, half-open boxes, crowd/ignore flags and identity namespaces against
the raw annotations; confirm `rider` is absent from the detector class space and
is not silently mapped to bicycle/motorcycle.

## 4. Does the fixed detector cap the system?

**Evidence.** Detector is YOLO11n COCO sha `0ebbc80d…`; no rider class; cached
empty-frame fraction ~0.2 % train / 2.3 % sampled val; failure summary shows
detector misses dominating first-visible failures.

**Checks.** Evaluate detection AP/recall on BDD DET (100k keyframes are on the
server); stratify by class/size; compare with a BDD-finetuned or RF-DETR
detector. No detector fine-tuning was performed in this round.

## 5. Why is Cross-Attention worse than the heuristic?

**Evidence.** `metrics/dev/core-quality-rank-r1/` and `core-quality-bce-r1/`;
`metrics/association/metrics-assoc-*.json`; training curves in
`training/association/*.train.jsonl`; D1 mining audit in
`training/association/train.manifest.json`.

**Checks.** Check training-seed convergence, gate/rejection rates, whether
attention receives the same candidate graph as the heuristic, and whether the
score scale is compatible with the fixed assignment thresholds.

## 6. Why does competition ranking not improve candidates?

**Evidence.** `metrics/association/metrics-assoc-bce.json` vs
`metrics-assoc-rank.json`: AP .99927/.99921, F1 .9744/.9709, row top-1
.8718/.8564. The negative set is only ~7 % of edges and AP is saturated.

**Checks.** Recompute on a less imbalanced candidate set or a harder negative
construction before concluding ranking is useless; the current evidence only
covers this graph.

## 7. Why does the independent mask hurt no-history slices?

**Evidence.** `diagnostics/temporal-audit.json` — missing_with_history Brier
.0284 legacy vs .0206 mask; missing_without_history .2828 vs .3432; deployment
HOTA .165 legacy vs .146 mask.

**Checks.** Inspect how missing query/history tensors are packed
(`server:repo/drivesense/v2/temporal.py`) and whether the no-history branch
receives a sensible geometric fallback. This may be a design defect, not an
inherent property of masking.

## 8. Does learned crop value have independent contribution?

**Evidence.** `diagnostics/value-rollout-audit.json` (immediate vs rollout vs
zero), `metrics/dev/v2-crops-r2/results.json`, `metrics/dev/seed37*`,
`metrics/dev/seed73*`, `diagnostics/raw-cost.json`,
`diagnostics/cost-profile.json`.

**Checks.** Compare value with same-budget random and heuristic selection on
identical frames; check whether the value coefficients mostly encode
"protected/ambiguous" heuristics that a simple rule reproduces; verify the
cost table is applied with the same batch/encoder as measured.

## 9. 35 % fewer crops with identical tracking metrics: mechanism or insensitivity?

**OBSERVED.** crops-full encoded 63,515 (coverage 1.000); crops-value 41,014
(coverage .646); HOTA/AssA/IDF1 identical to four displayed decimals, IDSW +6.
Runtime records `appearance_coverage` and `crop_candidates` for every case.

**Checks.** Inspect which crops were skipped and whether those tracks ever used
appearance; check feature-cache hits/misses, `encoded_crops` vs
`appearance_backbone_forwards`; compare full-resolution metric JSONs (not the
rounded report) and per-class/per-sequence deltas. If the skipped crops are
redundant by construction, the saving is real but not evidence of smarter
selection. The random control barely reduced work under the 60 ms budget, so the
comparison is not equally strong for all controls.

## 10. Why no extra gain from multi-frame counterfactual labels?

**Evidence.** `diagnostics/value-rollout-audit.json`: immediate MAE .0124 vs
rollout .0134 vs zero .0076 on 6,426 complete dev rollouts; 45 true gains, 4
losses. Mining denominators: 34 benefited / 1 harmed / 6,497 unchanged.

**Checks.** Label noise/censoring, horizon alignment, and whether the small
positive count supports any fit. Consider whether the value target itself is
mis-specified.

## 11. Why does waiting-aware scheduling never change dispatch?

**Evidence.** `negative_results/` (`wait-cached` results, `wait-stress` results,
`wait-greedy-r2` results, `crop-wait-stress.json`, `wait-state-stress.json`).
Registered workload: aged arm reported `v2_wait_priority_applied=False`; stress
workload applied the flag but paired crop audit encoded 814 vs 814; greedy
solver did not apply it either.

**Checks.** Trace the wait-eligibility conditions in
`server:repo/drivesense/v2/road_reserve.py` and the dispatch order; verify whether
the priority rule can ever change the selected set under a factorized optimizer,
and whether the greedy path exercises it. The correct conclusion may be "the
policy is inert under this configuration", not "waiting is useless in general".

## 12. Should probabilistic motion recovery be a main contribution?

**Evidence.** `diagnostics/motion-audit.json` (calibration vs Kalman),
`metrics/dev/v2-motion-r1/results.json` (recovery HOTA .189 vs .184).

**Checks.** Verify the gain is not from extra candidates violating the same
budget; inspect recovery gating, false revivals and added crops; check whether
the gain survives a matched-budget and a joint-value retraining. The **final
sealed system does not include motion recovery** (see config).

## 13. Does the final system retain all effective modules?

**OBSERVED.** Final config: heuristic association + V2 value scheduling, temporal
off, motion off, road feedback off. Motion recovery was positive on dev but was
not jointly retrained with the value model, so it was not sealed.

**Checks.** Decide whether the joint retraining is required before including
motion (the protocol says mechanisms that change state distribution require
re-mining/re-fitting).

## 14. Is there a strictly matched reference on the final split?

**No.** The final seal contains `crops-value` and `paced-v2-200` only. There is
no sealed reference arm measured in the same final-split execution. Final
numbers are absolute; **no final-split relative improvement is claimed**. Dev
comparisons have matched references.

## 15. Where should the next effort go?

Evidence to weigh: detector failures dominate first-visible events; learned
matchers underperform; value scheduling works; waiting is inert; motion is small
but positive. The reviewer should not accept the server's ordering without
checking §1, §4, §9 and §14 first.

## 16. What claims are supported today?

Supported: real-data pipeline; cache/contract reproducibility; value scheduler
reduces appearance work by ~31–35 % across three mining seeds with unchanged
displayed HOTA/AssA/IDF1; calibrated motion improves coverage and gives a small
identity gain; road service fractions are preserved in the dev paired runs;
drivable semantics is a weak soft context.

Not supported: final-split relative improvement; detector-level adequacy; general
superiority of learned association; wait-policy benefit; cross-frame value
benefit; boundary-quality road semantics; any metric/speed/safety claim from
image-plane motion.

## 17. What should be deleted, downgraded or redesigned?

Candidates for review (not decisions): competition ranking, independent mask as
a default, beam/factorized search as a claimed improvement, the wait-priority
module, cross-frame value target, rider handling. The server retained all
negative results so the reviewer can decide with full denominators.

## 18. Minimal next experiments

Evidence-based options, with the server's estimated costs:

1. Detector-only diagnosis on BDD DET (AP/recall by class/size) and a BDD
   fine-tuned or RF-DETR detector, then re-cache (~1–2 h GPU + mining re-runs).
2. A matched final-split reference sealed in the same run (paced or cached) to
   make the final relative comparison valid (~1–2 h real-time).
3. A joint retraining of value with motion recovery, then a matched-budget paced
   comparison (~2–4 h).
4. A wait-policy unit test / instrumented replay that proves whether the rule is
   reachable under a greedy or constrained set selection (CPU-only, fast).

## Evidence map (quick)

| Topic | Path |
|---|---|
| Final metrics and seal | `final_seal/` |
| All numeric results | `ALL_RESULTS.csv`, `ALL_RESULTS.json` |
| Task status and deps | `EXPERIMENT_INVENTORY.csv`, `engineering/TASK_*` |
| Progress / retries / fixes | `reports/PROGRESS.md`, `SOURCE_CHANGE_REPORT.md` |
| Temporal audit | `diagnostics/temporal-audit.json` |
| Motion audit | `diagnostics/motion-audit.json` |
| Value audit | `diagnostics/value-rollout-audit.json` |
| Association | `metrics/association/` |
| Road failure/service | `diagnostics/road_failure_summary.json`, `diagnostics/road/pedestrian-service-curve.json`, `reports/ROAD_SERVICE_CASEBOOK.md` |
| Wait negatives | `negative_results/` |
| Large server assets | `LARGE_ASSET_MANIFEST.json` |
