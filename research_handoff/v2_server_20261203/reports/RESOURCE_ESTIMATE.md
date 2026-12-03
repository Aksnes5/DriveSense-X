# DriveSense-X resource estimate (live document)

Updated: 2026-12-03 02:27 +0800

## Measured server facts

| Item | Value |
|---|---|
| GPU | RTX A6000 48 GB, driver 580.178.04 |
| CPU / RAM | 32 threads / 93 GiB |
| Data disk | 3.9 TB free at start; 38 GB raw MOT installed |
| Python env | 3.12.3, torch 2.8.0+cu128, transformers 5.1.0 |
| Full test suite | 552 passed, 0 skipped in 11.9 s |
| MOT mirror download | ~20–26 MB/s aggregate; 47 GB in ~45 min incl. one SSL-reset recovery |
| MOT val shard retry | 8 ranged segments, 4.33 GB in 2.5 min, MD5 verified |

## Dataset scale (verified)

| Role | Sequences | Native frames |
|---|---|---|
| train | 1400 | 278,079 |
| development | 100 | ~20,000 (half of val) |
| final | 100 | ~20,000 |
| val total | 200 | 39,973 |
| ReID train index | — | 2,735,140 boxes / 107,639 identities |
| ReID dev index | — | 220,558 boxes |

Split policy: seed 19, development fraction 0.5, disjoint roles, SHA recorded in `data/prepared/sequence-policy.json`.

## Real A6000 micro-benchmark (`manifests/speed-bench.json`)

600 native development frames, 3 contiguous sequences, fp32:

| Stage | Measurement |
|---|---|
| JPEG decode (cv2, 1280×720) | 1.89 ms mean / 2.23 ms p95 |
| YOLO11n@640 batch 1 | 7.18 ms (139 fps) |
| YOLO11n@640 batch 8 | 43.9 ms → 182 fps |
| DINOv2-B/14 224 batch 1 | 7.74 ms (129 crops/s) |
| DINOv2 batch 16 | 64.3 ms (249 crops/s) |
| Peak VRAM (detector+encoder) | 0.63 GB reserved |

## Stage estimates from measured throughput

| Stage | Basis | Estimate |
|---|---|---|
| Cache V2 val (40k frames) | 139–182 det/s + decode/write | 5–10 min |
| Cache V2 train (278k frames) | same | 35–60 min |
| Appearance projection, 10 epochs | 6,727 batches/epoch, 32 crops/batch, ~230 crops/s + decode | 3–5 h |
| D1 association mining (train) | 2.7M boxes, encoder + graph | 1–3 h |
| D1 BCE/rank training | small NPZ | 20–40 min |
| Temporal mining (train replay) | full 278k frames, selective crops | 2–5 h |
| Temporal training ×4 variants | small NPZ | ~1 h total |
| Motion mining (fit+cal) | row cap 100k | 30–60 min |
| Value mining (single-frame, train) | 4 interventions/frame | full train would be 40–80 h — must use a pre-registered stratified subset |
| Value mining (rollout=2) | two branches × future frames | 2–4× single-frame on the same subset |
| Dev run-experiments (priority cases) | 100 sequences, selective encoding | 30–60 min per case |
| Road-wait static/aged cached replay | dev, two branches | 1–2 h |
| Wait identity intervention | dev, shared-state replay | 1–2 h |
| Paced 5 Hz dev run | 20k frames @ 5 Hz = 67 min wall minimum | 1.1 h per arm, real-time |
| Road semantics (when drivable maps arrive) | frozen DINO features + linear head | 2–4 h |

These are engineering estimates; actual wall time is recorded per task in
`TASK_STATE.json` and will replace this table as stages complete.

## Schedule tiers

1. **Core (P0)**: caches, appearance, D1, V2 temporal, motion, single-frame
   value, real tracking baseline, first paced comparison. Estimated 1.5–2.5
   days wall clock on the A6000 with the pipeline above, excluding any model
   retraining caused by negative evidence.
2. **Full single-vehicle (P1)**: multi-frame value, search comparison, road
   reservation/wait, same-state intervention, annotation stratification,
   sequence statistics, casebooks, road service curves, semantics, paced
   budgets. Estimated 5–7 days total.
3. **Multi-seed research enhancement (P2)**: seeds 37/73 for the frozen core
   comparisons, multi-budget frontier, 150 ms stress. +2–3 days.

The one-week target is a scheduling goal, not a stop rule. If mining exceeds
these estimates, the first action is to inspect duplicate crop encoding, cache
reuse, state copying and CPU bottlenecks before reducing scientific scope.

## 07:20 correction — mining startup cost

A controlled diagnostic (all other jobs paused) showed that `mine-motion`/
`mine-value` replay **decodes and streams every frame of the source split**
even when `--sequence` selects a single sequence; the sequence filter is
applied after decode. One 202-frame sequence therefore takes ~12 min,
dominated by a fixed ~10 min full-split pass (278,079 train frames), not by
per-frame mining. The actual mining cost of the selected sequences is
amortised on top of this.

Consequences:
- The 10-minute streaming pass repeats for every separate mining invocation
  (temporal/motion/value). This is why those stages are few and registered up
  front rather than many small runs.
- Motion/value full-subset estimates: stream pass (~10 min) + selected-frame
  replay. The isolated replay rate could not be measured separately; it will
  be recorded from the first full run.

## Actual wall-clock (recorded from task state)

| Stage | Actual |
|---|---|
| MOT fetch + MD5 (after one SSL reset) | ~45 min |
| Unpack + verify + policy + ReID indexes | ~20 min |
| Cache V2 val / train | ~20 min / ~55 min (with appearance paused) |
| Appearance projection, 10 epochs | ~50 min pure training (2 h 50 m incl. deliberate pause) |
| D1 association mining (full train) | 1 h 43 m |
| V2 temporal mining (full train) | 1 h 34 m |
| Motion fit / calibration mining | 27 min / 19.5 min |
| Value mining single-frame / rollout=2 | 22.5 min / 47 min |
| Dev core quality (6 cases) | ~1 h |
| V2 temporal dev (4 cases) | ~55 min |
| V2 motion dev (4 cases) | ~20 min |
| V2 crops + search (5 cases) | ~55 min |
| Paced reference (2 arms) | 2 h 14 m |
| Final-system paced 200 ms / 150 ms | ~70 min each |
| Sealed final evaluation (cached + paced) | ~72 min |
| Road service audits + semantics pipeline | ~35 min |
| Demo videos (3 sequences, render) | ~6 min |

Engineering effort; end-to-end wall clock from first resource check to sealed
final results was about 20 hours, with most idle time spent on the mandated
real-time paced runs.
