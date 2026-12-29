# When a vanishing stopped queue is still moving

A stopped-vehicle count can reach zero during discharge. Cutting green immediately can interrupt vehicles already moving toward the stop line. We tested a local binary presence signal on the existing SUMO junction. The [evaluation plan](PASSAGE_PROTOCOL.md) was frozen before running the 512 confirmation seeds per profile. The [exploration](PASSAGE_EXPLORATION.md) used different seeds.

## What changed

For the last 25 m on the green approach, a simulated sensor reports one bit indicating a moving vehicle. While it reports motion or the measured stopped count is positive, reset a quiet timer. After two quiet half-second samples, the controller may end green if the opposing stopped count is at least two. The independent 45 s maximum remains binding. This requires extra local sensing and assumes perfect local availability in the primary experiment.

## Six-minute arrivals, then complete clearance

[All six profiles and both approaches](PASSAGE_VALIDATION.md) use equal seed weights. SUMO trip loss includes delayed insertion. The paired differences below use unrounded per-seed means.

| High-demand arm | Mean loss (s) | Mean P95 (s) | Share over 60 s | Green ends |
|---|---:|---:|---:|---:|
| No extension | 39.29 | 67.20 | 15.57% | 19.08 |
| Two quiet seconds using stopped counts alone | 37.50 | 63.89 | 12.10% | 18.41 |
| Fixed 30 s | 30.85 | 62.20 | 8.58% | 10.00 |
| Presence plus one quiet second | 22.63 | 47.84 | 1.53% | 10.31 |

The primary change was −16.67 s per trip (pointwise paired 95% interval −17.00 to −16.34), with 512 of 512 seeds improving against no extension. Compared with 30 s fixed lights the mean change was −8.22 s (−8.57 to −7.88). This is one fixed baseline. No search for optimal timing was performed.

**Where it costs time.** Under light demand the mean increased by 0.09 s (0.06 to 0.13). With uneven arrivals, overall loss fell from 13.49 to 10.33 s, while the quieter east–west approach rose from 13.45 to 17.28 s. Under alternating platoons the mean improved, but only 241 of 512 seeds improved. A lower pooled average alone does not establish fair service or a typical win.

## Replay the first high-demand seed

At 58.5 s in seed 4000, the fused estimate and simulated stopped counts are both four north–south and zero east–west. East–west is green. One vehicle front is 0.631 m from the line at 13.89 m/s. On the next tick boundary the no-extension controller starts yellow. The presence controller holds green for 3.5 additional seconds. Later decisions also differ. The whole-run effect cannot be attributed to this one vehicle.

After running the [protocol commands](PASSAGE_PROTOCOL.md), regenerate evidence from the repository root.

```bash
for study in explore check stress outage
do
  python -m scripts.smart_transport.report_passage --study "runs/$study" --output "runs/${study}_report"
done
python -m scripts.smart_transport.replay_passage --study runs/check --output runs/passage_replay.json
python -m scripts.smart_transport.report_endurance --study runs/endurance --output runs/endurance_report
```

The replay checks the requested route digest, repeats both runs, verifies completed-trip metrics and compares pre-decision snapshots until the first switch difference. Frames sample at the start of each tick. They include distances and speeds within 80 m, measured and true stopped counts, current phase and the decision applied at the tick boundary.

## Limits

This is an optional SUMO study with a synthetic detector, a homogeneous fleet and no turning, pedestrians or downstream obstruction. There is no BDD100K-to-intersection calibration, roadside hardware test or safety validation. The earlier controllers and defaults remain available.
