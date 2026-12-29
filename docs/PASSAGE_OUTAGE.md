# Local passage actuation

SUMO 1.27.1 · 32 paired seeds per profile (6000–6031) · 29,065 scheduled trips per arm across conditions.

See the [protocol](PASSAGE_PROTOCOL.md) for assumptions, controls and commands. Each entry compares the 25 m / 1 s detector with the named reference. Negative changes favor passage actuation. Intervals are pointwise paired 95% bootstrap intervals over 4,000 seed resamples. Wins and ties compare with clear.

## Complete local detector outage

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | +0.00 [+0.00, +0.00] | -8.21 [-9.50, -6.90] | 0 | 32 |
| Light demand | +0.00 [+0.00, +0.00] | -3.54 [-4.33, -2.80] | 0 | 32 |
| Balanced demand | +0.00 [+0.00, +0.00] | -3.40 [-4.19, -2.58] | 0 | 32 |
| Uneven demand | +0.00 [+0.00, +0.00] | -34.34 [-38.83, -30.07] | 0 | 32 |
| Alternating platoons | +0.00 [+0.00, +0.00] | -2.99 [-3.80, -2.21] | 0 | 32 |
| Oversaturated demand | +0.00 [+0.00, +0.00] | +7.70 [+5.98, +9.45] | 0 | 32 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 18.65 | 41.08 | 16.68 | 20.43 | 21.98 | 1.39% | 18.00 |
| Demand swaps direction | fixed | 26.87 | 61.55 | 26.54 | 26.72 | 31.51 | 6.38% | 10.00 |
| Demand swaps direction | passage | 18.65 | 41.08 | 16.68 | 20.43 | 21.98 | 1.39% | 18.00 |
| Light demand | clear | 9.04 | 24.67 | 9.27 | 8.82 | 9.76 | 0.00% | 12.78 |
| Light demand | fixed | 12.58 | 34.72 | 12.92 | 12.11 | 14.28 | 0.00% | 10.00 |
| Light demand | passage | 9.04 | 24.67 | 9.27 | 8.82 | 9.76 | 0.00% | 12.78 |
| Balanced demand | clear | 13.60 | 28.75 | 13.30 | 13.71 | 14.99 | 0.02% | 20.31 |
| Balanced demand | fixed | 17.00 | 37.40 | 17.19 | 16.69 | 18.34 | 0.00% | 10.00 |
| Balanced demand | passage | 13.60 | 28.75 | 13.30 | 13.71 | 14.99 | 0.02% | 20.31 |
| Uneven demand | clear | 13.61 | 29.58 | 13.60 | 13.67 | 16.11 | 0.51% | 13.62 |
| Uneven demand | fixed | 47.95 | 96.52 | 53.74 | 11.54 | 53.74 | 32.52% | 10.00 |
| Uneven demand | passage | 13.61 | 29.58 | 13.60 | 13.67 | 16.11 | 0.51% | 13.62 |
| Alternating platoons | clear | 17.45 | 34.69 | 17.47 | 17.28 | 18.70 | 0.28% | 18.16 |
| Alternating platoons | fixed | 20.43 | 44.58 | 20.10 | 20.54 | 22.18 | 0.88% | 10.00 |
| Alternating platoons | passage | 17.45 | 34.69 | 17.47 | 17.28 | 18.70 | 0.28% | 18.16 |
| Oversaturated demand | clear | 39.96 | 69.09 | 39.17 | 40.51 | 41.92 | 17.38% | 18.59 |
| Oversaturated demand | fixed | 32.26 | 66.26 | 30.77 | 32.76 | 38.41 | 10.51% | 10.00 |
| Oversaturated demand | passage | 39.96 | 69.09 | 39.17 | 40.51 | 41.92 | 17.38% | 18.59 |

Clear denotes fused bounded-exhaustive timing without extension. Fixed uses 30 s greens. Loss equals SUMO timeLoss plus departure delay and includes the full clearing period. These are simulated trips on a single generated junction.
