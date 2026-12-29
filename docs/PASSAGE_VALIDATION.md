# Local passage actuation

SUMO 1.27.1 · 512 paired seeds per profile (4000–4511) · 462,611 scheduled trips per arm across conditions.

See the [protocol](PASSAGE_PROTOCOL.md) for assumptions, controls and commands. Each entry compares the 25 m / 1 s detector with the named reference. Negative changes favor passage actuation. Intervals are pointwise paired 95% bootstrap intervals over 4,000 seed resamples. Wins and ties compare with clear.

## Nominal sensing

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -6.70 [-7.13, -6.26] | -14.94 [-15.36, -14.52] | 494 | 0 |
| Light demand | +0.09 [+0.06, +0.13] | -4.05 [-4.22, -3.88] | 116 | 21 |
| Balanced demand | -1.73 [-1.92, -1.56] | -5.39 [-5.54, -5.23] | 422 | 0 |
| Uneven demand | -3.17 [-3.51, -2.85] | -37.56 [-38.83, -36.27] | 426 | 0 |
| Alternating platoons | -0.64 [-0.83, -0.47] | -3.92 [-4.09, -3.76] | 241 | 0 |
| Oversaturated demand | -16.67 [-17.00, -16.34] | -8.22 [-8.57, -7.88] | 512 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 18.51 | 40.58 | 17.77 | 19.07 | 21.65 | 1.23% | 18.02 |
| Demand swaps direction | debounce | 18.11 | 39.00 | 17.45 | 18.61 | 21.01 | 0.81% | 17.88 |
| Demand swaps direction | fixed | 26.75 | 60.75 | 27.77 | 25.08 | 31.20 | 6.73% | 10.00 |
| Demand swaps direction | passage | 11.81 | 27.10 | 12.15 | 11.53 | 12.73 | 0.00% | 13.85 |
| Light demand | clear | 9.04 | 23.97 | 9.42 | 8.83 | 9.99 | 0.00% | 13.03 |
| Light demand | debounce | 9.04 | 23.97 | 9.42 | 8.83 | 9.99 | 0.00% | 13.03 |
| Light demand | fixed | 13.18 | 35.55 | 13.80 | 12.55 | 14.70 | 0.00% | 10.00 |
| Light demand | passage | 9.14 | 24.27 | 9.60 | 8.85 | 10.16 | 0.00% | 12.82 |
| Balanced demand | clear | 13.15 | 27.58 | 13.29 | 12.87 | 14.52 | 0.03% | 20.06 |
| Balanced demand | debounce | 13.11 | 27.42 | 13.25 | 12.85 | 14.42 | 0.03% | 20.04 |
| Balanced demand | fixed | 16.80 | 37.65 | 17.24 | 16.23 | 18.20 | 0.01% | 10.00 |
| Balanced demand | passage | 11.42 | 25.11 | 11.77 | 11.14 | 12.33 | 0.00% | 16.11 |
| Uneven demand | clear | 13.49 | 29.61 | 13.54 | 13.45 | 15.74 | 0.10% | 13.91 |
| Uneven demand | debounce | 13.40 | 29.37 | 13.42 | 13.50 | 15.62 | 0.08% | 13.89 |
| Uneven demand | fixed | 47.89 | 95.39 | 53.76 | 11.81 | 53.76 | 32.57% | 10.00 |
| Uneven demand | passage | 10.33 | 23.25 | 9.18 | 17.28 | 17.28 | 0.00% | 12.51 |
| Alternating platoons | clear | 17.19 | 32.51 | 16.93 | 17.34 | 18.20 | 0.21% | 17.97 |
| Alternating platoons | debounce | 17.15 | 32.37 | 16.88 | 17.30 | 18.10 | 0.16% | 17.93 |
| Alternating platoons | fixed | 20.48 | 44.25 | 19.69 | 21.00 | 22.34 | 0.48% | 10.00 |
| Alternating platoons | passage | 16.56 | 25.11 | 16.48 | 16.63 | 17.06 | 0.01% | 16.54 |
| Oversaturated demand | clear | 39.29 | 67.20 | 39.44 | 38.90 | 41.30 | 15.57% | 19.08 |
| Oversaturated demand | debounce | 37.50 | 63.89 | 37.58 | 37.27 | 38.93 | 12.10% | 18.41 |
| Oversaturated demand | fixed | 30.85 | 62.20 | 30.34 | 30.52 | 36.42 | 8.58% | 10.00 |
| Oversaturated demand | passage | 22.63 | 47.84 | 23.03 | 22.23 | 24.79 | 1.53% | 10.31 |

| Demand | Δ vs queue-only debounce (s) | Δ P95 vs clear (s) |
|---|---:|---:|
| Demand swaps direction | -6.30 [-6.70, -5.91] | -13.47 [-14.37, -12.58] |
| Light demand | +0.09 [+0.06, +0.13] | +0.31 [+0.14, +0.48] |
| Balanced demand | -1.69 [-1.87, -1.53] | -2.47 [-2.86, -2.10] |
| Uneven demand | -3.07 [-3.40, -2.76] | -6.36 [-7.00, -5.74] |
| Alternating platoons | -0.60 [-0.77, -0.44] | -7.40 [-8.02, -6.80] |
| Oversaturated demand | -14.87 [-15.15, -14.59] | -19.36 [-19.87, -18.84] |

Clear denotes fused bounded-exhaustive timing without extension. Fixed uses 30 s greens. Loss equals SUMO timeLoss plus departure delay and includes the full clearing period. These are simulated trips on a single generated junction.
