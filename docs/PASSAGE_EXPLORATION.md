# Local passage actuation

SUMO 1.27.1 · 32 paired seeds per profile (3000–3031) · 29,035 scheduled trips per arm across conditions.

See the [protocol](PASSAGE_PROTOCOL.md) for assumptions, controls and commands. Each entry compares the 25 m / 1 s detector with the named reference. Negative changes favor passage actuation. Intervals are pointwise paired 95% bootstrap intervals over 4,000 seed resamples. Wins and ties compare with clear.

## Nominal sensing

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -5.51 [-7.43, -3.80] | -15.10 [-16.86, -13.39] | 31 | 0 |
| Light demand | +0.10 [-0.04, +0.23] | -4.57 [-5.30, -3.84] | 8 | 1 |
| Balanced demand | -1.87 [-2.68, -1.10] | -4.90 [-5.43, -4.36] | 23 | 0 |
| Uneven demand | -3.90 [-5.33, -2.52] | -39.78 [-44.24, -35.32] | 25 | 0 |
| Alternating platoons | -0.73 [-1.51, -0.10] | -3.34 [-3.82, -2.78] | 14 | 0 |
| Oversaturated demand | -16.65 [-18.27, -14.92] | -8.12 [-9.11, -7.18] | 32 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 17.02 | 35.64 | 17.63 | 16.30 | 19.07 | 0.62% | 17.91 |
| Demand swaps direction | debounce | 16.88 | 34.89 | 17.43 | 16.23 | 18.67 | 0.46% | 17.81 |
| Demand swaps direction | far | 11.30 | 27.13 | 11.29 | 11.36 | 12.48 | 0.00% | 13.12 |
| Demand swaps direction | fixed | 26.61 | 58.90 | 27.35 | 25.28 | 30.72 | 6.22% | 10.00 |
| Demand swaps direction | long_gap | 12.92 | 31.25 | 13.38 | 12.53 | 14.38 | 0.00% | 12.47 |
| Demand swaps direction | near | 11.58 | 25.05 | 11.69 | 11.52 | 12.38 | 0.00% | 14.59 |
| Demand swaps direction | passage | 11.51 | 26.51 | 11.50 | 11.54 | 12.46 | 0.00% | 13.94 |
| Light demand | clear | 8.79 | 25.07 | 9.09 | 8.58 | 9.60 | 0.00% | 13.06 |
| Light demand | debounce | 8.79 | 25.07 | 9.09 | 8.58 | 9.60 | 0.00% | 13.06 |
| Light demand | far | 8.50 | 24.06 | 8.80 | 8.27 | 9.25 | 0.00% | 12.19 |
| Light demand | fixed | 13.47 | 35.92 | 13.97 | 13.05 | 14.96 | 0.00% | 10.00 |
| Light demand | long_gap | 9.07 | 25.73 | 9.47 | 8.77 | 10.02 | 0.00% | 12.28 |
| Light demand | near | 8.76 | 25.18 | 9.07 | 8.54 | 9.54 | 0.00% | 12.72 |
| Light demand | passage | 8.90 | 25.41 | 9.16 | 8.73 | 9.80 | 0.00% | 12.66 |
| Balanced demand | clear | 13.61 | 28.13 | 14.23 | 12.87 | 15.03 | 0.06% | 20.19 |
| Balanced demand | debounce | 13.60 | 27.72 | 14.20 | 12.88 | 14.92 | 0.00% | 20.19 |
| Balanced demand | far | 11.32 | 26.67 | 11.49 | 11.18 | 12.23 | 0.00% | 14.84 |
| Balanced demand | fixed | 16.65 | 37.24 | 17.58 | 15.62 | 18.43 | 0.00% | 10.00 |
| Balanced demand | long_gap | 13.27 | 30.46 | 13.67 | 12.92 | 14.54 | 0.00% | 13.91 |
| Balanced demand | near | 11.39 | 24.21 | 11.47 | 11.33 | 11.90 | 0.00% | 17.09 |
| Balanced demand | passage | 11.75 | 25.63 | 11.97 | 11.51 | 12.32 | 0.00% | 16.22 |
| Uneven demand | clear | 14.22 | 30.70 | 14.49 | 13.27 | 16.51 | 0.25% | 13.88 |
| Uneven demand | debounce | 14.13 | 30.41 | 14.37 | 13.37 | 16.39 | 0.20% | 13.84 |
| Uneven demand | far | 9.98 | 23.78 | 8.89 | 16.83 | 16.83 | 0.00% | 11.62 |
| Uneven demand | fixed | 50.10 | 98.53 | 56.11 | 11.98 | 56.11 | 35.73% | 10.00 |
| Uneven demand | long_gap | 10.69 | 25.39 | 9.41 | 18.64 | 18.64 | 0.00% | 11.59 |
| Uneven demand | near | 10.17 | 22.76 | 9.13 | 16.81 | 16.81 | 0.00% | 12.31 |
| Uneven demand | passage | 10.32 | 23.62 | 9.20 | 17.41 | 17.41 | 0.00% | 12.00 |
| Alternating platoons | clear | 17.37 | 31.67 | 17.70 | 16.92 | 18.50 | 0.31% | 18.00 |
| Alternating platoons | debounce | 17.36 | 31.66 | 17.59 | 17.03 | 18.36 | 0.16% | 18.00 |
| Alternating platoons | far | 16.52 | 26.02 | 15.99 | 17.06 | 17.14 | 0.00% | 16.41 |
| Alternating platoons | fixed | 19.97 | 43.24 | 19.67 | 20.17 | 21.22 | 0.08% | 10.00 |
| Alternating platoons | long_gap | 18.16 | 31.19 | 17.73 | 18.60 | 19.05 | 0.00% | 15.53 |
| Alternating platoons | near | 16.78 | 24.60 | 16.54 | 17.00 | 17.17 | 0.00% | 16.59 |
| Alternating platoons | passage | 16.64 | 25.59 | 16.52 | 16.71 | 17.21 | 0.00% | 16.47 |
| Oversaturated demand | clear | 40.15 | 68.78 | 40.56 | 39.49 | 42.10 | 17.36% | 18.69 |
| Oversaturated demand | debounce | 38.81 | 66.08 | 39.24 | 38.20 | 40.47 | 14.36% | 18.12 |
| Oversaturated demand | far | 23.55 | 49.59 | 24.27 | 22.87 | 25.90 | 1.78% | 9.50 |
| Oversaturated demand | fixed | 31.62 | 63.00 | 31.52 | 30.99 | 36.99 | 8.63% | 10.00 |
| Oversaturated demand | long_gap | 25.80 | 53.11 | 26.76 | 24.79 | 28.83 | 2.62% | 8.91 |
| Oversaturated demand | near | 22.86 | 48.13 | 22.89 | 22.86 | 24.92 | 1.98% | 11.03 |
| Oversaturated demand | passage | 23.50 | 49.24 | 23.62 | 23.38 | 25.82 | 1.61% | 10.34 |

| Demand | Δ vs queue-only debounce (s) | Δ P95 vs clear (s) |
|---|---:|---:|
| Demand swaps direction | -5.37 [-7.18, -3.76] | -9.13 [-12.56, -6.01] |
| Light demand | +0.10 [-0.04, +0.23] | +0.34 [-0.47, +1.08] |
| Balanced demand | -1.85 [-2.68, -1.08] | -2.50 [-4.20, -0.91] |
| Uneven demand | -3.81 [-5.19, -2.47] | -7.09 [-9.94, -4.52] |
| Alternating platoons | -0.72 [-1.48, -0.10] | -6.07 [-8.27, -3.80] |
| Oversaturated demand | -15.31 [-16.81, -13.72] | -19.54 [-21.53, -17.52] |

Clear denotes fused bounded-exhaustive timing without extension. Fixed uses 30 s greens. Loss equals SUMO timeLoss plus departure delay and includes the full clearing period. These are simulated trips on a single generated junction.
