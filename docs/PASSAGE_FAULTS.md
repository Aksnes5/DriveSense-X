# Local passage actuation

SUMO 1.27.1 · 256 paired seeds per profile (5000–5255) · 923,004 scheduled trips per arm across conditions.

See the [protocol](PASSAGE_PROTOCOL.md) for assumptions, controls and commands. Each entry compares the 25 m / 1 s detector with the named reference. Negative changes favor passage actuation. Intervals are pointwise paired 95% bootstrap intervals over 4,000 seed resamples. Wins and ties compare with clear.

## Nominal sensing

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -6.12 [-6.74, -5.54] | -14.46 [-15.07, -13.88] | 243 | 0 |
| Light demand | +0.05 [-0.01, +0.11] | -4.11 [-4.35, -3.86] | 58 | 13 |
| Balanced demand | -1.90 [-2.18, -1.63] | -5.39 [-5.61, -5.16] | 215 | 0 |
| Uneven demand | -3.20 [-3.72, -2.71] | -37.15 [-38.92, -35.37] | 207 | 0 |
| Alternating platoons | -0.79 [-1.08, -0.53] | -3.75 [-3.98, -3.51] | 124 | 0 |
| Oversaturated demand | -16.13 [-16.62, -15.61] | -8.17 [-8.68, -7.69] | 256 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 17.93 | 39.37 | 16.86 | 18.76 | 20.90 | 0.90% | 17.95 |
| Demand swaps direction | fixed | 26.28 | 60.38 | 27.00 | 24.84 | 30.80 | 6.53% | 10.00 |
| Demand swaps direction | passage | 11.81 | 26.66 | 12.18 | 11.47 | 12.69 | 0.01% | 13.97 |
| Light demand | clear | 9.05 | 24.20 | 9.38 | 8.93 | 10.10 | 0.00% | 12.91 |
| Light demand | fixed | 13.21 | 35.65 | 13.90 | 12.44 | 14.76 | 0.00% | 10.00 |
| Light demand | passage | 9.10 | 24.38 | 9.50 | 8.94 | 10.24 | 0.00% | 12.68 |
| Balanced demand | clear | 13.38 | 28.46 | 13.57 | 13.05 | 14.84 | 0.03% | 19.92 |
| Balanced demand | fixed | 16.86 | 37.71 | 17.27 | 16.30 | 18.45 | 0.02% | 10.00 |
| Balanced demand | passage | 11.48 | 25.09 | 11.68 | 11.35 | 12.33 | 0.00% | 16.06 |
| Uneven demand | clear | 13.49 | 29.53 | 13.58 | 13.34 | 15.93 | 0.14% | 13.77 |
| Uneven demand | fixed | 47.44 | 96.47 | 53.14 | 11.85 | 53.14 | 31.50% | 10.00 |
| Uneven demand | passage | 10.29 | 23.18 | 9.13 | 17.46 | 17.47 | 0.00% | 12.33 |
| Alternating platoons | clear | 17.55 | 33.05 | 17.18 | 17.78 | 18.57 | 0.16% | 18.15 |
| Alternating platoons | fixed | 20.50 | 44.28 | 19.39 | 21.34 | 22.39 | 0.40% | 10.00 |
| Alternating platoons | passage | 16.75 | 25.13 | 16.66 | 16.84 | 17.26 | 0.00% | 16.57 |
| Oversaturated demand | clear | 38.67 | 67.27 | 38.81 | 38.18 | 40.85 | 15.39% | 19.22 |
| Oversaturated demand | fixed | 30.72 | 63.25 | 30.13 | 30.39 | 36.12 | 9.10% | 10.00 |
| Oversaturated demand | passage | 22.55 | 47.92 | 22.93 | 22.14 | 24.66 | 1.77% | 10.48 |

## 50% roadside object loss

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -6.19 [-6.83, -5.59] | -14.46 [-15.07, -13.88] | 241 | 0 |
| Light demand | +0.06 [+0.00, +0.13] | -4.10 [-4.34, -3.86] | 60 | 13 |
| Balanced demand | -1.90 [-2.17, -1.63] | -5.37 [-5.59, -5.14] | 213 | 0 |
| Uneven demand | -3.21 [-3.74, -2.72] | -37.15 [-38.92, -35.37] | 203 | 0 |
| Alternating platoons | -0.75 [-1.03, -0.49] | -3.73 [-3.97, -3.50] | 123 | 0 |
| Oversaturated demand | -16.32 [-16.83, -15.79] | -8.17 [-8.67, -7.69] | 256 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 18.00 | 39.54 | 16.94 | 18.81 | 21.02 | 0.96% | 17.97 |
| Demand swaps direction | fixed | 26.28 | 60.38 | 27.00 | 24.84 | 30.80 | 6.53% | 10.00 |
| Demand swaps direction | passage | 11.81 | 26.67 | 12.18 | 11.46 | 12.69 | 0.01% | 13.95 |
| Light demand | clear | 9.05 | 24.17 | 9.38 | 8.92 | 10.09 | 0.00% | 12.91 |
| Light demand | fixed | 13.21 | 35.65 | 13.90 | 12.44 | 14.76 | 0.00% | 10.00 |
| Light demand | passage | 9.11 | 24.40 | 9.51 | 8.94 | 10.26 | 0.00% | 12.68 |
| Balanced demand | clear | 13.39 | 28.53 | 13.60 | 13.05 | 14.87 | 0.04% | 19.92 |
| Balanced demand | fixed | 16.86 | 37.71 | 17.27 | 16.30 | 18.45 | 0.02% | 10.00 |
| Balanced demand | passage | 11.50 | 25.08 | 11.70 | 11.36 | 12.36 | 0.00% | 16.05 |
| Uneven demand | clear | 13.51 | 29.59 | 13.60 | 13.33 | 15.93 | 0.18% | 13.77 |
| Uneven demand | fixed | 47.44 | 96.47 | 53.14 | 11.85 | 53.14 | 31.50% | 10.00 |
| Uneven demand | passage | 10.30 | 23.20 | 9.14 | 17.48 | 17.49 | 0.00% | 12.32 |
| Alternating platoons | clear | 17.52 | 33.04 | 17.15 | 17.75 | 18.54 | 0.17% | 18.14 |
| Alternating platoons | fixed | 20.50 | 44.28 | 19.39 | 21.34 | 22.39 | 0.40% | 10.00 |
| Alternating platoons | passage | 16.77 | 25.14 | 16.67 | 16.85 | 17.27 | 0.00% | 16.57 |
| Oversaturated demand | clear | 38.87 | 67.61 | 39.03 | 38.34 | 41.16 | 15.72% | 19.26 |
| Oversaturated demand | fixed | 30.72 | 63.25 | 30.13 | 30.39 | 36.12 | 9.10% | 10.00 |
| Oversaturated demand | passage | 22.55 | 47.92 | 22.94 | 22.15 | 24.66 | 1.77% | 10.48 |

## 50% missed local presence samples

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -1.38 [-1.72, -1.05] | -9.72 [-10.26, -9.18] | 175 | 0 |
| Light demand | +0.02 [-0.03, +0.06] | -4.14 [-4.39, -3.89] | 40 | 37 |
| Balanced demand | -0.56 [-0.74, -0.38] | -4.04 [-4.31, -3.76] | 159 | 0 |
| Uneven demand | -0.55 [-0.80, -0.33] | -34.50 [-36.09, -32.87] | 145 | 4 |
| Alternating platoons | -0.56 [-0.76, -0.38] | -3.52 [-3.78, -3.25] | 138 | 5 |
| Oversaturated demand | -4.20 [-4.49, -3.92] | +3.75 [+3.24, +4.29] | 247 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 17.93 | 39.37 | 16.86 | 18.76 | 20.90 | 0.90% | 17.95 |
| Demand swaps direction | fixed | 26.28 | 60.38 | 27.00 | 24.84 | 30.80 | 6.53% | 10.00 |
| Demand swaps direction | passage | 16.55 | 35.79 | 15.94 | 16.96 | 19.20 | 0.41% | 17.00 |
| Light demand | clear | 9.05 | 24.20 | 9.38 | 8.93 | 10.10 | 0.00% | 12.91 |
| Light demand | fixed | 13.21 | 35.65 | 13.90 | 12.44 | 14.76 | 0.00% | 10.00 |
| Light demand | passage | 9.07 | 24.32 | 9.42 | 8.93 | 10.15 | 0.00% | 12.82 |
| Balanced demand | clear | 13.38 | 28.46 | 13.57 | 13.05 | 14.84 | 0.03% | 19.92 |
| Balanced demand | fixed | 16.86 | 37.71 | 17.27 | 16.30 | 18.45 | 0.02% | 10.00 |
| Balanced demand | passage | 12.82 | 27.26 | 13.04 | 12.53 | 14.09 | 0.03% | 18.73 |
| Uneven demand | clear | 13.49 | 29.53 | 13.58 | 13.34 | 15.93 | 0.14% | 13.77 |
| Uneven demand | fixed | 47.44 | 96.47 | 53.14 | 11.85 | 53.14 | 31.50% | 10.00 |
| Uneven demand | passage | 12.94 | 28.42 | 12.82 | 13.99 | 15.68 | 0.06% | 13.57 |
| Alternating platoons | clear | 17.55 | 33.05 | 17.18 | 17.78 | 18.57 | 0.16% | 18.15 |
| Alternating platoons | fixed | 20.50 | 44.28 | 19.39 | 21.34 | 22.39 | 0.40% | 10.00 |
| Alternating platoons | passage | 16.98 | 30.01 | 16.77 | 17.09 | 17.87 | 0.11% | 17.34 |
| Oversaturated demand | clear | 38.67 | 67.27 | 38.81 | 38.18 | 40.85 | 15.39% | 19.22 |
| Oversaturated demand | fixed | 30.72 | 63.25 | 30.13 | 30.39 | 36.12 | 9.10% | 10.00 |
| Oversaturated demand | passage | 34.47 | 61.17 | 34.73 | 34.00 | 36.72 | 9.73% | 17.36 |

## Vehicle speed cap of 10 m/s

| Demand | Δ vs clear (s) | Δ vs fixed (s) | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -12.55 [-13.34, -11.77] | -21.45 [-22.17, -20.75] | 254 | 0 |
| Light demand | -0.26 [-0.34, -0.18] | -5.17 [-5.44, -4.91] | 144 | 6 |
| Balanced demand | -7.48 [-8.05, -6.95] | -6.80 [-7.10, -6.50] | 255 | 0 |
| Uneven demand | -6.98 [-7.77, -6.21] | -50.86 [-52.90, -48.77] | 244 | 0 |
| Alternating platoons | -4.53 [-5.23, -3.87] | -7.27 [-7.57, -6.98] | 208 | 0 |
| Oversaturated demand | -19.66 [-20.07, -19.26] | -11.23 [-11.81, -10.65] | 256 | 0 |

The table below reports mean trip loss, per-seed 95th percentile, directional means, mean of the slower direction in each run, share over 60 s and green endings in the first 360 s. Each seed has equal weight.

| Demand | Arm | Mean s | P95 s | NS s | EW s | Slower s | >60 s | Ends |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | clear | 25.97 | 55.41 | 24.14 | 27.43 | 29.95 | 6.15% | 17.89 |
| Demand swaps direction | fixed | 34.87 | 77.62 | 36.14 | 32.70 | 40.80 | 16.83% | 10.00 |
| Demand swaps direction | passage | 13.42 | 32.16 | 13.29 | 13.52 | 14.75 | 0.12% | 12.26 |
| Light demand | clear | 8.67 | 23.11 | 8.86 | 8.67 | 9.69 | 0.00% | 12.94 |
| Light demand | fixed | 13.58 | 35.65 | 12.77 | 14.32 | 15.16 | 0.00% | 10.00 |
| Light demand | passage | 8.41 | 22.97 | 8.64 | 8.38 | 9.43 | 0.00% | 12.32 |
| Balanced demand | clear | 19.56 | 40.02 | 19.55 | 19.22 | 21.93 | 0.52% | 20.20 |
| Balanced demand | fixed | 18.88 | 40.78 | 17.92 | 19.57 | 21.03 | 0.31% | 10.00 |
| Balanced demand | passage | 12.08 | 28.30 | 12.25 | 12.02 | 13.25 | 0.00% | 14.17 |
| Uneven demand | clear | 18.59 | 39.04 | 19.58 | 13.12 | 20.66 | 2.21% | 13.65 |
| Uneven demand | fixed | 62.47 | 133.23 | 70.49 | 12.67 | 70.49 | 45.38% | 10.00 |
| Uneven demand | passage | 11.61 | 27.16 | 10.41 | 18.94 | 18.96 | 0.01% | 11.40 |
| Alternating platoons | clear | 21.47 | 43.65 | 21.29 | 21.42 | 23.13 | 1.95% | 18.19 |
| Alternating platoons | fixed | 24.21 | 48.86 | 24.62 | 23.45 | 26.66 | 1.87% | 10.00 |
| Alternating platoons | passage | 16.94 | 28.71 | 16.83 | 17.05 | 17.81 | 0.03% | 15.15 |
| Oversaturated demand | clear | 53.36 | 91.95 | 53.42 | 53.21 | 55.03 | 38.64% | 16.27 |
| Oversaturated demand | fixed | 44.92 | 91.67 | 40.82 | 47.44 | 53.96 | 27.09% | 10.00 |
| Oversaturated demand | passage | 33.70 | 70.63 | 33.54 | 33.37 | 38.18 | 14.28% | 8.83 |

Clear denotes fused bounded-exhaustive timing without extension. Fixed uses 30 s greens. Loss equals SUMO timeLoss plus departure delay and includes the full clearing period. These are simulated trips on a single generated junction.
