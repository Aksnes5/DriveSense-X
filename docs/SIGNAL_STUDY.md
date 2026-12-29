# Signal timing under limited visibility

Simulation · 6 profiles · 256 paired seeds per profile · 7 arms · 500 ms delay · 10% loss · 4 onboard slots

## What is being tested?

With a nonempty green approach, the legacy cost-aware rule ends green early only if the opposing count exceeds the current count by more than 4.2 vehicles. With integer counts that requires at least six opposing vehicles. A four-slot sensor cannot activate this branch. It can still switch at 45 seconds, or after 10 seconds when the current count is zero and at least two are waiting opposite.

The new bounded-exhaustive variant disables just that pressure trigger. The baseline using perfect counts capped at four and the new variant using full perfect counts produced identical phase traces in all 1,536 comparisons, including clearance of residual traffic. This equivalence applies to these thresholds and integer measurements. It does not equate noisy observations with perfect counts.

## Main comparison

Both arms use the same ID-free fusion pipeline. Each entry is the mean paired change (bounded-exhaustive minus cost-aware pressure) in seconds and its 95% bootstrap interval. Negative values indicate shorter waits. Wins count seeds with a lower mean delay.

| Demand | Mean delay | P95 delay | Wins |
|---|---:|---:|---:|
| Demand swaps direction | -2.619 [-2.992, -2.250] | -8.505 [-9.772, -7.274] | 222/256 |
| Light demand | -0.003 [-0.012, +0.002] | +0.002 [-0.005, +0.008] | 2/256 |
| Balanced demand | -3.332 [-3.805, -2.882] | -5.507 [-6.245, -4.783] | 221/256 |
| Uneven demand | +0.221 [+0.123, +0.316] | -0.168 [-0.663, +0.268] | 51/256 |
| Alternating platoons | -4.476 [-5.140, -3.862] | -11.407 [-12.657, -10.280] | 214/256 |
| Oversaturated demand | -29.751 [-30.918, -28.602] | -53.625 [-55.961, -51.266] | 256/256 |

## Reading the tables

Fixed uses 30-second greens and exact counts for diagnostics only. Ego uses noisy onboard counts. Exact uses true counts. Cap4 clips true counts at four. Fused uses delayed onboard/roadside fusion. All adaptive arms retain the same minimum and maximum green times. Names ending in _clear use bounded-exhaustive timing. Other adaptive arms include the 4.2-vehicle margin.

MAE counts vehicles per approach before discharge. Waits include every vehicle until service. P95 is computed within each run and averaged across seeds. NS and EW are directional mean waits. Slow side is the per-run maximum of the two directional means. Over 60 is the fraction waiting longer than a minute. Pressure ends and clearance seconds cover the 360-second demand window only.

## Demand swaps direction

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 46.64 | 100.98 | 31.87% | 53.78 |
| ego | 1.96 | 20.19 | 43.94 | 1.87% | 22.50 |
| exact | 0.00 | 22.57 | 52.60 | 4.79% | 23.82 |
| cap4 | 1.76 | 19.77 | 43.45 | 1.75% | 22.05 |
| exact_clear | 0.00 | 19.77 | 43.45 | 1.75% | 22.05 |
| fused | 0.33 | 22.99 | 53.12 | 5.01% | 24.22 |
| fused_clear | 0.30 | 20.37 | 44.61 | 1.93% | 22.77 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 47.42 | 44.82 | 0.00 | 40.00 | 23.78 |
| ego | 18.93 | 21.36 | 0.00 | 52.89 | 10.33 |
| exact | 22.63 | 22.55 | 5.73 | 57.50 | 12.69 |
| cap4 | 18.56 | 20.88 | 0.00 | 52.52 | 10.09 |
| exact_clear | 18.56 | 20.88 | 0.00 | 52.52 | 10.09 |
| fused | 22.91 | 23.11 | 5.81 | 56.21 | 13.03 |
| fused_clear | 18.93 | 21.71 | 0.00 | 51.20 | 10.61 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +2.794 [+2.400, +3.211] s
- Fused with bounded-exhaustive timing +0.175 [-0.025, +0.353] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 3.19 | 0.00 | 21.27 | +1.072 [+0.827, +1.338] |
| 4 | 1.96 | 0.00 | 20.19 | 0.000 [0.000, 0.000] |
| 5 | 1.60 | 0.00 | 20.19 | -0.006 [-0.016, 0.000] |
| 6 | 1.32 | 3.66 | 21.04 | +0.846 [+0.686, +1.012] |
| 8 | 0.89 | 4.88 | 22.12 | +1.929 [+1.696, +2.170] |
| 12 | 0.47 | 5.62 | 23.08 | +2.885 [+2.546, +3.238] |

## Light demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 15.03 | 36.90 | 0.00% | 16.64 |
| ego | 0.07 | 9.03 | 22.49 | 0.00% | 9.90 |
| exact | 0.00 | 8.94 | 22.34 | 0.00% | 9.82 |
| cap4 | 0.01 | 8.94 | 22.32 | 0.00% | 9.82 |
| exact_clear | 0.00 | 8.94 | 22.32 | 0.00% | 9.82 |
| fused | 0.05 | 9.04 | 22.62 | 0.00% | 9.93 |
| fused_clear | 0.05 | 9.03 | 22.63 | 0.00% | 9.92 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 14.32 | 15.60 | 0.00 | 40.00 | 2.49 |
| ego | 8.91 | 9.27 | 0.00 | 63.07 | 1.77 |
| exact | 8.80 | 9.21 | 0.01 | 63.01 | 1.77 |
| cap4 | 8.80 | 9.20 | 0.00 | 62.98 | 1.77 |
| exact_clear | 8.80 | 9.20 | 0.00 | 62.98 | 1.77 |
| fused | 8.95 | 9.26 | 0.02 | 62.67 | 1.80 |
| fused_clear | 8.94 | 9.26 | 0.00 | 62.67 | 1.80 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +0.009 [-0.035, +0.056] s
- Fused with bounded-exhaustive timing +0.006 [-0.039, +0.052] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 0.18 | 0.00 | 9.04 | +0.015 [+0.005, +0.027] |
| 4 | 0.07 | 0.00 | 9.03 | 0.000 [0.000, 0.000] |
| 5 | 0.06 | 0.00 | 9.03 | 0.000 [0.000, 0.000] |
| 6 | 0.06 | 0.01 | 9.03 | -0.001 [-0.003, +0.001] |
| 8 | 0.06 | 0.01 | 9.03 | +0.004 [0.000, +0.013] |
| 12 | 0.06 | 0.01 | 9.03 | +0.004 [0.000, +0.013] |

## Balanced demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 24.10 | 49.33 | 2.58% | 27.40 |
| ego | 1.01 | 15.95 | 34.03 | 0.15% | 17.13 |
| exact | 0.00 | 19.01 | 39.66 | 1.09% | 20.19 |
| cap4 | 0.80 | 15.27 | 33.22 | 0.11% | 16.43 |
| exact_clear | 0.00 | 15.27 | 33.22 | 0.11% | 16.43 |
| fused | 0.24 | 19.21 | 40.02 | 1.24% | 20.36 |
| fused_clear | 0.21 | 15.88 | 34.52 | 0.15% | 17.04 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 23.59 | 24.05 | 0.00 | 40.00 | 10.37 |
| ego | 15.95 | 16.05 | 0.00 | 64.81 | 7.24 |
| exact | 18.89 | 19.31 | 6.82 | 69.77 | 9.61 |
| cap4 | 15.24 | 15.39 | 0.00 | 64.13 | 6.96 |
| exact_clear | 15.24 | 15.39 | 0.00 | 64.13 | 6.96 |
| fused | 19.05 | 19.54 | 6.71 | 66.88 | 9.78 |
| fused_clear | 15.73 | 16.10 | 0.00 | 61.18 | 7.14 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +3.260 [+2.782, +3.745] s
- Fused with bounded-exhaustive timing -0.072 [-0.219, +0.071] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 1.96 | 0.00 | 16.34 | +0.387 [+0.268, +0.506] |
| 4 | 1.01 | 0.00 | 15.95 | 0.000 [0.000, 0.000] |
| 5 | 0.74 | 0.00 | 15.95 | 0.000 [0.000, 0.000] |
| 6 | 0.60 | 4.80 | 17.13 | +1.183 [+1.029, +1.333] |
| 8 | 0.42 | 6.42 | 18.88 | +2.932 [+2.629, +3.245] |
| 12 | 0.28 | 7.13 | 20.24 | +4.287 [+3.783, +4.809] |

## Uneven demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 91.14 | 191.81 | 60.19% | 103.37 |
| ego | 1.73 | 18.12 | 37.19 | 0.67% | 23.27 |
| exact | 0.00 | 17.84 | 37.67 | 0.94% | 25.05 |
| cap4 | 1.58 | 17.89 | 37.09 | 0.63% | 23.13 |
| exact_clear | 0.00 | 17.89 | 37.09 | 0.63% | 23.13 |
| fused | 0.26 | 17.92 | 37.89 | 0.97% | 25.38 |
| fused_clear | 0.27 | 18.14 | 37.72 | 0.69% | 23.55 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 103.37 | 14.60 | 0.00 | 40.00 | 46.60 |
| ego | 17.44 | 22.11 | 0.00 | 48.83 | 9.68 |
| exact | 16.65 | 24.60 | 0.85 | 49.04 | 9.50 |
| cap4 | 17.20 | 22.02 | 0.00 | 48.57 | 9.58 |
| exact_clear | 17.20 | 22.02 | 0.00 | 48.57 | 9.58 |
| fused | 16.69 | 24.96 | 1.36 | 48.66 | 9.62 |
| fused_clear | 17.43 | 22.39 | 0.00 | 48.06 | 9.79 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure -0.196 [-0.328, -0.064] s
- Fused with bounded-exhaustive timing +0.025 [-0.100, +0.144] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 2.66 | 0.00 | 18.99 | +0.875 [+0.637, +1.139] |
| 4 | 1.73 | 0.00 | 18.12 | 0.000 [0.000, 0.000] |
| 5 | 1.45 | 0.00 | 18.11 | -0.005 [-0.021, +0.005] |
| 6 | 1.18 | 0.68 | 18.09 | -0.030 [-0.100, +0.043] |
| 8 | 0.81 | 0.77 | 18.09 | -0.031 [-0.110, +0.050] |
| 12 | 0.44 | 0.78 | 18.09 | -0.022 [-0.105, +0.061] |

## Alternating platoons

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 28.85 | 58.62 | 5.72% | 32.80 |
| ego | 1.64 | 17.25 | 34.55 | 0.40% | 18.51 |
| exact | 0.00 | 21.14 | 44.98 | 2.07% | 21.87 |
| cap4 | 1.47 | 16.87 | 33.35 | 0.19% | 18.20 |
| exact_clear | 0.00 | 16.87 | 33.35 | 0.19% | 18.20 |
| fused | 0.34 | 22.33 | 47.59 | 2.74% | 23.12 |
| fused_clear | 0.29 | 17.85 | 36.18 | 0.30% | 19.29 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 26.73 | 30.26 | 0.00 | 40.00 | 11.82 |
| ego | 16.72 | 17.81 | 0.00 | 61.29 | 6.47 |
| exact | 20.87 | 21.48 | 8.70 | 67.76 | 10.17 |
| cap4 | 16.29 | 17.46 | 0.00 | 61.13 | 6.22 |
| exact_clear | 16.29 | 17.46 | 0.00 | 61.13 | 6.22 |
| fused | 22.10 | 22.64 | 9.14 | 67.73 | 11.20 |
| fused_clear | 17.29 | 18.42 | 0.00 | 59.35 | 6.75 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +5.078 [+4.480, +5.729] s
- Fused with bounded-exhaustive timing +0.601 [+0.453, +0.748] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 2.57 | 0.00 | 17.46 | +0.213 [+0.109, +0.316] |
| 4 | 1.64 | 0.00 | 17.25 | 0.000 [0.000, 0.000] |
| 5 | 1.29 | 0.00 | 17.25 | -0.003 [-0.010, 0.000] |
| 6 | 1.09 | 6.14 | 18.40 | +1.149 [+0.970, +1.348] |
| 8 | 0.78 | 7.69 | 20.02 | +2.770 [+2.424, +3.116] |
| 12 | 0.42 | 8.32 | 21.35 | +4.097 [+3.567, +4.659] |

## Oversaturated demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 66.79 | 132.27 | 50.18% | 77.25 |
| ego | 9.65 | 53.30 | 106.14 | 37.27% | 60.16 |
| exact | 0.00 | 74.59 | 139.51 | 56.59% | 78.60 |
| cap4 | 9.33 | 52.71 | 105.38 | 36.83% | 59.63 |
| exact_clear | 0.00 | 52.71 | 105.38 | 36.83% | 59.63 |
| fused | 1.47 | 83.19 | 160.21 | 58.98% | 87.46 |
| fused_clear | 1.07 | 53.44 | 106.59 | 37.79% | 60.44 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 64.46 | 67.49 | 0.00 | 40.00 | 53.63 |
| ego | 53.90 | 52.04 | 0.00 | 35.35 | 46.04 |
| exact | 74.62 | 75.16 | 13.66 | 60.93 | 61.42 |
| cap4 | 53.12 | 51.62 | 0.00 | 34.93 | 45.73 |
| exact_clear | 53.12 | 51.62 | 0.00 | 34.93 | 45.73 |
| fused | 83.18 | 83.83 | 15.34 | 66.89 | 66.99 |
| fused_clear | 53.89 | 52.24 | 0.00 | 34.37 | 46.20 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +29.887 [+28.732, +31.056] s
- Fused with bounded-exhaustive timing +0.136 [-0.036, +0.299] s

### Visibility sweep with original pressure rule

| Slots | MAE | Pressure ends | Mean s | Change vs 4 slots (s) |
|---:|---:|---:|---:|---:|
| 2 | 11.62 | 0.00 | 55.35 | +2.050 [+1.749, +2.382] |
| 4 | 9.65 | 0.00 | 53.30 | 0.000 [0.000, 0.000] |
| 5 | 8.90 | 0.00 | 53.28 | -0.027 [-0.069, 0.000] |
| 6 | 8.39 | 2.71 | 54.61 | +1.310 [+1.141, +1.482] |
| 8 | 7.44 | 4.02 | 57.26 | +3.955 [+3.631, +4.276] |
| 12 | 5.83 | 6.41 | 62.48 | +9.176 [+8.722, +9.627] |

## Scope and reproducibility

Each direction uses independent Poisson arrivals in half-second ticks. The tidal profile uses the existing intersection simulator. The light, balanced, uneven and overload profiles use NS/EW rates of 0.10/0.10, 0.21/0.21, 0.36/0.06 and 0.30/0.30 vehicles per second. Platoons use alternating ten-second bursts at 0.84 vehicles per second per direction in a 40-second cycle. Service during green is 0.55 vehicles per second. Each change includes three seconds of yellow and one second of all-red.

After demand ends the controller keeps running with no new arrivals until both approaches empty. The study rejects runs not cleared within 900 extra seconds. FIFO waiting time must equal the integral of the post-service queue on every approach. The earlier pilot stopped at demand cutoff, so its numerical values are not directly comparable.

Each scenario uses equal seed weights and 4,000 paired seed resamples. Intervals are pointwise percentile intervals, not simultaneous guarantees. No independent vehicle sampling or pooling across scenarios is used. Queue errors are measured on each arm's own evolving state. They are not fixed-scene detector scores.

The sensor model uses stationary queue slots, synchronized clocks, correct classes and independent per-object drops. Directional aggregate queues omit turns, lane changes, spillback and downstream capacity. Neither this study nor its phase-change rule evaluates pedestrian safety or real-world traffic lights. Results are simulations, not field measurements.

Every four-slot visibility replay was checked against its original phase digest, waits and sensor error before reporting.

Seeds 1000–1255. NumPy 2.3.5, SciPy 1.17.0.
