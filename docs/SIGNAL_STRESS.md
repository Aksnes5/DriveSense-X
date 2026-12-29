# Signal timing under limited visibility

Simulation · 6 profiles · 256 paired seeds per profile · 7 arms · 500 ms delay · 50% loss · 4 onboard slots

## What is being tested?

With a nonempty green approach, the legacy cost-aware rule ends green early only if the opposing count exceeds the current count by more than 4.2 vehicles. With integer counts that requires at least six opposing vehicles. A four-slot sensor cannot activate this branch. It can still switch at 45 seconds, or after 10 seconds when the current count is zero and at least two are waiting opposite.

The new bounded-exhaustive variant disables just that pressure trigger. The baseline using perfect counts capped at four and the new variant using full perfect counts produced identical phase traces in all 1,536 comparisons, including clearance of residual traffic. This equivalence applies to these thresholds and integer measurements. It does not equate noisy observations with perfect counts.

## Main comparison

Both arms use the same ID-free fusion pipeline. Each entry is the mean paired change (bounded-exhaustive minus cost-aware pressure) in seconds and its 95% bootstrap interval. Negative values indicate shorter waits. Wins count seeds with a lower mean delay.

| Demand | Mean delay | P95 delay | Wins |
|---|---:|---:|---:|
| Demand swaps direction | -1.783 [-2.102, -1.486] | -5.942 [-6.995, -4.920] | 206/256 |
| Light demand | -0.003 [-0.011, +0.002] | 0.000 [-0.008, +0.007] | 1/256 |
| Balanced demand | -2.007 [-2.341, -1.688] | -3.138 [-3.740, -2.529] | 205/256 |
| Uneven demand | +0.149 [+0.059, +0.234] | -0.065 [-0.417, +0.250] | 51/256 |
| Alternating platoons | -3.836 [-4.441, -3.265] | -9.967 [-11.272, -8.791] | 203/256 |
| Oversaturated demand | -30.453 [-31.905, -29.054] | -57.682 [-60.383, -54.976] | 256/256 |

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
| fused | 1.09 | 21.93 | 49.93 | 4.27% | 23.22 |
| fused_clear | 1.02 | 20.14 | 43.99 | 1.86% | 22.45 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 47.42 | 44.82 | 0.00 | 40.00 | 23.78 |
| ego | 18.93 | 21.36 | 0.00 | 52.89 | 10.33 |
| exact | 22.63 | 22.55 | 5.73 | 57.50 | 12.69 |
| cap4 | 18.56 | 20.88 | 0.00 | 52.52 | 10.09 |
| exact_clear | 18.56 | 20.88 | 0.00 | 52.52 | 10.09 |
| fused | 21.56 | 22.32 | 4.38 | 55.27 | 12.07 |
| fused_clear | 18.78 | 21.40 | 0.00 | 51.96 | 10.35 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +1.734 [+1.405, +2.065] s
- Fused with bounded-exhaustive timing -0.049 [-0.221, +0.113] s

## Light demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 15.03 | 36.90 | 0.00% | 16.64 |
| ego | 0.07 | 9.03 | 22.49 | 0.00% | 9.90 |
| exact | 0.00 | 8.94 | 22.34 | 0.00% | 9.82 |
| cap4 | 0.01 | 8.94 | 22.32 | 0.00% | 9.82 |
| exact_clear | 0.00 | 8.94 | 22.32 | 0.00% | 9.82 |
| fused | 0.06 | 9.03 | 22.59 | 0.00% | 9.95 |
| fused_clear | 0.06 | 9.03 | 22.59 | 0.00% | 9.95 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 14.32 | 15.60 | 0.00 | 40.00 | 2.49 |
| ego | 8.91 | 9.27 | 0.00 | 63.07 | 1.77 |
| exact | 8.80 | 9.21 | 0.01 | 63.01 | 1.77 |
| cap4 | 8.80 | 9.20 | 0.00 | 62.98 | 1.77 |
| exact_clear | 8.80 | 9.20 | 0.00 | 62.98 | 1.77 |
| fused | 8.93 | 9.27 | 0.01 | 62.84 | 1.79 |
| fused_clear | 8.92 | 9.27 | 0.00 | 62.84 | 1.79 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +0.007 [-0.031, +0.047] s
- Fused with bounded-exhaustive timing +0.005 [-0.035, +0.045] s

## Balanced demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 24.10 | 49.33 | 2.58% | 27.40 |
| ego | 1.01 | 15.95 | 34.03 | 0.15% | 17.13 |
| exact | 0.00 | 19.01 | 39.66 | 1.09% | 20.19 |
| cap4 | 0.80 | 15.27 | 33.22 | 0.11% | 16.43 |
| exact_clear | 0.00 | 15.27 | 33.22 | 0.11% | 16.43 |
| fused | 0.65 | 17.84 | 37.51 | 0.81% | 18.93 |
| fused_clear | 0.55 | 15.83 | 34.37 | 0.15% | 17.01 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 23.59 | 24.05 | 0.00 | 40.00 | 10.37 |
| ego | 15.95 | 16.05 | 0.00 | 64.81 | 7.24 |
| exact | 18.89 | 19.31 | 6.82 | 69.77 | 9.61 |
| cap4 | 15.24 | 15.39 | 0.00 | 64.13 | 6.96 |
| exact_clear | 15.24 | 15.39 | 0.00 | 64.13 | 6.96 |
| fused | 17.69 | 18.14 | 5.05 | 65.96 | 8.64 |
| fused_clear | 15.73 | 16.01 | 0.00 | 62.79 | 7.14 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +1.890 [+1.553, +2.239] s
- Fused with bounded-exhaustive timing -0.117 [-0.232, -0.008] s

## Uneven demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 91.14 | 191.81 | 60.19% | 103.37 |
| ego | 1.73 | 18.12 | 37.19 | 0.67% | 23.27 |
| exact | 0.00 | 17.84 | 37.67 | 0.94% | 25.05 |
| cap4 | 1.58 | 17.89 | 37.09 | 0.63% | 23.13 |
| exact_clear | 0.00 | 17.89 | 37.09 | 0.63% | 23.13 |
| fused | 0.86 | 17.92 | 37.48 | 0.88% | 24.94 |
| fused_clear | 0.89 | 18.07 | 37.41 | 0.65% | 23.40 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 103.37 | 14.60 | 0.00 | 40.00 | 46.60 |
| ego | 17.44 | 22.11 | 0.00 | 48.83 | 9.68 |
| exact | 16.65 | 24.60 | 0.85 | 49.04 | 9.50 |
| cap4 | 17.20 | 22.02 | 0.00 | 48.57 | 9.58 |
| exact_clear | 17.20 | 22.02 | 0.00 | 48.57 | 9.58 |
| fused | 16.78 | 24.50 | 0.91 | 48.66 | 9.52 |
| fused_clear | 17.36 | 22.29 | 0.00 | 48.36 | 9.66 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure -0.199 [-0.308, -0.093] s
- Fused with bounded-exhaustive timing -0.049 [-0.162, +0.053] s

## Alternating platoons

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 28.85 | 58.62 | 5.72% | 32.80 |
| ego | 1.64 | 17.25 | 34.55 | 0.40% | 18.51 |
| exact | 0.00 | 21.14 | 44.98 | 2.07% | 21.87 |
| cap4 | 1.47 | 16.87 | 33.35 | 0.19% | 18.20 |
| exact_clear | 0.00 | 16.87 | 33.35 | 0.19% | 18.20 |
| fused | 1.11 | 21.38 | 45.37 | 2.60% | 22.22 |
| fused_clear | 0.88 | 17.54 | 35.41 | 0.31% | 18.92 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 26.73 | 30.26 | 0.00 | 40.00 | 11.82 |
| ego | 16.72 | 17.81 | 0.00 | 61.29 | 6.47 |
| exact | 20.87 | 21.48 | 8.70 | 67.76 | 10.17 |
| cap4 | 16.29 | 17.46 | 0.00 | 61.13 | 6.22 |
| exact_clear | 16.29 | 17.46 | 0.00 | 61.13 | 6.22 |
| fused | 21.09 | 21.74 | 8.00 | 67.46 | 10.58 |
| fused_clear | 17.06 | 18.04 | 0.00 | 60.29 | 6.58 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +4.128 [+3.564, +4.739] s
- Fused with bounded-exhaustive timing +0.292 [+0.178, +0.404] s

## Oversaturated demand

| Arm | MAE | Mean s | P95 s | Over 60 | Slow side s |
|---|---:|---:|---:|---:|---:|
| fixed | 0.00 | 66.79 | 132.27 | 50.18% | 77.25 |
| ego | 9.65 | 53.30 | 106.14 | 37.27% | 60.16 |
| exact | 0.00 | 74.59 | 139.51 | 56.59% | 78.60 |
| cap4 | 9.33 | 52.71 | 105.38 | 36.83% | 59.63 |
| exact_clear | 0.00 | 52.71 | 105.38 | 36.83% | 59.63 |
| fused | 6.79 | 83.67 | 163.69 | 56.91% | 87.34 |
| fused_clear | 4.85 | 53.22 | 106.00 | 37.40% | 60.11 |

| Arm | NS s | EW s | Pressure ends | Clearance s | Queue at cutoff |
|---|---:|---:|---:|---:|---:|
| fixed | 64.46 | 67.49 | 0.00 | 40.00 | 53.63 |
| ego | 53.90 | 52.04 | 0.00 | 35.35 | 46.04 |
| exact | 74.62 | 75.16 | 13.66 | 60.93 | 61.42 |
| cap4 | 53.12 | 51.62 | 0.00 | 34.93 | 45.73 |
| exact_clear | 53.12 | 51.62 | 0.00 | 34.93 | 45.73 |
| fused | 83.90 | 83.95 | 15.53 | 68.79 | 67.73 |
| fused_clear | 53.63 | 52.12 | 0.00 | 34.81 | 46.07 |

Mean wait changes against the onboard-only cost-aware control

- Fused with pressure +30.371 [+28.961, +31.832] s
- Fused with bounded-exhaustive timing -0.083 [-0.236, +0.061] s

## Scope and reproducibility

Each direction uses independent Poisson arrivals in half-second ticks. The tidal profile uses the existing intersection simulator. The light, balanced, uneven and overload profiles use NS/EW rates of 0.10/0.10, 0.21/0.21, 0.36/0.06 and 0.30/0.30 vehicles per second. Platoons use alternating ten-second bursts at 0.84 vehicles per second per direction in a 40-second cycle. Service during green is 0.55 vehicles per second. Each change includes three seconds of yellow and one second of all-red.

After demand ends the controller keeps running with no new arrivals until both approaches empty. The study rejects runs not cleared within 900 extra seconds. FIFO waiting time must equal the integral of the post-service queue on every approach. The earlier pilot stopped at demand cutoff, so its numerical values are not directly comparable.

Each scenario uses equal seed weights and 4,000 paired seed resamples. Intervals are pointwise percentile intervals, not simultaneous guarantees. No independent vehicle sampling or pooling across scenarios is used. Queue errors are measured on each arm's own evolving state. They are not fixed-scene detector scores.

The sensor model uses stationary queue slots, synchronized clocks, correct classes and independent per-object drops. Directional aggregate queues omit turns, lane changes, spillback and downstream capacity. Neither this study nor its phase-change rule evaluates pedestrian safety or real-world traffic lights. Results are simulations, not field measurements.

Seeds 1000–1255. NumPy 2.3.5, SciPy 1.17.0.
