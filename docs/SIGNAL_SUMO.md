# Microscopic signal timing cross-check

SUMO 1.27.1 · 128 paired seeds per profile · 116,274 scheduled trips per arm across profiles.

Seed identifiers 1000–1127.

## Measurement

The generated junction has two perpendicular straight movements, one inbound lane per direction, 600 m approaches and 150 m exits. Vehicles enter at the upstream edge and follow SUMO car-following dynamics. Entry times are requested arrivals, not stop-line arrivals. The controller samples stopped vehicles every 0.5 s. The original 4.2-vehicle switching margin is frozen, not fitted to SUMO capacity.

The slot variant uses equally spaced stopped vehicles for the measurement model. The position variant uses each halted vehicle's simulated distance from the stop line. Simulator IDs are used only to read lane state and verify trip completion. Matching uses noisy metric observations without shared IDs. Both variants assume correct halt classification, a shared coordinate frame, 500 ms latency and 10% object loss.

Delay below is trip timeLoss plus departDelay in seconds. Stopped time is a separate diagnostic and is not added again. This endpoint differs from abstract FIFO waiting. The same arrival schedules generate different queues in the two simulators.

## Change in mean delay under bounded-exhaustive control

Both arms use fusion. Negative values favor bounded-exhaustive timing. Intervals are pointwise 95% paired bootstrap intervals over 4,000 resamples. Counts of wins and ties use the position variant.

| Profile | Fixed slots | SUMO positions | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -0.018 [-0.032, -0.006] | -0.019 [-0.034, -0.007] | 10 | 118 |
| Light demand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 | 128 |
| Balanced demand | -0.005 [-0.024, +0.009] | -0.005 [-0.024, +0.009] | 2 | 123 |
| Uneven demand | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0 | 128 |
| Alternating platoons | -0.001 [-0.010, +0.006] | -0.001 [-0.010, +0.006] | 1 | 125 |
| Oversaturated demand | -4.887 [-5.435, -4.332] | -4.725 [-5.261, -4.183] | 124 | 1 |

## Per-arm means with SUMO positions

### Demand swaps direction

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 26.93 | 59.37 | 16.23 | 0.13 | 10.00 |
| ego | 18.39 | 40.28 | 6.88 | 0.13 | 18.03 |
| fused | 18.28 | 39.90 | 6.83 | 0.13 | 18.01 |
| fused_clear | 18.26 | 39.82 | 6.84 | 0.13 | 18.00 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.126 [-0.304, +0.038] s.

Fused bounded-exhaustive vs fixed-time delay -8.670 [-9.514, -7.840] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Light demand

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 13.01 | 35.44 | 8.90 | 0.02 | 10.00 |
| ego | 9.01 | 24.17 | 5.06 | 0.02 | 13.04 |
| fused | 9.01 | 24.12 | 5.06 | 0.02 | 13.05 |
| fused_clear | 9.01 | 24.12 | 5.06 | 0.02 | 13.05 |

Fused bounded-exhaustive vs onboard cost-aware delay +0.004 [-0.017, +0.029] s.

Fused bounded-exhaustive vs fixed-time delay -3.999 [-4.321, -3.666] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Balanced demand

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 16.69 | 37.77 | 10.28 | 0.06 | 10.00 |
| ego | 13.30 | 28.56 | 5.92 | 0.06 | 20.15 |
| fused | 13.35 | 28.56 | 5.95 | 0.06 | 20.23 |
| fused_clear | 13.34 | 28.52 | 5.95 | 0.06 | 20.22 |

Fused bounded-exhaustive vs onboard cost-aware delay +0.044 [-0.048, +0.171] s.

Fused bounded-exhaustive vs fixed-time delay -3.345 [-3.811, -2.836] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Uneven demand

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 50.18 | 102.19 | 26.80 | 0.21 | 10.00 |
| ego | 13.74 | 29.63 | 4.63 | 0.19 | 13.85 |
| fused | 13.66 | 29.51 | 4.62 | 0.19 | 13.86 |
| fused_clear | 13.66 | 29.51 | 4.62 | 0.19 | 13.86 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.074 [-0.293, +0.094] s.

Fused bounded-exhaustive vs fixed-time delay -36.518 [-38.835, -34.135] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Alternating platoons

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 20.75 | 44.29 | 10.86 | 1.28 | 10.00 |
| ego | 17.77 | 33.54 | 5.15 | 1.28 | 18.12 |
| fused | 17.69 | 33.31 | 5.10 | 1.28 | 18.10 |
| fused_clear | 17.69 | 33.31 | 5.11 | 1.28 | 18.09 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.074 [-0.124, -0.034] s.

Fused bounded-exhaustive vs fixed-time delay -3.060 [-3.511, -2.586] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Oversaturated demand

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 30.95 | 62.50 | 18.24 | 0.13 | 10.00 |
| ego | 40.23 | 68.89 | 17.90 | 0.13 | 19.15 |
| fused | 44.68 | 81.50 | 16.93 | 0.13 | 20.57 |
| fused_clear | 39.96 | 68.43 | 18.14 | 0.13 | 18.85 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.273 [-0.430, -0.119] s.

Fused bounded-exhaustive vs fixed-time delay +9.004 [+8.135, +9.820] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

## Audit and limits

All requested IDs must finish exactly once. Runs fail on incomplete trips, collisions, teleports, or mismatched traffic light links. Both variants must have identical fixed-time and onboard-only results. Green ends cover only the first 360 seconds. Trip metrics include the clearing period. P95 is computed per seed then averaged.

Fixed uses 30 s greens. Ego observes up to four stopped vehicles per approach. Fused uses both sensors with the original pressure rule. Fused_clear removes only the pressure-difference trigger. This generated network has no turning, pedestrians or downstream blockage. Its demand labels refer to the abstract experiment, not calibrated SUMO capacity. No real-world safety claim follows from these runs.
