# Microscopic signal timing cross-check

SUMO 1.27.1 · 128 paired seeds per profile · 48,614 scheduled trips per arm across profiles.

Seed identifiers 2000–2127.

## Measurement

The generated junction has two perpendicular straight movements, one inbound lane per direction, 600 m approaches and 150 m exits. Vehicles enter at the upstream edge and follow SUMO car-following dynamics. Entry times are requested arrivals, not stop-line arrivals. The controller samples stopped vehicles every 0.5 s. The original 4.2-vehicle switching margin is frozen, not fitted to SUMO capacity.

The slot variant uses equally spaced stopped vehicles for the measurement model. The position variant uses each halted vehicle's simulated distance from the stop line. Simulator IDs are used only to read lane state and verify trip completion. Matching uses noisy metric observations without shared IDs. Both variants assume correct halt classification, a shared coordinate frame, 500 ms latency and 10% object loss.

Delay below is trip timeLoss plus departDelay in seconds. Stopped time is a separate diagnostic and is not added again. This endpoint differs from abstract FIFO waiting. The same arrival schedules generate different queues in the two simulators.

## Change in mean delay under bounded-exhaustive control

Both arms use fusion. Negative values favor bounded-exhaustive timing. Intervals are pointwise 95% paired bootstrap intervals over 4,000 resamples. Counts of wins and ties use the position variant.

| Profile | Fixed slots | SUMO positions | Wins | Ties |
|---|---:|---:|---:|---:|
| Demand swaps direction | -0.053 [-0.124, +0.006] | -0.038 [-0.109, +0.021] | 7 | 112 |
| Oversaturated demand | -4.797 [-5.378, -4.223] | -4.716 [-5.298, -4.145] | 122 | 1 |

## Per-arm means with SUMO positions

### Demand swaps direction

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 27.70 | 63.05 | 16.59 | 0.14 | 10.00 |
| ego | 18.86 | 41.65 | 6.99 | 0.14 | 17.99 |
| fused | 18.74 | 41.07 | 6.92 | 0.14 | 18.01 |
| fused_clear | 18.70 | 41.01 | 6.94 | 0.14 | 17.97 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.164 [-0.328, -0.011] s.

Fused bounded-exhaustive vs fixed-time delay -8.998 [-10.027, -8.021] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

### Oversaturated demand

| Arm | Delay s | P95 s | Stopped s | Insertion s | Green ends |
|---|---:|---:|---:|---:|---:|
| fixed | 30.87 | 62.55 | 18.06 | 0.14 | 10.00 |
| ego | 40.44 | 68.41 | 17.81 | 0.14 | 19.12 |
| fused | 44.76 | 80.58 | 16.94 | 0.14 | 20.52 |
| fused_clear | 40.05 | 68.00 | 18.01 | 0.14 | 18.90 |

Fused bounded-exhaustive vs onboard cost-aware delay -0.390 [-0.555, -0.226] s.

Fused bounded-exhaustive vs fixed-time delay +9.173 [+8.370, +9.952] s.

Change from replacing fixed slots by simulated positions under bounded-exhaustive timing +0.000 [+0.000, +0.000] s.

## Audit and limits

All requested IDs must finish exactly once. Runs fail on incomplete trips, collisions, teleports, or mismatched traffic light links. Both variants must have identical fixed-time and onboard-only results. Green ends cover only the first 360 seconds. Trip metrics include the clearing period. P95 is computed per seed then averaged.

Fixed uses 30 s greens. Ego observes up to four stopped vehicles per approach. Fused uses both sensors with the original pressure rule. Fused_clear removes only the pressure-difference trigger. This generated network has no turning, pedestrians or downstream blockage. Its demand labels refer to the abstract experiment, not calibrated SUMO capacity. No real-world safety claim follows from these runs.
