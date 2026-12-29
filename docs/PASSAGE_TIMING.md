# Stronger fixed-time control

SUMO 1.27.1 · 64 calibration and 128 fresh evaluation seeds per profile.

This follow-up gives fixed timing the demand profile in advance. For each profile, select one symmetric green duration using mean calibration loss. Freeze the choice before testing on separate arrivals. The passage detector uses the same 25 m zone and 1 s gap on every profile. No per-seed timing choice is allowed.

## Calibration mean trip loss (s)

| Profile | 10 s | 15 s | 20 s | 25 s | 30 s | 35 s | 40 s | 45 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | 33.11 | 30.74 | 26.11 | 28.76 | 26.43 | 28.09 | 26.70 | 27.89 |
| Light demand | 7.86 | 9.37 | 10.73 | 11.98 | 13.34 | 14.86 | 15.89 | 17.51 |
| Balanced demand | 14.24 | 13.79 | 13.83 | 15.11 | 16.58 | 18.49 | 19.93 | 22.12 |
| Uneven demand | 76.89 | 67.38 | 48.51 | 48.55 | 48.82 | 48.00 | 52.71 | 51.29 |
| Alternating platoons | 19.79 | 20.50 | 17.66 | 19.95 | 20.10 | 21.86 | 22.96 | 25.37 |
| Oversaturated demand | 49.25 | 41.66 | 30.10 | 30.30 | 30.21 | 28.78 | 31.36 | 31.62 |

## Fresh arrivals

| Profile | Green s | Fixed 30 | Selected | Passage | Passage minus selected (s) | Wins |
|---|---:|---:|---:|---:|---:|---:|
| Demand swaps direction | 20 | 26.46 | 25.65 | 11.80 | -13.85 [-14.77, -13.00] | 128 |
| Light demand | 10 | 13.42 | 7.89 | 9.23 | +1.35 [+1.12, +1.57] | 13 |
| Balanced demand | 15 | 16.97 | 14.10 | 11.47 | -2.64 [-3.07, -2.22] | 118 |
| Uneven demand | 35 | 47.32 | 45.34 | 10.29 | -35.06 [-37.46, -32.64] | 128 |
| Alternating platoons | 20 | 20.34 | 17.80 | 16.62 | -1.19 [-1.49, -0.90] | 99 |
| Oversaturated demand | 35 | 29.73 | 28.67 | 21.89 | -6.78 [-7.49, -6.11] | 126 |

A negative difference favors passage sensing. Intervals use 4,000 paired bootstrap resamples of evaluation seeds and condition on the chosen timing. Loss is SUMO timeLoss plus departure delay, averaged within each seed then across seeds. The grid excludes asymmetric splits and offsets. This limitation particularly affects uneven demand. The detector also assumes additional local hardware.

## Reproduce

```bash
python -m scripts.smart_transport.fixed_timing_control --workers 4 --output runs/timing
```
