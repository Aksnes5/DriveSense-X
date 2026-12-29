# When does a local detector stop helping?

High demand only · 128 paired seeds (10000–10127) · 27,627 requested trips per arm.

This follow-up uses fresh arrivals after seeing the 50% stress test. A separate local sensor observes a moving vehicle within 25 m of the line. Each half-second tick has an independent chance of missing that presence. The roadside stopped-object channel stays at 10% loss and 500 ms latency.

| Arm or miss chance | Mean s | P95 s | Ends | Change vs fixed 30 s | Change vs 0% | Wins vs fixed |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 30.65 | 62.65 | 10.00 | +0.00 [+0.00, +0.00] | +8.03 [+7.37, +8.73] | 0 |
| clear | 38.96 | 67.32 | 19.14 | +8.31 [+7.49, +9.13] | +16.34 [+15.63, +17.03] | 7 |
| outage | 38.96 | 67.32 | 19.14 | +8.31 [+7.49, +9.13] | +16.34 [+15.63, +17.03] | 7 |
| 0% | 22.62 | 48.44 | 10.41 | -8.03 [-8.73, -7.37] | +0.00 [+0.00, +0.00] | 128 |
| 10% | 23.92 | 50.69 | 11.47 | -6.72 [-7.42, -6.06] | +1.31 [+1.01, +1.61] | 126 |
| 20% | 26.40 | 53.30 | 13.16 | -4.24 [-4.93, -3.58] | +3.79 [+3.37, +4.21] | 116 |
| 30% | 29.86 | 56.08 | 15.15 | -0.78 [-1.46, -0.11] | +7.25 [+6.62, +7.85] | 69 |
| 40% | 32.73 | 59.39 | 16.44 | +2.09 [+1.36, +2.83] | +10.12 [+9.46, +10.75] | 41 |
| 50% | 34.62 | 61.12 | 17.30 | +3.98 [+3.23, +4.72] | +12.01 [+11.40, +12.61] | 28 |
| 60% | 36.22 | 62.76 | 17.83 | +5.57 [+4.76, +6.40] | +13.60 [+12.93, +14.25] | 14 |
| 75% | 37.35 | 64.41 | 18.45 | +6.71 [+5.92, +7.50] | +14.74 [+14.11, +15.32] | 10 |
| 100% | 37.71 | 64.90 | 19.00 | +7.06 [+6.29, +7.82] | +15.09 [+14.43, +15.71] | 8 |

Lower loss is better. A negative change favors the row over the reference. Means weight seeds equally. P95 is averaged across per-seed percentiles. Ends count green terminations during the 360 s demand window. Pointwise 95% paired percentile intervals use 4,000 resamples. No simultaneous inference or interpolation between tested levels is intended.

Known outage passes a missing signal and immediately falls back to clear. Silent 100% misses repeatedly report no movement, so the one-second quiet timer still runs. Both are distinct from losing roadside object packets. The simulation omits correlated dropouts, false positives and field calibration. The comparator uses 30 s equal greens. The [separate timing study](PASSAGE_TIMING.md) fits a profile-specific comparator.

```bash
python -m scripts.smart_transport.passage_reliability --workers 4 --output runs/reliability
```
