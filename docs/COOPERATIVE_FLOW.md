# Cooperative traffic estimation · simulated corridor

A 120 m road section (20–140 m), 5 Hz, 27.8 s between first and last observations. Errors are mean absolute differences from the lane-aggregated simulated state over seeds 19, 31, 47, 61, 73.

Ego uses onboard measurements only. Stacked adds two independent track streams after latency compensation without deduplication. Stale matches at uncorrected packet positions. Fused propagates positions and uncertainty to the receiving tick before matching.

Flow and density use Edie’s distance and time totals. Speed is the space mean. Pair recall pools correct matches over all same-vehicle overlaps between onboard and delivered roadside observations, including rejected packets. Ground-truth IDs are withheld from matching.

## 0 ms · 10% loss

| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |
|---|---:|---:|---:|---:|
| ego | 268.28 | 39.49 | 2.93 | — |
| stacked | 699.56 | 48.74 | 1.39 | — |
| stale | 38.97 | 0.44 | 0.46 | 99.8% |
| fused | 38.97 | 0.44 | 0.46 | 99.8% |

## 200 ms · 10% loss

| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |
|---|---:|---:|---:|---:|
| ego | 268.28 | 39.49 | 2.93 | — |
| stacked | 690.00 | 48.24 | 1.36 | — |
| stale | 284.97 | 8.89 | 1.97 | 81.0% |
| fused | 37.98 | 0.49 | 0.49 | 99.8% |

## 400 ms · 10% loss

| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |
|---|---:|---:|---:|---:|
| ego | 268.28 | 39.49 | 2.93 | — |
| stacked | 680.66 | 47.60 | 1.35 | — |
| stale | 568.19 | 21.75 | 3.09 | 53.5% |
| fused | 38.40 | 0.69 | 0.52 | 99.8% |

## 400 ms · 50% loss

| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |
|---|---:|---:|---:|---:|
| ego | 268.28 | 39.49 | 2.93 | — |
| stacked | 392.29 | 21.32 | 1.55 | — |
| stale | 316.72 | 2.82 | 3.15 | 53.0% |
| fused | 55.22 | 12.50 | 0.99 | 99.7% |

## 800 ms · 10% loss

| Mode | Flow MAE (veh/h) | Density MAE (veh/km) | Speed MAE (km/h) | Pair recall |
|---|---:|---:|---:|---:|
| ego | 268.28 | 39.49 | 2.93 | — |
| stacked | 268.28 | 39.49 | 2.93 | — |
| stale | 268.28 | 39.49 | 2.93 | 0.0% |
| fused | 268.28 | 39.49 | 2.93 | 0.0% |

## Limits

The 400 ms / 50% loss case shows why density alone can mislead. Missing observations reduce occupied time, while missed duplicate matches can inflate it. The stale control has lower density error here despite worse pair recall and flow error.

At 800 ms the 600 ms age limit rejects all roadside observations. Both fusion variants fall back to onboard observations. The stacked control applies the same expiry rule.

This experiment assumes synchronized clocks, shared road coordinates, correct vehicle classes, independent per-object loss and simulated visibility. It does not test real radios, camera calibration, pedestrians, bandwidth scheduling or vehicle control.
