# From queue sensing to signal timing

Synthetic two-phase intersection, 360 seconds per run, 0.5-second ticks. Identical arrival schedules within each seed. Seeds 107, 131, 157, 181, 211.

Fixed uses 30-second greens. All other arms use the same queue-pressure rule with 10–45 second greens, 3 seconds of yellow and 1 second of all-red. Ego sees the nearest four slots with 94% detection probability. Stacked sums onboard and roadside counts. Fused matches observations without shared IDs. Exact supplies true counts as a diagnostic reference, not an optimal controller.

The cost variants increase the switching margin from 2 to 4.2 vehicles when the active queue has work. The extra 2.2 is the 0.55 veh/s service rate times the 4 s change interval. Minimum and maximum greens and clearance times are unchanged. Switches count completed phase changes.

MAE is pre-discharge error per approach in vehicles. Delay is accrued waiting per arrival in seconds, including unfinished waits through the horizon. P95 is the within-run 95th percentile of total post-discharge queue length. Left counts vehicles still waiting. All columns are means over seeds.

## 0 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.56 | 36.36 | 29.0 | 27.2 | 10.0 |
| ego | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| stacked | 2.39 | 25.64 | 23.8 | 24.4 | 18.2 |
| fused | 0.23 | 21.79 | 20.6 | 19.6 | 16.8 |
| exact | 0.00 | 21.60 | 19.8 | 19.4 | 16.8 |
| ego_cost | 1.76 | 18.45 | 16.4 | 13.8 | 14.2 |
| fused_cost | 0.19 | 19.91 | 18.4 | 17.6 | 15.6 |

Fused minus ego delay +2.77 s. Wins 0, ties 0.

Cost-aware minus original fused delay -1.88 s. Wins 4.

## 500 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.56 | 36.36 | 29.0 | 27.2 | 10.0 |
| ego | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| stacked | 2.35 | 24.48 | 23.6 | 23.8 | 18.0 |
| fused | 0.34 | 22.60 | 21.0 | 20.6 | 16.6 |
| exact | 0.00 | 21.60 | 19.8 | 19.4 | 16.8 |
| ego_cost | 1.76 | 18.45 | 16.4 | 13.8 | 14.2 |
| fused_cost | 0.30 | 19.53 | 17.8 | 16.4 | 14.4 |

Fused minus ego delay +3.58 s. Wins 0, ties 0.

Cost-aware minus original fused delay -3.06 s. Wins 5.

## 500 ms · 50% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.56 | 36.36 | 29.0 | 27.2 | 10.0 |
| ego | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| stacked | 1.50 | 25.80 | 24.4 | 24.8 | 18.4 |
| fused | 1.31 | 23.07 | 22.0 | 21.8 | 17.0 |
| exact | 0.00 | 21.60 | 19.8 | 19.4 | 16.8 |
| ego_cost | 1.76 | 18.45 | 16.4 | 13.8 | 14.2 |
| fused_cost | 0.87 | 18.78 | 16.8 | 15.2 | 14.4 |

Fused minus ego delay +4.05 s. Wins 0, ties 0.

Cost-aware minus original fused delay -4.29 s. Wins 5.

## 1000 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.56 | 36.36 | 29.0 | 27.2 | 10.0 |
| ego | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| stacked | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| fused | 1.75 | 19.02 | 17.0 | 13.6 | 14.6 |
| exact | 0.00 | 21.60 | 19.8 | 19.4 | 16.8 |
| ego_cost | 1.76 | 18.45 | 16.4 | 13.8 | 14.2 |
| fused_cost | 1.76 | 18.45 | 16.4 | 13.8 | 14.2 |

Fused minus ego delay +0.00 s. Wins 0, ties 5.

Cost-aware minus original fused delay -0.57 s. Wins 5.

## Paired waiting times by seed

Seconds per arrival. Channel labels give delay in ms and per-object loss. Differences above are calculated before rounding displayed means.

| Channel | Seed | Ego | Fused | Ego cost | Fused cost |
|---|---:|---:|---:|---:|---:|
| 0 / 10% | 107 | 21.439 | 23.162 | 20.587 | 23.260 |
| 500 / 10% | 107 | 21.439 | 25.049 | 20.587 | 20.064 |
| 500 / 50% | 107 | 21.439 | 25.746 | 20.587 | 19.321 |
| 1000 / 10% | 107 | 21.439 | 21.439 | 20.587 | 20.587 |
| 0 / 10% | 131 | 15.179 | 15.655 | 14.862 | 15.221 |
| 500 / 10% | 131 | 15.179 | 16.566 | 14.862 | 16.062 |
| 500 / 50% | 131 | 15.179 | 16.245 | 14.862 | 15.324 |
| 1000 / 10% | 131 | 15.179 | 15.179 | 14.862 | 14.862 |
| 0 / 10% | 157 | 16.824 | 20.531 | 15.895 | 17.549 |
| 500 / 10% | 157 | 16.824 | 21.978 | 15.895 | 17.250 |
| 500 / 50% | 157 | 16.824 | 21.077 | 15.895 | 17.488 |
| 1000 / 10% | 157 | 16.824 | 16.824 | 15.895 | 15.895 |
| 0 / 10% | 181 | 19.338 | 21.854 | 19.162 | 20.875 |
| 500 / 10% | 181 | 19.338 | 21.308 | 19.162 | 21.058 |
| 500 / 50% | 181 | 19.338 | 22.716 | 19.162 | 20.058 |
| 1000 / 10% | 181 | 19.338 | 19.338 | 19.162 | 19.162 |
| 0 / 10% | 211 | 22.311 | 27.731 | 21.723 | 22.631 |
| 500 / 10% | 211 | 22.311 | 28.086 | 21.723 | 23.234 |
| 500 / 50% | 211 | 22.311 | 29.571 | 21.723 | 21.731 |
| 1000 / 10% | 211 | 22.311 | 22.311 | 21.723 | 21.723 |

## Interpretation limits

Each queued vehicle occupies a stationary 6.5 m slot in an approach-specific coordinate system. Slot changes are instantaneous. A delayed packet may describe a vacated slot. Loss is independent per object. Packets older than 600 ms expire. This is a count-based simulation, not measured intersection traffic. It does not estimate crash risk, model turning movements or establish field performance.

A more accurate count can change the switching instant and incur extra lost time. Compare paired delay and remaining queues as well as sensor error.
