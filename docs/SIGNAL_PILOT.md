# From queue sensing to signal timing

Synthetic two-phase intersection, 360 seconds per run, 0.5-second ticks. Identical arrival schedules within each seed. Seeds 19, 31, 47, 61, 73.

Fixed uses 30-second greens. All other arms use the same queue-pressure rule with 10–45 second greens, 3 seconds of yellow and 1 second of all-red. Ego sees the nearest four slots with 94% detection probability. Stacked sums onboard and roadside counts. Fused matches observations without shared IDs. Exact supplies true counts as a diagnostic reference, not an optimal controller.

The cost variants increase the switching margin from 2 to 4.2 vehicles when the active queue has work. The extra 2.2 is the 0.55 veh/s service rate times the 4 s change interval. Minimum and maximum greens and clearance times are unchanged. Switches count completed phase changes.

MAE is pre-discharge error per approach in vehicles. Delay is accrued waiting per arrival in seconds, including unfinished waits through the horizon. P95 is the within-run 95th percentile of total post-discharge queue length. Left counts vehicles still waiting. All columns are means over seeds.

## 0 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.43 | 37.54 | 26.6 | 17.2 | 10.0 |
| ego | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| stacked | 2.42 | 26.39 | 19.8 | 14.6 | 17.4 |
| fused | 0.25 | 23.51 | 17.8 | 13.6 | 16.2 |
| exact | 0.00 | 23.14 | 17.6 | 13.0 | 16.2 |
| ego_cost | 1.66 | 18.16 | 14.4 | 7.8 | 13.6 |
| fused_cost | 0.18 | 19.80 | 15.2 | 9.0 | 14.2 |

Fused minus ego delay +3.38 s. Wins 1, ties 0.

Cost-aware minus original fused delay -3.71 s. Wins 5.

## 500 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.43 | 37.54 | 26.6 | 17.2 | 10.0 |
| ego | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| stacked | 2.41 | 25.79 | 19.0 | 13.8 | 17.2 |
| fused | 0.36 | 23.89 | 18.0 | 13.6 | 16.0 |
| exact | 0.00 | 23.14 | 17.6 | 13.0 | 16.2 |
| ego_cost | 1.66 | 18.16 | 14.4 | 7.8 | 13.6 |
| fused_cost | 0.29 | 20.17 | 15.4 | 10.0 | 14.0 |

Fused minus ego delay +3.77 s. Wins 0, ties 0.

Cost-aware minus original fused delay -3.72 s. Wins 5.

## 500 ms · 50% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.43 | 37.54 | 26.6 | 17.2 | 10.0 |
| ego | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| stacked | 1.43 | 25.48 | 18.8 | 14.4 | 17.0 |
| fused | 1.30 | 23.90 | 17.8 | 13.2 | 16.2 |
| exact | 0.00 | 23.14 | 17.6 | 13.0 | 16.2 |
| ego_cost | 1.66 | 18.16 | 14.4 | 7.8 | 13.6 |
| fused_cost | 0.89 | 19.39 | 15.0 | 9.6 | 13.8 |

Fused minus ego delay +3.77 s. Wins 0, ties 0.

Cost-aware minus original fused delay -4.51 s. Wins 5.

## 1000 ms · 10% packet loss

| Mode | MAE | Delay | P95 | Left | Switches |
|---|---:|---:|---:|---:|---:|
| fixed | 5.43 | 37.54 | 26.6 | 17.2 | 10.0 |
| ego | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| stacked | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| fused | 1.83 | 20.13 | 15.0 | 9.6 | 14.4 |
| exact | 0.00 | 23.14 | 17.6 | 13.0 | 16.2 |
| ego_cost | 1.66 | 18.16 | 14.4 | 7.8 | 13.6 |
| fused_cost | 1.66 | 18.16 | 14.4 | 7.8 | 13.6 |

Fused minus ego delay +0.00 s. Wins 0, ties 5.

Cost-aware minus original fused delay -1.96 s. Wins 5.

## Paired waiting times by seed

Seconds per arrival. Channel labels give delay in ms and per-object loss. Differences above are calculated before rounding displayed means.

| Channel | Seed | Ego | Fused | Ego cost | Fused cost |
|---|---:|---:|---:|---:|---:|
| 0 / 10% | 19 | 19.128 | 22.386 | 18.028 | 18.786 |
| 500 / 10% | 19 | 19.128 | 23.014 | 18.028 | 19.003 |
| 500 / 50% | 19 | 19.128 | 22.693 | 18.028 | 18.334 |
| 1000 / 10% | 19 | 19.128 | 19.128 | 18.028 | 18.028 |
| 0 / 10% | 31 | 22.841 | 29.173 | 20.227 | 20.304 |
| 500 / 10% | 31 | 22.841 | 28.665 | 20.227 | 22.045 |
| 500 / 50% | 31 | 22.841 | 29.920 | 20.227 | 21.582 |
| 1000 / 10% | 31 | 22.841 | 22.841 | 20.227 | 20.227 |
| 0 / 10% | 47 | 23.150 | 25.101 | 21.712 | 22.310 |
| 500 / 10% | 47 | 23.150 | 25.000 | 21.712 | 24.028 |
| 500 / 50% | 47 | 23.150 | 26.988 | 21.712 | 23.043 |
| 1000 / 10% | 47 | 23.150 | 23.150 | 21.712 | 21.712 |
| 0 / 10% | 61 | 14.612 | 13.399 | 12.259 | 11.895 |
| 500 / 10% | 61 | 14.612 | 15.007 | 12.259 | 12.549 |
| 500 / 50% | 61 | 14.612 | 15.007 | 12.259 | 12.091 |
| 1000 / 10% | 61 | 14.612 | 14.612 | 12.259 | 12.259 |
| 0 / 10% | 73 | 20.901 | 27.475 | 18.599 | 25.693 |
| 500 / 10% | 73 | 20.901 | 27.789 | 18.599 | 23.242 |
| 500 / 50% | 73 | 20.901 | 24.873 | 18.599 | 21.876 |
| 1000 / 10% | 73 | 20.901 | 20.901 | 18.599 | 18.599 |

## Interpretation limits

Each queued vehicle occupies a stationary 6.5 m slot in an approach-specific coordinate system. Slot changes are instantaneous. A delayed packet may describe a vacated slot. Loss is independent per object. Packets older than 600 ms expire. This is a count-based simulation, not measured intersection traffic. It does not estimate crash risk, model turning movements or establish field performance.

A more accurate count can change the switching instant and incur extra lost time. Compare paired delay and remaining queues as well as sensor error.
