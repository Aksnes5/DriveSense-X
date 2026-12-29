# Paired sensitivity and directional outcomes

These are secondary analyses of the completed SUMO runs. All contrasts are computed within the same arrival seed first. Intervals are pointwise 95% percentile intervals from 4,000 resamples of the 256 paired seeds in each profile.

## How much does degraded sensing change trip loss?

Values are seconds. The first two columns subtract nominal performance for the same controller. Relative change subtracts the clear change from the passage change. Positive relative change means the additional sensor strategy lost ground. A speed cap changes traffic dynamics and is included as a separate sensitivity test.

### Roadside object loss from 10% to 50%

| Profile | Passage change | Clear change | Relative change |
|---|---:|---:|---:|
| Demand swaps direction | -0.00 [-0.02, +0.01] | +0.07 [+0.01, +0.13] | -0.07 [-0.14, -0.01] |
| Light demand | +0.01 [-0.00, +0.01] | -0.01 [-0.03, +0.01] | +0.01 [+0.00, +0.03] |
| Balanced demand | +0.02 [+0.01, +0.03] | +0.01 [-0.01, +0.04] | +0.01 [-0.02, +0.03] |
| Uneven demand | +0.01 [+0.00, +0.02] | +0.01 [-0.01, +0.05] | -0.01 [-0.04, +0.02] |
| Alternating platoons | +0.01 [+0.01, +0.02] | -0.03 [-0.09, +0.01] | +0.04 [+0.00, +0.10] |
| Oversaturated demand | +0.00 [+0.00, +0.01] | +0.20 [+0.11, +0.29] | -0.19 [-0.28, -0.11] |

### Half of local positive observations missed in expectation

| Profile | Passage change | Clear change | Relative change |
|---|---:|---:|---:|
| Demand swaps direction | +4.74 [+4.26, +5.21] | +0.00 [+0.00, +0.00] | +4.74 [+4.26, +5.21] |
| Light demand | -0.03 [-0.08, +0.02] | +0.00 [+0.00, +0.00] | -0.03 [-0.08, +0.02] |
| Balanced demand | +1.34 [+1.15, +1.54] | +0.00 [+0.00, +0.00] | +1.34 [+1.15, +1.54] |
| Uneven demand | +2.66 [+2.24, +3.10] | +0.00 [+0.00, +0.00] | +2.66 [+2.24, +3.10] |
| Alternating platoons | +0.23 [+0.06, +0.41] | +0.00 [+0.00, +0.00] | +0.23 [+0.06, +0.41] |
| Oversaturated demand | +11.93 [+11.47, +12.37] | +0.00 [+0.00, +0.00] | +11.93 [+11.47, +12.37] |

### Vehicle speed limited to 10 m/s

| Profile | Passage change | Clear change | Relative change |
|---|---:|---:|---:|
| Demand swaps direction | +1.61 [+1.34, +1.88] | +8.03 [+7.44, +8.66] | -6.42 [-6.97, -5.88] |
| Light demand | -0.70 [-0.77, -0.63] | -0.38 [-0.47, -0.30] | -0.31 [-0.39, -0.23] |
| Balanced demand | +0.60 [+0.47, +0.74] | +6.18 [+5.66, +6.70] | -5.58 [-6.06, -5.11] |
| Uneven demand | +1.32 [+1.06, +1.60] | +5.10 [+4.50, +5.73] | -3.77 [-4.32, -3.25] |
| Alternating platoons | +0.19 [+0.06, +0.32] | +3.92 [+3.40, +4.46] | -3.74 [-4.21, -3.26] |
| Oversaturated demand | +11.15 [+10.53, +11.80] | +14.69 [+14.32, +15.05] | -3.54 [-4.23, -2.85] |

## Who benefits over 30 minutes?

Counts out of 256. Trade-off counts trials with lower mean trip loss but an increase for one direction. Both better counts strictly lower loss in each direction. These events are disjoint. Overall wins also include any improvement with a tie on one side.

### passage minus clear

| Profile | Overall wins | Both better | Trade-off | Both worse |
|---|---:|---:|---:|---:|
| Uneven demand | 255 | 0 | 255 | 0 |
| Oversaturated demand | 256 | 256 | 0 | 0 |
| Light demand | 71 | 39 | 32 | 121 |
| Demand swaps direction | 256 | 255 | 1 | 0 |

### passage25 minus passage

| Profile | Overall wins | Both better | Trade-off | Both worse |
|---|---:|---:|---:|---:|
| Uneven demand | 0 | 0 | 0 | 2 |
| Oversaturated demand | 0 | 0 | 0 | 251 |
| Light demand | 189 | 127 | 62 | 30 |
| Demand swaps direction | 2 | 0 | 2 | 229 |

### passage25 minus clear25

| Profile | Overall wins | Both better | Trade-off | Both worse |
|---|---:|---:|---:|---:|
| Uneven demand | 254 | 9 | 245 | 1 |
| Oversaturated demand | 256 | 237 | 19 | 0 |
| Light demand | 75 | 32 | 43 | 110 |
| Demand swaps direction | 256 | 255 | 1 | 0 |

## Interaction with the green limit

Change in mean loss when reducing the cap from 45 to 25 s with passage sensing, minus the same change under clear. Negative values favor shortening the cap more with passage sensing than without it.

| Profile | Interaction (s) |
|---|---:|
| Uneven demand | -5.82 [-6.69, -4.97] |
| Oversaturated demand | +11.76 [+11.09, +12.44] |
| Light demand | +0.01 [-0.02, +0.05] |
| Demand swaps direction | +0.61 [+0.30, +0.89] |
