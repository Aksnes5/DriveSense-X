# DriveSense-X · BDD100K paired comparisons

28 arms · 100 sequences · 20,030 frames

Development cache replay. P95 excludes acquisition and live detection. Deltas are candidate minus reference. Lower ID switches, crop count and latency are preferable. HOTA and AssA use the 0–1 scale. These aggregate differences do not establish significance.

## Selective vs full

Candidate `e02-selective-ambiguity-heuristic`

Reference `e02-full-heuristic`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.184304 | 0.184246 | -0.000058 |
| Human AssA | 0.223299 | 0.223341 | +0.000042 |
| Vehicle HOTA | 0.343215 | 0.342684 | -0.000531 |
| Human IDSW | 1,744 | 1,732 | -12 |
| Crops | 63,515 | 27,427 | -36,088 |
| P95 ms | 41.23 | 27.29 | -13.95 |

## Selective vs no appearance

Candidate `e02-selective-ambiguity-heuristic`

Reference `e02-no-appearance-heuristic`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.171287 | 0.184246 | +0.012959 |
| Human AssA | 0.193840 | 0.223341 | +0.029502 |
| Vehicle HOTA | 0.335408 | 0.342684 | +0.007276 |
| Human IDSW | 1,792 | 1,732 | -60 |
| Crops | 0 | 27,427 | +27,427 |
| P95 ms | 4.64 | 27.29 | +22.65 |

## IoU vs heuristic without appearance

Candidate `e02-no-appearance-iou`

Reference `e02-no-appearance-heuristic`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.171287 | 0.191658 | +0.020371 |
| Human AssA | 0.193840 | 0.244001 | +0.050161 |
| Vehicle HOTA | 0.335408 | 0.349627 | +0.014219 |
| Human IDSW | 1,792 | 1,529 | -263 |
| Crops | 0 | 0 | +0 |
| P95 ms | 4.64 | 4.31 | -0.32 |

## Motion recovery with uncertainty

Candidate `e05-uncertainty-motion-recovery`

Reference `e05-uncertainty-kalman`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.183854 | 0.190236 | +0.006382 |
| Human AssA | 0.222231 | 0.238385 | +0.016154 |
| Vehicle HOTA | 0.342379 | 0.343323 | +0.000944 |
| Human IDSW | 1,747 | 1,684 | -63 |
| Crops | 31,512 | 31,464 | -48 |
| P95 ms | 31.20 | 32.88 | +1.68 |

## Motion recovery with ambiguity

Candidate `e05-ambiguity-motion-recovery`

Reference `e05-ambiguity-kalman`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.184246 | 0.189378 | +0.005132 |
| Human AssA | 0.223341 | 0.236840 | +0.013499 |
| Vehicle HOTA | 0.342684 | 0.343612 | +0.000928 |
| Human IDSW | 1,732 | 1,687 | -45 |
| Crops | 27,427 | 27,438 | +11 |
| P95 ms | 27.25 | 28.65 | +1.40 |

## Selective BCE logit correction

Candidate `e03-d1-bce-selective-corrected`

Reference `e03-d1-bce-selective-raw`

| Metric | Ref | Candidate | Δ |
|---|---:|---:|---:|
| Human HOTA | 0.125245 | 0.179768 | +0.054522 |
| Human AssA | 0.103881 | 0.212693 | +0.108812 |
| Vehicle HOTA | 0.268041 | 0.343342 | +0.075301 |
| Human IDSW | 3,015 | 1,750 | -1,265 |
| Crops | 46,789 | 27,772 | -19,017 |
| P95 ms | 38.77 | 28.48 | -10.29 |

## Input identity

Frames `c93c8940ebebe018aa2ed4e4ced48c4daa0a5fb22896a9b0df29a58f730fcc90`

Split `eae1e49c93cf7188f36dfc31a81e9c766332215d889b3012b2a3dd735c149a26`

detector_sha256 `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
