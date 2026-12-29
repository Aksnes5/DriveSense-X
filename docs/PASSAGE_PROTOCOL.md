# Passage detector experiment plan

This plan freezes a simulation-only follow-up after examining early exploratory trials. The previous [SUMO check](SIGNAL_SUMO_CONFIRM.md) suggested that ending a phase as soon as stopped counts vanish can under-serve high demand. Drivers who just started moving are no longer counted as stopped.

## Intervention

At each half-second sample an additional ideal local detector reports whether any vehicle on the green approach is moving at least 0.1 m/s with its front in the last 25 m. Only this bit reaches the extension rule. If either the estimated queue is nonempty or the bit is true, reset a gap timer. Permit the ordinary empty-queue termination once two consecutive samples are quiet (one second of ticks). The opposing approach still needs at least two observed vehicles. Preserve the 10–45 s green bounds, 3 s yellow and 1 s all-red. A missing detector immediately yields to the original rule. This is separate infrastructure with a cost and independent failure modes.

## Comparisons fixed before evaluating seeds 4000 and above

- Explore seeds 3000–3031 on all six profiles. Compare detector lengths 12, 25 and 40 m, a 2.5 s gap alternative at 25 m, fixed timing, no extension and a queue-only two-second debounce. These runs motivated the choice of the intermediate distance and shorter gap. No optimality claim.
- Evaluate 4000–4511 on all six profiles. Primary contrast is 25 m / 1 s versus fused bounded-exhaustive without extension on the high-demand profile. Also compare against fixed 30 s timing and a two-second queue-only debounce. Do not adapt parameters by profile.
- Stress-test seeds 5000–5255 on all profiles with nominal sensing, 50% roadside object loss, 50% independent missed local presence samples and a 10 m/s speed cap, one change at a time. Repeat a full local outage on 6000–6031 to check exact fallback. Use fixed, no extension and 25 m / 1 s throughout.
- The endpoint is mean SUMO timeLoss plus departDelay per completed trip, averaged with equal seed weights. Each contrast uses paired differences and 4,000 bootstrap draws of complete seeds. Report 95% pointwise intervals. Secondary diagnostics include within-seed P95, both directions, worse-direction mean, fraction exceeding 60 s and phase ends. No multiplicity adjustment. Retain negative results.

All arms in a trial use the same requested entries and network. Traffic remains synthetic, with two straight movements, no pedestrians or turning, homogeneous vehicles and no downstream bottleneck. SUMO IDs support sensor queries and trip audits only. Field deployment, safety and BDD100K detector performance are outside this test.

## Run from repository root

Follow [SUMO setup](SIGNAL_REPRODUCTION.md) first. The arguments below specify paired trials, not individual controller runs. Each trial is atomically saved. Reuse its output directory to resume only under the same source and environment.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.smart_transport.passage_study --workers 3 --count 32 --output runs/explore
python -m scripts.smart_transport.passage_study --workers 5 --first-seed 4000 --count 512 --arms fixed clear debounce passage --output runs/check
python -m scripts.smart_transport.passage_study --workers 5 --first-seed 5000 --count 256 --arms fixed clear passage --conditions nominal loss miss slow --output runs/stress
python -m scripts.smart_transport.passage_study --workers 5 --first-seed 6000 --count 32 --arms fixed clear passage --conditions outage --output runs/outage
```
