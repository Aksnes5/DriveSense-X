# Service trade-off follow-up

The initial 32-seed exploration suggested a directional cost on the uneven profile. With the additional detector, mean north–south trip loss went from 14.49 to 9.20 seconds, but the lightly used east–west approach went from 13.27 to 17.41 seconds. These observations motivate a separate simulation. They are excluded from the evaluation below.

## Experiment

Run seeds 7000–7255 on four profiles. Each schedule spans 30 minutes of uninterrupted signal operation followed by full clearance. Generate five fresh six-minute blocks from independent child random streams. Only the arrival rate pattern repeats. There is no signal reset at a block boundary. All trips are included, including startup and clearance.

- Compare the same passage controller with a 25 s versus a 45 s maximum green. Primary outcomes on uneven demand are mean east–west loss and the change in overall mean. Direction is fixed by the generated rates (0.36 versus 0.06 vehicles per second).
- Repeat this change without passage sensing to isolate the effects of a shorter green limit. Include the same 1 s quiet timer with no moving presence input to distinguish detector information from simply delaying a switch.
- Check high, light and tidal demand for regressions. Include 30 s fixed timing throughout. The 25 s limit is a candidate intervention, not a fitted optimum. Evaluate the entire matrix unchanged.
- As in the [short experiment](PASSAGE_PROTOCOL.md), compare completed trips within seeds, keeping equal weight per seed. Use pointwise 95% paired percentile intervals over 4,000 seed resamples. The maximum green limits one phase duration. It cannot guarantee a bound on an individual vehicle's delay.

The junction, two movement geometry and homogeneous fleet remain unchanged. This test examines duration and demand only.

```bash
export OPENBLAS_NUM_THREADS=1
python -m scripts.smart_transport.passage_endurance --output runs/endurance --count 256 --workers 4
```
