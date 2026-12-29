# Reproduce the signal decision study

## One decision at 57 seconds

Replay the tidal profile with seed 1000 at 10% object loss. East–west is green. Both fused controllers see eight north–south and two east–west vehicles. The simulation has eight and one. The original rule sees a difference of six, above its 4.2 threshold. It starts a phase change. The alternative holds green for another two seconds. From this moment the queues can diverge, so each arm must generate its own measurements from its own traffic.

The threshold is 2 + 0.55 × (3 seconds yellow + 1 second all-red) = 4.2 vehicles. With at least one car observed on green, the opposing approach needs at least six to trigger an early switch. Capping both counts at four makes this impossible. Clipping preserves the tests for zero and for at least two. Thus with perfect integer counts, a four-slot controller acts like an uncapped one with this single trigger removed. Each paired run checks the complete phase sequence, including the drain.

The optional `bounded_exhaustive` rule still permits an early switch when green is empty and at least two vehicles wait across it. Minimum and maximum green remain 10 and 45 seconds. Sensor errors can change the empty test. Switching the controller alone does not fix perception.

## Quick check

Run from the repository root with the project dependencies installed. The reference environment used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. SUMO is optional for this part.

```bash
python -m pytest -q tests/test_queue_audit.py tests/test_signal_evidence.py
python -m scripts.smart_transport.signal_study --output runs/quick --profiles tidal --count 2
python -m scripts.smart_transport.replay_signal_decision --study runs/quick --output runs/decision.json
```

## Full FIFO study

```bash
set -e
export OPENBLAS_NUM_THREADS=1
mkdir -p runs
python -m scripts.smart_transport.signal_study --workers 2 --output runs/main
python -m scripts.smart_transport.signal_study --workers 2 --loss 0.5 --output runs/highloss
python -m scripts.smart_transport.visibility_sweep --workers 2 --output runs/visibility.json
python -m scripts.smart_transport.report_signal_study --study runs/main --visibility runs/visibility.json --output runs/main_report
python -m scripts.smart_transport.report_signal_study --study runs/highloss --reference runs/main --output runs/stress_report
python -m scripts.smart_transport.replay_signal_decision --study runs/main --output runs/example.json
```

Use a fresh directory when changing the protocol or code. Resume an interrupted study with the same command. Trial files carry checksums and the protocol includes source hashes. Each report contains a per-run CSV, JSON summary and Markdown tables.

- [Main study and visibility sweep](SIGNAL_STUDY.md) cover six profiles, 256 paired seeds per profile (1000–1255), seven arms and a separate sweep of six visibility limits.
- [Communication stress](SIGNAL_STRESS.md) changes roadside object loss from 10% to 50% at a constant 500 ms latency. The reference run checks that unaffected arms stay unchanged.
- All approaches stop receiving new vehicles after 360 seconds. The simulation allows up to 900 additional seconds for clearance and rejects an unfinished trial. The audit reconstructs individual FIFO waiting times and checks them against accumulated queues. The earlier [validation](SIGNAL_VALIDATION.md) used accrued delay at the cutoff. Keep those endpoints separate.

## Microscopic cross-check

Use an isolated Linux environment with the project dependencies. The versions below reproduce the tested installation. Ensure the environment's bin directory is on PATH.

```bash
python -m pip install eclipse-sumo==1.27.1 libsumo==1.27.1 sumo-data==1.29.0.1 traci==1.29.0 sumolib==1.29.0
export SUMO_HOME="$(python -c 'import pathlib, sumo; print(pathlib.Path(sumo.__file__).parent)')"
netconvert --version
python -m pytest -q tests/test_sumo_signal_check.py
mkdir -p runs
python -m scripts.smart_transport.sumo_signal_check --workers 3 --count 128 --output runs/sumo_recheck.json
python -m scripts.smart_transport.sumo_signal_check --workers 3 --count 128 --positions --output runs/positions.json
python -m scripts.smart_transport.report_sumo_signal --slots runs/sumo_recheck.json --positions runs/positions.json --output runs/sumo_report
python -m scripts.smart_transport.sumo_signal_check --profiles tidal overload --first-seed 2000 --count 128 --workers 3 --output runs/confirm_slot.json
python -m scripts.smart_transport.sumo_signal_check --profiles tidal overload --first-seed 2000 --count 128 --workers 3 --positions --output runs/confirm_position.json
python -m scripts.smart_transport.report_sumo_signal --slots runs/confirm_slot.json --positions runs/confirm_position.json --output runs/confirm_report
```

The [first SUMO run](SIGNAL_SUMO.md) uses the first 128 FIFO seeds. The [follow-up](SIGNAL_SUMO_CONFIRM.md) repeats two profiles chosen after inspecting the initial results with fresh seeds 2000–2127 and unchanged parameters. Both use the same generated geometry. This checks sampling variability within that network. Transfer to a different junction remains open.

For the position variant, tidal changes averaged −0.038 s in the follow-up, with 112 ties and a 95% interval spanning zero. Under high demand the corresponding change was −4.716 s. Fixed timing still achieved 30.87 s versus 40.05 s with the new rule. Delay here equals SUMO timeLoss plus departDelay. Its absolute magnitude is not comparable with FIFO waiting. The high-demand label comes from the FIFO design.

Each seed has equal weight. Intervals resample paired seeds 4,000 times and apply separately to each comparison. They do not correct for testing several profiles or quantify uncertainty in simulator assumptions. The fusion inputs are simulated. No camera detector, live roadside equipment or field controller was evaluated here.
