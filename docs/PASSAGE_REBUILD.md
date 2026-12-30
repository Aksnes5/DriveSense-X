# Rebuild the offline signal lab

The [mobile guide](PASSAGE_LAB_CN.md) links the offline ZIP, the underlying evidence ZIP and the separate local miss sweep. GitHub requires a signed-in session for downloads. The archived results remain in this repository after the downloads expire.

## Reference environment

The [verified build](https://github.com/Aksnes5/DriveSense-X/actions/runs/52631598705) used Linux, Python 3.12 and the following packages in an isolated environment. Run from the repository root. Keep the committed line endings because source checks compare the exact bytes.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 pytest==9.2.0 eclipse-sumo==1.27.1 libsumo==1.27.1 sumo-data==1.29.0.1 traci==1.29.0 sumolib==1.29.0
export SUMO_HOME="$(python -c 'import pathlib, sumo; print(pathlib.Path(sumo.__file__).parent)')"
netconvert --version
```

## Rebuild from saved evidence

Extract the evidence archive into `runs/evidence`. Its root contains folders including `check-overload`, `robustness-uneven`, `endurance-tidal` and `fixed-timing-control`. Use a fresh output directory. The default mode replays a single SUMO pair and validates existing results. It does not fill missing seeds.

```bash
python -m scripts.smart_transport.rebuild_passage_lab --evidence runs/evidence --output runs/release
```

Open `runs/release/DriveSenseX.html` in a browser. It needs no server. The two approaches are drawn horizontally for comparison. Each strip represents the last 80 m of a different incoming lane. The first 720 ticks are interactive. Waiting and loss statistics still include clearance. The smaller `compact.html` shows the first decision and short-study summaries without the complete replay.

### What happens if a check fails?

The builder verifies the source inventory, each raw timing trial, the selected green durations, the held-out summary and the generated timing report. It stages the release beside the requested output directory. A failed check removes the staging area. After restoring the affected evidence, retry with the same unused output path. Existing releases remain untouched.

The read-only path recognizes the source inventories of the [passage experiment](https://github.com/Aksnes5/DriveSense-X/actions/runs/52627019371) and [fixed timing experiment](https://github.com/Aksnes5/DriveSense-X/actions/runs/52627369184) at the reviewed code revision. The archive keeps its original checksums. Mixing source versions across studies fails validation. For a new simulation after a source change, use a fresh evidence directory. Resume requires an exact matching protocol.

## Regenerate when artifacts are unavailable

With the same environment, inspect the plan, then launch the six-profile study. This is a substantial CPU workload. The runner completes one stage at a time and reuses checksummed trials after interruption. The last step requires a fresh release directory, even when the evidence directory already contains resumable data.

```bash
python -m scripts.smart_transport.rebuild_passage_lab --simulate --dry-run --workers 4 --evidence runs/raw --output runs/new-release
python -m scripts.smart_transport.rebuild_passage_lab --simulate --workers 4 --evidence runs/raw --output runs/new-release
```

The [nine-level local miss experiment](PASSAGE_RELIABILITY.md) is independent of the main package. Run it separately.

```bash
python -m scripts.smart_transport.passage_reliability --workers 4 --output runs/reliability
```

## Checks

```bash
python -m pytest -q tests/test_passage*.py tests/test_replay_passage.py tests/test_sumo_signal_check.py tests/test_fixed_timing_control.py tests/test_rebuild_passage_lab.py tests/test_queue_audit.py tests/test_signal_evidence.py
python -m pip install playwright
python -m playwright install chromium
python -m scripts.smart_transport.check_passage_lab --bundle runs/release/DriveSenseX.html --captures runs/screens
```

The packaging checks read every paired trial, reconstruct demand totals by direction, verify both control and detector identities under known outage, repeat the first high-demand decision and compare regenerated results with the source summaries. The browser checks cover 320, 390, 720 and 1100 px, including all selectable profiles, metrics, conditions and replay ticks. They do not substitute for a field test or a physical device test.

## Evidence index

| Question | Source |
|---|---|
| Was the plan fixed before confirmation? | [Design commit](https://github.com/Aksnes5/DriveSense-X/commit/6ac22b90eb6a5335e55a1d7b9260e79e3248bed2) |
| How do the 512 pairs compare? | [Confirmation](PASSAGE_VALIDATION.md) |
| Are the measurements robust to faults? | [Stress](PASSAGE_FAULTS.md), [known outage](PASSAGE_OUTAGE.md) and [paired effects](PASSAGE_SENSITIVITY.md) |
| Does longer operation change service? | [30-minute trials](PASSAGE_ENDURANCE.md) |
| Does the control beat calibrated timing? | [Selected equal greens](PASSAGE_TIMING.md) |
| Which run produced each dataset? | [Passage](https://github.com/Aksnes5/DriveSense-X/actions/runs/52627019371), [timing](https://github.com/Aksnes5/DriveSense-X/actions/runs/52627369184), [reliability](https://github.com/Aksnes5/DriveSense-X/actions/runs/52631175513) |
