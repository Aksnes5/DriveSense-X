# DriveSense-X V2 — server research handoff (2026-12-03)

This directory is the complete, machine-readable handoff of the DriveSense-X V2
server phase for independent scientific review on the Windows laptop. It is
committed on the branch `server/v2-final-delivery-20261203`, based on the frozen
commit plus two documented fixes. **No experiment was re-run and no GPU work was
performed during this packaging round.**

- Frozen approved commit: `2aba0df75d2bc15535af84fb92337dca9423fd35`
- Server effective commit: `454f8a4bbf1275e0fa6af3874a6c264409747136`
- Fixes: `9cfdaf7` (str path digest), `454f8a4` (V2 CLI Path stdout)
- Final seal SHA-256: `ec6ed8bf4305a3684bf0285bc9756e2fae1172568d641f263e0feb9fa9aa47d9`
- Task record: **97 tasks — 89 completed, 5 skipped-with-reason, 3 invalidated, 0 unfinished**

## Start here

| File | Purpose |
|---|---|
| `INDEPENDENT_REVIEW_GUIDE.md` | 18 review questions, evidence paths and open checks |
| `DRIVESENSE_X_V2_FINAL_RESEARCH_REPORT.md` (in `reports/`) | Full research report with every real result |
| `DRIVESENSE_X_V2_EXECUTIVE_SUMMARY.md` (in `reports/`) | 中文执行摘要 |
| `SOURCE_CHANGE_REPORT.md` | The two server fixes, their diffs, tests and impact analysis |
| `REPRODUCIBILITY_GUIDE.md` | Environment, data, configurations and re-derivation steps |
| `ALL_RESULTS.csv` / `ALL_RESULTS.json` | Every experiment row and audit record, machine-readable |
| `EXPERIMENT_INVENTORY.csv` | All 97 DAG tasks with status, deps, timestamps and reasons |
| `final_seal/` | Sealed plan, seal, per-case MOT/runtime/events for the held-out final split |
| `LARGE_ASSET_MANIFEST.json` | Server-only large/restricted assets, sizes, licence, retrieval |
| `HANDOFF_MANIFEST.json` / `checksums.sha256` | Integrity of every file in this tree |

## What is included

- `reports/`: final research report, Chinese executive summary, 66-case real road
  service casebook, delivery README, chronological progress log, resource actuals.
- `configurations/`: every detector/encoder/tracker/V2 config, working matrices,
  split policy, registered subsets, final seal plan and case configs.
- `metrics/`: per-experiment result JSONs and TrackEval per-class MOT JSONs.
- `training/`: appearance loss log, association/temporal/motion manifests and
  per-epoch logs, fitted value/motion model parameters.
- `evaluation/`: per-case runtime JSONs, frame counts, compact paced/final
  summaries generated from the large per-event files.
- `diagnostics/`: temporal/motion/value audits, measured cost capture and profile,
  real A6000 speed bench, road failure summary, road semantics, road service curve.
- `negative_results/`: the road-wait registered and exploratory experiments,
  paired crop-wait audit, wait-state evidence, and the failed aged-arm results.
- `final_seal/`: the unmodified seal created before final metrics, plus final
  MOT/runtime/events and the wait-effect pre-registration.
- `charts/`: 11 report figures and the two scripts that generate them from JSONs.
- `engineering/`: environment, pip freeze, Git log, pytest XML receipts, task plan
  and state, watchdog acceptance, data/model manifests and receipts.

## What is deliberately not in git

Raw BDD100K data, archives, detection caches, mining NPZ files, model weights,
checkpoints, per-frame tracker outputs, road patch/probability arrays beyond the
compact JSON, and the three real road videos (BDD imagery is not redistributable).
Each is listed in `LARGE_ASSET_MANIFEST.json` with server path, size, licence,
review necessity and retrieval method (authorized private transfer).

## Important honesty notes

- The final split has **no matched reference arm sealed in the same run**; final
  numbers are absolute, not a proven relative improvement.
- Seed 37/73 stability runs vary only the counterfactual mining/fit seed; the
  cache-bound evaluation configuration stays at seed 19.
- FP/FN counts were not emitted by the recorded TrackEval adapter and are `null`
  in `ALL_RESULTS.csv`, not zero.
- The road-wait rule never changed actual dispatch; the intervention/casebook
  branch was stopped as a negative result, not as an infrastructure failure.
- Manual/audit tasks without a process start time have `code_sha = null` in
  `EXPERIMENT_INVENTORY.csv`; experiment rows carry their actual run SHA
  (`454f8a4`, or `9cfdaf7` for the six core development cases).

## Obtaining the code and verifying

```bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
git checkout server/v2-final-delivery-20261203
git rev-parse HEAD
sha256sum -c research_handoff/v2_server_20261203/checksums.sha256
```

Then read `INDEPENDENT_REVIEW_GUIDE.md` before opening the reports, so that the
server's observations and the independent checks stay separate.
