# Reproducibility guide

This guide describes how the server results can be re-derived from the frozen
code, the recorded configurations and the original data. It does **not** instruct
the reviewer to re-run the GPU experiments during this handoff round; the server
workspace keeps the large assets for an authorized re-execution.

## 1. Code

```bash
git clone https://github.com/Aksnes5/DriveSense-X.git
cd DriveSense-X
git checkout server/v2-final-delivery-20261203
git rev-parse HEAD        # expected 454f8a4bbf1275e0fa6af3874a6c264409747136
```

Frozen baseline for diff review: `2aba0df75d2bc15535af84fb92337dca9423fd35`.
`git diff 2aba0df..454f8a4` contains exactly the two documented fixes
(`SOURCE_CHANGE_REPORT.md`).

## 2. Environment

See `engineering/ENVIRONMENT.md` and `engineering/pip-freeze.txt`.

- Python 3.12.3 venv, torch 2.8.0+cu128, torchvision 0.23.0+cu128
- transformers 5.1.0, ultralytics 8.3.203, BoxMOT 25.0.0, TrackEval 1.0.dev1
- NVIDIA RTX A6000 48 GB, driver 580.178.04
- GPU UUID `GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`

Install (server, isolated `repo/.venv`):

```bash
uv venv --python 3.12 repo/.venv
uv pip install --python repo/.venv/bin/python torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python repo/.venv/bin/python -r repo/requirements-a6000.txt
uv pip install --python repo/.venv/bin/python -e repo
uv pip install --python repo/.venv/bin/python repo/third_party/sources/trackeval
```

`requirements-v1_2-a6000.txt` adds transformers 5.1.0 and protobuf < 7.

## 3. Data

Official BDD100K MOT2020 archives are **not redistributed** here. The server
workspace holds them at `data/archives` and the extracted tree at
`data/raw/bdd100k`; every archive was verified against the official MD5
(`data/archives/bdd-mot-fetch-receipt.json`), labels MD5
`6be40e0ca56a83ddeba2ed6bff50f9e6`. `dl.cv.ethz.ch` no longer resolves; the
mirror used (`hf-mirror.com/datasets/mrhwl123/BDD100kMOT`) is a re-host whose
README points at the official Berkeley server. All exact digests are in
`engineering/` and `asset_manifests/`.

Preparation (commands are also task entries in `engineering/TASK_PLAN.json`):

```bash
python -m drivesense.datasets unpack --profile mot \
  --sources ../data/bdd100k.sources.local.json --archives ../data/archives \
  --root ../data/raw/bdd100k
python -m drivesense.datasets verify --root ../data/raw/bdd100k --task mot \
  --output ../data/prepared/bdd100k-2020-mot.manifest.json
python -m drivesense make-sequence-policy --root ../data/raw/bdd100k \
  --output ../data/prepared/sequence-policy.json          # seed 19, fraction 0.5
python -m drivesense.datasets export-reid --root ../data/raw/bdd100k \
  --output ../data/prepared/reid-train.jsonl
python -m drivesense.learning index-val --root ../data/raw/bdd100k \
  --output ../data/prepared/reid-dev.jsonl \
  --split-policy ../data/prepared/sequence-policy.json --evaluation-role development
```

The split is 1400 train / 100 development / 100 final, disjoint by video.
Cache V2 is generated with `configs/mot.local.json` (fixed YOLO11n, batch 1,
5 Hz) and pinned with `.pin.json`; the cache contract includes the source name,
detector options, precision, seed, batch size and preprocessing, so a cache can
only be reused by a matching config.

## 4. Configuration map

| Purpose | File |
|---|---|
| Fixed detector + frozen appearance | `configurations/mot.local.json` |
| Trained appearance (full scheduler) | `configurations/mot.trained.local.json` |
| Selective mining fallback | `configurations/mot.trained.selective.local.json` |
| V2 crop policies / paced final | `configurations/mot.trained.crops.local.json` |
| Demo rendering profiles | `configurations/demo.baseline.local.json`, `demo.adaptive.local.json` |
| Experiment matrices | `configurations/matrices/*.json` |
| Final seal plan and case configs | `configurations/final-seal-plan.json`, `final-crops-value.config.json`, `final-paced-v2-200.config.json` |
| Split and registered subsets | `configurations/sequence-policy.json`, `training-subsets.json` |

All numeric results are in `ALL_RESULTS.csv` / `ALL_RESULTS.json`; each row names
the source `result_path`. TrackEval per-class metrics are in
`metrics/dev/*/*.mot.json` and `final_seal/*.mot.json`.

## 5. Experiment stages (mapping to TASK_PLAN)

| Stage | Tasks | Notes |
|---|---|---|
| S0 | environment, pinned upstream, pytest, synthetic smokes | 554 passed; synthetic evidence only |
| S1 | MOT fetch/unpack/verify/policy/ReID, weights, keyframes/masks | data gates |
| S2 | caches, appearance projection, D1 NPZ/training, V2 temporal mining | fixed detector, real proposals |
| S3 | D1 dev evaluation, temporal dev, cost capture, core dev, paced reference | development comparisons |
| S4–S6 | value mining/training, motion, crops/search, road-wait diagnostics | seed 19/37/73 for value |
| S8–S11 | road service/episodes/failure/curve, semantics, demo videos | sealed final after S9 |
| S9 | sealed final evaluation | seal created before any final metric |

Each task entry in `engineering/TASK_PLAN.json` contains the exact command,
working directory, output artifact and dependency list;
`engineering/TASK_STATE.json` has status, attempts, exit code, timestamps and
failure reasons for all 97 tasks. `reports/PROGRESS.md` is the chronological
evidence log including every retry and fix.

## 6. Large or restricted assets

Files that exceed the public-repository budget or carry restricted BDD imagery
are **not** in this tree. `LARGE_ASSET_MANIFEST.json` lists each server path,
size, licence status, whether it is needed for independent review and how to
obtain it by authorized private transfer. This includes:

- raw BDD100K data and archives,
- detection caches and mining NPZ files,
- model weights/checkpoints,
- per-frame tracker tracks (```*.tracks.jsonl```),
- full paced/final per-event results beyond the compact summaries,
- road patch arrays and per-frame road probability arrays,
- the three real road comparison videos (BDD imagery).

The compact summaries committed here are generated from those files and keep the
denominators, per-class metrics, latency/queue counts and attribution counts.

## 7. Verification shortcuts

```bash
# handoff file integrity
sha256sum -c checksums.sha256

# cross-check a headline number
python - <<'PY'
import json,csv
r=json.load(open('final_seal/crops-value.mot.json'))['metrics']['HUMAN']
print(r)
PY

# code provenance
git log --oneline 2aba0df..HEAD
```

## 8. Caveats an independent run must respect

- The final seal (`final_seal/final-seal.json`, SHA
  `ec6ed8bf4305a3684bf0285bc9756e2fae1172568d641f263e0feb9fa9aa47d9`) was created
  before any final-split metric. Do not regenerate or edit it; the final results
  are the recorded ones.
- The cache contract binds the root seed (19); the seed 37/73 stability runs vary
  only the counterfactual mining/fit seed and keep the cache-bound evaluation
  config. They must not be described as fully independent pipeline seeds.
- The final split has a sealed evaluated configuration but **no separately
  sealed reference arm measured in exactly the same final-split run**. The final
  numbers are absolute; relative final-split improvement is not proven by them.
- 200 ms and 150 ms deadlines were not stressed by this dataset; the paced
  latency distributions are near 40–70 ms.
- BDD100K imagery may not be redistributed; the videos and raw frames stay on
  the server.
