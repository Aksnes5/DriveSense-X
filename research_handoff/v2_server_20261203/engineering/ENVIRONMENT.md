# Server environment and provenance

## Hardware / system

- NVIDIA RTX A6000 48 GB, UUID `GPU-66d83fcc-2695-33a7-33aa-af30b7e3d26d`
- Driver 580.178.04 (CUDA 13.0 capable), CUDA toolkits 12.4/12.8 installed
- 32 CPU threads, 93 GiB RAM
- Ubuntu 24.04.4 LTS, kernel 6.8.0-149-generic
- Data disk: 7.3 TB ext4 (3.8 TB free at delivery), root 3.6 TB

## Software

- Python 3.12.3 venv at `repo/.venv` (uv-managed)
- torch 2.8.0+cu128, torchvision 0.23.0+cu128, triton 3.4.0
- transformers 5.1.0, ultralytics 8.3.203, BoxMOT 25.0.0 (pinned source),
  TrackEval 1.0.dev1 (pinned source), numpy 2.2.6, scipy 1.15.3,
  protobuf 6.33.6, opencv 4.12.0.88
- `uv pip check`: 100 packages compatible
- Full frozen pip list: `pip-freeze.txt`
- `nvidia-smi`: `nvidia-smi.txt`

## Code

- Frozen commit: `2aba0df75d2bc15535af84fb92337dca9423fd35` (2026-12-02 22:55:40 +0800)
- Fix branch `server-fixes-2aba0df`:
  - `9cfdaf7` — `digest_file` accepts str paths (association mining config)
  - `454f8a4` — V2 CLI prints Path values (training result serialization)
- Regression test file `tests/test_server_fixes.py`; full suite 554 passed, 0 skipped
- Effective HEAD recorded in `GIT_LOG.txt`

## Data provenance

- BDD100K MOT2020: official archives re-hosted at
  `hf-mirror.com/datasets/mrhwl123/BDD100kMOT` (README points at the official
  Berkeley server). Every ZIP verified against the official MD5 published with
  it; labels MD5 `6be40e0ca56a83ddeba2ed6bff50f9e6`. `dl.cv.ethz.ch` no longer
  resolves; the official host measured 16–50 KB/s and could not move 47 GB.
- BDD100K DET keyframes/labels: `bdd100k_images_100k.zip` and
  `bdd100k_labels.zip` from the official Berkeley mirror (100,000 images,
  70k/10k per-image label JSONs consolidated into `labels/det_20/`).
- Drivable maps: `bdd100k_drivable_maps.zip` from the same mirror (80,000 id
  masks, renamed to `labels/drivable/masks/{train,val}/<keyframe>.png`).
- BDD100K licence: non-commercial research use per the BDD100K licence; model
  weights DINOv2 Apache-2.0, YOLO11n AGPL-3.0 (research use disclosed),
  BoxMOT AGPL-3.0, TrackEval MIT.

## Key hashes

See `asset-digests.json` (data manifests, split policy, caches and pins,
checkpoints, cost table, final seal, road artifacts, casebook). Final seal
SHA-256: `ec6ed8bf4305a3684bf0285bc9756e2fae1172568d641f263e0feb9fa9aa47d9`.

## Reproduction order (high level)

1. `python -m drivesense doctor --require-cuda`; full pytest.
2. Fetch/verify MOT archives, unpack, verify, `make-sequence-policy` (seed 19,
   0.5), export ReID train/dev indexes.
3. Cache V2 over train/val with the fixed YOLO config.
4. Train appearance projection (DINOv2, 10 epochs).
5. D1 association NPZ/training/evaluation; V2 temporal mining/training/audit;
   motion mining/training/audit; value mining/training/audit.
6. Dev cached runs, cost capture, crop scheduling and searches.
7. Paced reference and final-system runs; road episodes/service/failure.
8. Road index/patches/head/audit/context (official sequence policy).
9. Final seal (`experiment-plan --seal-final`), then sealed final evaluation.
All steps and exact commands are recorded in `TASK_PLAN.json` and
`PROGRESS.md`; every state transition, retry and fix is in
`artifacts/server_execution/watchdog/RECOVERY_HISTORY.jsonl`.
