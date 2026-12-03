# Phase 0B Server Asset Contract & Pinned Historical Digest Registry (V2)

- **Resolver**: `scripts/phase0b/resolve_server_assets.py` (`drivesense-v2_1-asset-resolver-v2`)
- **Default Pinned Historical Digest Contract**: `configs/phase0b/historical_asset_digests.json`
- **Historical Provenance Source**: `research_handoff/v2_server_20261203/` (`final-seal.json`, `metrics/association/*`, `metrics/dev/v2-temporal-r1/*`, `training/*` on branch `server/v2-final-delivery-20261203`, commit `62593ec035641135da428b3eae17867e8881fbb4`).

---

## 1. Mandatory Identity & Gating Rules

1. **Pinned Historical SHA-256 Enforcement by Default**: `resolve_server_assets.py` automatically loads `configs/phase0b/historical_asset_digests.json` unless `--allow-unpinned-synthetic` is passed (reserved strictly for local CPU synthetic tests; NEVER pass on the server).
2. **Fail-Closed on Mismatch or Ambiguity**:
   - SHA-256 mismatch -> `ASSET_SHA_MISMATCH`.
   - Multiple ambiguous candidate files found -> `ASSET_AMBIGUOUS`.
   - Missing file -> `ASSET_MISSING`.
   - **No silent fallback to alternative models**: `value_checkpoint` strictly resolves ONLY `runs/v2/value.json` (historical `value-rollout-immediate.json` fallback was permanently removed).
3. **Per-Task Asset Gating (Never Global Blocking)**:
   - A missing or mismatched optional/stage-specific asset blocks **only** the DAG tasks whose `required_assets` include that asset (`permanent_block_reason`).
   - Independent stages (`E00`, `E01A`, `E01B`, `E06`, unaffected arms in `E02–E05`, `E07`) continue cleanly.
   - `E08_scientific_synthesis` depends only on unblocked arms and flags missing arms as `INSUFFICIENT_EVIDENCE_MISSING_ARM`.
4. **Explicitly Unpinned Training NPZs (`UNPINNED_HISTORICAL_ASSET`)**:
   - `d1_train_npz` and `v2_temporal_train_npz` did not have their own SHA-256s recorded directly in `research_handoff/v2_server_20261203/` (the `4ed4d4a9...` digest in `metrics-assoc-*.json` corresponds to the dev NPZ).
   - They are explicitly marked `UNPINNED_HISTORICAL_ASSET` in `historical_asset_digests.json` and are verified at runtime in `scripts/phase0b/prepare_calibration_sidecars.py` against the checkpoint's embedded `data_sha256` field (when present).

---

## 2. Pinned Historical SHA-256 Registry (`configs/phase0b/historical_asset_digests.json`)

| Asset Key | Canonical Relative Path under `<ASSET_ROOT>` | Required / Optional | Pinned Historical SHA-256 / Policy |
|---|---|---|---|
| `detector_weights` | `weights/yolo11n.pt` | Required (`E07A`) | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `encoder_checkpoint` | `weights/dinov2_vits14.pth` | Required (`E02–E05` app arms) | `d1e05585acf50e2b1b7d7fd92e2a512d708b26376cf398d8589a479e99e1c04c` |
| `d1_bce_checkpoint` | `runs/v2/association_bce.pt` | Required (`E01C`, `E03` BCE) | `afdc7409bc3f2d7376d7407aa2f5889772720414db33048750fb4d50590a7811` |
| `d1_rank_checkpoint` | `runs/v2/association_rank.pt` | Required (`E01C`, `E03` Rank) | `c7cc5c81ac6733365444b766f9356068b1c9ca35092e23107724c335052ad298` |
| `v2_window_checkpoint` | `runs/v2/temporal_window.pt` | Required (`E01C`, `E04`) | `5c87401be798d45d414461794bed9ac92a178ca6b3881614e531bf8d4f91fbad` |
| `motion_checkpoint` | `runs/v2/motion.pt` | Required (`E05` recovery) | `b501d6b65324ea8f91774a0db4f84f4f55d522b4be49afa6ed6ea5719206f783` |
| `value_checkpoint` | `runs/v2/value.json` (**ONLY**) | Optional (`e02-historical-value`) | `cfa718b82b636db6aa0e4b30564036436d199e821941d9542b5e56d7a038c56b` |
| `cost_profile` | `runs/v2/cost-profile.json` | Optional (`e02-historical-value`, `e02-fixed-count4-random`) | `4bf936218a47e5607c82ff343c3da62ebaa349b0f7e74f8e2b6a7326ba7012b3` |
| `mot_val_cache` | `cache/bdd_mot_val_yolo11n.cache.jsonl` | Required (`E01B`, `E02–E06`) | `8d1c5be57d2142560702913b6588cf2db4e44f5cc7da31a09d50b822f032df81` |
| `mot_val_cache_pin` | `cache/bdd_mot_val_yolo11n.cache.jsonl.pin.json` | Required (`E01B`, `E02–E05`) | `8c5aee2b71749a381f2c635186cc9b64e6b6a8546dd763ff152ec1667dd296aa` |
| `split_policy` | `splits/bdd100k_mot_split_policy.json` | Required (All splits) | `eae1e49c93cf7188f36dfc31a81e9c766332215d889b3012b2a3dd735c149a26` |
| `d1_train_manifest` | `runs/v2/data/d1_train.manifest.json` | Optional (`E01C`) | `5b13b5476d1d585f6d1e9b6e2f73d6ee50ab9e97d44a7d35a47734df29b1d3e2` |
| `v2_temporal_train_manifest` | `runs/v2/data/temporal_train.manifest.json` | Optional (`E01C`) | `e8cd68fea4934fb5759f8099f8ce7cc381b9647afc77494fe14d2f4a7c437ade` |
| `d1_train_npz` | `runs/v2/data/d1_train.npz` | Optional (`E01C`) | `UNPINNED_HISTORICAL_ASSET` (verified against checkpoint `data_sha256` at runtime) |
| `v2_temporal_train_npz` | `runs/v2/data/temporal_train.npz` | Required (`E01C` window) | `UNPINNED_HISTORICAL_ASSET` (verified against checkpoint `data_sha256` at runtime) |
| `bdd_root` / `bdd_mot_val_images` / `bdd_mot_val_gt` / `bdd_det_val_images` / `bdd_det_val_gt` | `data/raw/bdd100k/...` | Directory / dataset annotations | Structure & read-only schema verified (`E01A`, `E07_0`) |
| `historical_v2_tracks` | *(passed via `--overrides` if re-evaluating E00B)* | Optional (`E00B`) | Pre-checked by `E00B_verify_historical_tracks_dev_only` (zero `final` split sequences) |

---

## 3. Server Override Map Example (Without Editing Repository Files)

If any asset lives at a non-canonical path on the server, pass `--overrides /path/to/overrides.json` to `run_phase0b.py` or `launch_phase0b_linux.sh`:

```json
{
  "detector_weights": "/media/.../yolo11n.pt",
  "d1_bce_checkpoint": "/media/.../association_bce.pt",
  "historical_v2_tracks": "/media/.../runs/v2/dev/v2-temporal-r1/tracks.jsonl"
}
```
