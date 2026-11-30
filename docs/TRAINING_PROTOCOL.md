# Training protocol

Create isolated environments as specified in the [server handoff](SERVER_HANDOFF.md). The examples assume Bash variables `RAW` and `PREP` from that page and a local `weights/` directory. All commands use local data and model artifacts. Store the input manifests, logs and checkpoints with each run.

## Detection

~~~bash
python -m drivesense train-detector --data "$PREP/yolo-bdd100k/data.yaml" \
  --weights weights/yolo11n.pt --output runs/yolo-bdd --epochs 50 \
  --resolution 640 --batch 16 --nominal-batch 64 --workers 4 --freeze 0
~~~

The Ultralytics training entry supports local `--resume runs/yolo-bdd/weights/last.pt`, a prefix of frozen layers, AMP, deterministic seeds and allocator size limits. `--nominal-batch` controls the nominal accumulation target. When enabling CUDA AMP, make the Ultralytics probe `yolo11n.pt` available in the current directory. The trainer can resume a checkpoint with an adjusted batch, resolution or device.

## Appearance

~~~bash
python -m drivesense.learning train-appearance --root "$RAW" --index "$PREP/reid-train.jsonl" \
  --output runs/appearance-qd-crop --backbone qd-crop --device cuda:0 \
  --epochs 20 --identities-per-batch 16 --accumulate 2 --workers 4 --seed 19 --amp
python -m drivesense.learning index-val --root "$RAW" --output "$PREP/reid-val.jsonl"
python -m drivesense.learning eval-reid --root "$RAW" --index "$PREP/reid-val.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 --output artifacts/reid.json
~~~

The backbone choices are ResNet-50, OSNet, ViT-B/16, DINOv2 and the QDTrack-inspired ResNet crop encoder. DINOv2 requires a local Transformers model directory at initialization. Use `init-appearance --backbone dinov2 --mode frozen --backbone-path …` for a frozen reference checkpoint. Projection, partial and adapter modes use `train-appearance`. Query/gallery retrieval uses cross-frame identity and validation data. The optional embedding export writes a standalone NPZ linked to its index and checkpoint.

The crop objective combines supervised contrastive and batch-hard triplet terms. Training samples same-identity frames at configured gaps, balances identities within batches and applies appearance augmentations. A completed epoch produces a resumable model and optimizer checkpoint. Larger settings should be started after checking device memory. If a training stage reports CUDA OOM, use its latest completed checkpoint with a reduced batch.

## Matching and forecasting

~~~bash
python -m drivesense.learning build-association --root "$RAW" --index "$PREP/reid-train.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 --output artifacts/association-train.npz
python -m drivesense.learning train-association --input artifacts/association-train.npz \
  --output runs/association --device cuda:0 --epochs 10 --amp
python -m drivesense.learning build-association --root "$RAW" --index "$PREP/reid-val.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 \
  --split val --output artifacts/association-val.npz
python -m drivesense.learning eval-association --input artifacts/association-val.npz \
  --checkpoint runs/association/last.pt --device cuda:0 --output artifacts/association-val.json

python -m drivesense train-forecast --method gru --index "$PREP/reid-train.jsonl" \
  --output runs/forecast-gru --device cuda:0 --epochs 10 --amp
python -m drivesense evaluate-forecast --index "$PREP/reid-val.jsonl" \
  --checkpoint runs/forecast-gru/last.pt --device cuda:0 --output artifacts/forecast-gru.json
~~~

Association candidate generation encodes crops using one fixed checkpoint. It perturbs annotated boxes and confidence with a fixed seed and derives targets from known video-local IDs. Hard negatives compete within each matching candidate group. When integrating a trained matcher, use the corresponding appearance checkpoint and confirm its digest. Forecasting consumes uniformly sampled pixel-center displacements. The training command accepts `--method transformer` and `--resume`. Validation uses a separate index.
