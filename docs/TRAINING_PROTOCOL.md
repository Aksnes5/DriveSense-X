# Training protocol

Create isolated environments as specified in the [server handoff](SERVER_HANDOFF.md). The examples assume Bash variables `RAW` and `PREP` from that page and a local `weights/` directory. All commands use local data and model artifacts. Store the input manifests, logs and checkpoints with each run.

## Detection

~~~bash
python -m drivesense train-detector --data "$PREP/yolo-bdd100k/data.yaml" \
  --weights weights/yolo11n.pt --output runs/yolo-bdd --epochs 50 \
  --split-policy "$POLICY" --resolution 640 --batch 16 --nominal-batch 64 --workers 4 --freeze 0
~~~

The Ultralytics entry supports frozen layers, AMP, deterministic seeds and allocator size limits. Use `--nominal-batch` for the nominal accumulation target. CUDA AMP expects the Ultralytics probe `yolo11n.pt` in the current directory. A resume requires an unstripped checkpoint containing optimizer and epoch state. An exported or final stripped weight file can initialize a fresh run. Use the same split policy at conversion and training time so that final MOT keyframes are excluded from DET validation.

## Appearance

~~~bash
python -m drivesense.learning train-appearance --root "$RAW" --index "$PREP/reid-train.jsonl" \
  --output runs/appearance-qd-crop --backbone qd-crop --device cuda:0 \
  --epochs 20 --identities-per-batch 16 --accumulate 2 --workers 4 --seed 19 --amp
python -m drivesense.learning index-val --root "$RAW" --output "$PREP/reid-dev.jsonl" \
  --split-policy "$POLICY" --evaluation-role development
python -m drivesense.learning eval-reid --root "$RAW" --index "$PREP/reid-dev.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 --output artifacts/reid.json
~~~

The backbone choices are ResNet-50, OSNet, ViT-B/16, DINOv2 and the QDTrack-inspired ResNet crop encoder. DINOv2 requires a local Transformers model directory at initialization. Use `init-appearance --backbone dinov2 --mode frozen --backbone-path …` for a frozen reference checkpoint. Projection, partial and adapter modes use `train-appearance`. Query/gallery retrieval uses cross-frame identity and validation data. The optional embedding export writes a standalone NPZ linked to its index and checkpoint.

The crop objective combines supervised contrastive and batch-hard triplet terms. Training samples same-identity frames at configured gaps, balances identities within batches and applies appearance augmentations. A completed epoch produces a resumable model and optimizer checkpoint. Larger settings should be started after checking device memory. If a training stage reports CUDA OOM, use its latest completed checkpoint with a reduced batch.

## Matching and forecasting

Create proposal caches for the official MOT train and val directories using one fixed detector configuration at the native frame rate. The commands below use the YOLO example. An RF-DETR evaluation can use the same mining entry point with matching fixed RF-DETR caches and configuration. Keep detector weights, class mapping, confidence and precision aligned across mining and evaluation. Bind the appearance encoder and projection through their checkpoint, and restrict mining and calibration to the registered training and development sequences. Cache creation hashes only detector artifacts, so it can precede appearance training.

~~~bash
for split in train val; do
  python -m drivesense cache-detections --config configs/mot.adaptive.example.json \
    --source-kind mot --source "$RAW/images/track/$split" --output "artifacts/mot-$split.cache.jsonl"
done
python -m drivesense.learning build-association --root "$RAW" --index "$PREP/reid-train.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 --output artifacts/association-train.npz \
  --detection-cache artifacts/mot-train.cache.jsonl --detector-config configs/mot.adaptive.example.json \
  --split-policy "$POLICY"
python -m drivesense.learning train-association --input artifacts/association-train.npz \
  --output runs/association --device cuda:0 --epochs 10 --amp
python -m drivesense.learning build-association --root "$RAW" --index "$PREP/reid-dev.jsonl" \
  --checkpoint runs/appearance-qd-crop/last.pt --device cuda:0 \
  --split val --output artifacts/association-dev.npz \
  --detection-cache artifacts/mot-val.cache.jsonl --detector-config configs/mot.adaptive.example.json \
  --split-policy "$POLICY"
python -m drivesense.learning eval-association --input artifacts/association-dev.npz \
  --checkpoint runs/association/last.pt --device cuda:0 --output artifacts/association-dev.json

python -m drivesense train-forecast --method gru --index "$PREP/reid-train.jsonl" \
  --output runs/forecast-gru --device cuda:0 --epochs 10 --amp
python -m drivesense evaluate-forecast --index "$PREP/reid-dev.jsonl" \
  --checkpoint runs/forecast-gru/last.pt --device cuda:0 --output artifacts/forecast-gru.json
~~~

Omit `--detection-cache` and `--detector-config` to mine the jittered ground-truth control with the same appearance weights and policy. Detector proposals are checked against BDD identity annotations. Crowd regions, competing assignments and contaminated histories cannot be used as positive or negative identity targets. The final split is excluded from development mining. Hard negatives are selected within a frame. For forecasting, use a separate development index with matched history and horizon. The training command also accepts `--method lstm`, `--method transformer` and `--resume`.

## V1.2 model and experiment artifacts

RF-DETR trains against the split-verified COCO conversion of BDD. RT-DETR fine-tunes through `train-detector --kind rtdetr`. A temporal association artifact binds the appearance checkpoint, mined data digest, split policy, token dimensions and architecture. The logistic router fits only paired fixed-model traces on a permitted non-final scope. During formal development and final evaluation, every learned path checks sequence isolation and actual module use. [RF-DETR](RF_DETR_INTEGRATION.md) · [Foundation features](FOUNDATION_MODEL_PROTOCOL.md) · [Temporal association](TEMPORAL_ATTENTION_ASSOCIATION.md)
