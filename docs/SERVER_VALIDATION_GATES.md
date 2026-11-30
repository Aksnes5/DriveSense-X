# Server validation gates

Real checkpoints, CUDA and exported backends start at `SERVER_VALIDATION_PENDING`. Use the dedicated environment and run individual commands only on the approved GPU. Give each command a fresh report path. [Server handoff](SERVER_HANDOFF.md)

| Stage | Evidence |
| --- | --- |
| S0 | Dependencies, GPU identity and usage, storage, dataset manifest, frozen sequence policy. |
| S1 | Real model forward/backward, restore and advance a checkpoint, cache v2 and BoxMOT baselines. Run original QDTrack in its isolated environment. |
| S2 | YOLO, appearance and matcher checkpoints. Train-only indexes, separate development data and both proposal and jitter controls. |
| S3 | Shared-cache E3/E4 with evidence of encoded crops and learned candidate scores. |
| S4 | Cache replay for feature accounting. Live detection for latency, batch throughput and GPU memory. |
| S5 | Forecast tests, robustness with declared stride, frozen E9 configurations and final-only metrics. |

## Architecture, checkpoint and gradient gates

~~~bash
python -m drivesense.validation --list
for model in resnet osnet vit qd-crop metric-loss association gru lstm transformer resume; do
  python -m drivesense.validation --case "$model" --device cuda:0 \
    --output "artifacts/gates/$model.json" --execute || break
done
python -m drivesense.validation --case dinov2 --mode partial \
  --backbone-path "$DINO_LOCAL" --output artifacts/gates/dinov2-partial.json --execute
python -m drivesense.validation --case yolo --artifact weights/yolo11n.pt \
  --image "$ROAD_SMOKE_IMAGE" --output artifacts/gates/yolo.json --execute
python -m drivesense.validation --case rtdetr --artifact "$RTDETR_PT" \
  --image "$ROAD_SMOKE_IMAGE" --output artifacts/gates/rtdetr.json --execute
~~~

Optional `--artifact` checks the actual trained appearance, association or forecast checkpoint. Use `--mode projection|partial|adapter|frozen` and the appropriate local backbone to exercise each appearance variant. Frozen references, RT-DETR inference and deployed artifacts have forward-only gates. Trainable cases assert finite nonzero gradients; the metric-loss gate checks contrastive and triplet separately.

## Export parity

Use a representative local image where the PT reference produces detections. Keep weights, image size and class mapping fixed.

~~~bash
python -m drivesense export-appearance --weights runs/appearance-qd-crop/last.pt \
  --output weights/appearance.onnx
python -m drivesense.validation --case onnx-appearance --artifact weights/appearance.onnx \
  --reference runs/appearance-qd-crop/last.pt --output artifacts/gates/appearance-onnx.json --execute

python -m drivesense export-detector --format onnx --weights weights/yolo11n.pt \
  --resolution 320 --output weights/yolo11n.onnx
python -m drivesense.validation --case onnx-detector --artifact weights/yolo11n.onnx \
  --reference weights/yolo11n.pt --image "$ROAD_SMOKE_IMAGE" \
  --output artifacts/gates/detector-onnx.json --execute

python -m drivesense export-detector --format engine --weights weights/yolo11n.pt \
  --device cuda:0 --precision fp16 --resolution 320 --output weights/yolo11n.engine
python -m drivesense.validation --case tensorrt-detector --artifact weights/yolo11n.engine \
  --reference weights/yolo11n.pt --image "$ROAD_SMOKE_IMAGE" --precision fp16 \
  --output artifacts/gates/detector-engine.json --execute
~~~

## Resumable stage runner

Copy the [stage example](../configs/server.stages.example.json) to `configs/server.stages.local.json` and review paths, job dependencies and GPU flags. It assumes the documented BDD layout and local YOLO weights. Removing `--execute` prints the plan without launching work.

~~~bash
python -m drivesense.server_stages --plan configs/server.stages.local.json \
  --output artifacts/server/state --stage S0
python -m drivesense.server_stages --plan configs/server.stages.local.json \
  --output artifacts/server/state --stage S0 --gpu-index 0 --min-free-mib 12000 --execute
python -m drivesense.server_stages --plan configs/server.stages.local.json \
  --output artifacts/server/state --stage S2 --gpu-index 0 --min-free-mib 12000 --execute --retry-failed
~~~

Use `--execute` only with approval for that stage. The runner keeps UTC status, exit codes, GPU and storage snapshots, and one log per attempt. It skips passed jobs and continues independent jobs after failures. `--retry-failed` can choose `resume_argv` when its checkpoint exists. Use `{attempt}` for unique output paths. Changes to the plan require a fresh state directory. Before executing or resuming, confirm that the GPU is allocated to this project. The resource snapshot is not a reservation.
