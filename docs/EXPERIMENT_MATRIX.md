# Experiment matrix

| Stage | Comparisons | Command path |
| --- | --- | --- |
| E0 | ByteTrack, BoT-SORT, OC-SORT, Deep OC-SORT, BoostTrack and original QDTrack | BoxMOT cases in `configs/experiments.v1.json`. QDTrack uses `drivesense.baselines qdtrack` with an isolated legacy environment. |
| E1 | COCO baseline and BDD fine-tuned detector, input resolutions and model sizes | `train-detector`, `cache-detections`, `evaluate-detection`. Use separate detector configs and caches. |
| E2 | ResNet, OSNet, ViT, frozen/learned DINOv2 and QD-inspired crop embeddings | `drivesense.learning` train/eval and `E2-*` cases. |
| E3 | Latest, EMA, FIFO, quality and diversity temporal memory | `E3-*` cases with a shared encoder and detection cache. |
| E4 | IoU, fixed fusion, heuristic fusion and learned association | `E4-*` cases. Use the appearance checkpoint used for association training. |
| E5 | Full, interval, reuse, ambiguity, explicit crop budget, detector batching and dynamic inference | `E5-*` cases. Use a cache for tracker work; use live detections for detector scheduling and wall-throughput measurements. |
| E6 | Original appearance, blur, downsampling, JPEG and sampled frames | `E6-*` cases and BDD detection attributes for real condition groups. |
| E7 | Constant velocity, Kalman, GRU and Transformer | `train-forecast` and `evaluate-forecast` with identical history, horizon and validation windows. |
| E8 | PyTorch FP32/FP16, ONNX Runtime/TensorRT, batch size | `export-detector`, `export-appearance` and `E8-*` cases with local artifacts. |
| E9 | Full model and one-at-a-time memory, association and scheduling ablations | `E9-*` cases with a fixed detector/encoder and fixed budget outside the variable under test. |

Select comparable subsets with repeated `--case` flags. The sample config leaves `encoder_checkpoint` empty to support the geometry smoke test. Set it before memory or appearance scheduler comparisons. The model paths in the matrix are explicit expected artifacts. The matrix command writes the resolved config for each run, including overrides, and writes results after each completed case.

~~~bash
python -m drivesense run-experiments --config configs/mot.local.json \
  --matrix configs/experiments.v1.json --case E3-ema --case E3-diversity \
  --cache artifacts/mot-val.detections.jsonl --source "$RAW/images/track/val" --source-kind mot \
  --ground-truth "$RAW/labels/box_track_20/val" --output artifacts/e3
~~~

Use separate artifact directories for repeated runs. For experiment comparisons, retain the dataset manifest, weights and cache digests, dependency snapshot, seed, CPU/GPU configuration, precision, and input frame selection. Treat QDTrack as a full-system baseline because it has its own detector.
