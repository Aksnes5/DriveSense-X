# Pre-server engineering audit

Baseline `c444aaa251bf81b19e2c440873dbd20c60a13438`. The Windows review used source inspection, synthetic frames and detector doubles. The components below retain `SERVER_VALIDATION_PENDING` for real model and CUDA checks.

| Area | V1 finding | V1.1 contract |
| --- | --- | --- |
| E0 | Shared detections were optional and the base config could leak appearance settings into a baseline. | BoxMOT cells share a detector cache and select native ReID or geometry explicitly. Original QDTrack retains its own detector. |
| E1 | Detector changes could be mixed with learned tracking changes. | Tracking comparisons use an explicit IoU control. Detection AP records each detector identity independently. |
| E2 | Missing encoder meant an appearance cell could measure geometry. | Require a completed training checkpoint or explicit frozen pretrained reference and observed encoded crops. |
| E3 | Memory cells could run with no embeddings. | Cache, encoder, matching policy and full extraction stay fixed while memory changes. |
| E4 | Learned association could silently use a heuristic. | The learned checkpoint must match feature order, appearance SHA and the sealed split policy. The high stage must score real candidates. The low-confidence stage remains explicitly IoU. |
| E5 | Scheduling could run without an encoder, and replay was reported as wall FPS. | Require actual extraction, report replay separately and use fixed online controls for detector execution comparisons. |
| E6 | Frame stride changes the evaluation problem. | Predictions and ground truth share the requested timeline. Perturbations and stride remain visible in provenance. |
| E7 | Forecast resume accepted changed sampling, seed, learning rate and precision. | Check those settings against the checkpoint. Evaluate image-plane predictions with identical windows and stride. |
| E8 | Exported inference could activate another precision or CUDA provider. | Check the actual backend, precision and device. Use a separate export parity gate. |
| E9 | The full cell inherited a null encoder and uncertain ablation defaults. | Full and ablation cells share detector and encoder identities. Full requires adaptive association, diversity memory and selective extraction. |

## Deep-learning paths

| Path | Reviewed contract and server test |
| --- | --- |
| YOLO | Local PT weights, RGB-to-BGR prediction, float image batches with indexed class/xywh supervision. Resume requires unstripped optimizer and epoch. Gate exercises prediction and training loss backward. |
| RT-DETR | Local PT adapter and forward detection output. |
| ResNet-50 and QD-inspired | ImageNet-normalized RGB, classifier removed, linear or MLP projection and float32 unit embeddings. Validate output shape and gradients. |
| OSNet | H×W 256×128 default, public torchreid model interface and local state without classifier. Validate actual forward and backward. |
| ViT-B/16 | Square, patch-divisible input, projection and last encoder block fine-tuning. Validate configured shape and gradients. |
| DINOv2 | Local backbone or serialized architecture config, patch-divisible dimensions, CLS features, frozen/projection/partial/adapter behavior. Frozen gate checks trainable parameters are absent. |
| Contrastive and triplet | Aligned label/tensor devices and anchors with both positives and negatives. Exercise both backward paths independently. |
| Learned matcher | Exact feature order, one probability per candidate, normalized feature domain and bound appearance identity. Test BCE gradients and checkpoint scoring. |
| GRU, LSTM and Transformer | N×history×2 input and N×horizon×2 output. Check shape, device, gradients and optional loaded forecast inference. |
| Checkpoint resume | Restore model, optimizer and scaler and advance the epoch on synthetic batches using the real training loop. |
| ONNX and TensorRT | Forward parity against the PT counterpart. Detector gates compare actual classes, box overlap and confidence. The appearance gate compares encoded vectors with the exact reference checkpoint. |

CUDA timing synchronizes detector, tracking and forecast work. Ready-to-result latency begins after decode and preprocessing. Setup and cold detector loading are measured separately. Resource snapshots do not reserve GPU time.

[Ultralytics trainer](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/engine/trainer.py) · [Ultralytics backend](https://github.com/ultralytics/ultralytics/blob/v8.3.203/ultralytics/nn/autobackend.py) · [Torchvision ViT-B/16](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.vit_b_16.html) · [Transformers DINOv2](https://huggingface.co/docs/transformers/v4.55.4/model_doc/dinov2)
