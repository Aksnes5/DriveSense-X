# Modern vision upstream audit

The five locked source receipts and native licenses were verified locally. RF-DETR, DINOv2 and MOTIP use SHA-256-verified archives. DINOv3 and SAM 2 use scoped exports from exact Git commits. Source copies stay outside project Git. [Source lock](../upstream.lock.json)

| Source | Review scope | Code and weights |
| --- | --- | --- |
| RF-DETR 1.12.1 | Windowed DINOv2 backbone, learned detection queries, multi-scale projections, deformable decoder, native training, batched prediction and export | Apache-2.0 open code. Checkpoint terms depend on model. RF-DETR Plus is separately distributed and excluded. |
| DINOv2 | ViT CLS, patch and variant register tokens, dense features and positional interpolation | Apache-2.0 code. Obtain compatible local weights separately. |
| DINOv3 | ViT CLS, register tokens, patch and dense features, spatial constraints, and ConvNeXt availability upstream | Terms in Meta's DINOv3 License apply to DINO Materials. Use authorized local weights. |
| SAM 2 | Video state, streaming memory attention, object prompts, propagation, CPU offload and per-object state | Apache-2.0 code. Verify the selected artifact terms separately. |
| MOTIP | Trajectory-conditioned ID classification and raw track history | Apache-2.0 code. Source reference for temporal identity modeling. |

The candidate Linux stack pins Transformers `5.1.0` within RF-DETR's declared `>=5.1,<6` range. The pin exposes DINOv3 ViT layers, register tokens, and hidden-state capture. Runtime ABI, precision and model-export compatibility are server checks. [RF-DETR release](https://github.com/roboflow/rf-detr/releases/tag/1.12.1) · [Transformers DINOv3 source](https://github.com/huggingface/transformers/blob/v5.1.0/src/transformers/models/dinov3_vit/modeling_dinov3_vit.py)

MOTIP learns association as identity prediction. MeMOTR attends to long-term history. MOTR propagates track queries and trains the tracking system end to end. DriveSense uses these designs as references for a separable attention association head in a tracking-by-detection pipeline. [MOTIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Gao_Multiple_Object_Tracking_as_ID_Prediction_CVPR_2025_paper.pdf) · [MeMOTR](https://arxiv.org/abs/2307.15700) · [MOTR](https://arxiv.org/abs/2105.03247)
