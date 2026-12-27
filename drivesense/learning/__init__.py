"""Learned appearance descriptors, association calibration, and social trajectory prediction."""

from .appearance import load_appearance_encoder
from .association import load_association_scorer
from .bev_transformer_lift import (
    BEVCamera,
    BEVCrossAttentionHead,
    default_bev_cameras,
    run_bev_transformer_lift_benchmark,
    verify_bev_cross_attention_gradients,
)
from .detection_postproc_bench import (
    benchmark_box_regression_losses,
    benchmark_crowded_nms,
    benchmark_imbalanced_classification,
    box_loss_and_grad,
    diou_nms,
    greedy_nms,
    run_detection_postproc_benchmark,
    soft_nms,
    verify_box_loss_gradients,
    weighted_boxes_fusion,
)
from .ood_uncertainty_calibration import (
    TwoLayerPerceptionMLP,
    fit_temperature_scaling,
    run_ood_uncertainty_benchmark,
    verify_mlp_analytical_gradients,
)
from .transformer_trajectory_predictor import (
    SocialAttentionTrajectoryNet,
    SocialTransformerConfig,
    benchmark_social_attention_transformer,
)

__all__ = [
    "BEVCamera",
    "BEVCrossAttentionHead",
    "SocialAttentionTrajectoryNet",
    "SocialTransformerConfig",
    "TwoLayerPerceptionMLP",
    "benchmark_box_regression_losses",
    "benchmark_crowded_nms",
    "benchmark_imbalanced_classification",
    "benchmark_social_attention_transformer",
    "box_loss_and_grad",
    "default_bev_cameras",
    "diou_nms",
    "fit_temperature_scaling",
    "greedy_nms",
    "load_appearance_encoder",
    "load_association_scorer",
    "run_bev_transformer_lift_benchmark",
    "run_detection_postproc_benchmark",
    "run_ood_uncertainty_benchmark",
    "soft_nms",
    "verify_bev_cross_attention_gradients",
    "verify_box_loss_gradients",
    "verify_mlp_analytical_gradients",
    "weighted_boxes_fusion",
]
