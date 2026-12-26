"""Multi-sensor coordinate geometry and zero-oracle cooperative tracking."""

from .calibration_online import (
    OnlineExtrinsicAligner,
    SE2AlignmentResult,
    benchmark_extrinsic_drift_recovery,
    estimate_se2_irls,
    estimate_se2_kabsch,
)
from .extrinsics import (
    EgoOdometryTrack,
    HomographyFitResult,
    HomographyGroundProjector,
    SE2Pose,
    fit_homography_dlt,
    fit_homography_ransac,
    project_image_to_ground_cov,
    rotate_covariance_2d,
)
from .fusion_tracker import (
    CooperativeConfig,
    CooperativeFusionTracker,
    CooperativeMetrics,
    GlobalTrackState,
    SensorTrackObservation,
    evaluate_multi_rsu_corridor_handoff,
    evaluate_zero_oracle_v2i,
    run_zero_oracle_bandwidth_benchmark,
)

__all__ = [
    "CooperativeConfig",
    "CooperativeFusionTracker",
    "CooperativeMetrics",
    "EgoOdometryTrack",
    "GlobalTrackState",
    "HomographyFitResult",
    "HomographyGroundProjector",
    "OnlineExtrinsicAligner",
    "SE2AlignmentResult",
    "SE2Pose",
    "SensorTrackObservation",
    "benchmark_extrinsic_drift_recovery",
    "estimate_se2_irls",
    "estimate_se2_kabsch",
    "evaluate_multi_rsu_corridor_handoff",
    "evaluate_zero_oracle_v2i",
    "fit_homography_dlt",
    "fit_homography_ransac",
    "project_image_to_ground_cov",
    "rotate_covariance_2d",
    "run_zero_oracle_bandwidth_benchmark",
]
