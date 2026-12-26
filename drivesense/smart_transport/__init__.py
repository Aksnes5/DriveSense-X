"""Smart Transportation extensions bridging DriveSense-X pixel-plane MOT to ITS systems.

Maps directly to core Intelligent Transportation Systems (ITS) pillars:
- Macroscopic/microscopic traffic flow theory (Edie's definitions, fundamental diagrams, LWR shockwaves)
- Road safety surrogate analytics (TTC, PET, DRAC, braking safety margin)
- Mobile sensing & V2I cooperative perception under communication latency, packet drop, and bandwidth limits
"""

from .safety_surrogates import (
    ConflictEvent,
    braking_stopping_distance,
    compute_drac,
    compute_ttc,
    evaluate_vru_conflicts,
)
from .signal_control import (
    IntersectionConfig,
    SignalControlMetrics,
    benchmark_signal_control_suite,
    simulate_signal_control,
)
from .traffic_flow import (
    BirdEyeProjector,
    EdieState,
    FundamentalDiagramFit,
    TrajectorySample,
    analyze_tracks_jsonl_its,
    edie_traffic_state,
    fit_greenshields_diagram,
    fit_triangular_diagram,
    lwr_shockwave_speed,
    project_tracks_jsonl_to_traffic_state,
    summarize_perception_bias,
)
from .v2i_coop import (
    ChannelProfile,
    CorridorSceneConfig,
    V2IPolicyResult,
    covariance_intersection_2d,
    evaluate_v2i_policy,
    run_bandwidth_sweep,
    run_channel_degradation_sweep,
    simulate_signalized_corridor,
)

__all__ = [
    "BirdEyeProjector",
    "ChannelProfile",
    "ConflictEvent",
    "CorridorSceneConfig",
    "EdieState",
    "FundamentalDiagramFit",
    "IntersectionConfig",
    "SignalControlMetrics",
    "TrajectorySample",
    "V2IPolicyResult",
    "analyze_tracks_jsonl_its",
    "benchmark_signal_control_suite",
    "braking_stopping_distance",
    "compute_drac",
    "compute_ttc",
    "covariance_intersection_2d",
    "edie_traffic_state",
    "evaluate_v2i_policy",
    "evaluate_vru_conflicts",
    "fit_greenshields_diagram",
    "fit_triangular_diagram",
    "lwr_shockwave_speed",
    "project_tracks_jsonl_to_traffic_state",
    "run_bandwidth_sweep",
    "run_channel_degradation_sweep",
    "simulate_signal_control",
    "simulate_signalized_corridor",
    "summarize_perception_bias",
]
