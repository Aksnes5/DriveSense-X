"""Classical autonomous driving motion planning, trajectory sampling, and MPC tracking."""

from .bicycle_nmpc import (
    BicycleNMPCConfig,
    DynamicObstacle2D,
    KinematicBicycleNMPC,
    benchmark_bicycle_nmpc_2d_avoidance,
    benchmark_unsignalized_intersection_game,
)
from .cbf_glosa import (
    CBFConfig,
    ConformalSafetyFilterCBF,
    GLOSAEcoAdvisor,
    SPaTPhaseWindow,
    benchmark_cbf_glosa_planning,
)
from .frenet_lattice import (
    CurvedRoadReference,
    FrenetObstacle,
    FrenetOptimalPlanner,
    FrenetPlannerConfig,
    QuarticPolynomial,
    QuinticPolynomial,
    benchmark_frenet_optimal_lattice_curved_road,
)
from .grid_astar_navigator import (
    AStarPlanResult,
    plan_cost_aware_astar,
    run_grid_astar_navigation_benchmark,
    smooth_astar_path_cubic_spline,
)
from .hybrid_astar_parking import (
    HybridAStarPlanner,
    OBB2D,
    VehicleGeometry,
    benchmark_hybrid_astar_curbside_dropoff,
    obb_intersects_obb,
)
from .path_tracking_control import (
    DiscreteLQRLateralController,
    PurePursuitController,
    StanleyController,
    VehicleControlParams,
    benchmark_lateral_path_tracking,
    build_curved_overtake_reference,
)
from .risk_field import (
    CLASS_SEVERITY_WEIGHT,
    LatticeTrajectorySelector,
    RSSParams,
    audit_rss_safety_envelope,
    compute_probabilistic_risk_field,
    rss_safe_lateral_distance,
    rss_safe_longitudinal_distance,
)
from .trajectory_mpc import (
    ConformalMPCConfig,
    RecedingHorizonConformalMPC,
    benchmark_mpc_vs_cbf_comfort,
)

__all__ = [
    "AStarPlanResult",
    "BicycleNMPCConfig",
    "CBFConfig",
    "CLASS_SEVERITY_WEIGHT",
    "ConformalMPCConfig",
    "ConformalSafetyFilterCBF",
    "CurvedRoadReference",
    "DiscreteLQRLateralController",
    "DynamicObstacle2D",
    "FrenetObstacle",
    "FrenetOptimalPlanner",
    "FrenetPlannerConfig",
    "GLOSAEcoAdvisor",
    "HybridAStarPlanner",
    "KinematicBicycleNMPC",
    "LatticeTrajectorySelector",
    "OBB2D",
    "PurePursuitController",
    "QuarticPolynomial",
    "QuinticPolynomial",
    "RSSParams",
    "RecedingHorizonConformalMPC",
    "SPaTPhaseWindow",
    "StanleyController",
    "VehicleControlParams",
    "VehicleGeometry",
    "audit_rss_safety_envelope",
    "benchmark_bicycle_nmpc_2d_avoidance",
    "benchmark_cbf_glosa_planning",
    "benchmark_frenet_optimal_lattice_curved_road",
    "benchmark_hybrid_astar_curbside_dropoff",
    "benchmark_lateral_path_tracking",
    "benchmark_mpc_vs_cbf_comfort",
    "benchmark_unsignalized_intersection_game",
    "build_curved_overtake_reference",
    "compute_probabilistic_risk_field",
    "obb_intersects_obb",
    "plan_cost_aware_astar",
    "rss_safe_lateral_distance",
    "rss_safe_longitudinal_distance",
    "run_grid_astar_navigation_benchmark",
    "smooth_astar_path_cubic_spline",
]
