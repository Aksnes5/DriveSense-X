"""Uncertainty-aware safe & eco-efficient motion planning (GLOSA + Conformal-IMM CBF)."""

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
from .cbf_qp_platoon_safety import (
    PlatoonCBFConfig,
    benchmark_cbf_qp_platoon_safety,
    simulate_platoon_safety,
    solve_cbf_qp_exact_kkt,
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
from .hybrid_astar_parking import (
    HybridAStarPlanner,
    OBB2D,
    VehicleGeometry,
    benchmark_hybrid_astar_curbside_dropoff,
    obb_intersects_obb,
)
from .ilqr_trajectory_opt import (
    ILQRConfig,
    KinematicBicycleILQR,
    benchmark_ilqr_closed_loop_disturbance,
    bicycle_step_and_jacobians,
)
from .mcts_belief_intersection import (
    LeftTurnConfig,
    benchmark_mcts_unprotected_left_turn,
    select_mcts_action,
)
from .mppi_stochastic_planner import (
    MPPIConfig,
    VectorizedBicycleMPPI,
    benchmark_mppi_urban_chicane,
)
from .multi_agent_cbs import (
    AIMConfig,
    CooperativeAIMCBS,
    VehicleArrival,
    benchmark_cooperative_aim_cbs,
    generate_intersection_arrivals,
)
from .nash_ibr_merge_game import (
    MergeGameConfig,
    benchmark_nash_ibr_highway_merge,
    solve_merge_game_instance,
)
from .risk_aware_pomdp import (
    CrosswalkPOMDPConfig,
    OccludedCrosswalkQMDP,
    benchmark_pomdp_occluded_crosswalk,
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
from .risk_sensitive_cvar_mpc import (
    CVaRMPCConfig,
    benchmark_cvar_risk_sensitive_mpc,
    compute_var_and_cvar,
    rockafellar_uryasev_variational_cvar,
)
from .scenario_fuzzer import (
    ODDBounds,
    run_sotif_stl_falsification,
)
from .stl_verifier import (
    Always,
    And,
    Eventually,
    Implies,
    Neg,
    Or,
    Predicate,
    STLFormula,
    Until,
    build_corridor_safety_specs,
    verify_planner_traces_stl,
    verify_tracks_jsonl_stl,
)
from .trajectory_mpc import (
    ConformalMPCConfig,
    RecedingHorizonConformalMPC,
    benchmark_mpc_vs_cbf_comfort,
)

__all__ = [
    "AIMConfig",
    "Always",
    "And",
    "BicycleNMPCConfig",
    "CBFConfig",
    "CLASS_SEVERITY_WEIGHT",
    "CVaRMPCConfig",
    "ConformalMPCConfig",
    "ConformalSafetyFilterCBF",
    "CooperativeAIMCBS",
    "CrosswalkPOMDPConfig",
    "CurvedRoadReference",
    "DynamicObstacle2D",
    "Eventually",
    "FrenetObstacle",
    "FrenetOptimalPlanner",
    "FrenetPlannerConfig",
    "GLOSAEcoAdvisor",
    "HybridAStarPlanner",
    "ILQRConfig",
    "Implies",
    "KinematicBicycleILQR",
    "KinematicBicycleNMPC",
    "LatticeTrajectorySelector",
    "LeftTurnConfig",
    "MPPIConfig",
    "MergeGameConfig",
    "Neg",
    "OBB2D",
    "ODDBounds",
    "OccludedCrosswalkQMDP",
    "Or",
    "PlatoonCBFConfig",
    "Predicate",
    "QuarticPolynomial",
    "QuinticPolynomial",
    "RSSParams",
    "RecedingHorizonConformalMPC",
    "SPaTPhaseWindow",
    "STLFormula",
    "Until",
    "VectorizedBicycleMPPI",
    "VehicleArrival",
    "VehicleGeometry",
    "audit_rss_safety_envelope",
    "benchmark_bicycle_nmpc_2d_avoidance",
    "benchmark_cbf_glosa_planning",
    "benchmark_cbf_qp_platoon_safety",
    "benchmark_cooperative_aim_cbs",
    "benchmark_cvar_risk_sensitive_mpc",
    "benchmark_frenet_optimal_lattice_curved_road",
    "benchmark_hybrid_astar_curbside_dropoff",
    "benchmark_ilqr_closed_loop_disturbance",
    "benchmark_mcts_unprotected_left_turn",
    "benchmark_mpc_vs_cbf_comfort",
    "benchmark_mppi_urban_chicane",
    "benchmark_nash_ibr_highway_merge",
    "benchmark_pomdp_occluded_crosswalk",
    "benchmark_unsignalized_intersection_game",
    "bicycle_step_and_jacobians",
    "build_corridor_safety_specs",
    "compute_probabilistic_risk_field",
    "compute_var_and_cvar",
    "generate_intersection_arrivals",
    "obb_intersects_obb",
    "rockafellar_uryasev_variational_cvar",
    "rss_safe_lateral_distance",
    "rss_safe_longitudinal_distance",
    "run_sotif_stl_falsification",
    "select_mcts_action",
    "simulate_platoon_safety",
    "solve_cbf_qp_exact_kkt",
    "solve_merge_game_instance",
    "verify_planner_traces_stl",
    "verify_tracks_jsonl_stl",
]
