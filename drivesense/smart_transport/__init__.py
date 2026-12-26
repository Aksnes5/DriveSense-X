"""Smart Transportation extensions bridging DriveSense-X pixel-plane MOT to ITS systems.

Maps directly to core Intelligent Transportation Systems (ITS) pillars:
- Macroscopic/microscopic traffic flow theory (Edie's definitions, fundamental diagrams, LWR shockwaves)
- Road safety surrogate analytics (TTC, PET, DRAC, braking safety margin)
- Mobile sensing & V2I cooperative perception under communication latency, packet drop, and bandwidth limits
"""

from .arterial_network import (
    ArterialNetworkConfig,
    benchmark_arterial_coordination,
    simulate_arterial_coordination,
)
from .arz_pde import (
    ARZConfig,
    arz_equilibrium_speed,
    arz_pressure,
    arz_step,
    benchmark_arz_vs_ctm_hysteresis,
)
from .bike_scooter_rebalancing import (
    MicroMobilityStation,
    benchmark_micromobility_lp_rebalancing,
    build_feeder_micromobility_network,
    compute_optimal_target_inventories,
    solve_min_cost_rebalancing_lp,
)
from .bus_bunching_control import (
    BusLoopConfig,
    benchmark_bus_bunching_control,
    simulate_bus_corridor,
)
from .ctm_network import (
    CTMConfig,
    CTMEnsembleKalmanAssimilator,
    benchmark_ctm_enkf_incident_assimilation,
    ctm_cell_speeds_mps,
    ctm_corridor_travel_time_s,
    ctm_step,
)
from .curbside_pricing_auction import (
    CurbRequest,
    benchmark_curbside_vcg_allocation,
    run_vcg_curb_auction,
    solve_exact_knapsack_allocation,
    verify_vcg_dsic_truthfulness,
)
from .eco_driving_glosa_dp import (
    EcoCorridorConfig,
    benchmark_eco_driving_glosa_dp,
    is_signal_green,
    segment_energy_and_co2,
    simulate_rule_based_corridor,
    solve_bellman_dp_glosa,
)
from .emissions_and_ev import (
    EVPowertrainConfig,
    benchmark_eco_planning_emissions_and_ev,
    evaluate_trajectory_emissions_and_ev,
)
from .emergency_evacuation_routing import (
    UrbanGridLink,
    benchmark_emergency_evp_corridor,
    build_rush_hour_4x4_grid,
)
from .ev_charging_routing import (
    EVRoadLink,
    benchmark_ev_charging_and_routing,
    build_hilly_ev_corridor_graph,
    route_ev_fastest_naive,
    route_ev_rcsp_soc_aware,
)
from .gnn_traffic_predictor import (
    STDGCNConfig,
    SpatioTemporalDiffusionGCN,
    benchmark_st_dgcn_network_forecasting,
    build_directed_corridor_grid_graph,
)
from .multilane_microsim import (
    IDMParams,
    benchmark_cacc_string_stability,
    benchmark_multilane_mobil_bottleneck,
    idm_accel,
)
from .multimodal_transit_hub import (
    CorridorPolicy,
    benchmark_multimodal_maas_policies,
    solve_multimodal_nested_logit_equilibrium,
)
from .network_assignment import (
    ODDemand,
    RoadLink,
    UrbanRoadNetwork,
    benchmark_transit_signal_priority,
    benchmark_wardrop_network_assignment,
    build_braess_network,
    build_urban_grid_network,
    optimize_rsu_placement_submodular,
)
from .nsga2_corridor_pareto import (
    NSGA2Config,
    benchmark_nsga2_corridor_pareto,
    compute_hypervolume_3d,
    crowding_distance,
    evaluate_corridor_objectives,
    fast_non_dominated_sort,
    run_nsga2_corridor_optimization,
)
from .od_estimation import (
    benchmark_dynamic_od_estimation,
    build_logit_assignment_matrix,
    compute_geh_statistic,
    estimate_od_entropy_ipf,
    estimate_od_gls,
)
from .perimeter_mfd_control import (
    MFDPerimeterMPC,
    TwoRegionMFDConfig,
    benchmark_mfd_perimeter_control,
    mfd_production_vps,
    step_two_region_mfd,
)
from .ramp_metering_alinea import (
    FreewayRampConfig,
    benchmark_alinea_hero_ramp_metering,
    simulate_freeway_ramp_metering,
)
from .rl_signal_control import (
    RLSignalConfig,
    SafetyShieldedRLSignalAgent,
    benchmark_shielded_rl_signal_control,
)
from .shared_mobility import (
    AMoDConfig,
    benchmark_amod_fleet_dispatch,
    simulate_amod_dispatch,
)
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
from .stochastic_queue_control import (
    benchmark_stochastic_queueing_and_cav_variance,
    hcm_akcelik_control_delay_s,
    mg1_pollaczek_khinchine_wait_s,
    simulate_mg1_discrete_event,
    webster_optimal_cycle_s,
)
from .stochastic_dynamic_pricing_hot import (
    HOTCorridorConfig,
    benchmark_dynamic_hot_toll_pricing,
    simulate_hot_corridor,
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
from .traffic_incident_detection import (
    benchmark_traffic_incident_detection,
    detect_california_algo7,
    detect_ctm_residual_cusum,
    detect_mcmaster_catastrophe,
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
from .vrptw_last_mile_logistics import (
    CVRPTWInstance,
    benchmark_vrptw_logistics,
    generate_urban_cvrptw_instance,
    solve_greedy_nearest_feasible,
    solve_sa_inter_route_opt,
    solve_solomon_i1,
    verify_cvrptw_solution,
)
from .vsl_shockwave_control import (
    FreewayVSLConfig,
    benchmark_vsl_shockwave_control,
    simulate_freeway_vsl,
)

__all__ = [
    "AMoDConfig",
    "ARZConfig",
    "ArterialNetworkConfig",
    "BirdEyeProjector",
    "BusLoopConfig",
    "CTMConfig",
    "CTMEnsembleKalmanAssimilator",
    "CVRPTWInstance",
    "ChannelProfile",
    "ConflictEvent",
    "CorridorPolicy",
    "CorridorSceneConfig",
    "CurbRequest",
    "EVPowertrainConfig",
    "EVRoadLink",
    "EcoCorridorConfig",
    "EdieState",
    "FreewayRampConfig",
    "FreewayVSLConfig",
    "FundamentalDiagramFit",
    "HOTCorridorConfig",
    "IDMParams",
    "IntersectionConfig",
    "MFDPerimeterMPC",
    "MicroMobilityStation",
    "NSGA2Config",
    "ODDemand",
    "RLSignalConfig",
    "RoadLink",
    "STDGCNConfig",
    "SafetyShieldedRLSignalAgent",
    "SignalControlMetrics",
    "SpatioTemporalDiffusionGCN",
    "TrajectorySample",
    "TwoRegionMFDConfig",
    "UrbanGridLink",
    "UrbanRoadNetwork",
    "V2IPolicyResult",
    "analyze_tracks_jsonl_its",
    "arz_equilibrium_speed",
    "arz_pressure",
    "arz_step",
    "benchmark_alinea_hero_ramp_metering",
    "benchmark_amod_fleet_dispatch",
    "benchmark_arterial_coordination",
    "benchmark_arz_vs_ctm_hysteresis",
    "benchmark_bus_bunching_control",
    "benchmark_cacc_string_stability",
    "benchmark_ctm_enkf_incident_assimilation",
    "benchmark_curbside_vcg_allocation",
    "benchmark_dynamic_hot_toll_pricing",
    "benchmark_dynamic_od_estimation",
    "benchmark_eco_driving_glosa_dp",
    "benchmark_eco_planning_emissions_and_ev",
    "benchmark_emergency_evp_corridor",
    "benchmark_ev_charging_and_routing",
    "benchmark_mfd_perimeter_control",
    "benchmark_micromobility_lp_rebalancing",
    "benchmark_multilane_mobil_bottleneck",
    "benchmark_multimodal_maas_policies",
    "benchmark_nsga2_corridor_pareto",
    "benchmark_shielded_rl_signal_control",
    "benchmark_signal_control_suite",
    "benchmark_st_dgcn_network_forecasting",
    "benchmark_stochastic_queueing_and_cav_variance",
    "benchmark_traffic_incident_detection",
    "benchmark_transit_signal_priority",
    "benchmark_vrptw_logistics",
    "benchmark_vsl_shockwave_control",
    "benchmark_wardrop_network_assignment",
    "braking_stopping_distance",
    "build_braess_network",
    "build_directed_corridor_grid_graph",
    "build_feeder_micromobility_network",
    "build_hilly_ev_corridor_graph",
    "build_logit_assignment_matrix",
    "build_rush_hour_4x4_grid",
    "build_urban_grid_network",
    "compute_drac",
    "compute_geh_statistic",
    "compute_hypervolume_3d",
    "compute_optimal_target_inventories",
    "compute_ttc",
    "covariance_intersection_2d",
    "crowding_distance",
    "ctm_cell_speeds_mps",
    "ctm_corridor_travel_time_s",
    "ctm_step",
    "detect_california_algo7",
    "detect_ctm_residual_cusum",
    "detect_mcmaster_catastrophe",
    "edie_traffic_state",
    "estimate_od_entropy_ipf",
    "estimate_od_gls",
    "evaluate_corridor_objectives",
    "fast_non_dominated_sort",
    "mfd_production_vps",
    "route_ev_fastest_naive",
    "route_ev_rcsp_soc_aware",
    "solve_multimodal_nested_logit_equilibrium",
    "step_two_region_mfd",
    "evaluate_trajectory_emissions_and_ev",
    "evaluate_v2i_policy",
    "evaluate_vru_conflicts",
    "fit_greenshields_diagram",
    "fit_triangular_diagram",
    "generate_urban_cvrptw_instance",
    "hcm_akcelik_control_delay_s",
    "idm_accel",
    "is_signal_green",
    "lwr_shockwave_speed",
    "mg1_pollaczek_khinchine_wait_s",
    "optimize_rsu_placement_submodular",
    "project_tracks_jsonl_to_traffic_state",
    "run_bandwidth_sweep",
    "run_channel_degradation_sweep",
    "run_nsga2_corridor_optimization",
    "run_vcg_curb_auction",
    "segment_energy_and_co2",
    "simulate_amod_dispatch",
    "simulate_arterial_coordination",
    "simulate_bus_corridor",
    "simulate_freeway_ramp_metering",
    "simulate_freeway_vsl",
    "simulate_hot_corridor",
    "simulate_mg1_discrete_event",
    "simulate_rule_based_corridor",
    "simulate_signal_control",
    "simulate_signalized_corridor",
    "solve_bellman_dp_glosa",
    "solve_exact_knapsack_allocation",
    "solve_greedy_nearest_feasible",
    "solve_min_cost_rebalancing_lp",
    "solve_sa_inter_route_opt",
    "solve_solomon_i1",
    "summarize_perception_bias",
    "verify_cvrptw_solution",
    "verify_vcg_dsic_truthfulness",
    "webster_optimal_cycle_s",
]
