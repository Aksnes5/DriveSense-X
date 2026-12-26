"""Online road-traffic intelligence, virtual loop sensors, and anomaly monitoring."""

from .benchmark_verifier import (
    audit_research_artifacts,
    export_offline_html_dossier,
)
from .causal_policy_evaluator import (
    CausalPanelDataset,
    benchmark_causal_its_evaluation,
    estimate_crossfitted_aipw,
    estimate_did_panel,
    generate_confounded_its_panel,
)
from .comparison import (
    generate_corridor_camera_benchmark,
    run_multi_tracker_corridor_comparison,
)
from .digital_twin import (
    render_unified_digital_twin_gif,
    run_unified_digital_twin_pipeline,
)
from .edge_quantization_roofline import (
    HARDWARE_PROFILES,
    HardwareProfile,
    benchmark_edge_quantization_and_roofline,
    compute_sqnr_db,
    quantize_dequantize_fp16,
    quantize_dequantize_int8_per_channel_sym,
    quantize_dequantize_int8_per_tensor_asym,
    roofline_stage_latency_ms,
)
from .experiment_registry import (
    ExperimentLineageRegistry,
    canonical_config_sha256,
    diff_experiment_configs,
    holm_bonferroni_adjust,
    paired_significance_test,
    run_paired_comparison_suite,
)
from .pipeline_profiler import (
    CircuitBreaker,
    SpanTracer,
    TokenBucketRateLimiter,
    TraceSpan,
    benchmark_systems_resilience_and_tracing,
    simulate_edge_gateway_workload,
)
from .report_export import export_system_benchmark_tables
from .road_intelligence import (
    AnomalyEvent,
    GroundTrackSmoother,
    TrafficAnomalyMonitor,
    VirtualTrafficSensorArray,
    VirtualZone,
    process_tracks_jsonl_full_analytics,
)
from .streaming import (
    StreamingRoadEngine,
    format_sse_event,
    stream_tracks_jsonl_events,
)
from .visualizer import (
    render_cooperative_v2i_gif,
    render_tracks_bev_gif,
)
from .deterministic_replay_and_contract_validator import (
    audit_bit_exact_determinism,
    audit_openapi_route_contracts,
    canonical_sha256,
    run_reproducibility_and_contract_audit,
    validate_finite_json_tree,
)
from .conformal_telemetry_anomaly_guard import (
    build_rsu_grid_graph,
    conformal_p_value,
    run_conformal_martingale_guard,
    run_conformal_telemetry_anomaly_benchmark,
)
from .tensor_compiler_operator_fusion import (
    GraphOp,
    apply_operator_fusion_pass,
    build_perception_backbone_dag,
    compute_liveness_and_pack_arena,
    run_tensor_compiler_fusion_benchmark,
    verify_conv_bn_relu_algebraic_fusion,
)

__all__ = [
    "AnomalyEvent",
    "CausalPanelDataset",
    "CircuitBreaker",
    "ExperimentLineageRegistry",
    "GroundTrackSmoother",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "SpanTracer",
    "StreamingRoadEngine",
    "TokenBucketRateLimiter",
    "TraceSpan",
    "TrafficAnomalyMonitor",
    "VirtualTrafficSensorArray",
    "VirtualZone",
    "audit_research_artifacts",
    "benchmark_causal_its_evaluation",
    "benchmark_edge_quantization_and_roofline",
    "benchmark_systems_resilience_and_tracing",
    "canonical_config_sha256",
    "compute_sqnr_db",
    "diff_experiment_configs",
    "estimate_crossfitted_aipw",
    "estimate_did_panel",
    "export_offline_html_dossier",
    "export_system_benchmark_tables",
    "format_sse_event",
    "generate_confounded_its_panel",
    "generate_corridor_camera_benchmark",
    "holm_bonferroni_adjust",
    "paired_significance_test",
    "process_tracks_jsonl_full_analytics",
    "quantize_dequantize_fp16",
    "quantize_dequantize_int8_per_channel_sym",
    "quantize_dequantize_int8_per_tensor_asym",
    "render_cooperative_v2i_gif",
    "render_tracks_bev_gif",
    "render_unified_digital_twin_gif",
    "roofline_stage_latency_ms",
    "run_multi_tracker_corridor_comparison",
    "run_paired_comparison_suite",
    "run_unified_digital_twin_pipeline",
    "simulate_edge_gateway_workload",
    "stream_tracks_jsonl_events",
    "audit_bit_exact_determinism",
    "audit_openapi_route_contracts",
    "canonical_sha256",
    "run_reproducibility_and_contract_audit",
    "validate_finite_json_tree",
    "build_rsu_grid_graph",
    "conformal_p_value",
    "run_conformal_martingale_guard",
    "run_conformal_telemetry_anomaly_benchmark",
    "GraphOp",
    "apply_operator_fusion_pass",
    "build_perception_backbone_dag",
    "compute_liveness_and_pack_arena",
    "run_tensor_compiler_fusion_benchmark",
    "verify_conv_bn_relu_algebraic_fusion",
]
