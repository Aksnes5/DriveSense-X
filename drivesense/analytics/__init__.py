"""Core analytics, edge roofline/compiler optimization, road intelligence, streaming, and reporting."""

from .bdd_deep_diagnostics import run_bdd_deep_diagnostics
from .bdd_failure_diagnostics import run_bdd_failure_diagnostics
from .bdd_real_evidence_pipeline import (
    compute_pareto_frontier,
    compute_prior_shift_curve,
    propagate_bdd_perception_to_corridor_flow,
    run_bdd_real_evidence_audit,
)
from .benchmark_verifier import (
    audit_research_artifacts,
    export_offline_html_dossier,
)
from .comparison import (
    generate_corridor_camera_benchmark,
    run_multi_tracker_corridor_comparison,
)
from .cpu_simd_latency_bench import run_cpu_systems_kernel_benchmark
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
from .edge_runtime_profiler import (
    analyze_bdd_pipeline_amdahl_breakdown,
    benchmark_dynamic_crop_microbatching,
    benchmark_int8_calibration_methods,
    calibrate_int8_threshold_kl,
    export_fused_graph_ir_and_verify_arena,
    run_edge_runtime_profiler,
)
from .experiment_registry import (
    ExperimentLineageRegistry,
    canonical_config_sha256,
    diff_experiment_configs,
    holm_bonferroni_adjust,
    paired_significance_test,
    run_paired_comparison_suite,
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
from .tensor_compiler_operator_fusion import (
    GraphOp,
    apply_operator_fusion_pass,
    build_perception_backbone_dag,
    compute_liveness_and_pack_arena,
    run_tensor_compiler_fusion_benchmark,
    verify_conv_bn_relu_algebraic_fusion,
)
from .visualizer import (
    render_cooperative_v2i_gif,
    render_tracks_bev_gif,
)

__all__ = [
    "AnomalyEvent",
    "ExperimentLineageRegistry",
    "GraphOp",
    "GroundTrackSmoother",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "StreamingRoadEngine",
    "TrafficAnomalyMonitor",
    "VirtualTrafficSensorArray",
    "VirtualZone",
    "analyze_bdd_pipeline_amdahl_breakdown",
    "apply_operator_fusion_pass",
    "audit_research_artifacts",
    "benchmark_dynamic_crop_microbatching",
    "benchmark_edge_quantization_and_roofline",
    "benchmark_int8_calibration_methods",
    "build_perception_backbone_dag",
    "calibrate_int8_threshold_kl",
    "canonical_config_sha256",
    "compute_liveness_and_pack_arena",
    "compute_pareto_frontier",
    "compute_prior_shift_curve",
    "compute_sqnr_db",
    "diff_experiment_configs",
    "export_fused_graph_ir_and_verify_arena",
    "export_offline_html_dossier",
    "export_system_benchmark_tables",
    "format_sse_event",
    "generate_corridor_camera_benchmark",
    "holm_bonferroni_adjust",
    "paired_significance_test",
    "process_tracks_jsonl_full_analytics",
    "propagate_bdd_perception_to_corridor_flow",
    "run_bdd_deep_diagnostics",
    "run_cpu_systems_kernel_benchmark",
    "quantize_dequantize_fp16",
    "quantize_dequantize_int8_per_channel_sym",
    "quantize_dequantize_int8_per_tensor_asym",
    "render_cooperative_v2i_gif",
    "render_tracks_bev_gif",
    "roofline_stage_latency_ms",
    "run_bdd_failure_diagnostics",
    "run_bdd_real_evidence_audit",
    "run_edge_runtime_profiler",
    "run_multi_tracker_corridor_comparison",
    "run_paired_comparison_suite",
    "run_tensor_compiler_fusion_benchmark",
    "stream_tracks_jsonl_events",
    "verify_conv_bn_relu_algebraic_fusion",
]
