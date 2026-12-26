"""Online road-traffic intelligence, virtual loop sensors, and anomaly monitoring."""

from .benchmark_verifier import (
    audit_research_artifacts,
    export_offline_html_dossier,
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

__all__ = [
    "AnomalyEvent",
    "ExperimentLineageRegistry",
    "GroundTrackSmoother",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "StreamingRoadEngine",
    "TrafficAnomalyMonitor",
    "VirtualTrafficSensorArray",
    "VirtualZone",
    "audit_research_artifacts",
    "benchmark_edge_quantization_and_roofline",
    "canonical_config_sha256",
    "compute_sqnr_db",
    "diff_experiment_configs",
    "export_offline_html_dossier",
    "export_system_benchmark_tables",
    "format_sse_event",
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
    "stream_tracks_jsonl_events",
]
