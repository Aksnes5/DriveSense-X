"""End-to-end 5-layer autonomous driving & cooperative corridor integration simulator."""

from .ad_corridor_integration import (
    CorridorIntegrationConfig,
    benchmark_ad_corridor_integration,
    render_ad_corridor_e2e_gif,
    run_ad_corridor_episode,
)
from .fault_injection_stress_bench import (
    FAULT_CATALOG,
    REGIME_SPECS,
    run_fault_injection_resilience_benchmark,
    solve_ctmc_dependability,
)

__all__ = [
    "CorridorIntegrationConfig",
    "FAULT_CATALOG",
    "REGIME_SPECS",
    "benchmark_ad_corridor_integration",
    "render_ad_corridor_e2e_gif",
    "run_ad_corridor_episode",
    "run_fault_injection_resilience_benchmark",
    "solve_ctmc_dependability",
]
