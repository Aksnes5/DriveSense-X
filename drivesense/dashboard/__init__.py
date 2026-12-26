"""Zero-dependency local research & thesis-defense interactive web dashboard."""

from .server import (
    create_dashboard_server,
    load_overview_payload,
    run_interactive_calibration_demo,
    run_interactive_corridor,
)

__all__ = [
    "create_dashboard_server",
    "load_overview_payload",
    "run_interactive_calibration_demo",
    "run_interactive_corridor",
]
