"""Dataset acquisition, validation, standard format adapters, and synthetic 3D road benches."""

from __future__ import annotations

from .adapters import (
    dsx_jsonl_to_kitti_tracking,
    dsx_jsonl_to_motchallenge,
    dsx_jsonl_to_sumo_fcd_xml,
    kitti_tracking_to_dsx_jsonl,
    motchallenge_to_dsx_jsonl,
    sumo_fcd_xml_to_dsx_jsonl,
)

__all__ = [
    "dsx_jsonl_to_kitti_tracking",
    "dsx_jsonl_to_motchallenge",
    "dsx_jsonl_to_sumo_fcd_xml",
    "generate_multicamera_3d_benchmark_dataset",
    "kitti_tracking_to_dsx_jsonl",
    "motchallenge_to_dsx_jsonl",
    "sumo_fcd_xml_to_dsx_jsonl",
]


def __getattr__(name: str):
    if name == "generate_multicamera_3d_benchmark_dataset":
        from .synthetic_video_bench import generate_multicamera_3d_benchmark_dataset

        return generate_multicamera_3d_benchmark_dataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
