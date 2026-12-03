#!/usr/bin/env python3
"""Run CPU-only Phase 0B MOT detection cache audit using thresholds from the bound tracker config."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.partitions import load_policy
from drivesense.v2.cache_audit import audit_detection_cache


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-pin", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True, help="Bound experiment config supplying exact tracker thresholds")
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--split-policy", type=Path, required=True)
    parser.add_argument("--role", choices=("train", "development", "calibration"), default="development")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--high-conf", type=float, default=None)
    parser.add_argument("--low-conf", type=float, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    selected = set(load_policy(args.split_policy)[args.role])
    report = audit_detection_cache(
        args.cache, args.ground_truth, sequences=selected,
        cache_pin=args.cache_pin, config_path=args.config,
        iou_threshold=args.iou_threshold, high_conf=args.high_conf,
        low_conf=args.low_conf, output=args.output,
    )
    print(json.dumps({
        "frames_audited": report["frames_audited"],
        "threshold_source": report["settings"]["threshold_source"],
        "high_conf": report["settings"]["high_conf"],
        "low_conf": report["settings"]["low_conf"],
        "cache_pin_verified": report["provenance"]["cache_pin_verified"],
        "overall": {
            "gt_count": report["overall"]["gt_count"],
            "standard_detector_recall_at_iou": report["overall"]["standard_detector_recall_at_iou"],
            "high_conf_true_recall": report["overall"]["high_conf_true_recall"],
            "duplicate_fp_high": report["overall"]["duplicate_fp_high"],
            "high_conf_count_to_gt_ratio_NOT_RECALL": report["overall"]["high_conf_count_to_gt_ratio_NOT_RECALL"],
            "low_conf_recovered_recall_gain": report["overall"]["low_conf_recovered_recall_gain"],
        },
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
