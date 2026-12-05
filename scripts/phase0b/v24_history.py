"""Exploratory paired reanalysis of available official Phase 0B MOT outputs."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import read_json, write_json
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap
from scripts.phase0b.v23_reuse import digest


IOU = "e02-no-appearance-iou"
PAIRS = (
    ("e02-no-appearance-heuristic", IOU, "same fixed detection, association mode differs"),
    (IOU, "e02-full-heuristic", "descriptive across configurations"),
    (IOU, "e05-uncertainty-motion-recovery", "descriptive; matched Kalman missing"),
    (IOU, "e05-ambiguity-motion-recovery", "descriptive; matched Kalman missing"),
    ("e03-d1-bce-full-raw", "e03-d1-bce-full-corrected", "registered calibration pair"),
    (IOU, "e03-d1-bce-full-corrected", "descriptive across configurations"),
    (IOU, "e04-v2-window-selective-corrected", "descriptive across configurations"),
)
METRICS = ("HOTA", "DetA", "AssA", "IDF1", "IDSW", "FP", "FN")


def contrast(old, new, group):
    a, b = old["per_sequence"], new["per_sequence"]
    if set(a) != set(b) or old["annotation_sha256"] != new["annotation_sha256"]:
        raise ValueError("Historical scope is not paired")
    names = sorted(a)
    official = {m: new["summary"][f"{m}_{group}"] - old["summary"][f"{m}_{group}"] for m in METRICS}
    boot = paired_sequence_bootstrap(a, b, expected_sequences=set(names), category=group, metric="HOTA",
                                     resamples=2000, seed=19, trackeval_aggregate_delta=official["HOTA"])
    if not boot["statistically_valid_for_gate"]:
        raise ValueError("Historical paired sequence records are incomplete")
    changes = np.array([b[name][group]["HOTA"] - a[name][group]["HOTA"] for name in names])
    loo = (changes.sum() - changes) / (len(names) - 1)
    positive = sorted((value for value in changes if value > 1e-12), reverse=True)
    pop = [a[name][group]["GT_Dets"] for name in names]
    corr = spearmanr(changes, pop).statistic if np.ptp(changes) and np.ptp(pop) else None
    return {"official_delta": official, "sequence_equal_mean": float(changes.mean()),
            "sequence_equal_ci95": [boot["ci95_low"], boot["ci95_high"]],
            "wins_ties_losses": [int((changes > 1e-12).sum()), int((abs(changes) <= 1e-12).sum()),
                                 int((changes < -1e-12).sum())],
            "leave_one_out_mean_range": [float(loo.min()), float(loo.max())],
            "largest_five_share_of_positive_delta": float(sum(positive[:5])/sum(positive)) if positive else None,
            "spearman_delta_vs_gt_count": float(corr) if corr is not None else None,
            "per_sequence_hota_delta": dict(zip(names, map(float, changes), strict=True))}


def analyze(root):
    paths = {p.stem.removesuffix(".mot"): p for p in (root / "metrics/arms").glob("*/*.mot.json")}
    cache = {name: read_json(path) for name, path in paths.items()}
    return {"evidence_type": "exploratory_historical_development_analysis",
            "source_sha256": {name: digest(path) for name, path in paths.items()},
            "pairs": [{"control": a, "treatment": b, "design": design,
                       **({group: contrast(cache[a], cache[b], group) for group in ("HUMAN", "VEHICLE")}
                          if a in cache and b in cache else {"status": "INCONCLUSIVE_MISSING_OFFICIAL_PER_SEQUENCE"})}
                      for a, b, design in PAIRS],
            "unpaired_cost_controls": ["E05 matched Kalman controls unavailable in compact handoff"]}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--handoff", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output file")
    write_json(args.output, analyze(args.handoff))


if __name__ == "__main__":
    main()
