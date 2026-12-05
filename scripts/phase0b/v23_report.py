"""Offline tables and an optional figure from the frozen compact Phase 0B evidence."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import read_json, write_json
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap
from scripts.phase0b.v23_reuse import digest


def generate(handoff, output, *, plot=False):
    output.mkdir(parents=True, exist_ok=False)
    source = handoff / "exports/ARMS_28.csv"
    fields = ["arm", "HUMAN_HOTA", "HUMAN_DetA", "HUMAN_AssA", "HUMAN_FP", "HUMAN_IDSW",
              "VEHICLE_HOTA", "VEHICLE_DetA", "VEHICLE_AssA", "VEHICLE_FP", "VEHICLE_IDSW", "encoded_crops"]
    with source.open(encoding="utf-8", newline="") as file:
        arms = [{key: row[key] for key in fields} for row in csv.DictReader(file)]
    if len(arms) != 28 or len({row["arm"] for row in arms}) != 28:
        raise ValueError("Expected the canonical 28-arm historical export")
    with (output / "tracking.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["evidence", *fields])
        writer.writeheader()
        writer.writerows({"evidence": "PHASE0B_HISTORICAL_CACHE_REPLAY", **row} for row in arms)
    cache_audit = handoff / "audits/e01b_cache_audit_dev.json"
    det_ap = handoff / "audits/e07_bdd_det_ap.json"
    cache = read_json(cache_audit)
    ap = read_json(det_ap)
    controls = ("e02-no-appearance-heuristic", "e04-v2-window-selective-corrected")
    paths = [handoff / "metrics/arms" / arm / f"{arm}.mot.json" for arm in controls]
    control, treatment = [read_json(path) for path in paths]
    official_delta = treatment["summary"]["HOTA_HUMAN"] - control["summary"]["HOTA_HUMAN"]
    labels = control["annotation_sha256"]
    if labels != treatment["annotation_sha256"]:
        raise ValueError("Pair has different TrackEval labels")
    comparison = paired_sequence_bootstrap(control["per_sequence"], treatment["per_sequence"],
                                           expected_sequences={Path(seq).stem for seq in labels},
                                           trackeval_aggregate_delta=official_delta, resamples=2000, seed=19)
    write_json(output / "diagnostics.json", {
        "provenance": {p.relative_to(handoff).as_posix(): digest(p) for p in (source, cache_audit, det_ap, *paths)},
        "source": "HISTORICAL_OFFLINE_REPARSE", "detection_coverage_groups": cache.get("by_group"),
        "detection_coverage_size": cache.get("by_size"), "annotated_occlusion_coverage": cache.get("by_occlusion"),
        "det_official_aggregate_ap": ap["overall"], "det_historical_class_proxy": ap["per_class"],
        "comparison": {"control": controls[0], "treatment": controls[1], "official_hota_delta": official_delta,
                       "sequence_equal_ci": comparison},
        "gpu_kernel_only": None, "live_e2e_latency": None,
    })
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        points = [row for row in arms if row["encoded_crops"] and row["HUMAN_HOTA"] and
                  not any(x in row["arm"] for x in ("offline", "random", "oracle"))]
        fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
        ax.scatter([int(row["encoded_crops"]) for row in points], [float(row["HUMAN_HOTA"]) for row in points],
                   s=36, color="#32688e", alpha=.75, label="Registered causal arms")
        iou = next(row for row in points if row["arm"] == "e02-no-appearance-iou")
        ax.scatter([int(iou["encoded_crops"])], [float(iou["HUMAN_HOTA"])],
                   s=72, color="#b54f22", label="Zero-appearance IoU")
        ax.set(xlabel="Encoded crops across development split (lower is better)",
               ylabel="Official HUMAN HOTA (higher is better)", title="Phase 0B historical quality vs. crop workload")
        ax.grid(alpha=.2)
        ax.legend(loc="lower right", frameon=False)
        fig.savefig(output / "phase0b-hota-crops.png", dpi=180)
        plt.close(fig)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--handoff", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--plot", action="store_true")
    args = cli.parse_args()
    generate(args.handoff, args.output, plot=args.plot)


if __name__ == "__main__":
    main()
