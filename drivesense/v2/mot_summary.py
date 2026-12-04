"""Re-export historical or newly evaluated ``.mot.json`` files with explicit metric disambiguation."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from typing import Any

from ..datasets.common import atomic_file, digest_file, read_json, write_json
from ..evaluation import MOT_SUMMARY_SCHEMA_VERSION, build_mot_summary


MOT_REEXPORT_PROTOCOL = "drivesense-v2_1-mot-summary-reexport-v2"

CSV_COLUMNS = (
    "label",
    "source_file",
    "source_sha256",
    "reinterpreted_from_existing_mot_json",
    "HOTA_HUMAN",
    "HOTA_VEHICLE",
    "HOTA_BIKE",
    "HOTA_CLASS_MACRO",
    "HOTA_DETECTION_WEIGHTED",
    "DetA_HUMAN",
    "DetA_VEHICLE",
    "DetA_CLASS_MACRO",
    "DetA_DETECTION_WEIGHTED",
    "AssA_HUMAN",
    "AssA_VEHICLE",
    "AssA_CLASS_MACRO",
    "AssA_DETECTION_WEIGHTED",
    "IDF1_HUMAN",
    "IDF1_VEHICLE",
    "IDF1_CLASS_MACRO",
    "IDF1_DETECTION_WEIGHTED",
    "MOTA_HUMAN",
    "MOTA_VEHICLE",
    "MOTA_CLASS_MACRO",
    "MOTA_DETECTION_WEIGHTED",
    "IDSW_HUMAN",
    "IDSW_VEHICLE",
    "IDSW_ALL_CLASSES",
    "TP_HUMAN",
    "FP_HUMAN",
    "FN_HUMAN",
    "Frag_HUMAN",
    "GT_Dets_HUMAN",
    "TP_VEHICLE",
    "FP_VEHICLE",
    "FN_VEHICLE",
    "Frag_VEHICLE",
    "GT_Dets_VEHICLE",
    "TP_ALL_CLASSES",
    "FP_ALL_CLASSES",
    "FN_ALL_CLASSES",
    "Frag_ALL_CLASSES",
    "GT_Dets_ALL_CLASSES",
)


def summarize_mot_file(path: Path, *, label: str | None = None) -> dict[str, Any]:
    """Read an existing ``.mot.json`` file and return an explicit schema-v2 multi-metric summary row.

    Legacy schema-v1 or summary-less historical files are ALWAYS re-aggregated through ``build_mot_summary``
    so buggy v1 category summaries are never reused; historical files without per-sequence super-classes
    are explicitly marked ``UNRECOVERABLE_HISTORICAL_SCALARS_ONLY``.
    """
    resolved = Path(path).resolve()
    payload = read_json(resolved)
    metrics = payload.get("metrics") or {}
    existing_summary = payload.get("summary")
    has_v2_summary = isinstance(existing_summary, dict) and existing_summary.get("schema") == MOT_SUMMARY_SCHEMA_VERSION
    ps = payload.get("per_sequence")
    ps_status = (
        "OFFICIAL_PER_SEQUENCE_COMBINED"
        if isinstance(ps, dict) and ps and any("HUMAN" in v or "VEHICLE" in v for v in ps.values() if isinstance(v, dict))
        else "UNRECOVERABLE_HISTORICAL_SCALARS_ONLY"
    )
    summary = existing_summary if has_v2_summary else build_mot_summary(metrics, per_sequence_superclass_status=ps_status)
    reinterpreted = not has_v2_summary
    return {
        "label": label or resolved.stem,
        "source_file": resolved.name,
        "source_sha256": digest_file(resolved)["sha256"],
        "reinterpreted_from_existing_mot_json": reinterpreted,
        "per_sequence_superclass_status": ps_status,
        **summary,
    }


def export_mot_summaries(
    paths: list[Path],
    *,
    output_json: Path | None = None,
    output_csv: Path | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Re-export one or more ``.mot.json`` files into explicit JSON and LF-only CSV tables."""
    if labels is not None and len(labels) != len(paths):
        raise ValueError("labels length must match paths length")
    rows = [
        summarize_mot_file(path, label=labels[idx] if labels is not None else None)
        for idx, path in enumerate(paths)
    ]
    report = {
        "protocol": MOT_REEXPORT_PROTOCOL,
        "count": len(rows),
        "note": (
            "Null entries indicate fields absent from the source .mot.json (e.g., historical TrackEval "
            "exports that omitted TP/FP/FN/Frag/GT_Dets); absent fields are never replaced with 0."
        ),
        "rows": rows,
    }
    if output_json is not None:
        write_json(Path(output_json), report)
    if output_csv is not None:
        with atomic_file(Path(output_csv)) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), lineterminator="\n", extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    return report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="Input .mot.json file (repeatable)")
    parser.add_argument("--label", action="append", default=None, help="Optional label matching each --input")
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path)
    args = parser.parse_args(argv)
    export_mot_summaries(args.input, output_json=args.output_json, output_csv=args.output_csv, labels=args.label)


if __name__ == "__main__":
    main()
