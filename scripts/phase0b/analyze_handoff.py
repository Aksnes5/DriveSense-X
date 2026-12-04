#!/usr/bin/env python3
"""Read-only Windows-side scientific analyzer for compact server handoff bundles (Section 9).

Operates strictly read-only on ``handoff_phase0b/`` without loading datasets, checkpoints, or GPUs,
and NEVER modifies raw server artifacts. Produces cross-arm comparison CSV, ablation delta tables,
resource-accuracy Pareto summary, failure inventory, and independent frozen-gate re-check JSON/MD.
"""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import atomic_file, read_json, write_json
from scripts.phase0b.run_e08_synthesis import compute_phase1_decisions


LOCAL_ANALYSIS_PROTOCOL = "drivesense-v2_1-local-handoff-analysis-v1"
COMPARISON_COLUMNS = (
    "arm_id", "arm_category", "measurement_mode", "calibration_mode",
    "HOTA_HUMAN", "HOTA_VEHICLE", "HOTA_BIKE", "HOTA_CLASS_MACRO", "HOTA_DETECTION_WEIGHTED",
    "AssA_HUMAN", "DetA_HUMAN", "IDF1_HUMAN", "IDSW_HUMAN",
    "FP_ALL_CLASSES", "FN_ALL_CLASSES", "IDSW_ALL_CLASSES",
    "encoded_crops", "empirical_crop_ratio_vs_full", "feature_extraction_calls", "p95_ms",
    "causal_pareto_status",
)


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def analyze_handoff_bundle(handoff_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Read-only analysis of a server handoff bundle producing local tables, gate recheck & report."""
    src = Path(handoff_dir).resolve()
    out = Path(output_dir).resolve()
    if out == src or src in out.parents:
        raise ValueError("output_dir must be separate from handoff_dir so raw server artifacts are never modified")
    out.mkdir(parents=True, exist_ok=True)

    adj_path = src / "audits/e08_scientific_adjudication.json"
    pareto_path = src / "audits/e08_pareto_frontier.json"
    summary_path = src / "phase0b_run_summary.json"
    adj = read_json(adj_path) if adj_path.is_file() else {}
    pareto = read_json(pareto_path) if pareto_path.is_file() else (adj.get("pareto_frontier") or {})
    run_sum = read_json(summary_path) if summary_path.is_file() else {}

    arms = list(pareto.get("arms") or [])
    arms_sorted = sorted(arms, key=lambda a: (-(a.get("HOTA_HUMAN") or -1.0), a.get("encoded_crops") or 10**9))

    # 1. Cross-arm comparison CSV (LF-only)
    csv_path = out / "comparison_table.csv"
    with atomic_file(csv_path) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COMPARISON_COLUMNS), lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in arms_sorted:
            writer.writerow(row)

    # 2. Failure diagnostics inventory (from watchdog/failure_diagnostics/*.failure.json)
    fail_dir = src / "watchdog/failure_diagnostics"
    failures = [read_json(f) for f in sorted(fail_dir.glob("*.failure.json"))] if fail_dir.is_dir() else []

    # 3. Independent frozen-gate re-check on E08 verdicts
    gates = adj.get("gates") or {}
    rechecked_decision = None
    rechecked_flags = {}
    decision_matches_server = None
    if all(g in gates for g in ("G1", "G2", "G3", "G4", "G5", "G6")):
        rechecked_decision, rechecked_flags = compute_phase1_decisions(gates)
        decision_matches_server = (rechecked_decision == adj.get("phase1_decision"))

    recheck = {
        "protocol": LOCAL_ANALYSIS_PROTOCOL,
        "source_handoff_dir": str(src),
        "source_read_only_preserved": True,
        "server_run_status": run_sum.get("status"),
        "arms_count": len(arms_sorted),
        "frontier_causal_online": pareto.get("frontier_causal_online") or [],
        "server_phase1_decision": adj.get("phase1_decision"),
        "local_rechecked_phase1_decision": rechecked_decision,
        "decision_consistent": decision_matches_server,
        "independent_decisions": rechecked_flags,
        "gate_verdicts": {k: v.get("verdict") for k, v in sorted(gates.items())},
        "failure_count": len(failures),
        "local_source_fix_required_tasks": [f["task_id"] for f in failures if f.get("local_source_fix_required")],
    }
    write_json(out / "local_gate_recheck.json", recheck)

    # 4. Ablation deltas Markdown
    paired = adj.get("paired_ab_statistics") or {}
    ab_lines = [
        "# Local Ablation & Paired Bootstrap Delta Summary",
        "",
        "| Pair ID | Control -> Treatment | Status | TrackEval Agg ΔHOTA_H | Seq-Mean ΔHOTA_H (95% CI) | Seqs | Guardrails |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pid, st in sorted(paired.items()):
        if not st.get("complete"):
            ab_lines.append(f"| `{pid}` | `{st.get('raw')}` -> `{st.get('treatment')}` | `{st.get('status')}` | N/A | N/A | 0 | N/A |")
            continue
        bs = st.get("HOTA_HUMAN_bootstrap") or {}
        ci_str = f"{_fmt(bs.get('sequence_equal_weight_mean_delta'))} [{_fmt(bs.get('ci95_low'))}, {_fmt(bs.get('ci95_high'))}]"
        gr = (st.get("guardrails") or {}).get("status", "N/A")
        ab_lines.append(
            f"| `{pid}` | `{st.get('raw')}` -> `{st.get('treatment')}` | `{bs.get('status')}` | "
            f"`{_fmt(st.get('HOTA_HUMAN_agg_delta'))}` | `{ci_str}` | `{bs.get('sequences')}` | `{gr}` |"
        )
    (out / "ablation_deltas.md").write_text("\n".join(ab_lines) + "\n", encoding="utf-8")

    # 5. Executive Local Analysis Report (Markdown)
    rep_lines = [
        "# DriveSense-X V2.1 — Local Windows Handoff Analysis Report",
        "",
        f"- **Source Handoff (read-only)**: `{src}`",
        f"- **Server Run Status**: `{run_sum.get('status')}`",
        f"- **Phase 1 Advisory Decision (Server / Local Recheck)**: `{adj.get('phase1_decision')}` / `{rechecked_decision}` (consistent=`{decision_matches_server}`)",
        f"- **Evaluated Arms**: `{len(arms_sorted)}` | **Causal Online Frontier**: `{pareto.get('frontier_causal_online', [])}`",
        f"- **Failure Diagnostics**: `{len(failures)}` (local source fix required: `{recheck['local_source_fix_required_tasks']}`)",
        "",
        "## Cross-Arm Summary (Sorted by HOTA_HUMAN)",
        "| Arm | HOTA_HUMAN | HOTA_VEH | HOTA_MACRO | HOTA_DET_W | Crops | Ratio vs Full | Causal Pareto |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in arms_sorted:
        rep_lines.append(
            f"| `{a.get('arm_id')}` | `{_fmt(a.get('HOTA_HUMAN'))}` | `{_fmt(a.get('HOTA_VEHICLE'))}` | "
            f"`{_fmt(a.get('HOTA_CLASS_MACRO'))}` | `{_fmt(a.get('HOTA_DETECTION_WEIGHTED'))}` | "
            f"`{_fmt(a.get('encoded_crops'), 0)}` | `{_fmt(a.get('empirical_crop_ratio_vs_full'))}` | "
            f"`{a.get('causal_pareto_status')}` |"
        )
    rep_lines.extend([
        "",
        "## Frozen Gate Verdicts (G1–G6)",
        "| Gate | Verdict | Reason |",
        "| :---: | :---: | :--- |",
        *[f"| **{gid}** | `{g.get('verdict')}` | {g.get('reason')} |" for gid, g in sorted(gates.items())],
        "",
    ])
    (out / "local_analysis_report.md").write_text("\n".join(rep_lines), encoding="utf-8")
    return recheck


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff-dir", type=Path, required=True, help="Downloaded compact handoff_phase0b directory (read-only)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate local directory for generated analysis tables and reports")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    recheck = analyze_handoff_bundle(args.handoff_dir, args.output_dir)
    print(json.dumps(recheck, indent=2))


if __name__ == "__main__":
    main()
