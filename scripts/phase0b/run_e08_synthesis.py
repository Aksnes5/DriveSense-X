#!/usr/bin/env python3
"""Complete E08 scientific synthesis: Pareto, road-service/event diagnostics, sequence-level paired
bootstrap CIs, frozen G1-G6 adjudication, Phase 1 Go/No-Go report, and Chinese executive summary (Section 13).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import read_json, write_json
from drivesense.v2.pareto import analyze_pareto, load_arms_from_run_dir, write_pareto_report


SYNTHESIS_PROTOCOL = "drivesense-v2_1-e08-synthesis-v1"
PRE_REGISTERED_PACED_RULE = (
    "Only arms that (1) sit on frontier_causal_online, (2) satisfy all FP/FN and HOTA_VEHICLE guardrails, "
    "and (3) show positive 95% sequence-level paired bootstrap CI over e02-no-appearance-heuristic are eligible "
    "for conditional paced A6000 deadline evaluation (5 Hz, 150 ms deadline). Cached replay results are strictly "
    "labeled OFFLINE_FRAME_DIAGNOSTIC_NOT_PACED_DEADLINE_SERVICE."
)


def paired_sequence_bootstrap(
    control_per_seq: dict[str, dict[str, Any]],
    treatment_per_seq: dict[str, dict[str, Any]],
    *,
    category: str = "HUMAN",
    metric: str = "HOTA",
    resamples: int = 2000,
    seed: int = 19,
) -> dict[str, Any]:
    """Compute sequence-level paired delta and 95% bootstrap CI across shared development sequences."""
    common = sorted(set(control_per_seq) & set(treatment_per_seq))
    deltas = []
    for seq in common:
        cv = (control_per_seq[seq].get(category) or {}).get(metric)
        tv = (treatment_per_seq[seq].get(category) or {}).get(metric)
        if cv is not None and tv is not None:
            deltas.append(float(tv) - float(cv))
    if not deltas:
        return {"available": False, "sequences": 0, "mean_delta": None, "ci95_low": None, "ci95_high": None,
                "wins": 0, "ties": 0, "losses": 0}
    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "available": True,
        "sequences": int(len(arr)),
        "mean_delta": float(arr.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "wins": int(np.sum(arr > 1e-12)),
        "ties": int(np.sum(np.abs(arr) <= 1e-12)),
        "losses": int(np.sum(arr < -1e-12)),
    }


def _collect_arm_artifacts(arms_root: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    arms = []
    mot_by_arm: dict[str, dict[str, Any]] = {}
    events_by_arm: dict[str, dict[str, Any]] = {}
    runtime_by_arm: dict[str, dict[str, Any]] = {}
    seen = set()
    candidates = [arms_root] + sorted(p for p in arms_root.iterdir() if p.is_dir()) if arms_root.is_dir() else []
    for d in candidates:
        for arm in load_arms_from_run_dir(d):
            aid = arm["arm_id"]
            if aid in seen:
                continue
            seen.add(aid)
            arms.append(arm)
            mot_f = d / f"{aid}.mot.json"
            if mot_f.is_file():
                mot_by_arm[aid] = read_json(mot_f)
            ev_f = d / f"{aid}.events.json"
            if ev_f.is_file():
                events_by_arm[aid] = read_json(ev_f)
            res_f = d / "results.json"
            if res_f.is_file():
                for entry in read_json(res_f):
                    if entry.get("case") == aid and entry.get("status") == "passed":
                        runtime_by_arm[aid] = entry.get("result") or {}
    return arms, mot_by_arm, events_by_arm, runtime_by_arm


def _adjudicate_gates(
    *,
    arms_by_id: dict[str, dict[str, Any]],
    mot_by_arm: dict[str, dict[str, Any]],
    runtime_by_arm: dict[str, dict[str, Any]],
    pareto_report: dict[str, Any],
    paired_stats: dict[str, dict[str, Any]],
    audits_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Adjudicate frozen Gates G1-G6 strictly without ever treating missing evidence as PASS."""
    gates: dict[str, dict[str, Any]] = {}

    # G1: Observation Ceiling (E01B + E06 Oracle C1 keep-FP + E07 DET AP)
    cache_f = audits_dir / "e01b_cache_audit_dev.json"
    det_f = audits_dir / "e07_bdd_det_ap.json"
    c1_f = audits_dir.parent / "e06_oracle/C1_real_det_oracle_id_keep_fp.mot.json"
    a_f = audits_dir.parent / "e06_oracle/A_real_det_real_tracker.mot.json"
    if not cache_f.is_file():
        gates["G1"] = {"verdict": "INCONCLUSIVE", "reason": "Missing E01B cache audit"}
    else:
        cache_data = read_json(cache_f)
        h_rec = ((cache_data.get("by_group") or {}).get("HUMAN") or {}).get("standard_detector_recall_at_iou")
        det_ap50 = None
        if det_f.is_file():
            det_data = read_json(det_f)
            det_ap50 = (((det_data.get("per_class") or {}).get("pedestrian") or {}).get("all") or {}).get("AP50")
        c1_gap = None
        if c1_f.is_file() and a_f.is_file():
            c1_h = (read_json(c1_f).get("summary") or {}).get("HOTA_HUMAN")
            a_h = (read_json(a_f).get("summary") or {}).get("HOTA_HUMAN")
            if c1_h is not None and a_h is not None:
                c1_gap = float(c1_h) - float(a_h)
        if h_rec is None and c1_gap is None:
            gates["G1"] = {"verdict": "INCONCLUSIVE", "reason": "Insufficient HUMAN recall and Oracle C1 evidence"}
        elif (h_rec is not None and h_rec >= 0.55 and (det_ap50 is None or det_ap50 >= 0.40)) or (c1_gap is not None and c1_gap >= 0.040):
            gates["G1"] = {"verdict": "PASS", "reason": f"Observation headroom confirmed (human_recall={h_rec}, ped_AP50={det_ap50}, oracle_C1_gap={c1_gap})"}
        else:
            gates["G1"] = {"verdict": "FAIL", "reason": f"Detector bottleneck dominates (human_recall={h_rec}, ped_AP50={det_ap50}, oracle_C1_gap={c1_gap})"}

    # G2: Calibration Recovery (any complete strict E03/E04 pair with +0.015 HOTA_HUMAN & CI95_low > 0 + guardrails)
    cal_pair_ids = [k for k in paired_stats if k.startswith(("e03_", "e04_"))]
    complete_cal = [k for k in cal_pair_ids if paired_stats[k].get("complete")]
    if not complete_cal:
        gates["G2"] = {"verdict": "INCONCLUSIVE", "reason": "No complete strict calibration A/B pairs available"}
    else:
        passed_pairs = []
        for pid in complete_cal:
            st = paired_stats[pid]
            hota_ci = st.get("HOTA_HUMAN_bootstrap") or {}
            veh_delta = st.get("HOTA_VEHICLE_delta")
            if (hota_ci.get("mean_delta") is not None and hota_ci["mean_delta"] >= 0.015
                    and hota_ci.get("ci95_low") is not None and hota_ci["ci95_low"] > 0.0
                    and (veh_delta is None or veh_delta >= -0.005)):
                passed_pairs.append(pid)
        if passed_pairs:
            gates["G2"] = {"verdict": "PASS", "reason": f"Significant calibration recovery with guardrails on {passed_pairs}"}
        else:
            gates["G2"] = {"verdict": "FAIL", "reason": f"No calibration pair cleared +0.015 HOTA_HUMAN & CI95>0 across {complete_cal}"}

    # G3: Real Selective Temporal Activation (E04 selective corrected)
    sel_arm = "e04-v2-window-selective-corrected"
    full_h = arms_by_id.get("e02-full-heuristic")
    if sel_arm not in arms_by_id or sel_arm not in runtime_by_arm:
        gates["G3"] = {"verdict": "INCONCLUSIVE", "reason": f"Missing {sel_arm} results"}
    else:
        td = runtime_by_arm[sel_arm].get("temporal_diagnostics") or {}
        mq = int(td.get("missing_query_pairs", 0))
        mwh = int(td.get("missing_with_history_pairs", 0))
        crops_ok = (full_h is None or not full_h.get("encoded_crops")
                    or (arms_by_id[sel_arm].get("encoded_crops") or 0) <= 0.65 * full_h["encoded_crops"])
        on_frontier = sel_arm in set(pareto_report.get("frontier_causal_online") or ())
        if mq < 200 or mwh < 100:
            gates["G3"] = {"verdict": "INCONCLUSIVE", "reason": f"Low missing-query support (missing={mq}, with_history={mwh})"}
        elif crops_ok and on_frontier:
            gates["G3"] = {"verdict": "PASS", "reason": f"Selective temporal active (missing={mq}) and on causal Pareto frontier"}
        else:
            gates["G3"] = {"verdict": "FAIL", "reason": f"Selective temporal failed budget/frontier gate (crops_ok={crops_ok}, on_frontier={on_frontier})"}

    # G4: Matched-Resource Budget Curve (E02)
    no_app = arms_by_id.get("e02-no-appearance-heuristic")
    if not no_app or not full_h or no_app.get("HOTA_HUMAN") is None or full_h.get("HOTA_HUMAN") is None:
        gates["G4"] = {"verdict": "INCONCLUSIVE", "reason": "Missing e02-no-appearance-heuristic or e02-full-heuristic"}
    else:
        full_gain = float(full_h["HOTA_HUMAN"]) - float(no_app["HOTA_HUMAN"])
        full_crops = full_h.get("encoded_crops") or 1
        winners = [
            aid for aid, arm in arms_by_id.items()
            if aid.startswith("e02-") and aid not in ("e02-full-heuristic", "e02-fixed-count4-random")
            and arm.get("HOTA_HUMAN") is not None and arm.get("encoded_crops") is not None
            and arm["encoded_crops"] <= 0.60 * full_crops
            and (full_gain <= 0 or (float(arm["HOTA_HUMAN"]) - float(no_app["HOTA_HUMAN"])) >= 0.90 * full_gain)
        ]
        if full_gain < 0.010:
            gates["G4"] = {"verdict": "FAIL", "reason": f"Full appearance gain over no-appearance is only {full_gain:+.4f} (< +0.010)"}
        elif winners:
            gates["G4"] = {"verdict": "PASS", "reason": f"Causal selective/cap arms achieved >=90% of full gain at <=60% crops: {winners}"}
        else:
            gates["G4"] = {"verdict": "FAIL", "reason": "No causal arm achieved >=90% of full-appearance gain within 60% crops"}

    # G5: Probabilistic Motion Recovery (E05)
    m_pairs = [k for k in paired_stats if k.startswith("e05_") and paired_stats[k].get("complete")]
    if not m_pairs:
        gates["G5"] = {"verdict": "INCONCLUSIVE", "reason": "No complete E05 motion recovery A/B pairs"}
    else:
        passed_m = []
        low_supp = True
        for pid in m_pairs:
            trt = paired_stats[pid]["treatment"]
            mr = (runtime_by_arm.get(trt) or {}).get("v2_motion_recovery") or {}
            if int(mr.get("aux_candidates_generated", 0)) >= 50 and int(mr.get("aux_matched_committed", 0)) >= 20:
                low_supp = False
                assa_ci = paired_stats[pid].get("AssA_HUMAN_bootstrap") or {}
                if assa_ci.get("ci95_low") is not None and assa_ci["ci95_low"] > 0.0:
                    passed_m.append(pid)
        if passed_m:
            gates["G5"] = {"verdict": "PASS", "reason": f"Motion recovery active and significantly improved AssA_HUMAN: {passed_m}"}
        elif low_supp:
            gates["G5"] = {"verdict": "INCONCLUSIVE", "reason": "Insufficient auxiliary motion recovery activation (<50 generated or <20 committed)"}
        else:
            gates["G5"] = {"verdict": "FAIL", "reason": "Motion recovery activated without statistically significant AssA_HUMAN improvement"}

    # G6: Road Semantics Schema Confirmation (E01A)
    road_f = audits_dir / "e01a_road_mask_audit.json"
    if not road_f.is_file():
        gates["G6"] = {"verdict": "INCONCLUSIVE", "reason": "Missing E01A road mask audit"}
    else:
        verdict = (read_json(road_f).get("verdict") or {})
        if verdict.get("schema_decision") not in (None, "ABSTAIN") and verdict.get("evidence_grade") == "A_CONFIRMED":
            gates["G6"] = {"verdict": "PASS", "reason": f"Confirmed {verdict['schema_decision']} (Grade A)"}
        else:
            gates["G6"] = {"verdict": "INCONCLUSIVE", "reason": f"Road schema verdict={verdict.get('schema_decision')} ({verdict.get('evidence_grade')}); keep disabled"}

    return gates


def synthesize_e08(*, arms_root: Path, audits_dir: Path, matrix_path: Path, output_dir: Path) -> dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    arms, mot_by_arm, events_by_arm, runtime_by_arm = _collect_arm_artifacts(Path(arms_root).resolve())
    arms_by_id = {a["arm_id"]: a for a in arms}

    # Add empirical crop ratio vs full-heuristic (Section 7 truthful reporting!)
    full_crops = (arms_by_id.get("e02-full-heuristic") or {}).get("encoded_crops")
    for arm in arms:
        if full_crops and full_crops > 0 and arm.get("encoded_crops") is not None:
            arm["empirical_crop_ratio_vs_full"] = round(float(arm["encoded_crops"]) / float(full_crops), 4)
        else:
            arm["empirical_crop_ratio_vs_full"] = None

    pareto_report = analyze_pareto(arms) if arms else {"frontier_causal_online": [], "frontier_all": [], "arms": []}
    write_pareto_report(pareto_report, json_path=out / "e08_pareto_frontier.json", csv_path=out / "e08_pareto_frontier.csv")

    # Sequence-level paired bootstrap for EVERY declared strict A/B pair (only complete legal pairs!)
    matrix_data = read_json(matrix_path)
    paired_stats: dict[str, dict[str, Any]] = {}
    for pair in matrix_data.get("strict_ab_pairs") or []:
        pid, raw_id, trt_id = pair["id"], pair["raw"], pair["treatment"]
        if raw_id not in mot_by_arm or trt_id not in mot_by_arm:
            paired_stats[pid] = {
                "raw": raw_id, "treatment": trt_id, "complete": False,
                "status": "INSUFFICIENT_EVIDENCE_MISSING_ARM",
            }
            continue
        raw_mot, trt_mot = mot_by_arm[raw_id], mot_by_arm[trt_id]
        raw_sum, trt_sum = raw_mot.get("summary") or {}, trt_mot.get("summary") or {}
        raw_ps, trt_ps = raw_mot.get("per_sequence") or {}, trt_mot.get("per_sequence") or {}
        paired_stats[pid] = {
            "raw": raw_id, "treatment": trt_id, "complete": True,
            "HOTA_HUMAN_delta": (trt_sum["HOTA_HUMAN"] - raw_sum["HOTA_HUMAN"]) if (raw_sum.get("HOTA_HUMAN") is not None and trt_sum.get("HOTA_HUMAN") is not None) else None,
            "HOTA_VEHICLE_delta": (trt_sum["HOTA_VEHICLE"] - raw_sum["HOTA_VEHICLE"]) if (raw_sum.get("HOTA_VEHICLE") is not None and trt_sum.get("HOTA_VEHICLE") is not None) else None,
            "HOTA_HUMAN_bootstrap": paired_sequence_bootstrap(raw_ps, trt_ps, category="HUMAN", metric="HOTA"),
            "AssA_HUMAN_bootstrap": paired_sequence_bootstrap(raw_ps, trt_ps, category="HUMAN", metric="AssA"),
        }

    # Road-service & event summary (explicitly tagged offline frame diagnostic when cached!)
    road_service_summary = {}
    for aid, ev in sorted(events_by_arm.items()):
        mode = (runtime_by_arm.get(aid) or {}).get("measurement_mode", "cache_replay")
        road_service_summary[aid] = {
            "measurement_mode": mode,
            "deadline_service_scope": (
                "PACED_LIVE_DEADLINE_SERVICE" if mode == "paced_replay"
                else "OFFLINE_FRAME_DIAGNOSTIC_NOT_PACED_DEADLINE_SERVICE"
            ),
            "by_class": ev.get("by_class"),
            "detector_coverage": ev.get("detector_coverage"),
        }

    gates = _adjudicate_gates(
        arms_by_id=arms_by_id, mot_by_arm=mot_by_arm, runtime_by_arm=runtime_by_arm,
        pareto_report=pareto_report, paired_stats=paired_stats, audits_dir=Path(audits_dir).resolve(),
    )
    go_decision = (
        "GO_PHASE1_OPTION_C"
        if all(gates[g]["verdict"] == "PASS" for g in ("G1", "G2", "G4"))
        else "REMEDIATE_OR_PIVOT_BEFORE_PHASE1"
        if any(gates[g]["verdict"] == "FAIL" for g in ("G1", "G2", "G4"))
        else "INCONCLUSIVE_COLLECT_MISSING_EVIDENCE"
    )
    adjudication = {
        "protocol": SYNTHESIS_PROTOCOL,
        "phase1_decision": go_decision,
        "pre_registered_paced_rule": PRE_REGISTERED_PACED_RULE,
        "arms_evaluated": len(arms),
        "pareto_frontier": pareto_report,
        "paired_ab_statistics": paired_stats,
        "road_service_diagnostics": road_service_summary,
        "gates": gates,
    }
    write_json(out / "e08_scientific_adjudication.json", adjudication)
    write_json(out / "PHASE0B_EXECUTION_INVENTORY.json", {
        "protocol": SYNTHESIS_PROTOCOL, "arms": [a["arm_id"] for a in arms],
        "complete_ab_pairs": [k for k, v in paired_stats.items() if v.get("complete")],
        "incomplete_ab_pairs": [k for k, v in paired_stats.items() if not v.get("complete")],
    })

    # Markdown Go/No-Go report (English) + Chinese Executive Summary
    md_en = [
        "# DriveSense-X V2.1 Phase 0B — Phase 1 Go/No-Go Adjudication Report",
        "",
        f"**Overall Decision**: `{go_decision}`  ",
        f"**Evaluated Arms**: `{len(arms)}`  ",
        f"**Causal Online Pareto Frontier**: `{pareto_report.get('frontier_causal_online', [])}`",
        "",
        "## Frozen Gate Verdicts (G1–G6)",
        "| Gate | Verdict | Evidence / Reason |",
        "| :---: | :---: | :--- |",
        *[f"| **{gid}** | `{g['verdict']}` | {g['reason']} |" for gid, g in sorted(gates.items())],
        "",
        "## Pre-Registered Conditional Paced Replay Rule",
        PRE_REGISTERED_PACED_RULE,
        "",
    ]
    (out / "PHASE1_GO_NOGO_REPORT.md").write_text("\n".join(md_en), encoding="utf-8")

    md_zh = [
        "# DriveSense-X V2.1 Phase 0B 科研诊断与 Phase 1 裁决总结（中文）",
        "",
        f"- **总体裁决**：`{go_decision}`",
        f"- **已评估实验臂数量**：`{len(arms)}`",
        f"- **因果在线 Pareto 前沿**：`{pareto_report.get('frontier_causal_online', [])}`",
        "",
        "## 冻结科研门禁裁决（G1–G6）",
        "| 门禁 | 裁决 | 证据说明 |",
        "| :---: | :---: | :--- |",
        *[f"| **{gid}** | `{g['verdict']}` | {g['reason']} |" for gid, g in sorted(gates.items())],
        "",
        "## 道路服务与实时截止时间口径说明",
        "缓存回放（`cache_replay`）仅提供帧级事件与离线诊断，不得冒充真实 A6000 毫秒级截止时间服务；仅满足预登记规则的因果前沿候选臂才进入条件化 `paced_replay` 测试。",
        "",
    ]
    (out / "PHASE0B_SUMMARY_ZH.md").write_text("\n".join(md_zh), encoding="utf-8")
    return adjudication


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arms-root", type=Path, required=True)
    parser.add_argument("--audits-dir", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    adj = synthesize_e08(arms_root=args.arms_root, audits_dir=args.audits_dir,
                         matrix_path=args.matrix, output_dir=args.output_dir)
    print(json.dumps({"phase1_decision": adj["phase1_decision"],
                      "gates": {k: v["verdict"] for k, v in adj["gates"].items()},
                      "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
