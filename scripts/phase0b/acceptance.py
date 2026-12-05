"""Machine-executable engineering & scientific acceptance validators for Phase 0B DAG tasks.

Strictly distinguishes:
  - EXECUTION_COMPLETED:   process exited 0 and wrote expected output files
  - ENGINEERING_VALIDATED: artifacts parse cleanly and satisfy all structural/contract invariants
  - SCIENTIFIC_PASS:       scientific hypothesis criterion met
  - SCIENTIFIC_FAIL:       engineering succeeded, scientific hypothesis falsified (valid completed result; DO NOT retry!)
  - INCONCLUSIVE:          engineering succeeded, sample support / CI / schema evidence insufficient (DO NOT retry!)
  - BLOCKED_EXTERNAL:      transient/permanent external blocker
  - INVALIDATED:           input/code/output digest changed on resume
"""

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from drivesense.datasets.common import read_json


EXECUTION_COMPLETED = "EXECUTION_COMPLETED"
ENGINEERING_VALIDATED = "ENGINEERING_VALIDATED"
SCIENTIFIC_PASS = "SCIENTIFIC_PASS"
SCIENTIFIC_FAIL = "SCIENTIFIC_FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
BLOCKED_EXTERNAL = "BLOCKED_EXTERNAL"
INVALIDATED = "INVALIDATED"


def _verdict(ok: bool, *, engineering_status: str, scientific_status: str, reasons: list[str], metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "engineering_ok": bool(ok),
        "engineering_status": engineering_status,
        "scientific_status": scientific_status,
        "reasons": reasons,
        "metrics": metrics or {},
    }


def validate_e00_pytest(task: dict[str, Any]) -> dict[str, Any]:
    xml_path = Path(task["expected_outputs"][0])
    if not xml_path.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing JUnit XML"])
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as exc:
        return _verdict(False, engineering_status="ENGINEERING_FAILED", scientific_status=INCONCLUSIVE, reasons=[f"Unparseable JUnit XML: {exc}"])
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    require_no_skip = bool(task.get("acceptance_spec", {}).get("require_torch_and_trackeval_not_skipped", False))
    reasons = []
    if tests == 0:
        reasons.append("Zero tests executed")
    if skipped == tests and tests > 0:
        reasons.append(f"All {tests} tests were skipped (false-positive exit 0)")
    if failures > 0 or errors > 0:
        reasons.append(f"Pytest had failures={failures}, errors={errors}")
    if require_no_skip and skipped > 0:
        # Check whether critical torch or trackeval tests were skipped on GPU server
        skipped_names = [
            tc.attrib.get("name", "")
            for tc in root.iter("testcase")
            if tc.find("skipped") is not None
        ]
        critical = [n for n in skipped_names if any(k in n.lower() for k in ("torch", "trackeval", "learning", "association", "evaluation"))]
        if critical:
            reasons.append(f"Critical server torch/trackeval tests were skipped: {critical[:5]}")
    ok = not reasons
    return _verdict(
        ok,
        engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE,
        reasons=reasons or ["JUnit XML parsed with 0 failures/errors and non-trivial execution"],
        metrics={"tests": tests, "failures": failures, "errors": errors, "skipped": skipped},
    )


def validate_e01a_road_schema(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["expected_outputs"][0])
    if not out.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing road audit JSON"])
    data = read_json(out)
    verdict = data.get("verdict") or {}
    decision = verdict.get("schema_decision")
    grade = verdict.get("evidence_grade")
    if not decision or not grade:
        return _verdict(False, engineering_status="ENGINEERING_FAILED", scientific_status=INCONCLUSIVE, reasons=["Road audit missing verdict.schema_decision or evidence_grade"])
    sci = SCIENTIFIC_PASS if (decision != "ABSTAIN" and grade == "A_CONFIRMED") else INCONCLUSIVE
    return _verdict(
        True,
        engineering_status=ENGINEERING_VALIDATED,
        scientific_status=sci,
        reasons=[f"Road schema audit valid: decision={decision}, grade={grade}"],
        metrics={"schema_decision": decision, "evidence_grade": grade},
    )


def validate_e01b_cache_audit(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["expected_outputs"][0])
    if not out.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing cache audit JSON"])
    data = read_json(out)
    overall = data.get("overall") or {}
    prov = data.get("provenance") or {}
    reasons = []
    if not prov.get("cache_pin_verified"):
        reasons.append("cache_pin_verified is not True")
    if int(data.get("frames_audited", 0)) < 1:
        reasons.append("Zero frames audited")
    for req in ("standard_detector_recall_at_iou", "high_conf_true_recall", "high_conf_count_to_gt_ratio_NOT_RECALL"):
        if req not in overall:
            reasons.append(f"Missing required metric overall.{req}")
    ok = not reasons
    return _verdict(
        ok,
        engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE,
        reasons=reasons or ["Cache pin verified and stratified recall/count-ratio metrics present"],
        metrics={"frames_audited": data.get("frames_audited"), "high_conf_true_recall": overall.get("high_conf_true_recall")},
    )


def validate_e01c_sidecar(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["expected_outputs"][0])
    if not out.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing sidecar JSON"])
    data = read_json(out)
    reasons = []
    if not data.get("checkpoint_sha256") or len(str(data.get("checkpoint_sha256"))) != 64:
        reasons.append("Missing valid checkpoint_sha256")
    pw = data.get("positive_weight")
    if pw is None or not isinstance(pw, (int, float)) or pw <= 0:
        reasons.append(f"Invalid positive_weight={pw}")
    spec = task.get("acceptance_spec") or {}
    if spec.get("expect_exact_posterior_guarantee") is False and data.get("exact_posterior_guarantee") is not False:
        reasons.append("Auxiliary-loss model must set exact_posterior_guarantee=False")
    ok = not reasons
    return _verdict(
        ok,
        engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE,
        reasons=reasons or ["Calibration sidecar SHA-bound and valid"],
        metrics={"positive_weight": pw, "exact_posterior_guarantee": data.get("exact_posterior_guarantee")},
    )


def validate_tracking_arm(task: dict[str, Any]) -> dict[str, Any]:
    """Validate a single-arm run-experiments output directory (results.json + <arm>.mot.json)."""
    results_path = Path(task["expected_outputs"][0])
    if not results_path.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing results.json"])
    records = read_json(results_path)
    spec = task.get("acceptance_spec") or {}
    arm_id = spec.get("arm_id")
    entry = next((r for r in records if r.get("case") == arm_id), None) if arm_id else (records[0] if records else None)
    if not entry or entry.get("status") != "passed":
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE,
                        reasons=[f"Arm {arm_id} did not pass in results.json: {entry.get('error') if entry else 'missing'}"])
    res = entry.get("result") or {}
    mot_path = results_path.parent / f"{entry['case']}.mot.json"
    reasons = []
    if not mot_path.is_file():
        reasons.append(f"Missing official TrackEval output {mot_path.name}")
        mot_summary = {}
    else:
        from drivesense.evaluation import MOT_SUMMARY_SCHEMA_VERSION

        mot_data = read_json(mot_path)
        mot_summary = mot_data.get("summary") or {}
        if mot_summary.get("schema") != MOT_SUMMARY_SCHEMA_VERSION:
            reasons.append(f"Stale MOT summary schema (missing or outdated): {mot_summary.get('schema')!r}; expected {MOT_SUMMARY_SCHEMA_VERSION!r}")
        if mot_summary.get("HOTA_HUMAN") is None and mot_summary.get("HOTA_VEHICLE") is None:
            reasons.append("TrackEval summary missing HOTA_HUMAN and HOTA_VEHICLE")
        ps = mot_data.get("per_sequence")
        if isinstance(ps, dict) and ps:
            if not any(isinstance(v, dict) and ("HUMAN" in v or "VEHICLE" in v) for v in ps.values()):
                reasons.append("TrackEval per_sequence missing super-categories HUMAN/VEHICLE")

    enc_crops = res.get("encoded_crops")
    feat_calls = res.get("feature_extraction_calls")
    if feat_calls is None:
        feat_calls = res.get("encoder_calls")

    if spec.get("require_zero_appearance"):
        if enc_crops is None or feat_calls is None:
            reasons.append(f"Missing required zero-appearance counters: encoded_crops={enc_crops}, feature_extraction_calls={feat_calls}")
        elif int(enc_crops) != 0 or int(feat_calls) != 0:
            reasons.append(f"Zero-appearance violation: encoded_crops={enc_crops}, feature_extraction_calls={feat_calls}")

    if spec.get("expected_calibration_mode"):
        obs_mode = (res.get("association_calibration") or {}).get("mode") or (res.get("effective_modules") or {}).get("v2_temporal_calibration")
        if obs_mode != spec["expected_calibration_mode"]:
            reasons.append(f"Calibration mode mismatch: expected {spec['expected_calibration_mode']}, observed {obs_mode}")

    sci_status = SCIENTIFIC_PASS
    if spec.get("require_missing_queries"):
        td = res.get("temporal_diagnostics")
        if not isinstance(td, dict) or td.get("missing_query_pairs") is None:
            reasons.append("Missing required temporal_diagnostics.missing_query_pairs")
        else:
            mq = int(td["missing_query_pairs"])
            sc = td.get("slice_counts") if isinstance(td.get("slice_counts"), dict) else {}
            mwh = sc.get("missing_with_history")
            if mwh is None:
                mwh = td.get("missing_with_history_pairs")
            if mq <= 0:
                reasons.append("MECHANISM_NOT_ACTIVATED: missing_query_pairs == 0")
            elif mq < int(spec.get("min_missing_queries_for_scientific_pass", 200)) or mwh is None or int(mwh) < 100:
                sci_status = INCONCLUSIVE

    if spec.get("check_motion_recovery"):
        mr = res.get("v2_motion_recovery")
        if not isinstance(mr, dict) and isinstance(res.get("v2"), dict):
            mr = res["v2"].get("v2_motion_recovery")
        if not isinstance(mr, dict) or mr.get("aux_candidates_generated") is None:
            reasons.append("Missing required v2_motion_recovery.aux_candidates_generated")
        elif int(mr["aux_candidates_generated"]) < 50 or int(mr.get("aux_matched_committed") or 0) < 20:
            sci_status = INCONCLUSIVE

    if spec.get("v22_root"):
        reasons.extend(v22_contract_reasons(task))

    ok = not reasons
    return _verdict(
        ok,
        engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
        scientific_status=sci_status if ok else INCONCLUSIVE,
        reasons=reasons or [f"Arm {entry['case']} passed engineering and metric verification"],
        metrics={
            "arm_id": entry["case"],
            "encoded_crops": enc_crops,
            "feature_extraction_calls": feat_calls,
            "HOTA_HUMAN": mot_summary.get("HOTA_HUMAN"),
            "HOTA_VEHICLE": mot_summary.get("HOTA_VEHICLE"),
        },
    )


def validate_e06_oracle(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["expected_outputs"][0])
    if not out.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing oracle artifact"])
    data = read_json(out)
    spec = task.get("acceptance_spec") or {}
    if spec.get("oracle_stage") == "generate":
        reasons = []
        if not data.get("DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT"):
            reasons.append("Missing DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT flag")
        arms = data.get("arms") or {}
        for req in ("A_real_det_real_tracker", "B_gt_boxes_real_tracker", "C1_real_det_oracle_id_keep_fp", "C2_real_det_oracle_id_drop_fp"):
            if req not in arms or not Path(arms[req]["tracks_jsonl"]).is_file():
                reasons.append(f"Missing oracle arm or tracks.jsonl: {req}")
        ok = not reasons
        return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE, reasons=reasons or ["All 4 Oracle tracks generated"])
    # Official TrackEval evaluation of an oracle arm
    summary = data.get("summary") or {}
    reasons = []
    if summary.get("HOTA_HUMAN") is None and summary.get("HOTA_VEHICLE") is None:
        reasons.append("Oracle TrackEval .mot.json missing HOTA metrics")
    ok = not reasons
    return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                    scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE,
                    reasons=reasons or ["Oracle official TrackEval .mot.json verified"],
                    metrics={"HOTA_HUMAN": summary.get("HOTA_HUMAN"), "HOTA_VEHICLE": summary.get("HOTA_VEHICLE")})


def validate_e07_det(task: dict[str, Any]) -> dict[str, Any]:
    out = Path(task["expected_outputs"][0])
    if not out.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing DET output"])
    spec = task.get("acceptance_spec") or {}
    if spec.get("det_stage") == "subset":
        data = read_json(out)
        reasons = []
        if not data.get("final_split_excluded"):
            reasons.append("DET subset did not verify final_split_excluded=True")
        if int(data.get("included_count", 0)) < 1:
            reasons.append("DET dev subset has 0 images")
        ok = not reasons
        return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE, reasons=reasons or ["DET dev-only subset verified"])
    if spec.get("det_stage") == "ap":
        data = read_json(out)
        overall = data.get("overall") or {}
        reasons = []
        if data.get("FILTERED_CACHE_NOT_STANDARD_AP"):
            reasons.append("DET evaluation ran on a high-confidence-filtered cache instead of raw low-threshold predictions")
        if not (data.get("provenance") or {}).get("final_split_excluded"):
            reasons.append("DET AP provenance missing final_split_excluded=True")
        if overall.get("AP50") is None or overall.get("mAP50_95") is None:
            reasons.append("DET AP JSON missing AP50 or mAP50_95")
        if spec.get("v22_root"):
            reasons.extend(v22_contract_reasons(task))
        ok = not reasons
        return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                        scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE,
                        reasons=reasons or ["Standard BDD DET AP verified"],
                        metrics={"AP50": overall.get("AP50"), "mAP50_95": overall.get("mAP50_95"), "engine": data.get("evaluation_engine")})
    # Raw cache step
    reasons = v22_contract_reasons(task) if spec.get("v22_root") else []
    return _verdict(not reasons, engineering_status="ENGINEERING_FAILED" if reasons else ENGINEERING_VALIDATED,
                    scientific_status=INCONCLUSIVE if reasons else SCIENTIFIC_PASS,
                    reasons=reasons or ["DET raw cache and pin verified"])


def v22_contract_reasons(task):
    from scripts.phase0b.v22_evidence import validate_v22_task

    try:
        validate_v22_task(task)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, StopIteration) as exc:
        return [f"V2.2 evidence rejected: {exc}"]
    return []


def validate_e08_synthesis(task: dict[str, Any]) -> dict[str, Any]:
    adj_path = Path(task["expected_outputs"][0])
    if not adj_path.is_file():
        return _verdict(False, engineering_status="EXECUTION_FAILED", scientific_status=INCONCLUSIVE, reasons=["Missing E08 adjudication JSON"])
    data = read_json(adj_path)
    gates = data.get("gates") or {}
    reasons = []
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        if gid not in gates or gates[gid].get("verdict") not in ("PASS", "FAIL", "INCONCLUSIVE"):
            reasons.append(f"Gate {gid} missing valid tri-state verdict")
    if not data.get("pareto_frontier"):
        reasons.append("Missing pareto_frontier in E08 synthesis")
    valid_decisions = {"OPTION_C_FULL_GO", "OPTION_C_PARTIAL_SUPPORT", "DETECTOR_REMEDIATION_REQUIRED", "OPTION_C_NO_GO", "INCONCLUSIVE"}
    if data.get("phase1_decision") not in valid_decisions:
        reasons.append(f"Invalid phase1_decision: {data.get('phase1_decision')}")
    if not isinstance(data.get("independent_decisions"), dict):
        reasons.append("Missing independent_decisions map in E08 synthesis")
    ok = not reasons
    if not ok:
        return _verdict(False, engineering_status="ENGINEERING_FAILED", scientific_status=INCONCLUSIVE, reasons=reasons)
    verdicts = {gid: gates[gid]["verdict"] for gid in ("G1", "G2", "G3", "G4", "G5", "G6")}
    core_verdicts = [verdicts[gid] for gid in ("G1", "G2", "G3", "G4", "G5")]
    if all(v == "PASS" for v in core_verdicts):
        sci = SCIENTIFIC_PASS
    elif any(v == "FAIL" for v in core_verdicts):
        sci = SCIENTIFIC_FAIL
    else:
        sci = INCONCLUSIVE
    return _verdict(
        True,
        engineering_status=ENGINEERING_VALIDATED,
        scientific_status=sci,
        reasons=[f"E08 synthesis engineering-validated; phase1_decision={data['phase1_decision']}, scientific_outcome={sci}"],
        metrics={"gate_verdicts": verdicts, "phase1_decision": data["phase1_decision"]},
    )


def validate_task_acceptance(task: dict[str, Any]) -> dict[str, Any]:
    """Dispatch machine-executable acceptance validation for a DAG task."""
    kind = (task.get("acceptance_spec") or {}).get("validator")
    if kind == "v24_scientific":
        result = read_json(Path(task["expected_outputs"][0]))
        status = result.get("status")
        ok = status in (SCIENTIFIC_PASS, SCIENTIFIC_FAIL, INCONCLUSIVE)
        return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                        scientific_status=status if ok else INCONCLUSIVE, reasons=[str(status)])
    if kind == "e00_pytest":
        return validate_e00_pytest(task)
    if kind == "e01a_road_schema":
        return validate_e01a_road_schema(task)
    if kind == "e01b_cache_audit":
        return validate_e01b_cache_audit(task)
    if kind == "e01c_sidecar":
        return validate_e01c_sidecar(task)
    if kind == "tracking_arm":
        return validate_tracking_arm(task)
    if kind == "e06_oracle":
        return validate_e06_oracle(task)
    if kind == "e07_det":
        return validate_e07_det(task)
    if kind == "e08_synthesis":
        return validate_e08_synthesis(task)
    if kind == "v22_summary":
        report = read_json(Path(task["expected_outputs"][0]))
        outcome = report["status"]
        science = {"PROMISING_DEVELOPMENT_SIGNAL": SCIENTIFIC_PASS,
                   "RETAIN_A0_ON_DEVELOPMENT": SCIENTIFIC_FAIL, "INCONCLUSIVE": INCONCLUSIVE}
        if outcome not in science or not isinstance(report.get("unavailable"), dict):
            return _verdict(False, engineering_status="ENGINEERING_FAILED", scientific_status=INCONCLUSIVE,
                            reasons=["Invalid V2.2 summary status or evidence ledger"])
        return _verdict(True, engineering_status=ENGINEERING_VALIDATED, scientific_status=science[outcome],
                        reasons=[outcome])
    # Default: verify all expected outputs exist and any JSON outputs parse cleanly
    reasons = []
    for p_str in task.get("expected_outputs") or []:
        p = Path(p_str)
        if not p.is_file():
            reasons.append(f"Missing expected output: {p}")
        elif p.suffix.lower() == ".json":
            try:
                read_json(p)
            except Exception as exc:
                reasons.append(f"Invalid JSON output {p}: {exc}")
    ok = not reasons
    return _verdict(ok, engineering_status=ENGINEERING_VALIDATED if ok else "ENGINEERING_FAILED",
                    scientific_status=SCIENTIFIC_PASS if ok else INCONCLUSIVE, reasons=reasons or ["Outputs verified"])
