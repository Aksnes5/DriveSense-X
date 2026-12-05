#!/usr/bin/env python3
"""Complete E08 scientific synthesis driven strictly by configs/phase0b/scientific_gates.v2_1.json.

Implements:
  - Receipt-verified evidence loading (never reads unreceipted/stale/half-written artifacts when receipts_dir provided)
  - Strict sequence-level paired bootstrap with pre-registered min_paired_sequences, finite checks, scope & denominator checks,
    explicitly distinguishing sequence-equal-weight mean delta from TrackEval aggregate delta
  - Strict cross-cutting anti-gaming guardrails (DetA, FP, TP/FN, IDSW lifecycle, VEHICLE HOTA, Detection-weighted HOTA, class support)
    — NEVER treats missing fields as True or 0!
  - Exact machine-executable Frozen Gates G1–G6 (including G1 Path A/B, G2 attention-vs-raw & attention-vs-heuristic,
    G3 full-ref required + 4 slices + CI, G4 3-level sub-claims + evaluated equal-count random requirement,
    G5 split into G5A motion recovery + G5B area-bounded conditional calibration, G6 non-blocking road schema)
  - Granular Phase 1 research recommendations (requiring ALL G1–G5 PASS for OPTION_C_FULL_GO; advisory only)
  - Full real drivesense/events.py road-event summary clearly separated from deferred paced deadline service
"""

from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.common import digest_file, file_name, read_json, write_json
from drivesense.datasets.partitions import load_policy
from drivesense.v2.equal_count_random import (
    EVIDENCE_LEVEL_CLOSED_LOOP,
    EVIDENCE_LEVEL_FIXED_COUNT4,
    EVIDENCE_LEVEL_PLAN_ONLY,
)
from drivesense.v2.pareto import (
    CAUSAL_ONLINE, OFFLINE_DIAGNOSTIC, analyze_pareto, extract_mot_summary, load_arm_record, write_pareto_report,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GATE_SPEC = REPO_ROOT / "configs/phase0b/scientific_gates.v2_1.json"
SYNTHESIS_PROTOCOL = "drivesense-v2_1-e08-synthesis-v2"

PACED_SERVICE_SCOPE_NOTE = (
    "Phase 0B core DAG executes cache_replay (offline frame-level & event diagnostics only). "
    "True paced A6000 millisecond deadline service (5 Hz, 150 ms deadline) is explicitly DEFERRED "
    "to an independent follow-up stage and is NOT claimed ready in Phase 0B."
)


def _finite(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if isfinite(f) else None


def _finite_int(val: Any) -> int | None:
    f = _finite(val)
    return int(round(f)) if f is not None else None


def load_gate_spec(path: Path | None = None) -> dict[str, Any]:
    return read_json(Path(path or DEFAULT_GATE_SPEC).resolve())


# ---------------------------------------------------------------------------
# Section 3: Receipt-Verified File Access (Never read unreceipted/stale files)
# ---------------------------------------------------------------------------


def build_verified_receipt_index(receipts_dir: Path | None) -> dict[str, dict[str, Any]] | None:
    """Return map of resolved output file path -> receipt metadata ONLY for engineering_ok receipts whose SHA matches on disk."""
    if receipts_dir is None:
        return None
    if not Path(receipts_dir).is_dir():
        raise ValueError("The requested E08 receipt directory does not exist")
    verified: dict[str, dict[str, Any]] = {}
    for rf in sorted(Path(receipts_dir).glob("*.receipt.json")):
        try:
            rec = read_json(rf)
        except Exception:
            continue
        if not (rec.get("acceptance_verdict") or {}).get("engineering_ok"):
            continue
        out_digests = rec.get("output_digests") or {}
        if not out_digests:
            continue
        intact = True
        for raw_path, expected_sha in out_digests.items():
            p = Path(raw_path)
            if not p.is_file() or digest_file(p)["sha256"] != expected_sha:
                intact = False
                break
        if intact:
            for raw_path in out_digests:
                verified[str(Path(raw_path).resolve())] = {
                    "task_id": rec.get("task_id"),
                    "receipt_file": str(rf.resolve()),
                    "recorded_at": rec.get("recorded_at"),
                    "argv": rec.get("argv"),
                    "input_digests": rec.get("input_digests"),
                }
    return verified


def _is_verified_file(path: Path, verified_index: dict[str, dict[str, Any]] | None) -> bool:
    if not path.is_file():
        return False
    if verified_index is None:
        return True
    return str(path.resolve()) in verified_index


# ---------------------------------------------------------------------------
# Section 6: Strict Sequence-Level Paired Bootstrap + Scope/Support Validation
# ---------------------------------------------------------------------------


def paired_sequence_bootstrap(
    control_per_seq: dict[str, dict[str, Any]],
    treatment_per_seq: dict[str, dict[str, Any]],
    *,
    category: str = "HUMAN",
    metric: str = "HOTA",
    resamples: int = 2000,
    seed: int = 19,
    min_sequences: int = 5,
    expected_sequences: set[str] | None = None,
    min_expected_coverage: float = 0.80,
    trackeval_aggregate_delta: float | None = None,
) -> dict[str, Any]:
    """Compute sequence-level paired bootstrap CI with strict support, scope, finite, and denominator checks.

    Explicitly separates ``sequence_equal_weight_mean_delta`` from ``trackeval_aggregate_delta``.
    """
    ctrl_keys = set(control_per_seq or {})
    trt_keys = set(treatment_per_seq or {})
    only_ctrl = sorted(ctrl_keys - trt_keys)
    only_trt = sorted(trt_keys - ctrl_keys)
    common = sorted(ctrl_keys & trt_keys)
    scope_mismatch = bool(only_ctrl or only_trt)

    deltas: list[float] = []
    valid_seqs: list[str] = []
    missing_category_seqs: list[str] = []
    excluded_non_finite: list[str] = []
    fp_only_no_gt_seqs: list[str] = []
    empty_no_gt_no_pred_seqs: list[str] = []
    denom_mismatches: list[str] = []
    for seq in common:
        c_row = control_per_seq[seq] or {}
        t_row = treatment_per_seq[seq] or {}
        c_cat = c_row.get(category)
        t_cat = t_row.get(category)
        if not isinstance(c_cat, dict) or not isinstance(t_cat, dict):
            missing_category_seqs.append(seq)
            continue
        c_status = c_cat.get("support_status")
        t_status = t_cat.get("support_status")
        if c_status == "FP_ONLY_NO_GT" or t_status == "FP_ONLY_NO_GT":
            fp_only_no_gt_seqs.append(seq)
        if c_status == "EMPTY_NO_GT_NO_PRED" and t_status == "EMPTY_NO_GT_NO_PRED":
            empty_no_gt_no_pred_seqs.append(seq)
        cv = _finite(c_cat.get(metric))
        tv = _finite(t_cat.get(metric))
        if cv is None or tv is None:
            excluded_non_finite.append(seq)
            continue
        c_gt = _finite_int(c_cat.get("GT_Dets"))
        t_gt = _finite_int(t_cat.get("GT_Dets"))
        if c_gt is not None and t_gt is not None and c_gt != t_gt:
            denom_mismatches.append(seq)
        # FP_ONLY_NO_GT sequences are explicitly retained (NEVER silently dropped to inflate metrics!)
        deltas.append(tv - cv)
        valid_seqs.append(seq)

    expected_cov = None
    missing_expected: list[str] = []
    if expected_sequences:
        missing_expected = sorted(expected_sequences - set(valid_seqs))
        expected_cov = float(len(set(valid_seqs) & expected_sequences) / len(expected_sequences))

    invalid_reasons: list[str] = []
    if scope_mismatch:
        invalid_reasons.append(f"sequence_scope_mismatch(only_ctrl={len(only_ctrl)},only_trt={len(only_trt)})")
    if missing_category_seqs:
        invalid_reasons.append(f"missing_per_sequence_category_{category}({len(missing_category_seqs)})")
    if excluded_non_finite:
        invalid_reasons.append(f"non_finite_or_missing_sequences({len(excluded_non_finite)})")
    if denom_mismatches:
        invalid_reasons.append(f"gt_denominator_mismatch({len(denom_mismatches)})")
    if len(deltas) < int(min_sequences):
        invalid_reasons.append(f"insufficient_sequences({len(deltas)}<{min_sequences})")
    if expected_cov is not None and expected_cov < float(min_expected_coverage):
        invalid_reasons.append(f"low_dev_policy_coverage({expected_cov:.2f}<{min_expected_coverage:.2f})")

    if not deltas:
        return {
            "available": False,
            "statistic_type": "sequence_equal_weight_paired_mean_delta",
            "statistically_valid_for_gate": False,
            "status": "INSUFFICIENT_SEQUENCES_INCONCLUSIVE",
            "invalid_reasons": invalid_reasons or ["zero_common_sequences"],
            "sequences": 0,
            "min_sequences_required": int(min_sequences),
            "only_in_control_sequences": only_ctrl,
            "only_in_treatment_sequences": only_trt,
            "missing_category_sequences": missing_category_seqs,
            "excluded_non_finite_sequences": excluded_non_finite,
            "fp_only_no_gt_sequences": fp_only_no_gt_seqs,
            "empty_no_gt_no_pred_sequences": empty_no_gt_no_pred_seqs,
            "gt_denominator_mismatch_sequences": denom_mismatches,
            "expected_dev_coverage": expected_cov,
            "missing_expected_dev_sequences": missing_expected[:20],
            "sequence_equal_weight_mean_delta": None,
            "mean_delta": None,
            "trackeval_aggregate_delta": trackeval_aggregate_delta,
            "sequence_mean_not_equivalent_to_trackeval_aggregate": True,
            "ci95_low": None,
            "ci95_high": None,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }

    arr = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    seq_mean = float(arr.mean())
    ci_low = float(np.percentile(means, 2.5))
    ci_high = float(np.percentile(means, 97.5))
    valid_for_gate = not invalid_reasons
    return {
        "available": True,
        "statistic_type": "sequence_equal_weight_paired_mean_delta",
        "statistically_valid_for_gate": valid_for_gate,
        "status": "VALID" if valid_for_gate else "INSUFFICIENT_SEQUENCES_INCONCLUSIVE",
        "invalid_reasons": invalid_reasons,
        "sequences": int(len(arr)),
        "min_sequences_required": int(min_sequences),
        "only_in_control_sequences": only_ctrl,
        "only_in_treatment_sequences": only_trt,
        "missing_category_sequences": missing_category_seqs,
        "excluded_non_finite_sequences": excluded_non_finite,
        "fp_only_no_gt_sequences": fp_only_no_gt_seqs,
        "empty_no_gt_no_pred_sequences": empty_no_gt_no_pred_seqs,
        "gt_denominator_mismatch_sequences": denom_mismatches,
        "expected_dev_coverage": expected_cov,
        "missing_expected_dev_sequences": missing_expected[:20],
        "sequence_equal_weight_mean_delta": seq_mean,
        "mean_delta": seq_mean,
        "trackeval_aggregate_delta": trackeval_aggregate_delta,
        "sequence_mean_not_equivalent_to_trackeval_aggregate": True,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "wins": int(np.sum(arr > 1e-12)),
        "ties": int(np.sum(np.abs(arr) <= 1e-12)),
        "losses": int(np.sum(arr < -1e-12)),
    }


# ---------------------------------------------------------------------------
# Section 1: Strict Anti-Gaming Guardrails (NEVER treat missing as PASS!)
# ---------------------------------------------------------------------------


def evaluate_pair_guardrails(
    raw_mot: dict[str, Any],
    trt_mot: dict[str, Any],
    *,
    max_deta_drop: float = 0.005,
    max_fp_rel_increase: float = 0.05,
    allow_fp_override_with_mota_and_detw: bool = True,
    max_tp_rel_drop: float = 0.02,
    max_fn_rel_increase: float = 0.02,
    max_vehicle_hota_drop: float = 0.005,
    require_det_weighted_non_regression: bool = True,
    min_gt_dets_human: int = 100,
    min_gt_dets_vehicle: int = 500,
    require_false_revival_guard: bool = False,
) -> dict[str, Any]:
    """Verify EVERY cross-cutting frozen guardrail between treatment and control.

    Returns ``{"status": "PASS"|"FAIL"|"MISSING_GUARDRAIL_EVIDENCE", "all_passed": bool, ...}``.
    Missing or non-finite required guardrail fields NEVER default to 0 or True!
    """
    r_sum = raw_mot.get("summary") or {}
    t_sum = trt_mot.get("summary") or {}
    r_ps = raw_mot.get("per_sequence") or {}
    t_ps = trt_mot.get("per_sequence") or {}

    required_fields = (
        "DetA_HUMAN", "FP_ALL_CLASSES", "TP_HUMAN", "FN_HUMAN", "IDSW_HUMAN",
        "HOTA_VEHICLE", "HOTA_DETECTION_WEIGHTED", "MOTA_DETECTION_WEIGHTED",
        "GT_Dets_HUMAN", "GT_Dets_VEHICLE",
    )
    missing_fields: list[str] = []
    for side, s in (("control", r_sum), ("treatment", t_sum)):
        for f in required_fields:
            if _finite(s.get(f)) is None:
                missing_fields.append(f"{side}.{f}")

    if missing_fields:
        return {
            "status": "MISSING_GUARDRAIL_EVIDENCE",
            "all_passed": False,
            "missing_fields": missing_fields,
            "violations": [],
        }

    violations: list[str] = []
    # 1. Exact sequence scope & denominator match
    if set(r_ps) != set(t_ps):
        violations.append(f"sequence_scope_mismatch(ctrl={len(r_ps)},trt={len(t_ps)})")
    if int(r_sum["GT_Dets_HUMAN"]) != int(t_sum["GT_Dets_HUMAN"]):
        violations.append(f"gt_dets_human_denominator_mismatch({r_sum['GT_Dets_HUMAN']}!={t_sum['GT_Dets_HUMAN']})")
    if int(r_sum["GT_Dets_VEHICLE"]) != int(t_sum["GT_Dets_VEHICLE"]):
        violations.append(f"gt_dets_vehicle_denominator_mismatch({r_sum['GT_Dets_VEHICLE']}!={t_sum['GT_Dets_VEHICLE']})")

    # 2. Class support minimums
    if int(r_sum["GT_Dets_HUMAN"]) < min_gt_dets_human:
        violations.append(f"low_human_support({r_sum['GT_Dets_HUMAN']}<{min_gt_dets_human})")
    if int(r_sum["GT_Dets_VEHICLE"]) < min_gt_dets_vehicle:
        violations.append(f"low_vehicle_support({r_sum['GT_Dets_VEHICLE']}<{min_gt_dets_vehicle})")

    # 3. DetA guardrail
    deta_delta = float(t_sum["DetA_HUMAN"]) - float(r_sum["DetA_HUMAN"])
    if deta_delta < -max_deta_drop - 1e-12:
        violations.append(f"deta_drop_exceeded({deta_delta:+.4f}<-{max_deta_drop:.4f})")

    # 4. FP guardrail
    r_fp, t_fp = float(r_sum["FP_ALL_CLASSES"]), float(t_sum["FP_ALL_CLASSES"])
    fp_rel_delta = ((t_fp - r_fp) / r_fp) if r_fp > 0 else (0.0 if t_fp == 0 else float("inf"))
    mota_dw_delta = float(t_sum["MOTA_DETECTION_WEIGHTED"]) - float(r_sum["MOTA_DETECTION_WEIGHTED"])
    hota_dw_delta = float(t_sum["HOTA_DETECTION_WEIGHTED"]) - float(r_sum["HOTA_DETECTION_WEIGHTED"])
    if fp_rel_delta > max_fp_rel_increase + 1e-12:
        if not (allow_fp_override_with_mota_and_detw and mota_dw_delta > 0.0 and hota_dw_delta > 0.0):
            violations.append(f"fp_increase_exceeded({fp_rel_delta:+.2%}>{max_fp_rel_increase:.2%})")

    # 5. Track lifecycle / TP / FN / IDSW anti-gaming guardrail
    r_tp, t_tp = float(r_sum["TP_HUMAN"]), float(t_sum["TP_HUMAN"])
    r_fn, t_fn = float(r_sum["FN_HUMAN"]), float(t_sum["FN_HUMAN"])
    tp_rel_delta = ((t_tp - r_tp) / r_tp) if r_tp > 0 else 0.0
    fn_rel_delta = ((t_fn - r_fn) / r_fn) if r_fn > 0 else (0.0 if t_fn == 0 else float("inf"))
    idsw_delta = int(t_sum["IDSW_HUMAN"]) - int(r_sum["IDSW_HUMAN"])
    if tp_rel_delta < -max_tp_rel_drop - 1e-12:
        violations.append(f"tp_drop_exceeded({tp_rel_delta:+.2%}<-{max_tp_rel_drop:.2%},idsw_delta={idsw_delta})")
    if fn_rel_delta > max_fn_rel_increase + 1e-12:
        violations.append(f"fn_increase_exceeded({fn_rel_delta:+.2%}>{max_fn_rel_increase:.2%},idsw_delta={idsw_delta})")

    # 6. Multi-group VEHICLE HOTA & Detection-weighted HOTA guardrails
    veh_delta = float(t_sum["HOTA_VEHICLE"]) - float(r_sum["HOTA_VEHICLE"])
    if veh_delta < -max_vehicle_hota_drop - 1e-12:
        violations.append(f"vehicle_hota_drop_exceeded({veh_delta:+.4f}<-{max_vehicle_hota_drop:.4f})")
    if require_det_weighted_non_regression and hota_dw_delta < -1e-9:
        violations.append(f"detection_weighted_hota_regressed({hota_dw_delta:+.4f}<0)")

    # 7. False-revival check (G5): auxiliary motion recovery must not inflate IDSW while raising FP
    if require_false_revival_guard and idsw_delta > 0 and fp_rel_delta > 0.0:
        violations.append(f"false_revival_suspected(idsw_delta={idsw_delta:+d},fp_rel_delta={fp_rel_delta:+.2%})")

    return {
        "status": "PASS" if not violations else "FAIL",
        "all_passed": not violations,
        "missing_fields": [],
        "violations": violations,
        "deltas": {
            "DetA_HUMAN": deta_delta,
            "FP_ALL_CLASSES_rel": fp_rel_delta,
            "TP_HUMAN_rel": tp_rel_delta,
            "FN_HUMAN_rel": fn_rel_delta,
            "IDSW_HUMAN": idsw_delta,
            "HOTA_VEHICLE": veh_delta,
            "HOTA_DETECTION_WEIGHTED": hota_dw_delta,
            "MOTA_DETECTION_WEIGHTED": mota_dw_delta,
        },
    }


# ---------------------------------------------------------------------------
# Section 8: Complete Real drivesense/events.py Road-Event Summary
# ---------------------------------------------------------------------------


def summarize_road_events(events_payload: dict[str, Any], measurement_mode: str | None) -> dict[str, Any]:
    """Summarize first-visible, post-occlusion reappearance, original-ID recovery, denominators & failure causes."""
    by_class = events_payload.get("by_class") or {}
    det_cov = (events_payload.get("detector_coverage") or {}).get("by_class") or {}
    mode = measurement_mode or "cache_replay"
    per_class_summary: dict[str, Any] = {}
    for cls_name, kinds in sorted(by_class.items()):
        if not isinstance(kinds, dict):
            continue
        nv = kinds.get("newly_visible") or {}
        occ = kinds.get("occlusion_marked_reappearance") or {}
        gap = kinds.get("visibility_gap_reappearance") or {}

        def _rate(d: dict[str, Any], num_k: str, den_k: str) -> float | None:
            den = _finite_int(d.get(den_k))
            num = _finite_int(d.get(num_k))
            return float(num / den) if (den is not None and den > 0 and num is not None) else None

        failures: dict[str, int] = {}
        for k_name in ("detector_miss", "below_tracker_threshold", "confirmation_pending",
                       "association_failure", "track_localization_failure",
                       "reappearance_wrong_id_observations", "late_frame", "dropped_frame"):
            total_k = sum(int((kinds.get(ep) or {}).get(k_name, 0)) for ep in kinds)
            if total_k > 0:
                failures[k_name] = total_k

        cov = det_cov.get(cls_name) or {}
        per_class_summary[cls_name] = {
            "eligible_observations": cov.get("eligible_observations"),
            "matched_observations": cov.get("matched_observations"),
            "first_visible": {
                "episodes": nv.get("episodes"),
                "confirmed_within_0_frames": nv.get("track_within_0_hit"),
                "confirmed_within_2_frames": nv.get("track_within_2_hit"),
                "confirm_rate_within_0": _rate(nv, "track_within_0_hit", "episodes"),
                "confirm_rate_within_2": _rate(nv, "track_within_2_hit", "episodes"),
            },
            "occlusion_reappearance": {
                "episodes": occ.get("episodes"),
                "episodes_with_prior_id": occ.get("episodes_with_prior_id"),
                "reacquired_within_0_frames": occ.get("track_within_0_hit"),
                "same_id_within_0_frames": occ.get("same_id_within_0_hit"),
                "same_id_within_2_frames": occ.get("same_id_within_2_hit"),
                "reacquire_rate_within_0": _rate(occ, "track_within_0_hit", "episodes"),
                "same_id_recovery_rate_within_0": _rate(occ, "same_id_within_0_hit", "episodes_with_prior_id"),
                "same_id_recovery_rate_within_2": _rate(occ, "same_id_within_2_hit", "episodes_with_prior_id"),
            },
            "visibility_gap_reappearance": {
                "episodes": gap.get("episodes"),
                "episodes_with_prior_id": gap.get("episodes_with_prior_id"),
                "same_id_recovery_rate_within_0": _rate(gap, "same_id_within_0_hit", "episodes_with_prior_id"),
            },
            "failure_attribution": failures,
        }
    return {
        "protocol": events_payload.get("protocol"),
        "measurement_mode": mode,
        "deadline_service_scope": (
            "PACED_LIVE_DEADLINE_SERVICE" if mode == "paced_replay"
            else "OFFLINE_FRAME_DIAGNOSTIC_NOT_PACED_DEADLINE_SERVICE"
        ),
        "paced_deadline_service_verified": mode == "paced_replay",
        "by_class": per_class_summary,
    }


# ---------------------------------------------------------------------------
# Artifact Collector (Receipt-Aware)
# ---------------------------------------------------------------------------


def _arm_receipt_matches(aid, result_path, mot_path, verified_index, bound_inputs):
    receipt = verified_index.get(str(result_path.resolve()))
    if receipt is None or receipt != verified_index.get(str(mot_path.resolve())):
        return False
    argv, inputs = receipt.get("argv"), receipt.get("input_digests")
    expected_task = f"{aid.split('-', 1)[0].upper()}_arm_{aid}"
    if receipt["task_id"] != expected_task or not isinstance(argv, list) or not isinstance(inputs, dict):
        return False

    def option(name):
        return argv[argv.index(name) + 1] if argv.count(name) == 1 and argv.index(name) + 1 < len(argv) else None

    bound_config = option("--config")
    if (option("--case") != aid or option("--evaluation-role") != "development"
            or not isinstance(bound_config, str)):
        return False
    config_path = Path(bound_config)
    for flag, (path, signature) in bound_inputs.items():
        declared = option(flag)
        if not isinstance(declared, str) or Path(declared).resolve() != path or inputs.get(declared) != signature:
            return False
    return config_path.is_file() and digest_file(config_path)["sha256"] == inputs.get(bound_config)


def _collect_arm_artifacts(
    arms_root: Path,
    verified_index: dict[str, dict[str, Any]] | None,
    matrix_path: Path,
    registered: set[str],
    split_policy_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str]]:
    arms: list[dict[str, Any]] = []
    mot_by_arm: dict[str, dict[str, Any]] = {}
    events_by_arm: dict[str, dict[str, Any]] = {}
    runtime_by_arm: dict[str, dict[str, Any]] = {}
    skipped_unreceipted: list[str] = []
    seen: set[str] = set()
    bound_inputs = {}
    if verified_index is not None:
        if split_policy_path is None:
            raise ValueError("Receipt-backed E08 requires the original development split policy")
        bound_inputs = {flag: (path.resolve(), digest_file(path)["sha256"])
                        for flag, path in (("--matrix", matrix_path), ("--split-policy", split_policy_path))}
    candidates = [arms_root] + sorted(p for p in arms_root.iterdir() if p.is_dir()) if arms_root.is_dir() else []
    for d in candidates:
        res_f = d / "results.json"
        if not res_f.is_file():
            continue
        if not _is_verified_file(res_f, verified_index):
            skipped_unreceipted.append(str(res_f))
            continue
        for entry in read_json(res_f):
            aid = entry.get("case")
            if aid not in registered or entry.get("status") != "passed":
                continue
            mot_f = d / f"{aid}.mot.json"
            if verified_index is not None and not _arm_receipt_matches(aid, res_f, mot_f, verified_index, bound_inputs):
                skipped_unreceipted.append(f"{aid}: results/MOT receipt or bound inputs do not match")
                continue
            if aid in seen:
                raise ValueError(f"Duplicate verified result for registered case {aid!r}")
            seen.add(aid)
            runtime = entry.get("result") or {}
            runtime_by_arm[aid] = runtime
            category = OFFLINE_DIAGNOSTIC if any(word in aid for word in ("offline", "random", "oracle")) else CAUSAL_ONLINE
            road_file = d / f"{aid}.road.json"
            arms.append(load_arm_record(
                aid, runtime_data=runtime, mot_path=mot_f, use_embedded_mot=verified_index is None,
                road_service_path=road_file if _is_verified_file(road_file, verified_index) else None,
                arm_category=category,
            ))
            if mot_f.is_file():
                raw_mot = read_json(mot_f)
                # Always normalize summary through schema-v2 extract_mot_summary so historical or legacy-v1 files are accurate
                raw_mot = dict(raw_mot)
                raw_mot["summary"] = extract_mot_summary(raw_mot)
                mot_by_arm[aid] = raw_mot
            ev_f = d / f"{aid}.events.json"
            if _is_verified_file(ev_f, verified_index):
                events_by_arm[aid] = read_json(ev_f)
            else:
                if ev_f.is_file():
                    skipped_unreceipted.append(str(ev_f))
                if isinstance(runtime.get("events"), dict):
                    events_by_arm[aid] = runtime["events"]
    return sorted(arms, key=lambda arm: arm["arm_id"]), mot_by_arm, events_by_arm, runtime_by_arm, skipped_unreceipted


# ---------------------------------------------------------------------------
# Frozen Gate Adjudication (G1–G6) & Granular Phase 1 Research Decisions
# ---------------------------------------------------------------------------


def _pair_stats(
    raw_mot: dict[str, Any],
    trt_mot: dict[str, Any],
    *,
    spec: dict[str, Any],
    expected_sequences: set[str] | None,
    fp_cap: float | None = None,
    veh_cap: float | None = None,
    allow_fp_override: bool = True,
    require_false_revival: bool = False,
) -> dict[str, Any]:
    gi = spec["global_invariants"]
    gr = gi["guardrails"]
    r_sum, t_sum = raw_mot.get("summary") or {}, trt_mot.get("summary") or {}
    r_ps, t_ps = raw_mot.get("per_sequence") or {}, trt_mot.get("per_sequence") or {}

    def _agg_delta(key: str) -> float | None:
        rv, tv = _finite(r_sum.get(key)), _finite(t_sum.get(key))
        return (tv - rv) if (rv is not None and tv is not None) else None

    hota_h_agg = _agg_delta("HOTA_HUMAN")
    assa_h_agg = _agg_delta("AssA_HUMAN")
    idf1_h_agg = _agg_delta("IDF1_HUMAN")
    hota_v_agg = _agg_delta("HOTA_VEHICLE")
    hota_dw_agg = _agg_delta("HOTA_DETECTION_WEIGHTED")

    bs_kwargs = dict(
        resamples=int(gi["bootstrap_resamples"]),
        seed=int(gi["bootstrap_seed"]),
        min_sequences=int(gi["min_paired_sequences"]),
        expected_sequences=expected_sequences,
        min_expected_coverage=float(gi["min_expected_dev_sequence_coverage"]),
    )
    guardrails = evaluate_pair_guardrails(
        raw_mot, trt_mot,
        max_deta_drop=float(gr["max_deta_drop"]),
        max_fp_rel_increase=float(fp_cap if fp_cap is not None else gr["max_fp_rel_increase"]),
        allow_fp_override_with_mota_and_detw=allow_fp_override,
        max_tp_rel_drop=float(gr["max_tp_rel_drop_for_idsw"]),
        max_fn_rel_increase=float(gr["max_fn_rel_increase_for_idsw"]),
        max_vehicle_hota_drop=float(veh_cap if veh_cap is not None else gr["max_vehicle_hota_drop"]),
        require_det_weighted_non_regression=bool(gr["require_det_weighted_hota_non_regression"]),
        min_gt_dets_human=int(gi["min_gt_dets_human"]),
        min_gt_dets_vehicle=int(gi["min_gt_dets_vehicle"]),
        require_false_revival_guard=require_false_revival,
    )
    return {
        "complete": True,
        "HOTA_HUMAN_agg_delta": hota_h_agg,
        "AssA_HUMAN_agg_delta": assa_h_agg,
        "IDF1_HUMAN_agg_delta": idf1_h_agg,
        "HOTA_VEHICLE_agg_delta": hota_v_agg,
        "HOTA_DETECTION_WEIGHTED_agg_delta": hota_dw_agg,
        "HOTA_HUMAN_bootstrap": paired_sequence_bootstrap(r_ps, t_ps, category="HUMAN", metric="HOTA", trackeval_aggregate_delta=hota_h_agg, **bs_kwargs),
        "AssA_HUMAN_bootstrap": paired_sequence_bootstrap(r_ps, t_ps, category="HUMAN", metric="AssA", trackeval_aggregate_delta=assa_h_agg, **bs_kwargs),
        "IDF1_HUMAN_bootstrap": paired_sequence_bootstrap(r_ps, t_ps, category="HUMAN", metric="IDF1", trackeval_aggregate_delta=idf1_h_agg, **bs_kwargs),
        "guardrails": guardrails,
    }


def _adjudicate_g5b_conditional_motion(motion_audit_path: Path | None, spec: dict[str, Any],
                                       verified_index: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    g5b = spec["gates"]["G5"]["subgate_G5B_conditional_calibration"]
    if motion_audit_path is None or not _is_verified_file(motion_audit_path, verified_index):
        return {
            "verdict": "INCONCLUSIVE",
            "reason": "Missing verified held-out conditional motion calibration audit (G5B deferred/unexecuted)",
            "coverage_improved": None,
            "mean_ellipse_area_ratio": None,
        }
    data = read_json(motion_audit_path)
    level = str(g5b["nominal_level"])
    max_ratio = float(g5b["max_mean_ellipse_area_ratio_vs_reference"])
    # Support BOTH real drivesense.v2.motion_audit schema AND explicit conditional calibration summary schema
    slices_all = (data.get("slices") or {}).get("all") or {}
    ckpt_scores = ((slices_all.get("checkpoint") or {}).get("scores") or {}).get("ellipses") or {}
    ref_variant = "residual_before_calibration" if "residual_before_calibration" in slices_all else "kalman"
    ref_scores = ((slices_all.get(ref_variant) or {}).get("scores") or {}).get("ellipses") or {}
    ckpt_el = ckpt_scores.get(level) or {}
    ref_el = ref_scores.get(level) or {}

    ckpt_cov = _finite(ckpt_el.get("empirical_coverage"))
    ref_cov = _finite(ref_el.get("empirical_coverage"))
    ckpt_area = _finite(ckpt_el.get("mean_ellipse_area_px2"))
    ref_area = _finite(ref_el.get("mean_ellipse_area_px2"))
    if ckpt_cov is None or ref_cov is None or ckpt_area is None or ref_area is None or ref_area <= 0:
        return {
            "verdict": "INCONCLUSIVE",
            "reason": f"Motion audit missing required empirical_coverage or mean_ellipse_area_px2 at nominal={level}",
            "coverage_improved": None,
            "mean_ellipse_area_ratio": None,
        }
    area_ratio = float(ckpt_area / ref_area)
    cov_delta = float(ckpt_cov - ref_cov)
    cov_improved = cov_delta > 0.0
    area_ok = area_ratio <= max_ratio + 1e-12
    if cov_improved and area_ok:
        return {
            "verdict": "PASS",
            "reason": f"Conditional motion coverage improved ({ref_cov:.3f}->{ckpt_cov:.3f}) within area ratio {area_ratio:.3f} <= {max_ratio}",
            "reference_variant": ref_variant,
            "nominal_level": level,
            "coverage_delta": cov_delta,
            "mean_ellipse_area_ratio": area_ratio,
        }
    return {
        "verdict": "FAIL",
        "reason": f"Conditional motion failed area-bounded calibration (cov_delta={cov_delta:+.4f}, area_ratio={area_ratio:.3f}, max={max_ratio})",
        "reference_variant": ref_variant,
        "nominal_level": level,
        "coverage_delta": cov_delta,
        "mean_ellipse_area_ratio": area_ratio,
    }


def _adjudicate_gates(
    *,
    spec: dict[str, Any],
    arms_by_id: dict[str, dict[str, Any]],
    mot_by_arm: dict[str, dict[str, Any]],
    runtime_by_arm: dict[str, dict[str, Any]],
    pareto_report: dict[str, Any],
    paired_stats: dict[str, dict[str, Any]],
    audits_dir: Path,
    verified_index: dict[str, dict[str, Any]] | None,
    expected_sequences: set[str] | None,
    motion_audit_path: Path | None,
    equal_count_random_path: Path | None,
) -> dict[str, dict[str, Any]]:
    gates: dict[str, dict[str, Any]] = {}
    g_spec = spec["gates"]
    gi = spec["global_invariants"]

    # ---------------- G1: Observation Ceiling ----------------
    g1s = g_spec["G1"]
    cache_f = audits_dir / "e01b_cache_audit_dev.json"
    det_f = audits_dir / "e07_bdd_det_ap.json"
    c1_f = audits_dir.parent / "e06_oracle/C1_real_det_oracle_id_keep_fp.mot.json"
    a_f = audits_dir.parent / "e06_oracle/A_real_det_real_tracker.mot.json"

    h_rec = None
    if _is_verified_file(cache_f, verified_index):
        h_rec = _finite(((read_json(cache_f).get("by_group") or {}).get("HUMAN") or {}).get("standard_detector_recall_at_iou"))
    det_ap50 = None
    if _is_verified_file(det_f, verified_index):
        det_data = read_json(det_f)
        if not det_data.get("FILTERED_CACHE_NOT_STANDARD_AP"):
            det_ap50 = _finite((((det_data.get("per_class") or {}).get("pedestrian") or {}).get("all") or {}).get("AP50"))
    path_a_complete = (h_rec is not None) and (det_ap50 is not None)
    path_a_pass = path_a_complete and (h_rec >= g1s["path_a"]["human_standard_detector_recall_min"]) and (det_ap50 >= g1s["path_a"]["pedestrian_standard_ap50_min"])

    c1_gap = None
    c1_scope_ok = False
    if _is_verified_file(c1_f, verified_index) and _is_verified_file(a_f, verified_index):
        c1_m, a_m = read_json(c1_f), read_json(a_f)
        c1_h = _finite((c1_m.get("summary") or {}).get("HOTA_HUMAN"))
        a_h = _finite((a_m.get("summary") or {}).get("HOTA_HUMAN"))
        c1_scope_ok = set(c1_m.get("per_sequence") or {}) == set(a_m.get("per_sequence") or {})
        if c1_h is not None and a_h is not None and c1_scope_ok:
            c1_gap = float(c1_h - a_h)
    path_b_complete = c1_gap is not None
    path_b_pass = path_b_complete and (c1_gap >= g1s["path_b"]["min_hota_human_gap"])

    if path_a_pass or path_b_pass:
        g1_verdict = "PASS"
        g1_reason = f"Observation headroom confirmed (path_a_pass={path_a_pass}, path_b_pass={path_b_pass}, human_recall={h_rec}, ped_AP50={det_ap50}, oracle_C1_gap={c1_gap})"
    elif path_a_complete and path_b_complete:
        g1_verdict = "FAIL"
        g1_reason = f"Both Path A and Path B failed (human_recall={h_rec}, ped_AP50={det_ap50}, oracle_C1_gap={c1_gap})"
    else:
        g1_verdict = "INCONCLUSIVE"
        g1_reason = f"Incomplete G1 evidence (path_a_complete={path_a_complete} [recall={h_rec}, ped_AP50={det_ap50}], path_b_complete={path_b_complete} [C1_gap={c1_gap}])"
    gates["G1"] = {
        "verdict": g1_verdict,
        "reason": g1_reason,
        "c2_drop_fp_excluded_from_gate": True,
        "path_a": {"complete": path_a_complete, "passed": path_a_pass, "human_recall": h_rec, "pedestrian_ap50": det_ap50},
        "path_b": {"complete": path_b_complete, "passed": path_b_pass, "oracle_c1_gap": c1_gap, "scope_matched": c1_scope_ok},
    }

    # ---------------- G2: Calibration Recovery ----------------
    g2s = g_spec["G2"]
    cal_pair_ids = [k for k in paired_stats if k.startswith(("e03_", "e04_"))]
    complete_cal = [k for k in cal_pair_ids if paired_stats[k].get("complete")]
    if not complete_cal:
        gates["G2"] = {
            "verdict": "INCONCLUSIVE",
            "reason": "No complete strict calibration A/B pairs available",
            "subclaims": {"calibration_improves_attention_over_raw": None, "calibrated_attention_beats_heuristic": None},
        }
    else:
        passed_pairs: list[str] = []
        inconclusive_pairs: list[str] = []
        failed_pairs: list[str] = []
        beats_heuristic_arms: list[str] = []
        for pid in complete_cal:
            st = paired_stats[pid]
            gr_res = st["guardrails"]
            h_bs = st["HOTA_HUMAN_bootstrap"]
            a_bs = st["AssA_HUMAN_bootstrap"]
            h_agg = st.get("HOTA_HUMAN_agg_delta")
            a_agg = st.get("AssA_HUMAN_agg_delta")
            if gr_res["status"] == "MISSING_GUARDRAIL_EVIDENCE" or (not h_bs["statistically_valid_for_gate"] and not a_bs["statistically_valid_for_gate"]):
                inconclusive_pairs.append(pid)
                continue
            hota_win = (h_agg is not None and h_agg >= g2s["min_hota_human_delta"]
                        and h_bs["statistically_valid_for_gate"] and h_bs["ci95_low"] > 0.0)
            assa_win = (a_agg is not None and a_agg >= g2s["alt_min_assa_human_delta"]
                        and a_bs["statistically_valid_for_gate"] and a_bs["ci95_low"] > 0.0)
            if (hota_win or assa_win) and gr_res["all_passed"]:
                passed_pairs.append(pid)
                # Separate sub-claim: does this calibrated Attention arm ALSO beat matched heuristic?
                trt_arm = st["treatment"]
                heur_ref = "e02-full-heuristic" if "-full-" in trt_arm else "e02-cap4-uncertainty"
                if trt_arm in mot_by_arm and heur_ref in mot_by_arm:
                    vs_h = _pair_stats(mot_by_arm[heur_ref], mot_by_arm[trt_arm], spec=spec, expected_sequences=expected_sequences)
                    if (vs_h["guardrails"]["all_passed"]
                            and vs_h["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"]
                            and vs_h["HOTA_HUMAN_bootstrap"]["ci95_low"] > 0.0
                            and (vs_h["HOTA_HUMAN_agg_delta"] or 0.0) > 0.0):
                        beats_heuristic_arms.append(trt_arm)
            else:
                failed_pairs.append(pid)

        if passed_pairs:
            g2_v = "PASS"
            g2_r = f"Calibration improved Attention with all guardrails & CI95>0 on {passed_pairs} (beats_heuristic={beats_heuristic_arms})"
        elif inconclusive_pairs and not failed_pairs:
            g2_v = "INCONCLUSIVE"
            g2_r = f"Missing required guardrails or insufficient sequence support on {inconclusive_pairs}"
        elif inconclusive_pairs:
            g2_v = "INCONCLUSIVE"
            g2_r = f"Partial missing guardrails/sequences on {inconclusive_pairs}; failed={failed_pairs}"
        else:
            g2_v = "FAIL"
            g2_r = f"No calibration pair cleared HOTA (+{g2s['min_hota_human_delta']}) or AssA (+{g2s['alt_min_assa_human_delta']}) with guardrails across {failed_pairs}"
        gates["G2"] = {
            "verdict": g2_v,
            "reason": g2_r,
            "passed_pairs": passed_pairs,
            "failed_pairs": failed_pairs,
            "inconclusive_pairs": inconclusive_pairs,
            "subclaims": {
                "calibration_improves_attention_over_raw": bool(passed_pairs),
                "calibrated_attention_beats_heuristic": bool(beats_heuristic_arms),
                "calibrated_arms_beating_heuristic": beats_heuristic_arms,
            },
        }

    # ---------------- G3: Real Selective Temporal Activation ----------------
    g3s = g_spec["G3"]
    sel_arm = g3s["target_arm"]
    full_id = g3s["full_reference_arm"]
    noapp_id = g3s["no_app_reference_arm"]
    full_h = arms_by_id.get(full_id)
    no_app = arms_by_id.get(noapp_id)
    if (sel_arm not in arms_by_id or sel_arm not in runtime_by_arm or sel_arm not in mot_by_arm
            or full_h is None or not full_h.get("encoded_crops") or int(full_h["encoded_crops"]) <= 0
            or no_app is None or noapp_id not in mot_by_arm):
        gates["G3"] = {
            "verdict": "INCONCLUSIVE",
            "reason": f"Missing required G3 arms/references ({sel_arm}, valid {full_id} with crops>0, or {noapp_id})",
        }
    else:
        td = runtime_by_arm[sel_arm].get("temporal_diagnostics")
        if not isinstance(td, dict) or td.get("missing_query_pairs") is None:
            gates["G3"] = {"verdict": "INCONCLUSIVE", "reason": f"{sel_arm} missing temporal_diagnostics"}
        else:
            mq = _finite_int(td.get("missing_query_pairs"))
            sc = td.get("slice_counts") if isinstance(td.get("slice_counts"), dict) else {}
            mwh = _finite_int(sc.get("missing_with_history"))
            if mwh is None:
                mwh = _finite_int(td.get("missing_with_history_pairs"))
            missing_slices = [s for s in g3s["required_slices"] if _finite_int(sc.get(s)) is None]
            low_support_slices = [s for s in g3s["required_slices"] if _finite_int(sc.get(s)) is not None and int(sc[s]) < int(gi["min_slice_support"])]
            sel_crops = _finite_int(arms_by_id[sel_arm].get("encoded_crops"))
            full_crops = int(full_h["encoded_crops"])
            crop_ratio = (float(sel_crops) / float(full_crops)) if sel_crops is not None else None
            crops_ok = (crop_ratio is not None) and (crop_ratio <= float(g3s["max_crop_ratio_vs_full"]) + 1e-12)
            on_frontier = sel_arm in set(pareto_report.get("frontier_causal_online") or ())
            vs_noapp = _pair_stats(mot_by_arm[noapp_id], mot_by_arm[sel_arm], spec=spec, expected_sequences=expected_sequences)
            ci_bs = vs_noapp["HOTA_HUMAN_bootstrap"]
            gr_res = vs_noapp["guardrails"]

            if mq is None or mwh is None or missing_slices or crop_ratio is None or gr_res["status"] == "MISSING_GUARDRAIL_EVIDENCE":
                g3_v = "INCONCLUSIVE"
                g3_r = f"Incomplete G3 diagnostics/guardrails (mq={mq}, mwh={mwh}, missing_slices={missing_slices}, guardrails={gr_res['status']})"
            elif mq < int(g3s["min_missing_query_pairs"]) or mwh < int(g3s["min_missing_with_history_pairs"]):
                g3_v = "INCONCLUSIVE"
                g3_r = f"Insufficient missing-query support (missing={mq}<{g3s['min_missing_query_pairs']} or with_history={mwh}<{g3s['min_missing_with_history_pairs']})"
            elif not ci_bs["statistically_valid_for_gate"]:
                g3_v = "INCONCLUSIVE"
                g3_r = f"Insufficient sequence support for G3 paired CI vs {noapp_id}: {ci_bs['invalid_reasons']}"
            elif crops_ok and on_frontier and gr_res["all_passed"] and ci_bs["ci95_low"] > 0.0 and (vs_noapp["HOTA_HUMAN_agg_delta"] or 0.0) > 0.0:
                g3_v = "PASS"
                g3_r = f"Selective temporal active (mq={mq}, mwh={mwh}, ratio={crop_ratio:.3f}), on causal frontier, beats {noapp_id} with CI95_low={ci_bs['ci95_low']:+.4f} & all guardrails"
            elif crops_ok and on_frontier and gr_res["all_passed"] and ci_bs["ci95_low"] <= 0.0 <= ci_bs["ci95_high"]:
                g3_v = "INCONCLUSIVE"
                g3_r = f"INCONCLUSIVE_WITHIN_NOISE: on causal frontier but 95% bootstrap CI straddles 0 [{ci_bs['ci95_low']:+.4f}, {ci_bs['ci95_high']:+.4f}]"
            else:
                g3_v = "FAIL"
                g3_r = f"Selective temporal failed budget/frontier/CI/guardrail gate (crops_ok={crops_ok}, on_frontier={on_frontier}, ci_low={ci_bs['ci95_low']}, violations={gr_res['violations']})"
            gates["G3"] = {
                "verdict": g3_v,
                "reason": g3_r,
                "missing_query_pairs": mq,
                "missing_with_history_pairs": mwh,
                "slice_counts": sc,
                "low_support_slices": low_support_slices,
                "empirical_crop_ratio_vs_full": crop_ratio,
                "on_causal_online_frontier": on_frontier,
                "vs_no_appearance": vs_noapp,
            }

    # ---------------- G4: Matched-Resource Budget Curve ----------------
    g4s = g_spec["G4"]
    if not no_app or not full_h or noapp_id not in mot_by_arm or full_id not in mot_by_arm:
        gates["G4"] = {"verdict": "INCONCLUSIVE", "reason": f"Missing {noapp_id} or {full_id} MOT outputs"}
    else:
        noapp_rt = runtime_by_arm.get(noapp_id) or {}
        noapp_crops = _finite_int(noapp_rt.get("encoded_crops"))
        noapp_calls = _finite_int(noapp_rt.get("feature_extraction_calls"))
        if noapp_calls is None:
            noapp_calls = _finite_int(noapp_rt.get("encoder_calls"))
        zero_app_verified = (noapp_crops == 0) and (noapp_calls == 0)

        full_crops = _finite_int(full_h.get("encoded_crops"))
        full_vs_noapp = _pair_stats(mot_by_arm[noapp_id], mot_by_arm[full_id], spec=spec, expected_sequences=expected_sequences)
        full_gain_h = full_vs_noapp.get("HOTA_HUMAN_agg_delta")
        full_gain_dw = full_vs_noapp.get("HOTA_DETECTION_WEIGHTED_agg_delta")

        if not zero_app_verified or full_crops is None or full_crops <= 0 or full_gain_h is None or full_gain_dw is None:
            gates["G4"] = {
                "verdict": "INCONCLUSIVE",
                "reason": f"Zero-appearance verification ({zero_app_verified}) or full-reference metrics incomplete",
            }
        else:
            app_has_value = (
                full_gain_h >= float(g4s["min_full_gain_hota_human"])
                and full_gain_dw >= 0.0
                and full_vs_noapp["guardrails"]["all_passed"]
                and full_vs_noapp["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"]
                and full_vs_noapp["HOTA_HUMAN_bootstrap"]["ci95_low"] > 0.0
            )
            efficient_winners: list[str] = []
            efficient_inconclusive: list[str] = []
            for aid, arm in sorted(arms_by_id.items()):
                if not aid.startswith("e02-") or aid in (noapp_id, full_id, "e02-fixed-count4-random"):
                    continue
                if arm.get("arm_category") != "causal_online" or aid not in mot_by_arm:
                    continue
                ac = _finite_int(arm.get("encoded_crops"))
                if ac is None or ac > float(g4s["max_selective_crop_ratio_vs_full"]) * full_crops + 1e-9:
                    continue
                st = _pair_stats(mot_by_arm[noapp_id], mot_by_arm[aid], spec=spec, expected_sequences=expected_sequences)
                if st["guardrails"]["status"] == "MISSING_GUARDRAIL_EVIDENCE" or not st["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"]:
                    efficient_inconclusive.append(aid)
                    continue
                dh = st.get("HOTA_HUMAN_agg_delta")
                ddw = st.get("HOTA_DETECTION_WEIGHTED_agg_delta")
                if (dh is not None and ddw is not None
                        and dh >= float(g4s["min_fraction_of_full_gain_hota_human"]) * full_gain_h
                        and (full_gain_dw <= 0 or ddw >= float(g4s["min_fraction_of_full_gain_det_weighted"]) * full_gain_dw)
                        and st["guardrails"]["all_passed"]
                        and st["HOTA_HUMAN_bootstrap"]["ci95_low"] > 0.0):
                    efficient_winners.append(aid)

            # Strict evaluated equal-count random check (Level A plan-only & Level D fixed-count4 NEVER pass!)
            rand_status = "UNPROVEN_MISSING_EVALUATED_EQUAL_COUNT_RANDOM"
            beats_random = False
            if equal_count_random_path is not None and _is_verified_file(equal_count_random_path, verified_index):
                rdata = read_json(equal_count_random_path)
                level = rdata.get("evidence_level")
                if level == EVIDENCE_LEVEL_PLAN_ONLY or not rdata.get("supports_tracking_metric_claims"):
                    rand_status = "REJECTED_PLAN_ONLY_NO_TRACKING_EVALUATION"
                elif level == EVIDENCE_LEVEL_FIXED_COUNT4 or not rdata.get("supports_strict_equal_count_g4"):
                    rand_status = "REJECTED_NOT_STRICT_EQUAL_COUNT_EVIDENCE"
                elif level == EVIDENCE_LEVEL_CLOSED_LOOP and rdata.get("reference_arm_id") in efficient_winners and rdata.get("random_mot_path"):
                    rmot_p = Path(rdata["random_mot_path"])
                    if rmot_p.is_file():
                        vs_rand = _pair_stats(read_json(rmot_p), mot_by_arm[rdata["reference_arm_id"]], spec=spec, expected_sequences=expected_sequences)
                        if (vs_rand["guardrails"]["all_passed"]
                                and vs_rand["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"]
                                and vs_rand["HOTA_HUMAN_bootstrap"]["ci95_low"] > 0.0
                                and (vs_rand["HOTA_HUMAN_agg_delta"] or 0.0) > 0.0):
                            beats_random = True
                            rand_status = "VERIFIED_BEATS_EVALUATED_EQUAL_COUNT_RANDOM"
                        else:
                            rand_status = "FAILED_TO_BEAT_EVALUATED_EQUAL_COUNT_RANDOM"

            if full_gain_h < float(g4s["min_full_gain_hota_human"]):
                g4_v = "FAIL"
                g4_r = f"Full appearance gain over {noapp_id} is only {full_gain_h:+.4f} (< +{g4s['min_full_gain_hota_human']:.3f})"
            elif app_has_value and efficient_winners and beats_random:
                g4_v = "PASS"
                g4_r = f"Appearance valuable ({full_gain_h:+.4f}), causal arms {efficient_winners} achieve >=90% gain at <=60% crops AND beat evaluated equal-count random"
            elif rand_status == "FAILED_TO_BEAT_EVALUATED_EQUAL_COUNT_RANDOM":
                g4_v = "FAIL"
                g4_r = f"Causal selective arm failed to beat evaluated equal-count random control ({rand_status})"
            elif not efficient_winners and not efficient_inconclusive and full_vs_noapp["guardrails"]["status"] != "MISSING_GUARDRAIL_EVIDENCE" and full_vs_noapp["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"]:
                g4_v = "FAIL"
                g4_r = "No causal arm achieved >=90% of full-appearance gain on both HOTA_HUMAN and HOTA_DETECTION_WEIGHTED within 60% crops"
            else:
                g4_v = "INCONCLUSIVE"
                g4_r = f"G4 incomplete: appearance_has_value={app_has_value}, efficient_winners={efficient_winners}, equal_count_random={rand_status}"

            gates["G4"] = {
                "verdict": g4_v,
                "reason": g4_r,
                "zero_appearance_verified": zero_app_verified,
                "full_gain_hota_human": full_gain_h,
                "full_gain_hota_det_weighted": full_gain_dw,
                "subclaims": {
                    "appearance_has_value": app_has_value,
                    "causal_selective_has_resource_efficiency": bool(efficient_winners),
                    "causal_efficient_arms": efficient_winners,
                    "selective_beats_evaluated_equal_count_random": beats_random,
                    "equal_count_random_status": rand_status,
                },
            }

    # ---------------- G5: Probabilistic Motion Recovery (G5A) + Conditional Calibration (G5B) ----------------
    g5a_spec = g_spec["G5"]["subgate_G5A_motion_recovery"]
    m_pairs = [k for k in paired_stats if k.startswith("e05_") and paired_stats[k].get("complete")]
    if not m_pairs:
        g5a = {"verdict": "INCONCLUSIVE", "reason": "No complete E05 motion recovery A/B pairs"}
    else:
        passed_m: list[str] = []
        failed_m: list[str] = []
        inconc_m: list[str] = []
        for pid in m_pairs:
            st = paired_stats[pid]
            trt = st["treatment"]
            rt = runtime_by_arm.get(trt) or {}
            mr = rt.get("v2_motion_recovery")
            if not isinstance(mr, dict) and isinstance(rt.get("v2"), dict):
                mr = rt["v2"].get("v2_motion_recovery")
            gen = _finite_int((mr or {}).get("aux_candidates_generated"))
            com = _finite_int((mr or {}).get("aux_matched_committed"))
            if gen is None or com is None or gen < int(g5a_spec["min_aux_candidates_generated"]) or com < int(g5a_spec["min_aux_matched_committed"]):
                inconc_m.append(f"{pid}:low_or_missing_aux(gen={gen},com={com})")
                continue
            gr_m = st["guardrails"]
            assa_bs, idf1_bs = st["AssA_HUMAN_bootstrap"], st["IDF1_HUMAN_bootstrap"]
            if gr_m["status"] == "MISSING_GUARDRAIL_EVIDENCE" or (not assa_bs["statistically_valid_for_gate"] and not idf1_bs["statistically_valid_for_gate"]):
                inconc_m.append(f"{pid}:missing_guardrails_or_sequences")
                continue
            assa_win = (assa_bs["statistically_valid_for_gate"] and assa_bs["ci95_low"] > 0.0 and (st.get("AssA_HUMAN_agg_delta") or 0.0) > 0.0)
            idf1_win = (idf1_bs["statistically_valid_for_gate"] and idf1_bs["ci95_low"] > 0.0 and (st.get("IDF1_HUMAN_agg_delta") or 0.0) > 0.0)
            if (assa_win or idf1_win) and gr_m["all_passed"]:
                passed_m.append(pid)
            else:
                failed_m.append(f"{pid}:violations={gr_m['violations']}")
        if passed_m:
            g5a = {"verdict": "PASS", "reason": f"Motion recovery active & improved AssA/IDF1 within <=3% FP & <=0.003 VEH drop: {passed_m}", "passed_pairs": passed_m}
        elif inconc_m and not failed_m:
            g5a = {"verdict": "INCONCLUSIVE", "reason": f"Motion recovery evidence incomplete/low support: {inconc_m}"}
        elif inconc_m:
            g5a = {"verdict": "INCONCLUSIVE", "reason": f"Mixed incomplete/failed E05 pairs: inconc={inconc_m}, failed={failed_m}"}
        else:
            g5a = {"verdict": "FAIL", "reason": f"Motion recovery failed gain or strict <=3% FP / <=0.003 VEH / false-revival guardrails: {failed_m}"}

    g5b = _adjudicate_g5b_conditional_motion(motion_audit_path, spec, verified_index)
    if g5a["verdict"] == "PASS" and g5b["verdict"] == "PASS":
        g5_v, g5_r = "PASS", f"Both G5A motion recovery and G5B area-bounded conditional calibration passed"
    elif g5a["verdict"] == "FAIL" or g5b["verdict"] == "FAIL":
        g5_v, g5_r = "FAIL", f"G5A={g5a['verdict']} ({g5a['reason']}); G5B={g5b['verdict']} ({g5b['reason']})"
    else:
        g5_v, g5_r = "INCONCLUSIVE", f"G5A={g5a['verdict']}; G5B={g5b['verdict']} (both required for full G5 PASS)"
    gates["G5"] = {
        "verdict": g5_v,
        "reason": g5_r,
        "G5A_motion_recovery": g5a,
        "G5B_conditional_motion_calibration": g5b,
    }

    # ---------------- G6: Road Semantics (Non-Blocking for Core Option C) ----------------
    road_f = audits_dir / "e01a_road_mask_audit.json"
    if not _is_verified_file(road_f, verified_index):
        gates["G6"] = {
            "verdict": "INCONCLUSIVE",
            "reason": "Missing verified E01A road mask audit; road semantics remain disabled",
            "online_tracking_remains_disabled": True,
            "schema_confirmation_does_not_imply_tracking_gain": True,
        }
    else:
        verdict = read_json(road_f).get("verdict") or {}
        if verdict.get("schema_decision") not in (None, "ABSTAIN") and verdict.get("evidence_grade") == "A_CONFIRMED":
            gates["G6"] = {
                "verdict": "PASS",
                "reason": f"Confirmed {verdict['schema_decision']} (Grade A); online road feedback remains disabled until independent tracking evidence",
                "online_tracking_remains_disabled": True,
                "schema_confirmation_does_not_imply_tracking_gain": True,
            }
        else:
            gates["G6"] = {
                "verdict": "INCONCLUSIVE",
                "reason": f"Road schema verdict={verdict.get('schema_decision')} ({verdict.get('evidence_grade')}); keep disabled",
                "online_tracking_remains_disabled": True,
                "schema_confirmation_does_not_imply_tracking_gain": True,
            }

    return gates


def compute_phase1_decisions(gates: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """Compute granular independent pillar decisions + overall Phase 1 recommendation (requires G1–G5 for FULL_GO)."""
    independent = {
        "DETECTOR_REMEDIATION_REQUIRED": gates["G1"]["verdict"] == "FAIL",
        "CALIBRATED_ASSOCIATION_SUPPORTED": gates["G2"]["verdict"] == "PASS",
        "SELECTIVE_TEMPORAL_SUPPORTED": gates["G3"]["verdict"] == "PASS",
        "RESOURCE_SCHEDULING_SUPPORTED": gates["G4"]["verdict"] == "PASS",
        "MOTION_RECOVERY_SUPPORTED": (gates["G5"].get("G5A_motion_recovery") or {}).get("verdict") == "PASS",
        "CONDITIONAL_MOTION_SUPPORTED": (gates["G5"].get("G5B_conditional_motion_calibration") or {}).get("verdict") == "PASS",
        "ROAD_SEMANTICS_SCHEMA_CONFIRMED_NON_BLOCKING": gates["G6"]["verdict"] == "PASS",
    }
    core_verdicts = [gates[g]["verdict"] for g in ("G1", "G2", "G3", "G4", "G5")]
    any_pillar_supported = any(
        independent[k] for k in (
            "CALIBRATED_ASSOCIATION_SUPPORTED", "SELECTIVE_TEMPORAL_SUPPORTED",
            "RESOURCE_SCHEDULING_SUPPORTED", "MOTION_RECOVERY_SUPPORTED", "CONDITIONAL_MOTION_SUPPORTED",
        )
    )
    if all(v == "PASS" for v in core_verdicts):
        overall = "OPTION_C_FULL_GO"
    elif gates["G1"]["verdict"] == "FAIL":
        overall = "DETECTOR_REMEDIATION_REQUIRED"
    elif any_pillar_supported:
        overall = "OPTION_C_PARTIAL_SUPPORT"
    elif any(v == "FAIL" for v in core_verdicts):
        overall = "OPTION_C_NO_GO"
    else:
        overall = "INCONCLUSIVE"
    return overall, independent


# ---------------------------------------------------------------------------
# Top-Level Synthesis Entrypoint
# ---------------------------------------------------------------------------


def synthesize_e08(
    *,
    arms_root: Path,
    audits_dir: Path,
    matrix_path: Path,
    output_dir: Path,
    gate_spec_path: Path | None = None,
    split_policy_path: Path | None = None,
    receipts_dir: Path | None = None,
    motion_audit_path: Path | None = None,
    equal_count_random_path: Path | None = None,
) -> dict[str, Any]:
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = load_gate_spec(gate_spec_path)
    verified_index = build_verified_receipt_index(receipts_dir)
    matrix_path = Path(matrix_path).resolve()
    matrix_data = read_json(matrix_path)
    cases = matrix_data.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("E08 requires a registered matrix with case IDs")
    registered = {file_name(aid, "E08 case ID") for aid in cases}
    expected_sequences = set(load_policy(split_policy_path)["development"]) if split_policy_path is not None else None

    arms, mot_by_arm, events_by_arm, runtime_by_arm, skipped_unreceipted = _collect_arm_artifacts(
        Path(arms_root).resolve(), verified_index, matrix_path, registered, split_policy_path,
    )
    arms_by_id = {a["arm_id"]: a for a in arms}

    full_crops = _finite_int((arms_by_id.get("e02-full-heuristic") or {}).get("encoded_crops"))
    for arm in arms:
        ac = _finite_int(arm.get("encoded_crops"))
        if full_crops and full_crops > 0 and ac is not None:
            arm["empirical_crop_ratio_vs_full"] = round(float(ac) / float(full_crops), 4)
        else:
            arm["empirical_crop_ratio_vs_full"] = None

    pareto_report = analyze_pareto(arms) if arms else {"frontier_causal_online": [], "frontier_all": [], "arms": []}
    write_pareto_report(pareto_report, json_path=out / "e08_pareto_frontier.json", csv_path=out / "e08_pareto_frontier.csv")

    paired_stats: dict[str, dict[str, Any]] = {}
    g5a_spec = spec["gates"]["G5"]["subgate_G5A_motion_recovery"]
    for pair in matrix_data.get("strict_ab_pairs") or []:
        pid, raw_id, trt_id = pair["id"], pair["raw"], pair["treatment"]
        if raw_id not in mot_by_arm or trt_id not in mot_by_arm:
            paired_stats[pid] = {
                "raw": raw_id, "treatment": trt_id, "complete": False,
                "status": "INSUFFICIENT_EVIDENCE_MISSING_ARM",
            }
            continue
        is_g5 = pid.startswith("e05_")
        st = _pair_stats(
            mot_by_arm[raw_id], mot_by_arm[trt_id],
            spec=spec, expected_sequences=expected_sequences,
            fp_cap=float(g5a_spec["max_fp_rel_increase"]) if is_g5 else None,
            veh_cap=float(g5a_spec["max_vehicle_hota_drop"]) if is_g5 else None,
            allow_fp_override=not is_g5,
            require_false_revival=is_g5,
        )
        st.update({"raw": raw_id, "treatment": trt_id})
        paired_stats[pid] = st

    road_service_summary = {
        aid: summarize_road_events(ev, (runtime_by_arm.get(aid) or {}).get("measurement_mode"))
        for aid, ev in sorted(events_by_arm.items())
    }

    gates = _adjudicate_gates(
        spec=spec, arms_by_id=arms_by_id, mot_by_arm=mot_by_arm, runtime_by_arm=runtime_by_arm,
        pareto_report=pareto_report, paired_stats=paired_stats, audits_dir=Path(audits_dir).resolve(),
        verified_index=verified_index, expected_sequences=expected_sequences,
        motion_audit_path=motion_audit_path, equal_count_random_path=equal_count_random_path,
    )
    overall_decision, independent_decisions = compute_phase1_decisions(gates)

    adjudication = {
        "protocol": SYNTHESIS_PROTOCOL,
        "gate_spec_protocol": spec["protocol"],
        "advisory_only_not_phase1_training_authorization": True,
        "phase1_decision": overall_decision,
        "independent_decisions": independent_decisions,
        "paced_service_scope_note": PACED_SERVICE_SCOPE_NOTE,
        "evidence_integrity_audit": {
            "receipt_verification_active": verified_index is not None,
            "verified_receipt_files": len(verified_index) if verified_index is not None else None,
            "skipped_unreceipted_or_tampered_files": skipped_unreceipted,
        },
        "arms_evaluated": len(arms),
        "pareto_frontier": pareto_report,
        "paired_ab_statistics": paired_stats,
        "road_event_diagnostics": road_service_summary,
        "gates": gates,
    }
    write_json(out / "e08_scientific_adjudication.json", adjudication)
    write_json(out / "PHASE0B_EXECUTION_INVENTORY.json", {
        "protocol": SYNTHESIS_PROTOCOL,
        "arms": [a["arm_id"] for a in arms],
        "complete_ab_pairs": [k for k, v in paired_stats.items() if v.get("complete")],
        "incomplete_ab_pairs": [k for k, v in paired_stats.items() if not v.get("complete")],
        "skipped_unreceipted_files": skipped_unreceipted,
    })

    md_en = [
        "# DriveSense-X V2.1 Phase 0B — Phase 1 Go/No-Go Adjudication Report",
        "",
        f"**Overall Advisory Decision**: `{overall_decision}` *(research recommendation only; NOT automatic Phase 1 training authorization)*  ",
        f"**Gate Specification**: `{spec['protocol']}`  ",
        f"**Evaluated Arms**: `{len(arms)}`  ",
        f"**Causal Online Pareto Frontier**: `{pareto_report.get('frontier_causal_online', [])}`",
        "",
        "## Independent Pillar Decisions",
        *[f"- **{k}**: `{v}`" for k, v in independent_decisions.items()],
        "",
        "## Frozen Gate Verdicts (G1–G6)",
        "| Gate | Verdict | Evidence / Reason |",
        "| :---: | :---: | :--- |",
        *[f"| **{gid}** | `{g['verdict']}` | {g['reason']} |" for gid, g in sorted(gates.items())],
        "",
        "## Paced Deadline Service Scope Note",
        PACED_SERVICE_SCOPE_NOTE,
        "",
    ]
    (out / "PHASE1_GO_NOGO_REPORT.md").write_text("\n".join(md_en), encoding="utf-8")

    md_zh = [
        "# DriveSense-X V2.1 Phase 0B 科研诊断与 Phase 1 裁决总结（中文）",
        "",
        f"- **总体科研建议**：`{overall_decision}`（仅属科研建议，不构成自动启动 Phase 1 训练的授权）",
        f"- **冻结门禁规范**：`{spec['protocol']}`",
        f"- **已评估实验臂数量**：`{len(arms)}`",
        f"- **因果在线 Pareto 前沿**：`{pareto_report.get('frontier_causal_online', [])}`",
        "",
        "## 各子方向独立裁决",
        *[f"- **{k}**：`{v}`" for k, v in independent_decisions.items()],
        "",
        "## 冻结科研门禁裁决（G1–G6）",
        "| 门禁 | 裁决 | 证据说明 |",
        "| :---: | :---: | :--- |",
        *[f"| **{gid}** | `{g['verdict']}` | {g['reason']} |" for gid, g in sorted(gates.items())],
        "",
        "## 道路事件诊断与实时截止时间服务边界",
        PACED_SERVICE_SCOPE_NOTE,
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
    parser.add_argument("--gate-spec", type=Path, default=DEFAULT_GATE_SPEC)
    parser.add_argument("--split-policy", type=Path, default=None)
    parser.add_argument("--receipts-dir", type=Path, default=None)
    parser.add_argument("--motion-audit", type=Path, default=None)
    parser.add_argument("--equal-count-random", type=Path, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    adj = synthesize_e08(
        arms_root=args.arms_root,
        audits_dir=args.audits_dir,
        matrix_path=args.matrix,
        output_dir=args.output_dir,
        gate_spec_path=args.gate_spec,
        split_policy_path=args.split_policy,
        receipts_dir=args.receipts_dir,
        motion_audit_path=args.motion_audit,
        equal_count_random_path=args.equal_count_random,
    )
    print(json.dumps({
        "phase1_decision": adj["phase1_decision"],
        "independent_decisions": adj["independent_decisions"],
        "gates": {k: v["verdict"] for k, v in adj["gates"].items()},
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
