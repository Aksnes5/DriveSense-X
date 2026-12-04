"""Comprehensive adversarial counterexamples (18/18), valid positive examples, and real-producer
schema compatibility tests for DriveSense-X V2.1 frozen scientific gates (Phase 0A Section 9).
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from drivesense.datasets.common import write_json
from drivesense.evaluation import build_mot_summary
from drivesense.events import nested_counts, sequence_metrics
from drivesense.v2.cache_audit import audit_frame_pairs
from drivesense.v2.det_eval import evaluate_coco_protocol_numpy
from drivesense.v2.equal_count_random import (
    EVIDENCE_LEVEL_CLOSED_LOOP,
    EVIDENCE_LEVEL_COMMON_STATE_CF,
    EVIDENCE_LEVEL_PLAN_ONLY,
    run_common_state_random_counterfactual,
    sample_common_state_equal_count_random,
    summarize_closed_loop_random_comparison,
)
from drivesense.v2.motion_audit import _summarize as motion_audit_summarize
from drivesense.v2.oracle_diagnostic import run_real_detections_with_oracle_identity
from scripts.phase0b.acceptance import (
    ENGINEERING_VALIDATED,
    INCONCLUSIVE,
    SCIENTIFIC_FAIL,
    SCIENTIFIC_PASS,
    validate_task_acceptance,
)
from scripts.phase0b.prepare_det_dev_subset import prepare_det_dev_subset
from scripts.phase0b.resolve_server_assets import resolve_server_assets
from scripts.phase0b.run_e08_synthesis import (
    compute_phase1_decisions,
    paired_sequence_bootstrap,
    summarize_road_events,
    synthesize_e08,
)
from scripts.phase0b.watchdog import WatchdogDAGRunner
from tests.test_v2_1_phase0b_rehearsal import _make_synthetic_server_root


MATRIX_PATH = Path("configs/phase0b/matrix.phase0b.json")


def _make_mot_payload(
    *,
    seq_names: list[str] = ("seq0", "seq1", "seq2", "seq3", "seq4", "seq5"),
    hota_h: float = 0.40,
    deta_h: float = 0.45,
    assa_h: float = 0.36,
    idf1_h: float = 0.44,
    idsw_h: int = 10,
    tp_h: int = 200,
    fp_h: int = 40,
    fn_h: int = 50,
    hota_v: float = 0.55,
    tp_v: int = 800,
    fp_v: int = 100,
    fn_v: int = 100,
    seq_jitter: list[float] | None = None,
    drop_summary_keys: tuple[str, ...] = (),
) -> dict:
    """Build a realistic .mot.json using the REAL drivesense.evaluation.build_mot_summary()."""
    gt_h = tp_h + fn_h
    gt_v = tp_v + fn_v
    mota_h = 1.0 - (fp_h + fn_h + idsw_h) / max(gt_h, 1)
    mota_v = 1.0 - (fp_v + fn_v + 5) / max(gt_v, 1)
    gt_all = gt_h + gt_v
    tp_all, fp_all, fn_all, idsw_all = tp_h + tp_v, fp_h + fp_v, fn_h + fn_v, idsw_h + 5
    mota_all = 1.0 - (fp_all + fn_all + idsw_all) / max(gt_all, 1)
    deta_all = tp_all / max(tp_all + fp_all + fn_all, 1)
    assa_all = (assa_h * tp_h + 0.52 * tp_v) / max(tp_all, 1)
    hota_all = float(np.sqrt(max(0.0, deta_all * assa_all)))
    idf1_all = (idf1_h * gt_h + 0.58 * gt_v) / max(gt_all, 1)
    metrics = {
        "pedestrian": {
            "HOTA": hota_h, "DetA": deta_h, "AssA": assa_h, "MOTA": mota_h,
            "IDSW": idsw_h, "IDF1": idf1_h, "TP": tp_h, "FP": fp_h, "FN": fn_h, "GT_Dets": gt_h,
        },
        "car": {
            "HOTA": hota_v, "DetA": 0.60, "AssA": 0.52, "MOTA": mota_v,
            "IDSW": 5, "IDF1": 0.58, "TP": tp_v, "FP": fp_v, "FN": fn_v, "GT_Dets": gt_v,
        },
        "HUMAN": {
            "HOTA": hota_h, "DetA": deta_h, "AssA": assa_h, "MOTA": mota_h,
            "IDSW": idsw_h, "IDF1": idf1_h, "TP": tp_h, "FP": fp_h, "FN": fn_h, "GT_Dets": gt_h,
        },
        "VEHICLE": {
            "HOTA": hota_v, "DetA": 0.60, "AssA": 0.52, "MOTA": mota_v,
            "IDSW": 5, "IDF1": 0.58, "TP": tp_v, "FP": fp_v, "FN": fn_v, "GT_Dets": gt_v,
        },
        "cls_comb_cls_av": {
            "HOTA": 0.5 * (hota_h + hota_v), "DetA": 0.5 * (deta_h + 0.60), "AssA": 0.5 * (assa_h + 0.52),
            "MOTA": 0.5 * (mota_h + mota_v), "IDF1": 0.5 * (idf1_h + 0.58),
            "IDSW": idsw_all, "TP": tp_all, "FP": fp_all, "FN": fn_all, "GT_Dets": gt_all,
        },
        "cls_comb_det_av": {
            "HOTA": hota_all, "DetA": deta_all, "AssA": assa_all,
            "MOTA": mota_all, "IDF1": idf1_all,
            "IDSW": idsw_all, "TP": tp_all, "FP": fp_all, "FN": fn_all, "GT_Dets": gt_all,
        },
    }
    summary = build_mot_summary(metrics)
    for k in drop_summary_keys:
        summary.pop(k, None)
    jitters = seq_jitter if seq_jitter is not None else [0.0] * len(seq_names)
    per_sequence = {}
    for s, j in zip(seq_names, jitters):
        per_sequence[s] = {
            "HUMAN": {
                "HOTA": hota_h + j, "DetA": deta_h, "AssA": assa_h + j,
                "IDF1": idf1_h + j, "GT_Dets": max(1, gt_h // max(len(seq_names), 1)),
            },
            "VEHICLE": {"HOTA": hota_v, "GT_Dets": max(1, gt_v // max(len(seq_names), 1))},
        }
    return {"method": "TrackEval BDD100K validation", "metrics": metrics, "summary": summary, "per_sequence": per_sequence}


def _write_arm(
    arms_root: Path,
    arm_id: str,
    *,
    mot: dict,
    encoded_crops: int,
    feature_extraction_calls: int | None = None,
    temporal_diagnostics: dict | None = None,
    v2_motion_recovery: dict | None = None,
    measurement_mode: str = "cache_replay",
) -> None:
    d = arms_root / arm_id
    d.mkdir(parents=True, exist_ok=True)
    res = {
        "encoded_crops": encoded_crops,
        "measurement_mode": measurement_mode,
        "run_profile": "no-appearance" if encoded_crops == 0 else "selective",
        "effective_modules": {"association": "heuristic", "scheduler": "uncertainty"},
    }
    if feature_extraction_calls is not None:
        res["feature_extraction_calls"] = feature_extraction_calls
    if temporal_diagnostics is not None:
        res["temporal_diagnostics"] = temporal_diagnostics
    if v2_motion_recovery is not None:
        res["v2_motion_recovery"] = v2_motion_recovery
    write_json(d / "results.json", [{"case": arm_id, "status": "passed", "result": res}])
    write_json(d / f"{arm_id}.mot.json", mot)


def _write_motion_audit(path: Path, *, ref_cov: float, ckpt_cov: float, ref_area: float, ckpt_area: float) -> None:
    write_json(path, {
        "protocol": "drivesense-v2-held-out-motion-audit-v1",
        "slices": {
            "all": {
                "kalman": {"rows": 300, "scores": {"ellipses": {"0.9": {"nominal": 0.9, "empirical_coverage": ref_cov, "mean_ellipse_area_px2": ref_area}}}},
                "checkpoint": {"rows": 300, "scores": {"ellipses": {"0.9": {"nominal": 0.9, "empirical_coverage": ckpt_cov, "mean_ellipse_area_px2": ckpt_area}}}},
            }
        },
    })


def _build_all_pass_fixture(base: Path) -> tuple[Path, Path, Path, Path]:
    """Build a complete valid positive scenario where G1–G6 ALL genuinely pass -> OPTION_C_FULL_GO."""
    arms_root = base / "arms"
    audits_dir = base / "audits"
    oracle_dir = base / "e06_oracle"
    for d in (arms_root, audits_dir, oracle_dir):
        d.mkdir(parents=True, exist_ok=True)

    # G1 Path A & Path B valid positive
    write_json(audits_dir / "e01b_cache_audit_dev.json", {
        "by_group": {"HUMAN": {"standard_detector_recall_at_iou": 0.62}},
    })
    write_json(audits_dir / "e07_bdd_det_ap.json", {
        "FILTERED_CACHE_NOT_STANDARD_AP": False,
        "per_class": {"pedestrian": {"all": {"AP50": 0.45}}},
    })
    write_json(oracle_dir / "A_real_det_real_tracker.mot.json", _make_mot_payload(hota_h=0.36))
    write_json(oracle_dir / "C1_real_det_oracle_id_keep_fp.mot.json", _make_mot_payload(hota_h=0.43))

    # G6 Grade A confirmed
    write_json(audits_dir / "e01a_road_mask_audit.json", {
        "verdict": {"schema_decision": "BGR_EXACT_CONFIRMED", "evidence_grade": "A_CONFIRMED"},
    })

    # E02 baselines (no-app, full, cap4 selective)
    _write_arm(arms_root, "e02-no-appearance-heuristic", mot=_make_mot_payload(hota_h=0.35, assa_h=0.30, idf1_h=0.38),
               encoded_crops=0, feature_extraction_calls=0)
    _write_arm(arms_root, "e02-full-heuristic", mot=_make_mot_payload(hota_h=0.41, assa_h=0.37, idf1_h=0.45),
               encoded_crops=1000, feature_extraction_calls=200)
    _write_arm(arms_root, "e02-cap4-uncertainty", mot=_make_mot_payload(hota_h=0.408, assa_h=0.368, idf1_h=0.448),
               encoded_crops=500, feature_extraction_calls=120)

    # Evaluated closed-loop equal-count random control that loses to e02-cap4-uncertainty
    rand_mot = base / "eval_equal_count_random.mot.json"
    write_json(rand_mot, _make_mot_payload(hota_h=0.375, assa_h=0.33, idf1_h=0.41))
    eq_rand_eval = base / "equal_count_random_eval.json"
    write_json(eq_rand_eval, {
        **summarize_closed_loop_random_comparison(
            reference_arm={"arm_id": "e02-cap4-uncertainty", "encoded_crops": 500},
            random_arm={"arm_id": "e02-closed-loop-equal-count-random", "encoded_crops": 505},
            is_fixed_count4=False,
        ),
        "supports_tracking_metric_claims": True,
        "random_mot_path": str(rand_mot),
    })

    # G2: E03 D1 BCE full raw -> corrected (+0.025 HOTA_HUMAN, beats heuristic too)
    _write_arm(arms_root, "e03-d1-bce-full-raw", mot=_make_mot_payload(hota_h=0.37, assa_h=0.32),
               encoded_crops=1000, feature_extraction_calls=200)
    _write_arm(arms_root, "e03-d1-bce-full-corrected", mot=_make_mot_payload(hota_h=0.425, assa_h=0.39),
               encoded_crops=1000, feature_extraction_calls=200)

    # G3: E04 selective corrected (active >=200 missing, >=100 with history, <=65% crops, on causal frontier, CI>0 vs no-app)
    _write_arm(
        arms_root, "e04-v2-window-selective-raw", mot=_make_mot_payload(hota_h=0.36, assa_h=0.31),
        encoded_crops=480, feature_extraction_calls=110,
    )
    _write_arm(
        arms_root, "e04-v2-window-selective-corrected", mot=_make_mot_payload(hota_h=0.415, assa_h=0.38, idf1_h=0.46),
        encoded_crops=480, feature_extraction_calls=110,
        temporal_diagnostics={
            "missing_query_pairs": 260,
            "slice_counts": {
                "missing_with_history": 140,
                "missing_without_history": 120,
                "present_with_history": 300,
                "present_without_history": 80,
            },
            "mechanism_status": "ACTIVATED",
        },
    )

    # G5A: E05 motion recovery beats kalman twin with <=3% FP & <=0.003 VEH drop
    _write_arm(arms_root, "e05-uncertainty-kalman", mot=_make_mot_payload(hota_h=0.39, assa_h=0.34, idf1_h=0.42, fp_h=40, fp_v=100),
               encoded_crops=450, feature_extraction_calls=100)
    _write_arm(
        arms_root, "e05-uncertainty-motion-recovery",
        mot=_make_mot_payload(hota_h=0.41, assa_h=0.37, idf1_h=0.45, fp_h=42, fp_v=100),
        encoded_crops=450, feature_extraction_calls=100,
        v2_motion_recovery={"aux_candidates_generated": 80, "aux_matched_committed": 35, "mechanism_status": "ACTIVE"},
    )

    # G5B: Area-bounded conditional motion calibration (coverage 0.78 -> 0.89, area ratio 1.15 <= 1.25)
    motion_audit = base / "motion_audit_dev.json"
    _write_motion_audit(motion_audit, ref_cov=0.78, ckpt_cov=0.89, ref_area=1000.0, ckpt_area=1150.0)
    return arms_root, audits_dir, motion_audit, eq_rand_eval


# ---------------------------------------------------------------------------
# Valid Positive Example Test (proves gates do NOT rubber-stamp INCONCLUSIVE!)
# ---------------------------------------------------------------------------


def test_valid_positive_all_gates_pass_and_option_c_full_go(tmp_path):
    arms_root, audits_dir, motion_audit, eq_rand_eval = _build_all_pass_fixture(tmp_path)
    adj = synthesize_e08(
        arms_root=arms_root, audits_dir=audits_dir, matrix_path=MATRIX_PATH, output_dir=audits_dir,
        motion_audit_path=motion_audit, equal_count_random_path=eq_rand_eval,
    )
    for gid in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert adj["gates"][gid]["verdict"] == "PASS", f"{gid} failed: {adj['gates'][gid]}"
    assert adj["gates"]["G2"]["subclaims"]["calibration_improves_attention_over_raw"] is True
    assert adj["gates"]["G2"]["subclaims"]["calibrated_attention_beats_heuristic"] is True
    assert adj["gates"]["G4"]["subclaims"]["selective_beats_evaluated_equal_count_random"] is True
    assert adj["gates"]["G5"]["G5A_motion_recovery"]["verdict"] == "PASS"
    assert adj["gates"]["G5"]["G5B_conditional_motion_calibration"]["verdict"] == "PASS"
    assert adj["phase1_decision"] == "OPTION_C_FULL_GO"
    assert adj["advisory_only_not_phase1_training_authorization"] is True
    assert adj["independent_decisions"]["MOTION_RECOVERY_SUPPORTED"] is True
    assert adj["independent_decisions"]["CONDITIONAL_MOTION_SUPPORTED"] is True


# ---------------------------------------------------------------------------
# Section 9 Counterexamples #1 through #13
# ---------------------------------------------------------------------------


def test_counterexamples_1_to_5_g1_and_guardrails(tmp_path):
    # #1: AP missing while HUMAN recall >= 0.55 -> G1 MUST NOT PASS (INCONCLUSIVE)!
    b1 = tmp_path / "c1"
    arms, audits, ma, eq = _build_all_pass_fixture(b1)
    (audits / "e07_bdd_det_ap.json").unlink()
    (b1 / "e06_oracle/C1_real_det_oracle_id_keep_fp.mot.json").unlink()
    a1 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a1["gates"]["G1"]["verdict"] == "INCONCLUSIVE"

    # #2: Only C2 drop-FP improved -> G1 MUST NOT PASS!
    b2 = tmp_path / "c2"
    arms, audits, ma, eq = _build_all_pass_fixture(b2)
    (audits / "e07_bdd_det_ap.json").unlink()
    (b2 / "e06_oracle/C1_real_det_oracle_id_keep_fp.mot.json").unlink()
    write_json(b2 / "e06_oracle/C2_real_det_oracle_id_drop_fp.mot.json", _make_mot_payload(hota_h=0.90))
    a2 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a2["gates"]["G1"]["verdict"] != "PASS"
    assert a2["gates"]["G1"]["c2_drop_fp_excluded_from_gate"] is True

    # #3: HUMAN improved, but HOTA_VEHICLE missing -> G2 MUST NOT PASS (INCONCLUSIVE)!
    b3 = tmp_path / "c3"
    arms, audits, ma, eq = _build_all_pass_fixture(b3)
    _write_arm(arms, "e03-d1-bce-full-corrected", mot=_make_mot_payload(hota_h=0.44, drop_summary_keys=("HOTA_VEHICLE",)), encoded_crops=1000, feature_extraction_calls=200)
    _write_arm(arms, "e04-v2-window-selective-corrected", mot=_make_mot_payload(hota_h=0.44, drop_summary_keys=("HOTA_VEHICLE",)), encoded_crops=480, feature_extraction_calls=110)
    a3 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a3["gates"]["G2"]["verdict"] == "INCONCLUSIVE"

    # #4: HUMAN improved, but FP exceeds +5% (with MOTA regressing) -> G2 MUST FAIL!
    b4 = tmp_path / "c4"
    arms, audits, ma, eq = _build_all_pass_fixture(b4)
    _write_arm(arms, "e03-d1-bce-full-corrected", mot=_make_mot_payload(hota_h=0.43, fp_h=90, fp_v=200), encoded_crops=1000, feature_extraction_calls=200)
    _write_arm(arms, "e04-v2-window-selective-corrected", mot=_make_mot_payload(hota_h=0.36, assa_h=0.31), encoded_crops=480, feature_extraction_calls=110)
    a4 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a4["gates"]["G2"]["verdict"] == "FAIL"

    # #5: IDSW reduced (10 -> 1) but TP dropped > 2% (200 -> 170) -> G2 MUST FAIL!
    b5 = tmp_path / "c5"
    arms, audits, ma, eq = _build_all_pass_fixture(b5)
    _write_arm(arms, "e03-d1-bce-full-corrected", mot=_make_mot_payload(hota_h=0.43, idsw_h=1, tp_h=170, fn_h=80), encoded_crops=1000, feature_extraction_calls=200)
    _write_arm(arms, "e04-v2-window-selective-corrected", mot=_make_mot_payload(hota_h=0.36, assa_h=0.31), encoded_crops=480, feature_extraction_calls=110)
    a5 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a5["gates"]["G2"]["verdict"] == "FAIL"


def test_counterexamples_6_to_13_g3_g4_g5_bootstrap_and_phase1(tmp_path):
    # #6: Full reference arm missing -> G3 MUST BE INCONCLUSIVE!
    b6 = tmp_path / "c6"
    arms, audits, ma, eq = _build_all_pass_fixture(b6)
    import shutil
    shutil.rmtree(arms / "e02-full-heuristic")
    a6 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a6["gates"]["G3"]["verdict"] == "INCONCLUSIVE"

    # #7 & #8: Missing-query active & on causal Pareto frontier (lowest non-zero crops=300), but bootstrap CI straddles 0 -> G3 INCONCLUSIVE!
    b7 = tmp_path / "c7"
    arms, audits, ma, eq = _build_all_pass_fixture(b7)
    _write_arm(
        arms, "e04-v2-window-selective-corrected",
        mot=_make_mot_payload(hota_h=0.355, seq_jitter=[+0.06, +0.05, +0.04, -0.05, -0.04, -0.03]),
        encoded_crops=300, feature_extraction_calls=80,
        temporal_diagnostics={
            "missing_query_pairs": 250,
            "slice_counts": {"missing_with_history": 150, "missing_without_history": 100, "present_with_history": 200, "present_without_history": 80},
            "mechanism_status": "ACTIVATED",
        },
    )
    a7 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a7["gates"]["G3"]["on_causal_online_frontier"] is True
    assert a7["gates"]["G3"]["verdict"] == "INCONCLUSIVE"

    # #9: Random action ONLY completed sampling plan (Level A) -> G4 MUST NOT PASS (INCONCLUSIVE)!
    b9 = tmp_path / "c9"
    arms, audits, ma, _ = _build_all_pass_fixture(b9)
    plan_only = b9 / "plan_only.json"
    write_json(plan_only, {"evidence_level": EVIDENCE_LEVEL_PLAN_ONLY, "supports_tracking_metric_claims": False})
    a9 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=plan_only)
    assert a9["gates"]["G4"]["verdict"] == "INCONCLUSIVE"
    assert a9["gates"]["G4"]["subclaims"]["appearance_has_value"] is True
    assert a9["gates"]["G4"]["subclaims"]["causal_selective_has_resource_efficiency"] is True
    assert a9["gates"]["G4"]["subclaims"]["selective_beats_evaluated_equal_count_random"] is False

    # #10 & #13: Motion AssA improves, but FP exceeds +3% (140 -> 150 = +7.1%) -> G5 FAILS and phase1_decision != OPTION_C_FULL_GO!
    b10 = tmp_path / "c10"
    arms, audits, ma, eq = _build_all_pass_fixture(b10)
    _write_arm(
        arms, "e05-uncertainty-motion-recovery",
        mot=_make_mot_payload(hota_h=0.41, assa_h=0.38, idf1_h=0.46, fp_h=50, fp_v=100),
        encoded_crops=450, feature_extraction_calls=100,
        v2_motion_recovery={"aux_candidates_generated": 80, "aux_matched_committed": 35, "mechanism_status": "ACTIVE"},
    )
    a10 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a10["gates"]["G5"]["G5A_motion_recovery"]["verdict"] == "FAIL"
    assert a10["gates"]["G5"]["verdict"] == "FAIL"
    assert a10["phase1_decision"] != "OPTION_C_FULL_GO"
    assert a10["phase1_decision"] == "OPTION_C_PARTIAL_SUPPORT"

    # #11: Motion coverage improves (0.78 -> 0.92), but ellipse area ratio = 1.50 > 1.25 -> G5B & G5 FAIL!
    b11 = tmp_path / "c11"
    arms, audits, ma, eq = _build_all_pass_fixture(b11)
    _write_motion_audit(ma, ref_cov=0.78, ckpt_cov=0.92, ref_area=1000.0, ckpt_area=1500.0)
    a11 = synthesize_e08(arms_root=arms, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits, motion_audit_path=ma, equal_count_random_path=eq)
    assert a11["gates"]["G5"]["G5A_motion_recovery"]["verdict"] == "PASS"
    assert a11["gates"]["G5"]["G5B_conditional_motion_calibration"]["verdict"] == "FAIL"
    assert a11["gates"]["G5"]["verdict"] == "FAIL"
    assert a11["phase1_decision"] != "OPTION_C_FULL_GO"

    # #12: Only 1 valid common sequence -> paired_sequence_bootstrap rejects statistical validity, G2 cannot PASS!
    bs1 = paired_sequence_bootstrap(
        {"only_seq": {"HUMAN": {"HOTA": 0.30, "GT_Dets": 150}}},
        {"only_seq": {"HUMAN": {"HOTA": 0.45, "GT_Dets": 150}}},
        min_sequences=5,
    )
    assert bs1["statistically_valid_for_gate"] is False
    assert bs1["status"] == "INSUFFICIENT_SEQUENCES_INCONCLUSIVE"
    assert bs1["sequence_mean_not_equivalent_to_trackeval_aggregate"] is True


# ---------------------------------------------------------------------------
# Section 9 Counterexamples #14, #15, #16, #17, #18
# ---------------------------------------------------------------------------


def test_counterexamples_14_to_18_det_isolation_e08_all_terminal_and_missing_fields(tmp_path):
    # #14: Unknown DET image identity MUST NOT enter dev subset; formal DAG MUST NOT contain --allow-unmapped-non-final!
    root, paths = _make_synthetic_server_root(tmp_path)
    from PIL import Image
    img_dir = root / "data/raw/bdd100k/images/100k/val"
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(img_dir / "unknown_video_999.jpg")
    write_json(root / "data/raw/bdd100k/labels/det_20/det_val.json", [
        {"name": "unknown_video_999.jpg", "labels": [{"category": "pedestrian", "box2d": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}}]},
    ])
    with pytest.raises(ValueError, match="INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE"):
        prepare_det_dev_subset(
            images_dir=img_dir, annotations_path=root / "data/raw/bdd100k/labels/det_20/det_val.json",
            split_policy_path=paths["policy"], output_dir=tmp_path / "det_sub_strict",
        )
    res = resolve_server_assets(asset_root=root, output_dir=tmp_path / "bound", allow_unpinned_synthetic=True, device="cpu")
    dag = json.loads(Path(res["generated_files"]["dag"]).read_text(encoding="utf-8"))
    e07_0 = next(t for t in dag["tasks"] if t["id"] == "E07_0_prepare_det_dev_subset")
    assert "--allow-unmapped-non-final" not in e07_0["argv"]
    e08_t = next(t for t in dag["tasks"] if t["id"] == "E08_scientific_synthesis")
    assert "E06_eval_C1_real_det_oracle_id_keep_fp" in e08_t["all_terminal_needs"]
    assert "E07B_det_standard_ap" in e08_t["all_terminal_needs"]

    # #15, #16, #17: E08 waits for ALL evidence producers (even when one fails!), runs partial synthesis,
    # and automatically invalidates & re-runs when a previously failed producer later completes!
    wdir = tmp_path / "e08_dep_test"
    wdir.mkdir()
    e06_out = wdir / "e06.json"
    e07_out = wdir / "e07.json"
    e08_out = wdir / "e08.json"
    order_log = wdir / "order.txt"
    flag_e07_fail = wdir / "fail_e07.flag"
    flag_e07_fail.write_text("1", encoding="utf-8")

    dag_file = wdir / "dag.json"
    write_json(dag_file, {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "tasks": [
            {"id": "T_E06", "stage": "E06", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib, time; time.sleep(0.05); pathlib.Path(r'{order_log}').open('a').write('E06\\n'); pathlib.Path(r'{e06_out}').write_text('{{\"ok\":true}}')"],
             "expected_outputs": [str(e06_out)]},
            {"id": "T_E07", "stage": "E07", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib, sys; sys.exit(1) if pathlib.Path(r'{flag_e07_fail}').exists() else (pathlib.Path(r'{order_log}').open('a').write('E07\\n'), pathlib.Path(r'{e07_out}').write_text('{{\"ok\":true}}'))"],
             "expected_outputs": [str(e07_out)]},
            {"id": "T_E08", "stage": "E08", "resource": "cpu", "needs": [], "all_terminal_needs": ["T_E06", "T_E07"],
             "argv": ["-c", f"import pathlib, json; pathlib.Path(r'{order_log}').open('a').write('E08\\n'); pathlib.Path(r'{e08_out}').write_text(json.dumps({{'has_e06': pathlib.Path(r'{e06_out}').exists(), 'has_e07': pathlib.Path(r'{e07_out}').exists()}}))"],
             "expected_outputs": [str(e08_out)]},
        ],
    })
    r1 = WatchdogDAGRunner(dag_file, wdir / "wd", max_retries=0, poll_sleep_seconds=0.02)
    out1 = r1.execute()
    # #15 & #16: T_E06 ran BEFORE T_E08, T_E07 failed, yet T_E08 still produced honest partial synthesis!
    assert out1["tasks"]["T_E06"] == SCIENTIFIC_PASS
    assert out1["tasks"]["T_E07"] == "FAILED"
    assert out1["tasks"]["T_E08"] == SCIENTIFIC_PASS
    assert order_log.read_text(encoding="utf-8").splitlines() == ["E06", "E08"]
    assert json.loads(e08_out.read_text(encoding="utf-8")) == {"has_e06": True, "has_e07": False}

    # #17: Now E07 succeeds on resume (--retry-failed) -> T_E08 MUST automatically invalidate & re-run with new evidence!
    flag_e07_fail.unlink()
    r2 = WatchdogDAGRunner(dag_file, wdir / "wd", max_retries=0, poll_sleep_seconds=0.02)
    out2 = r2.execute(retry_failed=True)
    assert out2["tasks"]["T_E07"] == SCIENTIFIC_PASS
    assert out2["tasks"]["T_E08"] == SCIENTIFIC_PASS
    assert json.loads(e08_out.read_text(encoding="utf-8")) == {"has_e06": True, "has_e07": True}

    # #18: Raw output missing required fields -> acceptance MUST REJECT (never default missing to 0 or True!)
    bad_arm_dir = tmp_path / "bad_arm"
    bad_arm_dir.mkdir()
    write_json(bad_arm_dir / "results.json", [{"case": "e02-no-appearance-heuristic", "status": "passed", "result": {"encoded_crops": 0}}])  # missing feature_extraction_calls!
    write_json(bad_arm_dir / "e02-no-appearance-heuristic.mot.json", _make_mot_payload())
    v18 = validate_task_acceptance({
        "expected_outputs": [str(bad_arm_dir / "results.json"), str(bad_arm_dir / "e02-no-appearance-heuristic.mot.json")],
        "acceptance_spec": {"validator": "tracking_arm", "arm_id": "e02-no-appearance-heuristic", "require_zero_appearance": True},
    })
    assert v18["engineering_ok"] is False


# ---------------------------------------------------------------------------
# Section 7 & 8: Real-Producer End-to-End Compatibility + Common-State Counterfactual
# ---------------------------------------------------------------------------


def test_real_producers_schema_compatibility_and_common_state_counterfactual(tmp_path):
    # 1. Real cache_audit + real det_eval + real oracle_diagnostic outputs
    frame_pairs = [
        {"sequence": "seq_a", "frame_name": "000000.jpg", "frame_index": 0, "timestamp": 0.0,
         "gt": [{"id": "1", "category": "pedestrian", "bbox": [10.0, 10.0, 60.0, 120.0], "occluded": False, "crowd": False}],
         "detections": [{"category": "pedestrian", "bbox": [11.0, 10.0, 60.0, 120.0], "confidence": 0.85}]},
        {"sequence": "seq_a", "frame_name": "000001.jpg", "frame_index": 1, "timestamp": 0.2,
         "gt": [{"id": "1", "category": "pedestrian", "bbox": [15.0, 10.0, 65.0, 120.0], "occluded": False, "crowd": False}],
         "detections": [{"category": "pedestrian", "bbox": [15.0, 10.0, 65.0, 120.0], "confidence": 0.82}]},
    ]
    ca = audit_frame_pairs(frame_pairs)
    ca["provenance"] = {"cache_pin_verified": True}
    ca_path = tmp_path / "e01b.json"
    write_json(ca_path, ca)
    assert validate_task_acceptance({"expected_outputs": [str(ca_path)], "acceptance_spec": {"validator": "e01b_cache_audit"}})["engineering_ok"] is True

    det_res = evaluate_coco_protocol_numpy([
        {"name": "000000.jpg", "gt": [{"category": "pedestrian", "bbox": (10.0, 10.0, 60.0, 120.0), "crowd": False}],
         "predictions": [{"category": "pedestrian", "bbox": (11.0, 10.0, 60.0, 120.0), "score": 0.85}]},
    ], classes=("pedestrian",))
    det_res["provenance"] = {"final_split_excluded": True}
    det_path = tmp_path / "e07.json"
    write_json(det_path, det_res)
    assert validate_task_acceptance({"expected_outputs": [str(det_path)], "acceptance_spec": {"validator": "e07_det", "det_stage": "ap"}})["engineering_ok"] is True

    # 1b. Real oracle_diagnostic C1 keep-FP output
    c1_out = run_real_detections_with_oracle_identity(frame_pairs, keep_unmatched_fp=True)
    assert c1_out["DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT"] is True
    assert c1_out["mode"] == "real_detections_plus_oracle_identity_keep_fp"

    # 2. Real drivesense.events.sequence_metrics -> summarize_road_events (Section 8)
    gt_seq = tmp_path / "seq_a.json"
    write_json(gt_seq, [
        {"name": "000000.jpg", "frameIndex": 0, "labels": [{"id": "1", "category": "pedestrian", "box2d": {"x1": 10, "y1": 10, "x2": 60, "y2": 120}, "attributes": {"occluded": False}}]},
        {"name": "000001.jpg", "frameIndex": 1, "labels": [{"id": "1", "category": "pedestrian", "box2d": {"x1": 15, "y1": 10, "x2": 65, "y2": 120}, "attributes": {"occluded": True}}]},
        {"name": "000002.jpg", "frameIndex": 2, "labels": [{"id": "1", "category": "pedestrian", "box2d": {"x1": 20, "y1": 10, "x2": 70, "y2": 120}, "attributes": {"occluded": False}}]},
    ])
    preds = [
        {"frame": {"sequence": "seq_a", "name": "000000.jpg", "index": 0, "width": 1280, "height": 720},
         "detections": [{"class_id": 0, "bbox": [10, 10, 60, 120], "confidence": 0.9, "state": "confirmed", "track_id": 7}],
         "tracks": [{"track_id": 7, "class_id": 0, "bbox": [10, 10, 60, 120]}]},
        {"frame": {"sequence": "seq_a", "name": "000001.jpg", "index": 1, "width": 1280, "height": 720}, "detections": [], "tracks": []},
        {"frame": {"sequence": "seq_a", "name": "000002.jpg", "index": 2, "width": 1280, "height": 720},
         "detections": [{"class_id": 0, "bbox": [20, 10, 70, 120], "confidence": 0.9, "state": "confirmed", "track_id": 7}],
         "tracks": [{"track_id": 7, "class_id": 0, "bbox": [20, 10, 70, 120]}]},
    ]
    counts, cov = sequence_metrics(gt_seq, preds)
    ev_summary = summarize_road_events(
        {"protocol": "bdd-mot-visible-events-v2", "by_class": nested_counts(counts), "detector_coverage": {"by_class": {k: dict(v) for k, v in cov.items()}}},
        "cache_replay",
    )
    assert ev_summary["deadline_service_scope"] == "OFFLINE_FRAME_DIAGNOSTIC_NOT_PACED_DEADLINE_SERVICE"
    assert ev_summary["by_class"]["pedestrian"]["occlusion_reappearance"]["same_id_recovery_rate_within_0"] == 1.0

    # 3. Real Level-B common-state counterfactual random replay (Section 5)
    cf = run_common_state_random_counterfactual(
        tracker_state={"tracks": {1: "a"}}, detections=["d0", "d1", "d2"], timestamp=0.2, image=None,
        encoder=lambda img, idxs: idxs, candidate_indices=[0, 1, 2], reference_selected=[0, 2],
        step_fn=lambda st, dets, ts, img, enc, sel: {"actual_encoded_crops": len(enc(img, sel)), "same_id_matches": int(0 in sel), "identity_outcomes": sel},
        seed=19,
    )
    assert cf["evidence_level"] == EVIDENCE_LEVEL_COMMON_STATE_CF
    assert cf["exact_actual_count_match"] is True
    assert cf["supports_full_sequence_closed_loop_hota"] is False

    # 4. Real motion_audit._summarize schema check
    parts = (np.ones(50), np.ones(50), np.ones(50) * 1.5, np.ones(50), np.ones(50) * 100.0)
    ms = motion_audit_summarize(parts, np.ones(50, dtype=bool))
    assert ms["scores"]["ellipses"]["0.9"]["empirical_coverage"] == 1.0
    assert ms["scores"]["ellipses"]["0.9"]["mean_ellipse_area_px2"] > 0.0
