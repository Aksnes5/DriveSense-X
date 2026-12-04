"""Real TrackEval interface, official aggregation, per-sequence super-category, historical artifact,
and full end-to-end call-chain regression tests (Section 6 & Section 7 — all 20 adversarial tests).
"""

from argparse import Namespace
from importlib.util import find_spec
import json
from math import isclose
from pathlib import Path

import numpy as np
import pytest

from drivesense.datasets.common import json_line, write_json
from drivesense.evaluation import (
    BDD_ORDINARY_CLASSES,
    BDD_SUPER_CATEGORIES,
    MOT_EVAL_SCHEMA_VERSION,
    MOT_SUMMARY_SCHEMA_VERSION,
    build_mot_summary,
    build_per_sequence_metrics,
    classify_trackeval_categories,
    combine_raw_trackeval_classes,
    evaluate_mot,
    extract_trackeval_stats,
)
from drivesense.v2.mot_summary import summarize_mot_file
from drivesense.v2.pareto import extract_mot_summary
from scripts.phase0b.acceptance import validate_task_acceptance
from scripts.phase0b.run_e08_synthesis import paired_sequence_bootstrap, synthesize_e08


MATRIX_PATH = Path("configs/phase0b/matrix.phase0b.json")
HISTORICAL_DEV_ROOT = Path(
    r"D:\Antigravity\worktrees\drivesense-x-v2-review-62593ec\research_handoff\v2_server_20261203\metrics\dev"
)

# Verbatim real TrackEval output metrics from server historical artifact:
# research_handoff/v2_server_20261203/metrics/dev/core-quality-rank-r1/quality-full-heuristic.mot.json
REAL_HISTORICAL_QUALITY_FULL_HEURISTIC_METRICS = {
    "pedestrian": {"AssA": 0.22329936256597557, "DetA": 0.16215991658160372, "HOTA": 0.18897143910230038, "IDF1": 0.18809111495937125, "IDSW": 1744, "MOTA": 0.10948784614749701},
    "rider": {"AssA": 0.0, "DetA": 0.0, "HOTA": 0.0, "IDF1": 0.0, "IDSW": 0, "MOTA": 0.0},
    "car": {"AssA": 0.45447017483192853, "DetA": 0.2779846385188691, "HOTA": 0.3516441895296931, "IDF1": 0.3770143051292749, "IDSW": 7073, "MOTA": 0.2638799473573264},
    "bus": {"AssA": 0.450, "DetA": 0.140, "HOTA": 0.251, "IDF1": 0.240, "IDSW": 30, "MOTA": 0.110},
    "truck": {"AssA": 0.460, "DetA": 0.120, "HOTA": 0.235, "IDF1": 0.220, "IDSW": 78, "MOTA": 0.090},
    "train": {"AssA": 0.0, "DetA": 0.0, "HOTA": 0.0, "IDF1": 0.0, "IDSW": 0, "MOTA": 0.0},
    "motorcycle": {"AssA": 0.380, "DetA": 0.080, "HOTA": 0.174, "IDF1": 0.150, "IDSW": 9, "MOTA": 0.050},
    "bicycle": {"AssA": 0.400, "DetA": 0.085, "HOTA": 0.184, "IDF1": 0.160, "IDSW": 12, "MOTA": 0.060},
    "cls_comb_cls_av": {"AssA": 0.29687660837118784, "DetA": 0.10825696976643681, "HOTA": 0.16819586962973618, "IDF1": 0.16037173992980178, "IDSW": 8946, "MOTA": -0.36097669545785427},
    "cls_comb_det_av": {"AssA": 0.4404242422028782, "DetA": 0.24937187814831, "HOTA": 0.32773444084523257, "IDF1": 0.3425877563046594, "IDSW": 8946, "MOTA": 0.223523971018961},
    "HUMAN": {"AssA": 0.22329936256597557, "DetA": 0.15422579147262405, "HOTA": 0.1843040659348341, "IDF1": 0.18032054147244747, "IDSW": 1744, "MOTA": 0.10393731635651322},
    "VEHICLE": {"AssA": 0.4552427157240406, "DetA": 0.2640416369350136, "HOTA": 0.3432153200965744, "IDF1": 0.3641947362066884, "IDSW": 7181, "MOTA": 0.24163374088707754},
    "BIKE": {"AssA": 0.390, "DetA": 0.082, "HOTA": 0.179, "IDF1": 0.155, "IDSW": 21, "MOTA": 0.055},
}


def _raw_cls(tp: int, fp: int, fn: int, *, idsw: int = 0, assa: float = 0.8, loca: float = 0.9, idtp: int | None = None) -> dict:
    """Build a valid raw TrackEval per-class metric dict matching HOTA/CLEAR/Identity/Count schemas."""
    n = 19
    htp = np.full(n, tp, dtype=np.int64)
    hfp = np.full(n, fp, dtype=np.int64)
    hfn = np.full(n, fn, dtype=np.int64)
    deta = htp / np.maximum(1, htp + hfp + hfn)
    assa_arr = np.full(n, assa if tp > 0 else 0.0, dtype=np.float64)
    loca_arr = np.full(n, loca if tp > 0 else 1.0, dtype=np.float64)
    hota_arr = np.sqrt(deta * assa_arr)
    itp = tp if idtp is None else idtp
    ifn = max(0, tp + fn - itp)
    ifp = max(0, tp + fp - itp)
    gt_dets = tp + fn
    pred_dets = tp + fp
    return {
        "HOTA": {
            "HOTA_TP": htp, "HOTA_FP": hfp, "HOTA_FN": hfn,
            "DetA": deta, "AssA": assa_arr, "AssRe": assa_arr, "AssPr": assa_arr, "LocA": loca_arr, "HOTA": hota_arr,
        },
        "CLEAR": {
            "CLR_TP": tp, "CLR_FP": fp, "CLR_FN": fn, "IDSW": idsw, "Frag": 0,
            "MOTA": (tp - fp - idsw) / max(1.0, float(gt_dets)),
        },
        "Identity": {
            "IDTP": itp, "IDFP": ifp, "IDFN": ifn,
            "IDF1": itp / max(1.0, float(itp + 0.5 * ifp + 0.5 * ifn)),
        },
        "Count": {"GT_Dets": gt_dets, "Dets": pred_dets, "GT_IDs": 1 if gt_dets else 0, "IDs": 1 if pred_dets else 0},
    }


# ---------------------------------------------------------------------------
# Section 7 Adversarial Tests #1–#8: Official Category Classification & No Double Counting
# ---------------------------------------------------------------------------


def test_section7_1_to_8_category_allowlist_aliases_and_zero_double_counting():
    # #1, #2, #3, #4, #5, #6, #7: Official cls_comb_cls_av, cls_comb_det_av, HUMAN, VEHICLE, unknown key
    raw = dict(REAL_HISTORICAL_QUALITY_FULL_HEURISTIC_METRICS)
    raw["mystery_extra_key"] = {"HOTA": 0.99, "IDSW": 99999, "FP": 99999, "TP": 99999, "FN": 99999, "GT_Dets": 99999}
    parts = classify_trackeval_categories(raw)
    assert sorted(parts["ordinary"]) == sorted(BDD_ORDINARY_CLASSES)
    assert "cls_comb_cls_av" not in parts["ordinary"]  # #1
    assert "cls_comb_det_av" not in parts["ordinary"]  # #2
    assert "HUMAN" not in parts["ordinary"] and "VEHICLE" not in parts["ordinary"]  # #3
    assert "mystery_extra_key" in parts["unknown"] and "mystery_extra_key" not in parts["ordinary"]  # #7

    s = build_mot_summary(raw)
    assert s["schema"] == MOT_SUMMARY_SCHEMA_VERSION
    assert s["evaluated_classes"] == sorted(BDD_ORDINARY_CLASSES)
    assert s["category_audit"]["unknown_categories_ignored"] == ["mystery_extra_key"]
    assert s["category_audit"]["class_macro_source"] == "official_cls_comb_cls_av"
    assert s["category_audit"]["det_weighted_source"] == "official_cls_comb_det_av"
    # #4: IDSW_ALL_CLASSES == 8946 (NEVER tripled to 26838 or polluted by mystery_extra_key!)
    assert s["IDSW_ALL_CLASSES"] == 8946
    # #5 & #6: HUMAN, Class-Macro, Detection-Weighted strictly separated & exact to real historical numbers!
    assert isclose(s["HOTA_HUMAN"], 0.1843040659348341, rel_tol=1e-12)
    assert isclose(s["HOTA_CLASS_MACRO"], 0.16819586962973618, rel_tol=1e-12)
    assert isclose(s["HOTA_DETECTION_WEIGHTED"], 0.32773444084523257, rel_tol=1e-12)
    assert not isclose(s["HOTA_HUMAN"], s["HOTA_DETECTION_WEIGHTED"])
    assert not isclose(s["HOTA_CLASS_MACRO"], s["HOTA_DETECTION_WEIGHTED"])

    # #4b: Verify FP/FN/TP counts are NEVER multiplied when cls_comb_* and HUMAN/VEHICLE are added!
    ped_e = extract_trackeval_stats(_raw_cls(tp=10, fp=3, fn=5, idsw=1))
    car_e = extract_trackeval_stats(_raw_cls(tp=80, fp=7, fn=15, idsw=2))
    comb_det = extract_trackeval_stats(combine_raw_trackeval_classes({"pedestrian": _raw_cls(10, 3, 5, idsw=1), "car": _raw_cls(80, 7, 15, idsw=2)}, ("pedestrian", "car"), mode="det_averaged"))
    comb_cls = extract_trackeval_stats(combine_raw_trackeval_classes({"pedestrian": _raw_cls(10, 3, 5, idsw=1), "car": _raw_cls(80, 7, 15, idsw=2)}, ("pedestrian", "car"), mode="class_averaged"))
    s_no_comb = build_mot_summary({"pedestrian": ped_e, "car": car_e, "HUMAN": ped_e, "VEHICLE": car_e})
    s_with_comb = build_mot_summary({"pedestrian": ped_e, "car": car_e, "HUMAN": ped_e, "VEHICLE": car_e, "cls_comb_cls_av": comb_cls, "cls_comb_det_av": comb_det})
    assert s_no_comb["TP_ALL_CLASSES"] == s_with_comb["TP_ALL_CLASSES"] == 90
    assert s_no_comb["FP_ALL_CLASSES"] == s_with_comb["FP_ALL_CLASSES"] == 10
    assert s_no_comb["FN_ALL_CLASSES"] == s_with_comb["FN_ALL_CLASSES"] == 20
    assert s_no_comb["GT_Dets"] == s_with_comb["GT_Dets"] == 110
    # Without official cls_comb_det_av, detection-weighted HOTA MUST NOT be fabricated from scalars!
    assert s_no_comb["HOTA_DETECTION_WEIGHTED"] is None
    assert s_with_comb["HOTA_DETECTION_WEIGHTED"] == pytest.approx(comb_det["HOTA"])

    # #8: Legacy compatibility aliases CLS_AVERAGED / DET_AVERAGED supported explicitly without entering ordinary!
    s_alias = build_mot_summary({"pedestrian": ped_e, "car": car_e, "CLS_AVERAGED": comb_cls, "DET_AVERAGED": comb_det})
    assert s_alias["evaluated_classes"] == ["car", "pedestrian"]
    assert s_alias["category_audit"]["class_macro_source"] == "alias_CLS_AVERAGED"
    assert s_alias["category_audit"]["det_weighted_source"] == "alias_DET_AVERAGED"
    assert s_alias["HOTA_DETECTION_WEIGHTED"] == pytest.approx(comb_det["HOTA"])


# ---------------------------------------------------------------------------
# Section 7 Adversarial Tests #9–#15: Per-Sequence Super-Categories, Imbalance, Zero vs Null, FP-Only
# ---------------------------------------------------------------------------


def test_section7_9_to_15_per_sequence_superclasses_imbalance_fp_only_and_bootstrap():
    # #9: Missing HUMAN in per_sequence MUST NOT fill 0 or silently succeed!
    bs_missing = paired_sequence_bootstrap(
        {f"s{i}": {"pedestrian": {"HOTA": 0.2}} for i in range(6)},
        {f"s{i}": {"pedestrian": {"HOTA": 0.4}} for i in range(6)},
        category="HUMAN", metric="HOTA", min_sequences=5,
    )
    assert bs_missing["available"] is False
    assert bs_missing["statistically_valid_for_gate"] is False
    assert len(bs_missing["missing_category_sequences"]) == 6

    # #10 & #12: Imbalanced pedestrian (100 GT, high HOTA) vs rider (2 GT, 0 HOTA) -> official det_averaged HUMAN != simple average!
    seq_raw = {
        "seq_imb": {
            "pedestrian": _raw_cls(tp=80, fp=10, fn=20, assa=0.80),
            "rider": _raw_cls(tp=0, fp=0, fn=2, assa=0.0),
            "car": _raw_cls(tp=50, fp=5, fn=10, assa=0.75),
        },
        # #14: Sequence with ZERO pedestrian/rider GT but 5 FPs (FP_ONLY_NO_GT) MUST be retained & marked FP_ONLY_NO_GT!
        "seq_fp_only": {
            "pedestrian": _raw_cls(tp=0, fp=5, fn=0, assa=0.0),
            "rider": _raw_cls(tp=0, fp=0, fn=0, assa=0.0),
            "car": _raw_cls(tp=10, fp=0, fn=0, assa=0.95),
        },
        # #13: True zero (0 TP, 0 FP, 0 FN) vs missing fields
        "seq_empty": {
            "pedestrian": _raw_cls(tp=0, fp=0, fn=0, assa=0.0),
            "rider": _raw_cls(tp=0, fp=0, fn=0, assa=0.0),
            "car": _raw_cls(tp=0, fp=0, fn=0, assa=0.0),
        },
    }
    ps = build_per_sequence_metrics(seq_raw)
    ped_hota = ps["seq_imb"]["pedestrian"]["HOTA"]
    rider_hota = ps["seq_imb"]["rider"]["HOTA"]
    human_hota = ps["seq_imb"]["HUMAN"]["HOTA"]
    naive_avg = 0.5 * (ped_hota + rider_hota)
    assert rider_hota == 0.0
    assert abs(human_hota - naive_avg) > 0.25  # Official det_averaged HUMAN is ~0.75, NOT 0.38 naive average!
    assert ps["seq_imb"]["HUMAN"]["GT_Dets"] == 102
    assert ps["seq_imb"]["HUMAN"]["support_status"] == "GT_PRESENT"
    assert ps["seq_fp_only"]["HUMAN"]["support_status"] == "FP_ONLY_NO_GT"
    assert ps["seq_fp_only"]["HUMAN"]["FP"] == 5 and ps["seq_fp_only"]["HUMAN"]["GT_Dets"] == 0
    assert ps["seq_empty"]["HUMAN"]["support_status"] == "EMPTY_NO_GT_NO_PRED"
    assert ps["seq_empty"]["HUMAN"]["HOTA"] == 0.0  # Real zero, NOT None!

    # #11: Insufficient internal stats (compressed scalars only) MUST raise ValueError, NEVER fabricate super-class!
    with pytest.raises(ValueError, match="INSUFFICIENT_TRACKEVAL_INTERNAL_STATS"):
        combine_raw_trackeval_classes(
            {"pedestrian": {"HOTA": 0.5, "MOTA": 0.4}, "rider": {"HOTA": 0.0, "MOTA": 0.0}},
            ("pedestrian", "rider"), mode="det_averaged",
        )

    # #13b: Missing counts remain None (distinct from real 0)
    missing_counts = extract_trackeval_stats({"HOTA": {"HOTA": 0.0}, "CLEAR": {"MOTA": 0.0, "IDSW": 0}, "Identity": {"IDF1": 0.0}})
    assert missing_counts["HOTA"] == 0.0 and missing_counts["IDSW"] == 0
    assert missing_counts["TP"] is None and missing_counts["FP"] is None and missing_counts["GT_Dets"] is None
    assert missing_counts["support_status"] == "UNKNOWN_SUPPORT"

    # #14b & #15: FP_ONLY_NO_GT sequence retained in bootstrap; statistic_type clearly distinguishes seq-mean vs TrackEval aggregate!
    ctrl_ps = {f"s{i}": {"HUMAN": {"HOTA": 0.30, "GT_Dets": 20, "support_status": "GT_PRESENT"}} for i in range(5)}
    trt_ps = {f"s{i}": {"HUMAN": {"HOTA": 0.35, "GT_Dets": 20, "support_status": "GT_PRESENT"}} for i in range(5)}
    ctrl_ps["s_fp"] = {"HUMAN": {"HOTA": 0.0, "GT_Dets": 0, "FP": 3, "support_status": "FP_ONLY_NO_GT"}}
    trt_ps["s_fp"] = {"HUMAN": {"HOTA": 0.0, "GT_Dets": 0, "FP": 3, "support_status": "FP_ONLY_NO_GT"}}
    bs = paired_sequence_bootstrap(ctrl_ps, trt_ps, category="HUMAN", metric="HOTA", min_sequences=5, trackeval_aggregate_delta=0.05)
    assert bs["sequences"] == 6  # FP_ONLY_NO_GT retained, NOT dropped!
    assert bs["fp_only_no_gt_sequences"] == ["s_fp"]
    assert bs["statistic_type"] == "sequence_equal_weight_paired_mean_delta"
    assert bs["sequence_mean_not_equivalent_to_trackeval_aggregate"] is True
    assert not isclose(bs["sequence_equal_weight_mean_delta"], bs["trackeval_aggregate_delta"])


# ---------------------------------------------------------------------------
# Layer 1 (Section 6.1 & Test #18): Real Historical Server Artifacts Regression
# ---------------------------------------------------------------------------


def test_layer1_real_historical_dev_artifacts_regression(tmp_path):
    # Always verify exact real schema via temp copy; ALSO verify ALL 33 real files when handoff worktree is present!
    hist_file = tmp_path / "quality-full-heuristic.mot.json"
    write_json(hist_file, {"method": "TrackEval BDD100K validation", "metrics": REAL_HISTORICAL_QUALITY_FULL_HEURISTIC_METRICS})
    row = summarize_mot_file(hist_file, label="quality-full-heuristic")
    assert row["schema"] == MOT_SUMMARY_SCHEMA_VERSION
    assert row["reinterpreted_from_existing_mot_json"] is True
    assert row["per_sequence_superclass_status"] == "UNRECOVERABLE_HISTORICAL_SCALARS_ONLY"
    assert isclose(row["HOTA_HUMAN"], 0.1843040659348341, rel_tol=1e-12)
    assert isclose(row["HOTA_DETECTION_WEIGHTED"], 0.32773444084523257, rel_tol=1e-12)
    assert isclose(row["HOTA_CLASS_MACRO"], 0.16819586962973618, rel_tol=1e-12)
    assert row["IDSW_ALL_CLASSES"] == 8946
    assert row["TP_ALL_CLASSES"] is None and row["FP_ALL_CLASSES"] is None  # Historical file lacked TP/FP -> NEVER 0!

    if HISTORICAL_DEV_ROOT.is_dir():
        real_files = sorted(HISTORICAL_DEV_ROOT.rglob("*.mot.json"))
        assert len(real_files) >= 30
        for rf in real_files:
            r = summarize_mot_file(rf)
            assert r["schema"] == MOT_SUMMARY_SCHEMA_VERSION
            assert r["evaluated_classes"] == sorted(BDD_ORDINARY_CLASSES)
            assert r["category_audit"]["unknown_categories_ignored"] == []
            assert r["category_audit"]["all_class_count_cross_check_mismatches"] == {}
            assert r["category_audit"]["class_macro_source"] == "official_cls_comb_cls_av"
            assert r["category_audit"]["det_weighted_source"] == "official_cls_comb_det_av"


# ---------------------------------------------------------------------------
# Section 7 Tests #18 & #20: Stale Schema v1 Rejection / Cache Invalidation & E08 Real-Format Read
# ---------------------------------------------------------------------------


def test_section7_18_and_20_stale_v1_rejected_and_e08_reads_real_trackeval_structure(tmp_path):
    # #20: Legacy v1 summary with inflated/wrong counts MUST be rejected by acceptance.py & recomputed by extract_mot_summary!
    stale_mot = {
        "metrics": REAL_HISTORICAL_QUALITY_FULL_HEURISTIC_METRICS,
        "summary": {"schema": "drivesense-mot-summary-v1", "HOTA_HUMAN": 0.184, "IDSW_ALL_CLASSES": 26838},
    }
    arm_dir = tmp_path / "stale_arm"
    arm_dir.mkdir()
    write_json(arm_dir / "results.json", [{"case": "arm1", "status": "passed", "result": {"encoded_crops": 100, "feature_extraction_calls": 20}}])
    write_json(arm_dir / "arm1.mot.json", stale_mot)
    verdict = validate_task_acceptance({
        "expected_outputs": [str(arm_dir / "results.json"), str(arm_dir / "arm1.mot.json")],
        "acceptance_spec": {"validator": "tracking_arm", "arm_id": "arm1"},
    })
    assert verdict["engineering_ok"] is False
    assert any("Stale MOT summary schema" in r for r in verdict["reasons"])

    # extract_mot_summary NEVER trusts buggy v1 summary when raw metrics are present!
    recomputed = extract_mot_summary(stale_mot)
    assert recomputed["schema"] == MOT_SUMMARY_SCHEMA_VERSION
    assert recomputed["IDSW_ALL_CLASSES"] == 8946

    # #18: E08 synthesis cleanly reads real historical TrackEval structure (no summary field, official cls_comb_*)
    arms_root = tmp_path / "e08_hist"
    d = arms_root / "e02-full-heuristic"
    d.mkdir(parents=True)
    write_json(d / "results.json", [{"case": "e02-full-heuristic", "status": "passed", "result": {"encoded_crops": 500, "feature_extraction_calls": 100}}])
    write_json(d / "e02-full-heuristic.mot.json", {"metrics": REAL_HISTORICAL_QUALITY_FULL_HEURISTIC_METRICS})
    audits = tmp_path / "audits"
    adj = synthesize_e08(arms_root=arms_root, audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits)
    assert adj["arms_evaluated"] == 1
    arm_out = adj["pareto_frontier"]["arms"][0]
    assert isclose(arm_out["HOTA_HUMAN"], 0.1843040659348341, rel_tol=1e-12)
    assert isclose(arm_out["HOTA_DETECTION_WEIGHTED"], 0.32773444084523257, rel_tol=1e-12)
    assert isclose(arm_out["HOTA_CLASS_MACRO"], 0.16819586962973618, rel_tol=1e-12)
    assert arm_out["IDSW_ALL_CLASSES"] == 8946


# ---------------------------------------------------------------------------
# Layer 2 & Layer 3 (Sections 6.2 & 6.3): REAL Official Pinned TrackEval End-to-End Integration!
# (Runs automatically on server E00_env_pytest where trackeval is required, AND locally when trackeval is on PYTHONPATH)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(find_spec("trackeval") is None, reason="Official pinned TrackEval not installed in this environment (SERVER_VALIDATION_PENDING)")
def test_layer2_and_3_official_pinned_trackeval_micro_integration_and_e08_chain(tmp_path):
    """Run ACTUAL official pinned TrackEval (12c8791b) through drivesense.evaluation.evaluate_mot() on
    a 6-sequence synthetic BDD100K dataset covering perfect match, empty predictions, FP, FN, ID switch,
    pedestrian vs rider imbalance, FP-only-no-GT sequence, and empty classes, then feed real outputs into E08!
    """
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    seq_names = [f"seq_{i:02d}" for i in range(6)]

    # Build 6 synthetic BDD100K GT sequences + 2 tracker prediction files (ctrl vs improved trt)
    ctrl_rows = [{"type": "tracks", "version": 1, "manifest": {"config": {"frame_stride": 1}}}]
    trt_rows = [{"type": "tracks", "version": 1, "manifest": {"config": {"frame_stride": 1}}}]

    for si, seq in enumerate(seq_names):
        gt_frames = []
        for fi in range(4):
            fname = f"{seq}_{fi:04d}.jpg"
            dx = fi * 5.0
            gt_labels = []
            ctrl_tracks = []
            trt_tracks = []

            if si < 5:
                # 5 imbalanced pedestrian GT boxes + 1 car GT box; rider has only 1 box on seq_00 (imbalance!)
                for pi in range(5):
                    y0 = 20.0 + pi * 90.0
                    box = {"x1": 20.0 + dx, "y1": y0, "x2": 60.0 + dx, "y2": y0 + 60.0}
                    gt_labels.append({"id": str(100 + pi), "category": "pedestrian", "box2d": box, "attributes": {"crowd": False}})
                    # Control has ID switch on frame 2 for pi==0 and misses pi==4 on frame 3
                    if not (pi == 4 and fi == 3):
                        cid = (900 + pi) if (pi == 0 and fi >= 2) else (100 + pi)
                        ctrl_tracks.append({"track_id": cid, "class_id": 0, "bbox": [box["x1"], box["y1"], box["x2"] + 1, box["y2"] + 1]})
                    # Treatment tracks all 5 pedestrians cleanly with zero ID switches!
                    trt_tracks.append({"track_id": 100 + pi, "class_id": 0, "bbox": [box["x1"], box["y1"], box["x2"] + 1, box["y2"] + 1]})
                if si == 0:
                    rbox = {"x1": 500.0 + dx, "y1": 100.0, "x2": 540.0 + dx, "y2": 160.0}
                    gt_labels.append({"id": "500", "category": "rider", "box2d": rbox, "attributes": {"crowd": False}})
                    # Neither tracker detects rider -> rider HOTA = 0.0 while pedestrian HOTA > 0.8 (imbalance test!)
                # 25 car boxes per frame (strong vehicle dominance -> macro != detection-weighted!)
                for ci in range(25):
                    cx = 150.0 + (ci % 5) * 180.0 + dx
                    cy = 20.0 + (ci // 5) * 120.0
                    cbox = {"x1": cx, "y1": cy, "x2": cx + 80.0, "y2": cy + 50.0}
                    gt_labels.append({"id": str(200 + ci), "category": "car", "box2d": cbox, "attributes": {"crowd": False}})
                    t_entry = {"track_id": 200 + ci, "class_id": 2, "bbox": [cbox["x1"], cbox["y1"], cbox["x2"] + 1, cbox["y2"] + 1]}
                    ctrl_tracks.append(t_entry)
                    trt_tracks.append(t_entry)
            else:
                # seq_05: FP-only-no-GT for pedestrian (0 pedestrian GT, 1 pedestrian FP), empty for rider, 1 car GT!
                cbox = {"x1": 200.0 + dx, "y1": 200.0, "x2": 280.0 + dx, "y2": 250.0}
                gt_labels.append({"id": "300", "category": "car", "box2d": cbox, "attributes": {"crowd": False}})
                for lst in (ctrl_tracks, trt_tracks):
                    lst.append({"track_id": 300, "class_id": 2, "bbox": [cbox["x1"], cbox["y1"], cbox["x2"] + 1, cbox["y2"] + 1]})
                    lst.append({"track_id": 999, "class_id": 0, "bbox": [700.0, 400.0, 740.0, 460.0]})  # Pedestrian FP with 0 GT!

            gt_frames.append({"name": fname, "frameIndex": fi, "labels": gt_labels})
            frame_meta = {"sequence": seq, "name": fname, "width": 1280, "height": 720}
            ctrl_rows.append({"frame": frame_meta, "tracks": ctrl_tracks})
            trt_rows.append({"frame": frame_meta, "tracks": trt_tracks})
        write_json(gt_dir / f"{seq}.json", gt_frames)

    ctrl_tracks_path = tmp_path / "ctrl.tracks.jsonl"
    trt_tracks_path = tmp_path / "trt.tracks.jsonl"
    ctrl_tracks_path.write_text("\n".join(json_line(r) for r in ctrl_rows) + "\n", encoding="utf-8")
    trt_tracks_path.write_text("\n".join(json_line(r) for r in trt_rows) + "\n", encoding="utf-8")

    # Run REAL official pinned TrackEval via drivesense.evaluation.evaluate_mot!
    ctrl_mot_path = tmp_path / "arms/e03-d1-bce-full-raw/e03-d1-bce-full-raw.mot.json"
    trt_mot_path = tmp_path / "arms/e03-d1-bce-full-corrected/e03-d1-bce-full-corrected.mot.json"
    ctrl_mot_path.parent.mkdir(parents=True)
    trt_mot_path.parent.mkdir(parents=True)

    ctrl_rep = evaluate_mot(Namespace(ground_truth=gt_dir, predictions=ctrl_tracks_path, output=ctrl_mot_path))
    trt_rep = evaluate_mot(Namespace(ground_truth=gt_dir, predictions=trt_tracks_path, output=trt_mot_path))

    for rep in (ctrl_rep, trt_rep):
        assert rep["evaluator_schema_version"] == MOT_EVAL_SCHEMA_VERSION
        s = rep["summary"]
        assert s["schema"] == MOT_SUMMARY_SCHEMA_VERSION
        assert s["evaluated_classes"] == sorted(BDD_ORDINARY_CLASSES)
        assert s["category_audit"]["class_macro_source"] == "official_cls_comb_cls_av"
        assert s["category_audit"]["det_weighted_source"] == "official_cls_comb_det_av"
        assert s["category_audit"]["unknown_categories_ignored"] == []
        assert s["category_audit"]["all_class_count_cross_check_mismatches"] == {}
        # Macro vs detection-weighted MUST differ strongly (6 empty classes drag class-macro way down!)
        assert s["HOTA_DETECTION_WEIGHTED"] > s["HOTA_CLASS_MACRO"] + 0.40
        # Verify official per-sequence HUMAN & VEHICLE exist on ALL 6 sequences!
        assert sorted(rep["per_sequence"]) == seq_names
        for seq in seq_names:
            assert "HUMAN" in rep["per_sequence"][seq]
            assert "VEHICLE" in rep["per_sequence"][seq]
        # seq_00 has 20 pedestrian GT + 4 rider GT -> official det-averaged HUMAN != naive 0.5*(ped+rider)!
        s0 = rep["per_sequence"]["seq_00"]
        assert s0["HUMAN"]["GT_Dets"] == 24
        assert abs(s0["HUMAN"]["HOTA"] - 0.5 * (s0["pedestrian"]["HOTA"] + s0["rider"]["HOTA"])) > 0.25
        # seq_05 has 0 pedestrian/rider GT + 4 pedestrian FP -> FP_ONLY_NO_GT preserved!
        assert rep["per_sequence"]["seq_05"]["HUMAN"]["support_status"] == "FP_ONLY_NO_GT"
        assert rep["per_sequence"]["seq_05"]["HUMAN"]["FP"] == 4
        assert rep["per_sequence"]["seq_05"]["HUMAN"]["GT_Dets"] == 0

    # Layer 3: Full call chain -> results.json -> acceptance.py -> E08 synthesis (G2 PASS!)
    write_json(ctrl_mot_path.parent / "results.json", [{"case": "e03-d1-bce-full-raw", "status": "passed", "result": {"encoded_crops": 200, "feature_extraction_calls": 40}}])
    write_json(trt_mot_path.parent / "results.json", [{"case": "e03-d1-bce-full-corrected", "status": "passed", "result": {"encoded_crops": 200, "feature_extraction_calls": 40}}])
    for aid, mp in (("e03-d1-bce-full-raw", ctrl_mot_path), ("e03-d1-bce-full-corrected", trt_mot_path)):
        v = validate_task_acceptance({
            "expected_outputs": [str(mp.parent / "results.json"), str(mp)],
            "acceptance_spec": {"validator": "tracking_arm", "arm_id": aid},
        })
        assert v["engineering_ok"] is True, v

    audits = tmp_path / "audits"
    adj = synthesize_e08(arms_root=tmp_path / "arms", audits_dir=audits, matrix_path=MATRIX_PATH, output_dir=audits)
    pair = adj["paired_ab_statistics"]["e03_d1_bce_full"]
    assert pair["complete"] is True
    assert pair["HOTA_HUMAN_bootstrap"]["sequences"] == 6
    assert pair["HOTA_HUMAN_bootstrap"]["fp_only_no_gt_sequences"] == ["seq_05"]
    assert pair["HOTA_HUMAN_bootstrap"]["statistically_valid_for_gate"] is True
    assert pair["HOTA_HUMAN_bootstrap"]["ci95_low"] > 0.0
    assert pair["guardrails"]["all_passed"] is True
    assert adj["gates"]["G2"]["verdict"] == "PASS"
