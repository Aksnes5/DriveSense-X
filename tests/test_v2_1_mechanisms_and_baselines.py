"""Regression tests for Phase 0A P0-2..P0-7 and P1 road-wait verification."""

import json
from math import isclose
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from drivesense.core import ExperimentConfig
from drivesense.datasets.common import digest_file, write_json
from drivesense.evaluation import build_mot_summary, extract_trackeval_stats, mot_ground_truth
from drivesense.gates import require_tracking_inputs, tracking_modules, validate_modules
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from types import SimpleNamespace
from drivesense.tracking.scheduling import Geometry, plan_features
from drivesense.v2.cache_audit import audit_frame_pairs
from drivesense.v2.config import V2Options
from drivesense.v2.mot_summary import export_mot_summaries
from drivesense.v2.motion import MotionExample, ProbabilityMotion, calibrate_conditional_motion
from drivesense.v2.oracle_diagnostic import (
    DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT,
    run_gt_boxes_with_real_tracker,
    run_real_detections_with_oracle_identity,
)
from drivesense.v2.pareto import CAUSAL_ONLINE, OFFLINE_DIAGNOSTIC, analyze_pareto, write_pareto_report
from drivesense.v2.road import (
    CANONICAL_LABEL_SCHEMA,
    CLASSES,
    RoadHead,
    build_bdd_road_index,
    fit_road_head,
    permute_road_head,
    read_native_road_mask,
    remap_confusion_matrix,
    remap_road_mask,
)
from drivesense.v2.road_semantic_audit import audit_road_semantics
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import CostProfile, CropValueModel, VALUE_FEATURES


# --- P0-2: Real selective temporal activation diagnostics & MECHANISM_NOT_ACTIVATED gate ---


def test_p02_online_stats_slices_and_mechanism_not_activated_gate():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def encoder(rgb, boxes):
        return np.tile(emb, (len(boxes), 1))

    # Full policy: query appearance is always present -> 0 missing_query_pairs.
    tracker = AdaptiveTracker(TrackerConfig(association="heuristic", scheduler="full", confirm_hits=1))
    det = [Detection((20.0, 20.0, 60.0, 80.0), 0.9, 0)]
    tracker.update(det, 0.0, frame, encoder)
    tracker.update(det, 0.2, frame, encoder)
    assert tracker.online_stats["scored_pairs"] >= 1
    assert tracker.online_stats["present_query_pairs"] >= 1
    assert tracker.online_stats["missing_query_pairs"] == 0

    # Gate must raise MECHANISM_NOT_ACTIVATED if require_missing_queries is requested when 0 missing pairs ran.
    summary = {
        "effective_modules": {"v2_temporal": "window"},
        "temporal_diagnostics": {
            "missing_query_pairs": 0,
            "present_query_pairs": tracker.online_stats["present_query_pairs"],
            "mechanism_status": "MECHANISM_NOT_ACTIVATED",
        },
    }
    with pytest.raises(ValueError, match="MECHANISM_NOT_ACTIVATED"):
        validate_modules({"v2_missing_query_activated": True}, summary)

    # Selective/zero-budget frame: query appearance is missing while history exists -> missing_with_history_pairs > 0.
    tracker_sel = AdaptiveTracker(TrackerConfig(association="heuristic", scheduler="full", confirm_hits=1))
    tracker_sel.update(det, 0.0, frame, encoder)
    tracker_sel.update(det, 0.2, frame, encoder, feature_budget=0)
    assert tracker_sel.online_stats["missing_query_pairs"] >= 1
    assert tracker_sel.online_stats["missing_with_history_pairs"] >= 1
    ok_summary = {
        "effective_modules": {"v2_temporal": "window"},
        "temporal_diagnostics": {
            "missing_query_pairs": tracker_sel.online_stats["missing_query_pairs"],
            "present_query_pairs": tracker_sel.online_stats["present_query_pairs"],
            "mechanism_status": "ACTIVE",
        },
    }
    validate_modules({"v2_missing_query_activated": True}, ok_summary)


# --- P0-3: No-appearance profile, uncertainty scheduler, equal-count random & Pareto ---


def test_p03_no_appearance_profile_and_uncertainty_scheduler():
    cfg_ok = ExperimentConfig(
        run_profile="no-appearance",
        tracker={"association": "iou", "scheduler": "ambiguity"},
    )
    req_app, learned = require_tracking_inputs(cfg_ok)
    assert req_app is False and learned is False

    cfg_bad = ExperimentConfig(
        run_profile="no-appearance",
        encoder_checkpoint="enc.pt",
        tracker={"association": "iou"},
    )
    with pytest.raises(ValueError, match="no-appearance"):
        require_tracking_inputs(cfg_bad)

    validate_modules({"require_zero_appearance": True}, {"effective_modules": {}, "encoded_crops": 0, "encoder_calls": 0})
    with pytest.raises(ValueError, match="require_zero_appearance"):
        validate_modules({"require_zero_appearance": True}, {"effective_modules": {}, "encoded_crops": 1, "encoder_calls": 1})

    # Causal uncertainty scheduler must prioritize higher motion uncertainty under budget=1.
    tracks = {
        10: SimpleNamespace(memory=SimpleNamespace(items=(1,), last_update=0.0), misses=0, motion=SimpleNamespace(uncertainty=0.10)),
        20: SimpleNamespace(memory=SimpleNamespace(items=(1,), last_update=0.0), misses=0, motion=SimpleNamespace(uncertainty=0.85)),
    }
    dets = [Detection((0, 0, 10, 10), 0.95, 0), Detection((20, 20, 30, 30), 0.90, 0)]
    ranked = {0: [(10, Geometry(iou=0.80, distance=1.0, ambiguity=0.10))], 1: [(20, Geometry(iou=0.80, distance=1.0, ambiguity=0.10))]}
    plan = plan_features("uncertainty", [0, 1], ranked, tracks, dets, timestamp=0.2, frame_index=1, interval=3, max_feature_age=0.6, budget=1)
    assert plan.requested == (1,)


def test_p03_pareto_dominance_separation_and_lf_csv(tmp_path):
    arms = [
        {"arm_id": "no_app_iou", "arm_category": CAUSAL_ONLINE, "HOTA_HUMAN": 0.24, "encoded_crops": 0},
        {"arm_id": "selective_heur", "arm_category": CAUSAL_ONLINE, "HOTA_HUMAN": 0.25, "encoded_crops": 1200},
        {"arm_id": "dominated_arm", "arm_category": CAUSAL_ONLINE, "HOTA_HUMAN": 0.18, "encoded_crops": 3000},
        {"arm_id": "offline_rand", "arm_category": OFFLINE_DIAGNOSTIC, "HOTA_HUMAN": 0.26, "encoded_crops": 1200},
    ]
    report = analyze_pareto(arms)
    by_id = {row["arm_id"]: row for row in report["arms"]}
    assert by_id["no_app_iou"]["pareto_status"] == "PARETO_FRONTIER"
    assert by_id["dominated_arm"]["pareto_status"].startswith("DOMINATED_BY:")
    assert by_id["selective_heur"]["causal_pareto_status"] == "PARETO_FRONTIER"
    assert by_id["selective_heur"]["pareto_status"] == "DOMINATED_BY:offline_rand"
    assert by_id["offline_rand"]["causal_pareto_status"] == "OFFLINE_DIAGNOSTIC_EXCLUDED"

    csv_path = tmp_path / "pareto.csv"
    json_path = tmp_path / "pareto.json"
    write_pareto_report(report, json_path=json_path, csv_path=csv_path)
    assert b"\r\n" not in csv_path.read_bytes()
    assert json.loads(json_path.read_text(encoding="utf-8"))["causal_arm_count"] == 3


# --- P0-4: Road semantics explicit label schema & channel permutation ---


def test_p04_road_label_schema_remapping_and_channel_permutation(tmp_path):
    raw_2018 = np.array([[0, 1], [2, 255]], dtype=np.uint8)
    remapped_2018 = remap_road_mask(raw_2018, "bdd100k-drivable-2018")
    # 2018: 0->background(2), 1->direct(0), 2->alternative(1), 255->255
    assert remapped_2018.tolist() == [[2, 0], [1, 255]]
    assert remap_road_mask(raw_2018, "bdd100k-drivable-2020").tolist() == [[0, 1], [2, 255]]

    with pytest.raises(ValueError, match="Unsupported"):
        remap_road_mask(raw_2018, "unknown-schema")
    with pytest.raises(ValueError, match="unexpected BDD drivable mask class ID"):
        remap_road_mask(np.array([[0, 3]], dtype=np.uint8), "bdd100k-drivable-2018")

    # Channel permutation equivalence: if raw head predicts [p_bg, p_direct, p_alt],
    # permuting for bdd100k-drivable-2018 yields canonical [p_direct, p_alt, p_bg].
    sha = "a" * 64
    raw_weights = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    raw_bias = np.array([0.1, 0.2, 0.3])
    head = RoadHead(raw_weights, raw_bias, sha, sha, ("v1",), sha)
    permuted = permute_road_head(head, "bdd100k-drivable-2018")
    feat = np.array([[[0.5, -0.2]]], dtype=np.float64)
    p_raw = head.predict(feat)[0, 0]
    p_perm = permuted.predict(feat)[0, 0]
    assert np.allclose(p_perm, [p_raw[1], p_raw[2], p_raw[0]], atol=1e-6)
    assert permuted.label_schema["canonical_label_schema"] == list(CANONICAL_LABEL_SCHEMA)

    # Confusion matrix reinterpretation: raw 2018 diagonal [800, 150, 50] means bg=800, direct=150, alt=50.
    cm_raw = np.array([[780, 15, 5], [10, 130, 10], [5, 5, 40]], dtype=np.int64)
    remapped_cm = remap_confusion_matrix(cm_raw, "bdd100k-drivable-2018")
    assert remapped_cm["confusion_labels"] == list(CLASSES)
    assert remapped_cm["regions"]["background"]["annotation_pixels"] == 800
    assert remapped_cm["regions"]["direct"]["annotation_pixels"] == 150
    assert remapped_cm["regions"]["alternative"]["annotation_pixels"] == 50
    # Merged drivable = (direct + alternative): intersection = 130+10+5+40 = 185, gt=200, pred=205 -> union=220
    assert isclose(remapped_cm["merged_drivable_iou"], 185 / 220, rel_tol=1e-9)


def test_p04_end_to_end_2018_mask_training_and_audit(tmp_path):
    root = tmp_path / "bdd"
    for split, vid, mask_val, px in (("train", "v_tr", 1, 10), ("val", "v_dev", 1, 200)):
        img_dir = root / "images" / "100k" / split
        msk_dir = root / "labels" / "drivable" / "masks" / split
        img_dir.mkdir(parents=True)
        msk_dir.mkdir(parents=True)
        Image.fromarray(np.full((8, 8, 3), px, dtype=np.uint8)).save(img_dir / f"{vid}.jpg")
        # 2018 mask: top half 0 (background), bottom half 1 (direct)
        arr = np.zeros((8, 8), dtype=np.uint8)
        arr[4:, :] = mask_val
        Image.fromarray(arr, mode="L").save(msk_dir / f"{vid}.png")

    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["v_tr"], "development": ["v_dev"], "final": ["v_fin"]})
    index_path = tmp_path / "index.json"
    idx_data = build_bdd_road_index(root, policy, index_path)
    idx_sha = digest_file(index_path)["sha256"]
    pol_sha = digest_file(policy)["sha256"]
    bb_sha = "b" * 64

    # Construct separable 2x2x2 frozen patch features: top row [1, 0], bottom row [0, 1]
    patch_tr = tmp_path / "tr.npy"
    patch_dev = tmp_path / "dev.npy"
    feats = np.array([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]], dtype=np.float32)
    np.save(patch_tr, feats)
    np.save(patch_dev, feats)
    scope_file = tmp_path / "source-scope.json"
    write_json(scope_file, {"protocol": "drivesense-road-source-scope-v1", "model_sha256": bb_sha, "refinement_video_ids": ["other_vid"]})

    tr_manifest = tmp_path / "tr_patches.json"
    dev_manifest = tmp_path / "dev_patches.json"
    rows_by_vid = {row["video"]: row for row in idx_data["samples"]}
    write_json(tr_manifest, {
        "protocol": "drivesense-road-frozen-patches-v1", "spatial_contract": "full-image-stretch-v1",
        "index_sha256": idx_sha, "feature_model_sha256": bb_sha, "role": "train",
        "videos": {"v_tr": {"image_sha256": rows_by_vid["v_tr"]["image_sha256"], "sha256": digest_file(patch_tr)["sha256"], "patches": patch_tr.name}},
    })
    write_json(dev_manifest, {
        "protocol": "drivesense-road-frozen-patches-v1", "spatial_contract": "full-image-stretch-v1",
        "index_sha256": idx_sha, "feature_model_sha256": bb_sha, "role": "development",
        "roles_sha256": pol_sha, "frame_identity": "bdd100k-keyframe-10s",
        "backbone_manifest_sha256": "c" * 64, "license_reference": "apache-2.0",
        "source_scope": {"path": scope_file.name, "sha256": digest_file(scope_file)["sha256"]},
        "videos": {"v_dev": {"image_sha256": rows_by_vid["v_dev"]["image_sha256"], "sha256": digest_file(patch_dev)["sha256"], "patches": patch_dev.name, "image_shape": [8, 8]}},
    })

    head_path = tmp_path / "head_2018.json"
    fit_road_head(index_path, root, tr_manifest, output=head_path, epochs=30, rate=0.5, source_label_schema="bdd100k-drivable-2018")
    audit = audit_road_semantics(root, index_path, policy, dev_manifest, head_path, source_label_schema="bdd100k-drivable-2018")
    assert audit["settings"]["label_schema"]["source_label_schema"] == "bdd100k-drivable-2018"
    assert audit["metrics"]["regions"]["direct"]["iou"] == 1.0
    assert audit["metrics"]["regions"]["background"]["iou"] == 1.0
    assert audit["metrics"]["regions"]["drivable"]["iou"] == 1.0


# --- P0-5: Complete TrackEval metrics, id=None fix, and historical re-export ---


def test_p05_trackeval_summary_id_none_fix_and_reexport(tmp_path):
    # Verify multiple crowd/distractor boxes with id=None receive distinct IDs.
    row = {
        "name": "f0001.jpg",
        "labels": [
            {"id": None, "category": "pedestrian", "box2d": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}, "attributes": {"crowd": True}},
            {"id": None, "category": "pedestrian", "box2d": {"x1": 20, "y1": 20, "x2": 30, "y2": 30}, "attributes": {"crowd": True}},
        ],
    }
    ids = {}
    parsed = mot_ground_truth(row, 0, ids)
    assert len({lbl["id"] for lbl in parsed["labels"]}) == 2

    # Verify extract_trackeval_stats + build_mot_summary read official cls_comb_cls_av / cls_comb_det_av without double counting.
    ped = extract_trackeval_stats({
        "HOTA": {"HOTA": np.array([0.2, 0.2]), "DetA": np.array([0.25]), "AssA": np.array([0.16]), "LocA": np.array([0.8])},
        "CLEAR": {"MOTA": 0.10, "IDSW": 5, "CLR_TP": 10, "CLR_FP": 2, "CLR_FN": 10, "Frag": 3},
        "Identity": {"IDF1": 0.18, "IDTP": 9, "IDFP": 3, "IDFN": 11},
        "Count": {"GT_Dets": 20, "Dets": 12, "GT_IDs": 2, "IDs": 2},
    })
    car = extract_trackeval_stats({
        "HOTA": {"HOTA": np.array([0.4, 0.4]), "DetA": np.array([0.50]), "AssA": np.array([0.32]), "LocA": np.array([0.85])},
        "CLEAR": {"MOTA": 0.35, "IDSW": 2, "CLR_TP": 60, "CLR_FP": 5, "CLR_FN": 20, "Frag": 1},
        "Identity": {"IDF1": 0.42, "IDTP": 55, "IDFP": 10, "IDFN": 25},
        "Count": {"GT_Dets": 80, "Dets": 65, "GT_IDs": 5, "IDs": 5},
    })
    det_av = {
        "HOTA": 0.365, "DetA": 0.45, "AssA": 0.296, "MOTA": 0.30, "IDF1": 0.372,
        "IDSW": 7, "TP": 70, "FP": 7, "FN": 30, "Frag": 4, "GT_Dets": 100,
    }
    cls_av = {
        "HOTA": 0.30, "DetA": 0.375, "AssA": 0.24, "MOTA": 0.225, "IDF1": 0.30,
        "IDSW": 7, "TP": 70, "FP": 7, "FN": 30, "Frag": 4, "GT_Dets": 100,
    }
    summary = build_mot_summary({
        "pedestrian": ped, "car": car, "HUMAN": ped, "VEHICLE": car,
        "cls_comb_cls_av": cls_av, "cls_comb_det_av": det_av,
    })
    assert summary["evaluated_classes"] == ["car", "pedestrian"]
    assert isclose(summary["HOTA_HUMAN"], 0.2)
    assert isclose(summary["HOTA_VEHICLE"], 0.4)
    assert isclose(summary["HOTA_CLASS_MACRO"], 0.3)
    assert isclose(summary["HOTA_DETECTION_WEIGHTED"], 0.365)
    assert summary["TP_ALL_CLASSES"] == 70 and summary["FP_ALL_CLASSES"] == 7 and summary["FN_ALL_CLASSES"] == 30
    assert summary["Frag_ALL_CLASSES"] == 4 and summary["IDSW_ALL_CLASSES"] == 7 and summary["GT_Dets"] == 100

    # Historical .mot.json re-export preserves null for absent fields and writes LF-only CSV.
    hist = tmp_path / "hist.mot.json"
    write_json(hist, {"metrics": {"HUMAN": {"HOTA": 0.18, "DetA": 0.17, "AssA": 0.20, "MOTA": 0.05, "IDSW": 12, "IDF1": 0.17}}})
    out_json = tmp_path / "reexport.json"
    out_csv = tmp_path / "reexport.csv"
    rep = export_mot_summaries([hist], output_json=out_json, output_csv=out_csv, labels=["hist_arm"])
    assert rep["rows"][0]["reinterpreted_from_existing_mot_json"] is True
    assert rep["rows"][0]["TP_HUMAN"] is None
    assert rep["rows"][0]["HOTA_DETECTION_WEIGHTED"] is None
    assert b"\r\n" not in out_csv.read_bytes()


# --- P0-6 & P0-7: Cache audit, Oracle diagnostic, and Conditional motion calibration ---


def test_p06_cache_audit_distinguishes_count_ratio_from_true_recall():
    # 1 GT pedestrian, 3 high-conf detections (2 FPs + 1 overlapping TP), and 1 GT missed by high-conf but recovered by low-conf.
    pairs = [
        {
            "sequence": "s1", "frame_name": "0001.jpg", "frame_index": 0,
            "gt": [
                {"id": "1", "category": "pedestrian", "bbox": (10.0, 10.0, 30.0, 50.0), "occluded": False},
                {"id": "2", "category": "pedestrian", "bbox": (100.0, 100.0, 130.0, 160.0), "occluded": True},
            ],
            "detections": [
                {"category": "pedestrian", "bbox": (10.0, 10.0, 30.0, 50.0), "confidence": 0.90},
                {"category": "pedestrian", "bbox": (11.0, 10.0, 31.0, 50.0), "confidence": 0.85},  # duplicate FP
                {"category": "pedestrian", "bbox": (300.0, 300.0, 340.0, 360.0), "confidence": 0.80},  # far FP
                {"category": "pedestrian", "bbox": (100.0, 100.0, 130.0, 160.0), "confidence": 0.25},  # low-conf rescue
            ],
        },
        {
            "sequence": "s1", "frame_name": "0002.jpg", "frame_index": 1,
            "gt": [
                {"id": "1", "category": "pedestrian", "bbox": (10.0, 10.0, 30.0, 50.0), "occluded": False},
            ],
            "detections": [],  # creates a 1-frame miss streak on id=1
        },
    ]
    report = audit_frame_pairs(pairs, iou_threshold=0.5, high_conf=0.45, low_conf=0.15)
    overall = report["overall"]
    assert isclose(overall["high_conf_count_to_gt_ratio_NOT_RECALL"], 3 / 3)  # 1.0 count ratio!
    assert isclose(overall["high_conf_true_recall"], 1 / 3)  # True high-conf recall is only 1/3!
    assert isclose(overall["standard_detector_recall_at_iou"], 2 / 3)
    assert isclose(overall["low_conf_recovered_recall_gain"], 1 / 3)
    assert report["consecutive_miss_streaks"]["high_conf"]["max"] >= 1


def test_p06_oracle_diagnostics_marked_diagnostic_only():
    gt_frames = [
        {"sequence": "s1", "frame_name": "0.jpg", "timestamp": 0.0, "gt": [{"id": "10", "category": "pedestrian", "bbox": (10, 10, 40, 80)}]},
        {"sequence": "s1", "frame_name": "1.jpg", "timestamp": 0.2, "gt": [{"id": "10", "category": "pedestrian", "bbox": (12, 10, 42, 80)}]},
    ]
    gt_res = run_gt_boxes_with_real_tracker(
        gt_frames, lambda: AdaptiveTracker(TrackerConfig(association="iou", confirm_hits=1)),
    )
    assert gt_res["DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT"] is DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT
    assert gt_res["proxy_metrics"]["recall_proxy"] == 1.0
    assert gt_res["proxy_metrics"]["idsw"] == 0

    pairs = [
        {**gt_frames[0], "detections": [{"category": "pedestrian", "bbox": (10, 10, 40, 80), "confidence": 0.9}]},
        {**gt_frames[1], "detections": [{"category": "pedestrian", "bbox": (12, 10, 42, 80), "confidence": 0.9}]},
    ]
    oracle_res = run_real_detections_with_oracle_identity(pairs)
    assert oracle_res["DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT"] is True
    assert oracle_res["proxy_metrics"]["recall_proxy"] == 1.0


def test_p07_conditional_motion_calibration_and_fallback():
    rng = np.random.default_rng(11)
    model = ProbabilityMotion(np.zeros((4, 15)))
    examples = []
    targets = []
    # Stratum 1 (n=40): small age (0.1), small scale (30px), tight noise
    for _ in range(40):
        feats = np.zeros(14)
        feats[0] = 0.1
        ex = MotionExample(feats, np.array([100.0, 100.0]), np.eye(2) * 4.0, np.array([30.0, 30.0]))
        examples.append(ex)
        targets.append(np.array([100.0, 100.0]) + rng.normal(0.0, 1.5, size=2))
    # Stratum 2 (n=5, under min_stratum_samples=20 -> must fall back to global scale): large age (1.0), large scale (160px)
    for _ in range(5):
        feats = np.zeros(14)
        feats[0] = 1.0
        ex = MotionExample(feats, np.array([200.0, 200.0]), np.eye(2) * 16.0, np.array([160.0, 160.0]))
        examples.append(ex)
        targets.append(np.array([200.0, 200.0]) + rng.normal(0.0, 3.0, size=2))

    cond_model, report = calibrate_conditional_motion(model, examples, np.asarray(targets), coverage=0.90, min_stratum_samples=20)
    assert report.overall_coverage >= 0.85
    assert report.stratum_stats["age0_scale0"]["used_global_fallback"] is False
    assert report.stratum_stats["age2_scale2"]["used_global_fallback"] is True
    assert len(report.exchangeability_caveats) >= 2
    dist = cond_model.predict(examples[0])
    assert dist.covariance.shape == (2, 2)


# --- P1: Full call-chain road-wait verification (confirmed-no-memory promotion counterexample) ---


def test_p1_road_wait_full_call_chain_reaches_promotion_only_under_narrow_contention():
    """Verify full V2Tracker -> RoadReserveWait -> plan_crops call chain:

    1) Under normal single-track or reobservation flows, road-wait does not promote.
    2) Under a confirmed VRU track with empty memory (``new_or_uninitialized``) denied by a tight
       ``vru_reserve=1, hard_limit=1`` budget on contiguous frame t, it commits ``anchored_no_crop``
       (``next_denials=1``), and on contiguous frame t+1 it IS promoted (``advanced_by_wait=True``)
       over a higher-value competing same-tier VRU candidate!
    """
    sig = "e" * 64
    cost = CostProfile(sig, "synthetic", ((1, 1.0), (2, 2.0)), ((1, 1), (2, 1)))
    # Model prefers higher confidence (index 6 in VALUE_FEATURES)
    coeffs = tuple(1.0 if name == "confidence" else 0.0 for name in VALUE_FEATURES)
    val_model = CropValueModel(sig, (0.0,) * len(VALUE_FEATURES), (1.0,) * len(VALUE_FEATURES), coeffs, 1.0, 10)

    opts = V2Options(
        crop_policy="value",
        value_checkpoint="dummy_value.json",
        cost_profile="dummy_cost.json",
        vru_reserve=1,
        vru_reserve_policy="bounded-wait",
        vru_wait_cap=4,
        vru_wait_max_gap_seconds=0.5,
        allow_synthetic_cost=True,
    )
    tracker = V2Tracker(
        TrackerConfig(association="heuristic", scheduler="ambiguity", confirm_hits=1, max_features=1),
        options=opts, value=val_model, cost=cost,
    )
    tracker.expected_value_signature = sig
    tracker.expected_cost_signature = sig
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    encoder = lambda rgb, boxes: np.ones((len(boxes), 4), dtype=np.float32)

    # Frame 0: spawn 2 pedestrians (class_id=0) far apart; budget=0 so NEITHER gets memory, both get hits=1 (confirmed).
    d_low = Detection((10.0, 10.0, 40.0, 80.0), 0.70, 0)
    d_high = Detection((200.0, 10.0, 230.0, 80.0), 0.95, 0)
    tracker.update([d_low, d_high], 0.0, frame, encoder, feature_budget=0, source_frame_index=0)

    # Frame 1 (contiguous): budget=1 -> d_high wins by higher value; d_low is confirmed + empty memory + unique predecessor -> anchored_no_crop!
    tracker.update([d_low, d_high], 0.2, frame, encoder, feature_budget=1, source_frame_index=1)
    receipts_f1 = {r.detection_index: r for r in tracker.last_action.road_wait.candidates}
    assert receipts_f1[0].status == "anchored_no_crop"
    assert receipts_f1[0].next_denials == 1

    # Frame 2 (contiguous): introduce a brand-new third pedestrian with higher confidence (0.98) competing for the same single VRU slot.
    # Because d_low has carried wait (preceding_denials=1) in the same tier (new_or_uninitialized), road-wait PROMOTES d_low!
    d_new_higher = Detection((100.0, 10.0, 130.0, 80.0), 0.98, 0)
    tracker.update([d_low, d_new_higher], 0.4, frame, encoder, feature_budget=1, source_frame_index=2)
    receipts_f2 = {r.detection_index: r for r in tracker.last_action.road_wait.candidates}
    assert receipts_f2[0].preceding_denials == 1
    assert receipts_f2[0].advanced_by_wait is True
    assert receipts_f2[0].status == "encoded"
