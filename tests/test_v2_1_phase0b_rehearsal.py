"""End-to-end synthetic rehearsal and regression suite for Phase 0A final closure (Sections 1-16)."""

import json
from math import isclose, log
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import pytest

from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.learning.calibration import build_prior_sidecar, resolve_calibration_spec, safe_logit
from drivesense.learning.calibration_diag import diagnose_association_calibration, fit_and_evaluate_posthoc
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.v2.config import V2Options
from drivesense.v2.det_eval import evaluate_bdd_det_file, evaluate_coco_protocol_numpy
from drivesense.v2.motion import (
    MOTION_PROTOCOL,
    MotionExample,
    ProbabilityMotion,
    main as motion_cli_main,
    save_motion_replay,
)
from drivesense.v2.oracle_diagnostic import main as oracle_cli_main
from drivesense.v2.pareto import CAUSAL_ONLINE, analyze_pareto, compute_pareto_status, load_arms_from_run_dir
from drivesense.v2.tracker import V2Tracker

from scripts.phase0b.audit_matrix_and_cli import audit_strict_ab_pairs, parse_dag_command, run_full_audit
from scripts.phase0b.prepare_calibration_sidecars import generate_sidecar
from scripts.phase0b.resolve_server_assets import resolve_server_assets
from scripts.phase0b.run_phase0b import package_handoff, run_phase0b_pipeline
from scripts.phase0b.verify_road_masks_readonly import decide_schema, inspect_split
from scripts.phase0b.watchdog import WatchdogDAGRunner


def _make_synthetic_server_root(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    """Create a complete miniature server asset tree with valid manifests, caches, masks, and policy."""
    root = tmp_path / "server_root"
    for rel in (
        "weights", "runs/appearance-dinov2-proj", "runs/assoc-bce", "runs/assoc-rank",
        "runs/v2/temporal-window", "artifacts/cache", "artifacts/v2", "artifacts/association",
        "configs",
        "data/raw/bdd100k/images/track/val/seq_dev_1",
        "data/raw/bdd100k/images/track/val/seq_fin_1",
        "data/raw/bdd100k/labels/box_track_20/val",
        "data/raw/bdd100k/images/100k/val",
        "data/raw/bdd100k/labels/det_20",
        "data/raw/bdd100k/labels/drivable/masks/train",
        "data/raw/bdd100k/labels/drivable/masks/val",
    ):
        (root / rel).mkdir(parents=True, exist_ok=True)

    # Dummy weights & checkpoints
    for rel in (
        "weights/yolo11n.pt",
        "runs/appearance-dinov2-proj/last.pt",
        "runs/assoc-bce/last.pt",
        "runs/assoc-rank/last.pt",
        "runs/v2/temporal-window/last.pt",
    ):
        (root / rel).write_bytes(f"synthetic-{rel}".encode())

    # Motion checkpoint + optional value/cost
    write_json(root / "runs/v2/motion.json", {"protocol": MOTION_PROTOCOL})
    write_json(root / "artifacts/v2/cost-profile.json", {"protocol": "drivesense-v2-crop-cost-v1"})
    write_json(root / "runs/v2/value.json", {"protocol": "drivesense-v2-crop-value-v1"})

    # Sequence policy
    policy_path = root / "configs/sequence-policy.json"
    write_json(policy_path, {"version": 1, "train": ["seq_tr_1"], "development": ["seq_dev_1"], "final": ["seq_fin_1"]})

    # Synthetic BDD MOT images + labels for seq_dev_1 (2 frames)
    for idx in (0, 1):
        Image.fromarray(np.full((64, 64, 3), 20 + idx, dtype=np.uint8)).save(
            root / f"data/raw/bdd100k/images/track/val/seq_dev_1/f{idx:04d}.jpg"
        )
        Image.fromarray(np.full((64, 64, 3), 80 + idx, dtype=np.uint8)).save(
            root / f"data/raw/bdd100k/images/track/val/seq_fin_1/f{idx:04d}.jpg"
        )
    gt_frames = [
        {
            "name": "f0000.jpg", "frameIndex": 0,
            "labels": [
                {"id": "10", "category": "pedestrian", "box2d": {"x1": 10, "y1": 10, "x2": 30, "y2": 50}, "attributes": {"occluded": False}},
            ],
        },
        {
            "name": "f0001.jpg", "frameIndex": 1,
            "labels": [
                {"id": "10", "category": "pedestrian", "box2d": {"x1": 12, "y1": 10, "x2": 32, "y2": 50}, "attributes": {"occluded": False}},
            ],
        },
    ]
    write_json(root / "data/raw/bdd100k/labels/box_track_20/val/seq_dev_1.json", gt_frames)
    write_json(root / "data/raw/bdd100k/labels/box_track_20/val/seq_fin_1.json", gt_frames)

    # Synthetic BDD DET val image + annotation
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(root / "data/raw/bdd100k/images/100k/val/det001.jpg")
    write_json(root / "data/raw/bdd100k/labels/det_20/det_val.json", [{
        "name": "det001.jpg",
        "labels": [
            {"category": "pedestrian", "box2d": {"x1": 10, "y1": 10, "x2": 30, "y2": 50}, "attributes": {}},
        ],
    }])

    # Synthetic BDD drivable 2018 masks with explicit palette & manifest
    palette = [0, 0, 0, 219, 94, 86, 86, 211, 219] + [0] * (768 - 9)
    for split in ("train", "val"):
        arr = np.zeros((16, 16), dtype=np.uint8)
        arr[10:, :] = 1
        img = Image.fromarray(arr, mode="P")
        img.putpalette(palette)
        img.save(root / f"data/raw/bdd100k/labels/drivable/masks/{split}/sample_drivable_id.png")
    write_json(root / "data/raw/bdd100k/labels/drivable/manifest.json", {"dataset_version": "bdd100k-drivable-2018"})

    # Synthetic MOT detection cache + verified pin
    cache_path = root / "artifacts/cache/mot-val.cache.jsonl"
    det_sha = digest_file(root / "weights/yolo11n.pt")["sha256"]
    contract = {"kind": "yolo", "class_space": "coco", "resolution": 640, "confidence": 0.1}
    detector_models = {"detector": {"backend": "pytorch", "sha256": det_sha}}
    lines = [
        json_line({"type": "detection_cache", "version": 2, "contract": contract, "detector_models": detector_models, "manifest": {"config": {"detector": contract}}}),
        json_line({"frame": {"sequence": "seq_dev_1", "name": "f0000.jpg", "index": 0, "time_seconds": 0.0, "width": 64, "height": 64},
                   "detections": [
                       {"bbox": [10.0, 10.0, 30.0, 50.0], "confidence": 0.90, "class_id": 0},
                       {"bbox": [45.0, 45.0, 60.0, 60.0], "confidence": 0.80, "class_id": 0},  # FP box
                   ]}),
        json_line({"frame": {"sequence": "seq_dev_1", "name": "f0001.jpg", "index": 1, "time_seconds": 0.2, "width": 64, "height": 64},
                   "detections": [
                       {"bbox": [12.0, 10.0, 32.0, 50.0], "confidence": 0.88, "class_id": 0},
                   ]}),
    ]
    cache_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pin_path = root / "artifacts/cache/mot-val.cache.jsonl.pin.json"
    write_json(pin_path, {"version": 2, "sha256": digest_file(cache_path)["sha256"], "contract": contract, "detector_models": detector_models})

    # Synthetic training NPZs
    d1_npz = root / "artifacts/association/train.npz"
    np.savez_compressed(d1_npz, labels=np.array([1] * 100 + [0] * 7, dtype=np.int64))
    v2_npz = root / "artifacts/v2/temporal-train.npz"
    np.savez_compressed(v2_npz, labels=np.array([1] * 100 + [0] * 6, dtype=np.int64), window_labels=np.array([1] * 50 + [0] * 50 + [-1] * 6))
    return root, {"d1_npz": d1_npz, "v2_npz": v2_npz, "cache": cache_path, "pin": pin_path, "policy": policy_path}


# --- Sections 1, 2, 4: Asset Resolver + Real Argparse CLI Gate + Strict A/B Config Diff ---


def test_sections_1_2_4_asset_resolver_cli_parse_and_ab_audit(tmp_path):
    root, _ = _make_synthetic_server_root(tmp_path)
    out = tmp_path / "phase0b_out"
    res = resolve_server_assets(asset_root=root, output_dir=out, device="cpu", allow_unpinned_synthetic=True)
    assert res["status"] == "READY"
    assert res["compatibility_checks"]["cache_pin_valid"] is True
    assert res["compatibility_checks"]["split_policy_valid"] is True

    gen = res["generated_files"]
    audit = run_full_audit(Path(gen["matrix"]), Path(gen["base_config"]), Path(gen["dag"]), out / "audit.json")
    assert audit["passed"] is True
    assert audit["strict_ab_audit"]["pairs_checked"] == 8
    assert audit["strict_ab_audit"]["unresolved_placeholder_cases"] == []
    assert audit["cli_parse_audit"]["tasks_checked"] >= 30

    # Verify non-existent legacy CLI ("matrix") is rejected by real parser!
    with pytest.raises(SystemExit):
        parse_dag_command(["-m", "drivesense", "matrix", "--base", "foo.json"])

    # Verify ambiguous duplicate candidate triggers ASSET_BLOCKED_AMBIGUOUS on split_policy (per-task gating!)
    (root / "artifacts/sequence-policy.json").write_text(
        (root / "configs/sequence-policy.json").read_text(encoding="utf-8"), encoding="utf-8",
    )
    res_amb = resolve_server_assets(asset_root=root, output_dir=tmp_path / "amb_out", device="cpu", allow_unpinned_synthetic=True)
    assert res_amb["assets"]["split_policy"]["status"] == "ASSET_BLOCKED_AMBIGUOUS"
    assert res_amb["blocked_task_count"] > 0
    # Independent E01A road schema task is NOT blocked by split_policy ambiguity!
    assert "E01A_road_schema" not in res_amb["blocked_tasks"]

    # Verify strict A/B auditor catches an unintended field drift
    bad_matrix = json.loads(Path(gen["matrix"]).read_text(encoding="utf-8"))
    bad_matrix["cases"]["e03-d1-bce-full-corrected"]["overrides"]["seed"] = 999
    bad_matrix_path = tmp_path / "bad_matrix.json"
    write_json(bad_matrix_path, bad_matrix)
    ab_bad = audit_strict_ab_pairs(bad_matrix_path, Path(gen["base_config"]))
    assert ab_bad["passed"] is False
    assert any("e03_d1_bce_full" in f for f in ab_bad["failures"])


# --- Section 3 & 5: All 3 Model Sidecars + Calibration Diagnostics + Disjoint Post-Hoc Fitting ---


def test_sections_3_5_all_three_sidecars_and_calibration_diagnostics(tmp_path):
    root, paths = _make_synthetic_server_root(tmp_path)
    d1_sha = digest_file(paths["d1_npz"])["sha256"]
    v2_sha = digest_file(paths["v2_npz"])["sha256"]

    meta_bce = tmp_path / "bce.meta.json"
    meta_rank = tmp_path / "rank.meta.json"
    meta_v2 = tmp_path / "v2.meta.json"
    write_json(meta_bce, {"data_sha256": d1_sha, "training_objective": "weighted-bce-v1", "training_protocol": {"ranking_weight": 0.0}})
    write_json(meta_rank, {"data_sha256": d1_sha, "training_objective": "bidirectional-competition-v1", "training_protocol": {"ranking_weight": 0.5}})
    write_json(meta_v2, {"data_sha256": v2_sha, "training_objective": "weighted-bce-d1-window-v1", "training_protocol": {"ranking_weight": 0.5, "window_weight": 0.25}})

    sc_bce = generate_sidecar(model_kind="d1-bce", checkpoint_path=root / "runs/assoc-bce/last.pt",
                              output_path=tmp_path / "bce.cal.json", train_npz=paths["d1_npz"], checkpoint_meta_json=meta_bce)
    sc_rank = generate_sidecar(model_kind="d1-rank", checkpoint_path=root / "runs/assoc-rank/last.pt",
                               output_path=tmp_path / "rank.cal.json", train_npz=paths["d1_npz"], checkpoint_meta_json=meta_rank)
    sc_v2 = generate_sidecar(model_kind="v2-temporal-window", checkpoint_path=root / "runs/v2/temporal-window/last.pt",
                             output_path=tmp_path / "v2.cal.json", train_npz=paths["v2_npz"], checkpoint_meta_json=meta_v2)

    assert sc_bce["exact_posterior_guarantee"] is True and isclose(sc_bce["positive_weight"], 7 / 100)
    assert sc_rank["exact_posterior_guarantee"] is False and isclose(sc_rank["positive_weight"], 7 / 100)
    assert sc_v2["exact_posterior_guarantee"] is False and isclose(sc_v2["positive_weight"], 6 / 100)

    # Wrong NPZ bound to checkpoint must fail closed!
    with pytest.raises(ValueError, match="does not match NPZ sha256"):
        generate_sidecar(model_kind="v2-temporal-window", checkpoint_path=root / "runs/v2/temporal-window/last.pt",
                         output_path=tmp_path / "wrong.cal.json", train_npz=paths["d1_npz"], checkpoint_meta_json=meta_v2)

    # Section 5: Calibration diagnostic + Hungarian competition + post-hoc temperature/affine fitting
    pw = 0.06
    true_p = np.array([0.85, 0.80, 0.15, 0.10, 0.75, 0.20])
    labels = np.array([1, 1, 0, 0, 1, 0], dtype=np.float64)
    biased_logits = safe_logit(true_p) + log(pw)
    group_keys = np.array([[0, 0, 1, 0], [0, 0, 2, 1], [0, 0, 1, 1], [0, 0, 2, 0], [0, 1, 1, 0], [0, 1, 2, 0]])
    spec = resolve_calibration_spec(mode="weighted_bce_prior_correction",
                                    checkpoint_state={"calibration_metadata": {"positive_weight": pw, "has_auxiliary_losses": False}})
    diag = diagnose_association_calibration(biased_logits, labels, spec, max_cost=0.65, group_keys=group_keys)
    assert diag["DIAGNOSTIC_ONLY_GT_ISOLATED"] is True
    assert diag["calibrated"]["brier"] < diag["raw"]["brier"]
    assert diag["calibrated"]["hungarian_competition"]["accepted_true_matches"] > diag["raw"]["hungarian_competition"]["accepted_true_matches"]

    # Post-hoc fitting on disjoint sequences vs overlap/final rejection
    ckpt_sha = digest_file(root / "runs/v2/temporal-window/last.pt")["sha256"]
    with pytest.raises(ValueError, match="overlap"):
        fit_and_evaluate_posthoc(
            fit_logits=biased_logits, fit_labels=labels, eval_logits=biased_logits, eval_labels=labels,
            fit_sequences=["s1"], eval_sequences=["s1"], fit_role="calibration", mode="affine_logit_calibration",
            checkpoint_sha256=ckpt_sha, sidecar_output=tmp_path / "bad_aff.json",
        )
    aff_spec, aff_rep = fit_and_evaluate_posthoc(
        fit_logits=biased_logits, fit_labels=labels, eval_logits=biased_logits, eval_labels=labels,
        fit_sequences=["s_cal"], eval_sequences=["s_dev"], fit_role="calibration", mode="affine_logit_calibration",
        checkpoint_sha256=ckpt_sha, sidecar_output=tmp_path / "aff.cal.json", report_output=tmp_path / "aff_rep.json",
    )
    assert aff_spec.mode == "affine_logit_calibration"
    assert aff_rep["split_isolation"]["disjoint_verified"] is True


# --- Section 6 & 7: Oracle (A, B, C1 keep-FP, C2 drop-FP) + Standard BDD DET AP ---


def test_sections_6_7_oracle_keep_vs_drop_fp_and_bdd_det_ap(tmp_path):
    root, paths = _make_synthetic_server_root(tmp_path)
    oracle_out = tmp_path / "oracle_out"
    oracle_cli_main([
        "--cache", str(paths["cache"]), "--ground-truth", str(root / "data/raw/bdd100k/labels/box_track_20/val"),
        "--split-policy", str(paths["policy"]), "--role", "development", "--output-dir", str(oracle_out),
    ])
    summary = json.loads((oracle_out / "oracle_summary.json").read_text(encoding="utf-8"))
    assert summary["DIAGNOSTIC_ONLY_NOT_FOR_DEPLOYMENT"] is True
    # C1 keeps the unmatched detector FP (fp=1), while C2 drops it (fp=0)!
    assert summary["arms"]["C1_real_det_oracle_id_keep_fp"]["proxy_metrics"]["fp"] == 1
    assert summary["arms"]["C2_real_det_oracle_id_drop_fp"]["proxy_metrics"]["fp"] == 0
    assert summary["arms"]["C1_real_det_oracle_id_keep_fp"]["unmatched_fp_retained"] == 1
    assert summary["arms"]["C2_real_det_oracle_id_drop_fp"]["unmatched_fp_dropped"] == 1
    for arm in summary["arms"].values():
        assert Path(arm["tracks_jsonl"]).is_file()

    # Section 7: COCO-protocol DET AP tests (perfect, missed, duplicate, wrong class, crowd)
    perfect = [{"name": "i1", "gt": [{"category": "pedestrian", "bbox": (10, 10, 40, 80), "crowd": False}],
                "predictions": [{"category": "pedestrian", "bbox": (10, 10, 40, 80), "score": 0.95}]}]
    rep_perf = evaluate_coco_protocol_numpy(perfect, classes=("pedestrian", "car"))
    assert isclose(rep_perf["overall"]["AP50"], 1.0, abs_tol=1e-6)
    assert isclose(rep_perf["overall"]["mAP50_95"], 1.0, abs_tol=1e-6)

    # Duplicate + higher-scored FP + missed GT + wrong class + crowd box (crowd match must NOT count as FP!)
    mixed = [{"name": "i1",
              "gt": [
                  {"category": "pedestrian", "bbox": (10, 10, 40, 80), "crowd": False},
                  {"category": "pedestrian", "bbox": (200, 200, 240, 280), "crowd": False},
                  {"category": "pedestrian", "bbox": (100, 100, 140, 180), "crowd": True},
              ],
              "predictions": [
                  {"category": "pedestrian", "bbox": (10, 10, 40, 80), "score": 0.95},  # TP 1
                  {"category": "pedestrian", "bbox": (11, 10, 41, 80), "score": 0.85},  # duplicate FP before TP 2!
                  {"category": "pedestrian", "bbox": (200, 200, 240, 280), "score": 0.75},  # TP 2 (precision drops to 2/3)
                  {"category": "pedestrian", "bbox": (105, 105, 135, 175), "score": 0.70},  # matches crowd -> ignored!
                  {"category": "car", "bbox": (10, 10, 40, 80), "score": 0.60},  # wrong class
              ]}]
    rep_mix = evaluate_coco_protocol_numpy(mixed, classes=("pedestrian", "car"), operating_conf=0.50)
    assert rep_mix["overall"]["AP50"] < 1.0  # penalized by duplicate FP ranked ahead of TP 2
    assert isclose(rep_mix["per_class"]["pedestrian"]["all"]["precision_at_operating_point"], 2 / 3, abs_tol=1e-6)
    assert rep_mix["class_confusion_at_operating_point"].get("pedestrian->pedestrian") == 2

    # Filtered cache (confidence=0.1 > 0.05) must be REFUSED for standard AP!
    with pytest.raises(ValueError, match="high-confidence-filtered"):
        evaluate_bdd_det_file(
            ground_truth=root / "data/raw/bdd100k/labels/det_20/det_val.json",
            predictions=paths["cache"], cache_pin=paths["pin"],
        )


# --- Sections 9, 10, 11: Multi-Obj Pareto + Motion Recovery Activation + Conditional CLI + Road Abstain ---


def test_sections_9_10_11_pareto_motion_recovery_and_road_abstain(tmp_path):
    # Section 9: Pareto counterexample where arm A wins HUMAN but arm B wins VEHICLE -> neither dominates!
    arms = [
        {"arm_id": "human_biased", "arm_category": CAUSAL_ONLINE, "measurement_mode": "cache_replay", "HOTA_HUMAN": 0.25, "HOTA_VEHICLE": 0.30, "encoded_crops": 100},
        {"arm_id": "vehicle_strong", "arm_category": CAUSAL_ONLINE, "measurement_mode": "cache_replay", "HOTA_HUMAN": 0.22, "HOTA_VEHICLE": 0.40, "encoded_crops": 100},
    ]
    rep = analyze_pareto(arms)
    assert set(rep["frontier_causal_online"]) == {"human_biased", "vehicle_strong"}

    # Mixed cache_replay vs paced_replay latency comparison MUST fail closed
    mixed_lat = [
        {"arm_id": "a", "measurement_mode": "cache_replay", "HOTA_HUMAN": 0.2, "p95_ms": 5.0},
        {"arm_id": "b", "measurement_mode": "paced_replay", "HOTA_HUMAN": 0.2, "p95_ms": 25.0},
    ]
    with pytest.raises(ValueError, match="mixed measurement modes"):
        compute_pareto_status(mixed_lat, (("HOTA_HUMAN", "max"), ("p95_ms", "min")))

    # Section 10: V2Tracker motion="recovery" reaches auxiliary candidate generation -> verified -> committed!
    motion_model = ProbabilityMotion(np.zeros((4, 15)), calibration_scale=2.0)
    opts = V2Options(motion="recovery")
    tracker = V2Tracker(
        TrackerConfig(association="heuristic", scheduler="full", confirm_hits=1, gate_threshold=0.5, recovery_similarity=0.5),
        options=opts, motion=motion_model,
    )
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    emb = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    enc = lambda rgb, boxes: np.tile(emb, (len(boxes), 1))
    tracker.update([Detection((20.0, 20.0, 60.0, 80.0), 0.95, 0)], 0.0, frame, enc)
    tracker.update([Detection((20.0, 20.0, 60.0, 80.0), 0.95, 0)], 0.2, frame, enc)  # hits=2
    tracker.update([], 0.4, frame, enc)  # misses=1
    # Jump box slightly outside tiny standard gate_threshold=0.5, inside auxiliary radius=2.0 & motion gate!
    out = tracker.update([Detection((42.0, 20.0, 82.0, 80.0), 0.95, 0)], 0.6, frame, enc)
    assert len(out) == 1 and out[0].track_id == 1
    assert tracker.motion_recovery_stats["aux_candidates_generated"] >= 1
    assert tracker.motion_recovery_stats["aux_verified_appearance"] >= 1
    assert tracker.motion_recovery_stats["aux_matched_committed"] >= 1

    # Conditional motion calibration CLI end-to-end (calibrate-conditional + evaluate-conditional)
    pol = tmp_path / "pol.json"
    write_json(pol, {"version": 1, "train": ["s_tr", "s_cal"], "development": ["s_dev"], "final": ["s_fin"]})
    pol_sha = digest_file(pol)["sha256"]
    contract = {"detector": "yolo"}
    base_ckpt = tmp_path / "base_motion.json"
    ProbabilityMotion(np.zeros((4, 15)), calibration_scale=1.0).save(
        base_ckpt, contract=contract, data_sha256="a" * 64, training_sequences=["s_tr"], split_policy_sha256=pol_sha,
    )

    def _write_replay(path: Path, seq: str, role: str):
        rows = []
        for i in range(40):
            f = np.zeros(14)
            f[0] = 0.1
            ex = MotionExample(f, np.array([100.0, 100.0]), np.eye(2) * 4.0, np.array([30.0, 30.0]))
            rows.append((seq, ex, np.array([100.5, 99.5])))
        save_motion_replay(path, rows, {
            "protocol": MOTION_PROTOCOL, "feature_order": list(__import__("drivesense.v2.motion", fromlist=["MOTION_FEATURES"]).MOTION_FEATURES),
            "role": role, "split_policy_sha256": pol_sha, "input_contract": contract,
            "detection_cache_sha256": "b" * 64, "sequences": [seq],
        })

    cal_npz, dev_npz = tmp_path / "cal.npz", tmp_path / "dev.npz"
    _write_replay(cal_npz, "s_cal", "train")
    _write_replay(dev_npz, "s_dev", "development")
    cond_out, eval_out = tmp_path / "cond.json", tmp_path / "cond_eval.json"
    motion_cli_main(["calibrate-conditional", "--checkpoint", str(base_ckpt), "--calibration", str(cal_npz),
                     "--policy", str(pol), "--calibration-role", "train", "--min-stratum-samples", "20", "--output", str(cond_out)])
    motion_cli_main(["evaluate-conditional", "--checkpoint", str(base_ckpt), "--conditional", str(cond_out),
                     "--input", str(dev_npz), "--policy", str(pol), "--role", "development", "--output", str(eval_out)])
    ev_data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert ev_data["overall"]["conditional_coverage"] >= 0.90

    # Section 11: Road verifier confirms with manifest+palette, and ABSTAINS on grayscale sky-only masks!
    gray_dir = tmp_path / "gray_masks"
    gray_dir.mkdir()
    arr = np.zeros((16, 16), dtype=np.uint8)
    arr[10:, :] = 1
    Image.fromarray(arr, mode="L").save(gray_dir / "plain_001.png")
    split_gray = inspect_split(gray_dir)
    verdict_abstain = decide_schema({"available": False, "vote": None}, {"train": split_gray, "val": split_gray})
    assert verdict_abstain["schema_decision"] == "ABSTAIN"
    assert verdict_abstain["evidence_grade"] == "ABSTAIN_AUXILIARY_ONLY_INSUFFICIENT"


# --- Sections 14, 15, 16: Full DAG + Watchdog Fault Injection, Sibling Continuation, Resume & Handoff ---


def test_sections_14_15_16_watchdog_fault_isolation_recovery_and_handoff(tmp_path):
    out = tmp_path / "dag_run"
    out.mkdir()
    sentinel = tmp_path / "allow_flaky_pass.flag"
    ok_file = out / "cpu_ok.json"
    flaky_file = out / "flaky_ok.json"
    dep_file = out / "dep_ok.json"
    gpu_file = out / "gpu_ok.json"

    dag = {
        "protocol": "drivesense-v2_1-phase0b-dag-v2",
        "tasks": [
            {"id": "T_flaky", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib, sys; p=pathlib.Path(r'{sentinel}'); sys.exit(0 if p.exists() else 1) if not p.exists() else pathlib.Path(r'{flaky_file}').write_text('{{}}')"],
             "expected_outputs": [str(flaky_file)]},
            {"id": "T_dep_on_flaky", "stage": "E02", "resource": "cpu", "needs": ["T_flaky"],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{dep_file}').write_text('{{}}')"],
             "expected_outputs": [str(dep_file)]},
            {"id": "T_independent_cpu", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{ok_file}').write_text('{{}}')"],
             "expected_outputs": [str(ok_file)]},
            {"id": "T_gpu_blocked_first", "stage": "E02", "resource": "gpu", "needs": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{gpu_file}').write_text('{{}}')"],
             "expected_outputs": [str(gpu_file)]},
        ],
    }
    dag_path = out / "test_dag.json"
    write_json(dag_path, dag)

    # Pass 1: GPU unavailable + T_flaky fails -> T_independent_cpu STILL PASSES, T_dep_on_flaky is BLOCKED_BY_DEPENDENCY!
    runner1 = WatchdogDAGRunner(
        dag_path, out / "watchdog",
        health_check_seconds=0.1, full_inspection_seconds=0.5, external_recheck_seconds=0.05,
        stall_diagnosis_seconds=0.2, max_retries=1, backoff_seconds=0.05, poll_sleep_seconds=0.05,
        max_external_wait_cycles=1,
        gpu_snapshot_fn=lambda idx: {"present": True, "free_mib": 100, "total_mib": 48000, "utilization_pct": 95,
                                     "processes": [{"pid": 99999, "used_mib": 47000, "process_name": "python_videollama2"}]},
    )
    res1 = runner1.execute()
    assert res1["tasks"]["T_flaky"] == "FAILED"
    assert res1["tasks"]["T_dep_on_flaky"] == "BLOCKED_BY_DEPENDENCY"
    assert res1["tasks"]["T_independent_cpu"] in ("PASSED", "SCIENTIFIC_PASS")
    assert res1["tasks"]["T_gpu_blocked_first"] == "PERMANENT_BLOCKED"

    # Pass 2: Clear both faults & resume -> T_flaky, T_dep_on_flaky recover!
    sentinel.write_text("ok", encoding="utf-8")
    runner2 = WatchdogDAGRunner(
        dag_path, out / "watchdog",
        health_check_seconds=0.1, full_inspection_seconds=0.5, external_recheck_seconds=0.05,
        stall_diagnosis_seconds=0.2, max_retries=0, backoff_seconds=0.05, poll_sleep_seconds=0.05,
        gpu_snapshot_fn=lambda idx: {"present": True, "free_mib": 40000, "total_mib": 48000, "utilization_pct": 0, "processes": []},
    )
    res2 = runner2.execute(retry_failed=True)
    assert res2["tasks"]["T_flaky"] in ("PASSED", "SCIENTIFIC_PASS")
    assert res2["tasks"]["T_dep_on_flaky"] in ("PASSED", "SCIENTIFIC_PASS")


def test_section_16_full_pipeline_dry_run_rehearsal(tmp_path):
    root, _ = _make_synthetic_server_root(tmp_path)
    out = tmp_path / "full_rehearsal"
    summary = run_phase0b_pipeline(asset_root=root, output_dir=out, device="cpu", dry_run=True, allow_unpinned_synthetic=True)
    assert summary["status"] == "DRY_RUN_READY"
    assert summary["assets"]["status"] == "READY"
    assert summary["audit"]["passed"] is True

    # Execute CPU-only stages E01A (road schema) and E01B (cache audit) live on synthetic root!
    live_cpu = run_phase0b_pipeline(
        asset_root=root, output_dir=out, device="cpu", allow_unpinned_synthetic=True,
        only_stages={"E01A", "E01B"},
        health_check_seconds=0.2, full_inspection_seconds=1.0, max_retries=0, backoff_seconds=0.05,
    )
    assert live_cpu["status"] == "PASSED"
    assert json.loads((out / "audits/e01a_road_mask_audit.json").read_text(encoding="utf-8"))["verdict"]["schema_decision"] == "bdd100k-drivable-2018"
    assert json.loads((out / "audits/e01b_cache_audit_dev.json").read_text(encoding="utf-8"))["provenance"]["cache_pin_verified"] is True
    assert (out / "handoff_phase0b/HANDOFF_MANIFEST.json").is_file()
    assert (out / "handoff_phase0b/phase0b_run_summary.json").is_file()
