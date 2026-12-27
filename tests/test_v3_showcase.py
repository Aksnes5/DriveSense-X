"""Comprehensive CPU tests for DriveSense-X V3 showcase suite components."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from drivesense.baselines import (
    NATIVE_BASELINES,
    NativeBoTSORT,
    NativeByteTrack,
    NativeOCSORT,
    create_native_baseline,
)
from drivesense.core import load_config
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.experiments import resolve
from drivesense.learning.contract import tracker_signature
from drivesense.runtime import create_tracker
from drivesense.tracking import AdaptiveTracker, Detection, TrackerConfig
from drivesense.tracking.motion import MotionState
from drivesense.v2.binding import make_tracker, verify_scope
from drivesense.v2.motion import (
    ConditionalProbabilityMotion,
    calibrate_conditional_motion,
    fit_probability_motion,
    motion_example,
)
from scripts.v3_showcase.generate_paper_assets import generate_all_assets
from scripts.v3_showcase.render_showcase_demo import render_multipanel_demo, select_best_demo_sequences
from scripts.v3_showcase.run_a6000_suite import (
    _check_gpu_safe,
    _write_paced_subset_policy,
    build_base_mot_config,
    build_parser as build_suite_parser,
    build_v3_baselines_matrix,
    execute_suite,
)


def _dummy_frame(h: int = 120, w: int = 160) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(30, 220, size=(h, w, 3), dtype=np.uint8)


def test_native_bytetrack_two_stage_low_conf_recovery_and_zero_crops():
    tracker = NativeByteTrack(track_high_thresh=0.50, track_low_thresh=0.10, max_lost_seconds=1.5)
    encoder_calls = 0

    def spy_encoder(frame, boxes):
        nonlocal encoder_calls
        encoder_calls += 1
        return np.ones((len(boxes), 8), dtype=np.float32)

    t0 = tracker.update([Detection((10, 10, 50, 80), 0.90, 0)], 0.0, _dummy_frame(), spy_encoder)
    assert len(t0) == 1
    orig_id = t0[0].track_id

    # Frame 1: confidence dips into Stage-2 low range (0.25) -> ByteTrack must retain ID!
    t1 = tracker.update([Detection((14, 10, 54, 80), 0.25, 0)], 0.2, _dummy_frame(), spy_encoder)
    assert len(t1) == 1 and t1[0].track_id == orig_id

    # Frame 2: different class overlapping box must NOT hijack pedestrian ID
    t2 = tracker.update(
        [Detection((18, 10, 58, 80), 0.85, 0), Detection((18, 10, 58, 80), 0.95, 2)],
        0.4, _dummy_frame(), spy_encoder,
    )
    by_cls = {tr.class_id: tr.track_id for tr in t2}
    assert by_cls[0] == orig_id and by_cls[2] != orig_id
    assert encoder_calls == 0


def test_native_ocsort_occlusion_ocr_recovery_and_zero_crops():
    tracker = NativeOCSORT(track_high_thresh=0.50, max_lost_seconds=1.5, ocr_match_thresh=0.80)
    calls = 0

    def spy_encoder(frame, boxes):
        nonlocal calls
        calls += 1
        return np.ones((len(boxes), 8), dtype=np.float32)

    t0 = tracker.update([Detection((20, 20, 60, 100), 0.90, 0)], 0.0, _dummy_frame(), spy_encoder)
    t1 = tracker.update([Detection((26, 20, 66, 100), 0.90, 0)], 0.2, _dummy_frame(), spy_encoder)
    orig_id = t0[0].track_id
    assert t1[0].track_id == orig_id

    # 2 missed frames (occlusion)
    assert tracker.update([], 0.4, _dummy_frame(), spy_encoder) == []
    assert tracker.update([], 0.6, _dummy_frame(), spy_encoder) == []

    # Reappear near last observed box (stopped pedestrian -> KF drifted right, OCR catches last_obs!)
    t4 = tracker.update([Detection((28, 20, 68, 100), 0.88, 0)], 0.8, _dummy_frame(), spy_encoder)
    assert len(t4) == 1 and t4[0].track_id == orig_id
    assert calls == 0


def test_native_botsort_uses_external_encoder_and_resolves_identity_by_reid():
    tracker = NativeBoTSORT(
        track_high_thresh=0.50, proximity_thresh=0.85, appearance_thresh=0.35, use_reid=True,
    )
    frame = _dummy_frame()

    # Deterministic encoder mapping left vs right box x-coordinate to distinct orthogonal embeddings
    def fake_reid(img, boxes):
        out = []
        for b in boxes:
            cx = 0.5 * (b[0] + b[2])
            if cx < 80:
                out.append([1.0, 0.0, 0.0, 0.0])
            else:
                out.append([0.0, 1.0, 0.0, 0.0])
        return np.asarray(out, dtype=np.float32)

    t0 = tracker.update(
        [Detection((20, 20, 60, 80), 0.9, 0), Detection((100, 20, 140, 80), 0.9, 0)],
        0.0, frame, fake_reid,
    )
    assert len(t0) == 2
    assert tracker.metrics.feature_calls == 1
    assert tracker.metrics.features_extracted == 2
    id_left = next(tr.track_id for tr in t0 if tr.bbox[0] < 60)

    # Next frame: left object moves slightly right, encoder confirms identical appearance
    t1 = tracker.update([Detection((25, 20, 65, 80), 0.88, 0)], 0.2, frame, fake_reid)
    assert len(t1) == 1 and t1[0].track_id == id_left
    assert tracker.metrics.features_extracted == 3


def test_create_tracker_supports_all_native_baselines(tmp_path: Path):
    for kind in NATIVE_BASELINES:
        cfg_path = tmp_path / f"{kind}.json"
        write_json(cfg_path, {
            "run_profile": "baseline",
            "tracker_kind": kind,
            "tracker": {},
            "baseline_config": {"track_high_thresh": 0.50},
            "device": "cpu",
            "precision": "fp32",
        })
        cfg = load_config(cfg_path)
        tr = create_tracker(cfg)
        assert tr.__class__.__name__.startswith("Native")
    with pytest.raises(ValueError):
        create_native_baseline("unknown_tracker")


def test_causal_random_rate_scheduler_matches_target_rate_and_preserves_contract():
    # Ensure tracker_signature remains backward-compatible with historical contracts
    sig = tracker_signature(TrackerConfig())
    assert "random_crop_rate" not in sig and "random_seed" not in sig

    target_rate = 0.43
    tracker = AdaptiveTracker(
        TrackerConfig(association="heuristic", scheduler="random_rate", random_crop_rate=target_rate, random_seed=19),
    )
    frame = _dummy_frame()
    total_encoded = 0
    total_eligible = 0

    def encoder(img, boxes):
        nonlocal total_encoded
        total_encoded += len(boxes)
        rng = np.random.default_rng(len(boxes))
        return rng.normal(size=(len(boxes), 8)).astype(np.float32)

    for step in range(40):
        n_dets = (step % 7) + 2  # varies 2..8 per frame
        dets = [
            Detection((10 + i * 15, 20, 22 + i * 15, 60), 0.85, 0)
            for i in range(n_dets)
        ]
        tracker.update(dets, step * 0.2, frame, encoder)
        total_eligible += tracker.last_feature_candidates

    observed_rate = total_encoded / total_eligible
    assert abs(observed_rate - target_rate) < 0.02, f"observed={observed_rate:.4f} vs target={target_rate}"


def test_conditional_motion_wired_end_to_end_into_v2_tracker_and_scope_gate(tmp_path: Path):
    rng = np.random.default_rng(42)
    examples, targets = [], []
    for i in range(120):
        w = 30.0 if i % 2 == 0 else 90.0
        h = 60.0 if i % 2 == 0 else 120.0
        box = (100.0, 100.0, 100.0 + w, 100.0 + h)
        kf = MotionState(box)
        dt = 0.2 if i % 3 != 0 else 0.6
        kf.predict(dt)
        ex = motion_example(kf, [(0.0, box)], dt, last_observed=0.0, dt=dt, occlusion=0.2)
        noise = rng.normal(0.0, [0.12 * w, 0.12 * h])
        examples.append(ex)
        targets.append(ex.center + noise)

    fit_ex, fit_y = examples[:70], np.asarray(targets[:70])
    cal_ex, cal_y = examples[70:], np.asarray(targets[70:])
    base_model = fit_probability_motion(fit_ex, fit_y, regularization=0.05, max_iterations=60)
    cond_model, report = calibrate_conditional_motion(base_model, cal_ex, cal_y, coverage=0.90, min_stratum_samples=15)

    policy_sha = "a" * 64
    data_sha = "b" * 64
    contract = {"protocol": "drivesense-v2-core-v1", "dummy": True}

    base_path = tmp_path / "base_motion.json"
    base_model.save(
        base_path,
        contract=contract,
        data_sha256=data_sha,
        training_sequences=["train_seq_01"],
        split_policy_sha256=policy_sha,
    )
    base_sha = digest_file(base_path)["sha256"]

    cond_path = tmp_path / "cond_motion.json"
    cond_model.save(
        cond_path,
        base_checkpoint_sha256=base_sha,
        calibration_role="train",
        calibration_sequences=["train_seq_02"],
        split_policy_sha256=policy_sha,
        calibration_data_sha256=data_sha,
        target_coverage=0.90,
        min_stratum_samples=15,
        report=report,
    )

    cfg_path = tmp_path / "v2_cond.json"
    write_json(cfg_path, {
        "run_profile": "demo",
        "tracker_kind": "adaptive",
        "tracker": {"association": "heuristic", "scheduler": "uncertainty"},
        "v2": {
            "motion": "recovery",
            "motion_checkpoint": str(base_path),
            "conditional_motion_checkpoint": str(cond_path),
        },
        "device": "cpu",
        "precision": "fp32",
    })
    cfg = load_config(cfg_path)
    tracker = make_tracker(cfg, inputs=contract)
    assert isinstance(tracker.motion_model, ConditionalProbabilityMotion)

    # Disjoint development scope passes
    verify_scope(tracker, {"role": "development", "sequences": ["dev_seq_99"], "policy_sha256": policy_sha}, formal=False)
    # Overlapping calibration sequence MUST fail closed
    with pytest.raises(ValueError, match="violates the evaluation partition"):
        verify_scope(tracker, {"role": "development", "sequences": ["train_seq_02"], "policy_sha256": policy_sha}, formal=False)

    # Execute a live tracking step cleanly
    tracks = tracker.update([Detection((100, 100, 140, 180), 0.9, 0)], 0.0)
    assert len(tracks) == 1


def test_multipanel_demo_renderer_and_sequence_selector(tmp_path: Path):
    seq = "seq_demo_001"
    img_dir = tmp_path / "images" / seq
    img_dir.mkdir(parents=True)
    for idx in range(5):
        arr = np.full((180, 320, 3), 40 + idx * 15, dtype=np.uint8)
        Image.fromarray(arr).save(img_dir / f"{idx:06d}.jpg")

    panels = []
    for p_idx, label in enumerate(("ByteTrack", "BoT-SORT", "DriveSense-X")):
        tr_path = tmp_path / f"panel_{p_idx}.tracks.jsonl"
        with tr_path.open("w", encoding="utf-8") as fh:
            fh.write(json_line({"type": "tracks", "version": 1, "manifest": {}}) + "\n")
            for idx in range(5):
                fh.write(json_line({
                    "frame": {"sequence": seq, "index": idx, "name": f"{idx:06d}.jpg", "time_seconds": idx * 0.2},
                    "tracks": [
                        {"track_id": 1 if p_idx == 2 else (1 if idx < 3 else 2), "class_id": 0,
                         "bbox": [40 + idx * 8, 50, 75 + idx * 8, 130], "confidence": 0.9},
                    ],
                    "appearance_work": {"encoded_crops": p_idx, "eligible_crops": 4},
                    "track_ms": 4.2 + p_idx,
                }) + "\n")
        panels.append((label, tr_path))

    gif_out = tmp_path / "demo.gif"
    res = render_multipanel_demo(img_dir, panels, seq, output_gif=gif_out, panel_width=240, max_frames=5, fps=5.0)
    assert gif_out.is_file() and gif_out.stat().st_size > 1000
    assert res["frames_rendered"] == 5
    assert res["cumulative_unique_ids"]["DriveSense-X"] == 1
    assert res["cumulative_unique_ids"]["ByteTrack"] == 2

    # Sequence selector test
    b_mot = tmp_path / "base.mot.json"
    c_mot = tmp_path / "cand.mot.json"
    write_json(b_mot, {"per_sequence": {
        "s1": {"HUMAN": {"GT_Dets": 80, "HOTA": 0.30, "IDSW": 12}},
        "s2": {"HUMAN": {"GT_Dets": 10, "HOTA": 0.20, "IDSW": 5}},
        "s3": {"HUMAN": {"GT_Dets": 120, "HOTA": 0.40, "IDSW": 20}},
    }})
    write_json(c_mot, {"per_sequence": {
        "s1": {"HUMAN": {"GT_Dets": 80, "HOTA": 0.31, "IDSW": 11}},
        "s2": {"HUMAN": {"GT_Dets": 10, "HOTA": 0.50, "IDSW": 0}},
        "s3": {"HUMAN": {"GT_Dets": 120, "HOTA": 0.48, "IDSW": 8}},
    }})
    top = select_best_demo_sequences(b_mot, c_mot, min_human_gt=30, top_k=2)
    assert [row["sequence"] for row in top] == ["s3", "s1"]


def test_v3_suite_matrix_resolution_cli_and_final_seal_guard(tmp_path: Path):
    # Verify CLI accepts all stages cleanly
    parser = build_suite_parser()
    for st in ("check", "prep_yolo", "train_det", "cache_det", "baselines", "motion_cal", "paced", "kitti", "demo", "report", "all"):
        parsed = parser.parse_args(["--stage", st, "--output-dir", str(tmp_path)])
        assert parsed.stage == st

    # Verify final_sealed refuses without --allow-sealed-final
    args_final = parser.parse_args(["--stage", "final_sealed", "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="allow-sealed-final"):
        execute_suite(args_final)

    # Verify every case in build_v3_baselines_matrix resolves cleanly through real drivesense.experiments.resolve + load_config
    fake_enc = tmp_path / "fake_dinov2.pt"
    fake_enc.write_bytes(b"placeholder")
    base_cfg_path = tmp_path / "base.json"
    matrix_path = tmp_path / "matrix.json"
    write_json(base_cfg_path, build_base_mot_config(
        detector_weights=None, class_space="bdd", resolution=1280, device="cpu", precision="fp32",
    ))
    matrix = build_v3_baselines_matrix(encoder_checkpoint=fake_enc, matched_random_rate=0.42)
    write_json(matrix_path, matrix)
    resolved = resolve(matrix_path, base_cfg_path, None)
    assert len(resolved) == len(matrix["cases"])
    for item in resolved:
        cfg_file = tmp_path / f"case_{item['case']}.json"
        write_json(cfg_file, item["config"])
        loaded = load_config(cfg_file)
        assert loaded.tracker_kind in ("adaptive", *NATIVE_BASELINES)


def test_generate_paper_assets_with_mock_v3_outputs(tmp_path: Path):
    v3_dir = tmp_path / "v3_run"
    (v3_dir / "det_eval").mkdir(parents=True)
    (v3_dir / "baselines").mkdir(parents=True)
    (v3_dir / "motion_cal").mkdir(parents=True)
    (v3_dir / "paced").mkdir(parents=True)

    write_json(v3_dir / "det_eval/yolo11m_1280_det_ap.json", {
        "overall": {"AP50": 0.56, "mAP50_95": 0.34, "AP_small": 0.14},
        "per_class": {
            "pedestrian": {"all": {"AP50": 0.62}},
            "rider": {"all": {"AP50": 0.45}},
            "car": {"all": {"AP50": 0.78}},
        },
    })
    write_json(v3_dir / "baselines/v3_baselines_summary.json", {
        "arms": [
            {"arm": "iou_only", "label": "IoU-Only", "HUMAN_HOTA": 0.38, "HUMAN_AssA": 0.40, "HUMAN_IDF1": 0.44,
             "HUMAN_IDSW": 900, "VEHICLE_HOTA": 0.52, "cls_comb_det_av_HOTA": 0.49, "encoded_crops": 0},
            {"arm": "native_bytetrack", "label": "ByteTrack", "HUMAN_HOTA": 0.40, "HUMAN_AssA": 0.42, "HUMAN_IDF1": 0.47,
             "HUMAN_IDSW": 820, "VEHICLE_HOTA": 0.54, "cls_comb_det_av_HOTA": 0.51, "encoded_crops": 0},
            {"arm": "drivesense_uncertainty_selective", "label": "DS-X Uncert.", "HUMAN_HOTA": 0.43, "HUMAN_AssA": 0.47,
             "HUMAN_IDF1": 0.51, "HUMAN_IDSW": 640, "VEHICLE_HOTA": 0.55, "cls_comb_det_av_HOTA": 0.53, "encoded_crops": 28000},
            {"arm": "drivesense_random_matched", "label": "Equal-Rate Random", "HUMAN_HOTA": 0.405, "HUMAN_AssA": 0.43,
             "HUMAN_IDF1": 0.48, "HUMAN_IDSW": 780, "VEHICLE_HOTA": 0.54, "cls_comb_det_av_HOTA": 0.515, "encoded_crops": 28100},
            {"arm": "drivesense_full_dinov2", "label": "Full DINOv2", "HUMAN_HOTA": 0.432, "HUMAN_AssA": 0.472,
             "HUMAN_IDF1": 0.512, "HUMAN_IDSW": 635, "VEHICLE_HOTA": 0.551, "cls_comb_det_av_HOTA": 0.531, "encoded_crops": 72000},
        ],
    })
    write_json(v3_dir / "motion_cal/conditional_motion_dev_eval.json", {
        "overall": {"conditional_coverage": 0.905, "global_only_coverage": 0.88, "ellipse_area_ratio_vs_global": 1.08},
        "by_stratum": {
            "age0_scale0": {"conditional_coverage": 0.91, "global_only_coverage": 0.84},
            "age1_scale1": {"conditional_coverage": 0.90, "global_only_coverage": 0.89},
            "age2_scale0": {"conditional_coverage": 0.89, "global_only_coverage": 0.72},
        },
    })
    write_json(v3_dir / "paced/v3_paced_summary.json", {
        "runs": [
            {"method": "ByteTrack", "deadline_ms": 25.0, "timely_rate": 0.99, "p95_ms": 18.0},
            {"method": "ByteTrack", "deadline_ms": 50.0, "timely_rate": 1.00, "p95_ms": 18.2},
            {"method": "Full DINOv2", "deadline_ms": 25.0, "timely_rate": 0.52, "p95_ms": 42.0},
            {"method": "Full DINOv2", "deadline_ms": 50.0, "timely_rate": 0.94, "p95_ms": 44.0},
            {"method": "DS-X Uncert.", "deadline_ms": 25.0, "timely_rate": 0.95, "p95_ms": 23.1},
            {"method": "DS-X Uncert.", "deadline_ms": 50.0, "timely_rate": 0.99, "p95_ms": 24.5},
        ],
    })

    p0b = Path(__file__).resolve().parents[1] / "research_handoff/v2_1_phase0b_20261204"
    out = tmp_path / "paper_out"
    res = generate_all_assets(phase0b_dir=p0b if p0b.is_dir() else None, v3_run_dir=v3_dir, output_dir=out)
    for fig_key in ("fig1_detector_phase_transition", "fig2_pareto_frontier", "fig3_calibration_and_motion", "fig4_tight_deadline_realtime"):
        assert Path(res["figures"][fig_key]["paths"]["png"]).is_file()
        assert Path(res["figures"][fig_key]["paths"]["pdf"]).is_file()
    assert Path(res["tables"]["main_benchmark"]).is_file()
    assert Path(res["tables"]["calibration_ablation"]).is_file()
    assert res["figures"]["fig3_calibration_and_motion"]["has_v3_conditional_motion"] is True
    assert res["figures"]["fig4_tight_deadline_realtime"]["mode"] == "v3_tight_deadlines"


def test_launch_a6000_shell_script_uses_lf_and_valid_shebang():
    sh = Path(__file__).resolve().parents[1] / "scripts/v3_showcase/launch_a6000.sh"
    raw = sh.read_bytes()
    assert raw.startswith(b"#!/usr/bin/env bash\n")
    assert b"\r\n" not in raw


def test_check_gpu_safe_uses_watchdog_guard_and_blocks_foreign_process():
    # Idle A6000 -> available
    idle_snap = lambda idx: {
        "present": True, "index": idx, "total_mib": 49140, "free_mib": 49107,
        "utilization_pct": 0, "processes": [],
    }
    ok = _check_gpu_safe(0, min_free_mib=16000, allow_shared=False, snapshot_provider=idle_snap)
    assert ok["available"] is True and ok["reason"] == "GPU_READY"

    # Foreign VideoLLaMA2 process holding VRAM at 0% util -> MUST block
    foreign_snap = lambda idx: {
        "present": True, "index": idx, "total_mib": 49140, "free_mib": 32000,
        "utilization_pct": 0, "processes": [{"pid": 999999, "used_mib": 17000, "process_name": "python", "cmdline": "python videollama2_infer.py"}],
    }
    blocked = _check_gpu_safe(0, min_free_mib=16000, allow_shared=False, snapshot_provider=foreign_snap)
    assert blocked["available"] is False and "FOREIGN" in blocked["reason"]

    # Insufficient free memory -> MUST block
    low_mem_snap = lambda idx: {
        "present": True, "index": idx, "total_mib": 49140, "free_mib": 8000,
        "utilization_pct": 0, "processes": [],
    }
    low = _check_gpu_safe(0, min_free_mib=16000, allow_shared=False, snapshot_provider=low_mem_snap)
    assert low["available"] is False and "INSUFFICIENT" in low["reason"]


def test_check_stage_fails_closed_when_gpu_unavailable(tmp_path: Path, monkeypatch):
    bdd = tmp_path / "bdd100k"
    bdd.mkdir()
    pol = tmp_path / "policy.json"
    write_json(pol, {"train": ["a"], "development": ["b"], "final": ["c"]})
    out = tmp_path / "run_out"

    monkeypatch.setattr(
        "scripts.v3_showcase.run_a6000_suite._check_gpu_safe",
        lambda *a, **kw: {"available": False, "reason": "GPU_OCCUPIED_BY_FOREIGN_PROCESSES"},
    )
    args = build_suite_parser().parse_args([
        "--stage", "check", "--output-dir", str(out),
        "--bdd-root", str(bdd), "--split-policy", str(pol),
    ])
    with pytest.raises(RuntimeError, match="GPU preflight blocked"):
        execute_suite(args)
    assert (out / "env_and_assets.json").is_file()
    assert not (out / "receipts/check.receipt.json").exists()


def test_fit_probability_motion_handles_noisy_dataset_and_keeps_low_budget_fail_closed():
    rng = np.random.default_rng(19)
    examples, targets = [], []
    for i in range(1500):
        w = float(rng.uniform(18.0, 260.0))
        h = float(rng.uniform(28.0, 220.0))
        x = float(rng.uniform(0.0, 1280.0 - w))
        y = float(rng.uniform(0.0, 720.0 - h))
        box = (x, y, x + w, y + h)
        kf = MotionState(box)
        dt = float(rng.choice([0.2, 0.4, 0.8]))
        kf.predict(dt)
        occ = float(rng.choice([0.0, 1.0]))
        ex = motion_example(kf, [(0.0, box)], dt, last_observed=0.0, dt=dt, occlusion=occ)
        # Mix normal jitter + 5% heavy-tailed urban occlusion shifts
        scale_mult = 0.6 if (i % 20 == 0) else 0.14
        noise = rng.normal(0.0, [scale_mult * w, scale_mult * h])
        examples.append(ex)
        targets.append(ex.center + noise)
    targets_arr = np.asarray(targets, dtype=np.float64)

    # Low iteration limit must still fail closed rather than silently returning an unconverged fit
    with pytest.raises(ValueError, match="Motion fit failed"):
        fit_probability_motion(examples, targets_arr, regularization=0.01, max_iterations=1)

    # Production V3 budget (max_iterations=1500) converges cleanly with finite weights
    model = fit_probability_motion(examples, targets_arr, regularization=0.01, max_iterations=1500)
    assert np.all(np.isfinite(model.weights))
    pred = model.predict(examples[0])
    assert np.all(np.isfinite(pred.mean)) and np.all(np.isfinite(pred.covariance))


def test_write_paced_subset_policy_passes_verified_membership_without_final_leakage(tmp_path: Path):
    from drivesense.datasets.partitions import load_policy, verified_membership

    val_dir = tmp_path / "images/track/val"
    train_seqs = [f"train_{i:02d}" for i in range(5)]
    dev_seqs = [f"dev_{i:02d}" for i in range(10)]
    final_seqs = [f"fin_{i:02d}" for i in range(10)]
    for name in dev_seqs + final_seqs:
        (val_dir / name).mkdir(parents=True)

    orig_policy_path = tmp_path / "sequence-policy.json"
    write_json(orig_policy_path, {
        "version": 1,
        "train": train_seqs,
        "development": dev_seqs,
        "final": final_seqs,
    })
    orig_policy = load_policy(orig_policy_path)

    subset_policy_path = tmp_path / "paced/paced_dev_subset_policy.json"
    subset_seqs = _write_paced_subset_policy(orig_policy_path, subset_policy_path, num_sequences=4)
    assert subset_seqs == ["dev_00", "dev_01", "dev_02", "dev_03"]

    loaded = load_policy(subset_policy_path)
    assert sorted(loaded["development"]) == subset_seqs
    # Zero sealed final sequences may enter the paced development slice
    assert not (loaded["development"] & orig_policy["final"])
    # Must match the full installed images/track/val directory cleanly
    assert verified_membership(val_dir, loaded, "val") == frozenset(dev_seqs + final_seqs)


