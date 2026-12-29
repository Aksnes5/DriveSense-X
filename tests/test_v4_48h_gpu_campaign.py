"""Comprehensive local CPU verification for the DriveSense-X V4 48-Hour A6000 Campaign.

Verifies every component that runs on the RTX A6000 without needing a local GPU:
  1. Exact server asset auto-discovery (data/raw/bdd100k, sequence-policy.json, v3_showcase, DINOv2).
  2. Leak-free BDD100K 100k crop indexing, final-split exclusion & fast .npy crop cache materialization.
  3. Ensemble-mixture Temperature Scaling, Aleatoric/Epistemic MI, OOD AUROC & Split Conformal math.
  4. Leak-free BDD100K MOT multi-agent trajectory window extraction & Linear CV baseline metrics.
  5. End-to-end V4 report synthesis: 4 PNG+PDF figures, 4 booktabs LaTeX tables & SHA-256 handoff.
  6. Linux LF line-ending check on launch_v4_48h.sh & CLI parser completeness.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from drivesense.datasets.common import digest_file, write_json
from scripts.v4_core_gpu_campaign.generate_v4_campaign_report import generate_v4_campaign_assets
from scripts.v4_core_gpu_campaign.run_v4_48h_campaign import (
    ALL_V4_STAGES,
    build_parser,
    discover_v4_assets,
)
from scripts.v4_core_gpu_campaign.train_bdd_ood_ensemble import (
    evaluate_ensemble_predictions,
    index_bdd_crops_leak_free,
    materialize_crop_cache,
)
from scripts.v4_core_gpu_campaign.train_bdd_social_transformer import (
    evaluate_linear_cv_baseline,
    extract_bdd_mot_trajectory_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dummy_split_policy(path: Path) -> Path:
    write_json(
        path,
        {
            "version": 1,
            "train": ["seq_train_001"],
            "development": ["seq_dev_001"],
            "final": ["seq_final_sealed_001"],
        },
    )
    return path


def test_v4_server_asset_autodiscovery_matches_a6000_layout(tmp_path: Path) -> None:
    srv = tmp_path / "drivesense"
    (srv / "data/raw/bdd100k/images/track/val").mkdir(parents=True)
    pol = _make_dummy_split_policy(srv / "data/prepared/sequence-policy.json")
    v3 = srv / "runs/v3_showcase_20261225"
    (v3 / "yolo_bdd_10cls").mkdir(parents=True)
    (v3 / "yolo_bdd_10cls/data.yaml").write_text("path: .\n", encoding="utf-8")
    (v3 / "det_yolo11m_1280/weights").mkdir(parents=True)
    (v3 / "det_yolo11m_1280/weights/best.pt").write_bytes(b"pt")
    (srv / "weights").mkdir(parents=True)
    (srv / "weights/yolo11n.pt").write_bytes(b"pt")
    (srv / "runs/appearance-dinov2-proj").mkdir(parents=True)
    (srv / "runs/appearance-dinov2-proj/last.pt").write_bytes(b"pt")

    out_dir = srv / "runs/v4_48h_test"
    args = build_parser().parse_args([
        "--assets-root", str(srv),
        "--output-dir", str(out_dir),
        "--device", "cuda:0",
    ])
    assets = discover_v4_assets(args)
    assert Path(assets["bdd_root"]) == (srv / "data/raw/bdd100k").resolve()
    assert Path(assets["split_policy"]) == pol.resolve()
    assert Path(assets["v3_run_dir"]) == v3.resolve()
    assert Path(assets["yolo_data_yaml"]) == (v3 / "yolo_bdd_10cls/data.yaml").resolve()
    assert Path(assets["yolo11n"]) == (srv / "weights/yolo11n.pt").resolve()
    assert Path(assets["yolo11m_v3"]) == (v3 / "det_yolo11m_1280/weights/best.pt").resolve()
    assert Path(assets["dinov2_checkpoint"]) == (srv / "runs/appearance-dinov2-proj/last.pt").resolve()


def test_v4_ood_crop_indexing_leak_free_and_calibration_math(tmp_path: Path) -> None:
    bdd = tmp_path / "bdd100k"
    img_dir = bdd / "images/100k/val"
    lbl_dir = bdd / "labels/det_20"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    pol = _make_dummy_split_policy(tmp_path / "sequence-policy.json")

    # Create 3 images: 1 clear daytime dev, 1 rainy night dev, 1 sealed FINAL (must be excluded!)
    for fname, color in (
        ("seq_dev_001.jpg", (40, 120, 200)),
        ("seq_dev_rain.jpg", (20, 30, 50)),
        ("seq_final_sealed_001.jpg", (255, 0, 0)),
    ):
        Image.new("RGB", (320, 240), color=color).save(img_dir / fname)

    det_val = [
        {
            "name": "seq_dev_001.jpg",
            "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [
                {"category": "car", "box2d": {"x1": 10, "y1": 20, "x2": 110, "y2": 100}},
                {"category": "rider", "box2d": {"x1": 130, "y1": 30, "x2": 190, "y2": 140}},
            ],
        },
        {
            "name": "seq_dev_rain.jpg",
            "attributes": {"weather": "rainy", "timeofday": "night"},
            "labels": [
                {"category": "pedestrian", "box2d": {"x1": 20, "y1": 40, "x2": 70, "y2": 150}},
                {"category": "bicycle", "box2d": {"x1": 90, "y1": 50, "x2": 150, "y2": 140}},
            ],
        },
        {
            "name": "seq_final_sealed_001.jpg",
            "attributes": {"weather": "clear", "timeofday": "daytime"},
            "labels": [
                {"category": "car", "box2d": {"x1": 10, "y1": 10, "x2": 100, "y2": 100}},
            ],
        },
    ]
    write_json(lbl_dir / "det_val.json", det_val)

    idx = index_bdd_crops_leak_free(bdd_root=bdd, split_policy=pol, split="val", min_box_px=16, seed=19)
    assert idx["final_stems_excluded"] == 1
    assert len(idx["id_records"]) == 2
    assert len(idx["ood_records"]) == 2
    assert {r["domain"] for r in idx["id_records"]} == {"clear_daytime", "adverse_weather_night"}
    assert all(r["stem"] != "seq_final_sealed_001" for r in idx["id_records"] + idx["ood_records"])

    # Materialize & reuse .npy crop cache
    npy_p = tmp_path / "crops_u8.npy"
    arr1 = materialize_crop_cache(idx["id_records"], cache_npy_path=npy_p, crop_size=64, num_workers=2)
    arr2 = materialize_crop_cache(idx["id_records"], cache_npy_path=npy_p, crop_size=64, num_workers=2)
    assert arr1.shape == (2, 64, 64, 3) and arr1.dtype == np.uint8
    np.testing.assert_array_equal(arr1, arr2)

    # Verify ensemble calibration, Epistemic MI OOD separation & Split Conformal coverage
    rng = np.random.default_rng(19)
    M, N_cal, N_test, N_ood, C = 5, 300, 400, 200, 6
    cal_y = rng.integers(0, C, size=N_cal)
    test_y = rng.integers(0, C, size=N_test)
    # Overconfident single-member & ensemble ID logits (temperature > 1 needed)
    cal_z = rng.normal(0.0, 0.8, size=(M, N_cal, C))
    test_z = rng.normal(0.0, 0.8, size=(M, N_test, C))
    for i, y in enumerate(cal_y):
        cal_z[:, i, y] += 5.5
    for i, y in enumerate(test_y):
        test_z[:, i, y] += 5.5
    # Unseen OOD logits: different ensemble members strongly disagree on different classes -> high Epistemic MI!
    ood_z = rng.normal(0.0, 0.5, size=(M, N_ood, C))
    for m in range(M):
        ood_z[m, :, (m % C)] += 4.5

    doms = ["clear_daytime" if i < N_test // 2 else "adverse_weather_night" for i in range(N_test)]
    ev = evaluate_ensemble_predictions(
        cal_logits_m=cal_z, cal_labels=cal_y,
        test_id_logits_m=test_z, test_id_labels=test_y,
        test_id_domains=doms, ood_logits_m=ood_z, alpha=0.10,
    )
    assert ev["ood_detection"]["ensemble_epistemic_mi"]["auroc"] > 0.95
    assert ev["split_conformal"]["overall_id"]["empirical_coverage"] >= 0.85


def test_v4_social_trajectory_extraction_leak_free_and_cv_baseline(tmp_path: Path) -> None:
    bdd = tmp_path / "bdd100k"
    tr_dir = bdd / "labels/box_track_20/val"
    tr_dir.mkdir(parents=True)
    pol = _make_dummy_split_policy(tmp_path / "sequence-policy.json")

    def _build_seq_json(seq_name: str, n_frames: int = 24) -> list[dict]:
        rows = []
        for f in range(n_frames):
            rows.append({
                "name": f"{seq_name}-{f:04d}.jpg",
                "labels": [
                    {
                        "id": "101",
                        "category": "car",
                        "box2d": {"x1": 100 + 8 * f, "y1": 300, "x2": 180 + 8 * f, "y2": 360},
                    },
                    {
                        "id": "202",
                        "category": "pedestrian",
                        "box2d": {"x1": 400 - 3 * f, "y1": 310, "x2": 430 - 3 * f, "y2": 385},
                    },
                ],
            })
        return rows

    write_json(tr_dir / "seq_dev_001.json", _build_seq_json("seq_dev_001"))
    write_json(tr_dir / "seq_final_sealed_001.json", _build_seq_json("seq_final_sealed_001"))

    # Refuses final role explicitly
    with pytest.raises(ValueError, match="final"):
        extract_bdd_mot_trajectory_windows(bdd_root=bdd, split_policy=pol, split="val", role="final")

    win = extract_bdd_mot_trajectory_windows(bdd_root=bdd, split_policy=pol, split="val", role="development", stride=1)
    assert int(win["num_sequences"][0]) == 1
    assert win["hist"].shape[1:] == (8, 7)
    assert win["fut"].shape[1:] == (10, 2)
    assert win["nbr"].shape[1:] == (8, 7)
    assert np.all(win["nbr_mask"][:, 0])  # Each agent sees the other neighbor

    # Constant-velocity agents -> Linear CV ADE should be near 0 px!
    cv = evaluate_linear_cv_baseline(win["hist"], win["fut"], win["is_vru"])
    assert cv["ade_px"] < 0.05
    assert cv["fde_px"] < 0.05
    assert cv["vru_ade_px"] is not None and cv["veh_ade_px"] is not None


def test_v4_report_figures_latex_and_compact_handoff(tmp_path: Path) -> None:
    v3_dir = tmp_path / "v3"
    v4_dir = tmp_path / "v4"
    write_json(v3_dir / "det_eval/yolo11m_1280_det_ap.json", {"overall": {"AP": 0.34, "AP50": 0.56}, "per_class": {"pedestrian": {"AP50": 0.54}, "car": {"AP50": 0.74}}})
    write_json(v3_dir / "baselines/v3_baselines_summary.json", {"arms": [
        {"arm": "native_bytetrack", "HUMAN_HOTA": 0.31},
        {"arm": "drivesense_uncertainty_selective", "HUMAN_HOTA": 0.34},
        {"arm": "drivesense_full_dinov2", "HUMAN_HOTA": 0.345},
    ]})
    write_json(v4_dir / "det_eval/yolo11l_1280_det_ap.json", {"overall": {"AP": 0.37, "AP50": 0.60}, "per_class": {"pedestrian": {"AP50": 0.58}, "car": {"AP50": 0.77}}})
    write_json(v4_dir / "det_eval/rtdetr_l_960_det_ap.json", {"overall": {"AP": 0.36, "AP50": 0.59}, "per_class": {"pedestrian": {"AP50": 0.57}, "car": {"AP50": 0.76}}})
    write_json(v4_dir / "mot_yolo11l_1280/v4_mot_summary.json", {"arms": [
        {"arm": "native_bytetrack", "HUMAN_HOTA": 0.34},
        {"arm": "drivesense_uncertainty_selective", "HUMAN_HOTA": 0.375},
        {"arm": "drivesense_full_dinov2", "HUMAN_HOTA": 0.38},
    ]})
    write_json(v4_dir / "ood_ensemble/ensemble_ood_summary.json", {
        "domains": {
            "overall_id": {"single_raw": {"accuracy": 0.86, "ece": 0.085}, "single_temp_scaled": {"accuracy": 0.86, "ece": 0.032}, "deep_ensemble_temp_scaled": {"accuracy": 0.895, "ece": 0.018}},
            "clear_daytime": {"single_raw": {"accuracy": 0.88, "ece": 0.075}, "single_temp_scaled": {"accuracy": 0.88, "ece": 0.025}, "deep_ensemble_temp_scaled": {"accuracy": 0.91, "ece": 0.015, "mean_aleatoric": 0.32, "mean_epistemic_mi": 0.05}},
            "adverse_weather_night": {"single_raw": {"accuracy": 0.82, "ece": 0.11}, "single_temp_scaled": {"accuracy": 0.82, "ece": 0.045}, "deep_ensemble_temp_scaled": {"accuracy": 0.865, "ece": 0.024, "mean_aleatoric": 0.45, "mean_epistemic_mi": 0.12}},
        },
        "ood_detection": {
            "ood_mean_aleatoric": 0.40, "ood_mean_epistemic_mi": 0.58,
            "single_msp": {"auroc": 0.72}, "single_energy": {"auroc": 0.76},
            "ensemble_entropy": {"auroc": 0.86}, "ensemble_epistemic_mi": {"auroc": 0.91},
        },
        "split_conformal": {
            "overall_id": {"empirical_coverage": 0.912, "avg_set_size": 1.18},
            "clear_daytime": {"empirical_coverage": 0.925, "avg_set_size": 1.12},
            "adverse_weather_night": {"empirical_coverage": 0.901, "avg_set_size": 1.29},
        },
        "summary": {"best_ood_auroc": 0.91},
    })
    write_json(v4_dir / "social_traj/social_traj_summary.json", {
        "models": {
            "linear_cv": {"ade_px_mean": 28.4, "ade_px_std": 0.0, "fde_px_mean": 61.2, "fde_px_std": 0.0, "gaussian_nll_mean": -1.2, "coverage_90pct_mean": 0.76, "vru_ade_px_mean": 19.2, "veh_ade_px_mean": 30.1},
            "lstm_encdec": {"ade_px_mean": 18.5, "ade_px_std": 0.3, "fde_px_mean": 39.4, "fde_px_std": 0.6, "gaussian_nll_mean": -2.4, "coverage_90pct_mean": 0.88, "vru_ade_px_mean": 13.8, "veh_ade_px_mean": 19.6},
            "nonsocial_transformer": {"ade_px_mean": 16.9, "ade_px_std": 0.2, "fde_px_mean": 36.1, "fde_px_std": 0.5, "gaussian_nll_mean": -2.7, "coverage_90pct_mean": 0.89, "vru_ade_px_mean": 12.6, "veh_ade_px_mean": 17.9},
            "social_attention_transformer": {"ade_px_mean": 14.8, "ade_px_std": 0.2, "fde_px_mean": 31.5, "fde_px_std": 0.4, "gaussian_nll_mean": -3.1, "coverage_90pct_mean": 0.91, "vru_ade_px_mean": 10.9, "veh_ade_px_mean": 15.7},
        },
    })
    write_json(v4_dir / "edge_profile/v4_edge_profile_summary.json", {
        "hardware_name": "NVIDIA RTX A6000",
        "detectors": {
            "yolo11m_1280": {"size_mb": 40.5, "precisions": {"fp16": {"p50_ms": 11.2, "p95_ms": 12.6, "fps": 89.3, "peak_vram_mb": 1420}}},
            "yolo11l_1280": {"size_mb": 51.2, "precisions": {"fp16": {"p50_ms": 15.4, "p95_ms": 17.1, "fps": 64.9, "peak_vram_mb": 1780}}},
            "rtdetr_l_960": {"size_mb": 66.0, "precisions": {"amp": {"p50_ms": 14.1, "p95_ms": 15.9, "fps": 70.9, "peak_vram_mb": 1950}}},
        },
        "onnx_profiles": {
            "ood_resnet_se": {"batches": [{"batch_size": 1, "items_per_sec": 420.0}, {"batch_size": 8, "items_per_sec": 2400.0}, {"batch_size": 16, "items_per_sec": 3900.0}]},
        },
    })

    res = generate_v4_campaign_assets(v4_dir=v4_dir, v3_dir=v3_dir)
    assert len(res["figures_generated"]) == 4
    assert len(res["tables_generated"]) == 4
    handoff = Path(res["compact_handoff"])
    manifest = json.loads((handoff / "HANDOFF_SHA256_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["files_count"] >= 16
    for entry in manifest["files"]:
        fp = handoff / entry["file"]
        assert fp.is_file()
        assert digest_file(fp)["sha256"] == entry["sha256"]


def test_v4_launcher_unix_lf_and_cli_stages() -> None:
    sh_path = REPO_ROOT / "scripts/v4_core_gpu_campaign/launch_v4_48h.sh"
    raw = sh_path.read_bytes()
    assert b"\r\n" not in raw, "launch_v4_48h.sh MUST use pure Unix LF line endings for Ubuntu bash!"
    assert raw.startswith(b"#!/usr/bin/env bash\n")

    parser = build_parser()
    for stage in (*ALL_V4_STAGES, "all"):
        ns = parser.parse_args(["--stage", stage, "--output-dir", "/tmp/v4_out"])
        assert ns.stage == stage
    # Internal RT-DETR non-deterministic fallback flags parse cleanly
    ns_fb = parser.parse_args([
        "--internal-rtdetr-nondet", "--internal-resume", "--output-dir", "/tmp/rtd",
    ])
    assert ns_fb.internal_rtdetr_nondet is True and ns_fb.internal_resume is True


def test_v4_extract_det_ap_against_real_a6000_det_eval_v2_json() -> None:
    """Verify _extract_det_ap parses the exact real Phase 0B det_eval v2 nested JSON schema."""
    from scripts.v4_core_gpu_campaign.generate_v4_campaign_report import _extract_det_ap

    real_p = REPO_ROOT / "research_handoff/v2_1_phase0b_20261204/audits/e07_bdd_det_ap.json"
    assert real_p.is_file()
    raw = json.loads(real_p.read_text(encoding="utf-8"))
    parsed = _extract_det_ap(raw)
    assert parsed["mAP50"] == pytest.approx(raw["overall"]["AP50"], abs=1e-9)
    assert parsed["mAP50_95"] == pytest.approx(raw["overall"]["mAP50_95"], abs=1e-9)
    assert parsed["ped_AP50"] == pytest.approx(raw["per_class"]["pedestrian"]["all"]["AP50"], abs=1e-9)
    assert parsed["car_AP50"] == pytest.approx(raw["per_class"]["car"]["all"]["AP50"], abs=1e-9)
    assert parsed["mAP50_95"] > 0.05 and parsed["ped_AP50"] > 0.10 and parsed["car_AP50"] > 0.10


def test_v4_memmap_dataset_picklable_and_scrambled_mot_frames_sorted(tmp_path: Path) -> None:
    """Verify MemmapCropDataset pickles cleanly (spawn/fork safe) and MOT frames sort by frameIndex."""
    import pickle
    from scripts.v4_core_gpu_campaign.train_bdd_ood_ensemble import MemmapCropDataset

    npy_p = tmp_path / "dummy.npy"
    np.save(npy_p, np.zeros((4, 32, 32, 3), dtype=np.uint8))
    ds = MemmapCropDataset(npy_p, 0, 4, np.array([0, 1, 2, 3]), 32, True)
    ds2 = pickle.loads(pickle.dumps(ds))
    assert len(ds2) == 4 and ds2._mmap is None

    # Scrambled frameIndex JSON must still yield exact chronological constant-velocity trajectories!
    bdd = tmp_path / "bdd100k"
    tr_dir = bdd / "labels/box_track_20/val"
    tr_dir.mkdir(parents=True)
    pol = _make_dummy_split_policy(tmp_path / "sequence-policy.json")
    rows = []
    for f in range(22):
        rows.append({
            "name": f"seq_dev_001-{f:04d}.jpg",
            "frameIndex": f,
            "labels": [{"id": "1", "category": "car", "box2d": {"x1": 100 + 5 * f, "y1": 200, "x2": 160 + 5 * f, "y2": 250}}],
        })
    # Deliberately reverse frame order in JSON!
    write_json(tr_dir / "seq_dev_001.json", list(reversed(rows)))
    win = extract_bdd_mot_trajectory_windows(bdd_root=bdd, split_policy=pol, split="val", role="development", stride=1)
    cv = evaluate_linear_cv_baseline(win["hist"], win["fut"], win["is_vru"])
    assert cv["ade_px"] < 0.05 and cv["fde_px"] < 0.05


def test_v4_orchestrator_fault_isolation_and_receipt_resume(tmp_path: Path, monkeypatch) -> None:
    """Verify stage fault isolation, heartbeat updates, and receipt auto-skip on restart."""
    import scripts.v4_core_gpu_campaign.run_v4_48h_campaign as v4mod

    out_dir = tmp_path / "v4_out"
    # Pre-seed S0..S6 receipts as completed, let S7 run live on mock outputs -> must complete cleanly
    artifact = out_dir / "mock.json"
    write_json(artifact, {})
    path = str(artifact)
    payloads = [
        {}, {"best_weights": path}, {"best_weights": path},
        {"yolo11l_1280": {"det_ap_json": path, "mot_cache": path, "mot_cache_pin": path}},
        {"summary_path": path}, {"summary_path": path},
        {"mot_summaries": {"yolo11l_1280": path}, "edge_profile": path},
    ]
    for st, payload in zip(ALL_V4_STAGES[:-1], payloads, strict=True):
        v4mod._write_receipt(out_dir, st, "COMPLETED", payload)
    write_json(out_dir / "ood_ensemble/ensemble_ood_summary.json", {
        "domains": {
            "overall_id": {"single_raw": {"accuracy": 0.85, "ece": 0.08}, "single_temp_scaled": {"accuracy": 0.85, "ece": 0.03}, "deep_ensemble_temp_scaled": {"accuracy": 0.89, "ece": 0.02}},
            "clear_daytime": {"single_raw": {"accuracy": 0.87, "ece": 0.07}, "single_temp_scaled": {"accuracy": 0.87, "ece": 0.025}, "deep_ensemble_temp_scaled": {"accuracy": 0.90, "ece": 0.015, "mean_aleatoric": 0.30, "mean_epistemic_mi": 0.05}},
            "adverse_weather_night": {"single_raw": {"accuracy": 0.81, "ece": 0.10}, "single_temp_scaled": {"accuracy": 0.81, "ece": 0.04}, "deep_ensemble_temp_scaled": {"accuracy": 0.86, "ece": 0.025, "mean_aleatoric": 0.44, "mean_epistemic_mi": 0.11}},
        },
        "ood_detection": {"ood_mean_aleatoric": 0.38, "ood_mean_epistemic_mi": 0.55, "single_msp": {"auroc": 0.71}, "single_energy": {"auroc": 0.75}, "ensemble_entropy": {"auroc": 0.85}, "ensemble_epistemic_mi": {"auroc": 0.90}},
        "split_conformal": {"overall_id": {"empirical_coverage": 0.91, "avg_set_size": 1.15}, "clear_daytime": {"empirical_coverage": 0.92, "avg_set_size": 1.10}, "adverse_weather_night": {"empirical_coverage": 0.90, "avg_set_size": 1.25}},
        "summary": {"best_ood_auroc": 0.90},
    })

    args = build_parser().parse_args(["--stage", "all", "--output-dir", str(out_dir), "--device", "cpu"])
    res1 = v4mod.execute_v4_campaign(args)
    assert res1["stages"]["S0_preflight"] == "SKIPPED_DONE"
    assert (out_dir / "receipts/S7_report_and_handoff.receipt.json").is_file()
    assert (out_dir / "v4_compact_handoff/HANDOFF_SHA256_MANIFEST.json").is_file()
    hb = json.loads((out_dir / "campaign_heartbeat.json").read_text(encoding="utf-8"))
    assert hb["current_stage"] == "ALL_DONE" and len(hb["completed_stages"]) == len(ALL_V4_STAGES)

    # Re-run identical command -> S7 must now auto-skip!
    res2 = v4mod.execute_v4_campaign(args)
    assert res2["stages"]["S7_report_and_handoff"] == "SKIPPED_DONE"


def test_skip_failure_and_stale_receipts(tmp_path, monkeypatch):
    import scripts.v4_core_gpu_campaign.run_v4_48h_campaign as campaign

    monkeypatch.setattr(campaign, "_release_gpu_memory", lambda: None)
    stage = ALL_V4_STAGES[2]
    argv = ["--stage", stage, "--output-dir", str(tmp_path)]
    assert campaign.main(argv + ["--skip-rtdetr"]) == 0
    assert not campaign._is_done(tmp_path, stage)
    assert campaign.main(argv) == 1
    assert not campaign._is_done(tmp_path, stage)
    assert json.loads((tmp_path / "campaign_heartbeat.json").read_text())["current_stage"] == "FAILED"
    assert json.loads((tmp_path / "v4_campaign_status.json").read_text())["status"] == "FAILED"
    for st in (ALL_V4_STAGES[3], ALL_V4_STAGES[6]):
        campaign._write_receipt(tmp_path, st, "COMPLETED", {})
        assert not campaign._is_done(tmp_path, st)


def test_exact_conformal_rank_and_group_separation():
    from scripts.v4_core_gpu_campaign.train_bdd_ood_ensemble import compute_split_conformal, partition_validation

    records = [{"stem": str(i)} for i in range(12) for _ in range(3)]
    parts = partition_validation(records)
    assert len(parts) == 4 and all(len(p) == 9 for p in parts)
    assert sum(len({r["stem"] for r in part}) for part in parts) == 12
    assert parts == partition_validation(records[::-1])
    scores = np.arange(1, 21) / 100
    probs = np.column_stack([1 - scores, scores])
    labels = np.zeros(20, dtype=int)
    assert compute_split_conformal(probs, labels, probs, labels)["q_hat"] == .19
    assert compute_split_conformal(probs[:2], labels[:2], probs, labels)["q_hat"] == 1
    with pytest.raises(ValueError):
        compute_split_conformal(probs, labels, probs, labels, alpha=1)


def test_same_shape_cache_reordering_and_changed_policy(tmp_path):
    from scripts.v4_core_gpu_campaign.resume_guard import guard_run

    records = []
    for i in (20, 230):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 32), (i, i, i)).save(path)
        records.append({"image": str(path), "xyxy": [0, 0, 32, 32], "label": i})
    cache = tmp_path / "test.npy"
    original = materialize_crop_cache(records, cache_npy_path=cache)
    reordered = materialize_crop_cache(records[::-1], cache_npy_path=cache)
    np.testing.assert_array_equal(original[::-1], reordered)
    policy = tmp_path / "policy.json"
    write_json(policy, {"final": ["a"]})
    guard_run(tmp_path, [19], [policy])
    guard_run(tmp_path, [19], [policy])
    write_json(policy, {"final": ["b"]})
    with pytest.raises(ValueError, match="fresh output"):
        guard_run(tmp_path, [19], [policy])


def test_readme_against_sealed_mot_evidence():
    root = REPO_ROOT / "research_handoff/v2_1_phase0b_20261204"
    arms = {a["arm"]: a for a in json.loads((root / "exports/ARMS_28.json").read_text())}
    rows = [line for line in (REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
            if line.startswith("| `e0")]
    assert len(rows) >= 8
    for line in rows:
        name, *fields = [c.strip() for c in line.split("|")[1:-1]]
        arm = name.strip("`")
        a = arms[arm]
        rt = json.loads((root / "metrics/arms" / arm / f"{arm}.tracks.runtime.json").read_text())
        p95 = rt["per_frame_excluding_acquisition_latency"]["p95_ms"]
        assert fields[:5] == [f"{a[k]:.4f}" for k in ("HUMAN_HOTA", "VEHICLE_HOTA", "cls_comb_det_av_HOTA")] + [
            f"{a['encoded_crops']:,}", f"{p95:.1f}"]


def test_stage_failure_isolation_and_reporting(tmp_path, monkeypatch):
    import scripts.v4_core_gpu_campaign.run_v4_48h_campaign as campaign

    campaign._write_receipt(tmp_path, ALL_V4_STAGES[0], "COMPLETED", {})
    monkeypatch.setattr(campaign, "_release_gpu_memory", lambda: None)
    monkeypatch.setattr(campaign, "_wait_for_gpu", lambda *a, **kw: None)

    def run(cmd, **kwargs):
        if "train_bdd_social_transformer.py" in cmd[1]:
            write_json(tmp_path / "social_traj/social_traj_summary.json", {"summary": {"ok": True}})
            return 0, ""
        return 1, "simulated failure"

    monkeypatch.setattr(campaign, "_run_cmd", run)
    args = build_parser().parse_args(["--output-dir", str(tmp_path), "--skip-yolo11l", "--skip-rtdetr"])
    result = campaign.execute_v4_campaign(args)
    assert result["status"] == "FAILED"
    assert ALL_V4_STAGES[4] in result["errors"]
    assert result["stages"][ALL_V4_STAGES[5]]["ok"]
    assert ALL_V4_STAGES[7] in result["errors"]
    assert not (tmp_path / "v4_compact_handoff").exists()


def test_recovery_sweep_keeps_baseline_and_valid_configs(tmp_path):
    from drivesense.tracking import TrackerConfig
    from scripts.v4_core_gpu_campaign.run_v4_48h_campaign import _recovery_controls, build_v3_baselines_matrix

    enc = tmp_path / "encoder.pt"
    enc.touch()
    cases = build_v3_baselines_matrix(encoder_checkpoint=enc)["cases"]
    controls = _recovery_controls(cases)
    assert len(controls) == 5
    assert cases["iou_only"]["overrides"]["tracker"]["association"] == "iou"
    configs = [TrackerConfig(**r["overrides"]["tracker"]) for r in controls.values()]
    assert {c.recovery_iou for c in configs} == {.35, .45, .55}
    assert all(c.association == "heuristic" for c in configs)


def test_missing_telemetry_does_not_imply_full_evaluation(tmp_path):
    from drivesense.analytics.bdd_real_evidence_pipeline import _enrich_arm_with_runtime

    assert _enrich_arm_with_runtime({"arm": "a"}, tmp_path)["frames_evaluated"] is None
    write_json(tmp_path / "metrics/arms/a/a.tracks.runtime.json", {"frame_counts": {"processed": 0}})
    assert _enrich_arm_with_runtime({"arm": "a"}, tmp_path)["frames_evaluated"] == 0

