"""Deep integration & mathematical-invariant tests for the DriveSense-X Core 5-Pillar Stack."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from drivesense.analytics import (
    benchmark_edge_quantization_and_roofline,
    compute_pareto_frontier,
    compute_prior_shift_curve,
    run_bdd_real_evidence_audit,
    run_tensor_compiler_fusion_benchmark,
    verify_conv_bn_relu_algebraic_fusion,
)
from drivesense.cooperation import (
    Box3D,
    essential_demazure_residual,
    oriented_box_3d_iou,
    oriented_box_bev_iou,
    run_epipolar_vo_benchmark,
    run_lidar_3d_detection_benchmark,
    run_lidar_camera_extrinsic_benchmark,
    run_ndt_3d_registration_benchmark,
    verify_ndt_se3_gradient,
    verify_se3_projection_jacobian,
)
from drivesense.cooperation.lidar_camera_extrinsic_calib import so3_exp
from drivesense.simulation import (
    CorridorIntegrationConfig,
    benchmark_ad_corridor_integration,
    run_ad_corridor_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bdd100k_real_evidence_audit_and_corridor_propagation():
    """Verify direct parsing of all 28 real RTX A6000 BDD100K arms, 6/6 G2 rescue, and Edie flow bridge."""
    res = run_bdd_real_evidence_audit(REPO_ROOT)
    assert res["arms_count"] == 28
    assert len(res["arms_28"]) == 28
    assert len(res["g2_prior_shift_pairs"]) == 6
    assert res["key_findings"]["g2_pairs_passed"] == "6/6"
    assert res["key_findings"]["max_calibration_hota_gain"] >= 0.05
    assert res["key_findings"]["selective_ambiguity_crop_reduction_pct"] > 50.0
    assert res["key_findings"]["full_heuristic_p95_ms"] > 33.3
    assert res["key_findings"]["selective_ambiguity_p95_ms"] < 33.3

    # Every G2 pair must show strictly positive HUMAN & VEHICLE HOTA gain
    for pair in res["g2_prior_shift_pairs"]:
        assert pair["g2_passed"] is True
        assert pair["delta_human_hota"] > 0.01
        assert pair["delta_vehicle_hota"] > 0.005

    # Pareto frontier non-dominance check
    frontier = res["pareto_frontier_appearance_only"]
    assert len(frontier) >= 2
    for a, b in zip(frontier, frontier[1:]):
        assert b["encoded_crops"] > a["encoded_crops"]
        assert b["HUMAN_HOTA"] > a["HUMAN_HOTA"]

    # Real BDD100K recall -> Edie traffic flow propagation
    prop = res["corridor_flow_propagation"]
    assert prop["gt_edie_identity_residual"] < 1e-4
    assert prop["low_conf_density_error_reduction_pp"] > 15.0
    sc = prop["recall_bias_propagation"]
    assert abs(sc["upgraded_detector_target_85pct"]["density_rel_error_pct"]) < abs(
        sc["low_conf_cascade_overall"]["density_rel_error_pct"]
    )
    assert prop["latency_braking_margin_50kmh"]["saved_stopping_margin_selective_vs_full_cm"] > 10.0


def test_analytical_prior_shift_curve_exact_recovery():
    """Verify z_corr = z_w - log(pos_weight) recovers exact true posteriors across arbitrary weights."""
    for w in (0.04, 0.068, 0.15, 0.5, 1.0):
        res = compute_prior_shift_curve(pos_weight=w, match_threshold=0.50)
        assert abs(res["logit_correction_delta"] - (-math.log(w))) < 1e-5
        for pt in res["curve"]:
            assert abs(pt["prior_corrected_prob"] - pt["true_posterior"]) < 1e-4
            if w < 1.0:
                assert pt["raw_weighted_prob"] < pt["true_posterior"]


def test_five_layer_ad_corridor_integration_end_to_end():
    """Verify full 5-layer coupling beats Ego-Only on V2I recovery, braking comfort, 30 Hz SLA, and delay."""
    ep_ego = run_ad_corridor_episode("ego_only_fixed_signal", CorridorIntegrationConfig(seed=11), include_trace=False)
    ep_full = run_ad_corridor_episode("drivesense_full_integrated", CorridorIntegrationConfig(seed=11), include_trace=True)

    m_ego = ep_ego["metrics"]
    m_full = ep_full["metrics"]

    assert m_full["collision"] is False
    assert m_full["blind_spot_recovery_rate"] >= 0.85
    assert m_ego["blind_spot_recovery_rate"] == 0.0
    assert m_full["v2i_lead_time_gain_s"] >= 1.5
    assert 0.5 < m_full["v2x_bandwidth_kbps"] < 15.0
    assert m_full["timely_rate_30hz"] >= 0.92
    assert m_full["p95_latency_ms"] <= 33.3
    assert m_full["timely_rate_30hz"] > m_ego["timely_rate_30hz"] + 0.5
    assert m_full["peak_decel_mps2"] < m_ego["peak_decel_mps2"]
    assert m_full["total_queue_delay_veh_s"] < m_ego["total_queue_delay_veh_s"]
    assert m_full["edie_identity_residual"] < 1e-4
    assert len(ep_full["trace"]) == 120

    # Multi-seed ablation check
    bench = benchmark_ad_corridor_integration(seeds=(11, 23))
    by_mode = {r["mode"]: r for r in bench["summary"]}
    assert by_mode["drivesense_full_integrated"]["timely_rate_30hz_mean"] > 0.92
    assert by_mode["drivesense_full_integrated"]["blind_spot_recovery_rate_mean"] > 0.85
    assert by_mode["drivesense_full_integrated"]["total_queue_delay_veh_s_mean"] < by_mode["ego_only_fixed_signal"]["total_queue_delay_veh_s_mean"]


def test_classical_3d_perception_geometry_invariants():
    """Verify exact 3D IoU, SO(3), SE(3) Jacobian, NDT gradient, and Demazure algebraic invariants."""
    # 1. Oriented 3D Box IoU symmetry & identity
    a = Box3D(cx=10.0, cy=2.0, cz=-1.0, length=4.5, width=1.9, height=1.5, yaw=0.4)
    b = Box3D(cx=10.4, cy=2.2, cz=-0.9, length=4.6, width=1.9, height=1.55, yaw=0.45)
    assert oriented_box_3d_iou(a, a) == pytest.approx(1.0, abs=1e-6)
    assert oriented_box_bev_iou(a, b) == pytest.approx(oriented_box_bev_iou(b, a), abs=1e-9)
    assert 0.0 < oriented_box_3d_iou(a, b) < 1.0

    # 2. SO(3) group axioms + SE(3) analytical projection Jacobian check
    R = so3_exp(np.array([0.21, -0.35, 0.48]))
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-12)
    jac_chk = verify_se3_projection_jacobian()
    assert jac_chk["jacobian_check_passed"] is True
    assert jac_chk["max_relative_jacobian_err"] < 1e-6

    # 3. 3D NDT SE(3) analytical gradient check
    ndt_chk = verify_ndt_se3_gradient()
    assert ndt_chk["grad_check_passed"] is True
    assert ndt_chk["max_relative_fd_error"] < 1e-5

    # 4. Monocular 3D VO Demazure cubic & RANSAC dominance
    vo = run_epipolar_vo_benchmark(n_frames=6, seed=42)
    m_vo = vo["methods"]
    assert m_vo["ransac_epipolar_cheirality_vo"]["max_demazure_cubic_residual"] < 1e-12
    assert m_vo["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"] < 1.5
    assert m_vo["ransac_epipolar_cheirality_vo"]["mean_rot_err_deg"] < m_vo["normalized_8pt_no_ransac"]["mean_rot_err_deg"] * 0.1


def test_edge_compiler_and_quantization_invariants():
    """Verify exact Conv+BN+ReLU fusion equivalence, zero SRAM aliasing, and Orin INT8 speedup."""
    alg = verify_conv_bn_relu_algebraic_fusion(seed=42)
    assert alg["numerical_equivalence_passed"] is True
    assert alg["max_abs_numerical_diff"] < 1e-12

    comp = run_tensor_compiler_fusion_benchmark(seed=42)
    assert comp["modes"]["fused_plus_liveness_arena"]["memory_safety_verified"] is True
    assert comp["improvements"]["peak_memory_reduction_pct"] >= 75.0

    qr = benchmark_edge_quantization_and_roofline()
    assert qr["per_channel_sqnr_gain_db"] > 2.0
    assert qr["orin_nano_int8_speedup_x"] >= 4.5


def test_canonical_core_report_and_latex_tables_integrity():
    """Verify canonical docs/paper/system_benchmarks_report.json and all 12 core LaTeX tables."""
    rep_path = REPO_ROOT / "docs/paper/system_benchmarks_report.json"
    assert rep_path.is_file()
    data = json.loads(rep_path.read_text(encoding="utf-8"))
    assert data["protocol"] == "drivesense-x-core-benchmarks-v3"
    assert "bdd100k_real_evidence" in data
    assert "ad_corridor_integration_e2e" in data

    expected_tables = [
        "tab_bdd_real_pareto.tex",
        "tab_bdd_calibration_g2.tex",
        "tab_3d_lidar_lshape.tex",
        "tab_lidar_cam_calib.tex",
        "tab_3d_ndt_icp.tex",
        "tab_3d_epipolar_vo.tex",
        "tab_async_deadline_ctrl.tex",
        "tab_edge_quant_compiler.tex",
        "tab_imm_social_forecast.tex",
        "tab_classical_planning.tex",
        "tab_v2i_signal_control.tex",
        "tab_ad_corridor_e2e.tex",
    ]
    tab_dir = REPO_ROOT / "docs/paper/tables"
    for fn in expected_tables:
        p = tab_dir / fn
        assert p.is_file(), f"Missing core LaTeX table: {fn}"
        txt = p.read_text(encoding="utf-8")
        assert "\\begin{table}" in txt and "\\end{table}" in txt
        assert "\\toprule" in txt and "\\bottomrule" in txt
