"""Comprehensive pure-CS unit & integration tests for Sprint 2 CV, 3D Mapping, EKF, A*+LQR & CPU Kernel engines."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drivesense.analytics import (
    run_bdd_deep_diagnostics,
    run_cpu_systems_kernel_benchmark,
)
from drivesense.cooperation import (
    BayesianOccupancyGrid2D,
    OccupancyGridConfig,
    compute_edt_inflation_costmap,
    crc16_ccitt,
    merge_cooperative_log_odds,
    pyramidal_lucas_kanade,
    ransac_2d_camera_shift,
    render_coop_occupancy_gif,
    run_bev_occupancy_grid_benchmark,
    run_visual_cmc_benchmark,
    shi_tomasi_corners,
)
from drivesense.cooperation.bev_occupancy_grid import _bresenham_line
from drivesense.planning import (
    plan_cost_aware_astar,
    run_grid_astar_navigation_benchmark,
)
from drivesense.tracking import (
    CTRAEKFConfig,
    CTRAExtendedKalmanFilter,
    ctra_predict_state_and_jacobian,
    radar_measurement_and_jacobian,
    run_ctra_ekf_sensor_fusion_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_real_bdd100k_deep_diagnostics_oracle_mechanistic_and_quartiles():
    res = run_bdd_deep_diagnostics(REPO_ROOT)
    assert res["protocol"] == "drivesense-bdd100k-deep-diagnostics-v1"

    # 1. Official Oracle error decomposition proves detector ceiling dominates (>90%)
    od = res["oracle_error_decomposition"]
    assert od["HUMAN"]["detector_share_of_total_error_pct"] > 90.0
    assert od["VEHICLE"]["detector_share_of_total_error_pct"] > 90.0
    assert od["DET_WEIGHTED"]["detector_share_of_total_error_pct"] > 90.0
    assert od["HUMAN"]["association_headroom_c1_minus_full"] > 0.04

    # 2. Mechanistic prior-shift rescue across all 6 paired A6000 arms
    pairs = {p["label"]: p for p in res["prior_shift_mechanistic_pairs"]}
    assert len(pairs) == 6
    d1_sel = pairs["D1 BCE Selective"]
    assert d1_sel["raw_accept_rate"] < 0.45
    assert d1_sel["corrected_accept_rate"] > 0.85
    assert d1_sel["rejected_pairs_reduction_pct"] > 80.0
    assert d1_sel["new_tracks_reduction_pct"] > 45.0
    for row in pairs.values():
        assert row["corrected_accept_rate"] > row["raw_accept_rate"]
        assert row["delta_human_hota"] > 0.0

    # 3. 100-sequence traffic-density quartiles (Q1 Sparse -> Q4 Congested)
    quarts = res["traffic_density_quartiles"]
    assert len(quarts) == 4
    assert sum(q["n_sequences"] for q in quarts) == 100
    assert quarts[0]["mean_gt_boxes_per_seq"] < quarts[3]["mean_gt_boxes_per_seq"]
    for q in quarts:
        assert q["prior_calib_human_gain"] > 0.0
        assert q["prior_calib_vehicle_gain"] > 0.0


def test_real_pixel_optical_flow_ransac_cmc_zero_opencv():
    # Direct unit test of Shi-Tomasi + Pyramidal LK + RANSAC on shifted textured image
    rng = np.random.default_rng(7)
    base = np.zeros((96, 128), dtype=np.float64)
    for _ in range(45):
        r0, c0 = int(rng.integers(4, 76)), int(rng.integers(4, 104))
        rh, rw = int(rng.integers(6, 16)), int(rng.integers(6, 18))
        base[r0 : r0 + rh, c0 : c0 + rw] = float(rng.choice([30.0, 220.0]))
    from scipy.ndimage import gaussian_filter, shift as nd_shift

    img0 = gaussian_filter(base, sigma=0.9)
    true_dx, true_dy = 7.25, -3.50
    img1 = nd_shift(img0, shift=(true_dy, true_dx), order=1, mode="nearest")
    pts0 = shi_tomasi_corners(img0, max_corners=80)
    assert len(pts0) >= 25
    pts1, valid = pyramidal_lucas_kanade(img0, img1, pts0, levels=3)
    assert int(np.sum(valid)) >= 15
    est = ransac_2d_camera_shift(pts0[valid], pts1[valid], seed=1)
    assert abs(est["dx"] - true_dx) < 0.25
    assert abs(est["dy"] - true_dy) < 0.25
    assert est["inlier_ratio"] > 0.85

    # Full dashcam benchmark with moving foreground vehicles (30% dynamic outliers)
    bench = run_visual_cmc_benchmark(n_frames=14, seed=42)
    m_z = bench["methods"]["zero_cmc_raw"]
    m_m = bench["methods"]["mean_optical_flow"]
    m_r = bench["methods"]["ransac_pyramidal_lk_ours"]
    assert m_r["shift_rmse_px"] < 0.15
    assert m_r["shift_rmse_px"] < m_m["shift_rmse_px"] * 0.15
    assert bench["rmse_reduction_vs_mean_flow_pct"] > 90.0
    assert m_r["id_switches"] == 0
    assert m_z["id_switches"] >= 4
    assert len(bench["shift_series"]["true_dx"]) == 13


def test_bayesian_bev_occupancy_grid_bresenham_edt_and_gif(tmp_path: Path):
    # 1. Exact Bresenham contiguity & endpoints
    line = _bresenham_line(2, 3, 10, 7)
    assert line[0] == (2, 3) and line[-1] == (10, 7)
    for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
        assert max(abs(x1 - x0), abs(y1 - y0)) == 1

    # 2. Additive log-odds fusion & EDT inflation
    cfg = OccupancyGridConfig(x_min_m=0.0, x_max_m=20.0, y_min_m=-10.0, y_max_m=10.0, resolution_m=0.5)
    g1 = BayesianOccupancyGrid2D(cfg)
    g2 = BayesianOccupancyGrid2D(cfg)
    g1.update_from_rays((1.0, 0.0), [(10.0, 0.0, True)], carve_free_space=True, apply_decay=False)
    g2.update_from_rays((19.0, 0.0), [(10.0, 0.0, True)], carve_free_space=True, apply_decay=False)
    fused = merge_cooperative_log_odds(g1.log_odds, g2.log_odds, l_min=cfg.l_min, l_max=cfg.l_max)
    ix, iy = g1.world_to_cell(10.0, 0.0)
    assert fused[iy, ix] > g1.log_odds[iy, ix]
    edt = compute_edt_inflation_costmap(1.0 / (1.0 + np.exp(-fused)), resolution_m=cfg.resolution_m)
    assert edt["costmap"][iy, ix] == 1.0
    assert edt["inflated_cells"] > 0

    # 3. Dynamic bus-occluded crosswalk corridor benchmark
    res = run_bev_occupancy_grid_benchmark(n_steps=20, seed=42, include_snapshots=False)
    assert res["raycast_ghost_reduction_pct"] > 90.0
    assert res["vru_blindspot_recall_gain_pp"] > 80.0
    assert res["unknown_shadow_reduction_pct"] > 40.0
    assert res["methods"]["cooperative_v2i_log_odds_ours"]["occluded_vru_recall"] > 0.90

    # 4. Side-by-side animated GIF export
    out_gif = tmp_path / "occ_coop.gif"
    gres = render_coop_occupancy_gif(out_gif, n_steps=6, seed=42, fps=5.0)
    assert gres["frames_rendered"] == 6
    assert out_gif.is_file() and out_gif.read_bytes()[:6] in (b"GIF87a", b"GIF89a")


def test_cpu_systems_kernels_and_crc16_ccitt_lut_standard_vector():
    # Official standard CRC-16/CCITT-FALSE check value on ASCII "123456789" MUST be 0x29B1
    assert crc16_ccitt(b"123456789") == 0x29B1
    assert crc16_ccitt(b"") == 0xFFFF

    bench = run_cpu_systems_kernel_benchmark(seed=42)
    assert bench["protocol"] == "drivesense-cpu-systems-kernel-bench-v1"
    for row in bench["pairwise_iou_vectorization"]:
        assert row["max_numerical_diff"] < 1e-12
    assert bench["pairwise_iou_vectorization"][-1]["speedup_x"] > 2.5

    for row in bench["lidar_3d_spatial_indexing"]:
        assert row["exact_count_match"] is True
    assert bench["lidar_3d_spatial_indexing"][-1]["speedup_x"] > 8.0

    v2x = bench["v2x_wire_codec_throughput"]
    assert v2x["compression_ratio_compact_x"] > 7.0
    assert v2x["cpm_throughput_msgs_per_sec"] > 3500.0


def test_closed_loop_occupancy_grid_edt_astar_spline_lqr_navigator():
    # 1. Empty-grid octile A* optimality check
    cfg = OccupancyGridConfig(x_min_m=0.0, x_max_m=20.0, y_min_m=-5.0, y_max_m=5.0, resolution_m=0.5)
    empty = np.zeros((cfg.ny, cfg.nx), dtype=np.float64)
    plan = plan_cost_aware_astar(empty, (2, cfg.ny // 2), (cfg.nx - 3, cfg.ny // 2), cfg)
    assert plan.found is True
    assert abs(plan.path_length_m - (cfg.nx - 5) * cfg.resolution_m) < 0.6

    # 2. Full bus-occluded crosswalk 3-stack ablation
    res = run_grid_astar_navigation_benchmark(seed=42)
    m_ego = res["methods"]["ego_only_astar_edt"]
    m_bin = res["methods"]["coop_astar_lethal_only"]
    m_ours = res["methods"]["coop_astar_edt_spline_lqr"]
    assert m_ego["vru_collision"] is True
    assert m_ego["spline_min_vru_clearance_m"] < 0.0
    assert m_bin["vru_collision"] is True
    assert m_ours["vru_collision"] is False
    assert m_ours["any_collision"] is False
    assert m_ours["min_vru_clearance_m"] > 1.5
    assert m_ours["lqr_cte_rmse_m"] < 0.05
    assert m_ours["spectral_radius"] < 1.0


def test_nonlinear_ctra_ekf_analytical_jacobians_joseph_psd_and_chi2_gating():
    eps = 1e-6
    # 1. Verify BOTH curved (|omega| > 0) and straight (omega = 0) analytical process Jacobians F_k
    for x_test in (
        np.array([15.0, 4.0, 9.5, 0.42, 0.36], dtype=np.float64),
        np.array([15.0, 4.0, 9.5, 0.42, 0.0], dtype=np.float64),
    ):
        _, F = ctra_predict_state_and_jacobian(x_test, 0.05)
        F_num = np.column_stack([
            (ctra_predict_state_and_jacobian(x_test + eps * np.eye(5)[i], 0.05)[0]
             - ctra_predict_state_and_jacobian(x_test - eps * np.eye(5)[i], 0.05)[0]) / (2.0 * eps)
            for i in range(5)
        ])
        assert float(np.max(np.abs(F - F_num))) < 1e-6

    # 2. Verify exact 3x5 nonlinear polar Doppler radar Jacobian H_radar
    x_rad = np.array([22.0, 9.5, 11.0, 0.65, 0.25], dtype=np.float64)
    _, H = radar_measurement_and_jacobian(x_rad, radar_origin_xy=(0.0, -4.0))
    H_num = np.column_stack([
        (radar_measurement_and_jacobian(x_rad + eps * np.eye(5)[i], (0.0, -4.0))[0]
         - radar_measurement_and_jacobian(x_rad - eps * np.eye(5)[i], (0.0, -4.0))[0]) / (2.0 * eps)
        for i in range(5)
    ])
    assert float(np.max(np.abs(H - H_num))) < 1e-6

    # 3. Verify Joseph-form covariance stays strictly symmetric positive-definite under extreme outlier rejection
    ekf = CTRAExtendedKalmanFilter(x_rad, np.diag([0.4, 0.4, 1.0, 0.1, 0.2]), CTRAEKFConfig(use_chi2_gating=True))
    ekf.predict(0.05)
    accepted, nis = ekf.update_lidar(np.array([99.0, -88.0]), np.diag([0.2 ** 2, 0.2 ** 2]))
    assert accepted is False and nis > 100.0
    eigvals = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigvals > 0.0) and np.allclose(ekf.P, ekf.P.T, atol=1e-12)

    # 4. Full multi-sensor curved-turn + 8% multipath outlier benchmark
    res = run_ctra_ekf_sensor_fusion_benchmark(n_steps=120, seed=42)
    m_cv = res["methods"]["linear_cv_kf_lidar_only"]
    m_raw = res["methods"]["ctra_ekf_ungated"]
    m_our = res["methods"]["ctra_ekf_chi2_gated_ours"]
    m_ukf = res["methods"]["ctra_ukf_chi2_gated_ours"]
    assert res["summary"]["pos_rmse_reduction_vs_cv_kf_pct"] > 65.0
    assert res["summary"]["pos_rmse_reduction_vs_ungated_ekf_pct"] > 55.0
    assert m_our["pos_rmse_m"] < m_raw["pos_rmse_m"] < m_cv["pos_rmse_m"]
    assert m_ukf["pos_rmse_m"] < 0.25
    assert m_our["outlier_recall_pct"] >= 90.0
    assert m_ukf["outlier_recall_pct"] >= 90.0
    # The chi-square consistency bound describes nominal sensor noise.
    # Count every innovation, then separate the injected multipath faults.
    for metrics in (m_our, m_ukf):
        assert metrics["lidar_nis_count"] == res["n_steps"]
        assert 0 < metrics["lidar_inlier_count"] < res["n_steps"]
        assert metrics["lidar_inlier_nis_within_95_pct"] >= 88.0
        assert metrics["lidar_nis_within_95_pct"] < metrics["lidar_inlier_nis_within_95_pct"]
    all_lidar = np.asarray(res["series"]["gated_lidar_nis"])
    assert len(all_lidar) == res["n_steps"]
    assert m_our["lidar_nis_within_95_pct"] == round(float(np.mean(all_lidar <= 5.991) * 100), 1)


def test_monocular_pinhole_ipm_and_ransac_quadratic_lane_fitting():
    from drivesense.cooperation import (
        DashcamIPMConfig,
        project_ground_to_image,
        run_ipm_lane_perception_benchmark,
    )

    cfg = DashcamIPMConfig()
    # Exact pinhole projective geometry: horizon lies at cy - fy*tan(pitch); closer ground points sit lower (larger v)
    import math
    v_horizon = cfg.cy - cfg.fy * math.tan(math.radians(cfg.pitch_down_deg))
    u, v, valid = project_ground_to_image(np.array([8.0, 15.0, 30.0]), np.array([0.0, 0.0, 0.0]), cfg)
    assert bool(np.all(valid)) is True
    assert np.allclose(u, cfg.cx, atol=1e-6)
    assert float(v[0]) > cfg.cy > float(v[1]) > float(v[2]) > v_horizon

    res = run_ipm_lane_perception_benchmark(n_frames=12, seed=42)
    assert res["protocol"] == "drivesense-ipm-bev-ransac-lane-v1"
    m_ols = res["methods"]["naive_ols_quadratic"]
    m_ran = res["methods"]["ransac_quadratic_ipm_ours"]
    assert m_ran["ego_lat_offset_rmse_m"] < 0.04
    assert m_ran["corridor_centerline_rmse_m"] < m_ols["corridor_centerline_rmse_m"] * 0.45
    assert res["summary"]["lat_offset_rmse_reduction_pct"] > 55.0
    assert res["summary"]["corridor_rmse_reduction_pct"] > 55.0
    assert res["summary"]["curvature_mae_reduction_pct"] > 45.0
