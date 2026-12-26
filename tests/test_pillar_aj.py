"""Rigorous unit & mathematical-contract tests for Pillar AJ:
1. Mondrian Group-Conditional Conformal Risk Control (ICLR 2024 finite-sample VRU FNR control).
2. BEV Occupancy-Flow Semi-Lagrangian CTRV Forecasting (Soft/Bin IoU & Flow EPE).
3. Fisk (1980) Logit Stochastic User Equilibrium & ATIS Information Paradox + Pigouvian Pricing.
"""

from __future__ import annotations

import numpy as np

from drivesense.learning import (
    calibrate_conformal_risk_control,
    conformal_quantile_finite_sample,
    run_mondrian_crc_safety_benchmark,
)
from drivesense.cooperation import (
    BEVAgent,
    advect_occupancy_bilinear,
    rasterize_bev_occupancy_and_flow,
    run_bev_occupancy_flow_benchmark,
)
from drivesense.smart_transport import (
    run_sue_atis_paradox_benchmark,
)


def test_mondrian_conformal_risk_control_finite_sample_vru_guarantee():
    # Exact finite-sample quantile sanity check: alpha=0.10 on n=9 -> ceil(10*0.9)/9 -> 9th element
    scores = np.arange(1.0, 10.0)
    q = conformal_quantile_finite_sample(scores, alpha=0.10)
    assert q == 9.0

    # Calibration threshold (1 - lam_hat) decreases when alpha is tighter -> lam_hat increases!
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.05, 0.98, size=300)
    is_pos = rng.random(300) < 0.5
    lam_tight = calibrate_conformal_risk_control(probs, is_pos, alpha=0.05)
    lam_loose = calibrate_conformal_risk_control(probs, is_pos, alpha=0.25)
    assert lam_tight >= lam_loose - 1e-9
    assert (1.0 - lam_tight) <= (1.0 - lam_loose) + 1e-9

    res = run_mondrian_crc_safety_benchmark(n_splits=35, alpha_target=0.05, seed=42)
    m = res["methods"]
    # Pooled marginal CRC severely violates VRU risk due to minority 12% VRU shift
    assert m["pooled_marginal_crc"]["mean_vru_fnr"] > 0.25
    assert m["pooled_marginal_crc"]["vru_risk_controlled_le_alpha"] is False
    # Mondrian group-conditional CRC rigorously holds VRU FNR <= alpha (~0.05)
    assert m["mondrian_group_crc"]["mean_vru_fnr"] <= 0.056
    assert m["mondrian_group_crc"]["vru_risk_controlled_le_alpha"] is True
    assert res["improvements"]["mondrian_vru_fnr_reduction_vs_pooled_pct"] >= 80.0
    assert res["improvements"]["mondrian_vru_fnr_reduction_vs_fixed_pct"] >= 65.0


def test_bev_occupancy_flow_semi_lagrangian_ctrv_benchmark():
    # Unit conservation / boundedness of bilinear Semi-Lagrangian advection
    ag = BEVAgent(x=0.0, y=0.0, vx=5.0, vy=0.0, length=4.5, width=2.0, yaw=0.0, turn_rate_rad_s=0.0)
    occ0, flow0 = rasterize_bev_occupancy_and_flow([ag], grid_size=40, res_m=1.0)
    assert occ0.shape == (40, 40) and flow0.shape == (40, 40, 2)
    assert 0.0 <= float(np.min(occ0)) and float(np.max(occ0)) <= 1.0
    assert float(np.sum(occ0)) > 1.0
    occ_adv = advect_occupancy_bilinear(occ0, flow0, dt=0.4, res_m=1.0)
    assert 0.0 <= float(np.min(occ_adv)) and float(np.max(occ_adv)) <= 1.0

    res = run_bev_occupancy_flow_benchmark(n_scenes=12, seed=42)
    models = res["models"]
    # CTRV occupancy-flow outperforms both static persistence and constant-velocity linear flow
    assert models["ctrv_occupancy_flow"]["mean_soft_iou"] > models["linear_flow_advection"]["mean_soft_iou"]
    assert models["ctrv_occupancy_flow"]["mean_binary_iou"] > models["linear_flow_advection"]["mean_binary_iou"]
    assert models["ctrv_occupancy_flow"]["mean_soft_iou"] > models["static_persistence"]["mean_soft_iou"]
    assert models["ctrv_occupancy_flow"]["mean_flow_epe_mps"] < models["linear_flow_advection"]["mean_flow_epe_mps"] * 0.25
    assert models["ctrv_occupancy_flow"]["mean_brier_score"] < models["linear_flow_advection"]["mean_brier_score"]
    assert res["improvements"]["ctrv_soft_iou_gain_vs_linear_pct"] >= 10.0
    assert res["improvements"]["ctrv_flow_epe_reduction_vs_linear_pct"] >= 75.0


def test_fisk_logit_sue_kkt_and_atis_information_paradox():
    res = run_sue_atis_paradox_benchmark()
    # Exact Fisk (1980) Logit SUE KKT optimality across all 15 equilibria
    assert res["max_logit_kkt_residual"] < 1e-5
    f = res["findings"]
    assert f["atis_information_paradox_confirmed"] is True
    # Normal corridor shows U-shaped ATIS non-monotonicity (high-theta overreaction hurts TSTT)
    assert f["normal_corridor_high_theta_overreaction_pct"] > 2.0
    # Unpriced sharper ATIS strictly degrades Braess network (> +10% TSTT paradox)
    assert f["braess_unpriced_atis_paradox_degradation_pct"] >= 10.0
    # Pairing ATIS with Pigouvian marginal-cost tolls eliminates the paradox and achieves > 12% TSTT saving
    assert f["braess_atis_plus_pigouvian_saving_pct"] >= 12.0
    # Priced high-theta SUE must strictly beat unpriced high-theta SUE
    unp = res["braess_unpriced_sue_sweep"][-1]["tstt_veh_hr"]
    prc = res["braess_atis_plus_pigouvian_sweep"][-1]["tstt_veh_hr"]
    assert prc < unp * 0.88
