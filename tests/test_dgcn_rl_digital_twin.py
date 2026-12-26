"""Tests for Spatio-Temporal Diffusion GCN, Safety-Shielded A2C RL Signal Control & Unified Digital Twin."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drivesense.analytics import run_unified_digital_twin_pipeline
from drivesense.smart_transport import (
    STDGCNConfig,
    SpatioTemporalDiffusionGCN,
    benchmark_shielded_rl_signal_control,
    benchmark_st_dgcn_network_forecasting,
    build_directed_corridor_grid_graph,
)


def test_st_dgcn_bidirectional_diffusion_beats_persistence_ar_and_undirected_gcn():
    adj, coords = build_directed_corridor_grid_graph(4, 4)
    assert adj.shape == (16, 16) and coords.shape == (16, 2)
    assert np.all(adj >= 0.0)

    res = benchmark_st_dgcn_network_forecasting(seeds=(19, 31))
    by_m = {r["model"]: r for r in res["rows"]}
    pers = by_m["persistence"]
    ar = by_m["temporal_ar"]
    ugcn = by_m["undirected_gcn"]
    dgcn = by_m["st_dgcn_bidirectional"]

    # Directed 2-hop bidirectional diffusion strictly outperforms all baselines across every horizon!
    for h_lbl in ("rmse_5min_kmh", "rmse_10min_kmh", "rmse_15min_kmh"):
        assert dgcn[h_lbl] < ugcn[h_lbl] < ar[h_lbl] < pers[h_lbl]
    assert dgcn["mae_15min_kmh"] < pers["mae_15min_kmh"] * 0.78


def test_safety_shielded_rl_signal_control_zero_violations_and_ood_generalization():
    res = benchmark_shielded_rl_signal_control(train_episodes=100, eval_seeds=(19, 31, 47))
    by_c = {r["controller"]: r for r in res["summary"]}
    ft = by_c["fixed_time"]
    unsh = by_c["rl_a2c_unshielded"]
    sh = by_c["rl_a2c_safety_shielded"]

    # Formal Safety Shield guarantees STRICTLY ZERO VRU violations in training, ID eval, and +35% OOD surge!
    assert sh["train_total_vru_violations"] == 0
    assert sh["id_vru_violations"] == 0.0
    assert sh["ood_vru_violations"] == 0.0
    # Unshielded RL violates VRU safety heavily during exploration
    assert unsh["train_total_vru_violations"] > 50
    # Shielded RL cuts delay substantially vs Fixed-Time under both ID and OOD surge
    assert sh["id_delay_s"] < ft["id_delay_s"]
    assert sh["ood_surge_delay_s"] < ft["ood_surge_delay_s"]


def test_unified_digital_twin_closed_loop_all_8_subsystems(tmp_path: Path):
    db_path = tmp_path / "twin.db"
    gif_path = tmp_path / "twin.gif"
    res = run_unified_digital_twin_pipeline(
        seed=19,
        n_steps=110,
        persist_db_path=db_path,
        render_gif_path=gif_path,
    )
    assert res["perception_and_fusion"]["vru_oosm_ekf_rmse_m"] < 0.65
    assert res["perception_and_fusion"]["oosm_replays_applied"] >= 40
    assert res["perception_and_fusion"]["rsu_quarantined_steps"] >= 5
    assert res["v2x_wireless_and_codec"]["etsi_cpm_rx_packets"] >= 60
    assert res["v2x_wireless_and_codec"]["vru_p95_aoi_ms"] < 600.0
    assert res["planning_and_formal_safety"]["stl_all_safety_passed"] is True
    assert res["planning_and_formal_safety"]["min_vru_separation_m"] >= 3.0
    assert res["macroscopic_ctm_enkf"]["mean_corridor_density_rmse_vpkm"] < 20.0
    assert db_path.is_file() and res["sqlite_telemetry"]["frames_stored"] == 110
    assert gif_path.is_file() and gif_path.stat().st_size > 8000
