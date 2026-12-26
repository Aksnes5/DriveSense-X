"""Tests for Vo & Ma GM-PHD RFS Filter + OSPA, 2-Region MFD Perimeter MPC, and Byzantine-Robust Federated RSU Learning."""

from __future__ import annotations

import numpy as np

from drivesense.cooperation import (
    benchmark_federated_rsu_learning,
    coordinate_trimmed_mean,
)
from drivesense.smart_transport import (
    TwoRegionMFDConfig,
    benchmark_mfd_perimeter_control,
    mfd_production_vps,
)
from drivesense.tracking import (
    benchmark_gm_phd_rfs_tracking,
    compute_ospa_metric,
)


def test_gm_phd_rfs_and_ospa_metric():
    # Exact OSPA metric edge cases
    assert compute_ospa_metric(np.zeros((0, 2)), np.zeros((0, 2)))["ospa"] == 0.0
    same = np.array([[1.0, 2.0], [5.0, -3.0]])
    assert compute_ospa_metric(same, same)["ospa"] == 0.0
    one_extra = np.array([[1.0, 2.0], [5.0, -3.0], [20.0, 20.0]])
    o = compute_ospa_metric(same, one_extra, cutoff_c=10.0)
    assert abs(o["ospa"] - 10.0 / 3.0) < 1e-3

    bench = benchmark_gm_phd_rfs_tracking(seeds=(19, 31, 47))
    rows = {r["tracker"]: r for r in bench["summary"]}
    assert rows["gm_phd_rfs_ours"]["ospa_m_mean"] < rows["heuristic_nn_gating"]["ospa_m_mean"] * 0.5
    assert rows["gm_phd_rfs_ours"]["cardinality_mae_mean"] < 1.5


def test_two_region_mfd_perimeter_mpc_prevents_cbd_gridlock():
    cfg = TwoRegionMFDConfig()
    # Unimodal MFD peak check
    assert mfd_production_vps(cfg.n_crit_1, cfg.n_crit_1, cfg.n_jam_1, cfg.g_max_1_vps) == cfg.g_max_1_vps
    assert mfd_production_vps(cfg.n_jam_1 * 0.9, cfg.n_crit_1, cfg.n_jam_1, cfg.g_max_1_vps) < cfg.g_max_1_vps * 0.25

    bench = benchmark_mfd_perimeter_control(cfg)
    rows = {r["controller"]: r for r in bench["summary"]}
    assert rows["no_control_unregulated"]["cbd_gridlock_minutes"] >= 30
    assert rows["mfd_perimeter_mpc_ours"]["cbd_gridlock_minutes"] == 0
    assert rows["mfd_perimeter_mpc_ours"]["completed_trips"] > rows["no_control_unregulated"]["completed_trips"] * 1.20
    assert rows["mfd_perimeter_mpc_ours"]["total_time_spent_veh_h"] < rows["no_control_unregulated"]["total_time_spent_veh_h"]
    # MPC eliminates bang-bang chattering by > 90%
    assert rows["mfd_perimeter_mpc_ours"]["control_total_variation"] < rows["bang_bang_perimeter_gating"]["control_total_variation"] * 0.15


def test_byzantine_robust_trimmed_fedprox_rsu_learning():
    # Exact coordinate-wise trimmed mean unit invariant against extreme outliers
    arr = np.array([[1.0, 2.0], [1.1, 1.9], [0.9, 2.1], [1.0, 2.0], [999.0, -999.0], [-888.0, 777.0]])
    tm = coordinate_trimmed_mean(arr, trim_k=1)
    assert np.allclose(tm, [1.0, 2.0], atol=1e-6)

    bench = benchmark_federated_rsu_learning(seeds=(19, 31))
    rows = {r["method"]: r for r in bench["summary"]}
    assert rows["fedavg_under_byzantine"]["global_auroc_mean"] < 0.55
    assert rows["trimmed_fedprox_ours"]["global_auroc_mean"] > 0.92
    assert rows["trimmed_fedprox_ours"]["global_auroc_mean"] > rows["local_only_rsu"]["global_auroc_mean"]
    assert rows["trimmed_fedprox_ours"]["global_nll_mean"] < rows["local_only_rsu"]["global_nll_mean"]
    assert bench["bandwidth_compression_vs_raw_x"] > 1000.0
