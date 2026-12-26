"""Tests for HMM Viterbi map matching, Cooperative AIM-CBS intersection reservation, and paired statistical suite."""

from __future__ import annotations

from pathlib import Path

from drivesense.analytics import (
    ExperimentLineageRegistry,
    canonical_config_sha256,
    diff_experiment_configs,
    holm_bonferroni_adjust,
    paired_significance_test,
    run_paired_comparison_suite,
)
from drivesense.cooperation import (
    HMMMapMatcher,
    benchmark_hmm_map_matching,
    build_dense_urban_grid_map,
)
from drivesense.planning import (
    AIMConfig,
    CooperativeAIMCBS,
    benchmark_cooperative_aim_cbs,
    generate_intersection_arrivals,
)


def test_hmm_viterbi_map_matching_beats_naive():
    res = benchmark_hmm_map_matching(seeds=(19, 31, 47))
    rows = {r["method"]: r for r in res["summary"]}
    assert rows["hmm_viterbi_position"]["link_accuracy_mean"] > rows["naive_nearest_link"]["link_accuracy_mean"] + 0.08
    assert rows["hmm_viterbi_heading_ours"]["link_accuracy_mean"] > rows["hmm_viterbi_position"]["link_accuracy_mean"] + 0.05
    assert rows["hmm_viterbi_heading_ours"]["link_accuracy_mean"] > 0.85
    assert rows["hmm_viterbi_heading_ours"]["snapped_pos_rmse_m_mean"] < rows["naive_nearest_link"]["snapped_pos_rmse_m_mean"]
    assert rows["hmm_viterbi_heading_ours"]["topological_continuity_mean"] >= 0.98

    # Edge case: empty probes
    rm = build_dense_urban_grid_map()
    mm = HMMMapMatcher(rm)
    empty = mm.match_viterbi([])
    assert empty["matched"] == []


def test_cooperative_aim_cbs_zero_collisions_and_massive_delay_cut():
    res = benchmark_cooperative_aim_cbs(seeds=(19, 31, 47))
    rows = {r["controller"]: r for r in res["summary"]}
    assert rows["v2i_aim_cbs_ours"]["tile_collisions_mean"] == 0.0
    assert rows["v2i_aim_cbs_ours"]["mean_delay_s_mean"] < rows["max_pressure_signal"]["mean_delay_s_mean"] * 0.25
    assert rows["v2i_aim_cbs_ours"]["mean_delay_s_mean"] < rows["fixed_time_signal"]["mean_delay_s_mean"] * 0.15
    assert rows["v2i_aim_cbs_ours"]["stop_rate_mean"] < rows["fixed_time_signal"]["stop_rate_mean"] - 0.35
    assert rows["v2i_aim_cbs_ours"]["cbs_replans_mean"] >= 1.0
    assert res["delay_reduction_vs_fixed_pct"] > 80.0
    assert len(res["tile_occupancy_heatmap_4x4"]) == 4

    # Direct single-horizon collision invariant
    cfg = AIMConfig(sim_horizon_s=60.0)
    aim = CooperativeAIMCBS(cfg)
    for v in generate_intersection_arrivals(cfg, seed=7):
        aim.reserve_vehicle(v)
    seen: dict[tuple[int, int, int], int] = {}
    for vid, rec in aim.reservations.items():
        for cell in rec["cells"]:
            assert cell not in seen or seen[cell] == vid
            seen[cell] = vid


def test_experiment_lineage_and_paired_significance_suite(tmp_path: Path):
    # Config SHA determinism (key-order invariant) & structured leaf diffing
    c1 = {"planner": "mpc", "weights": {"jerk": 3.2, "safety": 95.0}, "horizon": 12}
    c2 = {"horizon": 12, "weights": {"safety": 95.0, "jerk": 3.2}, "planner": "mpc"}
    c3 = {"horizon": 12, "weights": {"safety": 110.0, "jerk": 3.2}, "planner": "mpc"}
    assert canonical_config_sha256(c1) == canonical_config_sha256(c2)
    assert canonical_config_sha256(c1) != canonical_config_sha256(c3)
    diffs = diff_experiment_configs(c1, c3)
    assert len(diffs) == 1 and diffs[0]["parameter"] == "weights.safety"

    # Paired exact sign-flip permutation test + Bootstrap CI + Holm-Bonferroni
    base_err = [3.40, 3.25, 3.60, 3.10, 3.55, 3.35]
    ours_err = [0.85, 0.78, 0.92, 0.74, 0.88, 0.81]
    stat = paired_significance_test(base_err, ours_err, higher_is_better=False, seed=19)
    assert stat["permutation_mode"] == "exact_enumeration"
    assert stat["mean_improvement"] > 2.3
    assert stat["bootstrap_ci_low"] > 2.0
    assert stat["permutation_p_value"] < 0.04
    assert stat["cliffs_delta"] == 1.0
    assert stat["statistically_favorable_ci"] is True

    # Holm-Bonferroni monotonicity & step-down exactness
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, 0.20])
    assert adj == [0.04, 0.09, 0.09, 0.2]

    suite = run_paired_comparison_suite([
        {"name": "JPDA vs GNN", "metric": "RMSE (m)", "baseline": base_err, "treatment": ours_err, "higher_is_better": False},
        {"name": "Null Control", "metric": "Score", "baseline": [1.0, 2.0, 1.5, 2.2, 1.8, 1.9], "treatment": [1.05, 1.92, 1.55, 2.15, 1.78, 1.93], "higher_is_better": True},
    ])
    assert suite["comparisons"][0]["significant_holm"] is False or suite["comparisons"][0]["permutation_p_value"] <= 0.032
    assert suite["comparisons"][1]["significant_holm"] is False
    assert "| JPDA vs GNN |" in suite["markdown_table"]

    # Append-only registry persistence
    reg = ExperimentLineageRegistry(tmp_path / "lineage.jsonl")
    reg.record_run(experiment_id="exp_01", subsystem="planning", config=c1, metrics={"min_sep": 6.6}, seed_vector=[19, 31])
    reg.record_run(experiment_id="exp_02", subsystem="fusion", config=c3, metrics={"rmse": 0.22}, seed_vector=[19, 31])
    assert len(reg.load_runs()) == 2
    assert len(reg.load_runs(subsystem="planning")) == 1
