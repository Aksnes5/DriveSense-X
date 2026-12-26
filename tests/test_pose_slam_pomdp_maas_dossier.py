"""Tests for 44-Pose SE(2) SLAM (PCM+GNC-DCS), Bayesian POMDP Crosswalk, Multimodal MaaS Equilibrium & Dossier Auditor."""

from __future__ import annotations

from pathlib import Path

from drivesense.analytics import audit_research_artifacts, export_offline_html_dossier
from drivesense.cooperation import benchmark_pose_graph_slam_loop_closure
from drivesense.planning import benchmark_pomdp_occluded_crosswalk
from drivesense.smart_transport import benchmark_multimodal_maas_policies


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pose_graph_slam_pcm_gnc_dcs_rejects_false_loops():
    res = benchmark_pose_graph_slam_loop_closure(seeds=(19, 31))
    rows = {r["method"]: r for r in res["summary"]}
    assert rows["naive_l2_pose_graph"]["ate_rmse_m_mean"] > 20.0
    assert rows["robust_dcs_pose_graph_ours"]["false_lc_rejected_frac_mean"] == 1.0
    assert rows["robust_dcs_pose_graph_ours"]["ate_rmse_m_mean"] < rows["dead_reckoning_odom"]["ate_rmse_m_mean"] * 0.25
    assert rows["robust_dcs_pose_graph_ours"]["loop_closure_err_m_mean"] < 0.8


def test_pomdp_qmdp_v2i_occluded_crosswalk():
    res = benchmark_pomdp_occluded_crosswalk(n_episodes=60, seed=19)
    rows = {r["policy"]: r for r in res["summary"]}
    assert rows["naive_map_ego_only"]["collision_rate"] >= 0.15
    assert rows["belief_qmdp_v2i_ours"]["collision_rate"] == 0.0
    assert rows["belief_qmdp_v2i_ours"]["near_miss_or_collision_rate"] == 0.0
    assert rows["belief_qmdp_v2i_ours"]["mean_approach_belief_entropy_bits"] < 0.15
    assert rows["belief_qmdp_v2i_ours"]["empty_crosswalk_time_s"] < rows["belief_qmdp_ego_only"]["empty_crosswalk_time_s"]


def test_multimodal_nested_logit_maas_pricing_and_equity():
    res = benchmark_multimodal_maas_policies()
    rows = {r["policy"]: r for r in res["rows"]}
    sq = rows["status_quo_unpriced"]
    toll = rows["cordon_pricing_only"]
    ours = rows["integrated_maas_pricing_subsidy_ours"]
    # Pricing alone hurts low-income equity; revenue-recycled MaaS makes it progressive & cuts CO2 > 35%!
    assert toll["low_income_welfare_delta_usd"] < -0.5
    assert ours["low_income_welfare_delta_usd"] > 0.2
    assert ours["co2_reduction_vs_sq_pct"] > 35.0
    assert ours["mean_commuter_time_min"] < sq["mean_commuter_time_min"]
    assert ours["net_fiscal_balance_usd_hr"] > 0.0


def test_research_artifact_auditor_and_offline_html_dossier(tmp_path: Path):
    audit = audit_research_artifacts(REPO_ROOT)
    assert audit["numeric_integrity_ok"] is True
    assert audit["non_finite_values"] == []
    assert audit["latex_table_issues"] == []
    assert audit["latex_tables_count"] >= 20
    assert audit["png_figures_count"] >= 20
    assert len(audit["paired_significance_audit"]["comparisons"]) >= 12
    assert all(c["statistically_favorable_ci"] for c in audit["paired_significance_audit"]["comparisons"])

    out_html = tmp_path / "offline_dossier.html"
    dos = export_offline_html_dossier(REPO_ROOT, output_html=out_html)
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "DriveSense-X" in content and "Holm" in content
    assert dos["bytes_written"] > 4000
