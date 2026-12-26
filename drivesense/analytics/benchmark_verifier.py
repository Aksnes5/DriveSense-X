"""Automated Scientific Integrity Auditor & Offline Interactive HTML Engineering Dossier Exporter.

Verifies end-to-end reproducibility across all DriveSense-X benchmark artifacts:
  1. Recursively checks ``docs/paper/system_benchmarks_report.json`` for zero ``NaN``/``Inf`` values.
  2. Computes SHA-256 digests over the benchmark report, all generated ``booktabs`` LaTeX tables,
     and all publication figures / animated GIFs.
  3. Runs paired non-parametric significance testing (exact sign-flip permutation + Holm-Bonferroni
     FWER adjustment + 95% bootstrap CIs + Cliff's delta) across multi-seed subsystem benchmarks.
  4. Exports a self-contained offline HTML Research & Engineering Dossier that opens directly in
     any browser without requiring a running HTTP server.
"""

from __future__ import annotations

import hashlib
import html
import json
from math import isfinite
from pathlib import Path
from typing import Any

from .experiment_registry import run_paired_comparison_suite


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite_recursive(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if not isfinite(obj):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite_recursive(v, f"{path}[{i}]"))
    return bad


def audit_research_artifacts(repo_root: str | Path) -> dict[str, Any]:
    """Audit master benchmark JSON, LaTeX tables, and figure artifacts for completeness & numeric integrity."""
    root = Path(repo_root).resolve()
    report_path = root / "docs/paper/system_benchmarks_report.json"
    fig_dir = root / "docs/paper/figures"
    tab_dir = root / "docs/paper/tables"

    if not report_path.is_file():
        raise FileNotFoundError(f"Master benchmark report not found: {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    non_finite = _check_finite_recursive(report)

    png_figs = sorted(fig_dir.glob("*.png")) if fig_dir.is_dir() else []
    pdf_figs = sorted(fig_dir.glob("*.pdf")) if fig_dir.is_dir() else []
    gif_figs = sorted(fig_dir.glob("*.gif")) if fig_dir.is_dir() else []
    tex_tabs = sorted(tab_dir.glob("*.tex")) if tab_dir.is_dir() else []

    # Verify every .tex table has balanced \begin{table}...\end{table} and \toprule...\bottomrule
    tex_issues: list[str] = []
    table_digests: list[dict[str, str]] = []
    for tp in tex_tabs:
        txt = tp.read_text(encoding="utf-8")
        if "\\begin{table" not in txt or "\\end{table" not in txt or "\\toprule" not in txt or "\\bottomrule" not in txt:
            tex_issues.append(tp.name)
        table_digests.append({"file": tp.name, "sha256_16": _sha256_file(tp)[:16]})

    fig_digests = [{"file": fp.name, "bytes": fp.stat().st_size, "sha256_16": _sha256_file(fp)[:16]} for fp in png_figs + gif_figs]

    # Run live multi-seed paired statistical significance audit across 8 flagship cross-disciplinary claims
    from ..cooperation import (
        benchmark_distributed_consensus_ci,
        benchmark_hmm_map_matching,
        run_radar_cfar_doppler_benchmark,
        run_robust_dcs_slam_benchmark,
    )
    from ..planning import AIMConfig, benchmark_cooperative_aim_cbs, benchmark_ilqr_closed_loop_disturbance
    from ..smart_transport import (
        benchmark_bus_bunching_control,
        benchmark_ctm_enkf_incident_assimilation,
        benchmark_dynamic_od_estimation,
        run_admm_distributed_mpc_benchmark,
        run_ridesharing_rtv_ilp_benchmark,
    )
    from .causal_policy_evaluator import estimate_crossfitted_aipw, generate_confounded_its_panel
    import numpy as np

    seeds = (19, 31, 47, 61, 73, 89)
    ctm_open, ctm_v2i = [], []
    hmm_naive, hmm_ours = [], []
    aim_fixed, aim_ours = [], []
    od_prior, od_ipf = [], []
    dci_iso, dci_ours = [], []
    ilqr_ol, ilqr_cl = [], []
    bus_unc, bus_dag = [], []
    aipw_naive_err, aipw_dr_err = [], []
    for sd in seeds:
        c = {r["mode"]: r for r in benchmark_ctm_enkf_incident_assimilation(seeds=(sd,))["summary"]}
        ctm_open.append(c["open_loop_ctm"]["corridor_density_rmse_vpkm_mean"])
        ctm_v2i.append(c["cooperative_v2i_enkf"]["corridor_density_rmse_vpkm_mean"])

        h = {r["method"]: r for r in benchmark_hmm_map_matching(seeds=(sd,))["summary"]}
        hmm_naive.append(h["naive_nearest_link"]["link_accuracy_mean"])
        hmm_ours.append(h["hmm_viterbi_heading_ours"]["link_accuracy_mean"])

        a = {r["controller"]: r for r in benchmark_cooperative_aim_cbs(seeds=(sd,), cfg=AIMConfig(sim_horizon_s=90.0))["summary"]}
        aim_fixed.append(a["fixed_time_signal"]["mean_delay_s_mean"])
        aim_ours.append(a["v2i_aim_cbs_ours"]["mean_delay_s_mean"])

        o = {r["method"]: r for r in benchmark_dynamic_od_estimation(seeds=(sd,))["summary"]}
        od_prior.append(o["stale_prior_od"]["od_rmse_vph_mean"])
        od_ipf.append(o["entropy_bregman_ipf"]["od_rmse_vph_mean"])

        d = {r["mode"]: r for r in benchmark_distributed_consensus_ci(seeds=(sd,))["summary"]}
        dci_iso.append(d["isolated_local_rsu"]["occluded_rsu_pos_rmse_m"])
        dci_ours.append(d["distributed_consensus_ci_ours"]["occluded_rsu_pos_rmse_m"])

        q = {r["mode"]: r for r in benchmark_ilqr_closed_loop_disturbance(seeds=(sd,))["summary"]}
        ilqr_ol.append(q["open_loop_playback"]["lateral_tracking_rmse_m"])
        ilqr_cl.append(q["ilqr_riccati_feedback_ours"]["lateral_tracking_rmse_m"])

        bb = {r["controller"]: r for r in benchmark_bus_bunching_control(seeds=(sd,))["summary"]}
        bus_unc.append(bb["uncontrolled_bus_loop"]["mean_pax_wait_s_mean"])
        bus_dag.append(bb["daganzo_coop_headway_ours"]["mean_pax_wait_s_mean"])

        pnl = generate_confounded_its_panel(seed=sd)
        n_est = float(np.mean(pnl.y_post_mean[pnl.treated > 0.5]) - np.mean(pnl.y_post_mean[pnl.treated <= 0.5]))
        dr_r = estimate_crossfitted_aipw(pnl.covariates, pnl.treated, pnl.y_post_mean, seed=sd)
        aipw_naive_err.append(abs(n_est - pnl.true_ate))
        aipw_dr_err.append(abs(dr_r["aipw_ate"] - pnl.true_ate))

    # Additional 4 paired multi-seed claims across SLAM, Distributed MPC, Ridesharing MILP & 4D Radar
    dcs_res = run_robust_dcs_slam_benchmark(n_seeds=6, false_loop_ratio=0.25, seed=42)
    admm_res = run_admm_distributed_mpc_benchmark(n_seeds=6, seed=42)
    rtv_res = run_ridesharing_rtv_ilp_benchmark(n_instances=6, seed=42)
    rad_res = run_radar_cfar_doppler_benchmark(n_trials=8, seed=42)

    sig_suite = run_paired_comparison_suite([
        {"name": "CTM-EnKF (V2I vs Open-Loop)", "metric": "Density RMSE (veh/km)", "baseline": ctm_open, "treatment": ctm_v2i, "higher_is_better": False},
        {"name": "HMM Map Matching (Heading-HMM vs Nearest)", "metric": "Link Accuracy", "baseline": hmm_naive, "treatment": hmm_ours, "higher_is_better": True},
        {"name": "Cooperative AIM-CBS vs Fixed Signal", "metric": "Mean Delay (s)", "baseline": aim_fixed, "treatment": aim_ours, "higher_is_better": False},
        {"name": "Dynamic OD Recovery (Bregman IPF vs Prior)", "metric": "OD RMSE (veh/h)", "baseline": od_prior, "treatment": od_ipf, "higher_is_better": False},
        {"name": "Distributed 6-RSU Consensus CI vs Isolated", "metric": "Occluded RMSE (m)", "baseline": dci_iso, "treatment": dci_ours, "higher_is_better": False},
        {"name": "Bicycle iLQR Riccati Feedback vs Open-Loop", "metric": "Lateral RMSE (m)", "baseline": ilqr_ol, "treatment": ilqr_cl, "higher_is_better": False},
        {"name": "Daganzo Bus Headway Control vs Uncontrolled", "metric": "Mean Pax Wait (s)", "baseline": bus_unc, "treatment": bus_dag, "higher_is_better": False},
        {"name": "Causal Cross-Fitted AIPW vs Naive Estimator", "metric": "ATE Abs Error (s)", "baseline": aipw_naive_err, "treatment": aipw_dr_err, "higher_is_better": False},
        {"name": "Sparse GNC-DCS SLAM vs Non-Robust L2 (25% False Loops)", "metric": "ATE RMSE (m)", "baseline": dcs_res["methods"]["l2_pose_graph_nonrobust"]["per_seed_ate_m"], "treatment": dcs_res["methods"]["sparse_dcs_robust_slam"]["per_seed_ate_m"], "higher_is_better": False},
        {"name": "Consensus ADMM Distributed MPC vs Myopic Local", "metric": "Corridor Cost", "baseline": admm_res["controllers"]["myopic_local_mpc"]["per_seed_costs"], "treatment": admm_res["controllers"]["admm_distributed_mpc"]["per_seed_costs"], "higher_is_better": False},
        {"name": "High-Capacity RTV-ILP Pooling vs Greedy Pool", "metric": "VKT / Pax (km)", "baseline": rtv_res["methods"]["greedy_pool_c3"]["per_instance_vkt_per_pax"], "treatment": rtv_res["methods"]["rtv_ilp_c3"]["per_instance_vkt_per_pax"], "higher_is_better": False},
        {"name": "4D Radar RANSAC Doppler Ego-Vel vs OLS", "metric": "Vel Error (m/s)", "baseline": rad_res["doppler_ego_velocity"]["per_trial_ols_err_mps"], "treatment": rad_res["doppler_ego_velocity"]["per_trial_ransac_err_mps"], "higher_is_better": False},
    ])

    return {
        "protocol": "drivesense-reproducibility-audit-v1",
        "report_sha256": _sha256_file(report_path),
        "benchmark_sections_count": len(report),
        "non_finite_values": non_finite,
        "numeric_integrity_ok": len(non_finite) == 0,
        "latex_tables_count": len(tex_tabs),
        "latex_table_issues": tex_issues,
        "png_figures_count": len(png_figs),
        "pdf_figures_count": len(pdf_figs),
        "gif_animations_count": len(gif_figs),
        "paired_significance_audit": sig_suite,
        "table_digests": table_digests,
        "figure_digests": fig_digests,
    }


def export_offline_html_dossier(
    repo_root: str | Path,
    output_html: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a self-contained offline HTML engineering & research dossier directly from verified artifacts."""
    root = Path(repo_root).resolve()
    audit = audit_research_artifacts(root)
    report = json.loads((root / "docs/paper/system_benchmarks_report.json").read_text(encoding="utf-8"))
    out_path = Path(output_html).resolve() if output_html else (root / "docs/paper/drivesense_x_interactive_dossier.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build paired significance rows
    sig_rows_html = []
    for c in audit["paired_significance_audit"]["comparisons"]:
        sig_badge = "<span class='ok'>SIGNIFICANT</span>" if c["statistically_favorable_ci"] else "<span class='warn'>BORDERLINE</span>"
        sig_rows_html.append(
            f"<tr><td><strong>{html.escape(c['name'])}</strong></td>"
            f"<td>{html.escape(c['metric'])}</td>"
            f"<td>{c['baseline_mean']:.3f}</td>"
            f"<td>{c['treatment_mean']:.3f}</td>"
            f"<td>{c['mean_improvement']:+.3f} [{c['bootstrap_ci_low']:+.3f}, {c['bootstrap_ci_high']:+.3f}]</td>"
            f"<td>{c['cliffs_delta']:+.2f}</td>"
            f"<td>{c['holm_adjusted_p']:.4f}</td>"
            f"<td>{sig_badge}</td></tr>"
        )

    # Build gallery cards referencing local relative figure files (works offline via file://!)
    fig_cards = []
    for fd in audit["figure_digests"]:
        fname = fd["file"]
        label = fname.rsplit(".", 1)[0].replace("_", " ")
        fig_cards.append(
            f"<div class='fig-card'><div class='fig-title'>{html.escape(label)}</div>"
            f"<img src='figures/{html.escape(fname)}' alt='{html.escape(fname)}' loading='lazy' />"
            f"<div class='fig-meta'>{html.escape(fname)} &middot; {fd['bytes'] // 1024} KB &middot; sha256:{fd['sha256_16']}</div></div>"
        )

    tab_rows = "".join(
        f"<tr><td><code>tables/{html.escape(t['file'])}</code></td><td><code>{t['sha256_16']}</code></td></tr>"
        for t in audit["table_digests"]
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DriveSense-X — Offline Verified Engineering &amp; Research Dossier</title>
<style>
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; background:#0b111b; color:#e6edf7; line-height:1.5; }}
  header {{ padding:22px 30px; background:#121a28; border-bottom:1px solid #25344d; }}
  header h1 {{ margin:0 0 6px; font-size:22px; }}
  header p {{ margin:0; color:#94a3b8; font-size:13px; }}
  main {{ max-width:1380px; margin:0 auto; padding:24px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin-bottom:20px; }}
  .card {{ background:#121a28; border:1px solid #25344d; border-radius:12px; padding:16px; margin-bottom:18px; }}
  .kpi-val {{ font-size:26px; font-weight:700; color:#38bdf8; }}
  .kpi-lbl {{ font-size:12px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.5px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #25344d; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ background:#182334; color:#94a3b8; }}
  .ok {{ color:#10b981; font-weight:700; }}
  .warn {{ color:#f59e0b; font-weight:700; }}
  .gallery {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr)); gap:16px; }}
  .fig-card {{ background:#121a28; border:1px solid #25344d; border-radius:10px; padding:12px; }}
  .fig-card img {{ width:100%; border-radius:6px; background:#fff; }}
  .fig-title {{ font-size:13px; font-weight:700; margin-bottom:8px; color:#e2e8f0; text-transform:capitalize; }}
  .fig-meta {{ font-size:11px; color:#94a3b8; margin-top:6px; font-family:monospace; }}
</style>
</head>
<body>
<header>
  <h1>DriveSense-X — Offline Verified Engineering &amp; Research Dossier</h1>
  <p>Autonomous Road Perception &middot; Cooperative V2I Fusion &middot; Probabilistic Motion &amp; Safety Verification &middot; City-Scale Intelligent Transportation Systems</p>
</header>
<main>
  <div class="kpis">
    <div class="card"><div class="kpi-lbl">Benchmark Subsystems</div><div class="kpi-val">{audit['benchmark_sections_count']}</div><div>Zero NaN/Inf: <span class="ok">{audit['numeric_integrity_ok']}</span></div></div>
    <div class="card"><div class="kpi-lbl">Publication Figures</div><div class="kpi-val">{audit['png_figures_count']} PNG / {audit['pdf_figures_count']} PDF</div><div>Animated GIFs: {audit['gif_animations_count']}</div></div>
    <div class="card"><div class="kpi-lbl">Auto LaTeX Tables</div><div class="kpi-val">{audit['latex_tables_count']}</div><div>Schema Issues: <span class="ok">{len(audit['latex_table_issues'])}</span></div></div>
    <div class="card"><div class="kpi-lbl">Report SHA-256</div><div class="kpi-val" style="font-size:15px;font-family:monospace;">{audit['report_sha256'][:16]}</div><div>Exact Reproducibility Lock</div></div>
  </div>

  <div class="card">
    <h2>Multi-Seed Paired Statistical Significance Audit (Exact Sign-Flip Permutation + Holm-Bonferroni FWER + 95% Bootstrap CI)</h2>
    <table>
      <thead><tr><th>Benchmark Comparison</th><th>Metric</th><th>Baseline</th><th>Treatment</th><th>Gain (95% Boot CI)</th><th>Cliff's &delta;</th><th>Holm p</th><th>Verdict</th></tr></thead>
      <tbody>{"".join(sig_rows_html)}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Verified Figure &amp; Animation Gallery ({audit['png_figures_count']} Figures + {audit['gif_animations_count']} Animated GIFs)</h2>
    <div class="gallery">{"".join(fig_cards)}</div>
  </div>

  <div class="card">
    <h2>Auto-Generated <code>booktabs</code> LaTeX Tables Manifest ({audit['latex_tables_count']} Tables)</h2>
    <table><thead><tr><th>Table Path</th><th>SHA-256 (16-hex)</th></tr></thead><tbody>{tab_rows}</tbody></table>
  </div>
</main>
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    return {
        "protocol": "drivesense-offline-dossier-v1",
        "output_html": str(out_path),
        "bytes_written": out_path.stat().st_size,
        "audit": audit,
    }
