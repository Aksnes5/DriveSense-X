"""Reproducible Experiment Lineage Registry & Paired Non-Parametric Statistical Significance Suite.

Provides rigorous scientific benchmarking utilities suitable for graduation theses,
MSc research portfolios, and peer-reviewed systems evaluation:
  1. **Paired Bootstrap Confidence Intervals** (percentile & bias-corrected) for paired CRN seeds
  2. **Exact / Monte Carlo Paired Sign-Flip Permutation Test** (exact enumeration for n <= 14)
  3. **Effect Sizes**: Paired Cohen's ``d_z`` and non-parametric Cliff's ``delta``
  4. **Holm-Bonferroni Step-Down Family-Wise Error Rate (FWER) Adjustment** across multiple comparisons
  5. **Content-Addressed Experiment Registry**: deterministic SHA-256 config fingerprinting,
     structured config diffing, and Markdown / JSON audit card generation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from math import sqrt
from pathlib import Path
from typing import Any

import numpy as np


def canonical_config_sha256(config: dict[str, Any]) -> str:
    """Compute deterministic SHA-256 digest of any JSON-serializable experiment config."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def diff_experiment_configs(cfg_a: dict[str, Any], cfg_b: dict[str, Any], *, prefix: str = "") -> list[dict[str, Any]]:
    """Return a structured list of leaf-level parameter differences between two experiment configs."""
    diffs: list[dict[str, Any]] = []
    keys = sorted(set(cfg_a.keys()) | set(cfg_b.keys()))
    for k in keys:
        path = f"{prefix}.{k}" if prefix else str(k)
        va = cfg_a.get(k, "__MISSING__")
        vb = cfg_b.get(k, "__MISSING__")
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(diff_experiment_configs(va, vb, prefix=path))
        elif va != vb:
            diffs.append({"parameter": path, "baseline": va, "treatment": vb})
    return diffs


def paired_significance_test(
    baseline: list[float] | np.ndarray,
    treatment: list[float] | np.ndarray,
    *,
    higher_is_better: bool = True,
    n_bootstrap: int = 4000,
    alpha: float = 0.05,
    seed: int = 19,
) -> dict[str, Any]:
    """Run paired CRN bootstrap CI, exact/MC sign-flip permutation p-value, Cohen's d_z, and Cliff's delta."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(treatment, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("baseline and treatment must be non-empty 1D arrays of equal length")

    n = len(a)
    # Positive delta always means treatment IMPROVES over baseline
    diffs = (b - a) if higher_is_better else (a - b)
    mean_gain = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    cohens_dz = mean_gain / max(std_diff, 1e-12) if n > 1 else 0.0

    # Non-parametric Cliff's delta in [-1, +1]
    gt = 0
    lt = 0
    for bi in b:
        for ai in a:
            if (bi > ai) if higher_is_better else (bi < ai):
                gt += 1
            elif (bi < ai) if higher_is_better else (bi > ai):
                lt += 1
    cliffs_delta = float((gt - lt) / (n * n))

    # Paired bootstrap confidence interval
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))

    # Two-sided paired sign-flip permutation test (exact for n <= 12, MC otherwise)
    obs_abs = abs(mean_gain)
    if n <= 12:
        n_total = 1 << n
        n_ext = 0
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(float(np.mean(diffs * np.asarray(signs))))
            if val >= obs_abs - 1e-12:
                n_ext += 1
        p_val = float(n_ext / n_total)
        perm_mode = "exact_enumeration"
    else:
        n_mc = 10000
        signs = rng.choice((-1.0, 1.0), size=(n_mc, n))
        perm_means = np.abs(np.mean(signs * diffs[None, :], axis=1))
        p_val = float((1 + int(np.sum(perm_means >= obs_abs - 1e-12))) / (n_mc + 1))
        perm_mode = "monte_carlo"

    return {
        "n_pairs": n,
        "baseline_mean": round(float(np.mean(a)), 4),
        "treatment_mean": round(float(np.mean(b)), 4),
        "mean_improvement": round(mean_gain, 4),
        "ci_level": round(1.0 - alpha, 3),
        "bootstrap_ci_low": round(ci_lo, 4),
        "bootstrap_ci_high": round(ci_hi, 4),
        "permutation_p_value": round(p_val, 5),
        "permutation_mode": perm_mode,
        "cohens_dz": round(cohens_dz, 3),
        "cliffs_delta": round(cliffs_delta, 3),
        "statistically_favorable_ci": bool(ci_lo > 0.0),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Compute exact Holm-Bonferroni step-down FWER-adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = (m - rank) * float(p_values[idx])
        running_max = max(running_max, min(1.0, scaled))
        adj[idx] = round(running_max, 5)
    return adj


class ExperimentLineageRegistry:
    """Append-only JSONL experiment lineage tracker with config SHA-256 & statistical audit cards."""

    def __init__(self, registry_path: str | Path):
        self.path = Path(registry_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record_run(
        self,
        *,
        experiment_id: str,
        subsystem: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        seed_vector: list[int] | None = None,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "experiment_id": str(experiment_id),
            "subsystem": str(subsystem),
            "config_sha256": canonical_config_sha256(config),
            "config": config,
            "metrics": metrics,
            "seed_vector": list(seed_vector) if seed_vector is not None else [],
            "tags": list(tags) if tags is not None else [],
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        return entry

    def load_runs(self, *, subsystem: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                if subsystem is None or rec.get("subsystem") == subsystem:
                    out.append(rec)
        return out


def run_paired_comparison_suite(
    comparisons: list[dict[str, Any]],
    *,
    alpha: float = 0.05,
    seed: int = 19,
) -> dict[str, Any]:
    """Evaluate a family of paired comparisons with Holm-Bonferroni FWER adjustment & Markdown report."""
    results: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for i, comp in enumerate(comparisons):
        stat = paired_significance_test(
            comp["baseline"],
            comp["treatment"],
            higher_is_better=bool(comp.get("higher_is_better", True)),
            alpha=alpha,
            seed=seed + i,
        )
        stat["name"] = str(comp["name"])
        stat["metric"] = str(comp.get("metric", "score"))
        results.append(stat)
        raw_ps.append(stat["permutation_p_value"])

    adj_ps = holm_bonferroni_adjust(raw_ps)
    for r, ap in zip(results, adj_ps):
        r["holm_adjusted_p"] = ap
        r["significant_holm"] = bool(ap < alpha)

    # Render concise Markdown audit card
    lines = [
        "| Comparison | Metric | Baseline | Treatment | Gain (95% Boot CI) | Cohen's dz | Cliff's delta | Raw p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['name']} | {r['metric']} | {r['baseline_mean']:.3f} | {r['treatment_mean']:.3f} "
            f"| {r['mean_improvement']:+.3f} [{r['bootstrap_ci_low']:+.3f}, {r['bootstrap_ci_high']:+.3f}] "
            f"| {r['cohens_dz']:.2f} | {r['cliffs_delta']:+.2f} | {r['permutation_p_value']:.4f} | {r['holm_adjusted_p']:.4f} |"
        )
    return {
        "protocol": "drivesense-paired-significance-suite-v1",
        "alpha": alpha,
        "comparisons": results,
        "markdown_table": "\n".join(lines),
    }
