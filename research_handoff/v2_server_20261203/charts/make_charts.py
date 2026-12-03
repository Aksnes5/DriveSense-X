#!/usr/bin/env python3
"""Generate delivery charts strictly from recorded result JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "artifacts/final_delivery/charts"
OUT.mkdir(parents=True, exist_ok=True)


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return default


def bar_chart(title, labels, values, ylabel, name, ylim=None):
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.1), 4))
    ax.bar(range(len(labels)), values, color="#3b6ea5")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def core_charts():
    rows = load(BASE / "artifacts/dev/core-quality-rank-r1/results.json", [])
    if rows:
        labels, hota, idf1 = [], [], []
        for r in rows:
            h = (r.get("result", {}).get("mot", {}) or {}).get("HUMAN", {}) or {}
            labels.append(r["case"].replace("quality-", ""))
            hota.append(h.get("HOTA", 0))
            idf1.append(h.get("IDF1", 0))
        bar_chart("Core quality (HUMAN HOTA, dev)", labels, hota, "HOTA", "core_hota.png", (0, 0.25))
        bar_chart("Core identity (HUMAN IDF1, dev)", labels, idf1, "IDF1", "core_idf1.png", (0, 0.25))


def temporal_charts():
    rows = load(BASE / "artifacts/dev/v2-temporal-r1/results.json", [])
    if rows:
        labels = [r["case"].replace("temporal-", "") for r in rows]
        hota = [(r["result"]["mot"]["HUMAN"]["HOTA"]) for r in rows]
        bar_chart("V2 temporal variants (HUMAN HOTA, dev)", labels, hota, "HOTA", "temporal_hota.png", (0, 0.25))
    audit = load(BASE / "artifacts/v2/temporal-audit.json", {})
    models = audit.get("models", {}) if audit else {}
    slices = ["all", "missing_with_history", "current_with_history", "missing_without_history"]
    if models:
        fig, ax = plt.subplots(figsize=(7, 4))
        names = list(models)
        width = 0.8 / len(slices)
        for i, sl in enumerate(slices):
            vals = []
            for n in names:
                path = models[n].get("identity", {}).get("raw_probability", {}).get(sl, {})
                vals.append(path.get("brier", 0))
            ax.bar([x + i * width for x in range(len(names))], vals, width, label=sl)
        ax.set_xticks([x + 0.4 - width / 2 for x in range(len(names))])
        ax.set_xticklabels([n.replace("temporal-", "") for n in names], fontsize=8)
        ax.set_ylabel("Brier (lower is better)")
        ax.set_title("Missing-appearance calibration by slice (dev)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "temporal_brier.png", dpi=160)
        plt.close(fig)


def motion_chart():
    d = load(BASE / "artifacts/v2/motion-audit.json", {})
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    methods = [("kalman", "Kalman"), ("residual_before_calibration", "residual raw"),
               ("checkpoint", "calibrated")]
    nominal = [0.5, 0.9, 0.95]
    for m, label in methods:
        cov = [d["slices"]["all"][m]["scores"]["ellipses"][str(n)]["empirical_coverage"] for n in nominal]
        ax.plot(nominal, cov, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="ideal")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.set_title("One-step motion ellipse calibration (dev)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "motion_coverage.png", dpi=160)
    plt.close(fig)


def resource_quality():
    rows = load(BASE / "artifacts/dev/v2-crops-r2/results.json", [])
    if not rows:
        return
    xs, ys, labels = [], [], []
    for r in rows:
        res = r["result"]
        cov = res["appearance_coverage"]["coverage"]
        h = res["mot"]["HUMAN"]["HOTA"]
        xs.append(cov * 100)
        ys.append(h)
        labels.append(r["case"].replace("crops-", ""))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(xs, ys, s=60, color="#3b6ea5")
    for x, y, lab in zip(xs, ys, labels):
        ax.annotate(lab, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("appearance coverage (%)")
    ax.set_ylabel("HUMAN HOTA")
    ax.set_title("Resource vs identity quality (cached dev)")
    fig.tight_layout()
    fig.savefig(OUT / "resource_quality.png", dpi=160)
    plt.close(fig)


def paced_chart():
    data = []
    for name, path in (("ref full", "artifacts/dev/paced-ref-r1/paced-reference-full.tracks.runtime.json"),
                       ("ref selective", "artifacts/dev/paced-ref-r1/paced-reference-selective.tracks.runtime.json"),
                       ("v2 200ms", "artifacts/dev/paced-v2-200-r2/paced-v2-200.tracks.runtime.json"),
                       ("v2 150ms", "artifacts/dev/paced-v2-150-r1/paced-v2-150.tracks.runtime.json")):
        d = load(BASE / path)
        if d:
            lat = d["paced_replay"]["scheduled_to_result_latency"]
            data.append((name, lat["p50_ms"], lat["p95_ms"], lat["p99_ms"]))
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    idx = range(len(data))
    for offset, key, label in ((-0.25, 1, "p50"), (0, 2, "p95"), (0.25, 3, "p99")):
        ax.bar([x + offset for x in idx], [row[key] for row in data], 0.25, label=label)
    ax.set_xticks(list(idx))
    ax.set_xticklabels([row[0] for row in data], fontsize=8)
    ax.set_ylabel("scheduled→result latency (ms)")
    ax.set_title("Real paced latency (5 Hz, dev)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "paced_latency.png", dpi=160)
    plt.close(fig)


def appearance_loss():
    p = BASE / "runs/appearance-dinov2-proj/train.jsonl"
    if not p.exists():
        return
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([r["epoch"] for r in rows], [r["loss"] for r in rows], marker="o")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("DINOv2 projection training (real BDD crops)")
    fig.tight_layout()
    fig.savefig(OUT / "appearance_loss.png", dpi=160)
    plt.close(fig)


def main():
    appearance_loss()
    core_charts()
    temporal_charts()
    motion_chart()
    resource_quality()
    paced_chart()
    print("charts written to", OUT)
    for p in sorted(OUT.glob("*.png")):
        print(p.name)


if __name__ == "__main__":
    main()
