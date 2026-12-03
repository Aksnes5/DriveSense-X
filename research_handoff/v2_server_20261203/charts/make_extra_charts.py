#!/usr/bin/env python3
"""Road service, road semantics and sealed-final charts from recorded JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
OUT = BASE / "artifacts/final_delivery/charts"
OUT.mkdir(parents=True, exist_ok=True)


def load(p, d=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, json.JSONDecodeError):
        return d


def service_curve():
    d = load(BASE / "artifacts/road/pedestrian-service-curve.json")
    if not d:
        return
    m = d["curves"]["reappeared_after_annotated_occlusion"]["all"]["metrics"]
    aud = m["audited_detection"]
    hs = [row["horizon"] for row in aud]
    ref = [row["baseline"]["clipped_delay_mean"]["lower"] for row in aud]
    cand = [row["candidate"]["clipped_delay_mean"]["lower"] for row in aud]
    ver = [row["baseline"]["verified_by_horizon_fraction"] for row in aud]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(hs, ref, marker="o", label="reference delay")
    ax.plot(hs, cand, marker="s", label="final delay")
    ax2 = ax.twinx()
    ax2.plot(hs, ver, linestyle="--", color="grey", label="verified fraction (both arms)")
    ax.set_xscale("log")
    ax.set_xlabel("service horizon (ms)")
    ax.set_ylabel("clipped mean delay (ms)")
    ax2.set_ylabel("verified detection fraction")
    ax.set_title("Pedestrian occlusion-reappearance service (dev, 1,137 episodes)")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "road_service_curve.png", dpi=160)
    plt.close(fig)


def road_semantics():
    d = load(BASE / "artifacts/road/road-semantic-dev.json")
    if not d:
        return
    m = d["metrics"]
    regions = ["direct", "drivable", "alternative", "background"]
    ious = [m["regions"][r]["iou"] for r in regions]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.bar(regions, ious, color="#3b6ea5")
    ax.set_ylim(0, 1)
    ax.set_ylabel("IoU")
    ax.set_title("Drivable regions on 100 dev keyframes")
    fig.tight_layout()
    fig.savefig(OUT / "road_semantic_iou.png", dpi=160)
    plt.close(fig)


def final_results():
    d = load(BASE / "artifacts/final/eval/results.json", [])
    if not d:
        return
    labels, vals, idf1 = [], [], []
    for r in d:
        h = r["result"]["mot"]["HUMAN"]
        labels.append(r["case"])
        vals.append(h["HOTA"])
        idf1.append(h["IDF1"])
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    x = range(len(labels))
    ax.bar([i - 0.18 for i in x], vals, 0.36, label="HOTA")
    ax.bar([i + 0.18 for i in x], idf1, 0.36, label="IDF1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.25)
    ax.set_title("Sealed final evaluation (100 held-out sequences)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "final_results.png", dpi=160)
    plt.close(fig)


def main():
    service_curve()
    road_semantics()
    final_results()
    print("extra charts written")


if __name__ == "__main__":
    main()
