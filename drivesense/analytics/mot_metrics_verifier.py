"""From-Scratch Exact HOTA, CLEAR MOT & Identity (IDF1) Metric Verifier & Failure Sensitivity Suite.

Implements the three canonical multi-object tracking evaluation protocols in pure NumPy + SciPy
so that every tracking number in DriveSense-X is mathematically transparent and verifiable:
1. HOTA family (Luiten et al., IJCV 2021): exact DetA(alpha), AssA(alpha), LocA(alpha), and
   HOTA(alpha) = sqrt(DetA(alpha) * AssA(alpha)) across all 19 IoU thresholds 0.05..0.95.
2. CLEAR MOT (Bernardin & Stiefelhagen, 2008): MOTA, MOTP, TP, FP, FN, IDSW, Frag at alpha=0.50.
3. Identity Metrics (Ristani et al., ECCV 2016): exact global trajectory matching IDF1, IDP, IDR.

Evaluates 6 controlled failure-mode perturbations on a 6-agent, 40-frame urban crossing sequence
to prove mathematically why MOTA is blind to mid-track ID swaps, why single-threshold MOTA/IDF1
are blind to box localization jitter, and how HOTA cleanly factorizes detection vs association.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..tracking import mot_scoring
from .bdd_failure_diagnostics import DEFAULT_HANDOFF_REL


def evaluate_clear_mot(
    gt_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    pred_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Exact CLEAR MOT (Bernardin & Stiefelhagen 2008) with sticky previous-frame ID priority."""
    return mot_scoring.clear(mot_scoring.prepare(gt_frames, pred_frames), iou_threshold)


def evaluate_identity_idf1(
    gt_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    pred_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    *,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Exact Ristani et al. (ECCV 2016) global trajectory bipartite matching IDF1 / IDP / IDR."""
    return mot_scoring.identity(mot_scoring.prepare(gt_frames, pred_frames), iou_threshold)


def evaluate_hota_exact(
    gt_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    pred_frames: list[list[tuple[int, tuple[float, float, float, float]]]],
    *,
    alphas: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Luiten et al. (IJCV 2021) HOTA, DetA, AssA, LocA across 19 IoU thresholds 0.05..0.95."""
    return mot_scoring.hota(mot_scoring.prepare(gt_frames, pred_frames), alphas)


def _generate_crossing_gt_sequence(num_frames: int = 40) -> list[list[tuple[int, tuple[float, float, float, float]]]]:
    """Generate a clean 6-agent, 40-frame urban intersection crossing ground-truth sequence."""
    # (gt_id, x0, y0, vx, vy, w, h)
    agents = [
        (1, 100.0, 260.0, 7.5, 0.2, 42.0, 96.0),
        (2, 420.0, 265.0, -7.2, -0.1, 44.0, 94.0),  # crosses agent 1 around t=20!
        (3, 180.0, 310.0, 9.0, -0.4, 110.0, 62.0),
        (4, 620.0, 300.0, -8.5, 0.3, 118.0, 64.0),
        (5, 80.0, 220.0, 4.2, 0.5, 36.0, 82.0),
        (6, 520.0, 230.0, -4.8, 0.4, 38.0, 84.0),
    ]
    gt_frames: list[list[tuple[int, tuple[float, float, float, float]]]] = []
    for t in range(num_frames):
        frame = []
        for gid, x0, y0, vx, vy, w, h in agents:
            cx = x0 + vx * t
            cy = y0 + vy * t
            frame.append((gid, (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)))
        gt_frames.append(frame)
    return gt_frames


def _historical_reference(root: Path) -> dict[str, Any] | None:
    """Use the archived TrackEval summary, including its original averaging."""
    arm = "e02-full-heuristic"
    rel = DEFAULT_HANDOFF_REL / "metrics" / "arms" / arm / f"{arm}.mot.json"
    path = root / rel
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report["summary"]
    result = {}
    for group in ("HUMAN", "VEHICLE"):
        metrics = {k: float(summary[f"{k}_{group}"]) for k in ("HOTA", "DetA", "AssA", "IDF1")}
        # sqrt(mean(DetA) * mean(AssA)) is a diagnostic, not mean(HOTA).
        result[f"{group.lower()}_heuristic_full"] = {
            **{k: round(v, 4) for k, v in metrics.items()},
            "sqrt_DetA_AssA": round(math.sqrt(metrics["DetA"] * metrics["AssA"]), 4),
            "bottleneck": "DetA" if metrics["DetA"] < metrics["AssA"] else "AssA",
            "source": rel.as_posix(),
            "sequences": len(report["per_sequence"]),
        }
    return result


def run_mot_metrics_verifier_benchmark(
    *,
    num_frames: int = 40,
    seed: int = 19,
) -> dict[str, Any]:
    """Run controlled MOT metric sensitivity proofs + algebraic HOTA/MOTA/IDF1 comparison."""
    if isinstance(num_frames, bool) or not isinstance(num_frames, (int, np.integer)) or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    rng = np.random.default_rng(seed)
    gt_frames = _generate_crossing_gt_sequence(num_frames=num_frames)

    scenarios: dict[str, list[list[tuple[int, tuple[float, float, float, float]]]]] = {}

    # 1. Perfect Oracle
    scenarios["perfect_oracle"] = [[(gid, box) for gid, box in f] for f in gt_frames]

    # 2. Pure 25% Missed Detections (FN Dropout)
    fn_frames = []
    for t, f in enumerate(gt_frames):
        kept = [item for item in f if rng.random() >= 0.25]
        fn_frames.append(kept)
    scenarios["fn_dropout_25pct"] = fn_frames

    # 3. Pure 25% Spurious False Positives (Ghost Detections)
    fp_frames = []
    ghost_id = 500
    for t, f in enumerate(gt_frames):
        cur = list(f)
        for _ in range(max(1, int(round(0.25 * len(f))))):
            gx = float(rng.uniform(760.0, 1120.0))
            gy = float(rng.uniform(60.0, 170.0))
            cur.append((ghost_id, (gx, gy, gx + 42.0, gy + 86.0)))
            ghost_id += 1
        fp_frames.append(cur)
    scenarios["fp_ghosts_25pct"] = fp_frames

    # 4. Single Mid-Track Identity Swap (IDs 1 & 2 swap once at t = num_frames // 2)
    swap_t = num_frames // 2
    swap_frames = []
    for t, f in enumerate(gt_frames):
        cur = []
        for gid, box in f:
            pid = gid
            if t >= swap_t:
                if gid == 1:
                    pid = 2
                elif gid == 2:
                    pid = 1
            cur.append((pid, box))
        swap_frames.append(cur)
    scenarios["single_mid_id_swap"] = swap_frames

    # 5. Frequent Track Fragmentation (all IDs break every 5 frames despite 100% perfect detector!)
    frag_frames = []
    for t, f in enumerate(gt_frames):
        seg = t // 5
        frag_frames.append([(gid + seg * 100, box) for gid, box in f])
    scenarios["frequent_fragmentation"] = frag_frames

    # 6. Pure Localization Jitter (100% perfect recall & IDs, ~0.57 IoU box jitter!)
    jit_frames = []
    for t, f in enumerate(gt_frames):
        cur = []
        for gid, (x1, y1, x2, y2) in f:
            w = x2 - x1
            h = y2 - y1
            dx = float(rng.choice([-1.0, 1.0]) * 0.16 * w)
            dy = float(rng.choice([-1.0, 1.0]) * 0.14 * h)
            cur.append((gid, (x1 + dx, y1 + dy, x2 + dx, y2 + dy)))
        jit_frames.append(cur)
    scenarios["box_loc_jitter"] = jit_frames

    scenario_results: dict[str, dict[str, Any]] = {}
    for name, pr_frames in scenarios.items():
        clear = evaluate_clear_mot(gt_frames, pr_frames, iou_threshold=0.50)
        ident = evaluate_identity_idf1(gt_frames, pr_frames, iou_threshold=0.50)
        hota = evaluate_hota_exact(gt_frames, pr_frames)
        geom_err_50 = float(hota["geom_identity_err_50"])
        scenario_results[name] = {
            "HOTA": hota["HOTA"],
            "DetA": hota["DetA"],
            "AssA": hota["AssA"],
            "LocA": hota["LocA"],
            "HOTA_at_50": hota["HOTA_at_50"],
            "MOTA": clear["MOTA"],
            "MOTP": clear["MOTP"],
            "IDF1": ident["IDF1"],
            "IDSW": clear["IDSW"],
            "Frag": clear["Frag"],
            "FP": clear["FP"],
            "FN": clear["FN"],
            "geom_identity_err_50": round(geom_err_50, 12),
            "hota_alpha_curve": hota["hota_alpha_curve"],
            "alphas": hota["alphas"],
        }

    bdd_real_triangulation = _historical_reference(Path(__file__).resolve().parents[2])

    sw = scenario_results["single_mid_id_swap"]
    fr = scenario_results["frequent_fragmentation"]
    jt = scenario_results["box_loc_jitter"]
    return {
        "schema_version": "mot_metrics_verifier_v2",
        "sequence_spec": {
            "num_frames": num_frames,
            "num_agents": 6,
            "total_gt_detections": num_frames * 6,
            "num_hota_alphas": 19,
            "clear_idf1_iou_threshold": 0.50,
        },
        "scenarios": scenario_results,
        "real_bdd100k_triangulation": bdd_real_triangulation,
        "summary": {
            "perfect_hota": scenario_results["perfect_oracle"]["HOTA"],
            "max_geom_identity_err": max(v["geom_identity_err_50"] for v in scenario_results.values()),
            "swap_mota_drop_pp": round((1.0 - sw["MOTA"]) * 100.0, 2),
            "swap_assa_drop_pp": round((1.0 - sw["AssA"]) * 100.0, 2),
            "swap_idf1_drop_pp": round((1.0 - sw["IDF1"]) * 100.0, 2),
            "frag_mota": fr["MOTA"],
            "frag_assa": fr["AssA"],
            "frag_hota": fr["HOTA"],
            "jitter_mota": jt["MOTA"],
            "jitter_idf1": jt["IDF1"],
            "jitter_hota": jt["HOTA"],
            "jitter_loca": jt["LocA"],
        },
    }
