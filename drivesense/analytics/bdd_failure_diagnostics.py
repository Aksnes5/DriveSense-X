"""Real RTX A6000 BDD100K Per-Sequence Failure-Mode & Occlusion Root-Cause Diagnostics.

Reads immutable RTX A6000 Phase 0B artifacts in ``research_handoff/v2_1_phase0b_20261204/``:
  1. ``audits/e01b_cache_audit_dev.json`` (220,558 GT boxes across 100 BDD100K dev sequences):
     - Occlusion-stratified recall (occluded vs. unoccluded; 69.4% of GT boxes are occluded).
     - Empirical detector confidence-bin precision curve across 241,951 real YOLO11n detections.
     - Consecutive miss-streak distributions showing how low-confidence cascade cuts p95 miss gaps.
  2. Per-sequence official TrackEval ``*.mot.json`` across all 100 real BDD100K sequences for
     flagship arms (Full, Cap-2, Pure IoU, D1-BCE Raw/Corrected, V2-Window, Motion Recovery):
     - Cross-sequence Pearson & Spearman correlation between detector recall and tracking HOTA.
     - Exact per-sequence win / tie / loss distribution & top-5 rescued videos under prior-shift
       calibration (``e03-d1-bce-full-raw`` -> ``e03-d1-bce-full-corrected``) and motion recovery.
     - Per-sequence tail-failure profile (worst-decile vs. median vs. best-decile sequences).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

DEFAULT_HANDOFF_REL = Path("research_handoff/v2_1_phase0b_20261204")

FLAGSHIP_MOT_ARMS = (
    "e02-full-heuristic",
    "e02-cap2-uncertainty",
    "e02-no-appearance-iou",
    "e02-no-appearance-heuristic",
    "e03-d1-bce-full-raw",
    "e03-d1-bce-full-corrected",
    "e04-v2-window-selective-corrected",
    "e05-ambiguity-motion-recovery",
    "e05-uncertainty-motion-recovery",
)


def _load_arm_per_seq(handoff: Path, arm: str) -> dict[str, dict[str, Any]]:
    path = handoff / "metrics" / "arms" / arm / f"{arm}.mot.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("per_sequence") or {}


def _paired_seq_comparison(
    ctrl_ps: dict[str, dict[str, Any]],
    trt_ps: dict[str, dict[str, Any]],
    *,
    group: str = "HUMAN",
    metric: str = "HOTA",
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute exact 100-sequence win/tie/loss, delta percentiles, and top-5 rescued sequences."""
    common = sorted(set(ctrl_ps.keys()) & set(trt_ps.keys()))
    deltas: list[tuple[str, float, float, float, int]] = []
    wins = ties = losses = 0

    for seq in common:
        c_grp = ctrl_ps[seq].get(group) or {}
        t_grp = trt_ps[seq].get(group) or {}
        if c_grp.get("support_status") != "GT_PRESENT":
            continue
        c_val = c_grp.get(metric)
        t_val = t_grp.get(metric)
        if c_val is None or t_val is None:
            continue
        d = float(t_val) - float(c_val)
        gt_n = int(c_grp.get("GT_Dets", 0))
        deltas.append((seq, float(c_val), float(t_val), d, gt_n))
        if d > eps:
            wins += 1
        elif d < -eps:
            losses += 1
        else:
            ties += 1

    arr = np.asarray([row[3] for row in deltas], dtype=np.float64)
    deltas_sorted = sorted(deltas, key=lambda r: r[3], reverse=True)
    top_gains = [
        {
            "sequence": r[0],
            "control": round(r[1], 4),
            "treatment": round(r[2], 4),
            "delta": round(r[3], 4),
            "gt_dets": r[4],
        }
        for r in deltas_sorted[:5]
    ]
    worst_drops = [
        {
            "sequence": r[0],
            "control": round(r[1], 4),
            "treatment": round(r[2], 4),
            "delta": round(r[3], 4),
            "gt_dets": r[4],
        }
        for r in deltas_sorted[-3:][::-1]
    ]

    return {
        "group": group,
        "metric": metric,
        "supported_sequences": len(deltas),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_rate_among_non_ties": round(wins / max(1, wins + losses), 4),
        "mean_delta": round(float(np.mean(arr)), 4) if len(arr) else 0.0,
        "median_delta": round(float(np.median(arr)), 4) if len(arr) else 0.0,
        "p90_delta": round(float(np.percentile(arr, 90)), 4) if len(arr) else 0.0,
        "p10_delta": round(float(np.percentile(arr, 10)), 4) if len(arr) else 0.0,
        "top_5_gains": top_gains,
        "bottom_3_changes": worst_drops,
    }


def run_bdd_failure_diagnostics(repo_root: str | Path = ".") -> dict[str, Any]:
    """Run real-data root-cause failure diagnostics over 100 BDD100K RTX A6000 sequences."""
    root = Path(repo_root).resolve()
    handoff = root / DEFAULT_HANDOFF_REL
    ca_path = handoff / "audits" / "e01b_cache_audit_dev.json"
    if not ca_path.is_file():
        raise FileNotFoundError(f"Real BDD100K cache audit not found: {ca_path}")

    ca = json.loads(ca_path.read_text(encoding="utf-8"))

    # 1. Occlusion stratification (real 220,558 GT boxes)
    occ = ca["by_occlusion"]["occluded"]
    unocc = ca["by_occlusion"]["unoccluded"]
    total_gt = int(occ["gt_count"]) + int(unocc["gt_count"])
    occlusion_stratification = {
        "total_gt_boxes": total_gt,
        "occluded_gt_fraction": round(int(occ["gt_count"]) / max(1, total_gt), 4),
        "occluded": {
            "gt_count": int(occ["gt_count"]),
            "high_conf_recall": round(float(occ["high_conf_true_recall"]), 4),
            "low_conf_gain": round(float(occ["low_conf_recovered_recall_gain"]), 4),
            "all_conf_recall": round(float(occ["standard_detector_recall_at_iou"]), 4),
        },
        "unoccluded": {
            "gt_count": int(unocc["gt_count"]),
            "high_conf_recall": round(float(unocc["high_conf_true_recall"]), 4),
            "low_conf_gain": round(float(unocc["low_conf_recovered_recall_gain"]), 4),
            "all_conf_recall": round(float(unocc["standard_detector_recall_at_iou"]), 4),
        },
        "occlusion_high_conf_recall_drop_pp": round(
            (float(unocc["high_conf_true_recall"]) - float(occ["high_conf_true_recall"])) * 100.0, 2
        ),
        "occlusion_all_conf_recall_drop_pp": round(
            (float(unocc["standard_detector_recall_at_iou"]) - float(occ["standard_detector_recall_at_iou"])) * 100.0, 2
        ),
    }

    # 2. Empirical confidence-bin reliability curve (241,951 real YOLO11n detections)
    bin_order = ["[0.10,0.20)", "[0.20,0.30)", "[0.30,0.45)", "[0.45,0.60)", "[0.60,0.80)", "[0.80,1.00)"]
    midpoints = {"[0.10,0.20)": 0.15, "[0.20,0.30)": 0.25, "[0.30,0.45)": 0.375,
                 "[0.45,0.60)": 0.525, "[0.60,0.80)": 0.70, "[0.80,1.00)": 0.90}
    conf_bins_raw = ca.get("confidence_bins") or {}
    confidence_curve: list[dict[str, Any]] = []
    cum_det = 0
    cum_tp = 0
    for bname in reversed(bin_order):
        if bname not in conf_bins_raw:
            continue
        b = conf_bins_raw[bname]
        cum_det += int(b["detections"])
        cum_tp += int(b["matched_tp"])
        confidence_curve.append(
            {
                "bin": bname,
                "midpoint": midpoints[bname],
                "detections": int(b["detections"]),
                "matched_tp": int(b["matched_tp"]),
                "bin_precision": round(float(b["precision"]), 4),
                "cumulative_detections_above": cum_det,
                "cumulative_tp_above": cum_tp,
                "cumulative_precision_above": round(cum_tp / max(1, cum_det), 4),
                "cumulative_recall_above": round(cum_tp / max(1, total_gt), 4),
            }
        )
    confidence_curve.reverse()

    # 3. Consecutive miss streaks (real occlusion/dropout gap durations)
    ms = ca["consecutive_miss_streaks"]
    miss_streaks = {
        "high_conf_mean_frames": round(float(ms["high_conf"]["mean"]), 2),
        "high_conf_p50_frames": float(ms["high_conf"]["p50"]),
        "high_conf_p95_frames": float(ms["high_conf"]["p95"]),
        "high_conf_ge5_count": int(ms["high_conf"]["ge_5_frames"]),
        "all_conf_mean_frames": round(float(ms["all_conf"]["mean"]), 2),
        "all_conf_p50_frames": float(ms["all_conf"]["p50"]),
        "all_conf_p95_frames": float(ms["all_conf"]["p95"]),
        "all_conf_ge5_count": int(ms["all_conf"]["ge_5_frames"]),
        "mean_streak_reduction_pct": round(
            (1.0 - float(ms["all_conf"]["mean"]) / max(1e-6, float(ms["high_conf"]["mean"]))) * 100.0, 2
        ),
        "p95_streak_reduction_pct": round(
            (1.0 - float(ms["all_conf"]["p95"]) / max(1e-6, float(ms["high_conf"]["p95"]))) * 100.0, 2
        ),
        "human_high_conf_p95_frames": float(ms["high_conf_by_group"]["HUMAN"]["p95"]),
        "vehicle_high_conf_p95_frames": float(ms["high_conf_by_group"]["VEHICLE"]["p95"]),
    }

    # 4. Cross-sequence root-cause correlation: Detector Recall vs. Official TrackEval HOTA
    by_seq_det = ca["by_sequence"]
    per_arm_ps = {arm: _load_arm_per_seq(handoff, arm) for arm in FLAGSHIP_MOT_ARMS}
    full_ps = per_arm_ps["e02-full-heuristic"]

    seq_scatter: list[dict[str, Any]] = []
    det_recs_v, veh_hotas, det_recs_h, hum_hotas, veh_idsws = [], [], [], [], []
    for seq_id in sorted(by_seq_det.keys()):
        d_row = by_seq_det[seq_id]
        m_row = full_ps.get(seq_id) or {}
        v_m = m_row.get("VEHICLE") or {}
        h_m = m_row.get("HUMAN") or {}
        det_rec = float(d_row["standard_detector_recall_at_iou"])
        hi_rec = float(d_row["high_conf_true_recall"])
        gt_cnt = int(d_row["gt_count"])

        v_hota = float(v_m["HOTA"]) if v_m.get("support_status") == "GT_PRESENT" else None
        h_hota = float(h_m["HOTA"]) if h_m.get("support_status") == "GT_PRESENT" else None
        v_idsw = int(v_m.get("IDSW", 0)) if v_m.get("support_status") == "GT_PRESENT" else 0

        if v_hota is not None:
            det_recs_v.append(det_rec)
            veh_hotas.append(v_hota)
            veh_idsws.append(v_idsw)
        if h_hota is not None:
            det_recs_h.append(det_rec)
            hum_hotas.append(h_hota)

        seq_scatter.append(
            {
                "sequence": seq_id,
                "gt_count": gt_cnt,
                "det_recall_all": round(det_rec, 4),
                "det_recall_high": round(hi_rec, 4),
                "low_conf_gain": round(float(d_row["low_conf_recovered_recall_gain"]), 4),
                "vehicle_hota": round(v_hota, 4) if v_hota is not None else None,
                "human_hota": round(h_hota, 4) if h_hota is not None else None,
                "vehicle_idsw": v_idsw,
            }
        )

    r_veh_p, p_veh_p = pearsonr(det_recs_v, veh_hotas)
    r_veh_s, p_veh_s = spearmanr(det_recs_v, veh_hotas)
    r_hum_p, p_hum_p = pearsonr(det_recs_h, hum_hotas)
    r_hum_s, p_hum_s = spearmanr(det_recs_h, hum_hotas)

    # Hardest vs easiest sequences by detector recall
    sorted_by_rec = sorted(seq_scatter, key=lambda x: x["det_recall_all"])
    decile_n = max(1, len(sorted_by_rec) // 10)
    worst_decile = sorted_by_rec[:decile_n]
    best_decile = sorted_by_rec[-decile_n:]
    worst_v_hota = float(np.mean([x["vehicle_hota"] for x in worst_decile if x["vehicle_hota"] is not None]))
    best_v_hota = float(np.mean([x["vehicle_hota"] for x in best_decile if x["vehicle_hota"] is not None]))

    # 5. Per-sequence paired comparisons across 100 real BDD100K sequences
    paired_cal_human = _paired_seq_comparison(
        per_arm_ps["e03-d1-bce-full-raw"],
        per_arm_ps["e03-d1-bce-full-corrected"],
        group="HUMAN",
        metric="HOTA",
    )
    paired_cal_vehicle = _paired_seq_comparison(
        per_arm_ps["e03-d1-bce-full-raw"],
        per_arm_ps["e03-d1-bce-full-corrected"],
        group="VEHICLE",
        metric="HOTA",
    )
    paired_motion_human = _paired_seq_comparison(
        per_arm_ps["e02-full-heuristic"],
        per_arm_ps["e05-uncertainty-motion-recovery"],
        group="HUMAN",
        metric="HOTA",
    )
    paired_iou_vs_full = _paired_seq_comparison(
        per_arm_ps["e02-full-heuristic"],
        per_arm_ps["e02-no-appearance-iou"],
        group="HUMAN",
        metric="HOTA",
    )

    return {
        "protocol": "drivesense-bdd100k-failure-diagnostics-v1",
        "sequences_audited": len(seq_scatter),
        "occlusion_stratification": occlusion_stratification,
        "confidence_reliability_curve": confidence_curve,
        "consecutive_miss_streaks": miss_streaks,
        "recall_hota_correlation": {
            "vehicle_n_sequences": len(det_recs_v),
            "vehicle_pearson_r": round(float(r_veh_p), 4),
            "vehicle_pearson_p": float(f"{p_veh_p:.3e}"),
            "vehicle_spearman_rho": round(float(r_veh_s), 4),
            "vehicle_spearman_p": float(f"{p_veh_s:.3e}"),
            "human_n_sequences": len(det_recs_h),
            "human_pearson_r": round(float(r_hum_p), 4),
            "human_pearson_p": float(f"{p_hum_p:.3e}"),
            "human_spearman_rho": round(float(r_hum_s), 4),
            "human_spearman_p": float(f"{p_hum_s:.3e}"),
            "bottom_decile_mean_vehicle_hota": round(worst_v_hota, 4),
            "top_decile_mean_vehicle_hota": round(best_v_hota, 4),
            "top_vs_bottom_decile_vehicle_hota_gap": round(best_v_hota - worst_v_hota, 4),
        },
        "paired_100seq_comparisons": {
            "d1_bce_prior_calibration_human": paired_cal_human,
            "d1_bce_prior_calibration_vehicle": paired_cal_vehicle,
            "motion_recovery_vs_full_human": paired_motion_human,
            "no_appearance_iou_vs_full_human": paired_iou_vs_full,
        },
        "hardest_5_sequences": sorted_by_rec[:5],
        "easiest_5_sequences": sorted_by_rec[-5:][::-1],
        "sequence_scatter": seq_scatter,
    }
