"""Deep Real-Data BDD100K Mechanistic & Traffic-Density Diagnostics (RTX A6000 Phase 0B).

Mines four quantitative mechanistic insights directly from the immutable Phase 0B RTX A6000
handoff (``research_handoff/v2_1_phase0b_20261204/``):
  1. **Official Keep-FP / Drop-FP Oracle Error Decomposition**: Separates achieved HOTA,
     pure association headroom (C1 keep-FP - real tracker), false-positive penalty (C2 - C1),
     and detector-ceiling loss (1 - C2) for HUMAN, VEHICLE, and DET-WEIGHTED overall.
  2. **Per-Class & Small/Medium/Large Scale AP50 Breakdown**: Exact pycocotools AP50/AR100
     by road-user category and scale from ``e07_bdd_det_ap.json``, quantifying the small-object
     collapse and COCO->BDD ``rider`` taxonomy gap.
  3. **Mechanistic Prior-Shift Rescue Across 6 Paired Models**: Extracts online pair acceptance
     rate, false-rejection count, and spurious new-track spawn rate before vs. after analytical
     ``logit - log(pos_weight)`` calibration across all 6 G2 paired arms.
  4. **100-Sequence Traffic-Density Quartile Audit (Sparse -> Congested)**: Partitions all 100
     BDD100K dev sequences into 4 equal-count traffic-density quartiles (Q1..Q4 by GT object
     volume) and tracks recall, HOTA, and prior-shift calibration gain across congestion levels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_PAIRS = (
    ("D1 BCE Full", "e03-d1-bce-full-raw", "e03-d1-bce-full-corrected"),
    ("D1 BCE Selective", "e03-d1-bce-selective-raw", "e03-d1-bce-selective-corrected"),
    ("D1 Rank Full", "e03-d1-rank-full-raw", "e03-d1-rank-full-corrected"),
    ("D1 Rank Selective", "e03-d1-rank-selective-raw", "e03-d1-rank-selective-corrected"),
    ("V2 Win Full", "e04-v2-window-full-raw", "e04-v2-window-full-corrected"),
    ("V2 Win Selective", "e04-v2-window-selective-raw", "e04-v2-window-selective-corrected"),
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_bdd_deep_diagnostics(repo_root: str | Path = ".") -> dict[str, Any]:
    """Run deep mechanistic, scale-AP, Oracle-decomposition & traffic-density audit on real BDD100K."""
    root = Path(repo_root).resolve()
    handoff = root / "research_handoff/v2_1_phase0b_20261204"
    arms_dir = handoff / "metrics/arms"

    # 1. Official Oracle Error Decomposition (Detector Ceiling vs Association Headroom vs FP)
    c1_sum = _read_json(handoff / "e06_oracle/C1_real_det_oracle_id_keep_fp.mot.json")["summary"]
    c2_sum = _read_json(handoff / "e06_oracle/C2_real_det_oracle_id_drop_fp.mot.json")["summary"]
    oracle_proxy = _read_json(handoff / "e06_oracle/oracle_summary.json")["arms"]

    arms_28 = {a["arm"]: a for a in _read_json(handoff / "exports/ARMS_28.json")}
    ref_full = arms_28["e02-full-heuristic"]
    ref_iou = arms_28["e02-no-appearance-iou"]
    ref_mot = arms_28["e05-uncertainty-motion-recovery"]

    oracle_decomp: dict[str, dict[str, Any]] = {}
    for group, arm_key, mot_key in (
        ("HUMAN", "HUMAN_HOTA", "HOTA_HUMAN"),
        ("VEHICLE", "VEHICLE_HOTA", "HOTA_VEHICLE"),
        ("DET_WEIGHTED", "cls_comb_det_av_HOTA", "HOTA_DETECTION_WEIGHTED"),
    ):
        real_full = float(ref_full[arm_key])
        real_iou = float(ref_iou[arm_key])
        real_mot = float(ref_mot[arm_key])
        c1_val = float(c1_sum[mot_key])
        c2_val = float(c2_sum[mot_key])
        assoc_gap = max(0.0, c1_val - real_full)
        fp_gap = max(0.0, c2_val - c1_val)
        det_gap = max(0.0, 1.0 - c2_val)
        total_err = max(1e-6, 1.0 - real_full)
        oracle_decomp[group] = {
            "real_full_heuristic_hota": round(real_full, 4),
            "real_motion_recovery_hota": round(real_mot, 4),
            "real_no_appearance_iou_hota": round(real_iou, 4),
            "oracle_c1_keep_fp_hota": round(c1_val, 4),
            "oracle_c2_drop_fp_hota": round(c2_val, 4),
            "association_headroom_c1_minus_full": round(assoc_gap, 4),
            "fp_penalty_c2_minus_c1": round(fp_gap, 4),
            "detector_ceiling_loss_1_minus_c2": round(det_gap, 4),
            "detector_share_of_total_error_pct": round((det_gap / total_err) * 100.0, 1),
            "association_share_of_total_error_pct": round((assoc_gap / total_err) * 100.0, 1),
        }

    # 2. Real Per-Class & Small/Medium/Large Scale AP50 Breakdown (E07)
    e07 = _read_json(handoff / "audits/e07_bdd_det_ap.json")
    per_cls = e07.get("per_class") or {}
    scale_rows: list[dict[str, Any]] = []
    for cls_name in ("car", "bus", "truck", "pedestrian", "bicycle", "motorcycle", "rider", "traffic light"):
        entry = per_cls.get(cls_name)
        if not entry:
            continue
        all_m = entry.get("all") or {}
        sm_m = entry.get("small") or {}
        md_m = entry.get("medium") or {}
        lg_m = entry.get("large") or {}
        scale_rows.append(
            {
                "class_name": cls_name,
                "gt_count": int(all_m.get("gt_count") or 0),
                "ap50_all": round(float(all_m["AP50"]), 4) if all_m.get("AP50") is not None else None,
                "ap50_95_all": round(float(all_m["AP50_95"]), 4) if all_m.get("AP50_95") is not None else None,
                "ar100_all": round(float(all_m["AR100"]), 4) if all_m.get("AR100") is not None else None,
                "ap50_small": round(float(sm_m["AP50"]), 4) if sm_m.get("AP50") is not None else None,
                "ap50_medium": round(float(md_m["AP50"]), 4) if md_m.get("AP50") is not None else None,
                "ap50_large": round(float(lg_m["AP50"]), 4) if lg_m.get("AP50") is not None else None,
                "small_gt_count": int(sm_m.get("gt_count") or 0),
                "supported_by_coco": cls_name not in set((e07.get("class_index_audit") or {}).get("unsupported_classes_in_class_space") or []),
            }
        )

    # 3. Mechanistic Prior-Shift Rescue Across All 6 Real Paired A6000 Arms
    mechanistic_pairs: list[dict[str, Any]] = []
    for label, raw_id, cal_id in CALIBRATION_PAIRS:
        rt_raw = _read_json(arms_dir / raw_id / f"{raw_id}.tracks.runtime.json")
        rt_cal = _read_json(arms_dir / cal_id / f"{cal_id}.tracks.runtime.json")
        td_raw = rt_raw.get("temporal_diagnostics") or {}
        td_cal = rt_cal.get("temporal_diagnostics") or {}
        rej_raw = int(td_raw.get("rejected_pairs") or 0)
        rej_cal = int(td_cal.get("rejected_pairs") or 0)
        nt_raw = int(td_raw.get("new_tracks") or 0)
        nt_cal = int(td_cal.get("new_tracks") or 0)
        mechanistic_pairs.append(
            {
                "label": label,
                "raw_arm": raw_id,
                "corrected_arm": cal_id,
                "raw_accept_rate": round(float(td_raw.get("accept_rate") or 0.0), 4),
                "corrected_accept_rate": round(float(td_cal.get("accept_rate") or 0.0), 4),
                "accept_rate_gain_pp": round((float(td_cal.get("accept_rate") or 0.0) - float(td_raw.get("accept_rate") or 0.0)) * 100.0, 2),
                "raw_rejected_pairs": rej_raw,
                "corrected_rejected_pairs": rej_cal,
                "rejected_pairs_reduction_pct": round((1.0 - rej_cal / max(1, rej_raw)) * 100.0, 1),
                "raw_new_tracks": nt_raw,
                "corrected_new_tracks": nt_cal,
                "new_tracks_reduction_pct": round((1.0 - nt_cal / max(1, nt_raw)) * 100.0, 1),
                "raw_missing_query_pairs": int(td_raw.get("missing_query_pairs") or 0),
                "corrected_missing_query_pairs": int(td_cal.get("missing_query_pairs") or 0),
                "delta_human_hota": round(float(arms_28[cal_id]["HUMAN_HOTA"]) - float(arms_28[raw_id]["HUMAN_HOTA"]), 4),
                "delta_vehicle_hota": round(float(arms_28[cal_id]["VEHICLE_HOTA"]) - float(arms_28[raw_id]["VEHICLE_HOTA"]), 4),
            }
        )

    # 4. Real 100-Sequence Traffic-Density Quartile Stratification (Sparse Q1 -> Congested Q4)
    e01b = _read_json(handoff / "audits/e01b_cache_audit_dev.json")["by_sequence"]
    per_seq_arms: dict[str, dict[str, Any]] = {}
    for arm_id in (
        "e02-full-heuristic",
        "e02-no-appearance-iou",
        "e03-d1-bce-full-raw",
        "e03-d1-bce-full-corrected",
        "e05-uncertainty-motion-recovery",
    ):
        per_seq_arms[arm_id] = _read_json(arms_dir / arm_id / f"{arm_id}.mot.json").get("per_sequence") or {}

    seq_sorted = sorted(e01b.keys(), key=lambda s: int(e01b[s]["gt_count"]))
    n_seq = len(seq_sorted)
    q_size = max(1, n_seq // 4)
    q_labels = (
        "Q1 Sparse Traffic",
        "Q2 Moderate Urban",
        "Q3 Dense Arterial",
        "Q4 Extreme Congestion",
    )
    density_quartiles: list[dict[str, Any]] = []
    for q_idx in range(4):
        lo = q_idx * q_size
        hi = n_seq if q_idx == 3 else (q_idx + 1) * q_size
        bucket = seq_sorted[lo:hi]
        gt_counts = [int(e01b[s]["gt_count"]) for s in bucket]
        rec_all = [float(e01b[s]["standard_detector_recall_at_iou"]) for s in bucket]
        rec_hi = [float(e01b[s]["high_conf_true_recall"]) for s in bucket]

        def _mean_hota(arm_id: str, grp: str) -> float:
            vals = []
            ps = per_seq_arms[arm_id]
            for s in bucket:
                g_row = (ps.get(s) or {}).get(grp) or {}
                if g_row.get("support_status") == "GT_PRESENT" and g_row.get("HOTA") is not None:
                    vals.append(float(g_row["HOTA"]))
            return float(np.mean(vals)) if vals else 0.0

        veh_full = _mean_hota("e02-full-heuristic", "VEHICLE")
        veh_iou = _mean_hota("e02-no-appearance-iou", "VEHICLE")
        hum_full = _mean_hota("e02-full-heuristic", "HUMAN")
        hum_mot = _mean_hota("e05-uncertainty-motion-recovery", "HUMAN")
        veh_raw = _mean_hota("e03-d1-bce-full-raw", "VEHICLE")
        veh_cal = _mean_hota("e03-d1-bce-full-corrected", "VEHICLE")
        hum_raw = _mean_hota("e03-d1-bce-full-raw", "HUMAN")
        hum_cal = _mean_hota("e03-d1-bce-full-corrected", "HUMAN")

        density_quartiles.append(
            {
                "quartile": f"Q{q_idx + 1}",
                "label": q_labels[q_idx],
                "n_sequences": len(bucket),
                "gt_boxes_range": [min(gt_counts), max(gt_counts)],
                "mean_gt_boxes_per_seq": round(float(np.mean(gt_counts)), 1),
                "mean_det_recall_all": round(float(np.mean(rec_all)), 4),
                "mean_det_recall_high": round(float(np.mean(rec_hi)), 4),
                "vehicle_hota_full": round(veh_full, 4),
                "vehicle_hota_iou": round(veh_iou, 4),
                "human_hota_full": round(hum_full, 4),
                "human_hota_motion_rec": round(hum_mot, 4),
                "prior_calib_vehicle_gain": round(veh_cal - veh_raw, 4),
                "prior_calib_human_gain": round(hum_cal - hum_raw, 4),
            }
        )

    return {
        "protocol": "drivesense-bdd100k-deep-diagnostics-v1",
        "oracle_error_decomposition": oracle_decomp,
        "oracle_proxy_summary": {
            "A_real_det_real_tracker_mota_proxy": round(float(oracle_proxy["A_real_det_real_tracker"]["proxy_metrics"]["mota_proxy"]), 4),
            "B_gt_boxes_real_tracker_mota_proxy": round(float(oracle_proxy["B_gt_boxes_real_tracker"]["proxy_metrics"]["mota_proxy"]), 4),
            "C1_keep_fp_oracle_mota_proxy": round(float(oracle_proxy["C1_real_det_oracle_id_keep_fp"]["proxy_metrics"]["mota_proxy"]), 4),
            "C2_drop_fp_oracle_mota_proxy": round(float(oracle_proxy["C2_real_det_oracle_id_drop_fp"]["proxy_metrics"]["mota_proxy"]), 4),
        },
        "per_class_scale_ap50": scale_rows,
        "prior_shift_mechanistic_pairs": mechanistic_pairs,
        "traffic_density_quartiles": density_quartiles,
        "key_takeaways": {
            "human_detector_error_share_pct": oracle_decomp["HUMAN"]["detector_share_of_total_error_pct"],
            "vehicle_detector_error_share_pct": oracle_decomp["VEHICLE"]["detector_share_of_total_error_pct"],
            "max_false_rejection_cut_pct": max(p["rejected_pairs_reduction_pct"] for p in mechanistic_pairs),
            "max_spurious_track_spawn_cut_pct": max(p["new_tracks_reduction_pct"] for p in mechanistic_pairs),
            "q1_vs_q4_vehicle_hota_drop": round(
                density_quartiles[0]["vehicle_hota_full"] - density_quartiles[3]["vehicle_hota_full"], 4
            ),
        },
    }


__all__ = ["run_bdd_deep_diagnostics"]
