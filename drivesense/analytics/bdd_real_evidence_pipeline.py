"""Real RTX A6000 BDD100K Evidence Audit & Perception-to-Corridor Propagation Pipeline.

Reads the sealed, immutable RTX A6000 Phase 0B experimental artifacts directly from
``research_handoff/v2_1_phase0b_20261204/`` (28 real tracking arms over 20,030 BDD100K
development frames / 100 sequences, 3 verified prior-shift calibration sidecars, TrackEval
per-superclass summaries, standard BDD DET AP, and 4-arm Oracle decomposition) without
hardcoding or altering historical metrics.

Connects real GPU perception findings directly to downstream autonomous-driving and
smart-transportation metrics via Edie's generalized traffic-flow equations (``q = k * v_s``)
and stopping-distance / TTC kinematics.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..smart_transport.safety_surrogates import braking_stopping_distance
from ..smart_transport.traffic_flow import TrajectorySample, edie_traffic_state, summarize_perception_bias

DEFAULT_HANDOFF_REL = Path("research_handoff/v2_1_phase0b_20261204")


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float) -> float:
    if not 0 < p < 1:
        raise ValueError("Probability must be strictly between zero and one")
    return math.log(p) - math.log1p(-p)


def compute_prior_shift_curve(
    pos_weight: float = 0.06800523322564281,
    match_threshold: float = 0.50,
    n_points: int = 41,
) -> dict[str, Any]:
    """Compute exact weighted-BCE logit-shift distortion and zero-retraining Bayes correction.

    Under weighted binary cross-entropy with positive class weight ``w = pos_weight``, the
    Bayes-optimal logit satisfies ``z_w(x) = logit(P(y=1|x)) + log(w)``.  When ``w < 1``
    (e.g. ``w = 0.068``), ``log(w) = -2.688`` compresses true-match probabilities far below
    standard association thresholds (e.g. ``0.50``), causing widespread false rejections.
    Subtracting ``log(w)`` recovers the true posterior logit analytically with zero retraining.
    """
    w = float(pos_weight)
    if not math.isfinite(w) or w <= 0:
        raise ValueError("A finite positive class weight is required")
    log_w = math.log(w)
    ps = np.linspace(0.02, 0.98, max(5, int(n_points)))
    curve: list[dict[str, float]] = []
    for p_true in ps:
        z_true = _logit(float(p_true))
        z_weighted = z_true + log_w
        p_raw = _sigmoid(z_weighted)
        p_corrected = _sigmoid(z_weighted - log_w)
        curve.append(
            {
                "true_posterior": round(float(p_true), 4),
                "raw_weighted_prob": round(float(p_raw), 4),
                "prior_corrected_prob": round(float(p_corrected), 4),
                "logit_shift": round(float(log_w), 4),
            }
        )

    # Effective true posterior threshold implicitly imposed when raw sigmoid is thresholded
    effective_raw_thresh_logit = _logit(match_threshold) - log_w
    effective_raw_true_prob_needed = _sigmoid(effective_raw_thresh_logit)

    # Example true match at p_true = 0.80
    p80_raw = _sigmoid(_logit(0.80) + log_w)
    p80_corr = _sigmoid(_logit(0.80))

    return {
        "pos_weight": float(w),
        "log_pos_weight": round(float(log_w), 6),
        "logit_correction_delta": round(float(-log_w), 6),
        "match_threshold": float(match_threshold),
        "effective_true_posterior_required_without_correction": round(float(effective_raw_true_prob_needed), 4),
        "example_true_match_p80_raw": round(float(p80_raw), 4),
        "example_true_match_p80_corrected": round(float(p80_corr), 4),
        "curve": curve,
    }


def compute_pareto_frontier(
    arms: list[dict[str, Any]],
    cost_key: str = "encoded_crops",
    quality_key: str = "HUMAN_HOTA",
) -> list[dict[str, Any]]:
    """Compute exact 2D Pareto-optimal frontier (minimize ``cost_key``, maximize ``quality_key``)."""
    valid = [
        a for a in arms
        if a.get(cost_key) is not None and a.get(quality_key) is not None
    ]
    # Sort ascending by cost, then descending by quality
    valid.sort(key=lambda r: (float(r[cost_key]), -float(r[quality_key])))
    frontier: list[dict[str, Any]] = []
    best_q = -float("inf")
    for row in valid:
        q = float(row[quality_key])
        if q > best_q + 1e-12:
            best_q = q
            frontier.append(
                {
                    "arm": row["arm"],
                    cost_key: float(row[cost_key]),
                    quality_key: round(q, 6),
                    "VEHICLE_HOTA": round(float(row.get("VEHICLE_HOTA", 0.0)), 6),
                    "DET_WEIGHTED_HOTA": round(float(row.get("cls_comb_det_av_HOTA", 0.0)), 6),
                    "p95_ms": row.get("p95_ms"),
                    "scheduler": row.get("scheduler"),
                    "association": row.get("association"),
                }
            )
    return frontier


def _enrich_arm_with_runtime(arm: dict[str, Any], handoff_root: Path) -> dict[str, Any]:
    """Attach real A6000 per-frame latency and VRAM telemetry from each arm's runtime JSON."""
    out = dict(arm)
    arm_name = str(arm.get("arm", ""))
    rt_path = handoff_root / "metrics" / "arms" / arm_name / f"{arm_name}.tracks.runtime.json"
    if rt_path.is_file():
        rt = json.loads(rt_path.read_text(encoding="utf-8"))
        pf = rt.get("per_frame_excluding_acquisition_latency") or {}
        tr = rt.get("tracking_latency") or {}
        fc = rt.get("frame_counts") or {}
        count = pf.get("count") if pf.get("count") is not None else fc.get("processed")
        out["frames_evaluated"] = int(count) if count is not None else None
        out["mean_ms"] = round(float(pf["mean_ms"]), 3) if pf.get("mean_ms") is not None else None
        out["p50_ms"] = round(float(pf["p50_ms"]), 3) if pf.get("p50_ms") is not None else None
        out["p95_ms"] = round(float(pf["p95_ms"]), 3) if pf.get("p95_ms") is not None else None
        out["p99_ms"] = round(float(pf["p99_ms"]), 3) if pf.get("p99_ms") is not None else None
        out["tracking_p95_ms"] = round(float(tr["p95_ms"]), 3) if tr.get("p95_ms") is not None else None
        out["peak_vram_mb"] = round(float(rt["peak_torch_vram_mb"]), 1) if rt.get("peak_torch_vram_mb") is not None else None
        out["backbone_forwards"] = int(rt.get("appearance_backbone_forwards") or 0)
        out["effective_fps"] = round(1000.0 / float(pf["mean_ms"]), 2) if pf.get("mean_ms") else None
    else:
        out["frames_evaluated"] = None
        out["mean_ms"] = None
        out["p50_ms"] = None
        out["p95_ms"] = None
        out["p99_ms"] = None
        out["tracking_p95_ms"] = None
        out["peak_vram_mb"] = None
        out["backbone_forwards"] = None
        out["effective_fps"] = None
    return out


def propagate_bdd_perception_to_corridor_flow(
    overall_recall: float,
    high_conf_recall: float,
    human_recall: float,
    vehicle_recall: float,
    small_object_recall: float,
    full_p95_ms: float | None,
    selective_p95_ms: float | None,
    no_app_p95_ms: float | None,
    seed: int = 42,
) -> dict[str, Any]:
    """Propagate real RTX A6000 BDD100K detection recall & latency into urban corridor flow and safety.

    Uses Edie's generalized definitions (``q = k * v_s``) on a 400 m, 60 s arterial segment
    to quantify how real YOLO11n detection recall limits downstream traffic density/flow
    sensing, how low-confidence ByteTrack cascade reduces Edie density bias, and how
    on-demand visual scheduling reduces braking-distance latency margin at 50 km/h.
    """
    recalls = (overall_recall, high_conf_recall, human_recall, vehicle_recall, small_object_recall)
    latencies = (full_p95_ms, selective_p95_ms, no_app_p95_ms)
    if any(not 0 <= value <= 1 for value in recalls):
        raise ValueError("Recall must be in [0, 1]")
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in latencies):
        raise ValueError("Expected finite nonnegative P95 latency or missing telemetry")
    rng = np.random.default_rng(seed)
    dt = 0.2
    horizon_s = 60.0
    length_m = 400.0
    n_steps = int(horizon_s / dt)

    # Generate clean ground-truth corridor trajectories (36 vehicles cruising ~11-14 m/s)
    gt_samples: list[TrajectorySample] = []
    n_vehicles = 36
    for vid in range(n_vehicles):
        t_enter = float(vid * 1.45)
        speed = float(11.5 + rng.uniform(-1.5, 2.5))
        lane_y = float(1.75 if vid % 2 == 0 else 5.25)
        for step in range(n_steps):
            t = step * dt
            if t < t_enter:
                continue
            x = (t - t_enter) * speed
            if x > length_m:
                break
            gt_samples.append(
                TrajectorySample(
                    track_id=vid + 1,
                    class_id=2,
                    timestamp=t,
                    x_m=x,
                    y_m=lane_y,
                    speed_mps=speed,
                )
            )

    gt_edie = edie_traffic_state(
        gt_samples,
        x_min_m=0.0,
        x_max_m=length_m,
        t_min_s=0.0,
        t_max_s=horizon_s,
        max_segment_dt_s=0.35,
    )

    # Common random numbers give the same exogenous visibility to each
    # scenario. Draw for every sample even if its track is hidden, so masks
    # remain nested as recall increases.
    sensor_rng = np.random.default_rng(seed + 1)
    track_draw = sensor_rng.random(n_vehicles)
    sample_draw = sensor_rng.random(len(gt_samples))

    def _subsample_by_recall(recall: float) -> dict[str, Any]:
        r = float(recall)
        threshold = math.sqrt(r)
        obs = [s for s, u in zip(gt_samples, sample_draw)
               if track_draw[s.track_id - 1] < threshold and u < threshold]
        est_edie = edie_traffic_state(
            obs,
            x_min_m=0.0,
            x_max_m=length_m,
            t_min_s=0.0,
            t_max_s=horizon_s,
            max_segment_dt_s=0.35,
        )
        bias = summarize_perception_bias(gt_edie, est_edie)
        return {
            "recall_used": round(r, 4),
            "true_density_vpkm": round(float(gt_edie.density_vpkm), 2),
            "observed_density_vpkm": round(float(est_edie.density_vpkm), 2),
            "density_rel_error_pct": round(float(bias["density_rel_error"]) * 100.0, 2),
            "true_flow_vph": round(float(gt_edie.flow_vph), 1),
            "observed_flow_vph": round(float(est_edie.flow_vph), 1),
            "flow_rel_error_pct": round(float(bias["flow_rel_error"]) * 100.0, 2),
            "observed_speed_kmh": round(float(est_edie.space_mean_speed_kmh), 2),
            "speed_rel_error_pct": round(float(bias["speed_rel_error"]) * 100.0, 2),
        }

    scenarios = {
        "high_conf_only_yolo11n": _subsample_by_recall(high_conf_recall),
        "low_conf_cascade_overall": _subsample_by_recall(overall_recall),
        "vehicle_class_yolo11n": _subsample_by_recall(vehicle_recall),
        "human_vru_yolo11n": _subsample_by_recall(human_recall),
        "small_distant_objects": _subsample_by_recall(small_object_recall),
        "upgraded_detector_target_85pct": _subsample_by_recall(0.85),
    }

    # Missing hardware telemetry cannot be replaced by a nominal latency.
    margin = None
    if None not in latencies:
        # Braking-distance safety margin impact from real A6000 P95 perception latency at 50 km/h (13.89 m/s)
        urban_speed_mps = 50.0 / 3.6
        base_reaction_s = 0.25
        d_full = braking_stopping_distance(urban_speed_mps, reaction_time_s=base_reaction_s + full_p95_ms / 1000.0)
        d_sel = braking_stopping_distance(urban_speed_mps, reaction_time_s=base_reaction_s + selective_p95_ms / 1000.0)
        d_iou = braking_stopping_distance(urban_speed_mps, reaction_time_s=base_reaction_s + no_app_p95_ms / 1000.0)
        margin = {
            "urban_speed_kmh": 50.0,
            "full_appearance_p95_ms": round(float(full_p95_ms), 2),
            "selective_p95_ms": round(float(selective_p95_ms), 2),
            "no_appearance_p95_ms": round(float(no_app_p95_ms), 2),
            "stopping_dist_full_m": round(float(d_full), 3),
            "stopping_dist_selective_m": round(float(d_sel), 3),
            "stopping_dist_no_app_m": round(float(d_iou), 3),
            "saved_stopping_margin_selective_vs_full_cm": round(float(d_full - d_sel) * 100.0, 1),
        }

    return {
        "corridor_length_m": length_m,
        "window_s": horizon_s,
        "gt_edie_identity_residual": round(
            abs(gt_edie.flow_vph - gt_edie.density_vpkm * gt_edie.space_mean_speed_kmh), 6
        ),
        "gt_density_vpkm": round(float(gt_edie.density_vpkm), 2),
        "gt_flow_vph": round(float(gt_edie.flow_vph), 1),
        "gt_space_mean_speed_kmh": round(float(gt_edie.space_mean_speed_kmh), 2),
        "recall_bias_propagation": scenarios,
        "low_conf_density_error_reduction_pp": round(
            abs(scenarios["high_conf_only_yolo11n"]["density_rel_error_pct"])
            - abs(scenarios["low_conf_cascade_overall"]["density_rel_error_pct"]),
            2,
        ),
        "latency_braking_margin_50kmh": margin,
        "simulation_seed": seed,
        "interpretation": "Synthetic corridor using measured recalls and paired visibility draws.",
    }


def run_bdd_real_evidence_audit(repo_root: str | Path = ".") -> dict[str, Any]:
    """Load, verify, and synthesize all real RTX A6000 Phase 0B BDD100K artifacts."""
    root = Path(repo_root).resolve()
    handoff = root / DEFAULT_HANDOFF_REL
    if not handoff.is_dir():
        raise FileNotFoundError(f"Real RTX A6000 handoff directory not found: {handoff}")

    raw_arms = json.loads((handoff / "exports/ARMS_28.json").read_text(encoding="utf-8"))
    arms = [_enrich_arm_with_runtime(a, handoff) for a in raw_arms]
    by_name = {a["arm"]: a for a in arms}

    if len(arms) != 28 or len(by_name) != len(arms):
        raise ValueError("Expected 28 distinct Phase 0B arms")

    adj = json.loads((handoff / "audits/e08_scientific_adjudication.json").read_text(encoding="utf-8"))
    det = json.loads((handoff / "audits/e07_bdd_det_ap.json").read_text(encoding="utf-8"))
    ca = json.loads((handoff / "audits/e01b_cache_audit_dev.json").read_text(encoding="utf-8"))

    # Verified calibration sidecars
    sidecars: dict[str, dict[str, Any]] = {}
    for sc_path in sorted((handoff / "sidecars").glob("*.json")):
        sidecars[sc_path.stem] = json.loads(sc_path.read_text(encoding="utf-8"))

    # Build 6 paired G2 prior-shift calibration comparisons
    pair_specs = [
        ("e03_d1_bce_full", "D1-BCE (Full)", "e03-d1-bce-full-raw", "e03-d1-bce-full-corrected", "d1-bce.prior.cal"),
        ("e03_d1_bce_selective", "D1-BCE (Selective)", "e03-d1-bce-selective-raw", "e03-d1-bce-selective-corrected", "d1-bce.prior.cal"),
        ("e03_d1_rank_full", "D1-Rank (Full)", "e03-d1-rank-full-raw", "e03-d1-rank-full-corrected", "d1-rank.prior.cal"),
        ("e03_d1_rank_selective", "D1-Rank (Selective)", "e03-d1-rank-selective-raw", "e03-d1-rank-selective-corrected", "d1-rank.prior.cal"),
        ("e04_v2_window_full", "V2-Window (Full)", "e04-v2-window-full-raw", "e04-v2-window-full-corrected", "temporal-window.prior.cal"),
        ("e04_v2_window_selective", "V2-Window (Selective)", "e04-v2-window-selective-raw", "e04-v2-window-selective-corrected", "temporal-window.prior.cal"),
    ]
    paired_ab = adj.get("paired_ab_statistics") or {}
    g2_pairs: list[dict[str, Any]] = []
    for pair_id, label, raw_k, corr_k, sc_key in pair_specs:
        r_arm = by_name[raw_k]
        c_arm = by_name[corr_k]
        ab = paired_ab.get(pair_id, {})
        boot_h = ab.get("HOTA_HUMAN_bootstrap") or {}
        boot_a = ab.get("AssA_HUMAN_bootstrap") or {}
        if sc_key not in sidecars:
            raise ValueError(f"Missing calibration sidecar: {sc_key}")
        weight = float(sidecars[sc_key]["positive_weight"])
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid calibration weight: {sc_key}")
        raw_crops = int(r_arm.get("encoded_crops") or 0)
        corr_crops = int(c_arm.get("encoded_crops") or 0)
        crop_red = (1.0 - corr_crops / raw_crops) * 100.0 if raw_crops > 0 else 0.0
        g2_pairs.append(
            {
                "pair_id": pair_id,
                "label": label,
                "raw_arm": raw_k,
                "corrected_arm": corr_k,
                "pos_weight": round(weight, 6),
                "logit_shift": round(-math.log(weight), 4),
                "raw_human_hota": round(float(r_arm["HUMAN_HOTA"]), 4),
                "corrected_human_hota": round(float(c_arm["HUMAN_HOTA"]), 4),
                "delta_human_hota": round(float(c_arm["HUMAN_HOTA"]) - float(r_arm["HUMAN_HOTA"]), 4),
                "raw_human_assa": round(float(r_arm["HUMAN_AssA"]), 4),
                "corrected_human_assa": round(float(c_arm["HUMAN_AssA"]), 4),
                "delta_human_assa": round(float(c_arm["HUMAN_AssA"]) - float(r_arm["HUMAN_AssA"]), 4),
                "raw_vehicle_hota": round(float(r_arm["VEHICLE_HOTA"]), 4),
                "corrected_vehicle_hota": round(float(c_arm["VEHICLE_HOTA"]), 4),
                "delta_vehicle_hota": round(float(c_arm["VEHICLE_HOTA"]) - float(r_arm["VEHICLE_HOTA"]), 4),
                "raw_crops": raw_crops,
                "corrected_crops": corr_crops,
                "crop_reduction_pct": round(float(crop_red), 2),
                "raw_p95_ms": r_arm.get("p95_ms"),
                "corrected_p95_ms": c_arm.get("p95_ms"),
                "hota_ci95_low": round(float(boot_h.get("ci95_low", 0.0)), 4) if boot_h.get("available") else None,
                "hota_ci95_high": round(float(boot_h.get("ci95_high", 0.0)), 4) if boot_h.get("available") else None,
                "assa_ci95_low": round(float(boot_a.get("ci95_low", 0.0)), 4) if boot_a.get("available") else None,
                "assa_ci95_high": round(float(boot_a.get("ci95_high", 0.0)), 4) if boot_a.get("available") else None,
                "statistically_valid": bool(boot_a.get("statistically_valid_for_gate", False)),
                "g2_passed": pair_id in (adj.get("gates", {}).get("G2", {}).get("passed_pairs") or []),
            }
        )

    # E05 Motion recovery paired comparisons
    motion_pairs: list[dict[str, Any]] = []
    for pair_id, label, base_k, trt_k in [
        ("e05_ambiguity_motion", "Ambiguity Selective (+Motion Recovery)", "e05-ambiguity-kalman", "e05-ambiguity-motion-recovery"),
        ("e05_uncertainty_motion", "Uncertainty Selective (+Motion Recovery)", "e05-uncertainty-kalman", "e05-uncertainty-motion-recovery"),
    ]:
        b_arm = by_name[base_k]
        t_arm = by_name[trt_k]
        ab = paired_ab.get(pair_id, {})
        boot_a = ab.get("AssA_HUMAN_bootstrap") or {}
        motion_pairs.append(
            {
                "pair_id": pair_id,
                "label": label,
                "baseline_human_hota": round(float(b_arm["HUMAN_HOTA"]), 4),
                "treatment_human_hota": round(float(t_arm["HUMAN_HOTA"]), 4),
                "delta_human_hota": round(float(t_arm["HUMAN_HOTA"]) - float(b_arm["HUMAN_HOTA"]), 4),
                "delta_human_assa": round(float(t_arm["HUMAN_AssA"]) - float(b_arm["HUMAN_AssA"]), 4),
                "delta_vehicle_hota": round(float(t_arm["VEHICLE_HOTA"]) - float(b_arm["VEHICLE_HOTA"]), 4),
                "crops": int(t_arm.get("encoded_crops") or 0),
                "assa_ci95_low": round(float(boot_a.get("ci95_low", 0.0)), 4) if boot_a.get("available") else None,
                "assa_ci95_high": round(float(boot_a.get("ci95_high", 0.0)), 4) if boot_a.get("available") else None,
            }
        )

    # E06 Oracle official TrackEval HOTA decomposition
    oracle_arms: dict[str, dict[str, Any]] = {}
    for stem in [
        "A_real_det_real_tracker",
        "B_gt_boxes_real_tracker",
        "C1_real_det_oracle_id_keep_fp",
        "C2_real_det_oracle_id_drop_fp",
    ]:
        mp = handoff / "e06_oracle" / f"{stem}.mot.json"
        if mp.is_file():
            md = json.loads(mp.read_text(encoding="utf-8"))
            s = md.get("summary") or {}
            oracle_arms[stem] = {
                "HUMAN_HOTA": round(float(s["HOTA_HUMAN"] if s.get("HOTA_HUMAN") is not None else md["metrics"]["HUMAN"]["HOTA"]), 4),
                "VEHICLE_HOTA": round(float(s["HOTA_VEHICLE"] if s.get("HOTA_VEHICLE") is not None else md["metrics"]["VEHICLE"]["HOTA"]), 4),
                "DET_WEIGHTED_HOTA": round(float(s.get("HOTA_DETECTION_WEIGHTED") or 0.0), 4),
                "HUMAN_DetA": round(float(s.get("DetA_HUMAN") or 0.0), 4),
                "HUMAN_AssA": round(float(s.get("AssA_HUMAN") or 0.0), 4),
            }

    # E01B & E07 real detector ceiling summary
    ca_overall = ca["overall"]
    ca_human = ca["by_group"]["HUMAN"]
    ca_vehicle = ca["by_group"]["VEHICLE"]
    ca_small = ca["by_size"]["small"]
    det_overall = det["overall"]
    det_ped = det["per_class"].get("pedestrian", {}).get("all", {})
    det_car = det["per_class"].get("car", {}).get("all", {})

    detector_ceiling = {
        "frames_audited": int(ca["frames_audited"]),
        "gt_boxes_total": int(ca_overall["gt_count"]),
        "overall_recall_at_iou": round(float(ca_overall["standard_detector_recall_at_iou"]), 4),
        "high_conf_recall": round(float(ca_overall["high_conf_true_recall"]), 4),
        "low_conf_recovered_recall_gain": round(float(ca_overall["low_conf_recovered_recall_gain"]), 4),
        "human_recall": round(float(ca_human["standard_detector_recall_at_iou"]), 4),
        "vehicle_recall": round(float(ca_vehicle["standard_detector_recall_at_iou"]), 4),
        "small_object_recall": round(float(ca_small["standard_detector_recall_at_iou"]), 4),
        "small_object_high_conf_recall": round(float(ca_small["high_conf_true_recall"]), 4),
        "bdd_det_ap50": round(float(det_overall["AP50"]), 4),
        "bdd_det_map50_95": round(float(det_overall["mAP50_95"]), 4),
        "bdd_det_ap_small": round(float(det_overall["AP_small"]), 4),
        "bdd_det_ap_large": round(float(det_overall["AP_large"]), 4),
        "pedestrian_ap50": round(float(det_ped["AP50"]), 4) if det_ped.get("AP50") is not None else None,
        "car_ap50": round(float(det_car["AP50"]), 4) if det_car.get("AP50") is not None else None,
        "oracle_decomposition": oracle_arms,
    }

    pareto_human = compute_pareto_frontier(arms, cost_key="encoded_crops", quality_key="HUMAN_HOTA")
    pareto_detw = compute_pareto_frontier(arms, cost_key="encoded_crops", quality_key="cls_comb_det_av_HOTA")
    pareto_app_only = compute_pareto_frontier(
        [a for a in arms if int(a.get("encoded_crops") or 0) > 0],
        cost_key="encoded_crops",
        quality_key="HUMAN_HOTA",
    )

    full_arm = by_name["e02-full-heuristic"]
    sel_arm = by_name["e02-selective-ambiguity-heuristic"]
    noapp_arm = by_name["e02-no-appearance-iou"]
    hist_val_arm = by_name["e02-historical-value"]

    corridor_propagation = propagate_bdd_perception_to_corridor_flow(
        overall_recall=detector_ceiling["overall_recall_at_iou"],
        high_conf_recall=detector_ceiling["high_conf_recall"],
        human_recall=detector_ceiling["human_recall"],
        vehicle_recall=detector_ceiling["vehicle_recall"],
        small_object_recall=detector_ceiling["small_object_recall"],
        full_p95_ms=full_arm["p95_ms"],
        selective_p95_ms=sel_arm["p95_ms"],
        no_app_p95_ms=noapp_arm["p95_ms"],
    )

    gate_verdicts = {
        k: {
            "verdict": v.get("verdict"),
            "reason": v.get("reason"),
        }
        for k, v in (adj.get("gates") or {}).items()
        if isinstance(v, dict)
    }

    return {
        "protocol": "drivesense-bdd100k-real-evidence-v2",
        "source_handoff": str(DEFAULT_HANDOFF_REL.as_posix()),
        "dataset": "BDD100K MOT dev (100 sequences, 20,030 frames, NVIDIA RTX A6000)",
        "arms_count": len(arms),
        "phase1_decision": adj.get("phase1_decision"),
        "gate_verdicts": gate_verdicts,
        "key_findings": {
            "full_heuristic_crops": int(full_arm["encoded_crops"]),
            "full_heuristic_human_hota": round(float(full_arm["HUMAN_HOTA"]), 4),
            "full_heuristic_p95_ms": full_arm["p95_ms"],
            "selective_ambiguity_crops": int(sel_arm["encoded_crops"]),
            "selective_ambiguity_crop_reduction_pct": round(
                (1.0 - float(sel_arm["encoded_crops"]) / float(full_arm["encoded_crops"])) * 100.0, 2
            ),
            "selective_ambiguity_human_hota": round(float(sel_arm["HUMAN_HOTA"]), 4),
            "selective_ambiguity_p95_ms": sel_arm["p95_ms"],
            "historical_value_crops": int(hist_val_arm["encoded_crops"]),
            "historical_value_dominated_by_ambiguity": bool(
                float(sel_arm["encoded_crops"]) < float(hist_val_arm["encoded_crops"])
                and float(sel_arm["HUMAN_HOTA"]) >= float(hist_val_arm["HUMAN_HOTA"])
            ),
            "no_appearance_iou_human_hota": round(float(noapp_arm["HUMAN_HOTA"]), 4),
            "no_appearance_iou_vehicle_hota": round(float(noapp_arm["VEHICLE_HOTA"]), 4),
            "no_appearance_iou_p95_ms": noapp_arm["p95_ms"],
            "g2_pairs_passed": f"{sum(1 for p in g2_pairs if p['g2_passed'])}/{len(g2_pairs)}",
            "max_calibration_hota_gain": round(max(p["delta_human_hota"] for p in g2_pairs), 4),
        },
        "arms_28": [
            {
                "arm": a["arm"],
                "association": a["association"],
                "scheduler": a["scheduler"],
                "HUMAN_HOTA": round(float(a["HUMAN_HOTA"]), 4),
                "HUMAN_AssA": round(float(a["HUMAN_AssA"]), 4),
                "HUMAN_DetA": round(float(a["HUMAN_DetA"]), 4),
                "HUMAN_IDF1": round(float(a["HUMAN_IDF1"]), 4),
                "HUMAN_IDSW": int(a["HUMAN_IDSW"]),
                "VEHICLE_HOTA": round(float(a["VEHICLE_HOTA"]), 4),
                "DET_WEIGHTED_HOTA": round(float(a["cls_comb_det_av_HOTA"]), 4),
                "encoded_crops": int(a["encoded_crops"]),
                "mean_ms": a["mean_ms"],
                "p50_ms": a["p50_ms"],
                "p95_ms": a["p95_ms"],
                "p99_ms": a["p99_ms"],
                "effective_fps": a["effective_fps"],
                "peak_vram_mb": a["peak_vram_mb"],
            }
            for a in arms
        ],
        "pareto_frontier_human_hota": pareto_human,
        "pareto_frontier_appearance_only": pareto_app_only,
        "pareto_frontier_det_weighted": pareto_detw,
        "g2_prior_shift_pairs": g2_pairs,
        "e05_motion_recovery_pairs": motion_pairs,
        "detector_ceiling": detector_ceiling,
        "prior_shift_curve_d1": compute_prior_shift_curve(
            pos_weight=float(sidecars["d1-bce.prior.cal"]["positive_weight"])
        ),
        "corridor_flow_propagation": corridor_propagation,
    }
