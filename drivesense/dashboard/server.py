"""Pure-stdlib HTTP server powering the DriveSense-X Core CS Autonomous Driving & ITS Workbench."""

from __future__ import annotations

from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import atan2, degrees, exp, log, sqrt
from pathlib import Path
import tempfile
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

from ..analytics import (
    StreamingRoadEngine,
    benchmark_edge_quantization_and_roofline,
    format_sse_event,
    process_tracks_jsonl_full_analytics,
    run_bdd_deep_diagnostics,
    run_bdd_failure_diagnostics,
    run_bdd_real_evidence_audit,
    run_cpu_systems_kernel_benchmark,
    run_edge_runtime_profiler,
    run_mot_metrics_verifier_benchmark,
    run_multi_tracker_corridor_comparison,
    run_onnx_edge_runtime_benchmark,
    run_realtime_systems_benchmark,
    run_systems_memory_roofline_benchmark,
    run_tensor_compiler_fusion_benchmark,
)
from ..cooperation import (
    benchmark_ekf_slam_2d_landmarks,
    benchmark_extrinsic_drift_recovery,
    benchmark_lidar_bev_icp_odometry,
    benchmark_pose_graph_slam_loop_closure,
    benchmark_tracklet_stitching,
    benchmark_v2x_congestion_and_aoi,
    evaluate_zero_oracle_v2i,
    run_amcl_localization_benchmark,
    run_bev_occupancy_grid_benchmark,
    run_camera_lidar_fusion_benchmark,
    run_distributed_consensus_benchmark,
    run_epipolar_vo_benchmark,
    run_imu_preintegration_vio_benchmark,
    run_ipm_lane_perception_benchmark,
    run_lidar_3d_detection_benchmark,
    run_lidar_camera_extrinsic_benchmark,
    run_ndt_3d_registration_benchmark,
    run_stereo_depth_benchmark,
    run_surround_bev_benchmark,
    run_visual_cmc_benchmark,
)
from ..deployment_profiler import (
    HARDWARE_PROFILES,
    benchmark_edge_hardware_matrix,
    optimize_edge_deployment,
)
from ..forecasting_prob import (
    ConformalHorizonCalibrator,
    IMMForecaster,
    collision_probability_horizon,
)
from ..learning import (
    run_bev_transformer_lift_benchmark,
    run_detection_postproc_benchmark,
    run_ood_uncertainty_benchmark,
)
from ..learning.transformer_trajectory_predictor import benchmark_social_attention_transformer
from ..planning import (
    LatticeTrajectorySelector,
    audit_rss_safety_envelope,
    benchmark_bicycle_nmpc_2d_avoidance,
    benchmark_cbf_glosa_planning,
    benchmark_frenet_optimal_lattice_curved_road,
    benchmark_hybrid_astar_curbside_dropoff,
    benchmark_lateral_path_tracking,
    compute_probabilistic_risk_field,
    run_behavior_idm_mobil_benchmark,
    run_grid_astar_navigation_benchmark,
    run_mppi_planner_benchmark,
    run_spline_qp_trajectory_benchmark,
)
from ..runtime_async_pipeline import benchmark_async_realtime_pipeline
from ..simulation import (
    CorridorIntegrationConfig,
    benchmark_ad_corridor_integration,
    run_ad_corridor_episode,
    run_fault_injection_resilience_benchmark,
)
from ..smart_transport import (
    ChannelProfile,
    CorridorSceneConfig,
    analyze_tracks_jsonl_its,
    benchmark_arterial_coordination,
    benchmark_cooperative_queue_sensing,
    benchmark_signal_control_suite,
    evaluate_v2i_policy,
    simulate_signalized_corridor,
)
from ..storage import TelemetryStore
from ..tracking import run_ctra_ekf_sensor_fusion_benchmark, run_tracker_stress_ablation
from ..tracking.deadline_controller import benchmark_deadline_controllers

CALIBRATION_PAIRS = (
    ("D1 BCE Full", "e03-d1-bce-full-raw", "e03-d1-bce-full-corrected"),
    ("D1 BCE Selective", "e03-d1-bce-selective-raw", "e03-d1-bce-selective-corrected"),
    ("D1 Rank Full", "e03-d1-rank-full-raw", "e03-d1-rank-full-corrected"),
    ("D1 Rank Selective", "e03-d1-rank-selective-raw", "e03-d1-rank-selective-corrected"),
    ("V2 Win Full", "e04-v2-window-full-raw", "e04-v2-window-full-corrected"),
    ("V2 Win Selective", "e04-v2-window-selective-raw", "e04-v2-window-selective-corrected"),
)

CORE_API_ROUTES: dict[str, str] = {
    "/api/health": "Service liveness & version check",
    "/api/openapi.json": "OpenAPI 3.0.3 core workbench schema",
    "/api/overview": "Real RTX A6000 BDD100K 28 arms, G2 calibration pairs, figures & core benchmark summary",
    "/api/bdd_real_evidence": "Full real RTX A6000 BDD100K evidence audit + Pareto frontier + corridor flow propagation",
    "/api/bdd_failures": "Real 100-sequence BDD100K occlusion tax, recall-HOTA correlation & paired Win/Tie/Loss audit",
    "/api/bdd_deep_diagnostics": "Real BDD100K Oracle decomposition, scale AP50, 6-pair mechanistic rescue & density quartiles",
    "/api/mot_metrics_verifier": "From-scratch exact HOTA/DetA/AssA/MOTA/IDF1 metric verifier & controlled failure sensitivity proofs",
    "/api/det_postproc_losses": "Crowded-occlusion NMS/Soft-NMS/DIoU/WBF, exact-gradient GIoU/DIoU/CIoU & Focal/Prior-Shift benchmark",
    "/api/ood_uncertainty": "Deep Ensemble aleatoric/epistemic uncertainty decomposition, Temperature Scaling, OOD detection & Split Conformal sets",
    "/api/tracker_ablation": "Controlled 4-regime classical MOT ablation (SORT, ByteTrack, OC-SORT, BoT-SORT, DriveSense-X)",
    "/api/calibration": "Interactive analytical weighted-BCE prior-shift curve",
    "/api/corridor": "Live V2I bus-occlusion corridor simulation",
    "/api/cooperative": "Zero-Oracle CooperativeFusionTracker with 90% covariance ellipses",
    "/api/controller": "Closed-loop VFF-RLS + PI adaptive 30 Hz deadline controller",
    "/api/async_pipeline": "OS-threaded async ring-buffer pipeline vs sync & blocking FIFO",
    "/api/edge_optimize": "Edge hardware roofline optimizer",
    "/api/edge_quant_roofline": "FP32/FP16/INT8 PTQ fidelity & Jetson Orin roofline analysis",
    "/api/edge_runtime_profiler": "TensorRT KL-Divergence INT8 calibration, crop micro-batching, Amdahl breakdown & Graph IR proof",
    "/api/onnx_edge_runtime": "Live ONNX Runtime FP32 vs KL/MAD-MSE INT8 execution, protobuf binary compression & BDD100K replay",
    "/api/realtime_systems": "2D Quadtree vs Spatial Hash Grid, RTOS EDF/RMA Exact RTA + Load Shedding & Zero-Copy Ring Slab",
    "/api/systems_roofline": "AoS vs SoA SIMD memory layout, Tiled GEMM roofline, OS-threaded SPSC ring & embedded hardware ledger",
    "/api/cpu_kernel_bench": "Real wall-clock CPU systems kernel benchmarks (SIMD IoU, 3D cKDTree, Hungarian, CRC-16 LUT V2X)",
    "/api/tensor_compiler": "Edge operator fusion & static liveness memory-arena packing",
    "/api/lidar_3d_detect": "3D LiDAR RANSAC ground removal + KD-Tree DBSCAN + L-Shape/PCA/AABB OBB",
    "/api/camera_lidar_fusion": "3D Camera-LiDAR 8-corner frustum fusion, range stratification & GNC-IRLS drift recovery",
    "/api/stereo_depth": "Real-pixel 5x5 Census + 4-Dir SGM + LRC stereo disparity & quadratic 3D depth benchmark",
    "/api/surround_bev": "4-camera 360-deg SE(3) surround-view BEV feather stitching & cross-camera track handover",
    "/api/bev_transformer": "Differentiable Multi-View BEV Perception: Flat IPM vs Lift-Splat-Shoot vs 3D-PE BEV Cross-Attention",
    "/api/distributed_consensus": "Distributed V2X Graph Laplacian consensus, Covariance Intersection & Byzantine spoof resilience",
    "/api/visual_cmc": "Real-pixel Shi-Tomasi + Pyramidal Lucas-Kanade + RANSAC Camera Motion Compensation benchmark",
    "/api/bev_occupancy_grid": "Bayesian Log-Odds BEV occupancy grid, Bresenham ray-casting, EDT costmap & V2I fusion",
    "/api/ctra_ekf": "5-state Nonlinear CTRA EKF & UKF multi-sensor fusion (LiDAR + Polar Doppler Radar + Camera + Chi2 gating)",
    "/api/ipm_lanes": "Monocular Pinhole IPM Homography + RANSAC quadratic lane-curve & lateral offset perception",
    "/api/lidar_cam_calib": "6-DoF LiDAR-Camera SE(3) extrinsic calibration (GNC-IRLS vs L2 GN)",
    "/api/ndt_3d": "Multi-resolution 3D NDT point-cloud registration vs 3D ICP",
    "/api/epipolar_vo": "Monocular 3D epipolar visual odometry (Hartley 8-pt + RANSAC + Cheirality)",
    "/api/imu_vio": "Forster On-Manifold IMU Preintegration & Tightly-Coupled VIO Factor Graph (2.0s blackout bridging + online bias)",
    "/api/ekf_slam_2d": "2D landmark EKF-SLAM benchmark",
    "/api/amcl_localization": "KLD-Adaptive Augmented AMCL particle filter localization & kidnapped-robot recovery benchmark",
    "/api/pose_graph_slam": "2D pose-graph SLAM with robust loop-closure filtering",
    "/api/lidar_icp": "2D LiDAR BEV point-to-point vs point-to-plane ICP odometry",
    "/api/self_calibration": "Online SE(2) RSU extrinsic drift self-calibration",
    "/api/forecast": "Live 3-mode IMM probabilistic trajectory forecast + collision risk",
    "/api/social_attention": "Multi-agent Social Attention Transformer trajectory predictor",
    "/api/risk_field": "Multi-agent probabilistic risk field + Lattice planner + RSS safety envelope",
    "/api/hybrid_astar": "Kinodynamic Hybrid A* curbside parking planner",
    "/api/frenet_lattice": "Werling Frenet optimal lattice curved-road overtake planner",
    "/api/bicycle_nmpc": "Kinematic Bicycle NMPC 2D dynamic obstacle avoidance",
    "/api/path_tracking": "Closed-loop Pure Pursuit vs Stanley vs Discrete-Time DARE LQR lateral tracking",
    "/api/grid_astar_nav": "Closed-loop Occupancy Grid -> EDT Costmap -> A* -> Cubic Spline -> DARE LQR evasion benchmark",
    "/api/behavior_fsm_mobil": "4-stack Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic + DARE LQR urban simulator",
    "/api/mppi_planner": "Vectorized Model Predictive Path Integral (MPPI) sampling-based dynamic avoidance planner & rollout fan",
    "/api/spline_qp": "Apollo-style Piecewise-Jerk Corridor QP (Cholesky-ADMM) & analytical Kamm friction-circle velocity profiler",
    "/api/cbf_glosa": "Safety-shielded eco-approach planning benchmark",
    "/api/signal_control": "Perception-driven adaptive signal control (Max-Pressure + VRU protection)",
    "/api/cooperative_passage_signal": "ID-free cooperative queue sensing (ego/stacked/fused/cost/exact) + FIFO audit & 512-seed local passage reference",
    "/api/arterial": "Multi-intersection arterial green-wave coordination",
    "/api/ad_corridor_e2e": "End-to-end 5-layer AD + Cooperative Corridor episode & 3-stack ablation",
    "/api/fault_resilience": "End-to-end 7-fault AD dependability probe, compound-fault Monte Carlo & CTMC reliability benchmark",
    "/api/compare_trackers": "Multi-tracker corridor comparison",
    "/api/tracks/analyze": "Edie traffic flow & safety analysis on any .tracks.jsonl",
    "/api/tracks/full_analytics": "Full virtual road sensor + anomaly + IMM backtest on .tracks.jsonl",
    "/api/telemetry/heatmap": "SQLite WAL telemetry ingestion & spatial heatmap query",
    "/api/v2x_aoi": "C-V2X channel congestion & Age-of-Information benchmark",
    "/api/stitch_demo": "Global tracklet DAG stitching across occlusions",
    "/api/stream/corridor": "Server-Sent Events (SSE) real-time road telemetry stream",
}


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cov_to_ellipse(cov: np.ndarray, confidence: float = 0.90) -> dict[str, float]:
    chi2_val = -2.0 * log(1.0 - confidence)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-6)
    vecs = vecs[:, order]
    return {
        "rx": round(sqrt(chi2_val * float(vals[0])), 3),
        "ry": round(sqrt(chi2_val * float(vals[1])), 3),
        "angle_deg": round(degrees(atan2(float(vecs[1, 0]), float(vecs[0, 0]))), 2),
    }


def build_openapi_spec() -> dict[str, Any]:
    """Return clean OpenAPI 3.0.3 schema for all DriveSense-X Core Workbench routes."""
    return {
        "openapi": "3.0.3",
        "info": {
            "title": "DriveSense-X Core Autonomous Driving & Cooperative Traffic API",
            "version": "3.0-core",
            "description": "Focused CS Autonomous Driving & Intuitive Smart-Transportation Workbench API.",
        },
        "paths": {
            route: {
                "get": {
                    "summary": desc,
                    "responses": {"200": {"description": "OK"}},
                }
            }
            for route, desc in CORE_API_ROUTES.items()
        },
    }


def load_overview_payload(repo_root: Path, v3_handoff_dir: Path | None = None) -> dict[str, Any]:
    """Assemble verified RTX A6000 BDD100K, core benchmark, and curated figure assets."""
    repo_root = Path(repo_root).resolve()
    p0b_dir = repo_root / "research_handoff/v2_1_phase0b_20261204"
    arms_raw = _read_json_safe(p0b_dir / "exports/ARMS_28.json") or []
    det_ap = _read_json_safe(p0b_dir / "audits/e07_bdd_det_ap.json") or {}
    e08 = _read_json_safe(p0b_dir / "audits/e08_scientific_adjudication.json") or {}
    its_res = _read_json_safe(repo_root / "docs/smart_transport/smtr_benchmark_results.json") or {}
    sys_bench = _read_json_safe(repo_root / "docs/paper/system_benchmarks_report.json") or {}

    by_id = {a["arm"]: a for a in arms_raw if isinstance(a, dict) and "arm" in a}
    cal_pairs = []
    for label, raw_id, cal_id in CALIBRATION_PAIRS:
        if raw_id in by_id and cal_id in by_id:
            cal_pairs.append({
                "label": label,
                "raw_hota": by_id[raw_id].get("HUMAN_HOTA"),
                "cal_hota": by_id[cal_id].get("HUMAN_HOTA"),
                "raw_assa": by_id[raw_id].get("HUMAN_AssA"),
                "cal_assa": by_id[cal_id].get("HUMAN_AssA"),
                "raw_crops": by_id[raw_id].get("encoded_crops"),
                "cal_crops": by_id[cal_id].get("encoded_crops"),
            })

    figures = []
    for rel_dir, group in (
        ("docs/paper/figures", "Core Autonomous Driving & Edge Systems"),
        ("docs/smart_transport/figures", "Cooperative V2I & Traffic Flow"),
    ):
        folder = repo_root / rel_dir
        if folder.is_dir():
            for asset in sorted(list(folder.glob("*.png")) + list(folder.glob("*.gif"))):
                figures.append({
                    "group": "Live Animated Diagnostics" if asset.suffix.lower() == ".gif" else group,
                    "name": asset.stem,
                    "url": f"/figures/{rel_dir}/{asset.name}",
                })

    return {
        "phase0b_arms": arms_raw,
        "calibration_pairs": cal_pairs,
        "phase0b_det_overall": det_ap.get("overall") or {},
        "phase0b_gates": {k: v.get("verdict") for k, v in (e08.get("gates") or {}).items()},
        "system_benchmarks": sys_bench,
        "its_summary": {
            "triangular_fd": (its_res.get("exp_s1_traffic_flow") or {}).get("triangular_fit"),
            "greenshields_fd": (its_res.get("exp_s1_traffic_flow") or {}).get("greenshields_fit"),
            "perception_bias_rows": (its_res.get("exp_s1_traffic_flow") or {}).get("perception_bias_rows") or [],
        },
        "figures": figures,
    }


def run_interactive_corridor(
    *,
    policy: str = "uncertainty_selective_v2i",
    bandwidth_kbps: float = 2.0,
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
    compensate_latency: bool = True,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute live IDM corridor + V2I evaluation and return frames + KPIs."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unsupported policy: {policy!r}")
    bw = max(0.0, min(64.0, float(bandwidth_kbps)))
    lat = max(0.0, min(500.0, float(latency_ms)))
    drop = max(0.0, min(0.8, float(packet_drop_rate)))

    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=int(seed)))
    ch = ChannelProfile(
        bandwidth_kbps=bw,
        latency_ms=lat,
        packet_drop_rate=drop,
        compensate_latency=bool(compensate_latency),
    )
    eval_res = evaluate_v2i_policy(sim, policy, ch, seed=int(seed))
    ego_ref = evaluate_v2i_policy(
        sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=lat, packet_drop_rate=drop), seed=int(seed)
    )["summary"]
    rand_ref = evaluate_v2i_policy(sim, "random_rsu_subset", ch, seed=int(seed))["summary"]

    frames = []
    for f in sim["timeline"]:
        ego = f["ego"]
        frames.append({
            "t": f["timestamp"],
            "signal": f["signal"],
            "ego": {"x": round(ego.x, 2), "y": round(ego.y, 2), "v": round(ego.vx, 2),
                    "length": ego.length_m, "width": ego.width_m},
            "agents": [
                {
                    "id": ag.agent_id,
                    "class_id": ag.class_id,
                    "kind": ag.kind,
                    "x": round(ag.x, 2),
                    "y": round(ag.y, 2),
                    "length": ag.length_m,
                    "width": ag.width_m,
                    "ego_vis": bool(f["ego_visible"][ag.agent_id]),
                    "rsu_vis": bool(f["rsu_visible"][ag.agent_id]),
                }
                for ag in f["agents"]
            ],
        })

    return {
        "config": sim["config"],
        "summary": eval_res["summary"],
        "ego_reference": ego_ref,
        "random_reference": rand_ref,
        "gt_edie": eval_res["gt_edie"],
        "obs_edie": eval_res["obs_edie"],
        "frames": frames,
    }


def run_interactive_cooperative(
    *,
    policy: str = "uncertainty_selective_v2i",
    bandwidth_kbps: float = 2.0,
    latency_ms: float = 50.0,
    packet_drop_rate: float = 0.05,
    compensate_latency: bool = True,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute Zero-Oracle CooperativeFusionTracker + paired references + live fused covariance ellipses."""
    if policy not in ("ego_only", "full_rsu_broadcast", "random_rsu_subset", "uncertainty_selective_v2i"):
        raise ValueError(f"Unsupported policy: {policy!r}")
    bw = max(0.0, min(64.0, float(bandwidth_kbps)))
    lat = max(0.0, min(500.0, float(latency_ms)))
    drop = max(0.0, min(0.8, float(packet_drop_rate)))

    sim = simulate_signalized_corridor(CorridorSceneConfig(seed=int(seed)))
    ch = ChannelProfile(
        bandwidth_kbps=bw,
        latency_ms=lat,
        packet_drop_rate=drop,
        compensate_latency=bool(compensate_latency),
    )
    res = evaluate_zero_oracle_v2i(sim, policy, ch, seed=int(seed), return_timeline=True)
    ego_ref = evaluate_zero_oracle_v2i(
        sim, "ego_only", ChannelProfile(bandwidth_kbps=0.0, latency_ms=lat, packet_drop_rate=drop), seed=int(seed),
    )["metrics"]
    rand_ref = evaluate_zero_oracle_v2i(sim, "random_rsu_subset", ch, seed=int(seed))["metrics"]

    frames = []
    for sim_f, f in zip(sim["timeline"], res["timeline"]):
        ego_sim = sim_f["ego"]
        enriched_tracks = []
        for tr in f["fused_tracks"]:
            cov = np.asarray(tr["cov"], dtype=np.float64)
            ell = _cov_to_ellipse(cov, confidence=0.90)
            enriched_tracks.append({**tr, "ellipse_90": ell})
        frames.append({
            "t": f["timestamp"],
            "signal": sim_f["signal"],
            "rsu_rx_count": f["rsu_rx_count"],
            "bytes_used": f["bytes_used"],
            "ego": {
                "x": f["ego"]["x"], "y": f["ego"]["y"], "v": f["ego"]["vx"],
                "length": ego_sim.length_m, "width": ego_sim.width_m,
            },
            "agents": f["agents"],
            "fused_tracks": enriched_tracks,
        })

    return {
        "protocol": "drivesense-zero-oracle-cooperative-live-v1",
        "config": sim["config"],
        "metrics": res["metrics"],
        "ego_reference": ego_ref,
        "random_reference": rand_ref,
        "safety": res["safety"],
        "edie_bias": res["edie_bias"],
        "frames": frames,
    }


def run_interactive_controller(
    *,
    deadline_ms: float = 33.3,
    thermal_shift_ms: float = 10.5,
    hardware_per_crop_ms: float = 3.2,
    seed: int = 19,
) -> dict[str, Any]:
    """Execute closed-loop VFF-RLS + PI adaptive deadline controller benchmark with live parameters."""
    dl = max(15.0, min(80.0, float(deadline_ms)))
    shift = max(0.0, min(25.0, float(thermal_shift_ms)))
    per_crop = max(0.8, min(10.0, float(hardware_per_crop_ms)))
    return benchmark_deadline_controllers(
        deadline_ms=dl,
        n_frames=240,
        seed=int(seed),
        hardware_fixed_ms=10.5,
        hardware_per_crop_ms=per_crop,
        thermal_shift_ms=shift,
    )


def run_interactive_forecast(
    *,
    scenario: str = "vru_crossing_conflict",
    conformal_scale: float = 1.25,
    seed: int = 19,
) -> dict[str, Any]:
    """Run live 3-mode IMM probabilistic trajectory forecast + ellipses + collision risk."""
    if scenario not in ("cruising", "hard_braking", "left_turn", "vru_crossing_conflict"):
        raise ValueError(f"Unknown forecast scenario: {scenario!r}")
    rng = np.random.default_rng(int(seed))
    dt = 0.2
    hist_len, horizon = 8, 10
    total = hist_len + horizon
    ts = np.arange(total, dtype=np.float64) * dt
    pos = np.zeros((total, 2), dtype=np.float64)

    if scenario == "cruising":
        pos[:, 0] = 9.5 * ts
    elif scenario == "hard_braking":
        v, dec = 10.5, -4.2
        for k in range(1, total):
            v_next = max(0.0, v + dec * dt)
            pos[k, 0] = pos[k - 1, 0] + 0.5 * (v + v_next) * dt
            v = v_next
    elif scenario == "left_turn":
        v, omega = 8.2, 0.25
        yaw = omega * ts
        for k in range(1, total):
            pos[k, 0] = pos[k - 1, 0] + v * np.cos(yaw[k - 1]) * dt
            pos[k, 1] = pos[k - 1, 1] + v * np.sin(yaw[k - 1]) * dt
    else:
        pos[:, 0] = 7.5 * ts

    obs_hist = pos[:hist_len] + rng.normal(0.0, 0.16, size=(hist_len, 2))
    imm = IMMForecaster(meas_noise_std=0.22)
    fc_raw = imm.forecast(ts[:hist_len], obs_hist, horizon=horizon, dt_s=dt)
    cal = ConformalHorizonCalibrator(target_coverage=0.90)
    base_scale = max(0.7, min(2.5, float(conformal_scale)))
    cal.horizon_scales = np.linspace(max(0.85, base_scale * 0.88), base_scale * 1.15, horizon)
    fc = cal.apply(fc_raw)

    vru_pos = np.zeros((total, 2), dtype=np.float64)
    vru_pos[:, 0] = pos[hist_len - 1, 0] + 9.2
    vru_pos[:, 1] = -3.8 + 1.55 * ts
    vru_obs = vru_pos[:hist_len] + rng.normal(0.0, 0.10, size=(hist_len, 2))
    fc_vru = cal.apply(imm.forecast(ts[:hist_len], vru_obs, horizon=horizon, dt_s=dt))
    coll = collision_probability_horizon(fc, fc_vru, collision_radius_m=2.4)

    return {
        "protocol": "drivesense-imm-forecast-live-v1",
        "scenario": scenario,
        "dt_s": dt,
        "history_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in obs_hist],
        "future_gt_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in pos[hist_len:]],
        "combined_means": [[round(float(x), 3), round(float(y), 3)] for x, y in fc.combined_means],
        "ellipses_90": [_cov_to_ellipse(fc.combined_covariances[h], 0.90) for h in range(horizon)],
        "modes": [
            {
                "mode": m.mode,
                "probability": round(float(m.probability), 4),
                "means": [[round(float(x), 3), round(float(y), 3)] for x, y in m.means],
            }
            for m in fc.modes
        ],
        "vru_history_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in vru_obs],
        "vru_future_gt_xy": [[round(float(x), 3), round(float(y), 3)] for x, y in vru_pos[hist_len:]],
        "vru_means": [[round(float(x), 3), round(float(y), 3)] for x, y in fc_vru.combined_means],
        "vru_ellipses_90": [_cov_to_ellipse(fc_vru.combined_covariances[h], 0.90) for h in range(horizon)],
        "collision_risk": coll,
    }


def run_interactive_calibration_demo(pos_weight: float = 0.061, match_threshold: float = 0.35) -> dict[str, Any]:
    """Compute exact weighted-BCE raw vs prior-shift-corrected probability curves."""
    w = max(0.005, min(1.0, float(pos_weight)))
    thr = max(0.05, min(0.95, float(match_threshold)))
    shift = log(w)
    points = []
    for k in range(-60, 61, 4):
        true_logit = k / 10.0
        p_true = 1.0 / (1.0 + exp(-true_logit))
        raw_logit = true_logit + shift
        p_raw = 1.0 / (1.0 + exp(-raw_logit))
        p_cal = 1.0 / (1.0 + exp(-(raw_logit - shift)))
        points.append({
            "true_logit": round(true_logit, 2),
            "p_true": round(p_true, 4),
            "p_raw": round(p_raw, 4),
            "p_cal": round(p_cal, 4),
        })
    return {
        "pos_weight": w,
        "logit_shift": round(shift, 4),
        "match_threshold": thr,
        "points": points,
    }


def run_interactive_risk_field(
    *,
    ego_v: float = 11.0,
    vru_y: float = 3.0,
    vru_vy: float = -1.45,
    lead_x: float = 28.0,
    seed: int = 19,
) -> dict[str, Any]:
    """Build a live multi-agent IMM risk field, Lattice trajectory selection & RSS audit."""
    ev = max(2.0, min(22.0, float(ego_v)))
    vy0 = max(-6.0, min(6.0, float(vru_y)))
    vvy = max(-2.5, min(2.5, float(vru_vy)))
    lx = max(12.0, min(42.0, float(lead_x)))

    dt = 0.2
    hist_n = 6
    horizon = 8
    ts = np.arange(hist_n, dtype=np.float64) * dt
    imm = IMMForecaster(meas_noise_std=0.18)

    vru_hist = np.column_stack((
        np.full(hist_n, 14.5) - 0.1 * (hist_n - 1 - np.arange(hist_n)) * dt,
        vy0 - vvy * (hist_n - 1 - np.arange(hist_n)) * dt,
    ))
    fc_vru = imm.forecast(ts, vru_hist, horizon=horizon, dt_s=dt)

    lead_vx = 5.5
    lead_hist = np.column_stack((
        lx - lead_vx * (hist_n - 1 - np.arange(hist_n)) * dt,
        np.full(hist_n, 0.2),
    ))
    fc_lead = imm.forecast(ts, lead_hist, horizon=horizon, dt_s=dt)

    onc_hist = np.column_stack((
        34.0 + 7.0 * (hist_n - 1 - np.arange(hist_n)) * dt,
        np.full(hist_n, 3.5),
    ))
    fc_onc = imm.forecast(ts, onc_hist, horizon=horizon, dt_s=dt)

    forecasts = [fc_vru, fc_lead, fc_onc]
    classes = [0, 2, 2]
    rf = compute_probabilistic_risk_field(
        forecasts, classes, x_bounds=(0.0, 42.0), y_bounds=(-6.0, 6.0), nx=42, ny=18
    )
    rf_json = {k: v for k, v in rf.items() if k != "risk_tensor"}

    selector = LatticeTrajectorySelector()
    plan = selector.select_maneuver(
        ego_x=0.0, ego_y=0.0, ego_v=ev,
        forecasts=forecasts, agent_classes=classes, horizon=horizon, dt_s=dt,
    )
    rss = audit_rss_safety_envelope(
        0.0, 0.0, ev, 0.0,
        [
            {"track_id": 1, "class_id": 0, "x_m": 14.5, "y_m": vy0, "vx_mps": 0.1, "vy_mps": vvy, "half_length_m": 0.45, "half_width_m": 0.45},
            {"track_id": 2, "class_id": 2, "x_m": lx, "y_m": 0.2, "vx_mps": lead_vx, "vy_mps": 0.0, "half_length_m": 2.2, "half_width_m": 0.9},
            {"track_id": 3, "class_id": 2, "x_m": 34.0, "y_m": 3.5, "vx_mps": -7.0, "vy_mps": 0.0, "half_length_m": 2.2, "half_width_m": 0.9},
        ],
    )
    return {
        "protocol": "drivesense-risk-field-lattice-live-v1",
        "ego": {"x_m": 0.0, "y_m": 0.0, "v_mps": ev},
        "agents": [
            {"id": 1, "kind": "vru", "x_m": 14.5, "y_m": round(vy0, 2), "vx_mps": 0.1, "vy_mps": round(vvy, 2)},
            {"id": 2, "kind": "vehicle", "x_m": round(lx, 2), "y_m": 0.2, "vx_mps": lead_vx, "vy_mps": 0.0},
            {"id": 3, "kind": "vehicle", "x_m": 34.0, "y_m": 3.5, "vx_mps": -7.0, "vy_mps": 0.0},
        ],
        "risk_field": rf_json,
        "lattice_plan": plan,
        "rss_audit": rss,
    }


class _DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, repo_root: Path, v3_handoff_dir: Path | None, **kwargs):
        self.repo_root = Path(repo_root).resolve()
        self.v3_handoff_dir = Path(v3_handoff_dir).resolve() if v3_handoff_dir else None
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "ui.html"
                self._send_bytes(ui_path.read_bytes(), "text/html; charset=utf-8")
                return

            if path == "/api/health":
                self._send_json({
                    "status": "ok",
                    "service": "drivesense-x-core-workbench",
                    "version": "3.0-core",
                    "endpoints": len(CORE_API_ROUTES),
                })
                return

            if path == "/api/openapi.json":
                self._send_json(build_openapi_spec())
                return

            if path == "/api/overview":
                self._send_json(load_overview_payload(self.repo_root, self.v3_handoff_dir))
                return

            if path == "/api/bdd_real_evidence":
                self._send_json(run_bdd_real_evidence_audit(self.repo_root))
                return

            if path == "/api/bdd_failures":
                self._send_json(run_bdd_failure_diagnostics(self.repo_root))
                return

            if path == "/api/bdd_deep_diagnostics":
                self._send_json(run_bdd_deep_diagnostics(self.repo_root))
                return

            if path == "/api/tracker_ablation":
                n_frames = max(20, min(60, int(qs.get("frames", ["40"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_tracker_stress_ablation(n_frames=n_frames, seed=seed))
                return

            if path == "/api/calibration":
                w = float(qs.get("pos_weight", ["0.068"])[0])
                thr = float(qs.get("threshold", ["0.35"])[0])
                self._send_json(run_interactive_calibration_demo(pos_weight=w, match_threshold=thr))
                return

            if path == "/api/corridor":
                policy = qs.get("policy", ["uncertainty_selective_v2i"])[0]
                bw = float(qs.get("bw", ["2.0"])[0])
                lat = float(qs.get("lat", ["50.0"])[0])
                drop = float(qs.get("drop", ["0.05"])[0])
                comp = qs.get("comp", ["1"])[0].lower() not in ("0", "false", "no")
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_corridor(
                    policy=policy, bandwidth_kbps=bw, latency_ms=lat,
                    packet_drop_rate=drop, compensate_latency=comp, seed=seed,
                ))
                return

            if path == "/api/cooperative":
                policy = qs.get("policy", ["uncertainty_selective_v2i"])[0]
                bw = float(qs.get("bw", ["2.0"])[0])
                lat = float(qs.get("lat", ["50.0"])[0])
                drop = float(qs.get("drop", ["0.05"])[0])
                comp = qs.get("comp", ["1"])[0].lower() not in ("0", "false", "no")
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_cooperative(
                    policy=policy, bandwidth_kbps=bw, latency_ms=lat,
                    packet_drop_rate=drop, compensate_latency=comp, seed=seed,
                ))
                return

            if path == "/api/controller":
                dl = float(qs.get("deadline_ms", ["33.3"])[0])
                shift = float(qs.get("thermal_shift_ms", ["10.5"])[0])
                per_crop = float(qs.get("per_crop_ms", ["3.2"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_controller(
                    deadline_ms=dl, thermal_shift_ms=shift, hardware_per_crop_ms=per_crop, seed=seed,
                ))
                return

            if path == "/api/async_pipeline":
                n_frames = max(16, min(100, int(qs.get("frames", ["40"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_async_realtime_pipeline(n_frames=n_frames, seed=seed))
                return

            if path == "/api/edge_optimize":
                hw = qs.get("hardware", ["jetson_agx_orin"])[0]
                if hw not in HARDWARE_PROFILES:
                    raise ValueError(f"Unknown hardware: {hw!r}")
                fps = max(5.0, min(120.0, float(qs.get("fps", ["30"])[0])))
                objs = max(1, min(60, int(qs.get("objects", ["12"])[0])))
                opt = optimize_edge_deployment(hw, target_fps=fps, avg_scene_objects=objs)
                opt["matrix"] = benchmark_edge_hardware_matrix()["yolo11m_960_fp16_matrix"]
                self._send_json(opt)
                return

            if path == "/api/edge_quant_roofline":
                self._send_json(benchmark_edge_quantization_and_roofline())
                return

            if path == "/api/edge_runtime_profiler":
                self._send_json(run_edge_runtime_profiler(self.repo_root))
                return

            if path == "/api/cpu_kernel_bench":
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_cpu_systems_kernel_benchmark(seed=seed))
                return

            if path == "/api/tensor_compiler":
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_tensor_compiler_fusion_benchmark(seed=seed))
                return

            if path == "/api/lidar_3d_detect":
                n_frames = max(1, min(10, int(qs.get("frames", ["4"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_lidar_3d_detection_benchmark(n_frames=n_frames, seed=seed))
                return

            if path == "/api/camera_lidar_fusion":
                n_frames = max(1, min(8, int(qs.get("frames", ["4"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                drift_deg = max(0.0, min(6.0, float(qs.get("drift_deg", ["0.0"])[0])))
                recalib = qs.get("recalibrate", ["0"])[0].lower() in ("1", "true", "yes")
                self._send_json(
                    run_camera_lidar_fusion_benchmark(
                        n_frames=n_frames,
                        seed=seed,
                        vis_drift_deg=drift_deg,
                        vis_recalibrate=recalib,
                    )
                )
                return

            if path == "/api/lidar_cam_calib":
                n_trials = max(2, min(12, int(qs.get("trials", ["5"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_lidar_camera_extrinsic_benchmark(n_trials=n_trials, seed=seed))
                return

            if path == "/api/ndt_3d":
                n_trials = max(2, min(10, int(qs.get("trials", ["4"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_ndt_3d_registration_benchmark(n_trials=n_trials, seed=seed))
                return

            if path == "/api/epipolar_vo":
                n_frames = max(4, min(16, int(qs.get("frames", ["8"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_epipolar_vo_benchmark(n_frames=n_frames, seed=seed))
                return

            if path == "/api/visual_cmc":
                n_frames = max(8, min(28, int(qs.get("frames", ["16"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_visual_cmc_benchmark(n_frames=n_frames, seed=seed))
                return

            if path == "/api/bev_occupancy_grid":
                n_steps = max(10, min(28, int(qs.get("steps", ["20"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_bev_occupancy_grid_benchmark(n_steps=n_steps, seed=seed, include_snapshots=False))
                return

            if path == "/api/ctra_ekf":
                n_steps = max(40, min(200, int(qs.get("steps", ["120"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_ctra_ekf_sensor_fusion_benchmark(n_steps=n_steps, seed=seed))
                return

            if path == "/api/ipm_lanes":
                n_frames = max(4, min(20, int(qs.get("frames", ["12"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_ipm_lane_perception_benchmark(n_frames=n_frames, seed=seed))
                return

            if path == "/api/ekf_slam_2d":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_ekf_slam_2d_landmarks(seeds=(seed, seed + 12)))
                return

            if path == "/api/pose_graph_slam":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_pose_graph_slam_loop_closure(seeds=(seed, seed + 12)))
                return

            if path == "/api/lidar_icp":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_lidar_bev_icp_odometry(seeds=(seed, seed + 12)))
                return

            if path == "/api/self_calibration":
                dx = max(-4.0, min(4.0, float(qs.get("dx", ["1.25"])[0])))
                dy = max(-4.0, min(4.0, float(qs.get("dy", ["-0.90"])[0])))
                dyaw = max(-10.0, min(10.0, float(qs.get("dyaw", ["3.5"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_extrinsic_drift_recovery(
                    drift_dx_m=dx, drift_dy_m=dy, drift_dyaw_deg=dyaw, seed=seed,
                ))
                return

            if path == "/api/forecast":
                scenario = qs.get("scenario", ["vru_crossing_conflict"])[0]
                scale = float(qs.get("scale", ["1.25"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_forecast(scenario=scenario, conformal_scale=scale, seed=seed))
                return

            if path == "/api/social_attention":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_social_attention_transformer(seed=seed))
                return

            if path == "/api/risk_field":
                ev = float(qs.get("ego_v", ["11.0"])[0])
                vy = float(qs.get("vru_y", ["3.0"])[0])
                vvy = float(qs.get("vru_vy", ["-1.45"])[0])
                lx = float(qs.get("lead_x", ["28.0"])[0])
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_interactive_risk_field(
                    ego_v=ev, vru_y=vy, vru_vy=vvy, lead_x=lx, seed=seed,
                ))
                return

            if path == "/api/hybrid_astar":
                self._send_json(benchmark_hybrid_astar_curbside_dropoff())
                return

            if path == "/api/frenet_lattice":
                self._send_json(benchmark_frenet_optimal_lattice_curved_road())
                return

            if path == "/api/bicycle_nmpc":
                self._send_json(benchmark_bicycle_nmpc_2d_avoidance())
                return

            if path == "/api/path_tracking":
                spd = max(6.0, min(22.0, float(qs.get("speed", ["13.0"])[0])))
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(benchmark_lateral_path_tracking(cruise_speed_mps=spd, seed=seed))
                return

            if path == "/api/grid_astar_nav":
                seed = int(qs.get("seed", ["42"])[0])
                self._send_json(run_grid_astar_navigation_benchmark(seed=seed))
                return

            if path == "/api/behavior_fsm_mobil":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_behavior_idm_mobil_benchmark(seeds=(seed, seed + 12)))
                return

            if path == "/api/det_postproc_losses":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_detection_postproc_benchmark(seed=seed))
                return

            if path == "/api/onnx_edge_runtime":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_onnx_edge_runtime_benchmark(seed=seed, repo_root=self.repo_root, repeats=20))
                return

            if path == "/api/realtime_systems":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_realtime_systems_benchmark(seed=seed))
                return

            if path == "/api/stereo_depth":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_stereo_depth_benchmark(seed=seed))
                return

            if path == "/api/surround_bev":
                n_frames = max(10, min(40, int(qs.get("frames", ["25"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_surround_bev_benchmark(num_frames=n_frames, seed=seed))
                return

            if path == "/api/amcl_localization":
                seed = int(qs.get("seed", ["7"])[0])
                self._send_json(run_amcl_localization_benchmark(seeds=(seed, seed + 12)))
                return

            if path == "/api/mppi_planner":
                seed = int(qs.get("seed", ["7"])[0])
                k_samples = max(64, min(512, int(qs.get("samples", ["256"])[0])))
                self._send_json(run_mppi_planner_benchmark(seeds=(seed, seed + 12), num_samples=k_samples))
                return

            if path == "/api/mot_metrics_verifier":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_mot_metrics_verifier_benchmark(seed=seed))
                return

            if path == "/api/bev_transformer":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_bev_transformer_lift_benchmark(num_train=24, num_test=10, seed=seed))
                return

            if path == "/api/spline_qp":
                self._send_json(run_spline_qp_trajectory_benchmark())
                return

            if path == "/api/distributed_consensus":
                seed = int(qs.get("seed", ["19"])[0])
                trials = max(10, min(60, int(qs.get("trials", ["35"])[0])))
                self._send_json(run_distributed_consensus_benchmark(num_trials=trials, seed=seed))
                return

            if path == "/api/imu_vio":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_imu_preintegration_vio_benchmark(seed=seed))
                return

            if path == "/api/ood_uncertainty":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_ood_uncertainty_benchmark(seed=seed))
                return

            if path == "/api/systems_roofline":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(run_systems_memory_roofline_benchmark(seed=seed))
                return

            if path == "/api/cbf_glosa":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_cbf_glosa_planning(seeds=(seed, seed + 12)))
                return

            if path == "/api/signal_control":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_signal_control_suite(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/arterial":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_arterial_coordination(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/cooperative_passage_signal":
                seed = int(qs.get("seed", ["107"])[0])
                delay_ms = max(0.0, min(2000.0, float(qs.get("delay_ms", ["500"])[0])))
                loss_rate = max(0.0, min(1.0, float(qs.get("loss", ["0.10"])[0])))
                visible_slots = max(0, min(12, int(qs.get("visible", ["4"])[0])))
                self._send_json(
                    benchmark_cooperative_queue_sensing(
                        seed=seed,
                        delay_ms=delay_ms,
                        loss_rate=loss_rate,
                        visible_slots=visible_slots,
                    )
                )
                return

            if path == "/api/ad_corridor_e2e":
                mode = qs.get("mode", ["drivesense_full_integrated"])[0]
                seed = int(qs.get("seed", ["11"])[0])
                if mode == "ablation":
                    self._send_json(benchmark_ad_corridor_integration(seeds=(seed, seed + 12, seed + 26)))
                else:
                    self._send_json(run_ad_corridor_episode(mode=mode, cfg=CorridorIntegrationConfig(seed=seed), include_trace=True))
                return

            if path == "/api/fault_resilience":
                seed = int(qs.get("seed", ["19"])[0])
                trials = max(8, min(48, int(qs.get("trials", ["24"])[0])))
                force_live = qs.get("live", ["0"])[0].lower() in ("1", "true", "yes")
                pre = None
                if not force_live and seed == 19:
                    pre = _read_json_safe(self.repo_root / "docs/paper/system_benchmarks_report.json")
                self._send_json(
                    run_fault_injection_resilience_benchmark(
                        seed=seed,
                        n_trials=trials,
                        precomputed_subsystems=pre,
                    )
                )
                return

            if path == "/api/compare_trackers":
                seed = int(qs.get("seed", ["19"])[0])
                n_frames = max(30, min(120, int(qs.get("frames", ["70"])[0])))
                self._send_json(run_multi_tracker_corridor_comparison(n_frames=n_frames, fps=5.0, seed=seed))
                return

            if path == "/api/v2x_aoi":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_v2x_congestion_and_aoi(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/stitch_demo":
                seed = int(qs.get("seed", ["19"])[0])
                self._send_json(benchmark_tracklet_stitching(seeds=(seed, seed + 12, seed + 28)))
                return

            if path == "/api/telemetry/heatmap":
                seed = int(qs.get("seed", ["19"])[0])
                class_group = qs.get("class_group", ["all"])[0]
                severity = qs.get("severity", [""])[0].strip() or None
                with tempfile.TemporaryDirectory() as td:
                    tmp_dir = Path(td)
                    jsonl = tmp_dir / "corridor.tracks.jsonl"
                    run_multi_tracker_corridor_comparison(n_frames=75, fps=5.0, seed=seed, export_tracks_jsonl=jsonl)
                    with TelemetryStore(tmp_dir / "telemetry.db") as store:
                        ing = store.ingest_tracks_jsonl(jsonl, run_label=f"corridor_seed_{seed}")
                        rid = int(ing["run_id"])
                        hm = store.query_spatial_heatmap(rid, nx=24, ny=10, class_group=class_group)
                        anoms = store.query_anomalies(rid, severity=severity, limit=40)
                        runs = store.compare_runs([rid])
                        self._send_json({
                            "protocol": "drivesense-sqlite-telemetry-live-v1",
                            "ingest": ing,
                            "run": runs[0] if runs else None,
                            "heatmap": hm,
                            "anomalies": anoms,
                        })
                return

            if path == "/api/stream/corridor":
                n_frames = max(5, min(60, int(qs.get("n", ["24"])[0])))
                delay_ms = max(0, min(250, int(qs.get("delay_ms", ["35"])[0])))
                seed = int(qs.get("seed", ["19"])[0])
                sim = simulate_signalized_corridor(CorridorSceneConfig(seed=seed))
                eng = StreamingRoadEngine(window_s=8.0)

                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                for idx, f in enumerate(sim["timeline"][:n_frames]):
                    ego = f["ego"]
                    rec = {
                        "sequence": f"sse_corridor_s{seed}",
                        "frame_index": idx,
                        "timestamp": f["timestamp"],
                        "ego_state": {"x_m": ego.x, "y_m": ego.y, "vx_mps": ego.vx, "vy_mps": 0.0},
                        "tracks": [
                            {"track_id": ag.agent_id, "class_id": ag.class_id, "x_m": ag.x, "y_m": ag.y}
                            for ag in f["agents"]
                        ],
                    }
                    ev = eng.ingest_frame(rec)
                    ev["signal"] = f["signal"]
                    chunk = format_sse_event(ev, event_name="telemetry", event_id=ev["event_seq"]).encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    if delay_ms > 0:
                        time.sleep(delay_ms / 1000.0)
                done_chunk = format_sse_event(
                    {"status": "complete", "frames_streamed": min(n_frames, len(sim["timeline"]))},
                    event_name="done",
                ).encode("utf-8")
                self.wfile.write(done_chunk)
                self.wfile.flush()
                return

            if path == "/api/tracks/analyze":
                raw_target = qs.get("path", [""])[0].strip()
                if not raw_target:
                    self._send_json({"error": "Provide ?path=/path/to/file.tracks.jsonl"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_target).expanduser().resolve()
                if not target.is_file():
                    self._send_json({"error": f"File not found: {target}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(analyze_tracks_jsonl_its(target))
                return

            if path == "/api/tracks/full_analytics":
                demo = qs.get("demo", ["0"])[0].lower() in ("1", "true", "yes")
                if demo:
                    seed = int(qs.get("seed", ["19"])[0])
                    with tempfile.TemporaryDirectory() as td:
                        tmp_jsonl = Path(td) / "demo_corridor.tracks.jsonl"
                        run_multi_tracker_corridor_comparison(n_frames=80, fps=5.0, seed=seed, export_tracks_jsonl=tmp_jsonl)
                        self._send_json(process_tracks_jsonl_full_analytics(tmp_jsonl))
                    return
                raw_target = qs.get("path", [""])[0].strip()
                if not raw_target:
                    self._send_json({"error": "Provide ?path=/path/to/file.tracks.jsonl or ?demo=1"}, HTTPStatus.BAD_REQUEST)
                    return
                target = Path(raw_target).expanduser().resolve()
                if not target.is_file():
                    self._send_json({"error": f"File not found: {target}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(process_tracks_jsonl_full_analytics(target))
                return

            if path.startswith("/figures/"):
                rel = path[len("/figures/"):]
                candidate = (self.repo_root / rel).resolve()
                allowed_roots = (
                    (self.repo_root / "docs/paper/figures").resolve(),
                    (self.repo_root / "docs/smart_transport/figures").resolve(),
                )
                if (
                    candidate.is_file()
                    and candidate.suffix.lower() in (".png", ".gif")
                    and any(candidate.is_relative_to(r) for r in allowed_roots)
                ):
                    mime = "image/gif" if candidate.suffix.lower() == ".gif" else "image/png"
                    self._send_bytes(candidate.read_bytes(), mime)
                    return
                self._send_json({"error": "Figure not found"}, HTTPStatus.NOT_FOUND)
                return

            self._send_json({"error": f"Unknown route: {path}"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)


def create_dashboard_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    v3_handoff_dir: Path | None = None,
) -> ThreadingHTTPServer:
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    handler = partial(_DashboardHandler, repo_root=root, v3_handoff_dir=v3_handoff_dir)
    return ThreadingHTTPServer((host, int(port)), handler)


def serve_dashboard(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    v3_handoff_dir: Path | None = None,
    open_browser: bool = False,
) -> None:
    """Start the local DriveSense-X Core Workbench HTTP server."""
    server = create_dashboard_server(host=host, port=port, repo_root=repo_root, v3_handoff_dir=v3_handoff_dir)
    url = f"http://{host}:{server.server_address[1]}/"
    print(f"DriveSense-X Core Workbench serving at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
