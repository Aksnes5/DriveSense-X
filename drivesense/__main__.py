"""DriveSense-X Core CLI — Real-Time Road Perception, 3D Geometry, Planning & Cooperative ITS."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

from .core import CudaMeasurements, engine_versions, load_config, runtime_manifest
from .datasets.bdd100k import DET_CLASSES
from .datasets.common import digest_file, read_json, write_json


def source_arguments(command):
    command.add_argument("--config", required=True, type=Path)
    command.add_argument("--source", required=True)
    command.add_argument("--source-kind", choices=("video", "camera", "sequence", "mot"), required=True)
    command.add_argument("--output", required=True, type=Path)


def forecast_arguments(command, methods):
    command.add_argument("--index", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--device", default="cpu")
    command.add_argument("--method", choices=methods, default=methods[0])
    command.add_argument("--history", type=int, default=5)
    command.add_argument("--horizon", type=int, default=5)
    command.add_argument("--interval", type=float, default=0.2)
    command.add_argument("--hidden", type=int, default=64)
    command.add_argument("--sample-stride", type=int, default=1)


def parser():
    cli = argparse.ArgumentParser(
        description="DriveSense-X autonomous road perception, 3D geometry, edge systems & cooperative ITS CLI"
    )
    sub = cli.add_subparsers(dest="command", required=True)

    # --- Pillar 1: Real BDD100K Detection, Tracking, Calibration & TrackEval ---
    doctor = sub.add_parser("doctor", help="Inspect local environment and optional experiment inputs")
    doctor.add_argument("--config", type=Path)
    doctor.add_argument("--require-cuda", action="store_true")
    doctor.add_argument("--storage", type=Path, default=Path.cwd())

    cache = sub.add_parser("cache-detections", help="Write frame-verified detection results")
    source_arguments(cache)
    cache.add_argument("--capture-detector-input", action="store_true")

    infer = sub.add_parser("infer", help="Track a video or image sequence")
    source_arguments(infer)
    infer.add_argument("--cache", type=Path)
    infer.add_argument("--cache-pin", type=Path)
    infer.add_argument("--debug", action="store_true")
    infer.add_argument("--video", type=Path, help="Optional annotated MP4 for a single input sequence")

    train = sub.add_parser("train-detector", help="Train or resume a local YOLO or RT-DETR detector")
    train.add_argument("--weights", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--data", required=True, type=Path)
    train.add_argument("--split-policy", type=Path, help="Verify the YOLO export excluded final sequence IDs")
    train.add_argument("--kind", choices=("yolo", "rtdetr"), default="yolo")
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--resolution", type=int, default=640)
    train.add_argument("--batch", type=int, default=16)
    train.add_argument("--nominal-batch", type=int, default=64)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--freeze", type=int, default=0)
    train.add_argument("--amp", action="store_true")
    train.add_argument("--memory-mb", type=int)
    train.add_argument("--seed", type=int, default=19)

    export = sub.add_parser("export-detector", help="Export a local YOLO model as ONNX or a TensorRT engine")
    export.add_argument("--weights", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)
    export.add_argument("--format", choices=("onnx", "engine"), required=True)
    export.add_argument("--device", default="cpu")
    export.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    export.add_argument("--resolution", type=int, default=640)
    export.add_argument("--batch", type=int, default=1)
    export.add_argument("--dynamic", action="store_true")

    appearance = sub.add_parser("export-appearance", help="Export a local appearance checkpoint as ONNX")
    appearance.add_argument("--weights", required=True, type=Path)
    appearance.add_argument("--output", required=True, type=Path)
    appearance.add_argument("--device", default="cpu")
    appearance.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")

    for name in ("evaluate-mot", "evaluate-detection", "evaluate-events"):
        evaluator = sub.add_parser(name, help=f"Compute established metrics for {name.split('-')[1]}")
        evaluator.add_argument("--ground-truth", type=Path, required=True)
        prediction_help = (
            "DriveSense-X JSONL or a QDTrack prediction directory"
            if name == "evaluate-mot"
            else "DriveSense-X JSONL"
        )
        evaluator.add_argument("--predictions", type=Path, required=True, help=prediction_help)
        evaluator.add_argument("--output", type=Path, required=True)
        if name == "evaluate-detection":
            evaluator.add_argument("--group-by", nargs="*", choices=("weather", "scene", "timeofday"), default=[])
            evaluator.add_argument("--cache-pin", type=Path, required=True)
            evaluator.add_argument("--split-policy", type=Path, help="Exclude final MOT videos from DET development AP")
            evaluator.add_argument("--classes", nargs="+", choices=DET_CLASSES, help="Matched DET category population")

    forecast_train = sub.add_parser("train-forecast", help="Train a GRU or Transformer from train tracks")
    forecast_arguments(forecast_train, ("gru", "lstm", "transformer"))
    forecast_train.add_argument("--epochs", type=int, default=10)
    forecast_train.add_argument("--batch", type=int, default=128)
    forecast_train.add_argument("--accumulate", type=int, default=1)
    forecast_train.add_argument("--seed", type=int, default=19)
    forecast_train.add_argument("--lr", type=float, default=0.001)
    forecast_train.add_argument("--amp", action="store_true")
    forecast_train.add_argument("--resume", type=Path)

    forecast_eval = sub.add_parser("evaluate-forecast", help="Evaluate image-plane ADE/FDE on validation tracks")
    forecast_arguments(forecast_eval, ("constant-velocity", "kalman"))
    forecast_eval.add_argument("--checkpoint", type=Path)

    for name in ("experiment-plan", "run-experiments"):
        experiment = sub.add_parser(name, help="Resolve a matrix and optionally evaluate each tracking case")
        experiment.add_argument("--matrix", required=True, type=Path)
        experiment.add_argument("--config", required=True, type=Path)
        experiment.add_argument("--case", action="append")
        experiment.add_argument("--output", required=True, type=Path)
        experiment.add_argument("--cache", type=Path)
        experiment.add_argument("--cache-pin", type=Path)
        experiment.add_argument("--split-policy", type=Path)
        if name == "run-experiments":
            experiment.add_argument("--capture-detector-input", action="store_true")
            experiment.add_argument("--capture-mot-detections", action="store_true")
            experiment.add_argument("--source", required=True)
            experiment.add_argument("--source-kind", choices=("video", "sequence", "mot"), required=True)
            experiment.add_argument("--ground-truth", type=Path)
            experiment.add_argument("--evaluation-role", choices=("train", "development", "final"))
            experiment.add_argument("--final-seal", type=Path)
        else:
            experiment.add_argument("--seal-final", action="store_true", help="Freeze case configs and model/cache digests")
            experiment.add_argument("--source", help="BDD image directory for the core final seal")
            experiment.add_argument("--ground-truth", type=Path, help="BDD raw annotations for the core final seal")

    split = sub.add_parser("make-sequence-policy", help="Seal disjoint BDD100K MOT train, development and final sequences")
    split.add_argument("--root", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=19)
    split.add_argument("--development-fraction", type=float, default=0.5)

    report = sub.add_parser("report", help="Collect measured values and file digests across experiments")
    report.add_argument("--input", nargs="+", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)

    bdd_aud = sub.add_parser("audit-bdd-evidence", help="Audit real RTX A6000 BDD100K Phase 0B artifacts & corridor propagation")
    bdd_aud.add_argument("--repo-root", type=Path, default=Path("."))
    bdd_aud.add_argument("--output", type=Path, default=None)

    bdd_fail = sub.add_parser("audit-bdd-failures", help="Run 100-sequence BDD100K occlusion, miss-streak & correlation root-cause audit")
    bdd_fail.add_argument("--repo-root", type=Path, default=Path("."))
    bdd_fail.add_argument("--output", type=Path, default=None)

    bdd_deep = sub.add_parser("audit-bdd-deep", help="Run real BDD100K Oracle decomposition, scale AP, mechanistic rescue & density quartiles")
    bdd_deep.add_argument("--repo-root", type=Path, default=Path("."))
    bdd_deep.add_argument("--output", type=Path, default=None)

    tr_abl = sub.add_parser("ablate-trackers", help="Run 4-regime classical MOT tracker stress ablation (SORT/ByteTrack/OC-SORT/BoT-SORT/DriveSense)")
    tr_abl.add_argument("--frames", type=int, default=45)
    tr_abl.add_argument("--seed", type=int, default=42)
    tr_abl.add_argument("--output", type=Path, default=None)

    det_loss = sub.add_parser("benchmark-det-losses", help="Run Crowded NMS/Soft-NMS/DIoU/WBF, GIoU/DIoU/CIoU & Focal/Prior-Shift benchmark")
    det_loss.add_argument("--seed", type=int, default=19)
    det_loss.add_argument("--output", type=Path, default=None)

    # --- Pillar 2: Classical 3D AD Perception, Calibration & Localization ---
    homog = sub.add_parser("calibrate-homography", help="Calibrate 3x3 image-to-ground homography via Hartley-DLT or RANSAC")
    homog.add_argument("--correspondences", required=True, type=Path, help="JSON with image_points_uv and ground_points_xy")
    homog.add_argument("--output", required=True, type=Path)
    homog.add_argument("--camera-id", default="roadside_cam")
    homog.add_argument("--ransac", action="store_true", help="Enable RANSAC outlier rejection before DLT refinement")
    homog.add_argument("--inlier-threshold", type=float, default=0.35)
    homog.add_argument("--seed", type=int, default=19)

    l3 = sub.add_parser("detect-lidar-3d", help="Run 3D LiDAR RANSAC + KD-Tree DBSCAN + L-Shape vs PCA vs AABB benchmark")
    l3.add_argument("--frames", type=int, default=6)
    l3.add_argument("--seed", type=int, default=42)
    l3.add_argument("--output", type=Path, default=None)

    clf = sub.add_parser("fuse-camera-lidar", help="Run 3D Camera-LiDAR frustum Hungarian fusion & extrinsic drift recovery benchmark")
    clf.add_argument("--frames", type=int, default=5)
    clf.add_argument("--seed", type=int, default=42)
    clf.add_argument("--output", type=Path, default=None)

    lc = sub.add_parser("calibrate-lidar-cam", help="Run 6-DoF LiDAR-Camera SE(3) extrinsic calibration (GNC-IRLS vs L2 GN)")
    lc.add_argument("--trials", type=int, default=6)
    lc.add_argument("--seed", type=int, default=42)
    lc.add_argument("--output", type=Path, default=None)

    nd = sub.add_parser("register-ndt-3d", help="Run Multi-Res 3D NDT point-cloud registration on SE(3) vs ICP")
    nd.add_argument("--trials", type=int, default=6)
    nd.add_argument("--seed", type=int, default=42)
    nd.add_argument("--output", type=Path, default=None)

    vo = sub.add_parser("solve-epipolar-vo", help="Run Monocular 3D Epipolar Visual Odometry (Hartley 8-pt + RANSAC + Cheirality)")
    vo.add_argument("--frames", type=int, default=10)
    vo.add_argument("--seed", type=int, default=42)
    vo.add_argument("--output", type=Path, default=None)

    vcmc = sub.add_parser("benchmark-visual-cmc", help="Run real-pixel Shi-Tomasi + Pyramidal Lucas-Kanade + RANSAC Camera Motion Compensation benchmark")
    vcmc.add_argument("--frames", type=int, default=18)
    vcmc.add_argument("--seed", type=int, default=42)
    vcmc.add_argument("--output", type=Path, default=None)

    bev_occ = sub.add_parser("benchmark-bev-occupancy", help="Run Bayesian Log-Odds BEV Occupancy Grid, Bresenham Ray-Casting, EDT Costmap & V2I Fusion")
    bev_occ.add_argument("--steps", type=int, default=20)
    bev_occ.add_argument("--seed", type=int, default=42)
    bev_occ.add_argument("--output", type=Path, default=None)

    ctra = sub.add_parser("benchmark-ctra-ekf", help="Run 5-state Nonlinear CTRA EKF/UKF multi-sensor fusion (LiDAR + Polar Doppler Radar + Chi2 gating)")
    ctra.add_argument("--steps", type=int, default=120)
    ctra.add_argument("--seed", type=int, default=42)
    ctra.add_argument("--output", type=Path, default=None)

    ipm = sub.add_parser("benchmark-ipm-lanes", help="Run Monocular Pinhole IPM Homography + RANSAC quadratic lane perception benchmark")
    ipm.add_argument("--frames", type=int, default=12)
    ipm.add_argument("--seed", type=int, default=42)
    ipm.add_argument("--output", type=Path, default=None)

    st_d = sub.add_parser("benchmark-stereo-depth", help="Run real-pixel 5x5 Census + 4-Dir SGM + LRC stereo depth & 3D point-cloud benchmark")
    st_d.add_argument("--seed", type=int, default=19)
    st_d.add_argument("--output", type=Path, default=None)

    sb = sub.add_parser("benchmark-surround-bev", help="Run 4-camera 360-deg SE(3) surround BEV stitching & cross-camera track handover")
    sb.add_argument("--frames", type=int, default=35)
    sb.add_argument("--seed", type=int, default=19)
    sb.add_argument("--gif", type=Path, default=None, help="Optional output path for animated 360 surround GIF")
    sb.add_argument("--output", type=Path, default=None)

    # --- Pillar 3: Real-Time Edge Runtime, Quantization, Compiler & Storage ---
    ap = sub.add_parser("benchmark-async", help="Benchmark OS-threaded async ring-buffer pipeline vs sync & blocking FIFO")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--output", type=Path, default=None)

    qr = sub.add_parser("audit-quant-roofline", help="Audit FP32/FP16/Per-Channel INT8 PTQ fidelity & Roofline across edge GPUs")
    qr.add_argument("--output", type=Path, default=None)

    ep = sub.add_parser("profile-edge-runtime", help="Run TensorRT-style KL-divergence INT8 calibration & crop micro-batching profiler")
    ep.add_argument("--repo-root", type=Path, default=Path("."))
    ep.add_argument("--output", type=Path, default=None)

    ckb = sub.add_parser("benchmark-cpu-kernels", help="Run live CPU wall-clock microbenchmarks (SIMD IoU, 3D cKDTree, Hungarian, CRC-16 LUT V2X)")
    ckb.add_argument("--seed", type=int, default=42)
    ckb.add_argument("--output", type=Path, default=None)

    ort_b = sub.add_parser("benchmark-onnx-edge", help="Run live ONNX Runtime FP32 vs INT8 PTQ & BDD100K selective workload benchmark")
    ort_b.add_argument("--seed", type=int, default=19)
    ort_b.add_argument("--repo-root", type=Path, default=Path("."))
    ort_b.add_argument("--output", type=Path, default=None)

    rtos_b = sub.add_parser("benchmark-rtos-systems", help="Run Quadtree vs Spatial Hash, RTOS EDF/RMA/RTA & Zero-Copy Ring Slab benchmark")
    rtos_b.add_argument("--seed", type=int, default=19)
    rtos_b.add_argument("--output", type=Path, default=None)

    tc = sub.add_parser("compile-edge-graph", help="Run Edge Tensor Compiler Operator Fusion & Liveness Memory-Arena Packing Audit")
    tc.add_argument("--seed", type=int, default=42)
    tc.add_argument("--output", type=Path, default=None)

    edge = sub.add_parser("optimize-edge", help="Optimize real-time detector/precision/budget config via hardware roofline model")
    edge.add_argument("--hardware", choices=("rtx_a6000", "rtx_4060_laptop", "jetson_agx_orin", "jetson_orin_nano"), default="jetson_agx_orin")
    edge.add_argument("--target-fps", type=float, default=30.0)
    edge.add_argument("--avg-objects", type=int, default=12)
    edge.add_argument("--output", type=Path, default=None)

    s_in = sub.add_parser("store-ingest", help="Ingest DriveSense-X tracks JSONL into persistent SQLite WAL telemetry store")
    s_in.add_argument("--db", required=True, type=Path)
    s_in.add_argument("--predictions", required=True, type=Path)
    s_in.add_argument("--label", default=None)
    s_in.add_argument("--homography", type=Path, default=None)

    s_q = sub.add_parser("store-query", help="Query stored runs, spatial heatmaps, anomalies, or CSV export from SQLite store")
    s_q.add_argument("--db", required=True, type=Path)
    s_q.add_argument("--run-id", type=int, default=None)
    s_q.add_argument("--severity", choices=("LOW", "MEDIUM", "HIGH"), default=None)
    s_q.add_argument("--kind", default=None)
    s_q.add_argument("--heatmap", action="store_true")
    s_q.add_argument("--class-group", choices=("all", "vehicle", "vru"), default="all")
    s_q.add_argument("--export-csv", type=Path, default=None)

    # --- Pillar 4: Classical Motion Prediction, Planning & V2I Fusion ---
    sa = sub.add_parser("train-social-attn", help="Train pure-NumPy Social Self-Attention Trajectory Transformer")
    sa.add_argument("--seed", type=int, default=19)
    sa.add_argument("--output", type=Path, default=None)

    ha = sub.add_parser("plan-hybrid-astar", help="Run Kinodynamic Hybrid A* curbside parking benchmark")
    ha.add_argument("--output", type=Path, default=None)

    fr = sub.add_parser("plan-frenet-lattice", help="Run Werling Frenet optimal lattice curved-road overtake benchmark")
    fr.add_argument("--output", type=Path, default=None)

    nm = sub.add_parser("plan-bicycle-nmpc", help="Run Kinematic Bicycle NMPC 2D dynamic avoidance benchmark")
    nm.add_argument("--output", type=Path, default=None)

    ptc = sub.add_parser("track-path-control", help="Benchmark Pure Pursuit vs Stanley vs Discrete-Time DARE LQR lateral tracking")
    ptc.add_argument("--speed", type=float, default=13.0, help="Cruise speed (m/s)")
    ptc.add_argument("--seed", type=int, default=42)
    ptc.add_argument("--output", type=Path, default=None)

    gan = sub.add_parser("navigate-grid-astar", help="Run Occupancy Grid -> EDT Costmap -> A* -> Cubic Spline -> DARE LQR navigation benchmark")
    gan.add_argument("--seed", type=int, default=42)
    gan.add_argument("--output", type=Path, default=None)

    beh = sub.add_parser("simulate-ad-behavior", help="Run 4-stack Hierarchical AD Behavior FSM + IDM + MOBIL + Quintic + DARE LQR simulator")
    beh.add_argument("--seeds", nargs="+", type=int, default=[19, 31, 47])
    beh.add_argument("--duration", type=float, default=28.0)
    beh.add_argument("--output", type=Path, default=None)

    mppi_p = sub.add_parser("plan-mppi", help="Run vectorized Model Predictive Path Integral (MPPI) sampling-based dynamic avoidance benchmark")
    mppi_p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42])
    mppi_p.add_argument("--samples", type=int, default=256)
    mppi_p.add_argument("--horizon", type=int, default=22)
    mppi_p.add_argument("--output", type=Path, default=None)

    amcl_p = sub.add_parser("benchmark-amcl-localization", help="Run KLD-Adaptive Augmented AMCL particle filter localization & kidnapped-robot benchmark")
    amcl_p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42])
    amcl_p.add_argument("--steps", type=int, default=64)
    amcl_p.add_argument("--output", type=Path, default=None)

    mot_v = sub.add_parser("verify-mot-metrics", help="Run exact HOTA / DetA / AssA / MOTA / IDF1 verifier & failure-mode sensitivity suite")
    mot_v.add_argument("--frames", type=int, default=40)
    mot_v.add_argument("--seed", type=int, default=19)
    mot_v.add_argument("--output", type=Path, default=None)

    bev_tf = sub.add_parser("benchmark-bev-transformer", help="Run Flat IPM vs Lift-Splat-Shoot vs 3D-PE BEV Cross-Attention benchmark")
    bev_tf.add_argument("--train", type=int, default=32)
    bev_tf.add_argument("--test", type=int, default=14)
    bev_tf.add_argument("--seed", type=int, default=19)
    bev_tf.add_argument("--output", type=Path, default=None)

    sqp = sub.add_parser("optimize-spline-qp", help="Run Apollo-style Piecewise-Jerk Corridor QP (ADMM) + Friction-Circle Velocity Profiler")
    sqp.add_argument("--output", type=Path, default=None)

    dcon = sub.add_parser("benchmark-distributed-consensus", help="Run Distributed V2X Graph Laplacian, Covariance Intersection & Byzantine Resilience benchmark")
    dcon.add_argument("--trials", type=int, default=50)
    dcon.add_argument("--seed", type=int, default=19)
    dcon.add_argument("--output", type=Path, default=None)

    vio_p = sub.add_parser("benchmark-imu-vio", help="Run Forster On-Manifold IMU Preintegration & Tightly-Coupled VIO Factor Graph benchmark")
    vio_p.add_argument("--seed", type=int, default=19)
    vio_p.add_argument("--output", type=Path, default=None)

    ood_p = sub.add_parser("benchmark-ood-uncertainty", help="Run Deep Ensemble Uncertainty Decomposition, Temp Scaling, Energy OOD & Split Conformal benchmark")
    ood_p.add_argument("--seed", type=int, default=19)
    ood_p.add_argument("--output", type=Path, default=None)

    sys_p = sub.add_parser("benchmark-systems-roofline", help="Run AoS vs SoA SIMD, Tiled GEMM Roofline, SPSC Ring & Embedded Hardware Ledger benchmark")
    sys_p.add_argument("--seed", type=int, default=19)
    sys_p.add_argument("--output", type=Path, default=None)

    stitch = sub.add_parser("stitch-tracklets", help="Globally stitch fragmented tracks across occlusions via DAG min-cost path cover")
    stitch.add_argument("--predictions", required=True, type=Path, help="Input tracks JSONL path")
    stitch.add_argument("--output", required=True, type=Path, help="Output stitched tracks JSONL path")
    stitch.add_argument("--max-gap", type=float, default=3.2, help="Maximum occlusion gap duration (s)")
    stitch.add_argument("--max-mahalanobis", type=float, default=3.2, help="Kinematic Mahalanobis gating threshold")

    v2x_enc = sub.add_parser("encode-v2x", help="Encode tracks JSONL into binary CRC-16 ETSI TS 103 324 CPM stream")
    v2x_enc.add_argument("--predictions", required=True, type=Path, help="Input tracks JSONL path")
    v2x_enc.add_argument("--output", required=True, type=Path, help="Output binary ETSI CPM stream path (.bin)")
    v2x_enc.add_argument("--include-reid", action="store_true", help="Include INT8 quantized 16-D appearance descriptors")
    v2x_enc.add_argument("--station-id", type=int, default=1001, help="ETSI ITS Station ID")

    conv = sub.add_parser("convert-tracks", help="Convert tracks between DriveSense-X JSONL, KITTI, MOTChallenge, and SUMO FCD XML")
    conv.add_argument("--from", dest="src_fmt", required=True, choices=("drivesense", "kitti", "mot", "sumo_fcd"))
    conv.add_argument("--to", dest="dst_fmt", required=True, choices=("drivesense", "kitti", "mot", "sumo_fcd"))
    conv.add_argument("--input", required=True, type=Path)
    conv.add_argument("--output", required=True, type=Path)
    conv.add_argument("--sequence", default="seq_0000", help="Sequence identifier when importing external formats")

    # --- Pillar 5: Intuitive Smart-Transport Bridge, 5-Layer Integration & Workbench ---
    traffic = sub.add_parser("analyze-traffic", help="Run Edie flow, virtual sensors, anomaly monitor & IMM backtest on tracks JSONL")
    traffic.add_argument("--predictions", required=True, type=Path)
    traffic.add_argument("--output", required=True, type=Path)
    traffic.add_argument("--homography", type=Path, help="Optional calibrated homography JSON contract")
    traffic.add_argument("--forecast-history", type=int, default=5)
    traffic.add_argument("--forecast-horizon", type=int, default=5)

    e2e = sub.add_parser("run-ad-corridor", help="Run 5-layer closed-loop Autonomous Driving & Cooperative Corridor benchmark")
    e2e.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37, 53])
    e2e.add_argument("--output", type=Path, default=None)

    bench = sub.add_parser("benchmark-system", help="Run core cooperative MOT, IMM, deadline controller, signal & tracker benchmarks")
    bench.add_argument("--output", required=True, type=Path, help="Output directory for JSON benchmark reports")
    bench.add_argument("--seeds", nargs="+", type=int, default=[19, 31, 47])

    gif = sub.add_parser("render-bev-gif", help="Render animated Camera+BEV+IMM diagnostic GIF from tracks JSONL (zero OpenCV)")
    gif.add_argument("--predictions", required=True, type=Path)
    gif.add_argument("--output", required=True, type=Path)
    gif.add_argument("--max-frames", type=int, default=50)
    gif.add_argument("--stride", type=int, default=1)
    gif.add_argument("--fps", type=float, default=5.0)

    tables = sub.add_parser("export-tables", help="Generate 37 booktabs LaTeX tables from system benchmark JSON")
    tables.add_argument("--report", required=True, type=Path)
    tables.add_argument("--output-dir", required=True, type=Path)

    fres = sub.add_parser("fault-resilience", help="Run 7-fault AD dependability & compound-fault CTMC resilience stress benchmark")
    fres.add_argument("--seed", type=int, default=19)
    fres.add_argument("--trials", type=int, default=24)
    fres.add_argument("--output", type=Path, default=None)

    cq = sub.add_parser("benchmark-coop-queue", help="Run ID-free cooperative queue sensing & FIFO signal timing benchmark")
    cq.add_argument("--seed", type=int, default=107)
    cq.add_argument("--delay-ms", type=float, default=500.0)
    cq.add_argument("--loss", type=float, default=0.10)
    cq.add_argument("--visible-slots", type=int, default=4)
    cq.add_argument("--output", type=Path, default=None)

    aud = sub.add_parser("audit-dossier", help="Audit core artifacts (SHA-256 + Holm-Bonferroni) and export offline HTML dossier")
    aud.add_argument("--repo-root", type=Path, default=Path("."))
    aud.add_argument("--output", type=Path, default=None, help="Output offline HTML dossier path")

    dash = sub.add_parser("dashboard", help="Launch local zero-dependency 6-Tab CS Autonomous Driving & ITS Workbench")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--port", type=int, default=8765)
    dash.add_argument("--open", action="store_true", help="Open workbench in default browser")
    return cli


def doctor(args):
    usage = shutil.disk_usage(args.storage)
    result = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "storage_free_gib": round(usage.free / 2**30, 2),
        "dependencies": engine_versions(),
        "curl": shutil.which("curl"),
        "nvidia_smi": None,
    }
    smi = shutil.which("nvidia-smi")
    if smi:
        query = subprocess.run([smi], capture_output=True, text=True, timeout=15, check=False)
        result["nvidia_smi"] = query.stdout.strip()
    if args.config:
        result["experiment"] = runtime_manifest(load_config(args.config.resolve()))
    if args.require_cuda:
        cuda = CudaMeasurements("cuda:0")
        result["torch_cuda_free_mib"] = cuda.free_bytes() / 2**20
    return result


def run(args):
    if args.command == "make-sequence-policy":
        from .datasets.partitions import create_policy

        return create_policy(args.root, args.output, seed=args.seed, development_fraction=args.development_fraction)
    if args.command == "doctor":
        return doctor(args)
    if args.command == "report":
        result = {
            "files": [
                {"path": str(path.resolve()), "sha256": digest_file(path)["sha256"], "result": read_json(path)}
                for path in args.input
            ]
        }
        write_json(args.output, result)
        return result
    if args.command == "audit-bdd-evidence":
        from .analytics import run_bdd_real_evidence_audit

        res = run_bdd_real_evidence_audit(args.repo_root)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-bdd-failures":
        from .analytics import run_bdd_failure_diagnostics

        res = run_bdd_failure_diagnostics(args.repo_root)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-bdd-deep":
        from .analytics import run_bdd_deep_diagnostics

        res = run_bdd_deep_diagnostics(args.repo_root)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-cpu-kernels":
        from .analytics import run_cpu_systems_kernel_benchmark

        res = run_cpu_systems_kernel_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-visual-cmc":
        from .cooperation import run_visual_cmc_benchmark

        res = run_visual_cmc_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-bev-occupancy":
        from .cooperation import run_bev_occupancy_grid_benchmark

        res = run_bev_occupancy_grid_benchmark(n_steps=args.steps, seed=args.seed, include_snapshots=False)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "ablate-trackers":
        from .tracking import run_tracker_stress_ablation

        res = run_tracker_stress_ablation(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "track-path-control":
        from .planning import benchmark_lateral_path_tracking

        res = benchmark_lateral_path_tracking(cruise_speed_mps=args.speed, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command in ("infer", "cache-detections"):
        from .runtime import cache_detections, infer

        cfg = load_config(args.config.resolve())
        return (infer if args.command == "infer" else cache_detections)(args, cfg)
    if args.command == "export-appearance":
        from .deployment import export_appearance

        return export_appearance(args)
    if args.command in ("train-detector", "export-detector"):
        from .detectors import export_detector, train_detector

        return (train_detector if args.command == "train-detector" else export_detector)(args)
    if args.command in ("evaluate-mot", "evaluate-detection"):
        from .evaluation import evaluate_detection, evaluate_mot

        return (evaluate_mot if args.command == "evaluate-mot" else evaluate_detection)(args)
    if args.command == "evaluate-events":
        from .events import evaluate_events

        return evaluate_events(args)
    if args.command in ("experiment-plan", "run-experiments"):
        from .experiments import execute

        return execute(args)
    if args.command == "analyze-traffic":
        from .analytics import process_tracks_jsonl_full_analytics

        result = process_tracks_jsonl_full_analytics(
            args.predictions,
            homography_path=args.homography,
            forecast_history=args.forecast_history,
            forecast_horizon=args.forecast_horizon,
        )
        write_json(args.output, result)
        return result
    if args.command == "calibrate-homography":
        import numpy as np
        from .cooperation import HomographyGroundProjector, fit_homography_dlt, fit_homography_ransac

        payload = read_json(args.correspondences)
        uv = np.asarray(payload["image_points_uv"], dtype=np.float64)
        xy = np.asarray(payload["ground_points_xy"], dtype=np.float64)
        fit = (
            fit_homography_ransac(uv, xy, inlier_threshold_m=args.inlier_threshold, seed=args.seed)
            if args.ransac
            else fit_homography_dlt(uv, xy)
        )
        proj = HomographyGroundProjector(
            fit.matrix,
            camera_id=args.camera_id,
            reprojection_rmse_m=fit.reprojection_rmse_m,
            inlier_ratio=fit.inlier_ratio,
        )
        saved = proj.save(args.output)
        return {
            "output": str(saved),
            "camera_id": args.camera_id,
            "method": "ransac_hartley_dlt" if args.ransac else "hartley_dlt",
            "num_correspondences": fit.num_correspondences,
            "inlier_count": fit.inlier_count,
            "inlier_ratio": fit.inlier_ratio,
            "reprojection_rmse_m": fit.reprojection_rmse_m,
            "max_error_m": fit.max_error_m,
        }
    if args.command == "detect-lidar-3d":
        from .cooperation import run_lidar_3d_detection_benchmark

        res = run_lidar_3d_detection_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "fuse-camera-lidar":
        from .cooperation import run_camera_lidar_fusion_benchmark

        res = run_camera_lidar_fusion_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "calibrate-lidar-cam":
        from .cooperation import run_lidar_camera_extrinsic_benchmark

        res = run_lidar_camera_extrinsic_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "register-ndt-3d":
        from .cooperation import run_ndt_3d_registration_benchmark

        res = run_ndt_3d_registration_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-epipolar-vo":
        from .cooperation import run_epipolar_vo_benchmark

        res = run_epipolar_vo_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-ctra-ekf":
        from .tracking import run_ctra_ekf_sensor_fusion_benchmark

        res = run_ctra_ekf_sensor_fusion_benchmark(n_steps=args.steps, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-ipm-lanes":
        from .cooperation import run_ipm_lane_perception_benchmark

        res = run_ipm_lane_perception_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-async":
        from .runtime_async_pipeline import benchmark_async_realtime_pipeline

        res = benchmark_async_realtime_pipeline(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-quant-roofline":
        from .analytics import benchmark_edge_quantization_and_roofline

        res = benchmark_edge_quantization_and_roofline()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "profile-edge-runtime":
        from .analytics import run_edge_runtime_profiler

        res = run_edge_runtime_profiler(args.repo_root)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "compile-edge-graph":
        from .analytics import run_tensor_compiler_fusion_benchmark

        res = run_tensor_compiler_fusion_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-social-attn":
        from .learning.transformer_trajectory_predictor import benchmark_social_attention_transformer

        res = benchmark_social_attention_transformer(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-hybrid-astar":
        from .planning import benchmark_hybrid_astar_curbside_dropoff

        res = benchmark_hybrid_astar_curbside_dropoff()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-frenet-lattice":
        from .planning import benchmark_frenet_optimal_lattice_curved_road

        res = benchmark_frenet_optimal_lattice_curved_road()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-bicycle-nmpc":
        from .planning import benchmark_bicycle_nmpc_2d_avoidance

        res = benchmark_bicycle_nmpc_2d_avoidance()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "navigate-grid-astar":
        from .planning import run_grid_astar_navigation_benchmark

        res = run_grid_astar_navigation_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "simulate-ad-behavior":
        from .planning import run_behavior_idm_mobil_benchmark

        res = run_behavior_idm_mobil_benchmark(seeds=tuple(int(s) for s in args.seeds), duration_s=args.duration)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-mppi":
        from .planning import run_mppi_planner_benchmark

        res = run_mppi_planner_benchmark(
            seeds=tuple(int(s) for s in args.seeds),
            num_samples=args.samples,
            horizon=args.horizon,
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-amcl-localization":
        from .cooperation import run_amcl_localization_benchmark

        res = run_amcl_localization_benchmark(seeds=tuple(int(s) for s in args.seeds), num_steps=args.steps)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "verify-mot-metrics":
        from .analytics import run_mot_metrics_verifier_benchmark

        res = run_mot_metrics_verifier_benchmark(num_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-bev-transformer":
        from .learning import run_bev_transformer_lift_benchmark

        res = run_bev_transformer_lift_benchmark(num_train=args.train, num_test=args.test, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-spline-qp":
        from .planning import run_spline_qp_trajectory_benchmark

        res = run_spline_qp_trajectory_benchmark()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-distributed-consensus":
        from .cooperation import run_distributed_consensus_benchmark

        res = run_distributed_consensus_benchmark(num_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-imu-vio":
        from .cooperation import run_imu_preintegration_vio_benchmark

        res = run_imu_preintegration_vio_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-ood-uncertainty":
        from .learning import run_ood_uncertainty_benchmark

        res = run_ood_uncertainty_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-systems-roofline":
        from .analytics import run_systems_memory_roofline_benchmark

        res = run_systems_memory_roofline_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-det-losses":
        from .learning import run_detection_postproc_benchmark

        res = run_detection_postproc_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-stereo-depth":
        from .cooperation import run_stereo_depth_benchmark

        res = run_stereo_depth_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-surround-bev":
        from .cooperation import render_surround_bev_gif, run_surround_bev_benchmark

        if args.gif is not None:
            res = render_surround_bev_gif(args.gif, num_frames=args.frames, seed=args.seed)
        else:
            res = run_surround_bev_benchmark(num_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-onnx-edge":
        from .analytics import run_onnx_edge_runtime_benchmark

        res = run_onnx_edge_runtime_benchmark(seed=args.seed, repo_root=args.repo_root)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-rtos-systems":
        from .analytics import run_realtime_systems_benchmark

        res = run_realtime_systems_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-ad-corridor":
        from .simulation import benchmark_ad_corridor_integration

        res = benchmark_ad_corridor_integration(seeds=tuple(int(s) for s in args.seeds))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-system":
        from .analytics import run_multi_tracker_corridor_comparison
        from .cooperation import (
            benchmark_extrinsic_drift_recovery,
            benchmark_tracklet_stitching,
            benchmark_v2x_congestion_and_aoi,
            evaluate_multi_rsu_corridor_handoff,
            run_zero_oracle_bandwidth_benchmark,
        )
        from .deployment_profiler import benchmark_edge_hardware_matrix
        from .forecasting_prob import benchmark_maneuver_forecasting
        from .planning import benchmark_cbf_glosa_planning
        from .smart_transport import (
            benchmark_arterial_coordination,
            benchmark_signal_control_suite,
        )
        from .tracking.deadline_controller import benchmark_deadline_controllers_multiseed

        seeds = tuple(int(s) for s in args.seeds)
        out_dir = args.output.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "protocol": "drivesense-core-system-benchmarks-v3",
            "seeds": list(seeds),
            "zero_oracle_cooperative_mot": run_zero_oracle_bandwidth_benchmark(seeds=seeds),
            "multi_rsu_handoff": evaluate_multi_rsu_corridor_handoff(seeds=seeds),
            "extrinsic_self_calibration": benchmark_extrinsic_drift_recovery(seed=seeds[0]),
            "v2x_congestion_aoi": benchmark_v2x_congestion_and_aoi(seeds=seeds),
            "tracklet_graph_stitching": benchmark_tracklet_stitching(seeds=seeds),
            "imm_probabilistic_forecasting": benchmark_maneuver_forecasting(seed=seeds[0]),
            "deadline_controller": benchmark_deadline_controllers_multiseed(seeds=seeds)["summary"],
            "adaptive_signal_control": benchmark_signal_control_suite(seeds=seeds)["summary"],
            "cbf_glosa_planning": benchmark_cbf_glosa_planning(seeds=seeds)["summary"],
            "arterial_coordination": benchmark_arterial_coordination(seeds=seeds)["summary"],
            "edge_hardware_matrix": benchmark_edge_hardware_matrix(),
            "multi_tracker_corridor": run_multi_tracker_corridor_comparison(
                seed=seeds[0], export_tracks_jsonl=out_dir / "demo_corridor.tracks.jsonl",
            ),
        }
        write_json(out_dir / "system_benchmarks.json", report)
        return {"output": str(out_dir / "system_benchmarks.json"), "seeds": list(seeds)}
    if args.command == "render-bev-gif":
        from .analytics import render_tracks_bev_gif

        return render_tracks_bev_gif(
            args.predictions,
            args.output,
            max_frames=args.max_frames,
            stride=args.stride,
            fps=args.fps,
        )
    if args.command == "export-tables":
        from .analytics import export_system_benchmark_tables

        return export_system_benchmark_tables(args.report, args.output_dir)
    if args.command == "audit-dossier":
        from .analytics import export_offline_html_dossier

        return export_offline_html_dossier(args.repo_root, output_html=args.output)
    if args.command == "store-ingest":
        from .storage import TelemetryStore

        with TelemetryStore(args.db) as store:
            return store.ingest_tracks_jsonl(
                args.predictions, run_label=args.label, homography_path=args.homography,
            )
    if args.command == "store-query":
        from .storage import TelemetryStore

        with TelemetryStore(args.db) as store:
            if args.run_id is None:
                return {"runs": store.compare_runs()}
            out: dict = {"run_id": args.run_id}
            if args.heatmap:
                out["heatmap"] = store.query_spatial_heatmap(args.run_id, class_group=args.class_group)
            out["anomalies"] = store.query_anomalies(
                args.run_id, severity=args.severity, kind=args.kind,
            )
            if args.export_csv is not None:
                out["csv_export"] = store.export_run_csv(args.run_id, args.export_csv)
            return out
    if args.command == "optimize-edge":
        from .deployment_profiler import optimize_edge_deployment

        res = optimize_edge_deployment(
            args.hardware, target_fps=args.target_fps, avg_scene_objects=args.avg_objects,
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "stitch-tracklets":
        from .cooperation import TrackletStitchConfig, stitch_tracks_jsonl

        cfg = TrackletStitchConfig(
            max_gap_s=args.max_gap,
            max_mahalanobis=args.max_mahalanobis,
        )
        return stitch_tracks_jsonl(args.predictions, args.output, cfg=cfg)
    if args.command == "encode-v2x":
        from .cooperation import encode_tracks_jsonl_to_cpm_stream

        return encode_tracks_jsonl_to_cpm_stream(
            args.predictions,
            args.output,
            station_id=args.station_id,
            include_reid_int8=args.include_reid,
        )
    if args.command == "convert-tracks":
        import tempfile
        from .track_io import check_track_paths
        check_track_paths(Path(args.input), Path(args.output))
        from .datasets import (
            dsx_jsonl_to_kitti_tracking,
            dsx_jsonl_to_motchallenge,
            dsx_jsonl_to_sumo_fcd_xml,
            kitti_tracking_to_dsx_jsonl,
            motchallenge_to_dsx_jsonl,
            sumo_fcd_xml_to_dsx_jsonl,
        )

        if args.src_fmt == args.dst_fmt:
            raise ValueError(f"Source and destination format must differ (got {args.src_fmt!r})")

        def _import_to_dsx(src_fmt: str, src_path: Path, dsx_path: Path) -> dict:
            if src_fmt == "kitti":
                return kitti_tracking_to_dsx_jsonl(src_path, dsx_path, sequence_name=args.sequence)
            if src_fmt == "mot":
                return motchallenge_to_dsx_jsonl(src_path, dsx_path, sequence_name=args.sequence)
            return sumo_fcd_xml_to_dsx_jsonl(src_path, dsx_path, sequence_name=args.sequence)

        def _export_from_dsx(dst_fmt: str, dsx_path: Path, dst_path: Path) -> dict:
            if dst_fmt == "kitti":
                return dsx_jsonl_to_kitti_tracking(dsx_path, dst_path)
            if dst_fmt == "mot":
                return dsx_jsonl_to_motchallenge(dsx_path, dst_path)
            return dsx_jsonl_to_sumo_fcd_xml(dsx_path, dst_path)

        if args.dst_fmt == "drivesense":
            return _import_to_dsx(args.src_fmt, args.input, args.output)
        if args.src_fmt == "drivesense":
            return _export_from_dsx(args.dst_fmt, args.input, args.output)
        with tempfile.TemporaryDirectory() as td:
            pivot = Path(td) / "pivot.tracks.jsonl"
            imp = _import_to_dsx(args.src_fmt, args.input, pivot)
            exp = _export_from_dsx(args.dst_fmt, pivot, args.output)
            return {"imported": imp, "exported": exp, "src_fmt": args.src_fmt, "dst_fmt": args.dst_fmt}
    if args.command == "fault-resilience":
        from .simulation import run_fault_injection_resilience_benchmark

        res = run_fault_injection_resilience_benchmark(seed=args.seed, n_trials=args.trials)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "benchmark-coop-queue":
        from .smart_transport import benchmark_cooperative_queue_sensing

        res = benchmark_cooperative_queue_sensing(
            seed=args.seed,
            delay_ms=args.delay_ms,
            loss_rate=args.loss,
            visible_slots=args.visible_slots,
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "dashboard":
        from .dashboard.server import serve_dashboard

        serve_dashboard(host=args.host, port=args.port, open_browser=args.open)
        return {"status": "stopped", "host": args.host, "port": args.port}
    from .forecasting import evaluate_forecast, train_forecaster

    return (train_forecaster if args.command == "train-forecast" else evaluate_forecast)(args)


def main():
    args = parser().parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
        print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    except (OSError, ValueError, RuntimeError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"drivesense: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return int(args.command == "run-experiments" and bool(result["failed"]))


if __name__ == "__main__":
    sys.exit(main())
