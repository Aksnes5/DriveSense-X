"""DriveSense-X V1 research CLI."""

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
    cli = argparse.ArgumentParser(description="DriveSense-X road perception, forecasting, control & ITS research toolkit")
    sub = cli.add_subparsers(dest="command", required=True)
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
        prediction_help = ("DriveSense-X JSONL or a QDTrack prediction directory" if name == "evaluate-mot"
                           else "DriveSense-X JSONL")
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

    traffic = sub.add_parser("analyze-traffic", help="Run Edie flow, virtual sensors, anomaly monitor & IMM backtest on tracks JSONL")
    traffic.add_argument("--predictions", required=True, type=Path)
    traffic.add_argument("--output", required=True, type=Path)
    traffic.add_argument("--homography", type=Path, help="Optional calibrated homography JSON contract")
    traffic.add_argument("--forecast-history", type=int, default=5)
    traffic.add_argument("--forecast-horizon", type=int, default=5)

    homog = sub.add_parser("calibrate-homography", help="Calibrate 3x3 image-to-ground homography via Hartley-DLT or RANSAC")
    homog.add_argument("--correspondences", required=True, type=Path, help="JSON with image_points_uv and ground_points_xy")
    homog.add_argument("--output", required=True, type=Path)
    homog.add_argument("--camera-id", default="roadside_cam")
    homog.add_argument("--ransac", action="store_true", help="Enable RANSAC outlier rejection before DLT refinement")
    homog.add_argument("--inlier-threshold", type=float, default=0.35)
    homog.add_argument("--seed", type=int, default=19)

    bench = sub.add_parser("benchmark-system", help="Run cooperative MOT, IMM forecasting, deadline controller & multi-tracker benchmarks")
    bench.add_argument("--output", required=True, type=Path, help="Output directory for JSON benchmark reports")
    bench.add_argument("--seeds", nargs="+", type=int, default=[19, 31, 47])

    dash = sub.add_parser("dashboard", help="Launch local zero-dependency interactive engineering workbench")
    dash.add_argument("--host", default="127.0.0.1")
    dash.add_argument("--port", type=int, default=8765)
    dash.add_argument("--open", action="store_true", help="Open workbench in default browser")

    gif = sub.add_parser("render-bev-gif", help="Render animated Camera+BEV+IMM diagnostic GIF from tracks JSONL (zero OpenCV)")
    gif.add_argument("--predictions", required=True, type=Path)
    gif.add_argument("--output", required=True, type=Path)
    gif.add_argument("--max-frames", type=int, default=50)
    gif.add_argument("--stride", type=int, default=1)
    gif.add_argument("--fps", type=float, default=5.0)

    tables = sub.add_parser("export-tables", help="Generate publication-ready booktabs LaTeX tables from system benchmark JSON")
    tables.add_argument("--report", required=True, type=Path)
    tables.add_argument("--output-dir", required=True, type=Path)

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

    edge = sub.add_parser("optimize-edge", help="Optimize real-time detector/precision/budget config via hardware roofline model")
    edge.add_argument("--hardware", choices=("rtx_a6000", "rtx_4060_laptop", "jetson_agx_orin", "jetson_orin_nano"), default="jetson_agx_orin")
    edge.add_argument("--target-fps", type=float, default=30.0)
    edge.add_argument("--avg-objects", type=int, default=12)
    edge.add_argument("--output", type=Path, default=None)

    stitch = sub.add_parser("stitch-tracklets", help="Globally stitch fragmented tracks across occlusions via DAG min-cost path cover")
    stitch.add_argument("--predictions", required=True, type=Path, help="Input tracks JSONL path")
    stitch.add_argument("--output", required=True, type=Path, help="Output stitched tracks JSONL path")
    stitch.add_argument("--max-gap", type=float, default=3.2, help="Maximum occlusion gap duration (s)")
    stitch.add_argument("--max-mahalanobis", type=float, default=3.2, help="Kinematic Mahalanobis gating threshold")

    stl = sub.add_parser("verify-stl", help="Run formal Signal Temporal Logic (STL) quantitative safety verification on tracks JSONL")
    stl.add_argument("--predictions", required=True, type=Path, help="Input tracks JSONL path")
    stl.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")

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

    rsu = sub.add_parser("optimize-rsu", help="Submodular greedy RSU roadside sensor placement with (1-1/e) optimality bound")
    rsu.add_argument("--budget", type=int, default=4, help="Maximum number of RSU units to deploy")
    rsu.add_argument("--seed", type=int, default=19)
    rsu.add_argument("--output", type=Path, default=None)

    assign = sub.add_parser("solve-assignment", help="Solve Wardrop User Equilibrium, System Optimum & Pigouvian Congestion Tolls")
    assign.add_argument("--network", choices=("all", "braess", "urban_grid"), default="all")
    assign.add_argument("--output", type=Path, default=None)

    twin = sub.add_parser("run-digital-twin", help="Run closed-loop 8-subsystem Unified Digital Twin pipeline")
    twin.add_argument("--seed", type=int, default=19)
    twin.add_argument("--steps", type=int, default=125)
    twin.add_argument("--db", type=Path, default=None, help="Optional SQLite WAL database path")
    twin.add_argument("--gif", type=Path, default=None, help="Optional animated GIF output path")
    twin.add_argument("--output", type=Path, default=None, help="Optional JSON report output path")

    sotif = sub.add_parser("falsify-sotif", help="Run ISO 21448 SOTIF 5D LHS + Evolutionary STL Adversarial Falsifier")
    sotif.add_argument("--samples", type=int, default=24, help="Number of 5D Latin-Hypercube corner cases")
    sotif.add_argument("--evo", type=int, default=8, help="Evolutionary refinement steps around worst cases")
    sotif.add_argument("--seed", type=int, default=19)
    sotif.add_argument("--output", type=Path, default=None)

    amod = sub.add_parser("dispatch-amod", help="Simulate Shared Autonomous Mobility-on-Demand (AMoD) Ride-Pooling & Rebalancing")
    amod.add_argument("--strategy", choices=("all", "greedy_nearest", "hungarian_batch", "pooling_plus_rebalancing"), default="all")
    amod.add_argument("--seed", type=int, default=19)
    amod.add_argument("--output", type=Path, default=None)

    mm = sub.add_parser("map-match", help="Run Newson-Krumm HMM Viterbi road-network map matching benchmark")
    mm.add_argument("--sigma", type=float, default=10.5, help="Urban-canyon GPS noise sigma (m)")
    mm.add_argument("--seed", type=int, default=19)
    mm.add_argument("--output", type=Path, default=None)

    aim = sub.add_parser("plan-aim", help="Benchmark Signal-Free Cooperative V2I AIM-CBS Intersection Reservation vs Traffic Signals")
    aim.add_argument("--demand-vps", type=float, default=0.20, help="Arrival rate per approach (veh/s)")
    aim.add_argument("--seed", type=int, default=19)
    aim.add_argument("--output", type=Path, default=None)

    od = sub.add_parser("estimate-od", help="Estimate Dynamic Origin-Destination (OD) Matrix from Sparse Link Counts (GLS/IPF + GEH)")
    od.add_argument("--coverage", type=float, default=0.58, help="Fraction of network links equipped with camera virtual loops")
    od.add_argument("--seed", type=int, default=19)
    od.add_argument("--output", type=Path, default=None)

    aud = sub.add_parser("audit-dossier", help="Audit all benchmark artifacts (SHA-256 + Holm-Bonferroni significance) and export offline HTML dossier")
    aud.add_argument("--repo-root", type=Path, default=Path("."))
    aud.add_argument("--output", type=Path, default=None, help="Output offline HTML dossier path")

    ap = sub.add_parser("benchmark-async", help="Benchmark real OS-threaded async ring-buffer pipeline vs sync & blocking FIFO")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--output", type=Path, default=None)

    pki = sub.add_parser("verify-v2x-pki", help="Run V2X HMAC-SHA256 + Replay + Physics MBD + Auto-CRL security benchmark")
    pki.add_argument("--steps", type=int, default=80)
    pki.add_argument("--seed", type=int, default=19)
    pki.add_argument("--output", type=Path, default=None)

    ns = sub.add_parser("optimize-nsga2", help="Solve 10D 4-intersection corridor 3D Pareto frontier via exact NSGA-II")
    ns.add_argument("--seed", type=int, default=19)
    ns.add_argument("--output", type=Path, default=None)

    qr = sub.add_parser("audit-quant-roofline", help="Audit FP32/FP16/Per-Channel INT8 PTQ fidelity & Williams Roofline across edge GPUs")
    qr.add_argument("--seed", type=int, default=19)
    qr.add_argument("--output", type=Path, default=None)

    mg = sub.add_parser("solve-merge-game", help="Solve SVO coupled highway merging game (Non-Interactive vs Stackelberg vs IBR Nash)")
    mg.add_argument("--seed", type=int, default=19)
    mg.add_argument("--output", type=Path, default=None)

    rm = sub.add_parser("run-ramp-metering", help="Simulate macroscopic freeway capacity-drop control (No Metering vs ALINEA vs HERO)")
    rm.add_argument("--output", type=Path, default=None)

    cs = sub.add_parser("run-cosim", help="Run unified closed-loop full-stack co-simulation (IPM, CPM, PKI, CI, ADWIN, CBF-QP, STL)")
    cs.add_argument("--seed", type=int, default=19)
    cs.add_argument("--db", type=Path, default=None, help="Optional SQLite WAL database path for persisting closed-loop run")
    cs.add_argument("--gif", type=Path, default=None, help="Optional output path for 3-stack animated GIF")
    cs.add_argument("--output", type=Path, default=None)

    sa = sub.add_parser("train-social-attn", help="Train pure-NumPy Social Self-Attention Trajectory Transformer with exact grad-check")
    sa.add_argument("--seed", type=int, default=17)
    sa.add_argument("--output", type=Path, default=None)

    pl = sub.add_parser("train-pinn-lwr", help="Train Viscous PINN-LWR PDE traffic density reconstructor from boundary-only sensors")
    pl.add_argument("--seed", type=int, default=23)
    pl.add_argument("--output", type=Path, default=None)

    cq = sub.add_parser("train-offline-cql", help="Train Offline Safe RL Conservative Q-Learning (CQL+FQE) vs Naive FQI")
    cq.add_argument("--seed", type=int, default=42)
    cq.add_argument("--output", type=Path, default=None)

    ci = sub.add_parser("eval-causal-its", help="Evaluate confounded ITS field deployment via Two-Way FE DiD + Doubly-Robust AIPW")
    ci.add_argument("--seed", type=int, default=23)
    ci.add_argument("--output", type=Path, default=None)

    zf = sub.add_parser("verify-zonotope-frs", help="Verify formal Minkowski-Sum Zonotope Forward Reachable Set safety shield")
    zf.add_argument("--scenes", type=int, default=40)
    zf.add_argument("--seed", type=int, default=29)
    zf.add_argument("--output", type=Path, default=None)

    bh = sub.add_parser("run-bus-holding", help="Simulate Daganzo-Pilachowski cooperative transit bus bunching headway control")
    bh.add_argument("--seed", type=int, default=19)
    bh.add_argument("--output", type=Path, default=None)

    vp = sub.add_parser("solve-vrptw", help="Solve urban autonomous freight CVRPTW (Greedy vs Solomon I1 vs SA+2-Opt*)")
    vp.add_argument("--seed", type=int, default=17)
    vp.add_argument("--output", type=Path, default=None)

    vs = sub.add_parser("run-vsl-control", help="Simulate METANET SPECIALIST + MTFC-VSL freeway shockwave suppression")
    vs.add_argument("--output", type=Path, default=None)

    eg = sub.add_parser("optimize-eco-glosa", help="Solve exact Space-Time-Speed Bellman DP multi-signal Eco-Driving GLOSA")
    eg.add_argument("--output", type=Path, default=None)

    ba = sub.add_parser("solve-bundle-adj", help="Run SO(3) Lie-Algebra Schur-Complement Robust 3D Bundle Adjustment")
    ba.add_argument("--seed", type=int, default=19)
    ba.add_argument("--output", type=Path, default=None)

    df = sub.add_parser("plan-diffusion-ddim", help="Train & sample Classifier-Guided Fast DDIM Diffusion Trajectory Planner")
    df.add_argument("--seed", type=int, default=19)
    df.add_argument("--output", type=Path, default=None)

    dr = sub.add_parser("optimize-dro-signal", help="Solve Wasserstein-1 Distributionally Robust (DRO) traffic signal timing LP")
    dr.add_argument("--seed", type=int, default=19)
    dr.add_argument("--output", type=Path, default=None)

    l3 = sub.add_parser("detect-lidar-3d", help="Run 3D LiDAR RANSAC ground segmentation, KD-Tree DBSCAN & L-Shape OBB detection")
    l3.add_argument("--frames", type=int, default=6)
    l3.add_argument("--seed", type=int, default=42)
    l3.add_argument("--output", type=Path, default=None)

    qm = sub.add_parser("train-marl-qmix", help="Train & evaluate CTDE VDN / QMIX Monotonic Mixing Network on 2x2 coupled signal grid")
    qm.add_argument("--episodes", type=int, default=90)
    qm.add_argument("--seed", type=int, default=42)
    qm.add_argument("--output", type=Path, default=None)

    ir = sub.add_parser("plan-informed-rrt", help="Benchmark RRT vs RRT* vs Informed RRT* with prolate ellipse sampling & SAT clearance")
    ir.add_argument("--seeds", type=int, default=6)
    ir.add_argument("--iters", type=int, default=600)
    ir.add_argument("--seed", type=int, default=42)
    ir.add_argument("--output", type=Path, default=None)

    pb = sub.add_parser("verify-pbft-rsu", help="Verify Practical Byzantine Fault-Tolerant (PBFT) RSU consensus & View-Change safety")
    pb.add_argument("--commands", type=int, default=12)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--output", type=Path, default=None)

    rt = sub.add_parser("verify-rtos-pip", help="Verify RTOS Exact RTA, Priority Inheritance Protocol (PIP) & DDS Ring-Buffer QoS")
    rt.add_argument("--horizon-ms", type=int, default=600)
    rt.add_argument("--output", type=Path, default=None)

    rv = sub.add_parser("solve-ridesharing-rtv", help="Solve high-capacity dynamic ridesharing RTV Shareability Graph MILP")
    rv.add_argument("--instances", type=int, default=6)
    rv.add_argument("--seed", type=int, default=42)
    rv.add_argument("--output", type=Path, default=None)

    hj = sub.add_parser("solve-hji-game", help="Solve 3D Hamilton-Jacobi-Isaacs (HJI) Differential Game Reachability BRT PDE")
    hj.add_argument("--seed", type=int, default=42)
    hj.add_argument("--output", type=Path, default=None)

    gt = sub.add_parser("train-st-gat", help="Train Multi-Head Spatio-Temporal Graph Attention Network (ST-GAT) under rerouting")
    gt.add_argument("--epochs", type=int, default=105)
    gt.add_argument("--seed", type=int, default=42)
    gt.add_argument("--output", type=Path, default=None)

    bm = sub.add_parser("solve-bilevel-mpec", help="Solve Bi-Level MPEC congestion pricing, Braess Paradox & Pigouvian equilibrium")
    bm.add_argument("--output", type=Path, default=None)

    lc = sub.add_parser("calibrate-lidar-cam", help="Solve 6-DoF LiDAR-Camera se(3) GNC IRLS extrinsic calibration & frustum fusion")
    lc.add_argument("--trials", type=int, default=6)
    lc.add_argument("--seed", type=int, default=42)
    lc.add_argument("--output", type=Path, default=None)

    no = sub.add_parser("train-neural-ode", help="Train Continuous-Time Neural ODE (RK4 adjoint) on irregular V2X probe streams")
    no.add_argument("--seed", type=int, default=42)
    no.add_argument("--output", type=Path, default=None)

    v2 = sub.add_parser("optimize-ev-v2g", help="Solve Electric Transit Fleet Vehicle-to-Grid (V2G) Smart-Grid LP co-optimization")
    v2.add_argument("--output", type=Path, default=None)

    dc = sub.add_parser("solve-dcs-slam", help="Solve Sparse SE(2) Pose-Graph SLAM with GNC-DCS false loop-closure rejection")
    dc.add_argument("--seeds", type=int, default=4)
    dc.add_argument("--seed", type=int, default=42)
    dc.add_argument("--output", type=Path, default=None)

    bo = sub.add_parser("autotune-gp-bo", help="Run Matérn-5/2 Gaussian Process Bayesian Optimization (EI/UCB) corridor auto-tuner")
    bo.add_argument("--seeds", type=int, default=5)
    bo.add_argument("--budget", type=int, default=34)
    bo.add_argument("--seed", type=int, default=42)
    bo.add_argument("--output", type=Path, default=None)

    ad = sub.add_parser("solve-admm-mpc", help="Solve Consensus ADMM Distributed MPC vs Centralized Global QP across 6 intersections")
    ad.add_argument("--seeds", type=int, default=4)
    ad.add_argument("--seed", type=int, default=42)
    ad.add_argument("--output", type=Path, default=None)

    pm = sub.add_parser("track-pmbm-rfs", help="Run Poisson Multi-Bernoulli Mixture (PMBM) RFS tracker with Murty K-best & GOSPA")
    pm.add_argument("--seeds", type=int, default=4)
    pm.add_argument("--steps", type=int, default=40)
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--output", type=Path, default=None)

    ir2 = sub.add_parser("train-maxent-irl", help="Recover human driving/route preferences via MaxEnt IRL + zero-shot bridge transfer")
    ir2.add_argument("--demos", type=int, default=220)
    ir2.add_argument("--seed", type=int, default=42)
    ir2.add_argument("--output", type=Path, default=None)

    np_cmd = sub.add_parser("optimize-resilience-milp", help="Run urban network percolation, Brandes betweenness & MILP emergency retrofit")
    np_cmd.add_argument("--seed", type=int, default=42)
    np_cmd.add_argument("--output", type=Path, default=None)

    rc = sub.add_parser("detect-radar-cfar", help="Run 4D mmWave Radar OS-CFAR target detection & RANSAC Doppler ego-velocity")
    rc.add_argument("--trials", type=int, default=12)
    rc.add_argument("--seed", type=int, default=42)
    rc.add_argument("--output", type=Path, default=None)

    cb = sub.add_parser("plan-clf-cbf-qp", help="Run multi-obstacle CLF-CBF-QP forward-invariant urban plaza navigation")
    cb.add_argument("--seeds", type=int, default=6)
    cb.add_argument("--seed", type=int, default=42)
    cb.add_argument("--output", type=Path, default=None)

    ra = sub.add_parser("audit-reproducibility", help="Run bit-exact SHA-256 seed determinism, finite-JSON & OpenAPI 3.0.3 contract audit")
    ra.add_argument("--output", type=Path, default=None)

    mc = sub.add_parser("calibrate-mondrian-crc", help="Audit Mondrian Group-Conditional Conformal Risk Control (VRU FNR <= alpha)")
    mc.add_argument("--splits", type=int, default=30)
    mc.add_argument("--seed", type=int, default=42)
    mc.add_argument("--output", type=Path, default=None)

    of = sub.add_parser("forecast-bev-occflow", help="Run Spatio-Temporal BEV Occupancy-Flow Semi-Lagrangian forecasting benchmark")
    of.add_argument("--scenes", type=int, default=12)
    of.add_argument("--seed", type=int, default=42)
    of.add_argument("--output", type=Path, default=None)

    su = sub.add_parser("solve-sue-atis", help="Solve Fisk (1980) Logit SUE & audit ATIS Traffic Information Paradox vs Pigouvian pricing")
    su.add_argument("--output", type=Path, default=None)

    vo = sub.add_parser("solve-epipolar-vo", help="Run 3D Monocular Epipolar Visual Odometry (Normalized 8-Pt RANSAC + 4-Way Cheirality)")
    vo.add_argument("--frames", type=int, default=12)
    vo.add_argument("--seed", type=int, default=42)
    vo.add_argument("--output", type=Path, default=None)

    ml = sub.add_parser("train-maml-traffic", help="Train First-Order MAML for Cold-Start Cross-City Traffic Speed Adaptation")
    ml.add_argument("--k-shot", type=int, default=12)
    ml.add_argument("--iters", type=int, default=300)
    ml.add_argument("--seed", type=int, default=42)
    ml.add_argument("--output", type=Path, default=None)

    rl = sub.add_parser("reschedule-rail-milp", help="Solve Urban Metro/Rail Delay-Propagation & Timetable Rescheduling Exact HiGHS MILP")
    rl.add_argument("--breakdown-s", type=float, default=420.0)
    rl.add_argument("--output", type=Path, default=None)

    dv = sub.add_parser("estimate-dvs-cmax", help="Run Neuromorphic Event-Camera (DVS) Contrast Maximization Optical Flow Benchmark")
    dv.add_argument("--trials", type=int, default=8)
    dv.add_argument("--seed", type=int, default=42)
    dv.add_argument("--output", type=Path, default=None)

    dt = sub.add_parser("solve-drone-truck-fstsp", help="Solve Cooperative Truck-and-Drone FSTSP Last-Mile Delivery via Exact Synchronized DP")
    dt.add_argument("--instances", type=int, default=8)
    dt.add_argument("--customers", type=int, default=12)
    dt.add_argument("--seed", type=int, default=42)
    dt.add_argument("--output", type=Path, default=None)

    mg = sub.add_parser("guard-rsu-martingale", help="Run Graph-Laplacian + Vovk Conformal Power Martingale RSU Stealthy FDI Detection")
    mg.add_argument("--streams", type=int, default=20)
    mg.add_argument("--seed", type=int, default=42)
    mg.add_argument("--output", type=Path, default=None)

    uw = sub.add_parser("localize-uwb-imu", help="Run GPS-Denied Tunnel Tightly-Coupled UWB-IMU ES-EKF with NLOS Multipath Gating")
    uw.add_argument("--seeds", type=int, default=8)
    uw.add_argument("--seed", type=int, default=42)
    uw.add_argument("--output", type=Path, default=None)

    cv = sub.add_parser("plan-cvar-route", help="Solve Risk-Bounded Stochastic Shortest Path CVaR-90% Exact Rockafellar-Uryasev MILP")
    cv.add_argument("--scenarios", type=int, default=200)
    cv.add_argument("--seed", type=int, default=42)
    cv.add_argument("--output", type=Path, default=None)

    eo = sub.add_parser("detect-energy-ood", help="Train & Audit Helmholtz Free-Energy EBM OOD Detection across Unseen Urban Driving Shifts")
    eo.add_argument("--seed", type=int, default=42)
    eo.add_argument("--output", type=Path, default=None)

    nd = sub.add_parser("register-ndt-3d", help="Run Multi-Res 3D Normal Distributions Transform (NDT) Registration on SE(3) vs ICP")
    nd.add_argument("--trials", type=int, default=8)
    nd.add_argument("--seed", type=int, default=42)
    nd.add_argument("--output", type=Path, default=None)

    eg = sub.add_parser("train-eta-gnn", help="Train Coupled Supersegment Road-Graph Neural Network for Multi-Hop Route ETA Prediction")
    eg.add_argument("--seed", type=int, default=42)
    eg.add_argument("--output", type=Path, default=None)

    pk = sub.add_parser("solve-parking-mdp", help="Solve Exact Uniformized Bellman Value-Iteration MDP for Dynamic Curbside Parking & Cruising")
    pk.add_argument("--bays", type=int, default=20)
    pk.add_argument("--output", type=Path, default=None)

    tc = sub.add_parser("compile-edge-graph", help="Run Edge Tensor Compiler Operator Fusion & Liveness Memory-Arena Packing Audit")
    tc.add_argument("--seed", type=int, default=42)
    tc.add_argument("--output", type=Path, default=None)

    oc = sub.add_parser("plan-orca-crowd", help="Run Exact Reciprocal ORCA Multi-Agent Velocity-Obstacle Half-Plane LP Crowd Navigation")
    oc.add_argument("--seeds", type=int, default=5)
    oc.add_argument("--agents", type=int, default=12)
    oc.add_argument("--seed", type=int, default=42)
    oc.add_argument("--output", type=Path, default=None)

    nx = sub.add_parser("run-smart-nexus", help="Run Unified 5-Layer Cross-Pillar Smart-City Digital Nexus Leave-One-Out Ablation")
    nx.add_argument("--seed", type=int, default=42)
    nx.add_argument("--output", type=Path, default=None)
    return cli


def doctor(args):
    usage = shutil.disk_usage(args.storage)
    result = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "storage_free_gib": round(usage.free / 2**30, 2), "dependencies": engine_versions(),
        "curl": shutil.which("curl"), "nvidia_smi": None,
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
            if args.ransac else fit_homography_dlt(uv, xy)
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
            benchmark_ctm_enkf_incident_assimilation,
            benchmark_signal_control_suite,
        )
        from .tracking.deadline_controller import benchmark_deadline_controllers_multiseed

        seeds = tuple(int(s) for s in args.seeds)
        out_dir = args.output.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "protocol": "drivesense-full-system-benchmarks-v2",
            "seeds": list(seeds),
            "zero_oracle_cooperative_mot": run_zero_oracle_bandwidth_benchmark(seeds=seeds),
            "multi_rsu_handoff": evaluate_multi_rsu_corridor_handoff(seeds=seeds),
            "extrinsic_self_calibration": benchmark_extrinsic_drift_recovery(seed=seeds[0]),
            "v2x_congestion_aoi": benchmark_v2x_congestion_and_aoi(seeds=seeds),
            "tracklet_graph_stitching": benchmark_tracklet_stitching(seeds=seeds),
            "imm_probabilistic_forecasting": benchmark_maneuver_forecasting(seed=seeds[0]),
            "deadline_controller": benchmark_deadline_controllers_multiseed(seeds=seeds)["summary"],
            "adaptive_signal_control": benchmark_signal_control_suite(seeds=seeds)["summary"],
            "ctm_enkf_assimilation": benchmark_ctm_enkf_incident_assimilation(seeds=seeds)["summary"],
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
    if args.command == "verify-stl":
        from .planning import verify_tracks_jsonl_stl

        res = verify_tracks_jsonl_stl(args.predictions)
        if args.output is not None:
            write_json(args.output, res)
        return res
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
            return {"source_format": args.src_fmt, "target_format": args.dst_fmt, "import": imp, "export": exp}
    if args.command == "optimize-rsu":
        from .smart_transport import optimize_rsu_placement_submodular

        res = optimize_rsu_placement_submodular(budget_k=args.budget, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-assignment":
        from .smart_transport import benchmark_wardrop_network_assignment

        full = benchmark_wardrop_network_assignment()
        if args.network == "braess":
            res = {"protocol": full["protocol"], "braess_paradox": full["braess_paradox"]}
        elif args.network == "urban_grid":
            res = {"protocol": full["protocol"], "urban_grid_12node": full["urban_grid_12node"]}
        else:
            res = full
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-digital-twin":
        from .analytics import run_unified_digital_twin_pipeline

        res = run_unified_digital_twin_pipeline(
            seed=args.seed,
            n_steps=args.steps,
            persist_db_path=args.db,
            render_gif_path=args.gif,
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "falsify-sotif":
        from .planning import run_sotif_stl_falsification

        res = run_sotif_stl_falsification(n_lhs_samples=args.samples, n_evo_refine=args.evo, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "dispatch-amod":
        from .smart_transport import benchmark_amod_fleet_dispatch, simulate_amod_dispatch

        res = (
            benchmark_amod_fleet_dispatch(seeds=(args.seed,))
            if args.strategy == "all"
            else simulate_amod_dispatch(args.strategy, seed=args.seed)
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "map-match":
        from .cooperation import benchmark_hmm_map_matching

        res = benchmark_hmm_map_matching(seeds=(args.seed,), gps_sigma_m=args.sigma)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-aim":
        from .planning import AIMConfig, benchmark_cooperative_aim_cbs

        res = benchmark_cooperative_aim_cbs(
            seeds=(args.seed,),
            cfg=AIMConfig(arrival_rate_vps_per_approach=args.demand_vps),
        )
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "estimate-od":
        from .smart_transport import benchmark_dynamic_od_estimation

        res = benchmark_dynamic_od_estimation(seeds=(args.seed,), sensor_coverage_frac=args.coverage)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-dossier":
        from .analytics import export_offline_html_dossier

        return export_offline_html_dossier(args.repo_root, args.output)
    if args.command == "benchmark-async":
        from .runtime_async_pipeline import benchmark_async_realtime_pipeline

        res = benchmark_async_realtime_pipeline(seed=args.seed, n_frames=args.frames)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "verify-v2x-pki":
        from .cooperation import benchmark_v2x_security_and_mbd

        res = benchmark_v2x_security_and_mbd(n_steps=args.steps, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-nsga2":
        from .smart_transport import benchmark_nsga2_corridor_pareto

        res = benchmark_nsga2_corridor_pareto(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-quant-roofline":
        from .analytics import benchmark_edge_quantization_and_roofline

        res = benchmark_edge_quantization_and_roofline(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-merge-game":
        from .planning import benchmark_nash_ibr_highway_merge

        res = benchmark_nash_ibr_highway_merge(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-ramp-metering":
        from .smart_transport import benchmark_alinea_hero_ramp_metering

        res = benchmark_alinea_hero_ramp_metering()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-cosim":
        from .simulation import (
            benchmark_closed_loop_full_stack,
            render_closed_loop_cosim_gif,
            run_closed_loop_episode,
        )

        res = benchmark_closed_loop_full_stack(seeds=(args.seed, args.seed + 12))
        if args.db is not None:
            ep = run_closed_loop_episode("drivesense_full_stack_ours", seed=args.seed, persist_db_path=args.db)
            res["persisted_sqlite_points"] = ep["sqlite_points_persisted"]
        if args.gif is not None:
            res["gif"] = render_closed_loop_cosim_gif(args.gif, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-social-attn":
        from .learning import benchmark_social_attention_transformer

        res = benchmark_social_attention_transformer(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-pinn-lwr":
        from .learning import benchmark_pinn_lwr_reconstruction

        res = benchmark_pinn_lwr_reconstruction(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-offline-cql":
        from .learning import benchmark_offline_rl_cql

        res = benchmark_offline_rl_cql(seeds=(args.seed, args.seed + 65, args.seed + 169))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "eval-causal-its":
        from .analytics import benchmark_causal_its_evaluation

        res = benchmark_causal_its_evaluation(seeds=(args.seed, args.seed + 18, args.seed + 36))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "verify-zonotope-frs":
        from .planning import benchmark_zonotope_reachability_shield

        res = benchmark_zonotope_reachability_shield(n_scenes=args.scenes, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-bus-holding":
        from .smart_transport import benchmark_bus_bunching_control

        res = benchmark_bus_bunching_control(seeds=(args.seed, args.seed + 12, args.seed + 28))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-vrptw":
        from .smart_transport import benchmark_vrptw_logistics

        res = benchmark_vrptw_logistics(seeds=(args.seed, args.seed + 12, args.seed + 26))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-vsl-control":
        from .smart_transport import benchmark_vsl_shockwave_control

        res = benchmark_vsl_shockwave_control()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-eco-glosa":
        from .smart_transport import benchmark_eco_driving_glosa_dp

        res = benchmark_eco_driving_glosa_dp()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-bundle-adj":
        from .cooperation import benchmark_schur_bundle_adjustment

        res = benchmark_schur_bundle_adjustment(seeds=(args.seed, args.seed + 12))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-diffusion-ddim":
        from .learning import benchmark_diffusion_trajectory_planner

        res = benchmark_diffusion_trajectory_planner(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-dro-signal":
        from .smart_transport import benchmark_wasserstein_dro_signal

        res = benchmark_wasserstein_dro_signal(seeds=(args.seed, args.seed + 12, args.seed + 28))
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "detect-lidar-3d":
        from .cooperation import run_lidar_3d_detection_benchmark

        res = run_lidar_3d_detection_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-marl-qmix":
        from .smart_transport import run_marl_qmix_corridor_benchmark

        res = run_marl_qmix_corridor_benchmark(n_train_episodes=args.episodes, n_eval_seeds=8, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-informed-rrt":
        from .planning import run_kinodynamic_rrt_star_benchmark

        res = run_kinodynamic_rrt_star_benchmark(n_seeds=args.seeds, max_iters=args.iters, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "verify-pbft-rsu":
        from .cooperation import run_bft_rsu_consensus_benchmark

        res = run_bft_rsu_consensus_benchmark(n_commands=args.commands, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "verify-rtos-pip":
        from .runtime_rtos_scheduler import run_rtos_pip_scheduler_benchmark

        res = run_rtos_pip_scheduler_benchmark(horizon_ms=args.horizon_ms)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-ridesharing-rtv":
        from .smart_transport import run_ridesharing_rtv_ilp_benchmark

        res = run_ridesharing_rtv_ilp_benchmark(n_instances=args.instances, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-hji-game":
        from .planning import run_hji_reachability_game_benchmark

        res = run_hji_reachability_game_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-st-gat":
        from .learning import run_st_gat_traffic_benchmark

        res = run_st_gat_traffic_benchmark(n_samples=420, epochs=args.epochs, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-bilevel-mpec":
        from .smart_transport import run_bilevel_congestion_pricing_benchmark

        res = run_bilevel_congestion_pricing_benchmark()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "calibrate-lidar-cam":
        from .cooperation import run_lidar_camera_extrinsic_benchmark

        res = run_lidar_camera_extrinsic_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-neural-ode":
        from .learning import run_neural_ode_traffic_benchmark

        res = run_neural_ode_traffic_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-ev-v2g":
        from .smart_transport import run_ev_fleet_v2g_benchmark

        res = run_ev_fleet_v2g_benchmark()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-dcs-slam":
        from .cooperation import run_robust_dcs_slam_benchmark

        res = run_robust_dcs_slam_benchmark(n_seeds=args.seeds, false_loop_ratio=0.25, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "autotune-gp-bo":
        from .learning import run_bayesian_opt_autotuner_benchmark

        res = run_bayesian_opt_autotuner_benchmark(n_seeds=args.seeds, budget=args.budget, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-admm-mpc":
        from .smart_transport import run_admm_distributed_mpc_benchmark

        res = run_admm_distributed_mpc_benchmark(n_seeds=args.seeds, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "track-pmbm-rfs":
        from .tracking import run_pmbm_rfs_tracker_benchmark

        res = run_pmbm_rfs_tracker_benchmark(n_seeds=args.seeds, n_steps=args.steps, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-maxent-irl":
        from .learning import run_maxent_irl_driving_benchmark

        res = run_maxent_irl_driving_benchmark(n_demos=args.demos, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "optimize-resilience-milp":
        from .smart_transport import run_network_resilience_percolation_benchmark

        res = run_network_resilience_percolation_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "detect-radar-cfar":
        from .cooperation import run_radar_cfar_doppler_benchmark

        res = run_radar_cfar_doppler_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-clf-cbf-qp":
        from .planning import run_clf_cbf_qp_navigation_benchmark

        res = run_clf_cbf_qp_navigation_benchmark(n_seeds=args.seeds, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "audit-reproducibility":
        from .analytics import run_reproducibility_and_contract_audit

        res = run_reproducibility_and_contract_audit()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "calibrate-mondrian-crc":
        from .learning import run_mondrian_crc_safety_benchmark

        res = run_mondrian_crc_safety_benchmark(n_splits=args.splits, alpha_target=0.05, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "forecast-bev-occflow":
        from .cooperation import run_bev_occupancy_flow_benchmark

        res = run_bev_occupancy_flow_benchmark(n_scenes=args.scenes, horizon_s=1.5, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-sue-atis":
        from .smart_transport import run_sue_atis_paradox_benchmark

        res = run_sue_atis_paradox_benchmark()
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-epipolar-vo":
        from .cooperation import run_epipolar_vo_benchmark

        res = run_epipolar_vo_benchmark(n_frames=args.frames, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-maml-traffic":
        from .learning import run_maml_traffic_adaptation_benchmark

        res = run_maml_traffic_adaptation_benchmark(k_shot=args.k_shot, meta_iters=args.iters, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "reschedule-rail-milp":
        from .smart_transport import run_rail_timetable_rescheduling_benchmark

        res = run_rail_timetable_rescheduling_benchmark(primary_breakdown_s=args.breakdown_s)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "estimate-dvs-cmax":
        from .cooperation import run_event_camera_cmax_benchmark

        res = run_event_camera_cmax_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-drone-truck-fstsp":
        from .smart_transport import run_drone_truck_fstsp_benchmark

        res = run_drone_truck_fstsp_benchmark(n_instances=args.instances, n_customers=args.customers, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "guard-rsu-martingale":
        from .analytics import run_conformal_telemetry_anomaly_benchmark

        res = run_conformal_telemetry_anomaly_benchmark(n_streams_per_class=args.streams, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "localize-uwb-imu":
        from .cooperation import run_uwb_imu_tunnel_benchmark

        res = run_uwb_imu_tunnel_benchmark(n_seeds=args.seeds, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-cvar-route":
        from .planning import run_cvar_stochastic_routing_benchmark

        res = run_cvar_stochastic_routing_benchmark(n_train_scenarios=args.scenarios, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "detect-energy-ood":
        from .learning import run_energy_ood_detection_benchmark

        res = run_energy_ood_detection_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "register-ndt-3d":
        from .cooperation import run_ndt_3d_registration_benchmark

        res = run_ndt_3d_registration_benchmark(n_trials=args.trials, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "train-eta-gnn":
        from .learning import run_graph_neural_eta_benchmark

        res = run_graph_neural_eta_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "solve-parking-mdp":
        from .smart_transport import run_smart_parking_cruising_mdp_benchmark

        res = run_smart_parking_cruising_mdp_benchmark(n_bays=args.bays)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "compile-edge-graph":
        from .analytics import run_tensor_compiler_fusion_benchmark

        res = run_tensor_compiler_fusion_benchmark(seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "plan-orca-crowd":
        from .planning import run_orca_multi_agent_crowd_benchmark

        res = run_orca_multi_agent_crowd_benchmark(n_seeds=args.seeds, n_agents=args.agents, seed=args.seed)
        if args.output is not None:
            write_json(args.output, res)
        return res
    if args.command == "run-smart-nexus":
        from .simulation import run_integrated_smart_corridor_nexus

        res = run_integrated_smart_corridor_nexus(seed=args.seed)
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
