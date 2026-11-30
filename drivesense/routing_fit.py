"""Fit causal detector routing on paired fixed-model observations and report live Pareto points."""

import argparse
from copy import deepcopy
import json
from itertools import zip_longest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .datasets.bdd100k import TRACK_CLASSES, frames, pixel_box
from .datasets.common import digest_file, read_json, write_json
from .datasets.partitions import load_policy
from .evaluation import mot_ground_truth, recorded_results
from .routing import ROUTER_FORMAT, SIGNALS
from .tracking.association import assign, pairwise_iou


def target_quality(tracks, truth, classes):
    total, count, matches = 0, 0, 0
    for class_id, category in enumerate(TRACK_CLASSES):
        if category not in classes:
            continue
        detections = [row["bbox"] for row in tracks if row["class_id"] == class_id]
        gt = [pixel_box(row["box2d"], 1280, 720) for row in truth
              if row["category"] == category and not row["attributes"]["Crowd"]]
        ignored = [pixel_box(row["box2d"], 1280, 720) for row in truth
                   if row["category"] == category and row["attributes"]["Crowd"]]
        pairs = assign(1 - pairwise_iou(detections, gt), .5)
        matches += len(pairs)
        count += len(gt)
        ignored_hits = (pairwise_iou(detections, ignored) >= .5).any(axis=1)
        total += len(detections) - sum(ignored_hits) + sum(ignored_hits[left] for left, _ in pairs)
    return 2 * matches / (total + count) if total + count else 1.


def comparable(left, right):
    a, b = deepcopy(left), deepcopy(right)
    for value, expected in ((a, "fixed-light"), (b, "fixed-heavy")):
        routing = value["config"]["routing"]
        if routing.pop("strategy") != expected or "detection_cache" in value:
            raise ValueError(f"Expected live {expected} counterfactual trace")
        if value.get("source", {}).get("kind") != "mot" or value["config"]["frame_stride"] != 1:
            raise ValueError("Fit on complete BDD MOT traces with native sampling")
        value["effective_modules"].pop("routing", None)
    if a != b:
        raise ValueError("Fixed-model captures differ in source, checkpoints, environment or downstream controls")


def fit(args):
    policy = load_policy(args.split_policy)
    digest = digest_file(args.split_policy)["sha256"]
    if args.cost_weight < 0 or args.reference_ms <= 0 or args.l2 <= 0:
        raise ValueError("Use nonnegative cost weight, positive reference latency and positive ridge")
    left, left_rows = recorded_results(args.light, "tracks")
    right, right_rows = recorded_results(args.heavy, "tracks")
    left, right = left["manifest"], right["manifest"]
    comparable(left, right)
    scope = left.get("evaluation_scope", {})
    selected = set(scope.get("sequences", ()))
    role = scope.get("role")
    if (role not in ("train", "development") or scope.get("policy_sha256") != digest or not selected
            or selected - policy[role] or selected & policy["final"]):
        raise ValueError("Router fitting cannot read final sequences and requires an explicit training or development scope")
    if left.get("routing_signal_schema") != ROUTER_FORMAT:
        raise ValueError("Capture both fixed-model traces with the current routing signal schema")
    classes = left["config"]["routing"].get("shared_classes") or TRACK_CLASSES
    x, y, counts, annotations, observed = [], [], {}, {}, set()
    previous, expected = None, 0
    for a, b in zip_longest(left_rows, right_rows):
        if (a is None or b is None or a["frame"] != b["frame"]
                or not a.get("rgb_sha256") or a["rgb_sha256"] != b.get("rgb_sha256")):
            raise ValueError("Fixed-model traces differ in ordered frame identity or RGB content")
        frame = a["frame"]
        sequence = frame["sequence"]
        if sequence not in selected or (frame["width"], frame["height"]) != (1280, 720):
            raise ValueError("Trace contains frames outside the selected BDD MOT scope")
        if sequence != previous:
            if sequence in observed:
                raise ValueError("Expected contiguous sequence observations")
            observed.add(sequence)
            source = args.ground_truth / f"{sequence}.json"
            if source.parent.resolve() != args.ground_truth.resolve():
                raise ValueError("Invalid sequence name")
            truth_rows = frames(source)
            annotations[sequence] = digest_file(source)["sha256"]
            counts[sequence] = len(truth_rows)
            expected, previous = 0, sequence
        if frame["index"] != expected or frame["name"] != truth_rows[expected]["name"]:
            raise ValueError("Trace does not match the official annotation frame order")
        expected += 1
        counts[sequence] -= 1
        for row, slot, model in ((a, "light", left["routing_detectors"]["light"]),
                                 (b, "heavy", left["routing_detectors"]["heavy"])):
            if row["detector"]["name"] != slot or row["detector"]["model_sha256"] != model["sha256"]:
                raise ValueError("Observed detector slot or checkpoint differs from its declared identity")
        gt = mot_ground_truth(truth_rows[expected - 1], expected - 1, {})["labels"]
        benefit = target_quality(b["tracks"], gt, classes) - target_quality(a["tracks"], gt, classes)
        cost = (b["compute_ms"] - b["detector"]["cold_load_ms"]
                - a["compute_ms"] + a["detector"]["cold_load_ms"]) / args.reference_ms
        if not np.isfinite(cost):
            raise ValueError("Router traces need finite measured compute costs")
        for row in (a, b):
            features = row["detector"]["routing"]["features"]
            if len(features) != len(SIGNALS):
                raise ValueError("Router signal schema mismatch")
            x.append(features + [1.])
            y.append(int(benefit > args.cost_weight * cost))
    if observed != selected or any(counts.values()) or set(y) != {0, 1}:
        raise ValueError("Need complete declared sequences and both model preferences")
    x, y = np.asarray(x), np.asarray(y)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1.00001).any():
        raise ValueError("Router inputs must be finite normalized causal features")

    def objective(weights):
        logits = x @ weights
        penalty = weights.copy()
        penalty[-1] = 0
        loss = np.mean(np.logaddexp(0, logits) - y * logits) + .5 * args.l2 * (penalty @ penalty)
        return loss, x.T @ (expit(logits) - y) / len(y) + args.l2 * penalty

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Router optimizer failed: {result.message}")
    state = {
        "format": ROUTER_FORMAT, "feature_names": list(SIGNALS), "weights": result.x.tolist(),
        "detectors": left["routing_detectors"], "precision": left["config"]["precision"],
        "policy_sha256": digest, "sequences": sorted(selected), "role": role,
        "shared_classes": left["config"]["routing"].get("shared_classes"),
        "calibration": left["config"]["routing"].get("calibration"),
        "trace_sha256": {"light": digest_file(args.light)["sha256"], "heavy": digest_file(args.heavy)["sha256"]},
        "annotations_sha256": annotations, "pairs": len(y), "heavy_targets": int(y.sum()),
        "cost_weight": args.cost_weight, "reference_ms": args.reference_ms, "l2": args.l2,
        "target": "class-aware per-frame box F1 minus measured compute cost",
    }
    write_json(args.output, state)
    return state


def pareto(args):
    points, scope = [], None
    mode = getattr(args, "mode", "offline")
    latency_field = "ready_p95_ms" if mode == "offline" else "scheduled_p95_ms"
    for record in read_json(args.results):
        result = record.get("result", {})
        observed_mode = result.get("measurement_mode", "offline")
        if record["status"] != "passed" or observed_mode != mode or not result.get("mot"):
            continue
        if mode == "offline" and result.get("wall_fps") is None:
            continue
        contract = (result["evaluation_scope"], result.get("source_contract"))
        if not all(contract) or scope is not None and contract != scope:
            raise ValueError("Pareto inputs must have an identical measured source, cadence and evaluation scope")
        scope = contract
        value = result["mot"]
        for key in args.metric.split("."):
            value = value[key]
        stats = (result["ready_to_result_latency"] if mode == "offline"
                 else result["paced_replay"]["scheduled_to_result_latency"])
        latency = stats["p95_ms"]
        if latency is None or not np.isfinite([value, latency]).all():
            raise ValueError("Pareto comparison requires finite accuracy and measured p95 latency")
        point = {"case": record["case"], "accuracy": value, latency_field: latency}
        if mode == "offline":
            point["wall_fps"] = result["wall_fps"]
        else:
            point["frame_counts"] = result["frame_counts"]
        points.append(point)
    if not points:
        raise ValueError("No comparable live MOT results")
    best, frontier = float("-inf"), []
    for point in sorted(points, key=lambda p: (p[latency_field], -p["accuracy"], p["case"])):
        if point["accuracy"] > best:
            best = point["accuracy"]
            frontier.append(point)
    result = {"metric": args.metric, "measurement_mode": mode, "points": points, "pareto": frontier}
    write_json(args.output, result)
    return result


def main():
    entry = argparse.ArgumentParser(description=__doc__)
    commands = entry.add_subparsers(required=True)
    training = commands.add_parser("fit")
    training.set_defaults(handler=fit)
    for name in ("light", "heavy", "ground-truth", "split-policy", "output"):
        training.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--reference-ms", type=float, default=33.33)
    training.add_argument("--cost-weight", type=float, default=.1)
    training.add_argument("--l2", type=float, default=.01)
    report = commands.add_parser("pareto")
    report.set_defaults(handler=pareto)
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--metric", required=True, help="Dot-delimited path in result.mot")
    report.add_argument("--mode", choices=("offline", "paced_replay"), default="offline")
    args = entry.parse_args()
    print(json.dumps(args.handler(args), indent=2))


if __name__ == "__main__":
    main()
