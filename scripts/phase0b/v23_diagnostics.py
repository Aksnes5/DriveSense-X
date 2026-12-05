"""Read-only development diagnostics from bound cache and prediction artifacts."""

from argparse import ArgumentParser, Namespace
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.cache_contract import read_cache_pin, validate_header
from drivesense.core import read_lines
from drivesense.datasets.bdd100k import ALIASES, DET_CLASSES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from drivesense.datasets.common import atomic_file, file_name, json_line, write_json
from drivesense.datasets.partitions import load_policy
from drivesense.detectors import COCO_TO_BDD
from drivesense.events import coverage_assignment
from drivesense.tracking.association import pairwise_iou
from scripts.phase0b.v23_reuse import digest, verify_file
from scripts.phase0b.v23_sequences import require


def ground_truth(frame, width, height):
    items, identities = [], set()
    for label in frame.get("labels") or ():
        category = ALIASES.get(label["category"], label["category"])
        attrs = attributes(label)
        if category not in TRACK_CLASSES or any(flag(attrs, key) for key in ("crowd", "ignore", "iscrowd")):
            continue
        box = pixel_box(label.get("box2d"), width, height)
        if box is None:
            continue
        identity = str(label["id"])
        require(identity not in identities, "Repeated ground-truth identity")
        identities.add(identity)
        items.append((identity, TRACK_CLASSES.index(category), box,
                      flag(attrs, "occluded") if "occluded" in attrs else None))
    return items


def match(gt, predictions, threshold=.5):
    if not gt or not predictions:
        return [], set(), {}
    overlaps = pairwise_iou([row[2] for row in gt], [tuple(row["bbox"]) for row in predictions])
    valid = np.asarray([row[1] for row in gt])[:, None] == np.asarray([p["class_id"] for p in predictions])[None, :]
    return coverage_assignment(overlaps, valid & (overlaps >= threshold))


def scoped_rows(rows, gt_root, policy, *, superset=False):
    seen = set()
    for name, group in groupby(rows, lambda row: row["frame"]["sequence"]):
        if superset and name in policy["final"]:
            continue
        require(name in policy["development"] and name not in seen, "Unexpected or repeated prediction sequence")
        seen.add(name)
        originals = sorted(frames(gt_root / f"{file_name(name, 'sequence')}.json"), key=frame_index)
        require(len(set(map(frame_index, originals))) == len(originals), "Duplicate label frame index")
        for row, gt in zip(group, originals, strict=True):
            frame = row["frame"]
            require(frame["name"] == gt["name"], "GT and prediction frame coverage/order differ")
            yield row, gt, ground_truth(gt, frame["width"], frame["height"])
    require(seen == policy["development"], "Incomplete development sequence scope")


def oracle_geometry_digest(path):
    """Stable digest of frames, row metadata and ordered predictions excluding only track_id."""
    from hashlib import sha256

    records = read_lines(path)
    next(records)
    result, frame_count, count = sha256(), 0, 0
    for row in records:
        tracks = row["tracks"]
        require(len(tracks) == len({item["track_id"] for item in tracks}), "Duplicate within-frame predicted ID")
        value = {**row, "tracks": [{k: v for k, v in item.items() if k != "track_id"} for item in tracks]}
        result.update((json_line(value) + "\n").encode())
        frame_count += 1
        count += len(tracks)
    return {"sha256": result.hexdigest(), "frames": frame_count, "predictions": count}


def oracle(args):
    verify_file(args.tracks, args.tracks_sha256)
    rows = read_lines(args.tracks)
    header = next(rows)
    scope = header["manifest"]["evaluation_scope"]
    policy = load_policy(args.policy)
    require(header["type"] == "tracks" and scope["role"] == "development"
            and set(scope["sequences"]) == policy["development"]
            and scope["policy_sha256"] == digest(args.policy)
            and header["manifest"]["measurement_mode"] in ("offline", "cache_replay"),
            "Oracle needs complete unpaced development predictions")
    require(not args.output.exists(), "Choose a new Oracle directory")
    o1, o2 = args.output / "O1.identity-only.tracks.jsonl", args.output / "O2.remove-unmatched.tracks.jsonl"
    counts = Counter()
    identity_map = {}
    labels = {f"{name}.json": digest(args.gt / f"{file_name(name, 'GT sequence')}.json")
              for name in sorted(policy["development"])}
    gt_index = getattr(args, "gt_index", None)
    if gt_index:
        from drivesense.datasets.common import read_json

        verify_file(gt_index, args.gt_index_sha256)
        require(read_json(gt_index) == labels, "GT does not match its trusted scope/digests")
    with atomic_file(o1) as out1, atomic_file(o2) as out2:
        for file, case in ((out1, "O1_IDENTITY_ONLY"), (out2, "O2_IDENTITY_PLUS_REMOVE_UNMATCHED")):
            new_header = {**header, "manifest": {**header["manifest"], "oracle": {
                "case": case, "non_deployable": True, "original_prediction_sha256": args.tracks_sha256,
            }}}
            file.write(json_line(new_header) + "\n")
        for row, _, gt in scoped_rows(rows, args.gt, policy):
            pred = row["tracks"]
            original_ids = [item["track_id"] for item in pred]
            require(len(set(original_ids)) == len(pred), "O0 has duplicate track IDs within a frame")
            pairs, ambiguous, alternatives = match(gt, pred)
            direct = {right: gt[left][0] for left, right in pairs}
            counts.update(frames=1, predictions=len(pred), matched=len(direct), ambiguous_gt=len(ambiguous | alternatives.keys()))
            new = []
            sequence = row["frame"]["sequence"]
            for index, item in enumerate(pred):
                key = (sequence, "gt", direct[index]) if index in direct else (sequence, "unmatched", item["track_id"])
                new.append({**item, "track_id": identity_map.setdefault(key, len(identity_map) + 1)})
            out1.write(json_line({**row, "tracks": new}) + "\n")
            out2.write(json_line({**row, "tracks": [new[index] for index in sorted(direct)]}) + "\n")
        verify_file(args.tracks, args.tracks_sha256)
    invariant = oracle_geometry_digest(args.tracks)
    require(oracle_geometry_digest(o1) == invariant, "O1 changed the ordered prediction geometry or non-identity data")
    require(all(digest(args.gt / name) == expected for name, expected in labels.items()), "GT changed during Oracle generation")
    from drivesense.evaluation import evaluate_mot
    from scripts.phase0b.prepare_v2_2_detector_first import official_evaluators

    plan = read_pins()
    official_evaluators(args.trackeval_root.resolve(), args.trackeval_archive, plan)
    retained_o0 = getattr(args, "o0_mot", None)
    for case, path in (("O0", args.tracks), ("O1", o1), ("O2", o2)):
        output = args.output / f"{case}.mot.json"
        if case == "O0" and retained_o0:
            from drivesense.datasets.common import read_json

            verify_file(retained_o0, args.o0_mot_sha256)
            report = read_json(retained_o0)
            require(gt_index and report.get("trackeval_source_commit") == plan["trackeval_commit"]
                    and report["annotation_sha256"] == labels
                    and report["predictions_sha256"] == {args.tracks.name: args.tracks_sha256}
                    and report["evaluator_schema_version"] == "drivesense-mot-eval-v2"
                    and set(report["per_sequence"]) == policy["development"], "Cached O0 evaluation is incompatible")
        else:
            report = evaluate_mot(Namespace(ground_truth=args.gt, predictions=path, output=output))
        write_json(output, {**report, "trackeval_source_commit": plan["trackeval_commit"]})
    require(all(digest(args.gt / name) == expected for name, expected in labels.items()), "GT changed during evaluation")
    write_json(args.output / "oracle.json", {"diagnostic_only": True, "counts": dict(counts),
               "iou_threshold": .5, "input_sha256": args.tracks_sha256,
               "fixed_prediction_set": invariant, "annotation_sha256": labels,
               "trackeval_source_commit": plan["trackeval_commit"],
               "reused_o0_mot_sha256": args.o0_mot_sha256 if retained_o0 else None,
               "note": "O1 changes track IDs only. Ambiguous optimal matches use the deterministic solver choice. "
                       "O2 removes predictions unmatched by the declared diagnostic rule."})


def read_pins():
    from drivesense.datasets.common import read_json
    return read_json(Path(__file__).resolve().parents[2] /
                     "review/v2_2_detector_first/V2_2_MINIMAL_EXPERIMENT_PLAN.json")["pins"]


def threshold_diagnostic(args):
    verify_file(args.cache, args.cache_sha256)
    policy = load_policy(args.policy)
    cache = read_lines(args.cache)
    contract, _ = validate_header(next(cache), read_cache_pin(args.pin, args.cache))
    floor = contract["detector"]["confidence"]
    require(all(floor <= t <= 1 for t in args.thresholds), f"Threshold below the saved score floor {floor}")
    tracker_rows = None
    if args.tracks:
        verify_file(args.tracks, args.tracks_sha256)
        tracker_rows = read_lines(args.tracks)
        header = next(tracker_rows)
        scope = header["manifest"]["evaluation_scope"]
        require(header["type"] == "tracks" and scope["policy_sha256"] == digest(args.policy)
                and set(scope["sequences"]) == policy["development"] and scope["role"] == "development",
                "Tracks are outside the selected development scope")
    counts = defaultdict(Counter)
    last_visible, last_predicted = {}, {}
    for cache_row, raw, gt in scoped_rows(cache, args.gt, policy, superset=True):
        det = cache_row["detections"]
        frame = cache_row["frame"]
        key = frame["sequence"]
        tracked, detection_outcomes, track_matches = None, None, {}
        if tracker_rows is not None:
            tracked = next(tracker_rows)
            require(tracked["frame"] == frame and tracked.get("rgb_sha256") == cache_row["rgb_sha256"],
                    "Tracks and cache do not have the same decoded frame")
            candidate = tracked.get("detections", [])
            raw_mot = [item for item in det if item["class_id"] < len(TRACK_CLASSES)]
            if [{k: item[k] for k in ("bbox", "class_id", "confidence")} for item in candidate] == raw_mot:
                detection_outcomes = candidate
            p, _, _ = match(gt, tracked["tracks"])
            track_matches = {i: tracked["tracks"][j]["track_id"] for i, j in p}
        memberships, all_matches = [], {}
        overlap = pairwise_iou([row[2] for row in gt], [row[2] for row in gt]) if gt else None
        for i, (identity, cls, (x1, y1, x2, y2), occluded) in enumerate(gt):
            category = TRACK_CLASSES[cls]
            area = (x2 - x1) * (y2 - y1)
            label = (key, identity)
            previous = last_visible.get(label)
            transition = "first" if previous is None else ("visibility_gap_return" if frame["index"] - previous > 1 else "continuous")
            last_visible[label] = frame["index"]
            group = "HUMAN" if category in ("pedestrian", "rider") else (
                "VEHICLE" if category in ("car", "truck", "bus", "train") else "BIKE")
            crowd = any(j != i and other[1] == cls and overlap[i, j] >= .3
                        for j, other in enumerate(gt))
            meta = raw.get("attributes") or {}
            memberships.append(["all", f"class/{category}", f"group/{group}", f"transition/{transition}",
                                "size/" + ("small" if area < 32**2 else "medium" if area < 96**2 else "large"),
                                "occlusion/" + ("missing" if occluded is None else str(occluded).lower()),
                                f"same_class_overlap/{str(crowd).lower()}", f"dense/{str(len(gt) >= 10).lower()}",
                                *[f"{field}/{meta.get(field, 'unknown')}" for field in ("timeofday", "weather", "scene")]])
            if tracker_rows is not None:
                for name in memberships[-1]:
                    c = counts[f"tracking/{name}"]
                    c["gt"] += 1
                    c["localized_track"] += i in track_matches
                    c["first_localized_track"] += transition == "first" and i in track_matches
                    if i in track_matches:
                        prev_id, prev_frame = last_predicted.get(label, (None, None))
                        c["diagnostic_id_change"] += prev_id is not None and prev_id != track_matches[i]
                        c["interrupted_then_localized"] += prev_frame is not None and frame["index"] - prev_frame > 1
                if i in track_matches:
                    last_predicted[label] = (track_matches[i], frame["index"])
        for threshold in args.thresholds:
            selected = [idx for idx, item in enumerate(det) if item["confidence"] >= threshold]
            pairs, _, _ = match(gt, [det[idx] for idx in selected])
            all_matches[threshold] = {i: selected[j] for i, j in pairs}
        for i, (_, cls, _, _) in enumerate(gt):
            for threshold, matches in all_matches.items():
                for name in memberships[i]:
                    c = counts[f"candidate/{threshold:g}/{name}"]
                    c["gt"] += 1
                    c["matched_iou"] += i in matches
                    c["unsupported_vocabulary"] += (contract["detector"]["class_space"] == "coco"
                                                    and DET_CLASSES[cls] not in COCO_TO_BDD.values())
                    if tracked is not None and i in matches:
                        c["candidate_without_localized_track"] += i not in track_matches
                        index = matches[i]
                        if detection_outcomes is not None and index < len(det) and det[index]["class_id"] < len(TRACK_CLASSES):
                            j = sum(item["class_id"] < len(TRACK_CLASSES) for item in det[:index])
                            outcome = detection_outcomes[j]
                            c["assignment_observed"] += 1
                            c["low_confidence_continuation"] += (det[index]["confidence"] < args.high
                                                                 and outcome.get("assignment") == "matched")
                            c["new_track"] += outcome.get("assignment") == "new"
                            c["unassigned_candidate"] += outcome["state"] == "unassigned"
                            c["assigned_but_localization_failed"] += outcome["state"] == "confirmed" and i not in track_matches
    if tracker_rows is not None:
        require(next(tracker_rows, None) is None, "Tracks contain more than the selected cache frames")
    require(not args.output.exists(), "Choose a new diagnostic output")
    write_json(args.output, {"cache_sha256": args.cache_sha256, "tracks_sha256": args.tracks_sha256,
                            "policy_sha256": digest(args.policy), "retained_confidence_floor": floor,
                            "iou": .5, "high_confidence": args.high, "counts": dict(counts),
                            "measurement": "candidate coverage and track localization are separate; diagnostic ID changes are not TrackEval IDSW",
                            "denominators": "GT object-frames per overlapping slice; first appearance has a distinct population",
                            "bounds": "NMS-suppressed boxes and proposals below the cached confidence cannot be recovered"})


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    oracle_parser, detector = (commands.add_parser(name) for name in ("oracle", "thresholds"))
    for cmd in (oracle_parser, detector):
        for name in ("policy", "gt", "output"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
        cmd.add_argument("--tracks", type=Path, required=cmd is oracle_parser)
        cmd.add_argument("--tracks-sha256", required=cmd is oracle_parser)
    for name in ("cache", "pin"):
        detector.add_argument(f"--{name}", type=Path, required=True)
    detector.add_argument("--cache-sha256", required=True)
    detector.add_argument("--thresholds", nargs="+", type=float, required=True)
    detector.add_argument("--high", type=float, default=.5)
    oracle_parser.add_argument("--trackeval-root", type=Path, required=True)
    oracle_parser.add_argument("--trackeval-archive", type=Path)
    oracle_parser.add_argument("--o0-mot", type=Path)
    oracle_parser.add_argument("--o0-mot-sha256")
    oracle_parser.add_argument("--gt-index", type=Path)
    oracle_parser.add_argument("--gt-index-sha256")
    args = parser.parse_args(argv)
    try:
        (oracle if args.command == "oracle" else threshold_diagnostic)(args)
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
