"""Format BDD100K predictions for established TrackEval and COCO evaluators."""

import sys
from collections import defaultdict
from contextlib import contextmanager
from importlib import metadata
from threading import Lock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import read_lines
from .datasets.bdd100k import ALIASES, DET_CLASSES, TRACK_CLASSES, attributes, flag, frame_index, frames, pixel_box
from .datasets.common import digest_file, file_name, read_json, write_json

DISTRACTORS = {"other person": "pedestrian", "other vehicle": "car", "trailer": "truck"}


def recorded_results(path: Path, expected: str):
    rows = read_lines(path)
    header = next(rows, None)
    if not header or header.get("type") != expected or header.get("version") != 1:
        raise ValueError(f"Expected a DriveSense-X {expected} file at {path}")
    return header, rows


def mot_ground_truth(row: dict, index: int, identities: dict) -> dict:
    labels = []
    for entry in row.get("labels") or []:
        category = ALIASES.get(entry["category"], entry["category"])
        box = entry.get("box2d")
        if category not in TRACK_CLASSES and category not in DISTRACTORS:
            continue
        if pixel_box(box, 1280, 720) is None:
            continue
        attrs = attributes(entry)
        crowd = flag(attrs, "crowd") or flag(attrs, "ignore") or flag(attrs, "iscrowd")
        if not crowd and category not in DISTRACTORS and entry.get("id") is None:
            raise ValueError(f"Missing ground-truth identity in {row['name']}")
        raw_id = entry.get("id")
        id_key = str(raw_id) if raw_id is not None else f"__anon_{index}_{len(labels)}"
        identity = identities.setdefault(id_key, len(identities) + 1)
        labels.append({"id": identity, "category": category, "box2d": box, "attributes": {"Crowd": crowd}})
    return {"name": row["name"], "index": index, "labels": labels}


def mot_prediction(row: dict, index: int) -> dict:
    labels = []
    timely = row.get("replay", {}).get("status") not in ("late", "dropped")
    for item in row["tracks"] if timely else ():
        class_id = item["class_id"]
        if not 0 <= class_id < len(TRACK_CLASSES):
            continue
        x1, y1, x2, y2 = item["bbox"]
        width, height = row["frame"]["width"], row["frame"]["height"]
        x1, y1 = max(x1, 0.0), max(y1, 0.0)
        x2, y2 = min(x2, width), min(y2, height)
        if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
            continue
        labels.append({
            "id": int(item["track_id"]), "category": TRACK_CLASSES[class_id],
            "box2d": {"x1": x1, "y1": y1, "x2": max(x1, x2 - 1), "y2": max(y1, y2 - 1)},
        })
    return {"name": row["frame"]["name"], "index": index, "labels": labels}


def format_mot(ground_truth: Path, rows, stage: Path, stride: int, selected=None) -> tuple[Path, Path, dict]:
    if type(stride) is not int or stride < 1:
        raise ValueError("Tracking evaluation requires a positive integer frame stride")
    gt_output = stage / "ground-truth"
    tracker_root = stage / "trackers"
    gt_output.mkdir()
    (tracker_root / "drivesense" / "data").mkdir(parents=True)
    gt_paths = {path.stem: path for path in sorted(ground_truth.glob("*.json"))}
    if selected is not None:
        if set(selected) - gt_paths.keys():
            raise ValueError("Evaluation scope contains sequences missing from the ground truth")
        gt_paths = {name: gt_paths[name] for name in selected}
    if not gt_paths:
        raise ValueError("No BDD100K MOT sequence annotations")
    # Input rows are ordered by sequence. Store one video at a time.
    from itertools import groupby

    frame_counts = {}
    for sequence, predictions in groupby(rows, key=lambda item: item["frame"]["sequence"]):
        file_name(sequence, "sequence name")
        if sequence in frame_counts or sequence not in gt_paths:
            raise ValueError(f"Unexpected or repeated MOT sequence {sequence}")
        originals = sorted(frames(gt_paths[sequence]), key=frame_index)
        indices = [frame_index(row) for row in originals]
        if len(set(indices)) != len(indices):
            raise ValueError(f"Duplicate ground-truth frame indices for {sequence}")
        selected = originals[::stride]
        gt_rows, predicted_rows, identities = [], [], {}
        for original, row in zip(selected, predictions, strict=True):
            name = row["frame"]["name"]
            if original["name"] != name:
                raise ValueError(f"Frame order or coverage mismatch for {sequence}/{name}")
            index = frame_index(original)
            gt_rows.append(mot_ground_truth(original, index, identities))
            predicted_rows.append(mot_prediction(row, index))
        frame_counts[sequence] = len(gt_rows)
        write_json(gt_output / f"{sequence}.json", gt_rows)
        write_json(tracker_root / "drivesense" / "data" / f"{sequence}.json", predicted_rows)
    if missing := gt_paths.keys() - frame_counts.keys():
        raise ValueError(f"Missing prediction sequences: {', '.join(sorted(missing)[:5])}")
    return gt_output, tracker_root, frame_counts


def qdtrack_rows(directory: Path):
    for path in sorted(directory.glob("*.json")):
        for row in sorted(frames(path), key=frame_index):
            tracks = []
            for item in row.get("labels") or []:
                category = ALIASES.get(item["category"], item["category"])
                box = pixel_box(item.get("box2d"), 1280, 720)
                if category in TRACK_CLASSES and box is not None:
                    tracks.append({
                        "track_id": int(item["id"]), "class_id": TRACK_CLASSES.index(category), "bbox": box,
                    })
            yield {"frame": {"sequence": path.stem, "name": row["name"], "width": 1280, "height": 720},
                   "tracks": tracks}


_EVAL_LOCK = Lock()


class _LegacyNumPy:
    def __getattr__(self, name):
        if name in ("float", "int", "bool"):
            return {"float": float, "int": int, "bool": bool}[name]
        return getattr(np, name)


@contextmanager
def trackeval_compatible(module_names):
    """Supply historical dtype aliases only inside the pinned TrackEval modules."""
    with _EVAL_LOCK:
        modules = [sys.modules[name] for name in sorted(set(module_names))]
        saved = [module.np for module in modules]
        try:
            for module in modules:
                module.np = _LegacyNumPy()
            yield
        finally:
            for module, original in zip(modules, saved, strict=True):
                module.np = original


def evaluate_mot(args) -> dict:
    try:
        import trackeval
    except ImportError as exc:
        raise ValueError("Install pinned TrackEval in the evaluation environment") from exc
    if args.predictions.is_dir():
        rows = qdtrack_rows(args.predictions)
        stride = 1
        prediction_digests = {
            path.name: digest_file(path)["sha256"] for path in sorted(args.predictions.glob("*.json"))
        }
        provenance = args.predictions.parent / "run.json"
        method = read_json(provenance) if provenance.is_file() else {}
    else:
        header, rows = recorded_results(args.predictions, "tracks")
        stride = header["manifest"]["config"]["frame_stride"]
        prediction_digests = {args.predictions.name: digest_file(args.predictions)["sha256"]}
        method = header["manifest"]
    scope = method.get("evaluation_scope")
    paths = (sorted(args.ground_truth.glob("*.json")) if scope is None else
             [args.ground_truth / f"{file_name(name, 'BDD sequence')}.json" for name in scope["sequences"]])
    annotation_digests = {path.name: digest_file(path)["sha256"] for path in paths}
    sealed = (scope or {}).get("core_evidence", {}).get("labels_sha256")
    if sealed is not None and annotation_digests != {f"{name}.json": digest for name, digest in sealed.items()}:
        raise ValueError("Tracking annotations changed after core sealing")
    with TemporaryDirectory(prefix="drivesense-trackeval-") as directory:
        gt_root, trackers, counts = format_mot(
            args.ground_truth, rows, Path(directory), stride, None if scope is None else scope["sequences"],
        )
        dataset = trackeval.datasets.BDD100K({
            "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(trackers),
            "TRACKERS_TO_EVAL": ["drivesense"], "SPLIT_TO_EVAL": "val", "PRINT_CONFIG": False,
        })
        evaluator = trackeval.Evaluator({
            "PRINT_CONFIG": False, "PRINT_RESULTS": False, "TIME_PROGRESS": False, "DISPLAY_LESS_PROGRESS": True,
            "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "LOG_ON_ERROR": None,
        })
        metric_objects = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        with trackeval_compatible(type(item).__module__ for item in (dataset, *metric_objects)):
            results, _ = evaluator.evaluate([dataset], metric_objects)
    combined = results[dataset.get_name()]["drivesense"]["COMBINED_SEQ"]
    evaluator_file = Path(trackeval.__file__).resolve()
    source_receipt = evaluator_file.parents[1] / ".source.json"
    installation = {"module_file": str(evaluator_file), "source": None, "version": None}
    if source_receipt.is_file():
        installation["source"] = read_json(source_receipt)
    try:
        distribution = metadata.distribution("trackeval")
        installation["version"] = distribution.version
        direct_url = distribution.read_text("direct_url.json")
        if direct_url:
            import json

            installation["installation"] = json.loads(direct_url)
    except metadata.PackageNotFoundError:
        pass

    tracker_results = results[dataset.get_name()]["drivesense"]
    metrics = {category: extract_trackeval_stats(entry) for category, entry in combined.items()}
    per_sequence = {
        seq_name: {category: extract_trackeval_stats(entry) for category, entry in seq_metrics.items()}
        for seq_name, seq_metrics in tracker_results.items()
        if seq_name != "COMBINED_SEQ" and isinstance(seq_metrics, dict)
    }
    result = {
        "method": "TrackEval BDD100K validation", "frame_stride": stride, "frames_per_sequence": counts,
        "ground_truth_crowd_id_policy": "unique_per_box_v2_1",
        "predictions_sha256": prediction_digests, "run_provenance": method, "evaluator": installation,
        "annotation_sha256": annotation_digests,
        "metrics": metrics,
        "summary": build_mot_summary(metrics),
        "per_sequence": per_sequence,
    }
    write_json(args.output, result)
    return result


_GROUP_CATEGORIES = frozenset({"HUMAN", "VEHICLE", "BIKE", "COMBINED", "CLS_AVERAGED", "DET_AVERAGED"})


def _opt_float(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    return float(np.mean(val)) if isinstance(val, (list, tuple, np.ndarray)) else float(val)


def _opt_int(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        return None
    return int(mapping[key])


def extract_trackeval_stats(entry: dict) -> dict:
    """Extract official TrackEval HOTA, CLEAR, and Identity metrics without fabricating missing counts."""
    hota = entry.get("HOTA") or {}
    clear = entry.get("CLEAR") or {}
    identity = entry.get("Identity") or {}
    gt_dets = _opt_int(clear, "Dets")
    if gt_dets is None:
        tp = _opt_int(clear, "CLR_TP")
        fn = _opt_int(clear, "CLR_FN")
        if tp is not None and fn is not None:
            gt_dets = tp + fn
    return {
        "HOTA": float(np.mean(hota["HOTA"])),
        "DetA": float(np.mean(hota["DetA"])),
        "AssA": float(np.mean(hota["AssA"])),
        "LocA": _opt_float(hota, "LocA"),
        "MOTA": float(clear["MOTA"]),
        "IDSW": int(clear["IDSW"]),
        "IDF1": float(identity["IDF1"]),
        "TP": _opt_int(clear, "CLR_TP"),
        "FP": _opt_int(clear, "CLR_FP"),
        "FN": _opt_int(clear, "CLR_FN"),
        "Frag": _opt_int(clear, "Frag"),
        "GT_Dets": gt_dets,
        "IDTP": _opt_int(identity, "IDTP"),
        "IDFP": _opt_int(identity, "IDFP"),
        "IDFN": _opt_int(identity, "IDFN"),
    }


def build_mot_summary(metrics_by_category: dict) -> dict:
    """Build explicit group, macro-class, and detection-weighted MOT metrics without conflating HUMAN with overall."""
    if not isinstance(metrics_by_category, dict):
        return {}
    per_class = {
        name: values for name, values in metrics_by_category.items()
        if isinstance(values, dict) and name not in _GROUP_CATEGORIES
    }

    def _mean(key):
        vals = [float(v[key]) for v in per_class.values() if v.get(key) is not None]
        return float(sum(vals) / len(vals)) if vals else None

    def _weighted(key):
        # Use TrackEval's DET_AVERAGED when supplied; otherwise compute exact GT_Dets-weighted mean across classes.
        det_avg = metrics_by_category.get("DET_AVERAGED")
        if isinstance(det_avg, dict) and det_avg.get(key) is not None:
            return float(det_avg[key])
        pairs = [
            (float(v[key]), int(v["GT_Dets"]))
            for v in per_class.values()
            if v.get(key) is not None and v.get("GT_Dets") is not None and int(v["GT_Dets"]) > 0
        ]
        total_w = sum(w for _, w in pairs)
        if total_w <= 0:
            return None
        return float(sum(val * w for val, w in pairs) / total_w)

    def _sum_int(key):
        vals = [int(v[key]) for v in per_class.values() if v.get(key) is not None]
        return int(sum(vals)) if len(vals) == len(per_class) and vals else None

    cls_avg = metrics_by_category.get("CLS_AVERAGED") or {}
    human = metrics_by_category.get("HUMAN") or {}
    vehicle = metrics_by_category.get("VEHICLE") or {}
    bike = metrics_by_category.get("BIKE") or {}

    summary = {
        "schema": "drivesense-mot-summary-v1",
        "evaluated_classes": sorted(per_class),
        "HOTA_HUMAN": human.get("HOTA"),
        "HOTA_VEHICLE": vehicle.get("HOTA"),
        "HOTA_BIKE": bike.get("HOTA"),
        "HOTA_CLASS_MACRO": cls_avg.get("HOTA") if cls_avg.get("HOTA") is not None else _mean("HOTA"),
        "HOTA_DETECTION_WEIGHTED": _weighted("HOTA"),
        "DetA_HUMAN": human.get("DetA"),
        "DetA_VEHICLE": vehicle.get("DetA"),
        "DetA_BIKE": bike.get("DetA"),
        "DetA_CLASS_MACRO": cls_avg.get("DetA") if cls_avg.get("DetA") is not None else _mean("DetA"),
        "DetA_DETECTION_WEIGHTED": _weighted("DetA"),
        "AssA_HUMAN": human.get("AssA"),
        "AssA_VEHICLE": vehicle.get("AssA"),
        "AssA_BIKE": bike.get("AssA"),
        "AssA_CLASS_MACRO": cls_avg.get("AssA") if cls_avg.get("AssA") is not None else _mean("AssA"),
        "AssA_DETECTION_WEIGHTED": _weighted("AssA"),
        "IDF1_HUMAN": human.get("IDF1"),
        "IDF1_VEHICLE": vehicle.get("IDF1"),
        "IDF1_BIKE": bike.get("IDF1"),
        "IDF1_CLASS_MACRO": cls_avg.get("IDF1") if cls_avg.get("IDF1") is not None else _mean("IDF1"),
        "IDF1_DETECTION_WEIGHTED": _weighted("IDF1"),
        "MOTA_HUMAN": human.get("MOTA"),
        "MOTA_VEHICLE": vehicle.get("MOTA"),
        "MOTA_BIKE": bike.get("MOTA"),
        "MOTA_CLASS_MACRO": cls_avg.get("MOTA") if cls_avg.get("MOTA") is not None else _mean("MOTA"),
        "MOTA_DETECTION_WEIGHTED": _weighted("MOTA"),
        "IDSW_HUMAN": human.get("IDSW"),
        "IDSW_VEHICLE": vehicle.get("IDSW"),
        "IDSW_BIKE": bike.get("IDSW"),
        "IDSW_ALL_CLASSES": _sum_int("IDSW"),
        "TP_HUMAN": human.get("TP"),
        "FP_HUMAN": human.get("FP"),
        "FN_HUMAN": human.get("FN"),
        "Frag_HUMAN": human.get("Frag"),
        "GT_Dets_HUMAN": human.get("GT_Dets"),
        "TP_VEHICLE": vehicle.get("TP"),
        "FP_VEHICLE": vehicle.get("FP"),
        "FN_VEHICLE": vehicle.get("FN"),
        "Frag_VEHICLE": vehicle.get("Frag"),
        "GT_Dets_VEHICLE": vehicle.get("GT_Dets"),
        "TP_ALL_CLASSES": _sum_int("TP"),
        "FP_ALL_CLASSES": _sum_int("FP"),
        "FN_ALL_CLASSES": _sum_int("FN"),
        "Frag_ALL_CLASSES": _sum_int("Frag"),
        "GT_Dets_ALL_CLASSES": _sum_int("GT_Dets"),
    }
    return summary


def coco_objects(annotation: Path, rows, groups: tuple[str, ...], excluded=frozenset(), classes=DET_CLASSES):
    source = {}
    for row in rows:
        name = row["frame"]["name"]
        if name in source:
            raise ValueError(f"Duplicate detection frame {name}")
        source[name] = row

    gt = {"info": {}, "images": [], "annotations": [],
          "categories": [{"id": index + 1, "name": name} for index, name in enumerate(DET_CLASSES) if name in classes]}
    allowed_ids = {item["id"] for item in gt["categories"]}
    predictions = []
    strata = defaultdict(list)
    annotated = set()
    for image_id, frame in enumerate(frames(annotation), start=1):
        name = frame["name"]
        if Path(name).stem.casefold() in excluded:
            continue
        if name in annotated or name not in source:
            raise ValueError(f"Duplicate annotation or missing detection predictions for {name}")
        annotated.add(name)
        result = source[name]
        width, height = result["frame"]["width"], result["frame"]["height"]
        gt["images"].append({"id": image_id, "file_name": name, "width": width, "height": height})
        conditions = attributes(frame)
        for key in groups:
            strata[f"{key}:{conditions.get(key, 'undefined')}"].append(image_id)
        for label in frame.get("labels") or []:
            original = label["category"]
            category = ALIASES.get(original, DISTRACTORS.get(original, original))
            if category not in classes:
                continue
            box = pixel_box(label.get("box2d"), width, height)
            if box is None:
                continue
            attrs = attributes(label)
            crowd = original in DISTRACTORS or any(flag(attrs, key) for key in ("crowd", "ignore", "iscrowd"))
            x, y, x2, y2 = box
            gt["annotations"].append({
                "id": len(gt["annotations"]) + 1, "image_id": image_id,
                "category_id": DET_CLASSES.index(category) + 1, "bbox": [x, y, x2 - x, y2 - y],
                "area": (x2 - x) * (y2 - y), "iscrowd": int(crowd),
            })
        for detection in result["detections"]:
            if detection["class_id"] + 1 not in allowed_ids:
                continue
            x, y, x2, y2 = detection["bbox"]
            predictions.append({
                "image_id": image_id, "category_id": detection["class_id"] + 1,
                "bbox": [x, y, x2 - x, y2 - y], "score": detection["confidence"],
            })
    return gt, predictions, strata


def evaluate_detection(args) -> dict:
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ValueError("Install pycocotools for detection evaluation") from exc
    from .cache_contract import read_cache_pin, validate_header

    pin = read_cache_pin(args.cache_pin, args.predictions)
    rows = read_lines(args.predictions)
    header = next(rows, None)
    _, models = validate_header(header, pin)
    excluded = frozenset()
    policy_path = getattr(args, "split_policy", None)
    if policy_path:
        from .datasets.partitions import load_policy

        excluded = frozenset(name.casefold() for name in load_policy(policy_path)["final"])
    selected = getattr(args, "classes", None) or DET_CLASSES
    if not set(selected) <= set(DET_CLASSES):
        raise ValueError("Unknown BDD detection class")
    gt, predictions, strata = coco_objects(args.ground_truth, rows, tuple(args.group_by), excluded, selected)
    if not gt["images"]:
        raise ValueError("No detection images remain in the selected evaluation scope")
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    if predictions:
        predicted = coco.loadRes(predictions)
    else:
        predicted = COCO()
        predicted.dataset = {"images": gt["images"], "categories": gt["categories"], "annotations": []}
        predicted.createIndex()

    def score(ids):
        evaluator = COCOeval(coco, predicted, "bbox")
        evaluator.params.imgIds = ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        return {
            name: float(value) if value >= 0 else None
            for name, value in zip(("mAP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"), evaluator.stats[:6])
        } | {"frames": len(ids)}

    result = {
        "method": "COCO bbox metrics on BDD100K 2020 detection annotations",
        "detector": models, "cache_contract": header["contract"],
        "split_policy_sha256": digest_file(policy_path)["sha256"] if policy_path else None,
        "classes": [item["name"] for item in gt["categories"]],
        "annotations_sha256": digest_file(args.ground_truth)["sha256"],
        "predictions_sha256": digest_file(args.predictions)["sha256"],
        "all": score([image["id"] for image in gt["images"]]),
        "groups": {name: score(ids) for name, ids in sorted(strata.items())},
    }
    write_json(args.output, result)
    return result
