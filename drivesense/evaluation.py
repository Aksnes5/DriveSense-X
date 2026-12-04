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
        modules = [sys.modules[name] for name in sorted(set(module_names)) if hasattr(sys.modules[name], "np")]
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
        all_metrics = [*metric_objects, trackeval.metrics.Count()]
        with trackeval_compatible(type(item).__module__ for item in (dataset, *all_metrics)):
            results, _ = evaluator.evaluate([dataset], metric_objects)
            tracker_results = results[dataset.get_name()]["drivesense"]
            combined = tracker_results["COMBINED_SEQ"]
            metrics = {category: extract_trackeval_stats(entry) for category, entry in combined.items()}
            per_sequence = build_per_sequence_metrics(
                tracker_results,
                super_categories=dataset.super_categories,
                ordinary_classes=tuple(dataset.class_list),
                metric_objects=all_metrics,
            )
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

    result = {
        "evaluator_schema_version": MOT_EVAL_SCHEMA_VERSION,
        "method": "TrackEval BDD100K validation", "frame_stride": stride, "frames_per_sequence": counts,
        "ground_truth_crowd_id_policy": "unique_per_box_v2_1",
        "per_sequence_superclass_policy": "official_trackeval_combine_classes_det_averaged_per_seq",
        "predictions_sha256": prediction_digests, "run_provenance": method, "evaluator": installation,
        "annotation_sha256": annotation_digests,
        "metrics": metrics,
        "summary": build_mot_summary(metrics, per_sequence_superclass_status="OFFICIAL_PER_SEQUENCE_COMBINED"),
        "per_sequence": per_sequence,
    }
    write_json(args.output, result)
    return result


MOT_EVAL_SCHEMA_VERSION = "drivesense-mot-eval-v2"
MOT_SUMMARY_SCHEMA_VERSION = "drivesense-mot-summary-v2"

# Exact official TrackEval BDD100K ordinary classes & super-categories (trackeval/datasets/bdd100k.py:53-61)
BDD_ORDINARY_CLASSES: tuple[str, ...] = (
    "pedestrian", "rider", "car", "bus", "truck", "train", "motorcycle", "bicycle",
)
BDD_ORDINARY_CLASS_SET = frozenset(BDD_ORDINARY_CLASSES)
BDD_SUPER_CATEGORIES: dict[str, tuple[str, ...]] = {
    "HUMAN": ("pedestrian", "rider"),
    "VEHICLE": ("car", "truck", "bus", "train"),
    "BIKE": ("motorcycle", "bicycle"),
}
TRACKEVAL_CLASS_MACRO_KEYS: tuple[str, ...] = ("cls_comb_cls_av", "CLS_AVERAGED")
TRACKEVAL_DET_WEIGHTED_KEYS: tuple[str, ...] = ("cls_comb_det_av", "DET_AVERAGED")
TRACKEVAL_OTHER_COMBINED_KEYS = frozenset({"COMBINED", "all"})
TRACKEVAL_NON_ORDINARY_KEYS = (
    frozenset(BDD_SUPER_CATEGORIES)
    | frozenset(TRACKEVAL_CLASS_MACRO_KEYS)
    | frozenset(TRACKEVAL_DET_WEIGHTED_KEYS)
    | TRACKEVAL_OTHER_COMBINED_KEYS
)


def classify_trackeval_categories(metrics_by_category: dict) -> dict[str, dict[str, dict]]:
    """Strictly partition TrackEval output keys using the official BDD100K allowlist (never a loose denylist)."""
    classified: dict[str, dict[str, dict]] = {
        "ordinary": {},
        "super_categories": {},
        "class_macro": {},
        "det_weighted": {},
        "other_combined": {},
        "unknown": {},
    }
    if not isinstance(metrics_by_category, dict):
        return classified
    for name, values in metrics_by_category.items():
        if not isinstance(values, dict):
            continue
        if name in BDD_ORDINARY_CLASS_SET:
            classified["ordinary"][name] = values
        elif name in BDD_SUPER_CATEGORIES:
            classified["super_categories"][name] = values
        elif name in TRACKEVAL_CLASS_MACRO_KEYS:
            classified["class_macro"][name] = values
        elif name in TRACKEVAL_DET_WEIGHTED_KEYS:
            classified["det_weighted"][name] = values
        elif name in TRACKEVAL_OTHER_COMBINED_KEYS:
            classified["other_combined"][name] = values
        else:
            classified["unknown"][name] = values
    return classified


def _opt_float(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        return None
    val = mapping[key]
    num = float(np.mean(val)) if isinstance(val, (list, tuple, np.ndarray)) else float(val)
    return num if np.isfinite(num) else None


def _opt_int(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        return None
    if isinstance(mapping[key], bool):
        return None
    return int(mapping[key])


def _support_status(gt_dets: int | None, fp: int | None, pred_dets: int | None) -> str:
    if gt_dets is None:
        return "UNKNOWN_SUPPORT"
    if gt_dets > 0:
        return "GT_PRESENT"
    if (fp is not None and fp > 0) or (pred_dets is not None and pred_dets > 0):
        return "FP_ONLY_NO_GT"
    return "EMPTY_NO_GT_NO_PRED"


def extract_trackeval_stats(entry: dict) -> dict:
    """Extract official TrackEval HOTA, CLEAR, Identity, and Count metrics without fabricating missing counts."""
    hota = entry.get("HOTA") or {}
    clear = entry.get("CLEAR") or {}
    identity = entry.get("Identity") or {}
    count = entry.get("Count") or {}

    tp = _opt_int(clear, "CLR_TP")
    fp = _opt_int(clear, "CLR_FP")
    fn = _opt_int(clear, "CLR_FN")
    # Official TrackEval Count stores GT detections under Count["GT_Dets"] and predicted detections under Count["Dets"].
    gt_dets = _opt_int(count, "GT_Dets")
    if gt_dets is None and tp is not None and fn is not None:
        gt_dets = tp + fn
    pred_dets = _opt_int(count, "Dets")
    if pred_dets is None and tp is not None and fp is not None:
        pred_dets = tp + fp
    return {
        "HOTA": _opt_float(hota, "HOTA"),
        "DetA": _opt_float(hota, "DetA"),
        "AssA": _opt_float(hota, "AssA"),
        "LocA": _opt_float(hota, "LocA"),
        "MOTA": _opt_float(clear, "MOTA"),
        "IDSW": _opt_int(clear, "IDSW"),
        "IDF1": _opt_float(identity, "IDF1"),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Frag": _opt_int(clear, "Frag"),
        "GT_Dets": gt_dets,
        "Pred_Dets": pred_dets,
        "GT_IDs": _opt_int(count, "GT_IDs"),
        "Pred_IDs": _opt_int(count, "IDs"),
        "IDTP": _opt_int(identity, "IDTP"),
        "IDFP": _opt_int(identity, "IDFP"),
        "IDFN": _opt_int(identity, "IDFN"),
        "support_status": _support_status(gt_dets, fp, pred_dets),
    }


def _combine_hota_numpy(cat_hota: dict[str, dict], mode: str) -> dict:
    required = ("HOTA_TP", "HOTA_FN", "HOTA_FP", "AssA", "LocA")
    for cls, item in cat_hota.items():
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: HOTA for {cls} missing {missing}")
    if mode == "det_averaged":
        res: dict[str, object] = {}
        for field in ("HOTA_TP", "HOTA_FN", "HOTA_FP"):
            res[field] = np.sum([np.asarray(v[field], dtype=np.int64) for v in cat_hota.values()], axis=0)
        denom_tp = np.maximum(1e-10, res["HOTA_TP"])
        for field in ("AssRe", "AssPr", "AssA"):
            if all(field in v for v in cat_hota.values()):
                weighted = np.sum([np.asarray(v[field], dtype=np.float64) * np.asarray(v["HOTA_TP"], dtype=np.float64)
                                   for v in cat_hota.values()], axis=0)
                res[field] = weighted / denom_tp
        loca_weighted = np.sum([np.asarray(v["LocA"], dtype=np.float64) * np.asarray(v["HOTA_TP"], dtype=np.float64)
                                for v in cat_hota.values()], axis=0)
        res["LocA"] = np.maximum(1e-10, loca_weighted) / denom_tp
        res["DetRe"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"])
        res["DetPr"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FP"])
        res["DetA"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"] + res["HOTA_FP"])
        res["HOTA"] = np.sqrt(res["DetA"] * res["AssA"])
        return res
    if mode == "class_averaged":
        res = {}
        for field in ("HOTA_TP", "HOTA_FN", "HOTA_FP"):
            res[field] = np.sum([np.asarray(v[field], dtype=np.int64) for v in cat_hota.values()], axis=0)
        for field in ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "AssRe", "AssPr", "LocA"):
            if all(field in v for v in cat_hota.values()):
                res[field] = np.mean([np.asarray(v[field], dtype=np.float64) for v in cat_hota.values()], axis=0)
        return res
    raise ValueError(f"Unsupported TrackEval combination mode: {mode}")


def _combine_clear_numpy(cat_clear: dict[str, dict], mode: str) -> dict:
    required = ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW")
    for cls, item in cat_clear.items():
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: CLEAR for {cls} missing {missing}")
    int_fields = ("CLR_TP", "CLR_FN", "CLR_FP", "IDSW", "Frag", "MT", "PT", "ML", "CLR_Frames")
    if mode == "det_averaged":
        res: dict[str, object] = {}
        for field in int_fields:
            if all(field in v and v[field] is not None for v in cat_clear.values()):
                res[field] = int(sum(int(v[field]) for v in cat_clear.values()))
        if all("MOTP_sum" in v and v["MOTP_sum"] is not None for v in cat_clear.values()):
            res["MOTP_sum"] = float(sum(float(v["MOTP_sum"]) for v in cat_clear.values()))
        denom = max(1.0, float(res["CLR_TP"] + res["CLR_FN"]))
        res["MOTA"] = float((res["CLR_TP"] - res["CLR_FP"] - res["IDSW"]) / denom)
        res["CLR_Re"] = float(res["CLR_TP"] / denom)
        res["CLR_Pr"] = float(res["CLR_TP"] / max(1.0, float(res["CLR_TP"] + res["CLR_FP"])))
        return res
    if mode == "class_averaged":
        res = {}
        for field in int_fields:
            if all(field in v and v[field] is not None for v in cat_clear.values()):
                res[field] = int(sum(int(v[field]) for v in cat_clear.values()))
        for field in ("MOTA", "MOTP", "MODA", "CLR_Re", "CLR_Pr"):
            if all(field in v and v[field] is not None for v in cat_clear.values()):
                res[field] = float(np.mean([float(v[field]) for v in cat_clear.values()]))
        return res
    raise ValueError(f"Unsupported TrackEval combination mode: {mode}")


def _combine_identity_numpy(cat_id: dict[str, dict], mode: str) -> dict:
    required = ("IDTP", "IDFP", "IDFN")
    for cls, item in cat_id.items():
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: Identity for {cls} missing {missing}")
    if mode == "det_averaged":
        idtp = int(sum(int(v["IDTP"]) for v in cat_id.values()))
        idfp = int(sum(int(v["IDFP"]) for v in cat_id.values()))
        idfn = int(sum(int(v["IDFN"]) for v in cat_id.values()))
        return {
            "IDTP": idtp, "IDFP": idfp, "IDFN": idfn,
            "IDR": float(idtp / max(1.0, float(idtp + idfn))),
            "IDP": float(idtp / max(1.0, float(idtp + idfp))),
            "IDF1": float(idtp / max(1.0, float(idtp + 0.5 * idfp + 0.5 * idfn))),
        }
    if mode == "class_averaged":
        res: dict[str, object] = {
            f: int(sum(int(v[f]) for v in cat_id.values())) for f in ("IDTP", "IDFP", "IDFN")
        }
        for field in ("IDF1", "IDR", "IDP"):
            if all(field in v and v[field] is not None for v in cat_id.values()):
                res[field] = float(np.mean([float(v[field]) for v in cat_id.values()]))
        return res
    raise ValueError(f"Unsupported TrackEval combination mode: {mode}")


def _combine_count_numpy(cat_count: dict[str, dict]) -> dict:
    res: dict[str, int] = {}
    for field in ("Dets", "GT_Dets", "IDs", "GT_IDs"):
        if all(field in v and v[field] is not None for v in cat_count.values()):
            res[field] = int(sum(int(v[field]) for v in cat_count.values()))
    return res


def combine_raw_trackeval_classes(
    raw_by_class: dict[str, dict],
    subset_classes: tuple[str, ...] | list[str],
    *,
    mode: str = "det_averaged",
    metric_objects: list | None = None,
) -> dict:
    """Combine raw TrackEval per-class dicts using official TrackEval metric combiners (or exact NumPy equivalent).

    Raises ``ValueError("INSUFFICIENT_TRACKEVAL_INTERNAL_STATS...")`` if required internal TrackEval arrays/counts
    are missing — NEVER fabricates super-class metrics from compressed scalar HOTA/MOTA/IDF1 values.
    """
    present = {cls: raw_by_class[cls] for cls in subset_classes if cls in raw_by_class and isinstance(raw_by_class[cls], dict)}
    if not present:
        raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: none of {list(subset_classes)} present")

    if metric_objects is not None:
        combined: dict[str, dict] = {}
        for metric in metric_objects:
            mname = metric.get_name()
            if not all(mname in entry for entry in present.values()):
                raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: metric {mname} missing in raw class dicts")
            sub = {cls: entry[mname] for cls, entry in present.items()}
            if mode == "det_averaged":
                combined[mname] = metric.combine_classes_det_averaged(sub)
            elif mode == "class_averaged":
                combined[mname] = metric.combine_classes_class_averaged(sub)
            else:
                raise ValueError(f"Unsupported TrackEval combination mode: {mode}")
        return combined

    # Pure-NumPy exact equivalent of trackeval/metrics/{hota,clear,identity,count}.py
    for mname in ("HOTA", "CLEAR", "Identity"):
        if not all(mname in entry and isinstance(entry[mname], dict) for entry in present.values()):
            raise ValueError(f"INSUFFICIENT_TRACKEVAL_INTERNAL_STATS: missing raw {mname} dict (cannot combine final scalars)")
    combined = {
        "HOTA": _combine_hota_numpy({c: e["HOTA"] for c, e in present.items()}, mode),
        "CLEAR": _combine_clear_numpy({c: e["CLEAR"] for c, e in present.items()}, mode),
        "Identity": _combine_identity_numpy({c: e["Identity"] for c, e in present.items()}, mode),
    }
    if all("Count" in e and isinstance(e["Count"], dict) for e in present.values()):
        combined["Count"] = _combine_count_numpy({c: e["Count"] for c, e in present.items()})
    return combined


def build_per_sequence_metrics(
    tracker_results: dict[str, dict],
    *,
    super_categories: dict[str, tuple[str, ...] | list[str]] = BDD_SUPER_CATEGORIES,
    ordinary_classes: tuple[str, ...] = BDD_ORDINARY_CLASSES,
    metric_objects: list | None = None,
) -> dict[str, dict[str, dict]]:
    """Build per-sequence metrics INCLUDING official per-sequence HUMAN, VEHICLE, BIKE, cls_comb_det_av & cls_comb_cls_av.

    TrackEval only runs combine_classes_* on COMBINED_SEQ; calling the exact same official combiners on each
    sequence's raw ordinary-class internal statistics produces exact, unbiased per-sequence super-class metrics
    for sequence-level paired bootstrap without ever averaging compressed scalars.
    """
    per_sequence: dict[str, dict[str, dict]] = {}
    for seq_name, seq_raw in sorted(tracker_results.items()):
        if seq_name == "COMBINED_SEQ" or not isinstance(seq_raw, dict):
            continue
        seq_out: dict[str, dict] = {}
        raw_ordinary = {cls: seq_raw[cls] for cls in ordinary_classes if cls in seq_raw and isinstance(seq_raw[cls], dict)}
        for cls, entry in raw_ordinary.items():
            seq_out[cls] = extract_trackeval_stats(entry)
        # Official per-sequence super-categories (HUMAN, VEHICLE, BIKE) via combine_classes_det_averaged
        for super_name, sub_classes in super_categories.items():
            present_subs = tuple(c for c in sub_classes if c in raw_ordinary)
            if present_subs:
                comb = combine_raw_trackeval_classes(
                    raw_ordinary, present_subs, mode="det_averaged", metric_objects=metric_objects,
                )
                seq_out[super_name] = extract_trackeval_stats(comb)
        # Official per-sequence multi-class combinations (cls_comb_det_av & cls_comb_cls_av)
        if raw_ordinary:
            seq_out["cls_comb_det_av"] = extract_trackeval_stats(
                combine_raw_trackeval_classes(raw_ordinary, tuple(raw_ordinary), mode="det_averaged", metric_objects=metric_objects)
            )
            seq_out["cls_comb_cls_av"] = extract_trackeval_stats(
                combine_raw_trackeval_classes(raw_ordinary, tuple(raw_ordinary), mode="class_averaged", metric_objects=metric_objects)
            )
        per_sequence[seq_name] = seq_out
    return per_sequence


def build_mot_summary(
    metrics_by_category: dict,
    *,
    per_sequence_superclass_status: str | None = None,
) -> dict:
    """Build explicit group, macro-class, detection-weighted, and all-class-count MOT summary (schema v2).

    Strictly prevents TrackEval combined keys (``cls_comb_cls_av``, ``cls_comb_det_av``), super-categories
    (``HUMAN``, ``VEHICLE``, ``BIKE``), compatibility aliases, or unknown keys from ever being misclassified
    as ordinary BDD100K classes or double-counted into all-class totals.
    """
    if not isinstance(metrics_by_category, dict):
        return {}
    parts = classify_trackeval_categories(metrics_by_category)
    ordinary = parts["ordinary"]
    supers = parts["super_categories"]
    human = supers.get("HUMAN") or {}
    vehicle = supers.get("VEHICLE") or {}
    bike = supers.get("BIKE") or {}

    # Priority 1: official TrackEval combined keys; Priority 2: explicit compatibility aliases
    cls_macro_key = next((k for k in TRACKEVAL_CLASS_MACRO_KEYS if k in parts["class_macro"]), None)
    det_weight_key = next((k for k in TRACKEVAL_DET_WEIGHTED_KEYS if k in parts["det_weighted"]), None)
    cls_avg = parts["class_macro"].get(cls_macro_key) if cls_macro_key else None
    det_avg = parts["det_weighted"].get(det_weight_key) if det_weight_key else None

    def _class_macro(key: str) -> float | None:
        if isinstance(cls_avg, dict) and cls_avg.get(key) is not None:
            return _opt_float(cls_avg, key)
        if not ordinary:
            return None
        vals = [_opt_float(v, key) for v in ordinary.values()]
        if any(v is None for v in vals):
            return None
        return float(sum(vals) / len(vals))

    def _det_weighted(key: str) -> float | None:
        # Official detection-averaged HOTA/AssA/DetA/IDF1/MOTA CANNOT be fabricated by scalar GT-weighting!
        if isinstance(det_avg, dict) and det_avg.get(key) is not None:
            return _opt_float(det_avg, key)
        return None

    count_mismatches: dict[str, dict[str, int]] = {}

    def _all_class_int(key: str) -> int | None:
        official_val = _opt_int(det_avg, key) if isinstance(det_avg, dict) else None
        ord_vals = [_opt_int(v, key) for v in ordinary.values()] if ordinary else []
        ord_sum = int(sum(ord_vals)) if (ordinary and all(v is not None for v in ord_vals)) else None
        if official_val is not None and ord_sum is not None and official_val != ord_sum:
            count_mismatches[key] = {"official_cls_comb_det_av": official_val, "sum_ordinary_classes": ord_sum}
        if official_val is not None:
            return official_val
        return ord_sum

    cls_macro_source = (
        f"official_{cls_macro_key}" if cls_macro_key == "cls_comb_cls_av"
        else (f"alias_{cls_macro_key}" if cls_macro_key else ("computed_ordinary_classes_mean" if ordinary else "unavailable"))
    )
    det_weighted_source = (
        f"official_{det_weight_key}" if det_weight_key == "cls_comb_det_av"
        else (f"alias_{det_weight_key}" if det_weight_key else "unavailable_scalars_cannot_reconstruct")
    )
    all_counts_source = (
        f"official_{det_weight_key}" if det_weight_key and isinstance(det_avg, dict)
        else ("sum_ordinary_classes_only" if ordinary else "unavailable")
    )

    gt_all = _all_class_int("GT_Dets")
    missing_ordinary = sorted(BDD_ORDINARY_CLASS_SET - set(ordinary))
    summary = {
        "schema": MOT_SUMMARY_SCHEMA_VERSION,
        "evaluated_classes": sorted(ordinary),
        "category_audit": {
            "ordinary_classes_present": sorted(ordinary),
            "ordinary_classes_complete": len(missing_ordinary) == 0,
            "missing_ordinary_classes": missing_ordinary,
            "super_categories_present": sorted(supers),
            "class_macro_keys_present": sorted(parts["class_macro"]),
            "det_weighted_keys_present": sorted(parts["det_weighted"]),
            "other_combined_keys_present": sorted(parts["other_combined"]),
            "unknown_categories_ignored": sorted(parts["unknown"]),
            "class_macro_source": cls_macro_source,
            "det_weighted_source": det_weighted_source,
            "all_class_counts_source": all_counts_source,
            "all_class_count_cross_check_mismatches": count_mismatches,
            "per_sequence_superclass_status": per_sequence_superclass_status or "NOT_SPECIFIED",
        },
        "HOTA_HUMAN": _opt_float(human, "HOTA"),
        "HOTA_VEHICLE": _opt_float(vehicle, "HOTA"),
        "HOTA_BIKE": _opt_float(bike, "HOTA"),
        "HOTA_CLASS_MACRO": _class_macro("HOTA"),
        "HOTA_DETECTION_WEIGHTED": _det_weighted("HOTA"),
        "DetA_HUMAN": _opt_float(human, "DetA"),
        "DetA_VEHICLE": _opt_float(vehicle, "DetA"),
        "DetA_BIKE": _opt_float(bike, "DetA"),
        "DetA_CLASS_MACRO": _class_macro("DetA"),
        "DetA_DETECTION_WEIGHTED": _det_weighted("DetA"),
        "AssA_HUMAN": _opt_float(human, "AssA"),
        "AssA_VEHICLE": _opt_float(vehicle, "AssA"),
        "AssA_BIKE": _opt_float(bike, "AssA"),
        "AssA_CLASS_MACRO": _class_macro("AssA"),
        "AssA_DETECTION_WEIGHTED": _det_weighted("AssA"),
        "IDF1_HUMAN": _opt_float(human, "IDF1"),
        "IDF1_VEHICLE": _opt_float(vehicle, "IDF1"),
        "IDF1_BIKE": _opt_float(bike, "IDF1"),
        "IDF1_CLASS_MACRO": _class_macro("IDF1"),
        "IDF1_DETECTION_WEIGHTED": _det_weighted("IDF1"),
        "MOTA_HUMAN": _opt_float(human, "MOTA"),
        "MOTA_VEHICLE": _opt_float(vehicle, "MOTA"),
        "MOTA_BIKE": _opt_float(bike, "MOTA"),
        "MOTA_CLASS_MACRO": _class_macro("MOTA"),
        "MOTA_DETECTION_WEIGHTED": _det_weighted("MOTA"),
        "IDSW_HUMAN": _opt_int(human, "IDSW"),
        "IDSW_VEHICLE": _opt_int(vehicle, "IDSW"),
        "IDSW_BIKE": _opt_int(bike, "IDSW"),
        "IDSW_ALL_CLASSES": _all_class_int("IDSW"),
        "TP_HUMAN": _opt_int(human, "TP"),
        "FP_HUMAN": _opt_int(human, "FP"),
        "FN_HUMAN": _opt_int(human, "FN"),
        "Frag_HUMAN": _opt_int(human, "Frag"),
        "GT_Dets_HUMAN": _opt_int(human, "GT_Dets"),
        "TP_VEHICLE": _opt_int(vehicle, "TP"),
        "FP_VEHICLE": _opt_int(vehicle, "FP"),
        "FN_VEHICLE": _opt_int(vehicle, "FN"),
        "Frag_VEHICLE": _opt_int(vehicle, "Frag"),
        "GT_Dets_VEHICLE": _opt_int(vehicle, "GT_Dets"),
        "TP_ALL_CLASSES": _all_class_int("TP"),
        "FP_ALL_CLASSES": _all_class_int("FP"),
        "FN_ALL_CLASSES": _all_class_int("FN"),
        "Frag_ALL_CLASSES": _all_class_int("Frag"),
        "GT_Dets_ALL_CLASSES": gt_all,
        "GT_Dets": gt_all,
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
