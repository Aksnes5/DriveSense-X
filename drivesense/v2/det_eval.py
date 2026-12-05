"""Standard BDD100K DET AP/Recall evaluator with filtered-cache refusal and confusion diagnostics."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..core import read_lines
from ..datasets.bdd100k import ALIASES, DET_CLASSES, TRACK_CLASSES, attributes, flag, frames, pixel_box
from ..datasets.common import digest_file, write_json
from ..detectors import COCO_TO_BDD
from ..tracking.association import pairwise_iou


DET_EVAL_PROTOCOL = "drivesense-v2_1-bdd-det-eval-v2"


def build_class_index_audit(class_space: str, classes: tuple[str, ...]) -> dict[str, Any]:
    """Explicitly document DET_CLASSES vs TRACK_CLASSES vs COCO_TO_BDD mappings (never assume identical indices)."""
    supported = set(COCO_TO_BDD.values()) if class_space == "coco" else set(DET_CLASSES)
    return {
        "class_space": class_space,
        "det_class_indices": {name: idx for idx, name in enumerate(DET_CLASSES)},
        "track_class_indices": {name: idx for idx, name in enumerate(TRACK_CLASSES)},
        "det_vs_track_index_aligned": list(DET_CLASSES[:len(TRACK_CLASSES)]) == list(TRACK_CLASSES),
        "coco_to_bdd_supported": sorted(supported & set(classes)),
        "unsupported_classes_in_class_space": sorted(set(classes) - supported),
        "distractor_mappings": dict(DISTRACTORS),
    }


def _evaluate_with_pycocotools(images: list[dict[str, Any]], *, classes: tuple[str, ...]) -> dict[str, Any] | None:
    """Run official pycocotools.cocoeval.COCOeval when installed; return None if unavailable."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        return None
    cat_list = [{"id": i + 1, "name": name} for i, name in enumerate(classes)]
    cat_to_id = {name: i + 1 for i, name in enumerate(classes)}
    gt_dict = {"info": {}, "images": [], "annotations": [], "categories": cat_list}
    preds = []
    ann_id = 1
    for img_id, img in enumerate(images, start=1):
        gt_dict["images"].append({"id": img_id, "file_name": img["name"],
                                  "width": img.get("width", 1280), "height": img.get("height", 720)})
        for g in img["gt"]:
            if g["category"] not in cat_to_id:
                continue
            x1, y1, x2, y2 = g["bbox"]
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            gt_dict["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": cat_to_id[g["category"]],
                "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": int(bool(g.get("crowd"))),
            })
            ann_id += 1
        for p in img["predictions"]:
            if p["category"] not in cat_to_id:
                continue
            x1, y1, x2, y2 = p["bbox"]
            preds.append({
                "image_id": img_id, "category_id": cat_to_id[p["category"]],
                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], "score": float(p["score"]),
            })
    coco_gt = COCO()
    coco_gt.dataset = gt_dict
    coco_gt.createIndex()
    if preds:
        coco_dt = coco_gt.loadRes(preds)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": gt_dict["images"], "categories": cat_list, "annotations": []}
        coco_dt.createIndex()
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    stat_names = ("mAP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100")
    return {name: (float(val) if val >= 0 else None) for name, val in zip(stat_names, ev.stats[:9])}
DISTRACTORS = {"other person": "pedestrian", "other vehicle": "car", "trailer": "truck"}
COCO_IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
SIZE_RANGES = {
    "all": (0.0, float("inf")),
    "small": (0.0, 32.0 * 32.0),
    "medium": (32.0 * 32.0, 96.0 * 96.0),
    "large": (96.0 * 96.0, float("inf")),
}
MAX_DETECTIONS_PER_IMAGE = 100


def _box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _match_image_coco(gt_boxes: np.ndarray, gt_ignore: np.ndarray, gt_crowd: np.ndarray,
                      pred_boxes: np.ndarray, pred_scores: np.ndarray,
                      iou_thresholds: tuple[float, ...], *, max_dets: int = MAX_DETECTIONS_PER_IMAGE):
    order = np.argsort(-pred_scores, kind="stable")[:max_dets]
    pred_boxes = pred_boxes[order]
    n_t, n_p = len(iou_thresholds), len(order)
    dt_tp = np.zeros((n_t, n_p), dtype=bool)
    dt_ignore = np.zeros((n_t, n_p), dtype=bool)
    if n_p == 0 or len(gt_boxes) == 0:
        return dt_tp, dt_ignore
    gt_order = np.argsort(gt_ignore.astype(np.int8), kind="stable")
    gt_boxes, gt_ignore, gt_crowd = gt_boxes[gt_order], gt_ignore[gt_order], gt_crowd[gt_order]
    iou = pairwise_iou(pred_boxes, gt_boxes)
    if np.any(gt_crowd):
        crowd_idx = np.flatnonzero(gt_crowd)
        tl = np.maximum(pred_boxes[:, None, :2], gt_boxes[None, crowd_idx, :2])
        br = np.minimum(pred_boxes[:, None, 2:], gt_boxes[None, crowd_idx, 2:])
        inter = np.prod(np.maximum(0.0, br - tl), axis=2)
        pred_area = np.prod(np.maximum(0.0, pred_boxes[:, 2:] - pred_boxes[:, :2]), axis=1)[:, None]
        iou[:, crowd_idx] = np.divide(inter, pred_area, out=np.zeros_like(inter), where=pred_area > 0)
    for t_idx, thr in enumerate(iou_thresholds):
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        for p_idx in range(n_p):
            best_iou, best_g = thr - 1e-12, -1
            for g_idx in range(len(gt_boxes)):
                if gt_matched[g_idx] and not gt_crowd[g_idx]:
                    continue
                if best_g >= 0 and not gt_ignore[best_g] and gt_ignore[g_idx]:
                    break
                if iou[p_idx, g_idx] >= best_iou:
                    best_iou, best_g = iou[p_idx, g_idx], g_idx
            if best_g == -1:
                continue
            dt_ignore[t_idx, p_idx] = bool(gt_ignore[best_g])
            if not gt_ignore[best_g]:
                dt_tp[t_idx, p_idx] = True
            gt_matched[best_g] = True
    return dt_tp, dt_ignore


def evaluate_coco_protocol_numpy(images: list[dict[str, Any]], *, classes: tuple[str, ...] = DET_CLASSES,
                                 operating_iou: float = 0.50, operating_conf: float = 0.45) -> dict[str, Any]:
    per_class: dict[str, Any] = {}
    confusion = Counter()
    all_conf_points: list[tuple[float, int]] = []

    for img in images:
        gts = [g for g in img["gt"] if not g.get("crowd") and g["category"] in classes]
        preds = [p for p in img["predictions"] if p["category"] in classes and float(p["score"]) >= operating_conf]
        if gts and preds:
            iou = pairwise_iou(np.asarray([g["bbox"] for g in gts], dtype=np.float64),
                               np.asarray([p["bbox"] for p in preds], dtype=np.float64))
            used_gt = set()
            for p_idx in np.argsort([-float(p["score"]) for p in preds], kind="stable"):
                best_g = int(np.argmax(iou[:, p_idx]))
                if best_g not in used_gt and iou[best_g, p_idx] >= operating_iou:
                    used_gt.add(best_g)
                    confusion[(gts[best_g]["category"], preds[p_idx]["category"])] += 1

    for cat in classes:
        cat_metrics: dict[str, Any] = {}
        for size_name, (area_min, area_max) in SIZE_RANGES.items():
            scores_list, tp_list, ign_list = [], [], []
            total_gt = 0
            for img in images:
                c_gt = [g for g in img["gt"] if g["category"] == cat]
                c_pr = [p for p in img["predictions"] if p["category"] == cat]
                gt_boxes = np.asarray([g["bbox"] for g in c_gt], dtype=np.float64).reshape(-1, 4)
                gt_crowd = np.asarray([bool(g.get("crowd")) for g in c_gt], dtype=bool)
                gt_area = np.asarray([_box_area(g["bbox"]) for g in c_gt], dtype=np.float64)
                gt_ignore = gt_crowd | (gt_area < area_min) | (gt_area >= area_max)
                total_gt += int(np.count_nonzero(~gt_ignore))
                pr_boxes = np.asarray([p["bbox"] for p in c_pr], dtype=np.float64).reshape(-1, 4)
                pr_scores = np.asarray([float(p["score"]) for p in c_pr], dtype=np.float64)
                order = np.argsort(-pr_scores, kind="stable")[:MAX_DETECTIONS_PER_IMAGE]
                pr_boxes, pr_scores = pr_boxes[order], pr_scores[order]
                dt_tp, dt_ign = _match_image_coco(gt_boxes, gt_ignore, gt_crowd, pr_boxes, pr_scores, COCO_IOU_THRESHOLDS)
                if len(pr_boxes):
                    pr_area = np.asarray([_box_area(tuple(b)) for b in pr_boxes], dtype=np.float64)
                    dt_ign |= (~dt_tp) & ((pr_area < area_min) | (pr_area >= area_max))[None, :]
                scores_list.append(pr_scores)
                tp_list.append(dt_tp)
                ign_list.append(dt_ign)
            if total_gt == 0:
                entry = {"gt_count": 0, "AP50_95": None, "AP50": None, "AP75": None, "AR100": None}
                if size_name == "all":
                    entry["precision_at_operating_point"] = None
                    entry["recall_at_operating_point"] = None
                cat_metrics[size_name] = entry
                continue
            all_scores = np.concatenate(scores_list) if scores_list else np.zeros(0)
            all_tp = np.concatenate(tp_list, axis=1) if tp_list else np.zeros((len(COCO_IOU_THRESHOLDS), 0), dtype=bool)
            all_ign = np.concatenate(ign_list, axis=1) if ign_list else np.zeros((len(COCO_IOU_THRESHOLDS), 0), dtype=bool)
            if len(all_scores) == 0:
                cat_metrics[size_name] = {"gt_count": total_gt, "AP50_95": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0}
                if size_name == "all":
                    cat_metrics[size_name]["precision_at_operating_point"] = None
                    cat_metrics[size_name]["recall_at_operating_point"] = 0.0
                continue
            order = np.argsort(-all_scores, kind="stable")
            all_scores, all_tp, all_ign = all_scores[order], all_tp[:, order], all_ign[:, order]
            aps, ars = [], []
            op_prec = op_rec = None
            for t_idx, thr in enumerate(COCO_IOU_THRESHOLDS):
                valid = ~all_ign[t_idx]
                tp_cum = np.cumsum(all_tp[t_idx, valid].astype(np.float64))
                fp_cum = np.cumsum((~all_tp[t_idx, valid]).astype(np.float64))
                rec = tp_cum / total_gt
                prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
                for i in range(len(prec) - 2, -1, -1):
                    if prec[i] < prec[i + 1]:
                        prec[i] = prec[i + 1]
                inds = np.searchsorted(rec, RECALL_POINTS, side="left")
                q = np.zeros_like(RECALL_POINTS)
                for r_i, p_i in enumerate(inds):
                    if p_i < len(prec):
                        q[r_i] = prec[p_i]
                aps.append(float(q.mean()))
                ars.append(float(rec[-1]) if len(rec) else 0.0)
                if size_name == "all" and abs(thr - operating_iou) < 1e-6:
                    valid_scores, valid_tp = all_scores[valid], all_tp[t_idx, valid]
                    for sc, hit in zip(valid_scores.tolist(), valid_tp.tolist()):
                        all_conf_points.append((sc, int(hit)))
                    mask_op = valid_scores >= operating_conf
                    tp_op, pred_op = int(np.count_nonzero(valid_tp[mask_op])), int(np.count_nonzero(mask_op))
                    op_prec = float(tp_op / pred_op) if pred_op else None
                    op_rec = float(tp_op / total_gt)
            entry = {"gt_count": total_gt, "AP50_95": float(np.mean(aps)), "AP50": float(aps[0]),
                     "AP75": float(aps[5]), "AR100": float(np.mean(ars))}
            if size_name == "all":
                entry["precision_at_operating_point"] = op_prec
                entry["recall_at_operating_point"] = op_rec
            cat_metrics[size_name] = entry
        per_class[cat] = cat_metrics

    def _mean(field: str, size: str = "all") -> float | None:
        vals = [per_class[c][size].get(field) for c in classes if per_class[c][size].get(field) is not None]
        return float(np.mean(vals)) if vals else None

    total_gt_all = sum(per_class[c]["all"]["gt_count"] for c in classes)
    conf_curve = []
    for thr in (0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.60, 0.75, 0.90):
        hits = sum(hit for sc, hit in all_conf_points if sc >= thr)
        preds = sum(1 for sc, _ in all_conf_points if sc >= thr)
        conf_curve.append({"confidence_threshold": thr, "predictions": preds, "tp_at_operating_iou": hits,
                           "precision": float(hits / preds) if preds else None,
                           "recall": float(hits / total_gt_all) if total_gt_all else None})
    official = _evaluate_with_pycocotools(images, classes=tuple(classes))
    engine_label = "pycocotools_official" if official is not None else "coco_style_numpy_proxy_pycocotools_unavailable"
    numpy_overall = {
        "mAP50_95": _mean("AP50_95", "all"), "AP50": _mean("AP50", "all"), "AP75": _mean("AP75", "all"),
        "AR100": _mean("AR100", "all"), "AP_small": _mean("AP50_95", "small"),
        "AP_medium": _mean("AP50_95", "medium"), "AP_large": _mean("AP50_95", "large"),
        "precision_at_operating_point": _mean("precision_at_operating_point", "all"),
        "recall_at_operating_point": _mean("recall_at_operating_point", "all"),
        "evaluated_classes": [c for c in classes if per_class[c]["all"]["gt_count"] > 0],
    }
    primary_overall = dict(numpy_overall)
    cross_check = None
    if official is not None:
        diffs = {}
        for key in ("mAP50_95", "AP50", "AP75", "AR100", "AP_small", "AP_medium", "AP_large"):
            if official.get(key) is not None:
                primary_overall[key] = official[key]
                if numpy_overall.get(key) is not None:
                    diffs[key] = abs(float(official[key]) - float(numpy_overall[key]))
        cross_check = {"pycocotools_official": official, "numpy_proxy": numpy_overall, "max_abs_diff": max(diffs.values(), default=0.0), "abs_diffs": diffs}
    return {
        "protocol": DET_EVAL_PROTOCOL,
        "evaluation_engine": engine_label,
        "official_pycocotools_used": official is not None,
        "operating_point": {"iou": operating_iou, "confidence": operating_conf},
        "overall": primary_overall,
        "pycocotools_cross_check": cross_check,
        "per_class": per_class,
        "confidence_curve": conf_curve,
        "class_confusion_at_operating_point": {f"{g}->{p}": int(c) for (g, p), c in sorted(confusion.items())},
    }


def evaluate_bdd_det_file(*, ground_truth: Path, predictions: Path, cache_pin: Path | None = None,
                          split_policy: Path | None = None, classes: tuple[str, ...] = DET_CLASSES,
                          operating_iou: float = 0.50, operating_conf: float = 0.45,
                          allow_filtered_diagnostic: bool = False, require_exact_scope: bool = False,
                          output: Path | None = None) -> dict[str, Any]:
    rows = read_lines(Path(predictions).resolve())
    header = next(rows, None)
    if not header or header.get("type") != "detection_cache":
        raise ValueError(f"Expected a DriveSense detection_cache JSONL at {predictions}")
    if cache_pin is not None:
        from ..cache_contract import read_cache_pin, validate_header

        validate_header(header, read_cache_pin(cache_pin, predictions))
    contract = header.get("contract") or {}
    det_conf = float(contract.get("confidence", header.get("manifest", {}).get("config", {}).get("detector", {}).get("confidence", 0.0)))
    is_filtered = det_conf > 0.05
    if is_filtered and not allow_filtered_diagnostic:
        raise ValueError(f"Refusing standard AP on high-confidence-filtered cache (confidence={det_conf} > 0.05).")
    class_space = contract.get("class_space", header.get("manifest", {}).get("config", {}).get("detector", {}).get("class_space", "bdd"))
    supported = set(COCO_TO_BDD.values()) if class_space == "coco" else set(DET_CLASSES)
    excluded, development = frozenset(), frozenset()
    if split_policy is not None:
        from ..datasets.partitions import load_policy

        policy = load_policy(split_policy)
        excluded = frozenset(name.casefold() for name in policy["final"])
        development = frozenset(name.casefold() for name in policy["development"])
    if require_exact_scope and (split_policy is None or cache_pin is None):
        raise ValueError("Exact DET scope requires a split policy and a trusted cache pin")
    pred_by_name = {}
    for row in rows:
        name = row["frame"]["name"]
        if require_exact_scope and name in pred_by_name:
            raise ValueError(f"Duplicate DET prediction frame {name!r}")
        pred_by_name[name] = row
    images, seen = [], set()
    for frame in frames(Path(ground_truth).resolve()):
        name = frame["name"]
        if require_exact_scope:
            video = (frame.get("videoName") or Path(name).stem).casefold()
            if (name in seen or video not in development or Path(name).stem.casefold() in excluded
                    or name not in pred_by_name):
                raise ValueError(f"DET frame outside the exact development/cache scope: {name!r}")
            seen.add(name)
        if Path(name).stem.casefold() in excluded or name not in pred_by_name:
            continue
        rec = pred_by_name[name]
        w, h = int(rec["frame"]["width"]), int(rec["frame"]["height"])
        gt_items = []
        for label in frame.get("labels") or []:
            orig = label["category"]
            cat = ALIASES.get(orig, DISTRACTORS.get(orig, orig))
            if cat not in classes:
                continue
            box = pixel_box(label.get("box2d"), w, h)
            if box is None:
                continue
            attrs = attributes(label)
            crowd = orig in DISTRACTORS or any(flag(attrs, k) for k in ("crowd", "ignore", "iscrowd"))
            gt_items.append({"category": cat, "bbox": box, "crowd": bool(crowd)})
        pr_items = [
            {"category": DET_CLASSES[int(d["class_id"])], "bbox": tuple(float(v) for v in d["bbox"]), "score": float(d["confidence"])}
            for d in (rec.get("detections") or []) if 0 <= int(d["class_id"]) < len(DET_CLASSES) and DET_CLASSES[int(d["class_id"])] in classes
        ]
        images.append({"name": name, "width": w, "height": h, "gt": gt_items, "predictions": pr_items})
    if require_exact_scope and seen != pred_by_name.keys():
        raise ValueError("DET cache has frames outside the GT keyframe set")
    if not images:
        raise ValueError("No overlapping DET frames found between ground truth and predictions")
    report = evaluate_coco_protocol_numpy(images, classes=tuple(classes), operating_iou=operating_iou, operating_conf=operating_conf)
    report.update({
        "distinction": "BDD_DET_STANDARD_EVALUATION" if not is_filtered else "FILTERED_CACHE_DIAGNOSTIC_NOT_STANDARD_AP",
        "FILTERED_CACHE_NOT_STANDARD_AP": bool(is_filtered),
        "detector_cache_confidence": det_conf,
        "class_space": class_space,
        "class_index_audit": build_class_index_audit(class_space, tuple(classes)),
        "supported_classes": sorted(supported & set(classes)),
        "unsupported_classes": sorted(set(classes) - supported),
        "frames_evaluated": len(images),
        "evaluation_image_names": sorted(img["name"] for img in images),
        "provenance": {
            "ground_truth_sha256": digest_file(ground_truth)["sha256"],
            "predictions_sha256": digest_file(predictions)["sha256"],
            "split_policy_sha256": digest_file(split_policy)["sha256"] if split_policy else None,
            "final_split_excluded": split_policy is not None,
        },
    })
    if output is not None:
        write_json(Path(output), report)
    return report


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache-pin", type=Path, default=None)
    parser.add_argument("--split-policy", type=Path, default=None)
    parser.add_argument("--classes", nargs="+", choices=DET_CLASSES, default=list(DET_CLASSES))
    parser.add_argument("--operating-iou", type=float, default=0.50)
    parser.add_argument("--operating-conf", type=float, default=0.45)
    parser.add_argument("--allow-filtered-diagnostic", action="store_true")
    parser.add_argument("--require-exact-scope", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report = evaluate_bdd_det_file(
        ground_truth=args.ground_truth, predictions=args.predictions, cache_pin=args.cache_pin,
        split_policy=args.split_policy, classes=tuple(args.classes), operating_iou=args.operating_iou,
        operating_conf=args.operating_conf, allow_filtered_diagnostic=args.allow_filtered_diagnostic,
        require_exact_scope=args.require_exact_scope, output=args.output,
    )
    print(json.dumps({"distinction": report["distinction"], "frames_evaluated": report["frames_evaluated"],
                      "mAP50_95": report["overall"]["mAP50_95"], "AP50": report["overall"]["AP50"],
                      "AR100": report["overall"]["AR100"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
