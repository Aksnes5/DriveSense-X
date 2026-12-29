#!/usr/bin/env python3
"""Real RTX A6000 BDD100K 5-Member Deep Ensemble: Calibration, Weather-Shift OOD & Split Conformal.

Trains 5 independent ResNet-SE perception models (pure torch.nn, zero external weight downloads)
on leak-free BDD100K 100k detection crops strictly excluding the sealed ``final`` split:
  - 6 In-Distribution (ID) road classes: pedestrian, car, truck, bus, traffic light, traffic sign
  - 4 Held-Out Unseen OOD road classes:  rider, bicycle, motorcycle, train
  - Real BDD100K domain-shift evaluation:
      1. Clear Daytime (nominal ID)
      2. Adverse Weather / Night (rainy, foggy, snowy, overcast, night, dawn/dusk)
      3. Unseen Road Categories (genuine real-world OOD hazards)

Produces exact ensemble-mixture Temperature Scaling, Aleatoric/Epistemic MI decomposition,
OOD AUROC & FPR@95% TPR, empirical split conformal coverage (nominal target 90%),
and an exported ONNX FP32 artifact for edge latency profiling.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.datasets.bdd100k import DET_CLASSES, attributes, boxes_for, det_annotation, frames
from drivesense.datasets.common import digest_file, write_json
from drivesense.datasets.partitions import load_policy
from scripts.v4_core_gpu_campaign.resume_guard import fingerprint, guard_run, source_stats


ID_CLASSES: tuple[str, ...] = (
    "pedestrian",
    "car",
    "truck",
    "bus",
    "traffic light",
    "traffic sign",
)
OOD_CLASSES: tuple[str, ...] = (
    "rider",
    "bicycle",
    "motorcycle",
    "train",
)
ID_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(ID_CLASSES)}
OOD_SET: set[str] = set(OOD_CLASSES)

CLEAR_WEATHERS = {"clear", "partly cloudy"}
ADVERSE_WEATHERS = {"rainy", "foggy", "snowy", "overcast"}
ADVERSE_TIMES = {"night", "dawn/dusk"}


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] [v4-ood-ens] {msg}", flush=True)


def classify_domain_shift(attrs: dict[str, str]) -> str:
    """Partition BDD100K frame attributes into nominal clear-day vs adverse weather/night."""
    weather = str(attrs.get("weather", "")).strip().lower()
    tod = str(attrs.get("timeofday", "")).strip().lower()
    if weather in ADVERSE_WEATHERS or tod in ADVERSE_TIMES:
        return "adverse_weather_night"
    if weather in CLEAR_WEATHERS and tod == "daytime":
        return "clear_daytime"
    return "other_nominal"


def index_bdd_crops_leak_free(
    *,
    bdd_root: Path,
    split_policy: Path,
    split: str,
    max_per_id_class: int = 16000,
    max_ood_crops: int = 6000,
    min_box_px: int = 16,
    seed: int = 19,
) -> dict[str, Any]:
    """Index BDD100K detection crops while strictly excluding all sealed ``final`` stems."""
    policy = load_policy(split_policy)
    excluded_final = {name.casefold() for name in policy["final"]}

    ann_path = det_annotation(bdd_root, split)
    img_dir = bdd_root / "images" / "100k" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Missing BDD100K image directory: {img_dir}")

    rows = frames(ann_path)
    skipped_counter: Counter[str] = Counter()
    id_buckets: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(ID_CLASSES))}
    ood_bucket: list[dict[str, Any]] = []
    final_excluded_count = 0

    for row in rows:
        name = str(row.get("name", ""))
        if not name:
            continue
        stem = Path(name).stem
        if stem.casefold() in excluded_final:
            final_excluded_count += 1
            continue
        img_path = img_dir / name
        if not img_path.is_file():
            continue
        attrs = attributes(row)
        domain = classify_domain_shift(attrs)
        boxes = boxes_for(row, classes=DET_CLASSES, size=(1280, 720), skipped=skipped_counter, tracking=False)
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy
            bw, bh = x2 - x1, y2 - y1
            if bw < min_box_px or bh < min_box_px:
                continue
            item = {
                "image": str(img_path),
                "stem": stem,
                "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "category": box.category,
                "domain": domain,
                "weather": str(attrs.get("weather", "undefined")),
                "timeofday": str(attrs.get("timeofday", "undefined")),
                "occluded": bool(box.occluded),
            }
            if box.category in ID_TO_IDX:
                item["label"] = ID_TO_IDX[box.category]
                item["is_ood"] = False
                id_buckets[item["label"]].append(item)
            elif box.category in OOD_SET:
                item["label"] = -1
                item["is_ood"] = True
                ood_bucket.append(item)

    rng = np.random.default_rng(seed)
    selected_id: list[dict[str, Any]] = []
    class_counts: dict[str, int] = {}
    for cls_idx, cls_name in enumerate(ID_CLASSES):
        pool = id_buckets[cls_idx]
        if len(pool) > max_per_id_class:
            chosen_idx = rng.choice(len(pool), size=max_per_id_class, replace=False)
            pool = [pool[int(i)] for i in chosen_idx]
        selected_id.extend(pool)
        class_counts[cls_name] = len(pool)

    rng.shuffle(selected_id)

    selected_ood: list[dict[str, Any]] = list(ood_bucket)
    if len(selected_ood) > max_ood_crops:
        chosen_idx = rng.choice(len(selected_ood), size=max_ood_crops, replace=False)
        selected_ood = [selected_ood[int(i)] for i in chosen_idx]

    # Strict leak verification
    for rec in selected_id + selected_ood:
        if rec["stem"].casefold() in excluded_final:
            raise AssertionError(f"Leakage violation: final stem {rec['stem']} entered {split} crop index")

    return {
        "split": split,
        "split_policy_sha256": digest_file(split_policy)["sha256"],
        "final_stems_excluded": int(final_excluded_count),
        "id_class_counts": class_counts,
        "id_records": selected_id,
        "ood_records": selected_ood,
    }


def _extract_image_group_crops(
    group: tuple[str, list[tuple[int, list[float]]]],
    crop_size: int,
) -> list[tuple[int, np.ndarray]]:
    """Open each JPEG image once and crop all requested boxes inside it."""
    img_path, box_items = group
    out: list[tuple[int, np.ndarray]] = []
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        for idx, xyxy in box_items:
            x1, y1, x2, y2 = xyxy
            # Add 8% context margin around box
            bw, bh = x2 - x1, y2 - y1
            mx, my = 0.08 * bw, 0.08 * bh
            cx1 = max(0, int(math.floor(x1 - mx)))
            cy1 = max(0, int(math.floor(y1 - my)))
            cx2 = min(w, int(math.ceil(x2 + mx)))
            cy2 = min(h, int(math.ceil(y2 + my)))
            if cx2 <= cx1 + 1 or cy2 <= cy1 + 1:
                cx1, cy1, cx2, cy2 = 0, 0, w, h
            crop = rgb.crop((cx1, cy1, cx2, cy2)).resize((crop_size, crop_size), Image.BILINEAR)
            out.append((idx, np.asarray(crop, dtype=np.uint8)))
    return out


def materialize_crop_cache(
    records: list[dict[str, Any]],
    *,
    cache_npy_path: Path,
    crop_size: int = 96,
    num_workers: int = 8,
) -> np.ndarray:
    """Materialize N x H x W x 3 uint8 crop tensor on disk once for fast multi-member GPU training."""
    n = len(records)
    manifest = cache_npy_path.with_suffix(".inputs.json")
    key = fingerprint([crop_size, records, source_stats(r["image"] for r in records)])
    if cache_npy_path.is_file() and manifest.is_file() and json.loads(manifest.read_text()) == key:
        arr = np.load(cache_npy_path, mmap_mode="r")
        if arr.shape == (n, crop_size, crop_size, 3) and arr.dtype == np.uint8:
            _log(f"Reusing cached crops {cache_npy_path.name} ({arr.shape})")
            return np.asarray(arr)

    cache_npy_path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[tuple[int, list[float]]]] = {}
    for idx, rec in enumerate(records):
        grouped.setdefault(rec["image"], []).append((idx, rec["xyxy"]))

    arr = np.empty((n, crop_size, crop_size, 3), dtype=np.uint8)
    items = list(grouped.items())
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        for batch in pool.map(lambda g: _extract_image_group_crops(g, crop_size), items):
            for idx, crop_u8 in batch:
                arr[idx] = crop_u8

    tmp_path = cache_npy_path.with_suffix(".tmp.npy")
    np.save(tmp_path, arr)
    manifest.unlink(missing_ok=True)
    tmp_path.replace(cache_npy_path)
    write_json(manifest, key)
    _log(f"Materialized {n} crops ({crop_size}x{crop_size}) -> {cache_npy_path.name} in {time.perf_counter() - t0:.1f}s")
    return arr


# ==================== PURE-NUMPY CALIBRATION, OOD & SPLIT CONFORMAL MATH ====================

def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(float(temp), 1e-4)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return float(ece)


def fit_ensemble_mixture_temperature(logits_m_n_c: np.ndarray, labels: np.ndarray) -> float:
    """Fit exact scalar temperature T > 0 minimizing NLL of ensemble mixture mean_m softmax(z_m / T)."""
    def obj(log_t: float) -> float:
        t = math.exp(log_t)
        probs_m = _softmax_np(logits_m_n_c, temp=t)
        mean_p = np.mean(probs_m, axis=0)
        return compute_nll(mean_p, labels)

    res = minimize_scalar(obj, bounds=(math.log(0.25), math.log(8.0)), method="bounded")
    return float(math.exp(float(res.x)))


def decompose_ensemble_uncertainty(probs_m_n_c: np.ndarray) -> dict[str, np.ndarray]:
    """Exact information-theoretic decomposition: H[E[p]] = E[H[p]] + I(y; theta | x)."""
    mean_p = np.clip(np.mean(probs_m_n_c, axis=0), 1e-12, 1.0)
    total_ent = -np.sum(mean_p * np.log(mean_p), axis=-1)
    p_clip = np.clip(probs_m_n_c, 1e-12, 1.0)
    member_ent = -np.sum(p_clip * np.log(p_clip), axis=-1)
    aleatoric = np.mean(member_ent, axis=0)
    epistemic_mi = np.maximum(0.0, total_ent - aleatoric)
    return {
        "mean_probs": mean_p,
        "total_entropy": total_ent,
        "aleatoric": aleatoric,
        "epistemic_mi": epistemic_mi,
    }


def compute_ood_auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Exact ROC AUROC and FPR@95% TPR (higher score = more OOD)."""
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(id_s)), np.ones(len(ood_s))])
    s = np.concatenate([id_s, ood_s])
    order = np.argsort(-s)
    y_sorted = y[order]
    n_pos = max(1, int(np.sum(y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    tps = np.cumsum(y_sorted == 1) / n_pos
    fps = np.cumsum(y_sorted == 0) / n_neg
    tps = np.concatenate([[0.0], tps, [1.0]])
    fps = np.concatenate([[0.0], fps, [1.0]])
    auroc = float(np.trapezoid(tps, fps) if hasattr(np, "trapezoid") else np.trapz(tps, fps))
    idx95 = int(np.searchsorted(tps, 0.95, side="left"))
    fpr95 = float(fps[min(idx95, len(fps) - 1)])
    return {"auroc": round(auroc, 4), "fpr_at_95_tpr": round(fpr95, 4)}


def compute_split_conformal(
    cal_probs: np.ndarray,
    cal_labels: np.ndarray,
    eval_probs: np.ndarray,
    eval_labels: np.ndarray,
    *,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Split conformal sets. Marginal validity assumes exchangeable scores."""
    if not 0 < alpha < 1 or not len(cal_labels) or not len(eval_labels):
        raise ValueError("Require nonempty calibration/evaluation data and 0 < alpha < 1")
    n_cal = len(cal_labels)
    cal_scores = 1.0 - cal_probs[np.arange(n_cal), cal_labels]
    rank = math.ceil((n_cal + 1) * (1.0 - alpha))
    q_hat = 1.0 if rank > n_cal else float(np.partition(cal_scores, rank - 1)[rank - 1])

    eval_scores_all = 1.0 - eval_probs
    pred_sets = eval_scores_all <= q_hat
    # Guarantee non-empty fallback to argmax if needed
    empty = ~np.any(pred_sets, axis=1)
    if np.any(empty):
        pred_sets[empty, np.argmax(eval_probs[empty], axis=1)] = True
    covered = pred_sets[np.arange(len(eval_labels)), eval_labels]
    return {
        "alpha": float(alpha),
        "target_coverage": round(1.0 - alpha, 4),
        "q_hat": round(q_hat, 4),
        "empirical_coverage": round(float(np.mean(covered)), 4),
        "avg_set_size": round(float(np.mean(np.sum(pred_sets, axis=1))), 3),
        "singleton_rate": round(float(np.mean(np.sum(pred_sets, axis=1) == 1)), 4),
    }


def evaluate_ensemble_predictions(
    *,
    cal_logits_m: np.ndarray,
    cal_labels: np.ndarray,
    test_id_logits_m: np.ndarray,
    test_id_labels: np.ndarray,
    test_id_domains: list[str],
    ood_logits_m: np.ndarray,
    temperature_count: int | None = None,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Complete post-training statistical evaluation (Single vs Temp-Scaled vs 5-Member Ensemble)."""
    # Production passes the image-group boundary. Array-only callers supply
    # independent rows in temperature-then-conformal order.
    cut = len(cal_labels) // 2 if temperature_count is None else temperature_count
    if not 0 < cut < len(cal_labels):
        raise ValueError("Temperature and conformal sets must both be nonempty")
    temp_z, temp_y = cal_logits_m[:, :cut], cal_labels[:cut]
    cal_logits_m, cal_labels = cal_logits_m[:, cut:], cal_labels[cut:]
    t_single = fit_ensemble_mixture_temperature(temp_z[:1], temp_y)
    t_ens = fit_ensemble_mixture_temperature(temp_z, temp_y)

    def _metrics_for_mask(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"count": 0}
        y = test_id_labels[mask]
        z_m = test_id_logits_m[:, mask, :]
        p_raw = _softmax_np(z_m[0], temp=1.0)
        p_ts = _softmax_np(z_m[0], temp=t_single)
        p_ens_m = _softmax_np(z_m, temp=t_ens)
        dec = decompose_ensemble_uncertainty(p_ens_m)
        p_ens = dec["mean_probs"]
        return {
            "count": int(len(y)),
            "single_raw": {
                "accuracy": round(float(np.mean(np.argmax(p_raw, axis=1) == y)), 4),
                "ece": round(compute_ece(p_raw, y), 4),
                "nll": round(compute_nll(p_raw, y), 4),
            },
            "single_temp_scaled": {
                "accuracy": round(float(np.mean(np.argmax(p_ts, axis=1) == y)), 4),
                "ece": round(compute_ece(p_ts, y), 4),
                "nll": round(compute_nll(p_ts, y), 4),
            },
            "deep_ensemble_temp_scaled": {
                "accuracy": round(float(np.mean(np.argmax(p_ens, axis=1) == y)), 4),
                "ece": round(compute_ece(p_ens, y), 4),
                "nll": round(compute_nll(p_ens, y), 4),
                "mean_total_entropy": round(float(np.mean(dec["total_entropy"])), 4),
                "mean_aleatoric": round(float(np.mean(dec["aleatoric"])), 4),
                "mean_epistemic_mi": round(float(np.mean(dec["epistemic_mi"])), 4),
            },
        }

    dom_arr = np.asarray(test_id_domains)
    all_mask = np.ones(len(test_id_labels), dtype=bool)
    clear_mask = dom_arr == "clear_daytime"
    adverse_mask = dom_arr == "adverse_weather_night"
    if not np.any(clear_mask) or not np.any(adverse_mask):
        raise ValueError("Both clear and adverse evaluation samples are required for domain comparisons")

    # OOD detection (Clear Daytime ID vs Unseen OOD Classes)
    id_z_m = test_id_logits_m[:, clear_mask, :]
    id_p_single = _softmax_np(id_z_m[0], temp=1.0)
    ood_p_single = _softmax_np(ood_logits_m[0], temp=1.0)
    id_energy_single = -np.log(np.sum(np.exp(id_z_m[0] - np.max(id_z_m[0], axis=-1, keepdims=True)), axis=-1)) - np.max(id_z_m[0], axis=-1)
    ood_energy_single = -np.log(np.sum(np.exp(ood_logits_m[0] - np.max(ood_logits_m[0], axis=-1, keepdims=True)), axis=-1)) - np.max(ood_logits_m[0], axis=-1)

    id_dec = decompose_ensemble_uncertainty(_softmax_np(id_z_m, temp=t_ens))
    ood_dec = decompose_ensemble_uncertainty(_softmax_np(ood_logits_m, temp=t_ens))

    ood_metrics = {
        "ood_count": int(ood_logits_m.shape[1]),
        "ood_mean_total_entropy": round(float(np.mean(ood_dec["total_entropy"])), 4),
        "ood_mean_aleatoric": round(float(np.mean(ood_dec["aleatoric"])), 4),
        "ood_mean_epistemic_mi": round(float(np.mean(ood_dec["epistemic_mi"])), 4),
        "single_msp": compute_ood_auroc_and_fpr95(1.0 - np.max(id_p_single, axis=1), 1.0 - np.max(ood_p_single, axis=1)),
        "single_energy": compute_ood_auroc_and_fpr95(id_energy_single, ood_energy_single),
        "ensemble_entropy": compute_ood_auroc_and_fpr95(id_dec["total_entropy"], ood_dec["total_entropy"]),
        "ensemble_epistemic_mi": compute_ood_auroc_and_fpr95(id_dec["epistemic_mi"], ood_dec["epistemic_mi"]),
    }

    # Split Conformal calibration on cal split -> evaluated on clear_daytime & adverse_weather_night
    cal_p_ens = np.mean(_softmax_np(cal_logits_m, temp=t_ens), axis=0)
    test_p_ens = np.mean(_softmax_np(test_id_logits_m, temp=t_ens), axis=0)
    conformal = {
        "overall_id": compute_split_conformal(cal_p_ens, cal_labels, test_p_ens, test_id_labels, alpha=alpha),
        "clear_daytime": compute_split_conformal(
            cal_p_ens, cal_labels, test_p_ens[clear_mask], test_id_labels[clear_mask], alpha=alpha
        ),
        "adverse_weather_night": compute_split_conformal(
            cal_p_ens, cal_labels, test_p_ens[adverse_mask], test_id_labels[adverse_mask], alpha=alpha
        ),
    }

    overall_m = _metrics_for_mask(all_mask)
    clear_m = _metrics_for_mask(clear_mask)
    adverse_m = _metrics_for_mask(adverse_mask)

    raw_ece = overall_m["single_raw"]["ece"]
    ens_ece = overall_m["deep_ensemble_temp_scaled"]["ece"]
    ece_red = round(100.0 * (raw_ece - ens_ece) / max(raw_ece, 1e-6), 1)
    adv_raw_ece = adverse_m["single_raw"]["ece"]
    adv_ens_ece = adverse_m["deep_ensemble_temp_scaled"]["ece"]
    adv_ece_red = round(100.0 * (adv_raw_ece - adv_ens_ece) / max(adv_raw_ece, 1e-6), 1)

    return {
        "temperatures": {"single": round(t_single, 4), "ensemble": round(t_ens, 4)},
        "domains": {
            "overall_id": overall_m,
            "clear_daytime": clear_m,
            "adverse_weather_night": adverse_m,
        },
        "ood_detection": ood_metrics,
        "split_conformal": conformal,
        "summary": {
            "overall_raw_acc": overall_m["single_raw"]["accuracy"],
            "overall_ens_acc": overall_m["deep_ensemble_temp_scaled"]["accuracy"],
            "overall_raw_ece": raw_ece,
            "overall_ens_ece": ens_ece,
            "id_ece_reduction_pct": ece_red,
            "adverse_ece_reduction_pct": adv_ece_red,
            "single_msp_ood_auroc": ood_metrics["single_msp"]["auroc"],
            "ensemble_entropy_ood_auroc": ood_metrics["ensemble_entropy"]["auroc"],
            "ensemble_mi_ood_auroc": ood_metrics["ensemble_epistemic_mi"]["auroc"],
            "best_ood_auroc": max(
                ood_metrics["ensemble_entropy"]["auroc"],
                ood_metrics["ensemble_epistemic_mi"]["auroc"],
            ),
            "conformal_overall_coverage": conformal["overall_id"]["empirical_coverage"],
            "conformal_clear_set_size": conformal["clear_daytime"]["avg_set_size"],
            "conformal_adverse_set_size": conformal["adverse_weather_night"]["avg_set_size"],
        },
    }


# ==================== PYTORCH GPU 5-MEMBER RESNET-SE ENSEMBLE TRAINER ====================

def build_bdd_resnet_se(num_classes: int = 6):
    """Self-contained ResNet-18 + Squeeze-and-Excitation CNN (~11.2M params, zero internet downloads)."""
    import torch
    import torch.nn as nn

    class SEBlock(nn.Module):
        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            mid = max(8, channels // reduction)
            self.fc = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(channels, mid),
                nn.GELU(),
                nn.Linear(mid, channels),
                nn.Sigmoid(),
            )

        def forward(self, x):
            w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
            return x * w

    class ResSEBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.act = nn.GELU()
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.se = SEBlock(out_ch)
            self.skip = (
                nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
                if (stride != 1 or in_ch != out_ch)
                else nn.Identity()
            )

        def forward(self, x):
            out = self.act(self.bn1(self.conv1(x)))
            out = self.se(self.bn2(self.conv2(out)))
            return self.act(out + self.skip(x))

    class BDDResNetSE(nn.Module):
        def __init__(self, n_cls: int) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
            )
            self.layer1 = nn.Sequential(ResSEBlock(64, 64, 1), ResSEBlock(64, 64, 1))
            self.layer2 = nn.Sequential(ResSEBlock(64, 128, 2), ResSEBlock(128, 128, 1))
            self.layer3 = nn.Sequential(ResSEBlock(128, 256, 2), ResSEBlock(256, 256, 1))
            self.layer4 = nn.Sequential(ResSEBlock(256, 512, 2), ResSEBlock(512, 512, 1))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(nn.Dropout(0.20), nn.Linear(512, n_cls))

        def forward(self, x):
            x = self.stem(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.pool(x).flatten(1)
            return self.head(x)

    return BDDResNetSE(num_classes)


class MemmapCropDataset:
    """Top-level picklable memmap dataset sharing OS page cache across DataLoader workers."""

    def __init__(
        self,
        npy_path: Path,
        start_idx: int,
        end_idx: int,
        labels: np.ndarray | None,
        crop_size: int,
        augment: bool,
    ) -> None:
        self.npy_path = str(npy_path)
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx)
        self.labels = labels
        self.crop_size = int(crop_size)
        self.augment = bool(augment)
        self._mmap: np.ndarray | None = None

    def __len__(self) -> int:
        return max(0, self.end_idx - self.start_idx)

    def __getstate__(self) -> dict[str, Any]:
        st = self.__dict__.copy()
        st["_mmap"] = None
        return st

    def __getitem__(self, i: int):
        import torch

        if self._mmap is None:
            self._mmap = np.load(self.npy_path, mmap_mode="r")
        raw = np.array(self._mmap[self.start_idx + i], dtype=np.uint8, copy=True)
        img = torch.from_numpy(raw).permute(2, 0, 1).float().div_(255.0)
        if self.augment:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])
            gain = 0.80 + 0.40 * torch.rand(1).item()
            bias = -0.08 + 0.16 * torch.rand(1).item()
            img = torch.clamp(img * gain + bias, 0.0, 1.0)
            if torch.rand(1).item() < 0.65:
                pad = 6
                padded = torch.nn.functional.pad(img.unsqueeze(0), (pad, pad, pad, pad), mode="reflect").squeeze(0)
                oy = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                ox = int(torch.randint(0, 2 * pad + 1, (1,)).item())
                img = padded[:, oy : oy + self.crop_size, ox : ox + self.crop_size]
        mean_rgb = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
        std_rgb = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)
        img = (img - mean_rgb) / std_rgb
        y = int(self.labels[i]) if self.labels is not None else -1
        return img, y


def partition_validation(records, seed=31):
    """Assign entire images to selection, temperature, conformal and evaluation."""
    groups = {}
    for record in records:
        groups.setdefault(record["stem"].casefold(), []).append(record)
    if len(groups) < 4:
        raise ValueError("Need at least four distinct validation images")
    names = sorted(groups)
    np.random.default_rng(seed).shuffle(names)
    return tuple([r for name in names[i::4] for r in groups[name]] for i in range(4))


def run_bdd_ood_ensemble_training(
    *,
    bdd_root: Path,
    split_policy: Path,
    output_dir: Path,
    device: str = "cuda:0",
    num_members: int = 5,
    epochs: int = 25,
    batch_size: int = 256,
    crop_size: int = 96,
    max_per_id_class: int = 16000,
    max_val_per_id_class: int = 3500,
    max_ood_crops: int = 5000,
    workers: int = 8,
    lr: float = 1.2e-3,
) -> dict[str, Any]:
    """Train 5-Member ResNet-SE Deep Ensemble on real BDD100K crops with full auto-resume."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "crop_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    guard_run(output_dir, [bdd_root.resolve(), num_members, epochs, batch_size, crop_size,
                           max_per_id_class, max_val_per_id_class, max_ood_crops, lr],
              [Path(__file__), split_policy, det_annotation(bdd_root, "train"), det_annotation(bdd_root, "val")],
              artifacts=("member_*", "crop_cache/*.json", "*.onnx"))
    # Reindex before resuming: availability of source images can change.
    train_idx = index_bdd_crops_leak_free(
        bdd_root=bdd_root, split_policy=split_policy, split="train",
        max_per_id_class=max_per_id_class, max_ood_crops=0, seed=19,
    )
    val_idx = index_bdd_crops_leak_free(
        bdd_root=bdd_root, split_policy=split_policy, split="val",
        max_per_id_class=max_val_per_id_class, max_ood_crops=max_ood_crops, seed=31,
    )
    selection, temperature, conformal, evaluation = partition_validation(val_idx["id_records"])
    val_idx["id_records"] = selection + temperature + conformal + evaluation
    held = {r["stem"].casefold() for r in selection + temperature + conformal}
    val_idx["ood_records"] = [r for r in val_idx["ood_records"] if r["stem"].casefold() not in held]
    if not val_idx["ood_records"]:
        raise ValueError("No independent OOD evaluation images")
    all_records = train_idx["id_records"] + val_idx["id_records"] + val_idx["ood_records"]
    guard_run(cache_dir, [all_records, source_stats(r["image"] for r in all_records)], [],
              artifacts=("*.npy",))
    write_json(cache_dir / "train_index.json", train_idx)
    write_json(cache_dir / "val_index.json", val_idx)

    train_npy = cache_dir / "train_id_u8.npy"
    val_id_npy = cache_dir / "val_id_u8.npy"
    val_ood_npy = cache_dir / "val_ood_u8.npy"

    materialize_crop_cache(train_idx["id_records"], cache_npy_path=train_npy, crop_size=crop_size, num_workers=workers)
    y_train = np.asarray([r["label"] for r in train_idx["id_records"]], dtype=np.int64)

    materialize_crop_cache(val_idx["id_records"], cache_npy_path=val_id_npy, crop_size=crop_size, num_workers=workers)
    y_val_id = np.asarray([r["label"] for r in val_idx["id_records"]], dtype=np.int64)
    dom_val_id = [r["domain"] for r in val_idx["id_records"]]

    materialize_crop_cache(val_idx["ood_records"], cache_npy_path=val_ood_npy, crop_size=crop_size, num_workers=workers)
    n_ood = len(val_idx["ood_records"])

    # Contiguous slices preserve image-level separation in the memory map.
    n_val = len(y_val_id)
    n_select = len(selection)
    n_cal = n_select + len(temperature) + len(conformal)
    select_y = y_val_id[:n_select]
    cal_y = y_val_id[n_select:n_cal]
    test_y = y_val_id[n_cal:]
    test_dom = dom_val_id[n_cal:]

    dev = torch.device(device)
    use_amp = dev.type == "cuda"
    member_seeds = [19, 31, 47, 61, 73, 89, 101][:num_members]
    dl_workers = min(4, max(0, workers))

    select_loader = DataLoader(MemmapCropDataset(val_id_npy, 0, n_select, select_y, crop_size, False), batch_size=batch_size * 2, shuffle=False, num_workers=dl_workers, pin_memory=use_amp)
    cal_loader = DataLoader(MemmapCropDataset(val_id_npy, n_select, n_cal, cal_y, crop_size, False), batch_size=batch_size * 2, shuffle=False, num_workers=dl_workers, pin_memory=use_amp)
    test_loader = DataLoader(MemmapCropDataset(val_id_npy, n_cal, n_val, test_y, crop_size, False), batch_size=batch_size * 2, shuffle=False, num_workers=dl_workers, pin_memory=use_amp)
    ood_loader = DataLoader(MemmapCropDataset(val_ood_npy, 0, n_ood, None, crop_size, False), batch_size=batch_size * 2, shuffle=False, num_workers=dl_workers, pin_memory=use_amp)

    def _infer_logits(model, loader) -> np.ndarray:
        model.eval()
        chunks = []
        with torch.no_grad():
            for xb, _ in loader:
                xb = xb.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                    out = model(xb)
                chunks.append(out.float().cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(ID_CLASSES)), dtype=np.float32)

    member_histories: list[dict[str, Any]] = []
    cal_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []
    ood_logits_list: list[np.ndarray] = []

    for m_idx, m_seed in enumerate(member_seeds):
        ckpt_dir = output_dir / f"member_{m_idx}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_pt = ckpt_dir / "best.pt"
        last_pt = ckpt_dir / "last.pt"
        done_json = ckpt_dir / "member_done.json"

        torch.manual_seed(m_seed)
        np.random.seed(m_seed)
        if use_amp:
            torch.cuda.manual_seed_all(m_seed)

        model = build_bdd_resnet_se(num_classes=len(ID_CLASSES)).to(dev)

        if done_json.is_file() and best_pt.is_file():
            _log(f"Member {m_idx}/{num_members - 1} already completed; loading {best_pt.name}")
            state = torch.load(best_pt, map_location=dev, weights_only=False)
            model.load_state_dict(state["model"])
            member_histories.append(json.loads(done_json.read_text(encoding="utf-8")))
        else:
            # Class-inverse weights for clean balance on real BDD100K
            counts = np.bincount(y_train, minlength=len(ID_CLASSES)).astype(np.float64)
            cls_w = np.sum(counts) / np.maximum(counts * len(ID_CLASSES), 1.0)
            cls_w = np.clip(cls_w, 0.5, 2.5)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, dtype=torch.float32, device=dev), label_smoothing=0.04)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            start_ep = 0
            best_acc = -1.0
            ep_log: list[dict[str, float]] = []
            if last_pt.is_file():
                try:
                    resume_obj = torch.load(last_pt, map_location=dev, weights_only=False)
                    model.load_state_dict(resume_obj["model"])
                    optimizer.load_state_dict(resume_obj["optimizer"])
                    scheduler.load_state_dict(resume_obj["scheduler"])
                    start_ep = int(resume_obj["epoch"]) + 1
                    best_acc = float(resume_obj.get("best_acc", -1.0))
                    ep_log = list(resume_obj.get("history", []))
                    _log(f"Resuming member {m_idx} from epoch {start_ep}/{epochs} (best_acc={best_acc:.4f})")
                except Exception as exc:
                    _log(f"Member {m_idx} resume failed ({exc}); restarting cleanly from epoch 0")

            train_loader = DataLoader(
                MemmapCropDataset(train_npy, 0, len(y_train), y_train, crop_size, True),
                batch_size=batch_size,
                shuffle=True,
                num_workers=dl_workers,
                pin_memory=use_amp,
                drop_last=(len(y_train) > batch_size),
            )

            for ep in range(start_ep, epochs):
                model.train()
                loss_sum = 0.0
                n_batches = 0
                ep_t0 = time.perf_counter()
                for xb, yb in train_loader:
                    xb = xb.to(dev, non_blocking=True)
                    yb = yb.to(dev, non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    loss_sum += float(loss.item())
                    n_batches += 1
                scheduler.step()

                cal_z = _infer_logits(model, select_loader)
                val_acc = float(np.mean(np.argmax(cal_z, axis=1) == select_y))
                train_loss = loss_sum / max(1, n_batches)
                ep_log.append({
                    "epoch": ep + 1,
                    "train_loss": round(train_loss, 4),
                    "selection_acc": round(val_acc, 4),
                    "sec": round(time.perf_counter() - ep_t0, 1),
                })
                _log(f"Member {m_idx} Ep {ep + 1:02d}/{epochs} | loss={train_loss:.4f} | selection_acc={val_acc:.4f} | {ep_log[-1]['sec']}s")
                if val_acc > best_acc:
                    best_acc = val_acc
                    torch.save({"model": model.state_dict(), "epoch": ep, "best_acc": best_acc, "seed": m_seed}, best_pt)
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "epoch": ep,
                    "best_acc": best_acc,
                    "history": ep_log,
                }, last_pt)

            if not best_pt.is_file():
                torch.save({"model": model.state_dict(), "epoch": epochs - 1, "best_acc": best_acc, "seed": m_seed}, best_pt)
            state = torch.load(best_pt, map_location=dev, weights_only=False)
            model.load_state_dict(state["model"])
            m_info = {"member": m_idx, "seed": m_seed, "best_selection_acc": round(best_acc, 4), "epochs": epochs, "history": ep_log}
            write_json(done_json, m_info)
            member_histories.append(m_info)

        cal_logits_list.append(_infer_logits(model, cal_loader))
        test_logits_list.append(_infer_logits(model, test_loader))
        ood_logits_list.append(_infer_logits(model, ood_loader))

        # Export member 0 to ONNX FP32 for Stage S6 edge runtime benchmarking
        if m_idx == 0:
            onnx_path = output_dir / "bdd_resnet_se_member0.onnx"
            if not onnx_path.is_file():
                try:
                    model.eval()
                    dummy = torch.randn(1, 3, crop_size, crop_size, device=dev)
                    ex_kw = dict(
                        input_names=["crop_rgb"], output_names=["logits"],
                        dynamic_axes={"crop_rgb": {0: "batch"}, "logits": {0: "batch"}},
                        opset_version=17,
                    )
                    try:
                        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **ex_kw)
                    except TypeError:
                        torch.onnx.export(model, dummy, str(onnx_path), **ex_kw)
                    _log(f"Exported ONNX artifact -> {onnx_path.name}")
                except Exception as exc:
                    _log(f"ONNX export skipped cleanly ({exc})")

    cal_logits_m = np.stack(cal_logits_list, axis=0).astype(np.float64)
    test_logits_m = np.stack(test_logits_list, axis=0).astype(np.float64)
    ood_logits_m = np.stack(ood_logits_list, axis=0).astype(np.float64)

    eval_out = evaluate_ensemble_predictions(
        cal_logits_m=cal_logits_m,
        cal_labels=cal_y,
        temperature_count=len(temperature),
        test_id_logits_m=test_logits_m,
        test_id_labels=test_y,
        test_id_domains=test_dom,
        ood_logits_m=ood_logits_m,
        alpha=0.10,
    )

    result = {
        "protocol": "drivesense-v4-real-bdd100k-deep-ensemble-ood-v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "num_members": int(num_members),
        "epochs_per_member": int(epochs),
        "crop_size": int(crop_size),
        "id_classes": list(ID_CLASSES),
        "ood_classes": list(OOD_CLASSES),
        "dataset_counts": {
            "train_id_crops": int(len(y_train)),
            "selection_crops": len(selection),
            "temperature_crops": len(temperature),
            "conformal_crops": len(conformal),
            "val_cal_id_crops": int(len(cal_y)),
            "val_test_id_crops": int(len(test_y)),
            "val_unseen_ood_crops": int(n_ood),
            "train_class_counts": train_idx["id_class_counts"],
            "final_stems_excluded_train": train_idx["final_stems_excluded"],
            "final_stems_excluded_val": val_idx["final_stems_excluded"],
        },
        "members": member_histories,
        **eval_out,
        "runtime_s": round(time.perf_counter() - t_start, 2),
    }
    write_json(output_dir / "ensemble_ood_summary.json", result)
    _log(f"DONE BDD100K Deep Ensemble OOD & Conformal: {json.dumps(result['summary'])}")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bdd-root", type=Path, required=True)
    p.add_argument("--split-policy", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--members", type=int, default=5)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--crop-size", type=int, default=96)
    p.add_argument("--max-per-id-class", type=int, default=16000)
    p.add_argument("--max-val-per-id-class", type=int, default=3500)
    p.add_argument("--max-ood-crops", type=int, default=5000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.2e-3)
    args = p.parse_args(argv)
    run_bdd_ood_ensemble_training(
        bdd_root=args.bdd_root,
        split_policy=args.split_policy,
        output_dir=args.output_dir,
        device=args.device,
        num_members=args.members,
        epochs=args.epochs,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        max_per_id_class=args.max_per_id_class,
        max_val_per_id_class=args.max_val_per_id_class,
        max_ood_crops=args.max_ood_crops,
        workers=args.workers,
        lr=args.lr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
