"""Association calibration diagnostics and isolated post-hoc temperature/affine fitting CLI."""

from argparse import ArgumentParser
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ..datasets.common import digest_file, write_json
from ..tracking.association import assign
from .calibration import (
    CALIBRATION_MODES,
    CalibrationSpec,
    fit_affine_calibration,
    fit_temperature_scaling,
    resolve_calibration_spec,
    safe_sigmoid,
)


CALIBRATION_DIAG_PROTOCOL = "drivesense-v2_1-calibration-diagnostics-v1"
DIAGNOSTIC_ONLY_GT_ISOLATED = True


def _ece(probs: np.ndarray, labels: np.ndarray, *, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    groups = np.minimum((probs * bins).astype(int), bins - 1)
    total = len(labels)
    ece = 0.0
    rows = []
    for idx in range(bins):
        mask = groups == idx
        count = int(np.count_nonzero(mask))
        if not count:
            continue
        mean_p = float(probs[mask].mean())
        obs = float(labels[mask].mean())
        ece += abs(mean_p - obs) * (count / total)
        rows.append({
            "lower": idx / bins, "upper": (idx + 1) / bins, "count": count,
            "mean_probability": mean_p, "observed_positive_rate": obs,
        })
    return float(ece), rows


def _pr_auc(labels: np.ndarray, probs: np.ndarray) -> float | None:
    pos = int(np.count_nonzero(labels == 1))
    if pos == 0 or pos == len(labels):
        return None
    order = np.argsort(-probs, kind="stable")
    sorted_p = probs[order]
    boundaries = np.flatnonzero(np.r_[sorted_p[1:] != sorted_p[:-1], True])
    tp = np.cumsum(labels[order])[boundaries]
    recall = tp / pos
    precision = tp / (boundaries + 1)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _dist(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"count": 0, "mean": None, "std": None, "p10": None, "p50": None, "p90": None}
    return {
        "count": int(len(values)), "mean": float(values.mean()), "std": float(values.std()),
        "p10": float(np.percentile(values, 10)), "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
    }


def _hungarian_stats(probs: np.ndarray, labels: np.ndarray, group_keys, *, max_cost: float) -> dict[str, Any]:
    if group_keys is None or len(group_keys) == 0:
        return {"available": False}
    keys = np.asarray(group_keys)
    if keys.ndim != 2 or keys.shape[0] != len(probs) or keys.shape[1] < 3:
        raise ValueError("group_keys must have shape (N, >=3) ending with (..., track_id, det_idx)")
    by_frame: dict[tuple[int, ...], list[int]] = {}
    for idx, row in enumerate(keys):
        by_frame.setdefault(tuple(int(v) for v in row[:-2]), []).append(idx)

    acc_t = acc_f = rej_t = rej_f = new_tracks = 0
    reasons = {"above_max_cost": 0, "lost_hungarian_competition": 0}
    for indices in by_frame.values():
        tracks = sorted({int(keys[i, -2]) for i in indices})
        dets = sorted({int(keys[i, -1]) for i in indices})
        t_pos = {t: r for r, t in enumerate(tracks)}
        d_pos = {d: c for c, d in enumerate(dets)}
        costs = np.full((len(tracks), len(dets)), np.inf, dtype=np.float64)
        pair_idx = {}
        for i in indices:
            r, c = t_pos[int(keys[i, -2])], d_pos[int(keys[i, -1])]
            costs[r, c] = 1.0 - float(probs[i])
            pair_idx[(r, c)] = i
        matched = set(assign(costs, max_cost))
        new_tracks += len(dets) - len({c for _, c in matched})
        for (r, c), i in pair_idx.items():
            is_pos = bool(labels[i] > 0.5)
            if (r, c) in matched:
                acc_t += int(is_pos)
                acc_f += int(not is_pos)
            else:
                rej_t += int(is_pos)
                rej_f += int(not is_pos)
                reasons["above_max_cost" if costs[r, c] > max_cost else "lost_hungarian_competition"] += 1
    tot_pos, tot_neg = acc_t + rej_t, acc_f + rej_f
    return {
        "available": True, "frames": len(by_frame),
        "accepted_true_matches": acc_t, "accepted_false_matches": acc_f,
        "rejected_true_matches": rej_t, "rejected_false_matches": rej_f,
        "true_match_acceptance_rate": float(acc_t / tot_pos) if tot_pos else None,
        "false_match_acceptance_rate": float(acc_f / tot_neg) if tot_neg else None,
        "new_tracks_spawned": new_tracks, "rejection_reasons": reasons,
    }


def diagnose_association_calibration(logits, labels, spec: CalibrationSpec, *, max_cost: float = 0.65, group_keys=None) -> dict[str, Any]:
    if not isfinite(max_cost) or not 0.0 <= max_cost <= 1.0:
        raise ValueError("max_cost must be finite in [0, 1]")
    raw_z = np.asarray(logits, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(raw_z) < 1 or raw_z.shape != y.shape or not np.isfinite(raw_z).all() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("Diagnostic logits must be finite and labels must be binary {0, 1}")
    cal_z = spec.transform_logits(raw_z)
    raw_p = safe_sigmoid(raw_z).astype(np.float64)
    cal_p = spec.transform_probabilities_from_logits(raw_z).astype(np.float64)
    thr = 1.0 - max_cost

    def _metrics(z_arr: np.ndarray, p_arr: np.ndarray) -> dict[str, Any]:
        cp = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
        nll = float(-np.mean(y * np.log(cp) + (1.0 - y) * np.log(1.0 - cp)))
        brier = float(np.mean((p_arr - y) ** 2))
        ece, bins = _ece(p_arr, y)
        pred = p_arr >= thr
        pm, nm = y > 0.5, y <= 0.5
        tp, fp = int(np.count_nonzero(pred & pm)), int(np.count_nonzero(pred & nm))
        fn, tn = int(np.count_nonzero((~pred) & pm)), int(np.count_nonzero((~pred) & nm))
        pc, nc = int(np.count_nonzero(pm)), int(np.count_nonzero(nm))
        return {
            "brier": brier, "ece": ece, "nll": nll, "pr_auc": _pr_auc(y, p_arr),
            "threshold_probability": float(thr), "max_cost": float(max_cost),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_at_threshold": float(tp / (tp + fp)) if (tp + fp) else None,
            "recall_at_threshold": float(tp / pc) if pc else None,
            "true_match_accept_rate": float(tp / pc) if pc else None,
            "false_match_accept_rate": float(fp / nc) if nc else None,
            "logit_distribution": {"positive": _dist(z_arr[pm]), "negative": _dist(z_arr[nm])},
            "probability_distribution": {"positive": _dist(p_arr[pm]), "negative": _dist(p_arr[nm])},
            "ece_bins": bins,
            "hungarian_competition": _hungarian_stats(p_arr, y, group_keys, max_cost=max_cost),
        }

    return {
        "protocol": CALIBRATION_DIAG_PROTOCOL,
        "DIAGNOSTIC_ONLY_GT_ISOLATED": DIAGNOSTIC_ONLY_GT_ISOLATED,
        "samples": int(len(y)),
        "positives": int(np.count_nonzero(y > 0.5)),
        "negatives": int(np.count_nonzero(y <= 0.5)),
        "calibration": spec.to_dict(),
        "raw": _metrics(raw_z, raw_p),
        "calibrated": _metrics(cal_z, cal_p),
    }


def fit_and_evaluate_posthoc(
    *, fit_logits, fit_labels, eval_logits, eval_labels, fit_sequences: list[str], eval_sequences: list[str],
    fit_role: str, mode: str, checkpoint_sha256: str, sidecar_output: Path, report_output: Path | None = None,
    max_cost: float = 0.65, eval_group_keys=None, training_objective: str | None = None,
    has_auxiliary_losses: bool = False, training_data_sha256: str | None = None,
) -> tuple[CalibrationSpec, dict[str, Any]]:
    if mode not in ("temperature_scaling", "affine_logit_calibration"):
        raise ValueError(f"Unsupported post-hoc calibration mode: {mode!r}")
    if fit_role not in ("development", "calibration"):
        raise ValueError(f"Illegal fit_role {fit_role!r}; final split is strictly forbidden")
    if not fit_sequences or not eval_sequences:
        raise ValueError("Explicit fit_sequences and eval_sequences are required to verify zero leakage")
    if set(fit_sequences) & set(eval_sequences):
        raise ValueError("Calibration fit and evaluation sequences overlap")
    fitter = fit_temperature_scaling if mode == "temperature_scaling" else fit_affine_calibration
    spec = fitter(
        fit_logits, fit_labels, role=fit_role, checkpoint_sha256=checkpoint_sha256,
        training_objective=training_objective, has_auxiliary_losses=has_auxiliary_losses,
        training_data_sha256=training_data_sha256,
    )
    write_json(Path(sidecar_output), spec.to_dict())
    report = diagnose_association_calibration(eval_logits, eval_labels, spec, max_cost=max_cost, group_keys=eval_group_keys)
    report["split_isolation"] = {
        "fit_role": fit_role, "fit_sequences": sorted(set(fit_sequences)),
        "eval_sequences": sorted(set(eval_sequences)), "disjoint_verified": True,
        "sidecar_path": str(Path(sidecar_output).resolve()),
    }
    if report_output is not None:
        write_json(Path(report_output), report)
    return spec, report


def _load_logits_npz(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        if "logits" not in archive or "labels" not in archive:
            raise ValueError(f"Expected 'logits' and 'labels' arrays in {path}")
        logits = np.asarray(archive["logits"], dtype=np.float64)
        labels = np.asarray(archive["labels"], dtype=np.float64)
        group_keys = np.asarray(archive["group_keys"]) if "group_keys" in archive else None
        meta = json.loads(archive["metadata"].item()) if "metadata" in archive else {}
    return logits, labels, group_keys, meta


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    diag = sub.add_parser("diagnose", help="Diagnose raw vs calibrated association logits on an offline NPZ")
    diag.add_argument("--logits-npz", type=Path, required=True)
    diag.add_argument("--mode", choices=CALIBRATION_MODES, required=True)
    diag.add_argument("--checkpoint", type=Path)
    diag.add_argument("--sidecar", type=Path)
    diag.add_argument("--max-cost", type=float, default=0.65)
    diag.add_argument("--output", type=Path, required=True)

    fit = sub.add_parser("fit-posthoc", help="Fit temperature or affine calibration on a disjoint non-final split")
    fit.add_argument("--fit-npz", type=Path, required=True)
    fit.add_argument("--eval-npz", type=Path, required=True)
    fit.add_argument("--fit-role", choices=("development", "calibration"), required=True)
    fit.add_argument("--mode", choices=("temperature_scaling", "affine_logit_calibration"), required=True)
    fit.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument("--sidecar-output", type=Path, required=True)
    fit.add_argument("--report-output", type=Path, required=True)
    fit.add_argument("--max-cost", type=float, default=0.65)
    fit.add_argument("--training-objective", type=str, default=None)
    fit.add_argument("--has-auxiliary-losses", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "diagnose":
        logits, labels, group_keys, meta = _load_logits_npz(args.logits_npz)
        spec = resolve_calibration_spec(
            mode=args.mode, checkpoint_path=args.checkpoint,
            checkpoint_state=meta if isinstance(meta, dict) else {}, sidecar_path=args.sidecar,
        )
        report = diagnose_association_calibration(logits, labels, spec, max_cost=args.max_cost, group_keys=group_keys)
        write_json(args.output, report)
        print(json.dumps({"mode": spec.mode, "raw_ece": report["raw"]["ece"],
                          "calibrated_ece": report["calibrated"]["ece"], "output": str(args.output)}))
    else:
        fit_z, fit_y, _, fit_meta = _load_logits_npz(args.fit_npz)
        eval_z, eval_y, eval_keys, eval_meta = _load_logits_npz(args.eval_npz)
        spec, report = fit_and_evaluate_posthoc(
            fit_logits=fit_z, fit_labels=fit_y, eval_logits=eval_z, eval_labels=eval_y,
            fit_sequences=list(fit_meta.get("sequences") or ()),
            eval_sequences=list(eval_meta.get("sequences") or ()),
            fit_role=args.fit_role, mode=args.mode,
            checkpoint_sha256=digest_file(args.checkpoint)["sha256"],
            sidecar_output=args.sidecar_output, report_output=args.report_output,
            max_cost=args.max_cost, eval_group_keys=eval_keys,
            training_objective=args.training_objective, has_auxiliary_losses=bool(args.has_auxiliary_losses),
        )
        print(json.dumps({"mode": spec.mode, "sidecar_output": str(args.sidecar_output),
                          "report_output": str(args.report_output), "calibrated_ece": report["calibrated"]["ece"]}))


if __name__ == "__main__":
    main()
