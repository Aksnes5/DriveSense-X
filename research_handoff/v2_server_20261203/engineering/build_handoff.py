#!/usr/bin/env python3
"""Build the research handoff tree from recorded server artifacts.

Only whitelisted, license-safe, size-bounded files are copied into the git
repository. Large or restricted assets stay on the server and are listed in
LARGE_ASSET_MANIFEST.json with size, digest (where cheap) and retrieval notes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
REPO = BASE / "repo"
DST = REPO / "research_handoff/v2_server_20261203"
EFFECTIVE_SHA = "454f8a4bbf1275e0fa6af3874a6c264409747136"
FROZEN_SHA = "2aba0df75d2bc15535af84fb92337dca9423fd35"
# (sha, UTC commit time)
COMMITS = [
    (FROZEN_SHA, datetime(2026, 12, 2, 14, 55, 40, tzinfo=timezone.utc)),
    ("9cfdaf722d9cf11f52241c5627a4f8ffd4881b44", datetime(2026, 12, 2, 21, 16, 29, tzinfo=timezone.utc)),
    (EFFECTIVE_SHA, datetime(2026, 12, 3, 0, 40, 42, tzinfo=timezone.utc)),
]


def sha_at(ts):
    if not ts:
        return None
    try:
        when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return EFFECTIVE_SHA
    chosen = FROZEN_SHA
    for sha, at in COMMITS:
        if when >= at:
            chosen = sha
    return chosen


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def copy(src: str, rel: str):
    s = BASE / src
    if not s.exists():
        return None
    d = DST / rel
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(s, d)
    return d


def load(p, default=None):
    try:
        return json.loads((BASE / p).read_text())
    except (OSError, json.JSONDecodeError):
        return default


COPIES = [
    # reports
    ("artifacts/final_delivery/DRIVESENSE_X_V2_FINAL_RESEARCH_REPORT.md", "reports/DRIVESENSE_X_V2_FINAL_RESEARCH_REPORT.md"),
    ("artifacts/final_delivery/DRIVESENSE_X_V2_EXECUTIVE_SUMMARY.md", "reports/DRIVESENSE_X_V2_EXECUTIVE_SUMMARY.md"),
    ("artifacts/final_delivery/ROAD_SERVICE_CASEBOOK.md", "reports/ROAD_SERVICE_CASEBOOK.md"),
    ("artifacts/final_delivery/README.md", "reports/DELIVERY_README.md"),
    ("artifacts/server_execution/PROGRESS.md", "reports/PROGRESS.md"),
    ("artifacts/server_execution/RESOURCE_ESTIMATE.md", "reports/RESOURCE_ESTIMATE.md"),
    # configurations
    ("repo/configs/mot.local.json", "configurations/mot.local.json"),
    ("repo/configs/mot.trained.local.json", "configurations/mot.trained.local.json"),
    ("repo/configs/mot.trained.selective.local.json", "configurations/mot.trained.selective.local.json"),
    ("repo/configs/mot.trained.crops.local.json", "configurations/mot.trained.crops.local.json"),
    ("repo/configs/demo.baseline.local.json", "configurations/demo.baseline.local.json"),
    ("repo/configs/demo.adaptive.local.json", "configurations/demo.adaptive.local.json"),
    ("data/prepared/sequence-policy.json", "configurations/sequence-policy.json"),
    ("data/prepared/road-video-policy.json", "configurations/road-video-policy.json"),
    ("artifacts/server_execution/manifests/training-subsets.json", "configurations/training-subsets.json"),
    ("artifacts/server_execution/manifests/road-policy-registration.json", "configurations/road-policy-registration.json"),
    # matrices
    ("artifacts/matrices/core.work.assoc-rank.json", "configurations/matrices/core.work.assoc-rank.json"),
    ("artifacts/matrices/core.work.assoc-bce.json", "configurations/matrices/core.work.assoc-bce.json"),
    ("artifacts/matrices/v2.work.assoc-rank.json", "configurations/matrices/v2.work.assoc-rank.json"),
    ("artifacts/matrices/v2.work.assoc-bce.json", "configurations/matrices/v2.work.assoc-bce.json"),
    ("artifacts/matrices/v2.paced.local.json", "configurations/matrices/v2.paced.local.json"),
    ("artifacts/matrices/v2.final.assoc-rank.json", "configurations/matrices/v2.final.assoc-rank.json"),
    ("artifacts/matrices/v2.waitstress.assoc-rank.json", "configurations/matrices/v2.waitstress.assoc-rank.json"),
    ("artifacts/matrices/v2.waitgreedy.assoc-rank.json", "configurations/matrices/v2.waitgreedy.assoc-rank.json"),
    ("artifacts/matrices/v2.seed37.assoc-rank.json", "configurations/matrices/v2.seed37.assoc-rank.json"),
    ("artifacts/matrices/v2.seed73.assoc-rank.json", "configurations/matrices/v2.seed73.assoc-rank.json"),
    ("artifacts/final/seal-plan/plan.json", "configurations/final-seal-plan.json"),
    ("artifacts/final/seal-plan/crops-value.config.json", "configurations/final-crops-value.config.json"),
    ("artifacts/final/seal-plan/paced-v2-200.config.json", "configurations/final-paced-v2-200.config.json"),
    # metrics: dev results + per-case MOT + runtime
    *[(f"artifacts/dev/{d}/results.json", f"metrics/dev/{d}/results.json") for d in (
        "core-quality-rank-r1", "core-quality-bce-r1", "v2-temporal-r1", "v2-motion-r1",
        "v2-crops-r2", "seed37-crops-r1", "seed73-crops-r1", "paced-ref-r1",
        "paced-v2-200-r2", "paced-v2-150-r1", "wait-cached", "wait-stress", "wait-greedy-r2")],
    ("artifacts/refinement/metrics-assoc-bce.json", "metrics/association/metrics-assoc-bce.json"),
    ("artifacts/refinement/metrics-assoc-rank.json", "metrics/association/metrics-assoc-rank.json"),
    ("artifacts/appearance/eval-reid-dev.json", "metrics/appearance/eval-reid-dev.json"),
    ("artifacts/v2/temporal-audit.json", "diagnostics/temporal-audit.json"),
    ("artifacts/v2/motion-audit.json", "diagnostics/motion-audit.json"),
    ("artifacts/v2/value-rollout-audit.json", "diagnostics/value-rollout-audit.json"),
    ("artifacts/v2/raw-cost.json", "diagnostics/raw-cost.json"),
    ("artifacts/v2/cost-profile.json", "diagnostics/cost-profile.json"),
    ("artifacts/server_execution/manifests/speed-bench.json", "diagnostics/speed-bench.json"),
    ("artifacts/v2/wait-factor-plan-does-not-exist", "diagnostics/none"),
    ("artifacts/v2/wait-effect-plan.json", "final_seal/wait-effect-plan.json"),
    ("artifacts/v2/wait-effect-plan.json.registration.json", "final_seal/wait-effect-plan.registration.json"),
    ("artifacts/v2/crop-wait-stress.json", "negative_results/crop-wait-stress.json"),
    ("artifacts/v2/wait-state-stress.json", "negative_results/wait-state-stress.json"),
    ("artifacts/road/road-index.json", "diagnostics/road/road-index.json"),
    ("artifacts/road/road-patches-train.json", "diagnostics/road/road-patches-train.json"),
    ("artifacts/road/road-patches-dev.json", "diagnostics/road/road-patches-dev.json"),
    ("artifacts/road/road-head.json", "diagnostics/road/road-head-selected.json"),
    ("artifacts/road/road-head-e4.json", "diagnostics/road/road-head-e4.json"),
    ("artifacts/road/road-head-e12.json", "diagnostics/road/road-head-e12.json"),
    ("artifacts/road/road-semantic-dev.json", "diagnostics/road/road-semantic-dev.json"),
    ("artifacts/road/road-semantic-dev-e12.json", "diagnostics/road/road-semantic-dev-e12.json"),
    ("artifacts/road/pedestrian-service-curve.json", "diagnostics/road/pedestrian-service-curve.json"),
    ("artifacts/road/paired-road.json", "diagnostics/road/paired-road.json"),
    ("artifacts/road/road-context-dev.json", "diagnostics/road/road-context-dev.json"),
    # final seal
    ("artifacts/final/seal-plan/final-seal.json", "final_seal/final-seal.json"),
    ("artifacts/final/eval/crops-value.mot.json", "final_seal/crops-value.mot.json"),
    ("artifacts/final/eval/paced-v2-200.mot.json", "final_seal/paced-v2-200.mot.json"),
    ("artifacts/final/eval/crops-value.tracks.runtime.json", "final_seal/crops-value.runtime.json"),
    ("artifacts/final/eval/paced-v2-200.tracks.runtime.json", "final_seal/paced-v2-200.runtime.json"),
    ("artifacts/final/eval/crops-value.events.json", "final_seal/crops-value.events.json"),
    ("artifacts/final/eval/paced-v2-200.events.json", "final_seal/paced-v2-200.events.json"),
    # training records
    ("runs/appearance-dinov2-proj/train.jsonl", "training/appearance/train.jsonl"),
    ("artifacts/refinement/association-train.manifest.json", "training/association/train.manifest.json"),
    ("artifacts/refinement/association-dev.manifest.json", "training/association/dev.manifest.json"),
    ("runs/assoc-bce/train.jsonl", "training/association/bce.train.jsonl"),
    ("runs/assoc-rank/train.jsonl", "training/association/rank.train.jsonl"),
    ("artifacts/v2/temporal-train.manifest.json", "training/temporal/train.manifest.json"),
    ("artifacts/v2/temporal-development.manifest.json", "training/temporal/dev.manifest.json"),
    *[(f"runs/v2/{n}/train.jsonl", f"training/temporal/{n}.train.jsonl") for n in (
        "temporal-selective-distribution", "temporal-mask", "temporal-relations", "temporal-window")],
    ("artifacts/v2/motion-fit.manifest.json", "training/motion/fit.manifest.json"),
    ("artifacts/v2/motion-cal.manifest.json", "training/motion/cal.manifest.json"),
    ("artifacts/v2/motion-development.manifest.json", "training/motion/dev.manifest.json"),
    ("runs/v2/motion.json", "training/motion/motion.json"),
    ("runs/v2/value.json", "training/value/value.json"),
    ("runs/v2/value-rollout-immediate.json", "training/value/value-rollout-immediate.json"),
    ("runs/v2/value-rollout.json", "training/value/value-rollout.json"),
    ("runs/v2/value-seed37.json", "training/value/value-seed37.json"),
    ("runs/v2/value-seed73.json", "training/value/value-seed73.json"),
    # engineering
    ("artifacts/server_execution/TASK_PLAN.json", "engineering/TASK_PLAN.json"),
    ("artifacts/server_execution/TASK_STATE.json", "engineering/TASK_STATE.json"),
    ("artifacts/server_execution/WATCHDOG_ACCEPTANCE_REPORT.md", "engineering/WATCHDOG_ACCEPTANCE_REPORT.md"),
    ("artifacts/server_execution/BLOCKERS.md", "engineering/BLOCKERS.md"),
    ("artifacts/server_execution/manifests/weights-manifest.json", "engineering/weights-manifest.json"),
    ("artifacts/server_execution/manifests/bdd-extra-manifest.json", "engineering/bdd-extra-manifest.json"),
    ("artifacts/server_execution/receipts/pytest-s0-trackeval.xml", "engineering/pytest-s0-trackeval.xml"),
    ("artifacts/server_execution/receipts/pytest-s0.xml", "engineering/pytest-s0.xml"),
    ("artifacts/server_execution/receipts/weights-yolo-smoke.json", "engineering/weights-yolo-smoke.json"),
    ("artifacts/server_execution/receipts/S2-CACHE-VAL.json", "engineering/receipts/S2-CACHE-VAL.json"),
    ("artifacts/server_execution/receipts/S2-CACHE-TRAIN.json", "engineering/receipts/S2-CACHE-TRAIN.json"),
    ("artifacts/server_execution/receipts/S2-APPEARANCE-TRAIN.json", "engineering/receipts/S2-APPEARANCE-TRAIN.json"),
    ("artifacts/server_execution/receipts/S9-FINAL-EVAL.json", "engineering/receipts/S9-FINAL-EVAL.json"),
    ("artifacts/server_execution/receipts/S0-TESTS.json", "engineering/receipts/S0-TESTS.json"),
    ("artifacts/final_delivery/engineering/ENVIRONMENT.md", "engineering/ENVIRONMENT.md"),
    ("artifacts/final_delivery/engineering/GIT_LOG.txt", "engineering/GIT_LOG.txt"),
    ("artifacts/final_delivery/engineering/pip-freeze.txt", "engineering/pip-freeze.txt"),
    # charts and scripts
    *[(f"artifacts/final_delivery/charts/{n}", f"charts/{n}") for n in (
        "appearance_loss.png", "core_hota.png", "core_idf1.png", "final_results.png",
        "motion_coverage.png", "paced_latency.png", "resource_quality.png",
        "road_semantic_iou.png", "road_service_curve.png", "temporal_brier.png",
        "temporal_hota.png")],
    ("ops/report/make_charts.py", "charts/make_charts.py"),
    ("ops/report/make_extra_charts.py", "charts/make_extra_charts.py"),
    ("ops/report/build_handoff.py", "engineering/build_handoff.py"),
]


def copy_all():
    made = []
    for src, rel in COPIES:
        s = BASE / src
        if s.exists() and s.suffix == ".json" and s.stat().st_size >= 2_000_000 and "/results.json" in src:
            continue
        p = copy(src, rel)
        if p:
            made.append(p)
    # per-case mot/runtime + events for dev dirs
    for dev in ("core-quality-rank-r1", "core-quality-bce-r1", "v2-temporal-r1",
                "v2-motion-r1", "v2-crops-r2", "seed37-crops-r1", "seed73-crops-r1",
                "paced-ref-r1", "paced-v2-200-r2", "paced-v2-150-r1",
                "wait-cached", "wait-stress", "wait-greedy-r2"):
        for f in (BASE / "artifacts/dev" / dev).glob("*.mot.json"):
            if f.stat().st_size < 2_000_000:
                made.append(copy(f"artifacts/dev/{dev}/{f.name}", f"metrics/dev/{dev}/{f.name}"))
        for f in (BASE / "artifacts/dev" / dev).glob("*.runtime.json"):
            made.append(copy(f"artifacts/dev/{dev}/{f.name}", f"evaluation/{dev}/{f.name}"))
        # per-case event files are redundant with results.json and inflate the repo;
        # the final-seal events are copied explicitly above.
    return [p for p in made if p]


def task_inventory():
    plan = load("artifacts/server_execution/TASK_PLAN.json", {"tasks": []})
    state = load("artifacts/server_execution/TASK_STATE.json", {"tasks": {}})
    plan_by = {t["id"]: t for t in plan.get("tasks", [])}
    rows = []
    for tid in sorted(set(plan_by) | set(state["tasks"])):
        t = plan_by.get(tid, {})
        s = state["tasks"].get(tid, {})
        stage = tid.split("-")[0]
        rows.append({
            "task_id": tid, "stage": stage, "priority": t.get("priority"),
            "goal": t.get("goal"), "executor": t.get("executor"),
            "deps": ";".join(t.get("deps", [])), "status": s.get("status"),
            "attempts": s.get("attempts"), "exit_code": s.get("exit_code"),
            "started_at": s.get("started_at"), "ended_at": s.get("ended_at"),
            "reason": s.get("last_reason") or s.get("failure_reason"),
            "blocked_reason": s.get("blocked_reason"),
            "escalation": s.get("escalation"), "note": s.get("note"),
            "code_sha": sha_at(s.get("started_at")),
            "cmd": t.get("cmd"), "log": s.get("log"),
            "receipt": f"artifacts/server_execution/receipts/{tid}.json",
        })
    return rows


DEV_DIRS = {
    "core-quality-rank-r1": ("S3-DEV-CORE-QUALITY-RANK", "development", 19),
    "core-quality-bce-r1": ("S3-DEV-CORE-QUALITY-BCE", "development", 19),
    "v2-temporal-r1": ("S3-DEV-V2-TEMPORAL", "development", 19),
    "v2-motion-r1": ("S3-DEV-V2-MOTION", "development", 19),
    "v2-crops-r2": ("S3-DEV-V2-CROPS", "development", 19),
    "seed37-crops-r1": ("S12-SEED37-CROPS", "development", 19),
    "seed73-crops-r1": ("S12-SEED73-CROPS", "development", 19),
    "paced-ref-r1": ("S3-DEV-PACED-REF", "development", 19),
    "paced-v2-200-r2": ("S3-DEV-PACED-V2-200", "development", 19),
    "paced-v2-150-r1": ("S3-DEV-PACED-V2-150", "development", 19),
    "wait-cached": ("S4-WAIT-CACHED", "development", 19),
    "wait-stress": ("S6-WAIT-STRESS-CACHED", "development", 19),
    "wait-greedy-r2": ("S6-WAIT-GREEDY-CACHED", "development", 19),
}
DETECTOR_SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
ENCODER_SHA = "d1e05585acf50e2b1b7d7fd92e2a512d708b26376cf398d8589a479e99e1c04c"


def infer_meta(case, seed):
    c = case.lower()
    matcher = "heuristic"
    if "attention" in c:
        matcher = "temporal-cross-attention (D1)"
    if c.startswith("temporal-"):
        matcher = "v2-missing-aware-temporal"
    motion = "off"
    for m in ("kf-shadow", "learned-shadow", "soft", "recovery"):
        if m in c:
            motion = m
    optimizer = "greedy"
    if "factorized" in c:
        optimizer = "factorized"
    elif "beam" in c:
        optimizer = "beam"
    value_ckpt = None
    if "value" in c or "wait" in c:
        value_ckpt = "runs/v2/value.json" if seed == 19 else f"runs/v2/value-seed{seed}.json"
    vru = 1 if "road-reserve" in c or "wait" in c else 0
    wait = "bounded-wait" if ("aged" in c) else ("static" if "wait" in c else None)
    return matcher, motion, optimizer, value_ckpt, vru, wait


def experiment_rows():
    rows = []
    for d, (task, role, seed) in DEV_DIRS.items():
        p = BASE / f"artifacts/dev/{d}/results.json"
        if not p.exists():
            continue
        for rec in load(f"artifacts/dev/{d}/results.json", []) or []:
            res = rec.get("result")
            if not res:
                rows.append({"experiment": f"{d}/{rec.get('case')}", "task_id": task,
                             "code_sha": (sha_at((load("artifacts/server_execution/TASK_STATE.json", {}).get("tasks", {}).get(task, {}) or {}).get("started_at")) or EFFECTIVE_SHA),
                             "status": rec.get("status"), "error": rec.get("error"),
                             "result_path": f"artifacts/dev/{d}/results.json"})
                continue
            mot = (res.get("mot") or {})
            human = mot.get("HUMAN", {}) or {}
            cov = res.get("appearance_coverage") or {}
            paced = res.get("paced_replay") or {}
            lat = paced.get("scheduled_to_result_latency") or {}
            rt = load(f"artifacts/dev/{d}/{rec['case']}.tracks.runtime.json", {}) or {}
            fc = rt.get("frame_counts") or {}
            matcher, motion, optimizer, value_ckpt, vru, wait = infer_meta(rec["case"], seed)
            rows.append({
                "experiment": f"{d}/{rec['case']}", "task_id": task,
                "stage": task.split("-")[1] if "-" in task else task,
                "code_sha": (sha_at((load("artifacts/server_execution/TASK_STATE.json", {}).get("tasks", {}).get(task, {}) or {}).get("started_at")) or EFFECTIVE_SHA),
                "seed": seed,
                "detector": "YOLO11n (COCO)", "detector_sha256": DETECTOR_SHA,
                "encoder": "DINOv2 ViT-B/14 projection", "encoder_sha256": ENCODER_SHA,
                "matcher": matcher, "motion": motion, "memory": "diversity/6",
                "value_checkpoint": value_ckpt, "crop_optimizer": optimizer,
                "vru_reserve": vru, "wait_policy": wait, "road_semantics": "off",
                "role": role, "sequences": len((rt.get("evaluation_scope") or {}).get("sequences", [])),
                "frames": fc.get("planned"),
                "HOTA": human.get("HOTA"), "DetA": human.get("DetA"), "AssA": human.get("AssA"),
                "IDF1": human.get("IDF1"), "MOTA": human.get("MOTA"), "IDSW": human.get("IDSW"),
                "FP": None, "FN": None,
                "crops": cov.get("encoded_crops"),
                "P50_ms": lat.get("p50_ms"), "P95_ms": lat.get("p95_ms"), "P99_ms": lat.get("p99_ms"),
                "planned": fc.get("planned"), "processed": fc.get("processed"),
                "timely": fc.get("timely"), "late": fc.get("late"), "dropped": fc.get("dropped"),
                "status": rec.get("status"),
                "result_path": f"artifacts/dev/{d}/results.json",
                "per_class_metrics": mot,
            })
    # sealed final
    p = BASE / "artifacts/final/eval/results.json"
    if p.exists():
        for rec in load("artifacts/final/eval/results.json", []) or []:
            res = rec.get("result") or {}
            mot = res.get("mot") or {}
            human = mot.get("HUMAN", {}) or {}
            cov = res.get("appearance_coverage") or {}
            lat = (res.get("paced_replay") or {}).get("scheduled_to_result_latency") or {}
            rt = load(f"artifacts/final/eval/{rec['case']}.tracks.runtime.json", {}) or {}
            fc = rt.get("frame_counts") or {}
            matcher, motion, optimizer, value_ckpt, vru, wait = infer_meta(rec["case"], 19)
            rows.append({
                "experiment": f"final/{rec['case']}", "task_id": "S9-FINAL-EVAL",
                "stage": "S9", "code_sha": EFFECTIVE_SHA, "seed": 19,
                "detector": "YOLO11n (COCO)", "detector_sha256": DETECTOR_SHA,
                "encoder": "DINOv2 ViT-B/14 projection", "encoder_sha256": ENCODER_SHA,
                "matcher": matcher, "motion": motion, "memory": "diversity/6",
                "value_checkpoint": value_ckpt, "crop_optimizer": optimizer,
                "vru_reserve": 0, "wait_policy": None, "road_semantics": "off",
                "role": "final",
                "sequences": len((rt.get("evaluation_scope") or {}).get("sequences", [])),
                "frames": fc.get("planned"),
                "HOTA": human.get("HOTA"), "DetA": human.get("DetA"), "AssA": human.get("AssA"),
                "IDF1": human.get("IDF1"), "MOTA": human.get("MOTA"), "IDSW": human.get("IDSW"),
                "FP": None, "FN": None, "crops": cov.get("encoded_crops"),
                "P50_ms": lat.get("p50_ms"), "P95_ms": lat.get("p95_ms"), "P99_ms": lat.get("p99_ms"),
                "planned": fc.get("planned"), "processed": fc.get("processed"),
                "timely": fc.get("timely"), "late": fc.get("late"), "dropped": fc.get("dropped"),
                "status": rec.get("status"), "result_path": "artifacts/final/eval/results.json",
                "per_class_metrics": mot,
            })
    return rows


def compact_summaries():
    # paced dev / final summaries avoid committing 20+ MiB per-frame results
    for name, path in (("paced_dev_summary.json", "artifacts/dev/paced-ref-r1/results.json"),
                       ("paced_v2_200_dev_summary.json", "artifacts/dev/paced-v2-200-r2/results.json"),
                       ("paced_v2_150_dev_summary.json", "artifacts/dev/paced-v2-150-r1/results.json"),
                       ("final_eval_summary.json", "artifacts/final/eval/results.json")):
        rows = load(path, []) or []
        out = []
        for rec in rows:
            res = rec.get("result") or {}
            rt = load(str(Path(path).with_name(str(rec.get("case")) + ".tracks.runtime.json")), {}) or {}
            out.append({
                "case": rec.get("case"), "status": rec.get("status"), "error": rec.get("error"),
                "mot": res.get("mot"), "appearance_coverage": res.get("appearance_coverage"),
                "paced_replay": res.get("paced_replay"),
                "frame_counts": rt.get("frame_counts"),
                "evaluation_scope": rt.get("evaluation_scope"),
                "result_path": path,
            })
        (DST / "evaluation").mkdir(parents=True, exist_ok=True)
        (DST / "evaluation" / name).write_text(json.dumps(out, indent=2))
    # road failure attribution compact
    d = load("artifacts/road/service-failure-400ms.json", {}) or {}
    keep = {k: d.get(k) for k in ("horizon", "episode_starts", "denominator", "cohorts_by_sequence") if k in d}
    summary = {"horizon": d.get("horizon"), "episode_starts": d.get("episode_starts"),
               "cohorts": {}}
    for cohort, blk in (d.get("cohorts") or {}).items():
        summary["cohorts"][cohort] = {}
        for stratum, s in blk.items():
            u = (s or {}).get("unique_confirmation") or {}
            summary["cohorts"][cohort][stratum] = {
                arm: {
                    "episode_starts": (u.get(arm) or {}).get("episode_starts"),
                    "verified_rate": (u.get(arm) or {}).get("verified_rate_all_episode_starts"),
                    "reasons": (u.get(arm) or {}).get("reasons"),
                }
                for arm in ("reference", "candidate")
            }
    (DST / "diagnostics").mkdir(parents=True, exist_ok=True)
    (DST / "diagnostics" / "road_failure_summary.json").write_text(json.dumps(summary, indent=2))
    # episodes scalar summary
    for name in ("episodes-v1", "episodes-v2"):
        e = load(f"artifacts/road/{name}.json", {}) or {}
        scalars = {k: v for k, v in e.items() if not isinstance(v, (list, dict))}
        cohorts = e.get("cohorts") or {}
        csum = {}
        for c, blk in cohorts.items():
            csum[c] = {}
            for stratum, s in blk.items():
                if isinstance(s, dict):
                    csum[c][stratum] = {k: v for k, v in s.items() if not isinstance(v, (list, dict))}
        (DST / "diagnostics").mkdir(parents=True, exist_ok=True)
        (DST / "diagnostics" / f"{name}_summary.json").write_text(
            json.dumps({"scalars": scalars, "cohorts": csum, "source": f"artifacts/road/{name}.json"}, indent=2))


def large_assets():
    entries = []
    def add(path, size, note, license_, needed, digest=None, directory=False):
        entries.append({"server_path": path, "bytes": size, "sha256": digest,
                        "license": license_, "needed_for_independent_review": needed,
                        "note": note, "directory": directory,
                        "retrieval": "authorized private transfer from the server workspace"})
    def stat(p):
        q = BASE / p
        return q.stat().st_size if q.exists() and q.is_file() else None
    # raw data and archives
    add("data/raw/bdd100k", None, "Full BDD100K MOT images/labels/DET/drivable layout (38 GB); digests in bdd manifests", "BDD100K research licence; not redistributable", False, directory=True)
    add("data/archives", None, "Official BDD100K ZIP archives with MD5 receipts", "BDD100K research licence; not redistributable", False, directory=True)
    add("data/prepared/reid-train.jsonl", stat("data/prepared/reid-train.jsonl"), "2.7M-box training index", "derived from BDD annotations", True)
    add("data/prepared/reid-dev.jsonl", stat("data/prepared/reid-dev.jsonl"), "dev appearance index", "derived from BDD annotations", True)
    add("artifacts/cache/mot-train.cache.jsonl", stat("artifacts/cache/mot-train.cache.jsonl"), "Cache V2 train detections (637 MB)", "derived", True)
    add("artifacts/cache/mot-val.cache.jsonl", stat("artifacts/cache/mot-val.cache.jsonl"), "Cache V2 val detections", "derived", True)
    for p in ("artifacts/refinement/association-train.npz", "artifacts/refinement/association-dev.npz",
              "artifacts/v2/temporal-train.npz", "artifacts/v2/temporal-development.npz",
              "artifacts/v2/motion-fit.npz", "artifacts/v2/motion-cal.npz",
              "artifacts/v2/motion-development.npz"):
        add(p, stat(p), "Mining artifact; see manifest for contract", "derived", True)
    for p in ("weights/yolo11n.pt", "weights/dinov2-base/model.safetensors",
              "weights/appearance-dinov2-proj/last.pt", "runs/assoc-bce/last.pt",
              "runs/assoc-rank/last.pt", "runs/v2/temporal-window/last.pt",
              "runs/v2/temporal-mask/last.pt"):
        add(p, stat(p), "Model weight/checkpoint referenced by results", "YOLO AGPL-3.0 / DINOv2 Apache-2.0", True)
    add("artifacts/road/road-patches-train.arrays", None, "Frozen DINO patch arrays for road head", "derived", True, directory=True)
    add("artifacts/road/road-patches-dev.arrays", None, "Frozen DINO patch arrays for dev audit", "derived", True, directory=True)
    add("artifacts/road/road-context-dev.arrays", None, "Per-frame road probability arrays (8.4 MB JSON included)", "derived", True, directory=True)
    add("artifacts/road/service-failure-400ms.json", stat("artifacts/road/service-failure-400ms.json"), "Full failure attribution (29.7 MB); compact summary included", "derived", True)
    add("artifacts/road/episodes-v1.json", stat("artifacts/road/episodes-v1.json"), "Full per-episode reference ledger (22 MB)", "derived", True)
    add("artifacts/road/episodes-v2.json", stat("artifacts/road/episodes-v2.json"), "Full per-episode final ledger (22 MB)", "derived", True)
    add("artifacts/final/eval/results.json", stat("artifacts/final/eval/results.json"), "Full final results incl. per-frame events (22.7 MB); summary + MOT/runtime included", "derived", True)
    add("artifacts/final/eval/paced-v2-200.road.json", stat("artifacts/final/eval/paced-v2-200.road.json"), "Full per-frame road audit evidence (17.9 MB)", "derived", True)
    for p in ("artifacts/dev/paced-ref-r1/paced-reference-full.tracks.jsonl",
              "artifacts/dev/paced-ref-r1/paced-reference-selective.tracks.jsonl",
              "artifacts/dev/paced-v2-200-r2/paced-v2-200.tracks.jsonl",
              "artifacts/dev/paced-v2-150-r1/paced-v2-150.tracks.jsonl",
              "artifacts/final/eval/crops-value.tracks.jsonl",
              "artifacts/final/eval/paced-v2-200.tracks.jsonl"):
        add(p, stat(p), "Per-frame tracker output (80-195 MB); metrics/runtime summaries included", "derived", True)
    for p in ("artifacts/final_delivery/videos/normal/comparison.mp4",
              "artifacts/final_delivery/videos/dense/comparison.mp4",
              "artifacts/final_delivery/videos/occlusion/comparison.mp4"):
        add(p, stat(p), "Real BDD road side-by-side video; BDD imagery not redistributable", "BDD100K imagery; research-only, not redistributable", False)
    add("artifacts/dev/paced-ref-r1/results.json", stat("artifacts/dev/paced-ref-r1/results.json"), "Full paced reference results (events)", "derived", False)
    add("artifacts/dev/paced-v2-200-r2/results.json", stat("artifacts/dev/paced-v2-200-r2/results.json"), "Full paced final 200ms results", "derived", False)
    add("artifacts/dev/paced-v2-150-r1/results.json", stat("artifacts/dev/paced-v2-150-r1/results.json"), "Full paced final 150ms results", "derived", False)
    return entries


def main():
    if DST.exists():
        shutil.rmtree(DST)
    made = copy_all()
    compact_summaries()
    tasks = task_inventory()
    exps = experiment_rows()
    with open(DST / "EXPERIMENT_INVENTORY.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tasks[0]))
        w.writeheader(); w.writerows(tasks)
    fields = ["experiment", "task_id", "stage", "code_sha", "seed", "detector", "detector_sha256",
              "encoder", "encoder_sha256", "matcher", "motion", "memory", "value_checkpoint",
              "crop_optimizer", "vru_reserve", "wait_policy", "road_semantics", "role", "sequences",
              "frames", "HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "FN", "crops",
              "P50_ms", "P95_ms", "P99_ms", "planned", "processed", "timely", "late", "dropped",
              "status", "result_path"]
    with open(DST / "ALL_RESULTS.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in exps:
            w.writerow(r)
    all_results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen_sha": FROZEN_SHA, "effective_sha": EFFECTIVE_SHA,
        "task_counts": {s: sum(1 for t in tasks if t["status"] == s) for s in sorted({t["status"] for t in tasks})},
        "experiments": exps,
        "audits": {
            "association": {"bce": load("artifacts/refinement/metrics-assoc-bce.json"),
                             "rank": load("artifacts/refinement/metrics-assoc-rank.json")},
            "temporal": load("artifacts/v2/temporal-audit.json"),
            "motion": load("artifacts/v2/motion-audit.json"),
            "value": load("artifacts/v2/value-rollout-audit.json"),
            "reid": load("artifacts/appearance/eval-reid-dev.json"),
            "road_semantic": load("artifacts/road/road-semantic-dev.json"),
            "road_service": load("artifacts/road/pedestrian-service-curve.json"),
        },
        "notes": [
            "HOTA/DetA/AssA/IDF1/MOTA/IDSW are the TrackEval HUMAN super-category values.",
            "FP/FN were not emitted by the recorded TrackEval adapter and are null, not zero.",
            "code_sha is the effective server commit; the two fixes do not alter data, weights or metrics.",
        ],
    }
    (DST / "ALL_RESULTS.json").write_text(json.dumps(all_results, indent=2))
    (DST / "LARGE_ASSET_MANIFEST.json").write_text(json.dumps(large_assets(), indent=2))
    manifest = []
    for p in sorted(DST.rglob("*")):
        if p.is_file():
            manifest.append({"path": str(p.relative_to(DST)), "bytes": p.stat().st_size,
                             "sha256": sha256(p)})
    (DST / "HANDOFF_MANIFEST.json").write_text(json.dumps({
        "generated_at": all_results["generated_at"], "files": manifest,
        "count": len(manifest), "total_bytes": sum(m["bytes"] for m in manifest)}, indent=2))
    with open(DST / "checksums.sha256", "w") as fh:
        for m in manifest:
            fh.write(f"{m['sha256']}  {m['path']}\n")
    print(json.dumps({"files": len(manifest), "bytes": sum(m["bytes"] for m in manifest),
                      "tasks": len(tasks), "experiments": len(exps)}, indent=2))


if __name__ == "__main__":
    main()
