"""Trace a repeated road-reservation decision without real models or traffic data."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..core import DetectorConfig, ExperimentConfig, Frame, array_sha256
from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import atomic_file, digest_file, json_line, write_json
from ..runtime import frame_signature, track_record
from ..tracking import Detection, TrackerConfig
from .config import V2Options
from .integration import RuntimeV2
from .road_lab import _linear_objective
from .tracker import V2Tracker
from .value import CostProfile


PROTOCOL = "drivesense-synthetic-road-reserve-wait-v1"
IDENTITY = "a" * 64
SEQUENCE = "scripted-pedestrian-queue"
PEOPLE = ("A", "B", "C", "D", "E")
PHASE = {0: "建立跟踪", 1: "首次具备可信前驱", 8: "E 被遮挡", 9: "E 重现，结果迟到", 10: "输入丢弃", 11: "恢复处理"}


def _encoder(rgb, boxes):
    return np.asarray([rgb[int(top) + 1, int(left) + 1, :2] / 255. for left, top, _, _ in boxes], dtype=np.float32)


def _fixture(index):
    rgb = np.zeros((48, 275, 3), dtype=np.uint8)
    detections, labels = [], []
    for ordinal, person in enumerate(PEOPLE):
        left, top = 5 + 50 * ordinal, 5
        box = left, top, left + 15, top + 26
        hidden = index == 8 and person == "E"
        if not hidden:
            rgb[top + 1, left + 1, :2] = (255, 30 * ordinal)
            detections.append(Detection(box, .97 - .03 * ordinal, TRACK_CLASSES.index("pedestrian"), quality=.1))
        labels.append({"category": "pedestrian", "id": person, "attributes": {"occluded": hidden},
                       "box2d": dict(x1=left, y1=top, x2=box[2] - 1, y2=box[3] - 1)})
    frame = Frame(SEQUENCE, index, f"{index:04d}.png", index / 5, rgb)
    return frame, detections, {"name": frame.name, "frameIndex": index, "labels": labels,
                               "attributes": {"scene": "city intersection"}}


def _arm(policy, fixtures):
    cost = CostProfile(IDENTITY, "synthetic", ((1, 2.),), ((1, 1),))
    value = _linear_objective(IDENTITY, {"confidence": 1.})
    settings = TrackerConfig(max_features=1, min_feature_quality=.9)
    options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint="synthetic-value.json",
                        cost_profile="synthetic-cost.json", allow_synthetic_cost=True, vru_reserve=1,
                        vru_reserve_policy=policy, vru_wait_cap=1, trace=True, events=True)
    cfg = ExperimentConfig(detector=DetectorConfig(kind="yolo", class_space="coco"), tracker=asdict(settings),
                           v2=asdict(options), fps=5, replay_fps=5., replay_deadline_ms=100., event_audit=True)
    tracker = V2Tracker(settings, options=options, value=value, cost=cost)
    tracker.expected_value_signature = tracker.expected_cost_signature = IDENTITY
    tracker.value_provenance = None
    scope = {"role": "development", "sequences": [SEQUENCE], "policy_sha256": "c" * 64}
    runtime = RuntimeV2(cfg, tracker, scope)
    manifest = {"measurement_mode": "paced_replay", "source": {"kind": "mot"}, "config": asdict(cfg),
                "run_profile": "demo", "evaluation_scope": scope, "detection_attribution": 1,
                "models": {"detector": {"sha256": IDENTITY}, "encoder": {"sha256": "b" * 64},
                           "v2_value_checkpoint": {"sha256": sha256(json_line(value.to_dict()).encode()).hexdigest()},
                           "v2_cost_profile": {"sha256": sha256(json_line(cost.to_dict()).encode()).hexdigest()}},
                "v2": runtime.provenance(), "synthetic_provenance": PROTOCOL}
    rows = []
    for frame, detections, _ in fixtures:
        ordinal = frame.index
        dropped = ordinal == 10
        duration = 125 if ordinal == 9 else 35
        offer = ordinal * 200
        row = {"frame": frame_signature(frame), "rgb_sha256": array_sha256(frame.image),
               "replay": {"status": "dropped" if dropped else "late" if duration > 100 else "timely",
                          "scheduled_ms": offer, "ready_ms": offer, "finished_ms": None if dropped else offer + duration,
                          "started_ms": None if dropped else offer + 5},
               "detector": None, "tracks": [], "detections": []}
        if dropped:
            row["replay"]["reason"] = "deadline_before_detection"
        else:
            output = tracker.update(detections, frame.timestamp, frame.image, _encoder, source_frame_index=ordinal)
            row["detector"] = {"name": "base", "kind": "yolo", "resolution": 640, "model_sha256": IDENTITY}
            row["tracks"] = [track_record(track, None) for track in output]
            row["detections"] = [{"bbox": det.bbox, "class_id": det.class_id, "confidence": det.confidence,
                                   **tracker.last_detection_outcomes[index]} for index, det in enumerate(detections)]
            row["appearance_work"] = {"eligible_crops": tracker.last_feature_candidates,
                                      "encoded_crops": len(tracker.last_action.encoded_crops)}
        runtime.record(frame, row, dropped=dropped)
        rows.append(row)
    return {"header": {"type": "tracks", "version": 1, "manifest": manifest}, "rows": rows, "summary": runtime.summary()}


def run_wait_lab():
    fixtures = [_fixture(index) for index in range(12)]
    return {"protocol": PROTOCOL, "evidence_status": "SYNTHETIC_CONTRACT_ONLY", "labels": [item[2] for item in fixtures],
            "arms": {method: _arm(method, fixtures) for method in ("static", "bounded-wait")},
            "real_validation": "SERVER_VALIDATION_PENDING"}


def _chosen(row):
    action = row["v2_evidence"]["action"]
    return tuple(PEOPLE[index] for index in action["encoded_crops"]) if action else ()


def render_markdown(result):
    reference, candidate = (result["arms"][method]["rows"] for method in ("static", "bounded-wait"))
    coverage = [len({person for row in arm[:8] for person in _chosen(row)}) for arm in (reference, candidate)]
    work = [sum(len(_chosen(row)) for row in arm[:8]) for arm in (reference, candidate)]
    lines = ["# 路口外观的连续等待", "", "SYNTHETIC_CONTRACT_ONLY · SERVER_VALIDATION_PENDING", "",
             "五名行人共享每帧一个外观名额。固定低质量输入让示例外观始终未写入正式记忆，便于重复考察同一优先级。"
             "检测框、外观编码、成本表和帧时钟均用合成输入。追踪器与决策日志来自实际代码。", "",
             f"前八帧两组各执行 {work[0]} 和 {work[1]} 次外观提取，分别覆盖 {coverage[0]} 和 {coverage[1]} 名行人。"
             "等待计数上限为 1。同样达到上限的人按首个未服务的帧排序。", "",
             "| 帧 | 场景 | 静态策略实际提取 | 等待策略实际提取 | 等待依据 |",
             "| --- | --- | --- | --- | --- |"]
    for index, (old, new) in enumerate(zip(reference, candidate, strict=True)):
        action = new["v2_evidence"]["action"]
        selected = set(action["encoded_crops"]) if action else set()
        advanced = [item for item in action["road_wait"]["candidates"] if item["detection_index"] in selected
                    and item["advanced_by_wait"]] if action else []
        note = "、".join(f"{PEOPLE[item['detection_index']]} 从帧 {item['first_denied_frame']} 等待" for item in advanced)
        if index == 11:
            note = "丢失一帧后从零记录"
        lines.append(f"| {index} | {PHASE.get(index, '持续可见')} | {'、'.join(_chosen(old)) or '—'} "
                     f"| {'、'.join(_chosen(new)) or '—'} | {note or '—'} |")
    lines.extend(["", "迟到帧执行的外观仍计入开销。丢弃帧无需编码，本例的下一次决策重新开始累计等待。"
                  "场景使用分开的清楚目标来隔离预算机制。真实交错、整体身份质量和尾部时延仍需配对验证。", ""])
    return "\n".join(lines)


def export_evidence(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "labels" / f"{SEQUENCE}.json", result["labels"])
    for name, arm in result["arms"].items():
        with atomic_file(directory / f"{name}.tracks.jsonl") as handle:
            for entry in (arm["header"], *arm["rows"]):
                handle.write(json_line(entry) + "\n")


def export_reports(directory):
    """Use the same public audits on the two lab streams and their common labels."""
    from .road_casebook import build_casebook
    from .road_compare import compare_roads
    from .road_crop_audit import audit_road_crops
    from .road_crop_wait import audit_road_crop_wait
    from .road_episodes import evaluate_road_episodes
    from .road_failure_audit import audit_road_failures
    from .road_sensitivity import PLAN_PROTOCOL, audit_road_sensitivity
    from .road_service_curve import compare_service_curves
    from .road_wait_trace import audit_wait_trace

    directory = Path(directory)
    truth = directory / "labels"
    names = ("static", "bounded-wait")
    tracks = [directory / f"{name}.tracks.jsonl" for name in names]
    episodes = [directory / f"{name}-episodes.json" for name in names]
    crops = [directory / f"{name}-crops.json" for name in names]
    pair, curve, failure, plan = (directory / f"{artifact}.json" for artifact in
                                  ("paired-road", "service-curve", "failure-400ms", "sensitivity-plan"))
    endpoint = {"cohort": "reappeared_after_annotated_occlusion", "stratum": "class:pedestrian",
                "metric": "same_id_recovery", "horizon": 400, "max_loss_pp": 2.,
                "min_informative_episodes": 2, "min_sequences": 2}
    write_json(plan, {"protocol": PLAN_PROTOCOL, "unit": "service_ms",
                      "scope": {"role": "development", "split_policy_sha256": "c" * 64},
                      "primary": endpoint, "sensitivity": [endpoint | {"horizon": 200}, endpoint | {"horizon": 1000}]})
    for source, episode, crop in zip(tracks, episodes, crops, strict=True):
        evaluate_road_episodes(source, truth, episode, include_episodes=True)
        audit_road_crops(source, truth, crop, include_objects=True)
    write_json(pair, compare_roads(*tracks, truth, samples=0, service_episodes=True))
    compare_service_curves(*episodes, pair, curve, strata=("all", "class:pedestrian"))
    write_json(failure, audit_road_failures(*tracks, truth, horizon=400, include_episodes=True))
    audit_road_crop_wait(*tracks, truth, directory / "crop-wait.json", include_windows=True, require_wait_only_change=True)
    write_json(directory / "wait-transition-check.json", audit_wait_trace(tracks[1], include_frames=True))
    audit_road_sensitivity(plan, digest_file(plan)["sha256"], *episodes, pair, directory / "sensitivity-report.json")
    build_casebook(failure, curve, pair, *episodes, directory / "casebook.md", source_origin="synthetic",
                   baseline_crops=crops[0], candidate_crops=crops[1])


def _write_walkthrough(path, body):
    if path.exists():
        raise ValueError("walkthrough output overlaps with an exported evidence artifact")
    with atomic_file(path) as handle:
        handle.write(body)


def _publish_bundle(result, destination, *, reports, walkthrough, body):
    """Publish a complete local evidence directory after its reports succeed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".road-wait-lab-") as staging:
        bundle = Path(staging) / "bundle"
        export_evidence(result, bundle)
        if reports:
            export_reports(bundle)
        if walkthrough is not None:
            _write_walkthrough(bundle / walkthrough.relative_to(destination), body)
        if destination.exists():
            raise ValueError("choose a fresh synthetic evidence directory")
        bundle.rename(destination)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--evidence-dir", type=Path)
    parser.add_argument("--with-reports", action="store_true", help="Run the offline audits and create a Chinese casebook")
    args = parser.parse_args()
    if any(path.exists() for path in (args.output, args.evidence_dir) if path is not None):
        parser.error("choose fresh synthetic output paths")
    if args.with_reports and not args.evidence_dir:
        parser.error("--with-reports requires --evidence-dir")
    result = run_wait_lab()
    body = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n" if args.format == "json" else render_markdown(result)
    try:
        destination = args.evidence_dir.resolve() if args.evidence_dir else None
        output = args.output.resolve() if args.output else None
        in_bundle = output if output and destination and output.is_relative_to(destination) else None
        if args.evidence_dir:
            _publish_bundle(result, destination, reports=args.with_reports, walkthrough=in_bundle, body=body)
        if output and in_bundle is None:
            _write_walkthrough(output, body)
        elif output is None:
            print(body, end="")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
