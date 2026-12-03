"""Trace a repeated road-reservation decision without real models or traffic data."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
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
from .evidence import CropReplayBudget
from .integration import RuntimeV2
from .road_lab import _encode_marker, _linear_objective
from .tracker import V2Tracker
from .value import CostProfile
from .value_mining import ReplayObservation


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


def _walker_left(frame, person, missing_person):
    if missing_person is None and frame >= 3:
        return ((36, 44), (53, 27))[frame - 3][person]
    return (5, 85)[person] + (8 if person == missing_person and frame == 4 else 0)


def _walker_box(frame, person, missing_person):
    if frame == 5 and person == 0:
        return 6, 5, 24, 31
    left = _walker_left(frame, person, missing_person)
    return left, 5, left + 15, 31


def _identity_fixture(sequence, missing_person, *, image_shape=(48, 175), rejoining=False):
    for frame in range(6 if rejoining else 5):
        image = np.zeros((*image_shape, 3), dtype=np.uint8)
        detections, identities = [], []
        for person in range(2):
            if person == missing_person and frame == 3:
                continue
            box = _walker_box(frame, person, missing_person)
            image[6, box[0] + 1, person] = 255
            detections.append(Detection(box, .97 - .04 * person,
                                        TRACK_CLASSES.index("pedestrian"), quality=.2 if frame < 2 else .95))
            identities.append(PEOPLE[person])
        yield ReplayObservation(sequence, frame, frame / 5, image, tuple(detections),
                                tuple(identities), ("matched",) * len(detections))


def run_wait_identity_lab(*, annotation_context=None, image_shapes=None, rejoining=False):
    from .road_wait_intervention import PROTOCOL as INTERVENTION_PROTOCOL, InterventionTotals, RoadWaitIntervention

    cost = CostProfile(IDENTITY, "synthetic", ((1, 2.), (2, 4.)), ((1, 1), (2, 1)))
    value = _linear_objective(IDENTITY, {"confidence": 1.})
    steady = CropReplayBudget(3., 3.)
    shrinking = (steady, steady, CropReplayBudget(5., 3.), CropReplayBudget(5., 1.), steady)
    cases = {
        "returning-waited-walker": (1, (steady,)),
        "returning-static-walker": (0, (steady,)),
        "new-overlap": (None, (steady,)),
        "dispatch-contraction": (1, shrinking),
    }
    if rejoining:
        cases = {"synthetic-rejoining": (0, (steady,))}
    horizon = 3 if rejoining else 2
    comparisons = {}
    for name, (missing_person, budgets) in cases.items():
        if annotation_context is not None and name not in annotation_context.manifest["annotation_sha256"]:
            continue
        options = V2Options(crop_policy="value", crop_optimizer="factorized", value_checkpoint="synthetic-value.json",
                            cost_profile="synthetic-cost.json", allow_synthetic_cost=True, vru_reserve=1,
                            capture_training=True, trace=True)
        tracker = V2Tracker(TrackerConfig(max_features=2), options=options, value=value, cost=cost, capture_static_wait=True)
        tracker.expected_value_signature = tracker.expected_cost_signature = IDENTITY
        engine = RoadWaitIntervention(tracker, _encode_marker, budgets=budgets, horizon=horizon)
        total = InterventionTotals()
        shape = (image_shapes or {}).get(name, (48, 175))
        observations = list(_identity_fixture(name, missing_person, image_shape=shape, rejoining=rejoining))
        if annotation_context is not None:
            observations = [replace(row, identities=tuple((name, identity) for identity in row.identities),
                                    annotation_context=annotation_context.frame(name, row.frame_index, shape[1], shape[0],
                                                                               frame_name=f"{row.frame_index:04d}.png"))
                            for row in observations]
        records = []
        for index, observation in enumerate(observations):
            record = engine.step(observation, observations[index + 1:index + horizon + 1])
            records.append(record)
            total.add(record)
        comparisons[name] = {"summary": total.report(), "origins": records}
    if annotation_context is not None:
        annotation_context.require_complete()
    return {"protocol": INTERVENTION_PROTOCOL, "evidence_status": "SYNTHETIC_CONTRACT_ONLY",
            "real_validation": "SERVER_VALIDATION_PENDING", "reference_policy": "static", "common_continuation_policy": "static",
            "intervention_frame_for_walkthrough": 2, "cases": comparisons}


def render_identity_walkthrough(result):
    names = {"returning-waited-walker": "上一帧没拿到外观的人短暂消失",
             "returning-static-walker": "静态排序优先的人短暂消失",
             "new-overlap": "原先分开的行人随后交错", "dispatch-contraction": "编码前可用预算下降"}
    origin = result["intervention_frame_for_walkthrough"]
    lines = ["# 一个外观名额如何改变后续身份", "", "SYNTHETIC_CONTRACT_ONLY · SERVER_VALIDATION_PENDING", "",
             "前两帧的外观质量低于记忆写入门槛。到第三帧，A 与 B 都可以写入记忆，预算只允许派发一次外观提取。"
             "静态组提取 A，等待组提取 B。当帧从同一快照出发，之后两帧都恢复静态规则。", "",
             "| 类似道路情形 | 当帧可信机会 | 两帧后的可信机会 | 等待组找回的额外原 ID | 等待组丢失的原 ID | 各帧实际 crop 数相同 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, case in result["cases"].items():
        first, _, last = case["origins"][origin]["steps"]
        pairs = last["identity_pairs"]
        improved = sum(item["static"] != "same_id" and item["bounded-wait"] == "same_id" for item in pairs)
        lost = sum(item["static"] == "same_id" and item["bounded-wait"] != "same_id" for item in pairs)
        lines.append(f"| {names[name]} | {len(first['identity_pairs'])} | {len(pairs)} | {improved} | {lost} | "
                     f"{'是' if last['equal_work_so_far'] else '否'} |")
    lines.extend(["", "第三帧的几何足以确认两人身份，新增外观只改变记忆。第四帧漏掉其中一人的检测框。第五帧同一人的检测框"
                  "偏移 8 像素，两组都提取这个框的外观。第三帧存下该人外观的分支能用历史和当前证据接回旧 ID。"
                  "在交错案例中，两人都丢失原 ID。预算下降的案例在第三帧两组各撤销一次计划提取，第四帧两组均未执行提取。", "",
                  "跟错已有 ID、分配新 ID、待确认及低置信度可从 `wait-identity-intervention.json` 的 `tracker_outcomes` 区分。"
                  "成本与场景均为脚本构造。用开发集和相同配置的有节拍回放判断是否值得选用这项策略。", ""])
    return "\n".join(lines)


def export_wait_effect(identity, directory, *, annotation_context=None, ground_truth=None, rejoining=False):
    """Run the registered diagnosis on synthetic examples with the same declared budget."""
    from .road_wait_effect import PLAN_PROTOCOL, audit_road_wait_effect
    from .road_wait_intervention import InterventionTotals
    from .road_wait_witness import SYNTHETIC, comparison_contract

    directory = Path(directory)
    cases = identity["cases"]
    sequences = sorted(name for name in cases if name != "dispatch-contraction")
    horizon = cases[sequences[0]]["origins"][0]["requested_future_frames"]
    scope = {"role": "synthetic", "sequences": sequences, "policy_sha256": IDENTITY}
    fixture_digests = {key: sha256(("synthetic:" + key).encode()).hexdigest()
                       for key in ("detection_cache_sha256", "cache_pin_sha256", "index_sha256", "appearance_sha256",
                                   "checkpoint_sha256", "cost_profile_sha256")}
    manifest = {"protocol": identity["protocol"], "scope": scope, "evidence_status": SYNTHETIC,
                "control": "same_preintervention_tracker_state", "reference_policy": "static",
                "common_continuation_policy": "static",
                "budget_mode": "declared_remaining_ms_by_native_index_modulo_schedule",
                "appearance_mode": "memoized_fixed_rgb_single_crop_no_latency_measurement",
                "controls": {"budgets": [{"planning_ms": 3., "dispatch_ms": 3.}], "rollout_frames": horizon, "reserve_ms": 0.,
                             "vru_reserve": 1, "vru_wait_cap": 3, "vru_wait_max_gap_seconds": .25, "seed": 19,
                             "optimizer": "factorized", "expansion_limit": 4096, "tracker": {"max_features": 2}},
                "checkpoint": {"sha256": fixture_digests["checkpoint_sha256"]},
                "cost_profile": {"sha256": fixture_digests["cost_profile_sha256"]},
                "replay": {"role": "synthetic", "split_policy_sha256": scope["policy_sha256"],
                           "minimum_iou": .5, "identity_margin": .1, "observation_policy": "selective",
                           **{key: fixture_digests[key] for key in ("detection_cache_sha256", "cache_pin_sha256", "index_sha256")},
                           "input_contract": {"appearance_sha256": fixture_digests["appearance_sha256"]}}}
    endpoint = {"offset": 2, "category": "pedestrian", "cohort": "redetected_after_shared_input_gap",
                "min_pairs": 2, "min_sequences": 2, "min_discordant": 1}
    diagnostics = [endpoint | {"cohort": "all"}, endpoint | {"category": "rider"}]
    if annotation_context is not None:
        manifest["annotation_context"] = annotation_context.manifest
        endpoint = endpoint | {"cohort": "all", "annotation_slice": "reappeared_after_annotated_occlusion"}
        diagnostics = [endpoint | settings for settings in (
            {"annotation_slice": "small"}, {"annotation_slice": "dense"},
            {"offset": 1, "annotation_slice": "same_class_overlap"},
            {"annotation_slice": "timeofday:night"}, {"category": "rider", "annotation_slice": "all"},
        )]
    if rejoining:
        endpoint = endpoint | {"offset": horizon, "cohort": "all", "annotation_slice": "all"}
        diagnostics = []
    plan, report, witness = (directory / name for name in ("wait-effect-plan.json", "wait-effect-input.json", "wait-effect-input.jsonl"))
    write_json(plan, {"protocol": PLAN_PROTOCOL, "scope": scope, "comparison": comparison_contract(manifest),
                      "primary": endpoint, "diagnostics": diagnostics,
                      "bootstrap": {"seed": 19, "replicates": 2000}})
    totals = InterventionTotals()
    with atomic_file(witness) as handle:
        handle.write(json_line({"kind": "manifest", **manifest}) + "\n")
        for name in sequences:
            for row in cases[name]["origins"]:
                totals.add(row)
                handle.write(json_line(row) + "\n")
        handle.write(json_line({"kind": "complete", **totals.report()}) + "\n")
    write_json(report, {**manifest, "summary": totals.report(), "reference_anchor_audit": {},
                        "by_sequence": {name: cases[name]["summary"] for name in sequences},
                        "frame_witness_sha256": digest_file(witness)["sha256"]})
    arguments = plan, digest_file(plan)["sha256"], report, witness
    primary_reports = {"casebook_dir": directory / "casebook", "path_audit_dir": directory / "path-audit",
                       "ground_truth": ground_truth} if annotation_context is not None else {}
    if rejoining:
        primary_reports["cases_per_group"] = 2
    effect = audit_road_wait_effect(*arguments, directory / "wait-effect.json", markdown=directory / "wait-effect.md", **primary_reports)
    if annotation_context is not None:
        teaching_slices = {("pedestrian", "same_class_overlap"): "overlap", ("rider", "all"): "rider"}
        for index, diagnostic in enumerate(diagnostics, start=1):
            topic = teaching_slices.get((diagnostic["category"], diagnostic["annotation_slice"]))
            if topic is not None:
                audit_road_wait_effect(*arguments, ground_truth=ground_truth, case_endpoint=index,
                                       casebook_dir=directory / f"{topic}-casebook", path_endpoint=index,
                                       path_audit_dir=directory / f"{topic}-path-audit")
    return effect


def export_annotation_wait_lab(directory):
    """Build a tiny BDD-shaped annotation population separate from scripted detections."""
    from .road_wait_case_visual import write_synthetic_case_sheet
    from .road_wait_context import AnnotationContext

    directory = Path(directory)
    truth = directory / "labels"
    sequences = {"new-overlap": None, "returning-static-walker": 0, "returning-waited-walker": 1}
    paths, shapes = {}, {}

    def bdd_box(identity, category, left, top, width, height, *, hidden=False):
        return {"category": category, "id": identity, "attributes": {"occluded": hidden},
                "box2d": {"x1": left, "y1": top, "x2": left + width - 1, "y2": top + height - 1}}

    for name, missing_person in sequences.items():
        night = name == "returning-waited-walker"
        shapes[name] = (480, 384) if night else (80, 320)
        records = []
        for frame in range(5):
            labels = [bdd_box(PEOPLE[person], "pedestrian", _walker_left(frame, person, missing_person), 5, 15, 26,
                              hidden=person == missing_person and frame == 3) for person in range(2)]
            labels.append(bdd_box("rider-fixture", "rider", 170, 20, 3, 7))
            if night:
                labels.extend(bdd_box(f"car-fixture-{car}", "car", 168 + 36 * car, 100, 25, 15) for car in range(5))
            metadata = {"scene": "city intersection" if missing_person is not None else "city street"}
            if name != "new-overlap" or frame != 2:
                metadata["timeofday"] = "night" if night else "daytime"
            records.append({"name": f"{frame:04d}.png", "frameIndex": frame + 1, "attributes": metadata,
                            "labels": labels})
        paths[name] = truth / f"{name}.json"
        write_json(paths[name], records)
    context = AnnotationContext(paths)
    result = run_wait_identity_lab(annotation_context=context, image_shapes=shapes)
    effect = export_wait_effect(result, directory, annotation_context=context, ground_truth=truth)
    write_synthetic_case_sheet(directory, image_shapes=shapes)
    return effect


def export_transient_wait_lab(directory):
    """Show a genuine tracker ID disruption hidden by agreement at the endpoint."""
    from .road_wait_context import AnnotationContext

    directory = Path(directory)
    name, truth = "synthetic-rejoining", directory / "labels"
    labels = []
    for frame in range(6):
        objects = []
        for person, identity in enumerate(PEOPLE[:2]):
            left, top, right, bottom = _walker_box(frame, person, missing_person=0)
            objects.append({"category": "pedestrian", "id": identity, "attributes": {"occluded": person == 0 and frame == 3},
                            "box2d": {"x1": left, "y1": top, "x2": right - 1, "y2": bottom - 1}})
        labels.append({"name": f"{frame:04d}.png", "frameIndex": frame + 1, "labels": objects,
                       "attributes": {"scene": "city intersection", "timeofday": "daytime"}})
    path = truth / f"{name}.json"
    write_json(path, labels)
    context = AnnotationContext({name: path})
    result = run_wait_identity_lab(annotation_context=context, rejoining=True)
    return export_wait_effect(result, directory, annotation_context=context, ground_truth=truth, rejoining=True)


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
    identity = run_wait_identity_lab()
    write_json(directory / "wait-identity-intervention.json", identity)
    _write_walkthrough(directory / "wait-identity-walkthrough.md", render_identity_walkthrough(identity))
    export_wait_effect(identity, directory)
    export_annotation_wait_lab(directory / "annotation-scenes")
    export_transient_wait_lab(directory / "transient-identity")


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
