"""Reproduce a scripted crossing with the production trackers and road-event consumer."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from ..core import ExperimentConfig, Frame, array_sha256
from ..datasets.bdd100k import TRACK_CLASSES
from ..datasets.common import atomic_file
from ..events import EVENT_PROTOCOL, observations, outcomes
from ..runtime import frame_signature, track_record
from ..tracking import AdaptiveTracker, Detection, TrackerConfig
from .config import V2Options
from .integration import RuntimeV2
from .observability import frame_accounting
from .tracker import V2Tracker


PROTOCOL = "drivesense-synthetic-crossing-demo-v1"
WIDTH, HEIGHT = 240, 180
PERIOD_MS, DEADLINE_MS = 200, 80
ROLES = ("v1_full", "v2_selective")


@dataclass(frozen=True)
class CrossingFrame:
    note: str
    bus_x: int
    pedestrian_x: int
    pedestrian_state: str = "detected"
    finish_after_ms: int | None = 38
    crop_limit: int | None = None


SCRIPT = (
    CrossingFrame("开场已有行人与公交车", 114, 83),
    CrossingFrame("目标稳定，检查是否需要重算外观", 110, 84),
    CrossingFrame("公交车覆盖行人位置，同时限制外观计算", 87, 85, "occluded", crop_limit=0),
    CrossingFrame("行人重现，结果超过截止时间", 103, 85, finish_after_ms=125),
    CrossingFrame("开始检测前已超时，本帧丢弃", 111, 86, finish_after_ms=None),
    CrossingFrame("按时处理重现行人", 114, 86),
    CrossingFrame("行人可见，但脚本检测器没有给出行人框", 116, 87, "missed"),
    CrossingFrame("行人框再次出现", 118, 88),
)


def _draw_box(image, box, rgb):
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = rgb


def _label(category, identity, box, *, occluded=False):
    x1, y1, x2, y2 = box
    return {"category": category, "id": identity,
            "box2d": dict(x1=x1, y1=y1, x2=x2 - 1, y2=y2 - 1),
            "attributes": {"occluded": occluded}}


def _fixture(frame_index, step):
    bus = (step.bus_x, 62, step.bus_x + 63, 142)
    pedestrian = (step.pedestrian_x, 98, step.pedestrian_x + 16, 139)
    crossing = np.full((HEIGHT, WIDTH, 3), 28, dtype=np.uint8)
    crossing[60:158] = 62
    for x in range(70, 130, 9):
        crossing[90:149, x:x + 4] = 155
    _draw_box(crossing, pedestrian, (224, 54, 45))
    _draw_box(crossing, bus, (43, 59, 218))
    sequence = "synthetic-bus-crossing"
    frame = Frame(sequence, frame_index, f"{frame_index:02d}.png",
                  frame_index * PERIOD_MS / 1000, crossing)
    detections = [Detection(bus, .94, TRACK_CLASSES.index("bus"), quality=.90)]
    if step.pedestrian_state == "detected":
        detections.append(Detection(pedestrian, .92, TRACK_CLASSES.index("pedestrian"), quality=.90))
    labels = [_label("bus", "bus-A", bus),
              _label("pedestrian", "walker-A", pedestrian, occluded=step.pedestrian_state == "occluded")]
    return frame, detections, {"labels": labels}


def _color_appearance(image, boxes):
    """Return test embeddings from current RGB crops without seeing labels or trajectory IDs."""
    vectors = []
    for coords in boxes:
        x1, y1, x2, y2 = map(int, coords)
        vectors.append(image[y1:y2, x1:x2, ::2].mean(axis=(0, 1)))
    return np.asarray(vectors, dtype=np.float32).reshape(-1, 2)


def _replay(frame_index, offset):
    scheduled = frame_index * PERIOD_MS
    if offset is None:
        return dict(scheduled_ms=scheduled, ready_ms=scheduled, started_ms=scheduled + 90,
                    finished_ms=None, status="dropped", reason="deadline_before_detection")
    return dict(scheduled_ms=scheduled, ready_ms=scheduled, started_ms=scheduled + 4,
                finished_ms=scheduled + offset, status="timely" if offset <= DEADLINE_MS else "late")


def _track_row(tracker, frame, detections, replay, crop_limit):
    row = {"frame": frame_signature(frame), "replay": replay, "detections": [], "tracks": [],
           "appearance_work": {"encoded_crops": 0, "limit_reasons": []}}
    if replay["status"] == "dropped":
        return row
    tracks = tracker.update(detections, frame.timestamp, frame.image, _color_appearance, feature_budget=crop_limit)
    row["tracks"] = [track_record(track, None) for track in tracks]
    row["detections"] = [
        {"bbox": detection.bbox, "class_id": detection.class_id, "confidence": detection.confidence,
         **tracker.last_detection_outcomes[index]}
        for index, detection in enumerate(detections)
    ]
    row["appearance_work"]["encoded_crops"] = len(tracker.last_feature_plan.requested)
    if crop_limit is not None:
        row["appearance_work"]["limit_reasons"].append("scripted_crop_limit")
    return row


def run_demo():
    """Return deterministic data for the scripted mechanism walkthrough."""
    baseline = AdaptiveTracker(TrackerConfig(scheduler="full"))
    options = V2Options(trace=True, events=True, motion="shadow")
    selective = V2Tracker(TrackerConfig(scheduler="ambiguity"), options=options)
    audit = RuntimeV2(ExperimentConfig(v2=asdict(options)), selective, None)
    frames = []
    for index, step in enumerate(SCRIPT):
        frame, detections, original = _fixture(index, step)
        replay = _replay(index, step.finish_after_ms)
        rows = {
            role: _track_row(tracker, frame, detections, replay, step.crop_limit)
            for role, tracker in zip(ROLES, (baseline, selective), strict=True)
        }
        audit.record(frame, rows["v2_selective"], dropped=replay["status"] == "dropped")
        visible, occluded = observations(original, WIDTH, HEIGHT)
        offline = {}
        for role, row in rows.items():
            results, _ = outcomes(row, visible)
            offline[role] = [
                {"label_id": identity, "category": TRACK_CLASSES[class_id], "outcome": state, "track_id": track_id}
                for (identity, class_id, _), (state, track_id) in zip(visible, results, strict=True)
            ]
        detector_input = (
            None if replay["status"] == "dropped" else
            [{"bbox": detection.bbox, "class_id": detection.class_id, "confidence": detection.confidence}
             for detection in detections]
        )
        frames.append({"note": step.note, "rgb_sha256": array_sha256(frame.image), "detector_input": detector_input,
                       "offline_annotations": {"visible_ids": [entry[0] for entry in visible],
                                               "occluded_ids": sorted(occluded)},
                       "profiles": rows, "offline_attribution": offline})
    return {
        "protocol": PROTOCOL, "evidence_status": "SYNTHETIC_CONTRACT_ONLY",
        "research_validation": "SERVER_VALIDATION_PENDING", "attribution_protocol": EVENT_PROTOCOL,
        "scene": {"description": "公交车经过斑马线时短暂覆盖行人。", "coordinate_space": "scripted_image_pixels",
                  "image_wh": [WIDTH, HEIGHT], "crossing_xyxy": [70, 90, 130, 149]},
        "controls": {"arrival_period_ms": PERIOD_MS, "deadline_ms": DEADLINE_MS,
                     "timing_source": "scripted_shared_across_profiles", "appearance_source": "synthetic_rgb_means"},
        "summary": {
            role: {"frame_accounting": frame_accounting([item["profiles"][role] for item in frames]),
                   "encoded_crops": sum(item["profiles"][role]["appearance_work"]["encoded_crops"] for item in frames)}
            for role in ROLES
        },
        "frames": frames,
    }


def render_markdown(result):
    lines = [
        "# 斑马线遮挡与感知时效",
        "",
        "合成机制演示（SYNTHETIC_CONTRACT_ONLY）。真实数据、模型和设备验证仍为 SERVER_VALIDATION_PENDING。",
        "",
        "公交车经过斑马线时短暂覆盖行人。两组共享画面、检测框、外观编码规则、到达与截止时间。"
        "V1 对符合条件的框发起全量外观提取，V2 按需提取并以 Kalman 影子分布记录证据。时刻由脚本设定。",
        "",
        "| 帧 | 道路情境 | 按时状态 | V1 / V2 实取 crop | V2 行人轨迹与证据 | 离线行人归因 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in result["frames"]:
        full, selective = (item["profiles"][role] for role in ROLES)
        counts = [row["appearance_work"]["encoded_crops"] for row in (full, selective)]
        states = selective["v2_road_events"]["track_evidence"]
        evidence = "、".join(f'{e["track_id"]}:{e["status"]}' for e in states
                            if TRACK_CLASSES[e["class_id"]] == "pedestrian") or "无当前证据"
        diagnosis = next((e["outcome"] for e in item["offline_attribution"]["v2_selective"]
                          if e["label_id"] == "walker-A"), "真值不可见")
        lines.append(f'| {selective["frame"]["index"]} | {item["note"]} | {selective["replay"]["status"]} '
                     f'| {counts[0]} / {counts[1]} | {evidence} | {diagnosis} |')
    lines.extend([
        "",
        "- 遮挡帧里，V2 可以输出旧轨迹的像素预测，当前确认轨迹仍需检测框支撑。",
        "- 迟到帧可能更新后续跟踪状态。该帧在截止前的道路服务不可用。丢弃帧没有运行检测或追踪。",
        "- 离线可见标注允许把某次缺框归因为 detector_miss。重现和首次确认由不同证据判定。",
        "- Crop 数是本用例的确定性动作计数。真实资源收益需要在固定输入的真实设备上另行测量。",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path, help="Write UTF-8 output to this path")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("choose a fresh output path")
    result = run_demo()
    body = (json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
            if args.format == "json" else render_markdown(result))
    if args.output is None:
        print(body, end="")
    else:
        with atomic_file(args.output) as handle:
            handle.write(body)


if __name__ == "__main__":
    main()
