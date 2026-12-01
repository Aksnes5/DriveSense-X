"""Render linked road-audit artifacts as a reproducible Chinese Markdown casebook."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path

from ..datasets.common import atomic_file, json_line
from .road_crop_audit import ROAD_CROP_AUDIT_PROTOCOL
from .road_failure_audit import DELIVERY_BLOCKERS, FAILURE_PROTOCOL
from .road_episodes import COHORTS
from .road_service_curve import (CURVE_PROTOCOL, HORIZON_TOLERANCE, _bounds, _compare_at, _read_evidence,
                                 _validate_artifacts, _validate_details)


CASEBOOK_PROTOCOL = "drivesense-road-casebook-v1"
ARMS = (("reference", "参考臂"), ("candidate", "候选臂"))
ENDPOINTS = {"unique_confirmation": "唯一轨迹确认", "same_id_recovery": "恢复原 ID"}
KINDS = {"first_visible_annotated": "首次标注可见", "reappeared_after_annotated_occlusion": "标注遮挡后重现",
         "reappeared_after_unmarked_visibility_gap": "无显式遮挡标注的间隔后重现"}
MODES = {"cache_replay": "检测缓存回放", "offline": "离线处理", "paced_replay": "有节拍回放"}
STAGES = {
    "verified": "已核实", "unsupported": "类别不支持", "unsupported_detector_class": "检测器类别空间不支持",
    "no_predecessor": "缺少先前 ID", "unavailable_predecessor": "没有先前唯一归因的轨迹 ID",
    "censored": "观察不足", "ambiguous": "归因存在歧义", "blocked": "观察窗内未达到",
    "right_censored_annotation_unknown": "后续标注未知", "right_censored_visibility_ended": "可见区间结束",
    "right_censored_sequence_end": "序列结束", "detector_miss": "检测缺失", "association_failure": "关联失败",
    "below_tracker_threshold": "低于追踪器置信度门槛", "confirmation_pending": "轨迹待确认",
    "track_localization_failure": "轨迹定位失败", "fresh_id_reset": "分配了新 ID",
    "different_existing_id": "匹配到另一现有 ID", "different_id_unclassified": "其他 ID，分配路径未知",
    "identity_ambiguous": "身份歧义", "coverage_ambiguous": "检测覆盖歧义",
    "attribution_ambiguous": "框归因歧义", "stage_ambiguous": "处理阶段无法唯一归因",
    "multiple_ambiguous_stages": "多种歧义", "multiple_equally_advanced_blockers": "多个同级障碍",
    "late_frame": "帧超时", "dropped_frame": "帧丢弃", "delivery_pending_at_horizon": "观察时限处仍待交付",
    "unique_confirmation_without_predecessor": "确认了轨迹，但先前 ID 不可核实",
    "timely": "及时交付", "late": "超时交付", "dropped": "丢帧", "unpaced": "无节拍", "complete": "离线完成",
    "eligible_not_encoded": "符合裁剪资格但未编码", "encoded": "已编码", "externally_supplied_feature": "由外部提供特征",
}
FAILURE_STATUS = {"verified": "verified", "known_miss": "blocked", "ambiguous": "ambiguous",
                  "no_prior_id": "no_predecessor", "unsupported_class": "unsupported"}
META = ("sequence", "gt_id", "category", "kind", "start_frame", "last_visible_frame", "close_reason",
        "strata", "supported_category")


def _episode_key(row, start_field="start_frame"):
    return row["sequence"], row["gt_id"], row["kind"], row[start_field]


def _assert_fields(actual, expected, message):
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(message)


def _declares_synthetic(*reports):
    for report in reports:
        namespaces = (report, report.get("scope"), report.get("workload"), report.get("contract"))
        for namespace in namespaces:
            if isinstance(namespace, dict) and (namespace.get("synthetic") is True
                    or any("synthetic" in str(namespace.get(key, "")).casefold()
                           for key in ("protocol", "evidence_status", "evidence_level", "source_origin", "synthetic_provenance"))):
                return True
    return False


def _validate_failure_arm(judgments, detail, unit, horizon, period, deadline):
    metrics = set(ENDPOINTS) if detail["kind"] != "first_visible_annotated" else {"unique_confirmation"}
    if not isinstance(judgments, dict) or set(judgments) != metrics:
        raise ValueError("Failure episode endpoints disagree with the annotated visibility kind")
    frame_values = {}
    for metric, result in judgments.items():
        expected = _bounds(detail, metric, unit, horizon, period, deadline)
        status = FAILURE_STATUS.get(expected.status, "censored")
        offset = detail["first_verified"].get(metric) if expected.verified else None
        if offset is not None:
            offset = {"frame_offset": offset["frames"], "service_ms": offset["service_ms"]}
        if (result.get("terminal") != status or result.get("verified_offset") != offset
                or result.get("prior_track_id") != detail["prior_track_id"]
                or not isinstance(result.get("reason"), str)):
            raise ValueError("Failure episode outcomes disagree with the detailed service ledger")
        observed = result.get("evidence")
        if not isinstance(observed, list) or not observed:
            raise ValueError("Regenerate road_failure_audit with --include-episodes")
        for ordinal, frame in enumerate(observed, detail["start_frame"]):
            if frame.get("frame_index") != ordinal or ordinal > detail["last_visible_frame"]:
                raise ValueError("Failure evidence lies outside its annotated visible frames")
            if unit == "frames" and ordinal - detail["start_frame"] > horizon:
                raise ValueError("Failure evidence extends past the native frame horizon")
            fields = tuple(frame[name] for name in ("offered_offset_ms", "completed_offset_ms", "frame_deadline_offset_ms",
                                                     "official_outcome", "track_id", "recorded_assignment"))
            if frame_values.setdefault(ordinal, fields) != fields:
                raise ValueError("Confirmation and ID timelines disagree on the same observed frame")
            if unit == "service_ms":
                offered, completed, due, outcome, track, assignment = fields
                if (type(offered) not in (int, float) or not isfinite(offered) or not 0 <= offered <= horizon + HORIZON_TOLERANCE
                        or type(due) not in (int, float) or not isfinite(due) or abs(due - offered - deadline) > 1e-5):
                    raise ValueError("Failure evidence extends past the paced service horizon or disagrees with the deadline")
                if outcome is None and any(value is not None for value in (completed, track, assignment)):
                    raise ValueError("Pending at the service horizon cannot expose later attribution")
                if completed is not None and (type(completed) not in (int, float) or not isfinite(completed)
                        or not offered <= completed <= min(due, horizon) + HORIZON_TOLERANCE):
                    raise ValueError("Failure timeline has completion evidence outside its scoped clock")
        barriers = Counter(frame["stage"] for frame in observed if frame["stage"] != "verified")
        expected_reason = {"verified": "verified", "no_predecessor": "unavailable_predecessor",
                           "unsupported": "unsupported_detector_class", "censored": expected.status}.get(status)
        if dict(barriers) != result.get("barrier_counts") or expected_reason is not None and result["reason"] != expected_reason:
            raise ValueError("Failure attribution disagrees with the recorded stage timeline")
        if (offset is not None and (observed[-1].get("stage") != "verified"
                or observed[-1]["frame_index"] != detail["start_frame"] + offset["frame_offset"]
                or observed[-1].get("completed_offset_ms") != offset["service_ms"])):
            raise ValueError("Failure timeline does not contain its declared verified event")


def _verified_cases(failure, baseline, candidate, pair, unit, horizon, period, deadline):
    counts = {(kind, stratum): group["episodes"] for kind, strata in pair["service_episodes"]["cohorts"].items()
              for stratum, group in strata.items()}
    arms = tuple(_validate_details(detail, counts, baseline["annotation_frames_by_sequence"], period, deadline)
                 for detail in (baseline, candidate))
    if not isinstance(failure.get("episodes"), list):
        raise ValueError("Regenerate road_failure_audit with --include-episodes")
    cases = {}
    for row in failure["episodes"]:
        key = _episode_key(row)
        if key in cases or key not in arms[0] or key not in arms[1]:
            raise ValueError("Failure cases do not match unique paired GT episode starts")
        for (arm, _), details in zip(ARMS, arms, strict=True):
            detail = details[key]
            _assert_fields(row, {name: detail[name] for name in META}, "Failure case metadata differs from the common GT")
            _validate_failure_arm(row[arm], detail, unit, horizon, period, deadline)
        cases[key] = row
    if cases.keys() != arms[0].keys() or cases.keys() != arms[1].keys() or len(cases) != failure["episode_starts"]:
        raise ValueError("Failure casebook requires the complete paired GT episode detail")
    return cases, arms


def _crop_objects(report, case_index, pair, detail, tracks_sha):
    contract = pair["contract"]
    _assert_fields(report, {"protocol": ROAD_CROP_AUDIT_PROTOCOL, "measurement_mode": contract["mode"],
                           "road_audit_protocol": pair["road_audit_protocol"], "evaluation_scope": detail["evaluation_scope"],
                           "base_attribution_protocol": detail["base_attribution_protocol"]},
                   "Crop report scope or protocol disagrees with its paired arm")
    _assert_fields(report["input"], {"tracks_sha256": tracks_sha, "labels_sha256": pair["labels_sha256"],
                                    "annotation_population_sha256": pair["annotation_population_sha256"],
                                    "encoder_sha256": contract["encoder_sha256"], "detector_sha256": contract["detector_sha256"]},
                   "Crop report hashes do not match the represented arm and GT")
    if not isinstance(report.get("object_frames"), list):
        raise ValueError("Regenerate road_crop_audit with --include-objects")
    indexed = defaultdict(dict)
    coverage = report["scope"]["horizon_frames_after_onset"]
    for row in report["object_frames"]:
        key, frame = _episode_key(row, "episode_start"), row["frame"]
        case = case_index.get(key)
        if (case is None or row["category"] != case["category"] or row["supported"] is not case["supported_category"]
                or type(frame) is not int or not key[-1] <= frame <= min(case["last_visible_frame"], key[-1] + coverage)
                or frame in indexed[key]):
            raise ValueError("Crop object is missing its unique, matching GT episode frame")
        indexed[key][frame] = row
    return indexed


def _validate_bundle(failure, curve, baseline, candidate, pair, hashes):
    mode, _, period, deadline = _validate_artifacts(baseline, candidate, pair)
    common = {name: pair[name] for name in ("annotation_population_sha256", "source_frames_sha256")}
    common["cohort_population_sha256"] = pair["service_episodes"]["cohort_population_sha256"]
    _assert_fields(failure, {**common, "protocol": FAILURE_PROTOCOL, "workload": pair["contract"],
                             "road_audit_protocol": pair["road_audit_protocol"], "paired_road_protocol": pair["protocol"],
                             "road_episode_protocol": baseline["protocol"], "labels_sha256": pair["labels_sha256"],
                             "excluded_starts": baseline["excluded_starts"], "planned_frames": pair["planned_frames"],
                             "unlabeled_frames": pair["unlabeled_frames"], "reference_tracks_sha256": baseline["tracks_sha256"],
                             "candidate_tracks_sha256": candidate["tracks_sha256"]},
                   "Failure report does not match the paired workload and arm orientation")
    unit, horizon = failure["horizon"]["unit"], failure["horizon"]["value"]
    _assert_fields(curve, {**common, "protocol": CURVE_PROTOCOL, "episode_protocol": baseline["protocol"],
                           "measurement_mode": mode, "scope": baseline["evaluation_scope"], "unit": unit,
                           "configured_frame_deadline_ms": deadline, "excluded_starts": baseline["excluded_starts"],
                           "artifact_sha256": {"baseline_detailed_episodes": hashes["baseline"],
                                               "candidate_detailed_episodes": hashes["candidate"], "verified_pair": hashes["pair"]}},
                   "Service curve does not match the exact paired report and ledger hashes")
    if horizon not in curve["horizons"] or unit not in ("frames", "service_ms") or type(horizon) is not int or (
        unit == "service_ms" and (mode != "paced_replay" or horizon < 1)
    ) or horizon < 0:
        raise ValueError("The service curve must include the failure audit horizon and use the same clock")
    cases, arms = _verified_cases(failure, baseline, candidate, pair, unit, horizon, period, deadline)
    return mode, unit, horizon, period, deadline, cases, arms


def _curve_rows(curve, cases, arms, selected_kinds, unit, horizon, period, deadline):
    for kind in sorted(selected_kinds):
        keys = [key for key in cases if key[2] == kind]
        group = curve["curves"].get(kind, {}).get("all")
        if group is None:
            raise ValueError("Service curve must include the all stratum for every displayed visibility cohort")
        _assert_fields(group, {"episodes": len(keys), "supported_episodes": sum(cases[key]["supported_category"] for key in keys)},
                       "Service curve denominator disagrees with the common episode ledger")
        for metric, title in ENDPOINTS.items():
            if metric not in cases[keys[0]]["reference"]:
                continue
            matches = [row for row in group["metrics"][metric] if row["horizon"] == horizon]
            # Read in original ledger close order as used by the curve generator.
            left = [item for key, item in arms[0].items() if key[2] == kind]
            right = [arms[1][_episode_key(item)] for item in left]
            expected = _compare_at(left, right, metric, unit, horizon, period, deadline)
            if matches != [expected]:
                raise ValueError("Service curve horizon figures disagree with the exact annotated ledgers")
            yield KINDS[kind], title, group, expected


def _shown_frames(case, arm):
    frames = {}
    for metric, result in case[arm].items():
        for row in result["evidence"]:
            frames.setdefault(row["frame_index"], {})[metric] = row
    return frames


def _visible_crop(stages, crop):
    if crop is None or not stages:
        return None
    outcome = next(iter(stages.values()))["official_outcome"]
    if outcome is None:
        return None
    if crop["association_outcome"] != outcome:
        raise ValueError("Crop and failure audit disagree on the same delivered object frame")
    return crop


def _chapters(cases, extras, keys, limit, filtered):
    topics = {
        "同类目标重叠": [], "可提取外观但未编码": [], "交付时限与丢帧": [], "交付与原 ID 恢复分离": [],
        "归因歧义": [], "观察不足": [], "类别覆盖缺口": [],
    }
    for key in keys:
        case = cases[key]
        if "same_class_overlap" in case["strata"]:
            topics["同类目标重叠"].append(key)
        for arm, _ in ARMS:
            shown = _shown_frames(case, arm)
            if any(row["allocation"] == "eligible_not_encoded" and _visible_crop(shown.get(frame), row) is not None
                   for frame, row in extras.get(arm, {}).get(key, {}).items()):
                topics["可提取外观但未编码"].append(key)
                break
        if any(values["unique_confirmation"]["terminal"] == "verified" and "same_id_recovery" in values
               and values["same_id_recovery"]["terminal"] != "verified" for values in (case[arm] for arm, _ in ARMS)):
            topics["交付与原 ID 恢复分离"].append(key)
        if any(DELIVERY_BLOCKERS.intersection(result["barrier_counts"]) for arm, _ in ARMS for result in case[arm].values()):
            topics["交付时限与丢帧"].append(key)
        if any(result["ambiguous_stages"] for arm, _ in ARMS for result in case[arm].values()):
            topics["归因歧义"].append(key)
        if any(result["terminal"] == "censored" for arm, _ in ARMS for result in case[arm].values()):
            topics["观察不足"].append(key)
        if not case["supported_category"]:
            topics["类别覆盖缺口"].append(key)
    if filtered:
        topics["定向查阅"] = keys
    elif keys and not any(topics.values()):
        topics["常规对照"] = keys
    return [(title, len(rows), rows[:limit]) for title, rows in topics.items()]


def _text(value):
    if value is None:
        return "未记录"
    return (str(value).replace("\r", " ").replace("\n", " ").replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace("|", "&#124;").replace("`", "&#96;")
            .replace("[", "&#91;").replace("]", "&#93;").replace("*", "&#42;").replace("_", "&#95;")
            .replace("\\", "&#92;"))


def _stage(value):
    return _text(STAGES.get(value, value))


def _row(*cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def _offset(value, unit):
    if value is None:
        return "—"
    if unit == "frames":
        return f"{value['frame_offset']} 帧"
    return f"{value['service_ms']:.6g} ms"


def _interval(lower, upper, suffix="%"):
    return f"[{100 * lower:.2f}{suffix}, {100 * upper:.2f}{suffix}]"


def _case_lines(case, crop, number, unit):
    support = "支持" if case["supported_category"] else "不支持"
    lines = [f"## 案例 {number:02d}｜{_text(case['sequence'])} 的目标 {_text(case['gt_id'])}", "",
             f"{KINDS[case['kind']]}。类别为 {_text(case['category'])}，固定检测器{support}此类。"
             f"原生帧为 {case['start_frame']}–{case['last_visible_frame']}，"
             f"结束原因是{_stage('right_censored_' + case['close_reason'])}。",
             "", _row("运行臂", "终点", "时限判断", "已有记录", "首次核实时刻", "先前 ID"),
             _row("---", "---", "---", "---", "---", "---")]
    for arm, label in ARMS:
        for metric, title in ENDPOINTS.items():
            if metric not in case[arm]:
                continue
            result = case[arm][metric]
            lines.append(_row(label, title, _stage(result["terminal"]), _stage(result["reason"]),
                              _offset(result["verified_offset"], unit), _text(result["prior_track_id"]) if metric == "same_id_recovery" else "—"))
    for arm, label in ARMS:
        columns = ["原生帧", "确认阶段", "恢复阶段", "记录轨迹 ID", "裁剪记录"]
        if unit == "service_ms":
            columns.insert(1, "供帧／完成（ms）")
        lines.extend(["", f"**{label}逐帧证据**", "", _row(*columns), _row(*(["---"] * len(columns)))])
        for frame, stages in sorted(_shown_frames(case, arm).items()):
            sample = next(iter(stages.values()))
            clocks = []
            if unit == "service_ms":
                offered, completed = (sample[name] for name in ("offered_offset_ms", "completed_offset_ms"))
                clocks.append(f"{offered:.3g}／" + (f"{completed:.3g}" if completed is not None else "—"))
            info = _visible_crop(stages, crop.get(arm, {}).get(frame))
            crop_stage = "—"
            if info is not None:
                crop_stage = f"{_stage(info['allocation'])}（{_stage(info['delivery'])}）"
                if info["planner_step"] is not None:
                    crop_stage += f"，调度记录 {_text(info['planner_step'])}"
            lines.append(_row(frame, *clocks, _stage(stages.get("unique_confirmation", {}).get("stage", "—")),
                              _stage(stages.get("same_id_recovery", {}).get("stage", "—")),
                              _text(sample.get("track_id")), crop_stage))
    lines.append("")
    return lines


def _render(failure, curve, cases, arms, crops, hashes, labels, selected, filtered, state):
    mode, unit, horizon, period, deadline, origin, limit = state
    chapters = _chapters(cases, crops, selected, limit, filtered)
    all_keys = dict.fromkeys(key for _, _, keys in chapters for key in keys)
    ids = {key: value for value, key in enumerate(all_keys, 1)}
    language_unit = "ms" if unit == "service_ms" else "原生帧"
    role = "封存评估" if failure["workload"]["role"] == "final" else "开发评估"
    origin_text = ("合成证据（SYNTHETIC_CONTRACT_ONLY）。仅用于说明审计口径和代码行为。" if origin == "synthetic" else
                   "来源声明为记录工作负载。工件配对核验覆盖源帧、运行和标注摘要，采集与模型真实性由原始运行记录负责。")
    lines = ["# DriveSense-X 道路感知案例簿", "", f"{origin_text}", "",
             f"采用{MODES[mode]}，数据范围为{role}。事件起点为该可见区段的首个标注帧，观察时限为 {horizon} {language_unit}。"
             f"共同计划帧 {failure['planned_frames']}，其中 {failure['unlabeled_frames']} 帧缺少可用标注。"
             f"共同事件起点 {failure['episode_starts']}，本次检索命中 {len(selected)}，展示 {len(ids)}。", "",
             "同类框重叠来自标注几何，用来筛查可能的竞争情境。裁剪记录来自运行轨迹，只能说明计算是否发生。"
             "时限处仍待交付的帧保留该状态，不展示事后取得的裁剪信息。"
             "同一窗口的唯一确认可以早于原 ID 恢复。未来不可观测或归因有歧义的事件保留在共同分母。", "",
             "## 阅读顺序", "", _row("问题", "匹配事件数（可重叠）", "案例编号"), _row("---", "---", "---")]
    lines.extend(_row(title, eligible, "、".join(f"{ids[key]:02d}" for key in keys) or "本次无可展示记录")
                 for title, eligible, keys in chapters)
    if not crops:
        lines.extend(["", "本次没有提供逐目标裁剪工件。这个空缺无法用于判断候选臂是否编码外观。"])
    elif len(crops) == 1:
        lines.extend(["", f"裁剪工件仅覆盖{next(label for arm, label in ARMS if arm in crops)}。"])
    if not ids:
        lines.extend(["", "所选范围没有符合专题的案例。可用序列、GT ID 或起始帧定向查看普通事件。"])

    lines.extend(["", "## 同口径总体证据", "", "下表分母为所展示事件类型的 `all` 层，而非选出的案例。"
                  "命中区间为核实命中率到可能命中率之间的保守界限。臂间区间采用候选减参考。"
                  "延迟截断在同一时限，差为负值表示候选更快。表中百分比保留两位小数。", "",
                  _row("事件类型", "终点", "全部／支持", "参考命中界限", "候选命中界限", "命中率差界限",
                       f"截断平均延迟差（{language_unit}）"), _row(*(["---"] * 7))])
    for kind, metric, group, point in _curve_rows(curve, cases, arms, {key[2] for key in ids}, unit, horizon, period, deadline):
        interval = point["paired"]["timely_fraction_difference_bounds"]
        delay = point["paired"]["clipped_delay_mean_difference_bounds"]
        arm_bounds = [_interval(point[name]["verified_by_horizon_fraction"], point[name]["possible_by_horizon_fraction"])
                      for name in ("baseline", "candidate")]
        lines.append(_row(kind, metric, f"{group['episodes']}／{group['supported_episodes']}", *arm_bounds,
                          _interval(interval["lower"], interval["upper"], " 个百分点"), f"[{delay['lower']:.3g}, {delay['upper']:.3g}]"))
    lines.append("")
    for key, number in ids.items():
        lines.extend(_case_lines(cases[key], {arm: rows.get(key, {}) for arm, rows in crops.items()}, number, unit))
    lines.extend(["## 工件追溯", "", f"案例簿协议 `{CASEBOOK_PROTOCOL}`。", "", _row("工件", "SHA-256"), _row("---", "---")])
    lines.extend(_row(labels[name], f"`{digest}`") for name, digest in hashes.items())
    lines.extend([_row("同一源帧流", f"`{failure['source_frames_sha256']}`"),
                  _row("参考轨迹", f"`{failure['reference_tracks_sha256']}`"),
                  _row("候选轨迹", f"`{failure['candidate_tracks_sha256']}`"),
                  _row("固定检测器", f"`{failure['workload']['detector_sha256']}`"),
                  _row("共同标注总体", f"`{failure['annotation_population_sha256']}`"),
                  _row("共同时段总体", f"`{failure['cohort_population_sha256']}`")])
    return "\n".join(lines) + "\n"


def build_casebook(failure_path, service_curve_path, paired_path, baseline_episodes, candidate_episodes, output=None, *,
                   source_origin, baseline_crops=None, candidate_crops=None, sequence=None, gt_id=None,
                   start_frame=None, kind=None, limit=2):
    """Validate linked source artifacts, select deterministic windows and write a fresh Markdown file."""
    if source_origin not in ("synthetic", "recorded"):
        raise ValueError("Declare synthetic or recorded input origin")
    if (type(limit) is not int or not 1 <= limit <= 20 or kind is not None and kind not in COHORTS
            or start_frame is not None and (type(start_frame) is not int or start_frame < 0)):
        raise ValueError("Invalid casebook topic limit or episode filter")
    if output is not None:
        output = Path(output)
        if output.suffix.lower() != ".md" or output.exists():
            raise ValueError("Choose a fresh Markdown casebook path")
    sources = {
        "failure": (failure_path, "失败归因"), "curve": (service_curve_path, "服务曲线"), "pair": (paired_path, "固定配对"),
        "baseline": (baseline_episodes, "参考事件账本"), "candidate": (candidate_episodes, "候选事件账本"),
    }
    for arm, label, value in (("reference", "参考裁剪", baseline_crops), ("candidate", "候选裁剪", candidate_crops)):
        if value is not None:
            sources[f"{arm}_crops"] = (value, label)
    reports, hashes = {}, {}
    for name, (path, _) in sources.items():
        reports[name], hashes[name] = _read_evidence(Path(path))
        if not isinstance(reports[name], dict):
            raise ValueError("Road casebook expects JSON object reports from each audit")
    if source_origin == "recorded" and _declares_synthetic(*reports.values()):
        raise ValueError("Synthetic evidence must be published as synthetic in the casebook")
    failure, curve, baseline, candidate, pair = (reports[name] for name in ("failure", "curve", "baseline", "candidate", "pair"))
    mode, unit, horizon, period, deadline, cases, arms = _validate_bundle(failure, curve, baseline, candidate, pair, hashes)
    crops = {}
    for arm, detail in (("reference", baseline), ("candidate", candidate)):
        report = reports.get(f"{arm}_crops")
        if report is not None:
            crops[arm] = _crop_objects(report, cases, pair, detail, detail["tracks_sha256"])

    filters = sequence, gt_id, kind, start_frame
    selected = [key for key in sorted(cases) if all(value is None or actual == value
                                                    for actual, value in zip(key, filters, strict=True))]
    filtered = any(value is not None for value in filters)
    if filtered and not selected:
        raise ValueError("No annotated episodes match the requested casebook filters")
    labels = {name: label for name, (_, label) in sources.items()}
    markdown = _render(failure, curve, cases, arms, crops, hashes, labels, selected, filtered,
                       (mode, unit, horizon, period, deadline, source_origin, limit))
    if output is not None:
        with atomic_file(output) as handle:
            handle.write(markdown)
    return markdown


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    for name in ("failure", "service-curve", "paired-report", "baseline-episodes", "candidate-episodes", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-origin", choices=("synthetic", "recorded"), required=True)
    parser.add_argument("--baseline-crops", type=Path)
    parser.add_argument("--candidate-crops", type=Path)
    parser.add_argument("--sequence")
    parser.add_argument("--gt-id")
    parser.add_argument("--start-frame", type=int)
    parser.add_argument("--kind", choices=sorted(COHORTS))
    parser.add_argument("--limit", type=int, default=2, help="Maximum automatically chosen cases per reading topic")
    args = parser.parse_args(argv)
    try:
        build_casebook(args.failure, args.service_curve, args.paired_report, args.baseline_episodes,
                       args.candidate_episodes, args.output, source_origin=args.source_origin,
                       baseline_crops=args.baseline_crops, candidate_crops=args.candidate_crops,
                       sequence=args.sequence, gt_id=args.gt_id, start_frame=args.start_frame, kind=args.kind, limit=args.limit)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(json_line({"output": str(args.output), "protocol": CASEBOOK_PROTOCOL, "source_origin": args.source_origin}))


if __name__ == "__main__":
    main()
