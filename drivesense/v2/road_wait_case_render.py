"""Render verified road wait case traces as a Chinese Markdown casebook."""

import re

from ..datasets.bdd100k import TRACK_CLASSES


GROUP_NAMES = {
    "gained_same_id": "仅等待分支确认原 ID",
    "lost_same_id": "仅静态分支确认原 ID",
    "kept_same_id_in_both": "两分支均确认原 ID",
    "lost_same_id_in_both": "两分支均未确认原 ID",
    "visible_without_trusted_detector": "标注可见但缺少唯一可信检测",
    "trusted_without_anchored_pair": "有唯一可信检测，原 ID 缺少核验依据",
}
CATEGORY_NAMES = dict(zip(
    ("all", *TRACK_CLASSES),
    ("全部类别", "行人", "骑行者", "轿车", "卡车", "公交车", "列车", "摩托车", "自行车"),
    strict=True,
))
COHORT_NAMES = {
    "all": "全部可信配对",
    "prior_tracker_gap": "干预前参考轨迹存在漏配",
    "redetected_after_shared_input_gap": "共用输入缺口后重获可信检测",
    "adjacent_trusted_input": "相邻两帧均有可信检测",
}
STRATUM_NAMES = {
    "all": "全部可见标注",
    "dense": "密集道路场景",
    "small": "小目标",
    "same_class_overlap": "同类目标重叠",
    "reappeared_after_annotated_occlusion": "原标注明确遮挡后重现",
    "first_visible_annotated": "原标注首次可见",
}
EFFECT_NAMES = {
    "insufficient_support": "证据不足",
    "weighting_sensitive": "方向随加权方式改变",
    "sequence_sensitive": "对序列取舍敏感",
    "unresolved_direction": "方向未决",
    "positive_direction": "开发诊断呈正向",
    "negative_direction": "开发诊断呈负向",
}
SUPPORT_NAMES = {"pairs": "可信配对", "contributing_sequences": "贡献序列", "discordant_pairs": "结果不一致配对"}
ATTRIBUTE_NAMES = {"scene": "场景", "timeofday": "时段"}
POLICY_NAMES = {"static": "静态排序", "bounded-wait": "有界等待"}
MEMORY_NAMES = {
    "initial_write": "初次写入",
    "direct_write": "直接写入",
    "write_rejected": "拒绝写入",
    "pending_staged": "暂存候选",
    "pending_committed": "确认写入",
    "pending_admission_rejected": "暂存写入被拒",
    "pending_conflict": "冲突后撤销暂存",
    "pending_superseded": "撤销被替代的暂存",
    "pending_track_deleted": "删除轨迹时撤销暂存",
    "pending_expired": "暂存过期",
    "pending_missed": "轨迹漏配后撤销暂存",
}
MISSING_NAMES = {
    "not-requested": "未请求",
    "budget": "预算受限",
    "unavailable": "外观不可用",
    "invalid": "外观无效",
    "cache-miss": "外观缓存未命中",
}
# Entity escapes survive a Markdown table pass and render as text, including GFM autolink punctuation.
_TEXT_ENTITIES = {ord(character): f"&#{ord(character)};" for character in "\\|[]`*_~!&#<>:@"}
_LINK_PREFIX = re.compile(r"(www)\.", re.IGNORECASE)


def _text(value):
    printable = "".join(character if character.isprintable() else " " for character in value)
    return _LINK_PREFIX.sub(r"\1&#46;", printable.translate(_TEXT_ENTITIES))


def _stratum(value):
    if value in STRATUM_NAMES:
        return STRATUM_NAMES[value]
    field, _, label = value.partition(":")
    return f"{ATTRIBUTE_NAMES[field]}为 {_text(label)}"


def _gt(ground_truth):
    if ground_truth["state"] == "unknown":
        return "本帧标注未知"
    if ground_truth["state"] == "not_in_visible_population":
        status = "本帧有标注，目标未列入可见集合"
    else:
        slices = [_stratum(value) for value in ground_truth["strata"]
                  if value != "all" and ":" not in value]
        status = "标注可见" + (" · " + "、".join(slices) if slices else "")
    attrs = [f"{ATTRIBUTE_NAMES[field]}为 {_text(ground_truth['attributes'][field])}"
             for field in ATTRIBUTE_NAMES if field in ground_truth["attributes"]]
    return " · ".join([status, *attrs])


def _detector(detector):
    state = detector["state"]
    if state == "trusted_unique":
        attribution = f"唯一可信框 #{detector['detection_index']}"
    elif state == "duplicate_matches":
        indices = "、".join(f"#{index}" for index in detector["matched_indices"])
        attribution = f"多个框映射到同一身份（{indices}）"
    else:
        attribution = {
            "unknown_ground_truth": "标注未知，无法核对覆盖",
            "not_in_visible_population": "未作为可见目标统计覆盖",
            "outside_configured_class_space": "检测器类别映射未覆盖",
            "no_trusted_match": "未获可信关联框",
        }[state]
    return f"{attribution} / 共用道路类检测框 {detector['rows']} 个"


def _crop(arm):
    count = f"全帧编码 {arm['encoded_crop_count']} 框"
    if arm["crop_encoded"] is None:
        action = "目标外观未能归因"
    elif arm["crop_encoded"]:
        action = "目标外观已编码"
        if arm["wait_promotion"]:
            action += "，等待规则提升优先级"
    elif arm["revoked_at_dispatch"]:
        action = "派发时撤回外观"
    elif arm["budget_omission"]:
        action = "预算未分配外观"
    else:
        action = "目标外观未编码"
    return f"{action}（{count}）"


def _identity(arm):
    endpoint = arm["identity_endpoint"]
    if endpoint is None:
        return "原 ID 缺少核验依据"
    if endpoint == "unassigned":
        return "检测框未分配轨迹"
    if endpoint == "below_tracker_threshold":
        return "低于追踪器置信度门槛"
    outcome = arm["tracker_outcome"]
    track_id = outcome["track_id"]
    assignment = "新建" if outcome["assignment"] == "new" else "匹配已有轨迹"
    if endpoint == "same_id":
        return f"确认原 ID #{track_id}"
    return {
        "different_id": f"确认其他 ID #{track_id}（{assignment}）",
        "tentative": f"轨迹 #{track_id} 待确认（{assignment}）",
    }[endpoint]


def _arm(arm):
    parts = [_crop(arm), _identity(arm)]
    if other := arm.get("frozen_id_at_other_pair"):
        category = CATEGORY_NAMES[other["category"]]
        state = "已确认" if other["state"] == "confirmed" else "待确认"
        parts.append(f"原 ID 分配给另一可信配对 · 框 #{other['detection_index']}（{category}，{state}）")
    if arm["scorer_missing_reasons"]:
        reasons = sorted({MISSING_NAMES[reason] for reason in arm["scorer_missing_reasons"]})
        parts.append("评分外观缺失 · " + "、".join(reasons))
    if arm["memory_events"]:
        events = []
        for event in arm["memory_events"]:
            action = MEMORY_NAMES[event["action"]]
            link = "（前驱记录）" if event["link"] == "frozen_predecessor" else ""
            events.append(f"轨迹 #{event['track_id']} {action}{link}")
        parts.append("记忆 · " + "、".join(events))
    return " / ".join(parts)


def _frame(frame, target_offset):
    branch = frame["branch"]
    offset = frame["offset"]
    if offset == 0:
        tag = "干预即终点" if target_offset == 0 else "干预帧"
    else:
        tag = "终点帧" if offset == target_offset else "随访"
    origin_clock = f"{frame['timestamp']} s"
    label = f"{tag} · {frame['frame_index']} · {origin_clock} · {_text(frame['frame_name'])}"
    if branch["equal_work_so_far"] is False:
        label += "（截至此帧编码框数有差异）"
    common = _detector(frame["detector"])
    if branch["previous_shared_input_without_trusted_detection"]:
        common += " / 上一帧缺少此目标的可信检测"
    if branch["state"] == "not_materialized":
        arms = ("无分支随访记录",) * 2
    else:
        arms = tuple(_arm(branch["arms"][policy]) for policy in POLICY_NAMES)
    return f"| {label} | {_gt(frame['ground_truth'])} | {common} | {arms[0]} | {arms[1]} |"


def _milestones(differences):
    milestones = []
    for key, label in (
        ("first_linked_crop_difference_offset", "目标外观编码"),
        ("first_same_predecessor_difference_offset", "原 ID 确认结果"),
    ):
        if (offset := differences[key]) is not None:
            milestones.append(f"两分支在偏移 {offset} 帧首次出现{label}差异")
    return "。".join(milestones) + "。" if milestones else None


def _case(case):
    short_identity = case["identity_sha256"][:12]
    category = CATEGORY_NAMES[case["category"]]
    origin, target = case["origin_frame_index"], case["target_frame_index"]
    lines = [f"#### {_text(case['sequence'])} · {category} · {origin} 至 {target} 帧", ""]
    predecessor = case["frozen_predecessor"]
    anchor = (f"此窗口核对原 ID 使用轨迹 #{predecessor['track_id']} 作为冻结前驱。"
              if predecessor else "此窗口未取得足以核对原 ID 的配对。")
    if predecessor and predecessor["prior_tracker_gap"]:
        anchor += "该参考轨迹在干预帧之前已有漏配。"
    intervention = ("干预帧的实际输入有变化。" if case["current_effective_input_changed"]
                    else "干预帧的实际输入一致。")
    lines.extend([f"标注身份摘要前缀 `{short_identity}`。{anchor}{intervention}", ""])
    if milestones := _milestones(case["observed_differences"]):
        lines.extend([milestones, ""])
    lines.extend(["| 原生帧与源时钟 | GT 与道路标注 | 共用检测 | 静态起始 | 等待起始 |",
                  "| --- | --- | --- | --- | --- |"])
    lines.extend(_frame(frame, case["target_offset"]) for frame in case["frames"])
    lines.append("")
    return lines


def _effect(identity):
    status = EFFECT_NAMES[identity["status"]]
    counts = identity["identity"]
    text = (f"上游效应报告结论为{status}。登记终点共有 {counts['pairs']} 个可信配对，"
            f"来自 {identity['contributing_sequences']} 段序列，其中 {counts['discordant_pairs']} 个配对的原 ID 确认结果不同。")
    if (point := identity.get("sequence_balanced_difference_pp")) is not None:
        text += f"有界等待减去静态排序的序列均权点估计为 {point:+.2f} 个百分点。"
    if (intervals := identity.get("paired_sequence_bootstrap_95_pp")) is not None:
        lower, upper = intervals["sequence_balanced"]
        text += f"按视频成组重采样的 95% 区间为 {lower:+.2f} 至 {upper:+.2f} 个百分点。"
    if identity["support_shortfalls"]:
        shortfalls = "、".join(SUPPORT_NAMES[key] for key in identity["support_shortfalls"])
        text += f"{shortfalls}不足，区间暂不可估。"
    return text


def render_casebook(report):
    """Read the audit summary, its denominators, and a bounded set of verified traces."""
    status = report["evidence_status"]
    evidence = {
        "SYNTHETIC_CONTRACT_ONLY": "本篇由合成序列生成，用于检查证据链和报告格式。",
        "HELD_OUT_DEVELOPMENT_DIAGNOSTIC": "本篇使用留出的开发序列，结论限于登记的离线干预。",
    }[status]
    endpoint, groups = report["endpoint"], report["groups"]
    bindings = report["bindings"]
    category = CATEGORY_NAMES[endpoint["category"]]
    cohort = COHORT_NAMES[endpoint["cohort"]]
    stratum = _stratum(endpoint.get("annotation_slice", "all"))
    offset = endpoint["offset"]
    continuation = POLICY_NAMES[report["reference_policy"]]
    class_space = {"bdd": "检测器类别空间为 BDD，已核对原始检测缓存。",
                   "coco": "检测器类别空间为 COCO，已核对原始检测缓存。",
                   None: "检测器类别空间待核验。"}[report.get("detector_class_space")]
    lines = [
        "# 道路目标的外观名额与原 ID 逐帧案例", "",
        f"{status} · {report['server_validation']}", "", evidence,
        "帧和时间均取自原生输入，时间单位为秒。有节拍交付、实际计算耗时及真实路况效果须另行验证。", "",
        f"登记终点为干预帧后第 {offset} 帧，覆盖{category}、{cohort}和{stratum}。"
        f"两分支从同一状态开始，随后都采用{continuation}策略。"
        "冻结前驱是干预前已确认、且能唯一归给该标注身份的轨迹。", "",
        "输入改变包括实际编码框集合变化，或关联评分收到的外观缺失原因变化。", "",
        "可信检测指检测框与原标注取得唯一、可信的身份关联。缺少可信框也可能源于重叠歧义、类别映射或监督门槛。"
        f"摩托车和自行车框无法替代骑行者标注的检测证据。{class_space}", "",
        "## 支持量和样例分组", "",
        _effect(report["identity_effect"]), "",
        f"预设支持门槛为至少 {endpoint['min_pairs']} 个可信配对、{endpoint['min_sequences']} 段贡献序列，"
        f"以及 {endpoint['min_discordant']} 个原 ID 结果不一致的配对。", "",
        "| 统计范围 | 可见标注目标帧 | 有唯一可信检测 | 可信终点配对 | 标签未知帧 | 所选属性未知帧 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("observed_common", "共用原生窗口"),
                       ("changed_equal_work", "输入改变且逐帧编码框数相同的窗口")):
        support = report["annotation_support"][key]
        anchored = support.get("anchored_endpoint_pairs", "—")
        lines.append(f"| {label} | {support['visible_gt_object_frames']} | {support['trusted_detector_gt_object_frames']} | "
                     f"{anchored} | {support['unknown_frames']} | {support['unknown_attribute_frames']} |")
    lines.extend([
        "", "前四组只统计符合登记终点的可信身份配对。缺少唯一可信检测来自共用原生窗口。"
        "原 ID 缺少核验依据的分组来自输入改变且逐帧编码框数相同的窗口。", "",
        f"每组最多展示 {report['cases_per_group']} 例。按 SHA-256 顺序先覆盖不同序列，再用剩余名额展示同序列样例。"
        "以下是各组全量支持及展示数量。", "",
        "| 终点分组 | 合格目标帧 | 支持序列 | 展示案例 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for group, label in GROUP_NAMES.items():
        support = groups[group]
        lines.append(f"| {label} | {support['eligible_cases']} | {support['supporting_sequences']} | {support['selected_cases']} |")
    outside = report["diagnostics"]["trusted_in_pair_outside_endpoint_cohort"]
    if outside:
        lines.extend(["", f"另有 {outside} 个目标帧已有可信配对但超出登记队列，按现有终点规则排除。"])
    lines.extend([
        "", "## 逐帧对照", "",
        "帧序号和共用检测框索引从 0 开始。表中的 ID 是本次回放的轨迹编号，新建编号只在所属分支解释。"
        "全帧编码量按实际派发记录计数，等量仅指编码框数。"
        "记忆事件来自各分支日志，按当帧可信检测框或冻结前驱归入案例。"
        "目标未列入可见集合时，遮挡或缺席的具体情况仍待查。"
        "表中仅记录已核实的前驱配对。若原 ID 分配到另一可信配对，则列出对应检测框。"
        "未核验的轨迹去向仍未知。"
        "干预帧的输入一致时，分支记录到当帧为止，后续只展示共用输入。"
        "单例用于定位窗口内的行为和证据缺口，整体方向及其不确定性来自登记效应报告。", "",
    ])
    for group, label in GROUP_NAMES.items():
        if cases := groups[group]["cases"]:
            lines.extend([f"### {label}", ""])
            for case in cases:
                lines.extend(_case(case))
    if not any(groups[group]["cases"] for group in GROUP_NAMES):
        lines.extend(["当前登记终点没有可展示的案例。", ""])
    lines.extend(["## 核对证据", "", "同目录提供完整统计摘要与各展示案例的逐帧字段。[JSON 记录](casebook.json)", ""])
    plan_note = ("回放开始时已记录登记计划摘要。" if bindings["plan_bound_before_replay"]
                 else "登记计划用于核对本次离线分析。")
    lines.extend([plan_note, ""])
    if bindings["cache_proposal_supervision_reverified"]:
        lines.extend(["已使用原始检测缓存、原标注和登记外观索引逐框复核检测监督。", ""])
    for key, label in (
        ("plan_sha256", "登记计划"),
        ("intervention_report_sha256", "干预回放报告"),
        ("frame_witness_sha256", "逐帧见证"),
        ("effect_report_content_sha256", "效应报告内容"),
    ):
        lines.append(f"- {label} SHA-256 `{bindings[key]}`")
    return "\n".join([*lines, ""])
