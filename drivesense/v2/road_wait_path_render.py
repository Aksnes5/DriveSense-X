"""Render the full-population road wait identity paths as Chinese Markdown."""

from .road_wait_case_render import CATEGORY_NAMES, COHORT_NAMES, EFFECT_NAMES, GROUP_NAMES, POLICY_NAMES, _stratum


TERMINAL_NAMES = {
    "same_id": "确认原 ID",
    "confirmed_new_id": "确认新建 ID",
    "different_existing_id": "确认其他已有 ID",
    "tentative": "轨迹待确认",
    "unassigned": "检测框未分配轨迹",
    "below_tracker_threshold": "低于追踪器置信度门槛",
}
TRAJECTORY_NAMES = {
    "never_confirmed": "可核对处始终未确认原 ID",
    "terminal_only": "仅在终点确认原 ID",
    "preserved_after_first": "首次确认后各可核对处均保住原 ID",
    "confirmed_then_lost": "曾确认原 ID，终点未确认",
    "confirmed_again_at_terminal": "曾确认原 ID，中途可核对处未保住，终点确认原 ID",
}
CROP_NAMES = {
    "gained": "仅有界等待编码目标",
    "lost": "仅静态排序编码目标",
    "both": "两分支均编码目标",
    "neither": "两分支均未编码目标",
    "no_unique_link": "干预帧无法核对目标编码",
}
PREFIX_NAMES = {
    "endpoint_only": "干预帧即终点",
    "all_trusted": "前序帧始终可见且有可信关联",
    "coverage_gap": "前序有可见目标缺少可信关联",
    "visibility_gap": "前序目标曾未列入可见集合",
    "both_known_gaps": "前序既有目标未列入可见集合，也有可见时缺可信关联",
    "annotation_unknown": "前序至少一帧标注未知",
}
ORDER_NAMES = {
    "crop_first": "先观察到目标编码差异",
    "same_offset": "同一偏移观察到两种差异",
    "identity_first": "先观察到原 ID 确认差异",
    "crop_only_observed": "仅观察到目标编码差异",
    "identity_only_observed": "仅观察到原 ID 确认差异",
    "neither_observed": "两种差异均未观察到",
}
_PAIR_GROUPS = tuple(GROUP_NAMES)[:4]


def _scope_rows(annotation_support):
    lines = [
        "| 统计范围 | 可见标注目标帧 | 有唯一可信检测的目标帧 | 可信终点配对 | 标签未知帧 | 所选属性未知帧 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (("observed_common", "共用原生窗口"),
                       ("changed_equal_work", "输入改变且逐帧编码框数相同的窗口")):
        counts = annotation_support[key]
        cells = (counts["visible_gt_object_frames"], counts["trusted_detector_gt_object_frames"],
                 counts.get("anchored_endpoint_pairs", "—"), counts["unknown_frames"], counts["unknown_attribute_frames"])
        lines.append(f"| {label} | " + " | ".join(map(str, cells)) + " |")
    return lines


def _group_rows(heading, labels, strata):
    lines = [
        f"| {heading} | 可信配对 | 视频序列 | 仅等待确认 | 仅静态确认 | 两组均确认 | 两组均未确认 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in labels.items():
        row = strata[key]
        cells = (row["pairs"], row["sequences"], *(row["groups"][group] for group in _PAIR_GROUPS))
        lines.append(f"| {label} | " + " | ".join(map(str, cells)) + " |")
    return lines


def _arm_rows(arms, field, names):
    return [
        f"| {label} | {arms['static'][field][key]} | {arms['bounded-wait'][field][key]} |"
        for key, label in names.items()
    ]


def _offset_rows(report):
    arms = report["arms"]
    columns = (arms["static"]["first_same_id_offsets"], arms["bounded-wait"]["first_same_id_offsets"],
               report["first_crop_difference_offsets"], report["first_same_id_difference_offsets"])
    lines = [
        "| 原生帧偏移 | 静态首次确认原 ID | 等待首次确认原 ID | 两组首次目标编码不同 | 两组首次原 ID 确认结果不同 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    offsets = ((str(offset), f"{offset} 帧") for offset in range(report["endpoint"]["offset"] + 1))
    for key, label in (*offsets, ("not_observed", "窗口内未观察到")):
        lines.append(f"| {label} | " + " | ".join(str(column[key]) for column in columns) + " |")
    return lines


def render_path_audit(report):
    """Format verified counts and coverage for one registered road wait endpoint."""
    status, endpoint = report["evidence_status"], report["endpoint"]
    evidence = {
        "SYNTHETIC_CONTRACT_ONLY": "合成序列用于核对统计口径。真实道路结果待验证。",
        "HELD_OUT_DEVELOPMENT_DIAGNOSTIC": "留出开发序列用于登记窗口内的离线诊断。",
    }[status]
    category = CATEGORY_NAMES[endpoint["category"]]
    cohort = COHORT_NAMES[endpoint["cohort"]]
    stratum = _stratum(endpoint.get("annotation_slice", "all"))
    option = f"诊断终点 {report['endpoint_index']}" if report["endpoint_index"] else "主终点"
    continuation = POLICY_NAMES[report["reference_policy"]]
    origins, overall, recurrence = report["origins"], report["overall"], report["identity_recurrence"]
    common = report["annotation_support"]["observed_common"]
    lines = [
        "# 道路目标原 ID 的逐帧轨迹统计", "",
        f"{status} · {report['server_validation']}", "", evidence, "",
        f"本次使用登记{option}，偏移为干预后 {endpoint['offset']} 帧，覆盖{category}、{cohort}和{stratum}。"
        f"静态排序和有界等待从共同追踪状态出发，随访统一采用{continuation}。", "",
        "## 共同输入和统计分母", "",
        "可见标注目标帧来自共同原生输入。可信检测要求检测框与标注目标存在唯一可信关联。"
        "身份比较要求干预帧的实际输入有变化、截至终点的每帧编码框数相等，并能用共同输入核对同一个干预前原 ID。"
        "实际输入可因编码框集合或关联评分接收的缺失原因变化。", "",
        *_scope_rows(report["annotation_support"]), "",
        f"在共用原生窗口中，{common['native_gap_frames']} 个起点因缺帧、"
        f"{common['sequence_tail_frames']} 个因到达片段末尾而无法看到登记终点。"
        "下面的起点统计先判断输入是否变化，再判断随访和配对条件，每个起点只计首个原因。"
        "例如，同一起点既未改变输入又到达序列尾部时，归入未改变输入。", "",
        f"共核对 {origins['all']} 个起点，其中 {origins['contributing']} 个贡献可信终点配对。"
        f"其余起点中，{origins['no_effective_intervention']} 个未改变实际输入，"
        f"{origins['native_gap']} 个遇到原生帧缺口，{origins['sequence_tail']} 个到达序列尾部，"
        f"{origins['unequal_crop_history']} 个逐帧提取量不等，"
        f"{origins['no_trusted_pair_in_stratum']} 个在当前分层内无可信配对，"
        f"{origins['unknown_annotation_context']} 个缺标签或所选属性。", "",
        f"纳入全部合格的 {overall['pairs']} 个终点配对，来自 {overall['sequences']} 段有贡献的视频。"
        "配对按干预起点与目标计数，同一目标可出现在多个相邻窗口。"
        f"登记的序列级效应状态为{EFFECT_NAMES[report['identity_status']]}。", "",
        f"按视频内标注身份计数，共有 {recurrence['distinct_sequence_identities']} 个身份贡献配对。"
        f"其中 {recurrence['repeated_sequence_identities']} 个身份出现在多个窗口，"
        f"单一身份最多贡献 {recurrence['max_windows_per_identity']} 个窗口。"
        f"有 {recurrence['opposite_direction_identities']} 个身份在一个窗口仅由等待分支确认原 ID，"
        "在另一个窗口仅由静态分支确认。", "",
        "下表的确认均指确认干预前的原 ID。", "",
        *_group_rows("登记终点", {"total": "全部可信终点配对"}, {"total": overall}), "",
    ]
    if not overall["pairs"]:
        lines.extend(["当前终点缺少可比较的身份配对，可从上表核对共同检测覆盖和起点排除情况。", ""])
    arms = report["arms"]
    lines.extend([
        "## 两个分支的确认过程", "",
        "以下每列都使用同一批可信终点配对。轨迹依据窗口内有可信配对的偏移。"
        "若首次确认后还有偏移缺少配对，下表保留该观测缺口。"
        "跨目标分配依据原 ID 在其他可信配对中的记录，每个配对窗口最多计一次。", "",
        "| 终点时的状态 | 静态排序 | 有界等待 |",
        "| --- | ---: | ---: |",
        *_arm_rows(arms, "terminal_states", TERMINAL_NAMES), "",
        "| 截至终点的轨迹 | 静态排序 | 有界等待 |",
        "| --- | ---: | ---: |",
        *_arm_rows(arms, "trajectories", TRAJECTORY_NAMES), "",
        "| 窗口内记录 | 静态排序 | 有界等待 |",
        "| --- | ---: | ---: |",
    ])
    for key, label in (("unobserved_after_first_same_id", "首次确认后至少一个偏移缺少配对"),
                       ("prior_id_on_other_pair", "原 ID 曾分给另一可信配对")):
        lines.append(f"| {label} | {arms['static'][key]} | {arms['bounded-wait'][key]} |")
    lines.extend([
        "", "偏移以干预帧为零点。分歧列只计两组都可核对、且发生差异的首次偏移。"
        "可比较偏移上的一致和缺乏可比较观测都可能表现为窗口内未观察到分歧。"
        "实际处理性能须在同配置的有节拍回放中另行测量。", "",
        *_offset_rows(report), "",
        "下表按同一个配对内的首次差异排序。即使未观察到该目标的编码差异，其他目标的编码或送入匹配评分器的输入也可能变化。"
        "这些顺序只描述记录到的差异。", "",
        *_group_rows("首次差异的先后", ORDER_NAMES, report["by_first_difference_order"]), "",
        "## 目标编码和共同输入", "",
        "两张表各自使用同一批终点配对。第一张按干预帧给该目标的外观编码分类。"
        "第二张按终点之前的共同输入分类，存在未知标注时优先列入未知组。"
        "共同输入中的关联缺口可来自多个框争用同一身份、类别空间或监督门槛。", "",
        *_group_rows("干预帧的目标编码", CROP_NAMES, report["by_origin_crop"]), "",
        *_group_rows("终点前的共同输入", PREFIX_NAMES, report["by_prefix_input"]), "",
        "例如，一个行人窗口在遮挡中可缺少可比较记录，重现后才首次确认原 ID。"
        "另一个行人窗口可以在有可信检测的终点确认新建 ID。"
        "结合原配对轨迹阅读这些计数，整体方向仍依据登记的序列级分析。", "",
        "## 核对证据", "",
        f"统计协议为 `{report['protocol']}`。 JSON 保留逐序列计数和两分支的终点状态转移。"
        " [完整 JSON](path-audit.json)", "",
    ])
    bindings = report["bindings"]
    if bindings["plan_bound_before_replay"]:
        lines.extend(["回放开始时已记录登记计划摘要。", ""])
    else:
        lines.extend(["登记计划摘要用于本次离线核对。", ""])
    if bindings["cache_proposal_supervision_reverified"]:
        lines.extend(["已使用原始检测缓存、原标注和登记外观索引逐框复核检测监督。", ""])
    for key, label in (("plan_sha256", "登记计划"), ("intervention_report_sha256", "干预回放报告"),
                       ("frame_witness_sha256", "逐帧见证"), ("effect_report_content_sha256", "效应报告内容")):
        lines.append(f"- {label} SHA-256 `{bindings[key]}`")
    return "\n".join([*lines, ""])
