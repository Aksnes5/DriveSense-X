from html import unescape

from drivesense.v2.road_wait_path_render import (
    CROP_NAMES,
    ORDER_NAMES,
    PREFIX_NAMES,
    TERMINAL_NAMES,
    TRAJECTORY_NAMES,
    render_path_audit,
)


_GROUPS = ("gained_same_id", "lost_same_id", "kept_same_id_in_both", "lost_same_id_in_both")


def _stratum(counts=(0, 0, 0, 0), sequences=0):
    return {"pairs": sum(counts), "sequences": sequences, "groups": dict(zip(_GROUPS, counts, strict=True))}


def _histogram(zero=0, first=0, second=0, unobserved=0):
    return {"0": zero, "1": first, "2": second, "not_observed": unobserved}


def _arm(terminal, trajectories, seen, *, other=0, gaps=0):
    return {
        "terminal_states": dict(zip(TERMINAL_NAMES, terminal, strict=True)),
        "trajectories": dict(zip(TRAJECTORY_NAMES, trajectories, strict=True)),
        "first_same_id_offsets": seen, "prior_id_on_other_pair": other, "unobserved_after_first_same_id": gaps,
    }


def _report():
    common = {"visible_gt_object_frames": 12, "trusted_detector_gt_object_frames": 7,
              "unknown_frames": 2, "unknown_attribute_frames": 3, "native_gap_frames": 2, "sequence_tail_frames": 4}
    eligible = {"visible_gt_object_frames": 6, "trusted_detector_gt_object_frames": 5,
                "anchored_endpoint_pairs": 4, "unknown_frames": 1, "unknown_attribute_frames": 0}
    return {
        "protocol": "drivesense-road-wait-path-audit-v1",
        "evidence_status": "SYNTHETIC_CONTRACT_ONLY", "server_validation": "SERVER_VALIDATION_PENDING",
        "reference_policy": "bounded-wait", "endpoint_index": 2,
        "endpoint": {"offset": 2, "category": "pedestrian", "cohort": "all", "annotation_slice": "same_class_overlap"},
        "identity_status": "insufficient_support",
        "annotation_support": {"observed_common": common, "changed_equal_work": eligible},
        "origins": {"all": 15, "contributing": 4, "no_effective_intervention": 1, "native_gap": 2, "sequence_tail": 3,
                    "unequal_crop_history": 2, "no_trusted_pair_in_stratum": 1, "unknown_annotation_context": 2},
        "overall": _stratum((1, 0, 1, 2), sequences=3),
        "identity_recurrence": {
            "distinct_sequence_identities": 3, "repeated_sequence_identities": 1, "opposite_direction_identities": 0,
            "max_windows_per_identity": 2, "windows_per_identity": {"1": 2, "2": 1},
        },
        "by_origin_crop": dict.fromkeys(CROP_NAMES, _stratum()) | {
            "gained": _stratum((1, 0, 1, 0), sequences=2), "lost": _stratum((0, 0, 0, 2), sequences=1),
        },
        "by_prefix_input": dict.fromkeys(PREFIX_NAMES, _stratum()) | {
            "visibility_gap": _stratum((1, 0, 0, 0), sequences=1),
            "coverage_gap": _stratum((0, 0, 1, 0), sequences=1),
            "annotation_unknown": _stratum((0, 0, 0, 2), sequences=1),
        },
        "arms": {
            "static": _arm((1, 1, 1, 1, 0, 0), (2, 1, 0, 1, 0), _histogram(1, 0, 1, 2), other=1, gaps=1),
            "bounded-wait": _arm((2, 0, 0, 0, 1, 1), (1, 0, 1, 1, 1), _histogram(3, 0, 0, 1), other=2, gaps=1),
        },
        "first_crop_difference_offsets": _histogram(4),
        "first_same_id_difference_offsets": _histogram(2, 0, 1, 1),
        "by_first_difference_order": dict.fromkeys(ORDER_NAMES, _stratum()) | {
            "crop_first": _stratum((1, 0, 0, 0), sequences=1),
            "same_offset": _stratum((0, 0, 1, 1), sequences=2),
            "crop_only_observed": _stratum((0, 0, 0, 1), sequences=1),
        },
        "bindings": {"plan_bound_before_replay": True, "cache_proposal_supervision_reverified": True}
        | {key: "f" * 64 for key in ("plan_sha256", "intervention_report_sha256", "frame_witness_sha256",
                                    "effect_report_content_sha256")},
    }


def test_path_report_places_coverage_before_pair_counts_and_visible_path_details():
    markdown = render_path_audit(_report())

    assert markdown.startswith("# 道路目标原 ID 的逐帧轨迹统计")
    assert "SYNTHETIC_CONTRACT_ONLY · SERVER_VALIDATION_PENDING" in markdown
    assert "登记诊断终点 2，偏移为干预后 2 帧" in markdown and "随访统一采用有界等待" in markdown
    assert "| 共用原生窗口 | 12 | 7 | — | 2 | 3 |" in markdown
    assert "| 输入改变且逐帧编码框数相同的窗口 | 6 | 5 | 4 | 1 | 0 |" in markdown
    assert "4 个因到达片段末尾而无法看到登记终点" in markdown and "3 个到达序列尾部" in markdown
    assert "既未改变输入又到达序列尾部时，归入未改变输入" in markdown
    assert "共核对 15 个起点，其中 4 个贡献可信终点配对" in markdown
    assert "按视频内标注身份计数，共有 3 个身份贡献配对" in markdown
    assert "其中 1 个身份出现在多个窗口，单一身份最多贡献 2 个窗口" in markdown
    assert "| 全部可信终点配对 | 4 | 3 | 1 | 0 | 1 | 2 |" in markdown
    assert markdown.index("共用原生窗口") < markdown.index("全部可信终点配对") < markdown.index("确认新建 ID")
    assert "| 确认新建 ID | 1 | 0 |" in markdown
    assert "| 确认其他已有 ID | 1 | 0 |" in markdown
    assert "| 曾确认原 ID，中途可核对处未保住，终点确认原 ID | 0 | 1 |" in markdown
    assert "| 首次确认后至少一个偏移缺少配对 | 1 | 1 |" in markdown
    assert "| 原 ID 曾分给另一可信配对 | 1 | 2 |" in markdown
    assert "| 0 帧 | 1 | 3 | 4 | 2 |" in markdown
    assert "| 2 帧 | 1 | 0 | 0 | 1 |" in markdown
    assert "| 窗口内未观察到 | 2 | 1 | 0 | 1 |" in markdown
    assert "| 同一偏移观察到两种差异 | 2 | 2 | 0 | 0 | 1 | 1 |" in markdown
    assert "| 仅观察到目标编码差异 | 1 | 1 | 0 | 0 | 0 | 1 |" in markdown
    assert "其他目标的编码或送入匹配评分器的输入也可能变化" in markdown
    assert "| 仅有界等待编码目标 | 2 | 2 | 1 | 0 | 1 | 0 |" in markdown
    assert "| 前序目标曾未列入可见集合 | 1 | 1 | 1 | 0 | 0 | 0 |" in markdown
    assert "| 前序有可见目标缺少可信关联 | 1 | 1 | 0 | 0 | 1 | 0 |" in markdown
    assert "结束延迟" not in markdown and "%" not in markdown
    assert "回放开始时已记录登记计划摘要" in markdown
    assert "已使用原始检测缓存" in markdown
    assert "[完整 JSON](path-audit.json)" in markdown


def test_zero_pairs_still_report_coverage_and_escape_dynamic_scene_metadata():
    report = _report()
    malicious = "[信号灯](https://x.example) | <img src=bad> &amp; WWW.b.example"
    report["endpoint"] |= {"offset": 0, "category": "rider", "annotation_slice": f"scene:{malicious}"}
    report["evidence_status"] = "HELD_OUT_DEVELOPMENT_DIAGNOSTIC"
    report["reference_policy"] = "static"
    report["overall"] = _stratum()
    report["identity_recurrence"] = dict.fromkeys(("distinct_sequence_identities", "repeated_sequence_identities",
                                                   "opposite_direction_identities", "max_windows_per_identity"), 0)
    report["identity_recurrence"]["windows_per_identity"] = {}
    report["annotation_support"]["changed_equal_work"]["anchored_endpoint_pairs"] = 0
    report["annotation_support"]["observed_common"] |= {"native_gap_frames": 0, "sequence_tail_frames": 0}
    report["origins"] |= {"contributing": 0, "no_trusted_pair_in_stratum": 5, "native_gap": 0, "sequence_tail": 0,
                          "no_effective_intervention": 6}
    report["bindings"] |= {"plan_bound_before_replay": False, "cache_proposal_supervision_reverified": False}
    for strata, names in (("by_origin_crop", CROP_NAMES), ("by_prefix_input", PREFIX_NAMES),
                          ("by_first_difference_order", ORDER_NAMES)):
        report[strata] = dict.fromkeys(names, _stratum())
    empty = {"0": 0, "not_observed": 0}
    report["arms"] = dict.fromkeys(("static", "bounded-wait"), _arm((0,) * 6, (0,) * 5, empty))
    report["first_crop_difference_offsets"] = report["first_same_id_difference_offsets"] = empty

    markdown = render_path_audit(report)

    assert "覆盖骑行者" in markdown and "随访统一采用静态排序" in markdown
    assert "当前终点缺少可比较的身份配对" in markdown
    assert "共有 0 个身份贡献配对" in markdown
    assert "| 全部可信终点配对 | 0 | 0 | 0 | 0 | 0 | 0 |" in markdown
    assert "| 干预帧即终点 | 0 | 0 | 0 | 0 | 0 | 0 |" in markdown
    assert "[信号灯](" not in markdown and "<img" not in markdown and "WWW.b.example" not in markdown
    assert malicious in unescape(markdown)
    assert "回放开始时已记录登记计划摘要" not in markdown and "已使用原始检测缓存" not in markdown


def test_opposite_directions_refer_to_two_windows_for_one_video_identity():
    report = _report()
    report["overall"] = _stratum((1, 1, 1, 1), sequences=3)
    report["identity_recurrence"]["opposite_direction_identities"] = 1
    markdown = render_path_audit(report)
    assert "有 1 个身份在一个窗口仅由等待分支确认原 ID，在另一个窗口仅由静态分支确认" in markdown
