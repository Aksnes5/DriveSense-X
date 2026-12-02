from html import unescape

from drivesense.v2.road_wait_case_render import GROUP_NAMES, render_casebook


def _arm(endpoint, track_id, *, encoded):
    return {
        "encoded_crop_count": 1, "crop_encoded": encoded, "budget_omission": not encoded,
        "wait_promotion": encoded, "revoked_at_dispatch": False, "identity_endpoint": endpoint,
        "tracker_outcome": {"track_id": track_id, "assignment": "matched"},
        "memory_events": [{"track_id": track_id, "action": "pending_committed", "link": "trusted_detection"}] if encoded else [],
        "scorer_missing_reasons": [] if encoded else ["budget"],
    }


def _frame(offset, *, state, branch, name=None, attributes=None):
    return {
        "offset": offset, "frame_index": 10 + offset, "timestamp": 1.25 + offset / 5,
        "frame_name": name or f"road-{10 + offset}.jpg",
        "ground_truth": {"state": state, "strata": ["all", "small"], "attributes": attributes or {}},
        "detector": {"state": "trusted_unique" if state == "visible" else "unknown_ground_truth",
                     "detection_index": 0 if state == "visible" else None, "rows": 3},
        "branch": branch,
    }


def _report(*, evidence="SYNTHETIC_CONTRACT_ONLY"):
    coverage = {"visible_gt_object_frames": 11, "trusted_detector_gt_object_frames": 7,
                "unknown_frames": 2, "unknown_attribute_frames": 3}
    equal = coverage | {"visible_gt_object_frames": 5, "trusted_detector_gt_object_frames": 4,
                        "anchored_endpoint_pairs": 2, "unknown_frames": 1, "unknown_attribute_frames": 0}
    return {
        "evidence_status": evidence, "server_validation": "SERVER_VALIDATION_PENDING", "reference_policy": "static",
        "endpoint": {"offset": 1, "category": "pedestrian", "cohort": "all", "annotation_slice": "small",
                     "min_pairs": 4, "min_sequences": 2, "min_discordant": 1},
        "annotation_support": {"observed_common": coverage, "changed_equal_work": equal},
        "identity_effect": {"status": "insufficient_support", "sequence_balanced_difference_pp": 12.5,
                            "paired_sequence_bootstrap_95_pp": None, "contributing_sequences": 1,
                            "identity": {"pairs": 2, "discordant_pairs": 1},
                            "support_shortfalls": ["pairs", "contributing_sequences"]},
        "bindings": {"plan_bound_before_replay": False, "cache_proposal_supervision_reverified": False}
        | {key: "f" * 64 for key in ("plan_sha256", "intervention_report_sha256", "frame_witness_sha256",
                                    "effect_report_content_sha256")},
        "cases_per_group": 1, "diagnostics": {"trusted_in_pair_outside_endpoint_cohort": 2},
        "groups": {group: {"eligible_cases": 0, "supporting_sequences": 0, "selected_cases": 0, "cases": []}
                   for group in GROUP_NAMES},
    }


def _add_case(report, group, frames, *, sequence="road-01", changed=True):
    report["groups"][group] = {
        "eligible_cases": 2, "supporting_sequences": 1, "selected_cases": 1,
        "cases": [{
            "identity_sha256": "a" * 64, "sequence": sequence, "category": "pedestrian",
            "origin_frame_index": 10, "target_frame_index": 11, "target_offset": 1,
            "current_effective_input_changed": changed,
            "frozen_predecessor": {"track_id": 8, "prior_tracker_gap": False} if changed else None,
            "observed_differences": {"first_linked_crop_difference_offset": 0 if changed else None,
                                     "first_same_predecessor_difference_offset": 1 if changed else None},
            "frames": frames,
        }],
    }


def test_casebook_separates_population_input_clock_and_arm_receipts():
    report = _report()
    report["detector_class_space"] = "bdd"
    origin = {"state": "origin_intervention", "anchored_pair": True, "equal_work_so_far": True,
              "previous_shared_input_without_trusted_detection": False,
              "arms": {"static": _arm("tentative", 3, encoded=False), "bounded-wait": _arm("same_id", 8, encoded=True)}}
    target = origin | {"state": "common_policy_continuation",
                       "arms": origin["arms"] | {"static": _arm("different_id", 3, encoded=False)}}
    target["arms"]["static"]["frozen_id_at_other_pair"] = {"category": "pedestrian", "detection_index": 2, "state": "tentative"}
    _add_case(report, "gained_same_id", [_frame(0, state="visible", branch=origin), _frame(1, state="visible", branch=target)])

    markdown = render_casebook(report)

    assert "SYNTHETIC_CONTRACT_ONLY · SERVER_VALIDATION_PENDING" in markdown
    assert "检测器类别空间为 BDD，已核对原始检测缓存" in markdown
    assert "[JSON 记录](casebook.json)" in markdown
    assert "共用原生窗口 | 11 | 7 | — | 2 | 3 |" in markdown
    assert "输入改变且逐帧编码框数相同的窗口 | 5 | 4 | 2 | 1 | 0 |" in markdown
    assert "仅等待分支确认原 ID | 2 | 1 | 1 |" in markdown
    assert "可信配对、贡献序列不足，区间暂不可估" in markdown
    assert "终点帧 · 11 · 1.45 s · road-11.jpg" in unescape(markdown)
    assert "唯一可信框 #0 / 共用道路类检测框 3 个" in markdown
    assert "预算未分配外观" in markdown
    assert "轨迹 #3 待确认（匹配已有轨迹）" in markdown
    assert "确认其他 ID #3（匹配已有轨迹）" in markdown
    assert markdown.count("原 ID 分配给另一可信配对 · 框 #2（行人，待确认）") == 1
    assert "确认原 ID #8" in markdown
    assert "记忆 · 轨迹 #8 确认写入" in markdown


def test_casebook_escapes_metadata_and_shows_absent_followup_as_absent():
    report = _report(evidence="HELD_OUT_DEVELOPMENT_DIAGNOSTIC")
    raw = "[测试](https://a.example) | <img src=bad> &amp; `] WWW.b.example"
    report["endpoint"]["annotation_slice"] = f"scene:{raw}"
    absent = {"state": "not_materialized", "anchored_pair": None, "equal_work_so_far": None,
              "previous_shared_input_without_trusted_detection": None, "arms": None}
    first = _frame(0, state="unknown", branch=absent, name=raw)
    last = _frame(1, state="visible", branch=absent, attributes={"scene": raw})
    last["detector"] = {"state": "duplicate_matches", "rows": 3, "matched_indices": [0, 2]}
    _add_case(report, "visible_without_trusted_detector", [first, last], sequence=raw, changed=False)

    markdown = render_casebook(report)

    assert "HELD_OUT_DEVELOPMENT_DIAGNOSTIC · SERVER_VALIDATION_PENDING" in markdown
    assert "检测器类别空间待核验" in markdown
    assert "本帧标注未知" in markdown
    assert "多个框映射到同一身份（#0、#2）" in markdown
    assert "无分支随访记录 | 无分支随访记录" in markdown
    assert "检测器漏检" not in markdown
    assert not any(fragment in markdown for fragment in ("[测试](", "https://a.example", "<img", "&amp;", "WWW.b.example"))
    assert raw in unescape(markdown)
    frame_rows = [line for line in markdown.splitlines() if line.startswith(("| 干预帧", "| 终点帧"))]
    assert [row.count("|") for row in frame_rows] == [6, 6]
