"""Generate a Chinese casebook from the actual audit pipelines on synthetic track evidence."""

from copy import deepcopy

import pytest

from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.v2.road_casebook import CASEBOOK_PROTOCOL, build_casebook, main
from drivesense.v2.road_compare import compare_roads
from drivesense.v2.road_crop_audit import audit_road_crops
from drivesense.v2.road_episodes import evaluate_road_episodes
from drivesense.v2.road_failure_audit import audit_road_failures
from drivesense.v2.road_service_curve import compare_service_curves
from drivesense.v2.road_wait_lab import export_evidence, run_wait_lab
from test_v2_road_crop_audit import LEFT, MARKED, RIGHT, SEQUENCE, box, encode, fixture, person, write_stream


def _reports(tmp_path, reference_tracks, candidate_tracks, ground_truth, unit, horizon):
    names = ("failure", "curve", "paired", "baseline", "candidate", "baseline-crops", "candidate-crops")
    failure, curve, paired, baseline, candidate, baseline_crops, candidate_crops = (
        tmp_path / f"{name}.json" for name in names
    )
    write_json(failure, audit_road_failures(reference_tracks, candidate_tracks, ground_truth, unit=unit, horizon=horizon,
                                            include_episodes=True))
    write_json(paired, compare_roads(reference_tracks, candidate_tracks, ground_truth, samples=0, service_episodes=True))
    for tracks, report, crops in ((reference_tracks, baseline, baseline_crops), (candidate_tracks, candidate, candidate_crops)):
        evaluate_road_episodes(tracks, ground_truth, report, include_episodes=True)
        audit_road_crops(tracks, ground_truth, crops, include_objects=True)
    compare_service_curves(baseline, candidate, paired, curve, unit=unit, horizons=[horizon])
    return (failure, curve, paired, baseline, candidate), (baseline_crops, candidate_crops)


@pytest.fixture
def evidence(tmp_path):
    def create(unit="service_ms", *, horizon=None, ambiguous=False):
        neighbor = (LEFT[0] + 3, LEFT[1], LEFT[2] + 3, LEFT[3])
        frames = [([person("A"), person("B", neighbor)], [box(), box(10, neighbor)], 20),
                  ([person("A", occluded=True), person("B", neighbor, occluded=True)], [], 20),
                  ([person("A"), person("B", neighbor), person("rider-1", RIGHT, category="rider")],
                   [box(), box(10, LEFT if ambiguous else neighbor)], 20)]
        mode = "paced_replay" if unit == "service_ms" else "offline"
        ground_truth = tmp_path / "labels"
        ground_truth.mkdir()
        header, before, reference_tracks = fixture(ground_truth, frames, mode=mode)
        detector = header["manifest"]["config"]["detector"]
        for ordinal, row in enumerate(before):
            row["rgb_sha256"] = f"{ordinal:064x}"
            row["detector"].update(kind=detector["kind"], resolution=detector["resolution"])
            for item in row["detections"]:
                item["assignment"] = "new" if ordinal == 0 else "matched"
            encode(row, *range(len(row["detections"])))
        write_stream(reference_tracks, header, before)
        after = deepcopy(before)
        after[2]["detections"][0].update(track_id=21, assignment="new")
        encode(after[2], 1, steps=({"index": 0, "status": "hard_limit"},))
        candidate_tracks = tmp_path / "candidate.jsonl"
        write_stream(candidate_tracks, header, after)
        if horizon is None:
            horizon = 100 if unit == "service_ms" else 0
        return _reports(tmp_path, reference_tracks, candidate_tracks, ground_truth, unit, horizon)

    return create


def test_casebook_walks_overlap_crop_evidence_identity_split_and_unsupported_category(evidence, tmp_path, capsys):
    inputs, crops = evidence()
    output = tmp_path / "casebook.md"
    flags = ("failure", "service-curve", "paired-report", "baseline-episodes", "candidate-episodes")
    argv = [item for name, path in zip(flags, inputs, strict=True) for item in (f"--{name}", str(path))]
    main([*argv, "--output", str(output), "--source-origin", "synthetic", "--baseline-crops", str(crops[0]),
          "--candidate-crops", str(crops[1])])
    text = output.read_text(encoding="utf-8")
    assert CASEBOOK_PROTOCOL in capsys.readouterr().out and CASEBOOK_PROTOCOL in text
    assert "SYNTHETIC_CONTRACT_ONLY" in text and "同类目标重叠 | 2" in text
    assert "符合裁剪资格但未编码（及时交付）" in text and "hard&#95;limit" in text
    assert "交付与原 ID 恢复分离 | 1" in text and "分配了新 ID" in text
    assert "类别覆盖缺口 | 1" in text and "检测器不支持此类" in text
    assert "[100.00%, 100.00%]" in text and "原生帧为 2–2" in text
    assert digest_file(inputs[2])["sha256"] in text and digest_file(crops[1])["sha256"] in text
    repeated = build_casebook(*inputs, source_origin="synthetic", baseline_crops=crops[0], candidate_crops=crops[1])
    assert repeated == text
    with pytest.raises(ValueError, match="fresh Markdown"):
        build_casebook(*inputs, output, source_origin="synthetic")


def test_deterministic_native_frame_drilldown_keeps_the_whole_cohort_denominator(evidence):
    inputs, _ = evidence("frames")
    result = build_casebook(*inputs, source_origin="synthetic", sequence=SEQUENCE, gt_id="A", start_frame=2,
                            kind=MARKED, limit=1)
    assert result.count("## 案例 ") == 1 and "的目标 A" in result and "的目标 B" not in result
    assert "观察时限为 0 原生帧" in result and " ms" not in result
    assert "| 2／2 |" in result and "没有提供逐目标裁剪工件" in result
    with pytest.raises(ValueError, match="No annotated episodes"):
        build_casebook(*inputs, source_origin="synthetic", gt_id="unknown")


def test_posthoc_crop_is_withheld_from_a_still_pending_frame(evidence):
    inputs, crops = evidence(horizon=5)
    markdown = build_casebook(*inputs, source_origin="synthetic", candidate_crops=crops[1], gt_id="A")
    assert "观察时限处仍待交付" in markdown
    assert "可提取外观但未编码 | 0" in markdown and "hard&#95;limit" not in markdown
    assert "供帧／完成（ms）" in markdown


def test_ambiguity_does_not_turn_a_matching_crop_into_unique_evidence(evidence):
    inputs, crops = evidence(ambiguous=True)
    markdown = build_casebook(*inputs, source_origin="synthetic", candidate_crops=crops[1])
    assert "归因歧义 | 2" in markdown and "身份歧义" in markdown
    assert "可提取外观但未编码 | 0" in markdown and "[0.00%, 100.00%]" in markdown


def test_incomplete_followup_retains_observed_blocker_and_marks_unknown_endpoint(evidence):
    inputs, crops = evidence(horizon=250)
    markdown = build_casebook(*inputs, source_origin="synthetic", candidate_crops=crops[1], gt_id="A")
    assert "观察不足 | 1" in markdown and "观察不足 | 序列结束" in markdown
    assert "分配了新 ID" in markdown and "[50.00%, 100.00%]" in markdown


def test_public_synthetic_tracker_export_retains_distinct_delivery_stages(tmp_path):
    evidence_dir = tmp_path / "evidence"
    export_evidence(run_wait_lab(), evidence_dir)
    reference, candidate = (evidence_dir / f"{arm}.tracks.jsonl" for arm in ("static", "bounded-wait"))
    inputs, crops = _reports(tmp_path, reference, candidate, evidence_dir / "labels", "service_ms", 400)
    markdown = build_casebook(*inputs, source_origin="synthetic", baseline_crops=crops[0], candidate_crops=crops[1])
    assert "交付时限与丢帧 | 1" in markdown and "共同事件起点 1" in markdown
    assert "帧超时" in markdown and "帧丢弃" in markdown and "观察时限处仍待交付" in markdown
    assert "SYNTHETIC_CONTRACT_ONLY" in markdown


@pytest.mark.parametrize(("tamper", "message"), [
    ("ledger_bytes", "exact paired report and ledger hashes"),
    ("gt", "paired workload and arm orientation"),
    ("failure", "common GT"),
    ("curve", "figures disagree"),
    ("crop", "hashes do not match"),
    ("details", "--include-episodes"),
])
def test_casebook_refuses_mixed_scope_or_contradictory_evidence(evidence, tamper, message):
    inputs, crops = evidence()
    failure, curve, _, baseline, _ = inputs
    if tamper == "ledger_bytes":
        with baseline.open("a", encoding="utf-8") as handle:
            handle.write("\n")
    elif tamper in ("gt", "details", "failure"):
        wrong = read_json(failure)
        if tamper == "gt":
            wrong["annotation_population_sha256"] = "f" * 64
        elif tamper == "details":
            del wrong["episodes"]
        else:
            wrong["episodes"][0]["supported_category"] = False
        write_json(failure, wrong)
    elif tamper == "curve":
        wrong = read_json(curve)
        wrong["curves"][MARKED]["all"]["metrics"]["same_id_recovery"][0]["baseline"]["verified_by_horizon_fraction"] = 0
        write_json(curve, wrong)
    else:
        crops = (crops[1], crops[0])
    with pytest.raises(ValueError, match=message):
        build_casebook(*inputs, source_origin="synthetic", baseline_crops=crops[0], candidate_crops=crops[1])


def test_explicit_synthetic_marker_cannot_be_published_as_recorded(evidence):
    inputs, _ = evidence()
    failure = read_json(inputs[0])
    failure["evidence_status"] = "SYNTHETIC_CONTRACT_ONLY"
    write_json(inputs[0], failure)
    with pytest.raises(ValueError, match="published as synthetic"):
        build_casebook(*inputs, source_origin="recorded")
