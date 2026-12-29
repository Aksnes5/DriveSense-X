"""Contract and packaging tests for the archived and V4 paired comparisons."""

from pathlib import Path

import pytest

from drivesense.datasets.common import digest_file, read_json, write_json
from scripts.v4_core_gpu_campaign.generate_v4_campaign_report import generate_v4_campaign_assets
from scripts.v4_core_gpu_campaign.mot_comparison import (
    archived, compare_sweep, markdown, recovery_pairs,
)
from scripts.v4_core_gpu_campaign.run_v4_48h_campaign import _recovery_controls, build_v3_baselines_matrix

ROOT = Path(__file__).resolve().parents[1]


def test_archived_comparisons_match_public_document():
    result = archived(ROOT / "research_handoff/v2_1_phase0b_20261204")
    assert result["scope"]["frames"] == 20030
    assert len(result["comparisons"]) == 6
    assert result["comparisons"][0]["delta"]["encoded_crops"] == -36088
    assert result["comparisons"][3]["delta"]["HUMAN_IDSW"] == -63
    assert markdown("DriveSense-X · BDD100K paired comparisons", result) == (
        ROOT / "docs/MOT_COMPARISONS.md").read_text(encoding="utf-8")


def _fixture(tmp_path, appearance=False):
    policy = tmp_path / "policy.json"
    write_json(policy, {"version": 1, "train": ["train"], "development": ["a", "b"], "final": ["sealed"]})
    weights, cache = tmp_path / "model.pt", tmp_path / "cache.jsonl"
    inputs = {str(policy): digest_file(policy)["sha256"], str(weights): "a" * 64, str(cache): "b" * 64}
    runtime = {
        "measurement_mode": "cache_replay", "encoded_crops": 0,
        "source_contract": {"source_kind": "mot", "frames_sha256": "f" * 64},
        "evaluation_scope": {"sequences": ["b", "a"], "role": "development",
                             "policy_sha256": inputs[str(policy)]},
        "frame_counts": {"planned": 12, "processed": 12, "dropped": 0},
        "per_frame_excluding_acquisition_latency": {"count": 12, "p95_ms": 10.5},
    }
    weights.touch()
    cases = build_v3_baselines_matrix(encoder_checkpoint=weights if appearance else None)["cases"]
    arms = list(_recovery_controls(cases))
    if appearance:
        arms.append("drivesense_ambiguity_selective")
    rows = []
    for i, name in enumerate(arms):
        path = tmp_path / f"{name}.json"
        write_json(path, runtime)
        rows.append(dict(arm=name, runtime_path=str(path), HUMAN_HOTA=.2, HUMAN_AssA=.3,
                         VEHICLE_HOTA=.4, encoded_crops=0, HUMAN_IDSW=i, P95_ms=10.5))
    return dict(rows=rows, appearance=appearance, policy=policy, inputs=inputs, weights=weights, cache=cache)


@pytest.mark.parametrize("appearance", [False, True])
def test_sweep_to_compact_handoff(tmp_path, appearance):
    args = _fixture(tmp_path, appearance)
    result = compare_sweep(**args)
    assert len(result["comparisons"]) == (4 if appearance else 2)
    assert result["comparisons"][0]["delta"]["HUMAN_IDSW"] == 1
    assert all("iou55" in ref or ref == "drivesense_ambiguity_selective"
               for _, _, ref in recovery_pairs(appearance))
    summary = tmp_path / "mot_yolo11l_1280/v4_mot_summary.json"
    write_json(summary, {"arms": args["rows"], "recovery": result})
    generate_v4_campaign_assets(v4_dir=tmp_path)
    bundle = tmp_path / "v4_compact_handoff"
    report = bundle / "paper_assets/mot_yolo11l_1280_recovery.md"
    assert "0.45 vs 0.55" in report.read_text(encoding="utf-8")
    entries = read_json(bundle / "HANDOFF_SHA256_MANIFEST.json")["files"]
    assert any(e["file"] == report.relative_to(bundle).as_posix()
               and e["sha256"] == digest_file(report)["sha256"] for e in entries)
    write_json(summary, {"arms": args["rows"]})
    generate_v4_campaign_assets(v4_dir=tmp_path)
    assert not report.exists()


@pytest.mark.parametrize("section,key,value", [
    ("source_contract", "frames_sha256", "d" * 64),
    ("evaluation_scope", "role", "final"),
    ("evaluation_scope", "sequences", ["a", "sealed"]),
    ("frame_counts", "processed", 11),
    ("frame_counts", "dropped", 1),
    ("per_frame_excluding_acquisition_latency", "count", 11),
])
def test_reject_incomparable_runs(tmp_path, section, key, value):
    args = _fixture(tmp_path)
    path = Path(args["rows"][1]["runtime_path"])
    runtime = read_json(path)
    runtime[section][key] = value
    write_json(path, runtime)
    with pytest.raises(ValueError):
        compare_sweep(**args)


def test_reject_wrong_split_even_if_all_arms_match(tmp_path):
    args = _fixture(tmp_path)
    args["inputs"][str(args["policy"])] = "0" * 64
    with pytest.raises(ValueError, match="development split"):
        compare_sweep(**args)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "nan", "stale"])
def test_reject_bad_metric_or_arm(tmp_path, fault):
    args = _fixture(tmp_path)
    rows = args["rows"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "nan":
        rows[1]["HUMAN_AssA"] = float("nan")
    else:
        rows[0]["P95_ms"] = 1
    with pytest.raises(ValueError):
        compare_sweep(**args)
