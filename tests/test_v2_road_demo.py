"""Synthetic crossing demo contracts. No checkpoint, network, or real clock measurement."""

import json
import subprocess
import sys

from drivesense.v2.road_demo import ROLES, render_markdown, run_demo


def walker_outcome(frame):
    return next(row for row in frame["offline_attribution"]["v2_selective"] if row["label_id"] == "walker-A")


def test_crossing_comparison_reuses_inputs_and_counts_actual_crop_actions():
    report = run_demo()
    assert report == run_demo()
    assert report["evidence_status"] == "SYNTHETIC_CONTRACT_ONLY"
    assert report["research_validation"] == "SERVER_VALIDATION_PENDING"
    assert report["controls"]["timing_source"] == "scripted_shared_across_profiles"
    base, v2 = (report["summary"][role] for role in ROLES)
    assert base["frame_accounting"] == v2["frame_accounting"]
    assert {key: v2["frame_accounting"][key] for key in ("planned", "timely", "timed_out", "dropped")} == {
        "planned": 8, "timely": 6, "timed_out": 1, "dropped": 1,
    }
    assert 0 < v2["encoded_crops"] < base["encoded_crops"]
    for frame in report["frames"]:
        full, selective = (frame["profiles"][role] for role in ROLES)
        assert full["frame"] == selective["frame"]
        assert full["replay"] == selective["replay"]
        for row in (full, selective):
            actual_inputs = [{key: item[key] for key in ("bbox", "class_id", "confidence")} for item in row["detections"]]
            if row["replay"]["status"] == "dropped":
                assert not actual_inputs and frame["detector_input"] is None
            else:
                assert actual_inputs == frame["detector_input"]


def test_runtime_and_offline_meanings_are_separate():
    first, _, occluded, late, dropped, returned, missed, _ = run_demo()["frames"]
    runtime = lambda frame: frame["profiles"]["v2_selective"]["v2_road_events"]
    event_kinds = lambda frame: {item["kind"] for item in runtime(frame)["events"]}
    track_id = walker_outcome(first)["track_id"]
    predicted = next(item for item in runtime(occluded)["track_evidence"] if item["track_id"] == track_id)
    assert predicted["status"] == "predicted" and predicted["current_detection_index"] is None
    assert {item["kind"] for item in predicted["sources"]} >= {"history", "pixel_prediction"}
    assert "walker-A" in occluded["offline_annotations"]["occluded_ids"]
    assert {"occlusion_proxy", "appearance_budget_limited"} <= event_kinds(occluded)
    assert "frame_timeout" in event_kinds(late) and not runtime(late)["delivered_by_deadline"]
    assert walker_outcome(late)["outcome"] == "late_frame"
    assert "frame_dropped" in event_kinds(dropped) and not runtime(dropped)["detections_audited"]
    assert dropped["profiles"]["v2_selective"]["v2_evidence"]["action"] is None
    assert walker_outcome(dropped)["outcome"] == "dropped_frame"
    assert walker_outcome(returned)["track_id"] == track_id
    assert walker_outcome(missed)["outcome"] == "detector_miss"
    assert "detector_miss" not in event_kinds(missed)


def test_cli_writes_utf8_json_and_markdown_is_self_explaining(tmp_path):
    target = tmp_path / "crossing.json"
    subprocess.run([
        sys.executable, "-B", "-m", "drivesense.v2.road_demo", "--format", "json", "--output", str(target),
    ], check=True)
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["protocol"] == "drivesense-synthetic-crossing-demo-v1"
    markdown = render_markdown(payload)
    for label in ("斑马线", "SYNTHETIC_CONTRACT_ONLY", "SERVER_VALIDATION_PENDING",
                  "predicted", "late_frame", "dropped_frame", "detector_miss"):
        assert label in markdown
