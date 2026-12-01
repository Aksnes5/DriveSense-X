"""Paced deadline evidence is aligned by frame and guarded by its actual measurement scope."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from drivesense import runtime
from drivesense.core import ExperimentConfig
from drivesense.datasets.common import digest_file, json_line, write_json
from drivesense.tracking import Detection, TrackerConfig
from drivesense.v2 import EVIDENCE_PROTOCOL, PROTOCOL
from drivesense.v2.config import V2Options
from drivesense.v2.deadline_audit import DEADLINE_TRACE_PROTOCOL, audit_deadlines
from drivesense.v2.tracker import V2Tracker
from drivesense.v2.value import ENCODER_COST_SCOPE, CostProfile


def _write(path, header, rows):
    path.write_text("".join(json_line(row) + "\n" for row in [header, *rows]), encoding="utf-8")
    return path


def _row(index, *, finish=None, planning=None, dispatch=None, estimate=None, crops=0):
    offered = index * 200
    started = offered + 3 if finish is not None else None
    status = "dropped" if finish is None else "timely" if finish <= offered + 100 else "late"
    action = None if started is None else {
        "timestamp": index / 5, "reason": "value" if crops else "deadline_exhausted" if dispatch is not None else "baseline",
        "requested_crops": list(range(crops)), "encoded_crops": list(range(crops)),
        "remaining_ms": planning, "dispatch_remaining_ms": dispatch, "estimated_ms": estimate,
    }
    return {
        "frame": {"sequence": "crosswalk", "index": index, "time_seconds": index / 5},
        "rgb_sha256": f"{index:064x}",
        "detector": {"model_sha256": "b" * 64} if started is not None else None,
        "tracks": [], "detections": [],
        "appearance_work": {"encoded_crops": crops},
        "replay": {"status": status, "scheduled_ms": offered, "ready_ms": offered + 1,
                   "started_ms": started, "finished_ms": finish,
                   "reason": "deadline_before_detection" if started is None else None},
        "v2_evidence": {"protocol": EVIDENCE_PROTOCOL, "source_time": index / 5, "action": action},
    }


@pytest.fixture
def recorded(tmp_path):
    profile_path = tmp_path / "cost.json"
    profile = CostProfile("a" * 64, "measured", ((1, 10), (2, 20)), ((1, 24), (2, 24)),
                          ENCODER_COST_SCOPE, "e" * 64)
    write_json(profile_path, profile.to_dict())
    header = {
        "type": "tracks", "version": 1,
        "manifest": {
            "measurement_mode": "paced_replay", "source": {"kind": "mot"}, "run_profile": "learned-association",
            "config": {"run_profile": "learned-association", "frame_stride": 1, "replay_fps": 5,
                       "replay_deadline_ms": 100, "v2": {"trace": True, "reserve_ms": 8, "cost_profile": "cost.json"}},
            "models": {"detector": {"sha256": "b" * 64},
                       "v2_cost_profile": {"sha256": digest_file(profile_path)["sha256"]}},
            "v2": {"v2_protocol": PROTOCOL, "evidence_protocol": EVIDENCE_PROTOCOL, "cost_model_kind": "measured",
                   "cost_model_scope": ENCODER_COST_SCOPE, "cost_capture_sha256": profile.capture_sha256,
                   "deadline_trace_protocol": DEADLINE_TRACE_PROTOCOL},
            "evaluation_scope": {"role": "final", "sequences": ["crosswalk"], "policy_sha256": "c" * 64,
                                 "final_seal_sha256": "d" * 64,
                                 "core_evidence": {"frames_per_sequence": {"crosswalk": 5}}},
        },
    }
    rows = [
        _row(0, finish=65, planning=70, dispatch=60, estimate=20, crops=2),
        _row(1, finish=320, planning=20, dispatch=18, estimate=10, crops=1),
        _row(2, finish=505, planning=12, dispatch=-3, estimate=0),
        _row(3),
        _row(4, finish=822),
    ]
    return header, rows, profile_path


def test_report_uses_global_offered_and_conditional_calibration_denominators(recorded, tmp_path):
    header, rows, profile = recorded
    trace = _write(tmp_path / "track.jsonl", header, rows)
    result = audit_deadlines(trace, cost_profile=profile, include_frames=True)
    assert result["clock_provenance"] == "explicit_paced_cutoff"
    assert result["estimate_provenance"] == "verified_profile_file"
    assert result["input"]["tracks_sha256"] == digest_file(trace)["sha256"]
    assert result["estimate_scope"] == ENCODER_COST_SCOPE
    assert result["cutoff_boundary"] == "runtime_finish_before_v2_recording_and_jsonl_serialization"
    assert result["summary"]["counts"] == {
        "offered": 5, "timely": 2, "late": 2, "dropped": 1, "completed": 4, "positive_crop_completed": 2,
        "with_final_budget_check": 3, "comparable_positive_crop": 2, "estimate_exceeds_remaining_at_check": 0,
        "estimate_fits_at_check": 2, "observed_window_exceeds_profile_plus_reserve": 1,
        "late_despite_estimate_fitting": 1, "late_already_at_final_check": 1, "late_after_final_check": 1,
        "late_without_final_budget_check": 0,
    }
    rates = result["summary"]["rates"]
    assert rates["dropped"]["denominator"] == 5
    assert rates["with_final_budget_check"]["denominator"] == 4
    assert rates["late_despite_estimate_fitting"]["rate"] == .5
    crop_group = result["by_completed_crop_count"]["1"]
    assert "dropped" not in crop_group["counts"] and crop_group["rates"]["late"]["denominator_name"] == "completed"
    assert result["frames"][0]["final_check_ms"] == 40
    assert result["frames"][0]["finish_remaining_ms"] == 35
    assert result["frames"][0]["final_check_to_finish_ms"] == 25
    assert result["frames"][1]["final_check_window_minus_profile_and_reserve_ms"] == 20
    assert result["frames"][2]["finish_remaining_ms"] == -5
    assert "final_check_to_finish_ms" not in result["frames"][3]
    assert result["verified_profile_knots"][-1] == {"maximum_crops": 2, "p95_ms": 20, "samples": 24}


def test_zero_completed_rows_still_report_all_offered_frames(recorded, tmp_path):
    header, _, _ = recorded
    header["manifest"]["evaluation_scope"]["core_evidence"]["frames_per_sequence"]["crosswalk"] = 2
    trace = _write(tmp_path / "track.jsonl", header, [_row(0), _row(1)])
    result = audit_deadlines(trace)
    assert result["summary"]["counts"]["offered"] == 2
    assert result["summary"]["counts"]["completed"] == 0
    assert result["summary"]["rates"]["dropped"]["rate"] == 1
    assert result["summary"]["rates"]["with_final_budget_check"]["rate"] is None
    assert result["by_completed_crop_count"] == {}


def test_legacy_estimates_are_diagnostic_and_capture_cannot_be_replaced(recorded, tmp_path):
    header, rows, profile = recorded
    del header["manifest"]["v2"]["deadline_trace_protocol"]
    trace = _write(tmp_path / "track.jsonl", header, rows)
    result = audit_deadlines(trace)
    assert result["clock_provenance"] == "legacy_paced_cutoff"
    assert result["estimate_provenance"] == "recorded_estimate_only"
    assert "frames" not in result
    profile.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="profile digest"):
        audit_deadlines(trace, cost_profile=profile)


@pytest.mark.parametrize(("change", "error"), [
    ("cache", "native paced"),
    ("marker", "trace clock"),
    ("cadence", "schedule"),
    ("completion", "completion clock"),
    ("out-of-order-budget", "planning budget"),
    ("premature", "outside the processing window"),
    ("crops", "encoded crop evidence"),
    ("detector", "live detector identity"),
    ("dropped", "Dropped frame"),
    ("truncated", "declared evaluation"),
    ("scope", "cost provenance"),
    ("estimate", "compatible profile"),
])
def test_audit_rejects_conflicting_evidence(recorded, tmp_path, change, error):
    header, rows, profile = recorded
    action = rows[0]["v2_evidence"]["action"]
    if change == "cache":
        header["manifest"]["measurement_mode"] = "cache_replay"
    elif change == "marker":
        header["manifest"]["v2"]["deadline_trace_protocol"] = "unknown"
    elif change == "cadence":
        rows[1]["replay"]["scheduled_ms"] = 201
    elif change == "completion":
        rows[0]["replay"]["status"] = "late"
    elif change == "out-of-order-budget":
        action["dispatch_remaining_ms"] = action["remaining_ms"] + 1
    elif change == "premature":
        action["remaining_ms"] = 110
    elif change == "crops":
        rows[0]["appearance_work"]["encoded_crops"] = 0
    elif change == "detector":
        rows[0]["detector"]["model_sha256"] = "f" * 64
    elif change == "dropped":
        rows[3]["replay"]["finished_ms"] = 630
    elif change == "truncated":
        rows.pop()
    elif change == "scope":
        header["manifest"]["config"]["v2"]["reserve_ms"] = 0
    else:
        action["estimated_ms"] = 21
    trace = _write(tmp_path / "track.jsonl", header, rows)
    with pytest.raises(ValueError, match=error):
        audit_deadlines(trace, cost_profile=profile)


def test_real_runtime_records_audit_compatible_clocks_with_mocked_models(tmp_path, monkeypatch):
    import drivesense.v2.tracker as tracker_module

    source = tmp_path / "rgb"
    source.mkdir()
    for index in range(3):
        Image.new("RGB", (48, 32)).save(source / f"{index:03d}.png")
    now = [50.]

    def advance(duration):
        now[0] += duration

    def encode(_rgb, boxes):
        advance(.02)
        return np.asarray([[1., 0.]] * len(boxes), dtype=np.float32)

    class Detector:
        def predict(self, frames, resolution):
            advance(.22 if frames[0].index == 0 else .01)
            return [[Detection((5., 4., 22., 26.), .95, 0)] for _ in frames]

    monkeypatch.setattr(runtime, "perf_counter", lambda: now[0])
    monkeypatch.setattr(runtime, "sleep", advance)
    monkeypatch.setattr(runtime, "create_encoder", lambda _: encode)
    monkeypatch.setattr(tracker_module, "perf_counter", lambda: now[0])
    profile = CostProfile("f" * 64, "synthetic", ((1, 18),), ((1, 1),))
    profile_path = tmp_path / "synthetic-cost.json"
    write_json(profile_path, profile.to_dict())
    options = V2Options(crop_policy="random", trace=True, allow_synthetic_cost=True,
                        cost_profile=str(profile_path), reserve_ms=4.)
    tracker = V2Tracker(TrackerConfig(max_features=1), options=options, cost=profile)
    tracker.expected_cost_signature = profile.signature
    cfg = ExperimentConfig(replay_fps=10, replay_deadline_ms=100, v2=asdict(options))
    output = tmp_path / "tracks.jsonl"
    args = SimpleNamespace(source=str(source), source_kind="sequence", output=output, cache=None, video=None, debug=False)
    actual = runtime.infer(args, cfg, detector_factory=lambda *_: Detector(), tracker=tracker)
    assert dict(actual["frame_counts"]) == {"planned": 3, "processed": 2, "dropped": 1,
                                             "timely": 1, "late": 1, "timeouts": 2}
    with pytest.raises(ValueError, match="allow-synthetic"):
        audit_deadlines(output)
    result = audit_deadlines(output, cost_profile=profile_path, allow_synthetic=True, include_frames=True)
    assert result["evidence_level"] == "demo_or_synthetic"
    assert result["summary"]["counts"]["late_already_at_final_check"] == 1
    assert result["summary"]["counts"]["comparable_positive_crop"] == 1
    assert result["frames"][2]["final_check_to_finish_ms"] == pytest.approx(20.)
