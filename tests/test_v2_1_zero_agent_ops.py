"""Lightweight verification for zero-server-Agent preflight, deterministic failure diagnostics,
OpenSSH remote controller safety, local read-only handoff analyzer, and Section 10 boundaries.
"""

import json
from pathlib import Path

import pytest

from drivesense.datasets.common import write_json
from drivesense.evaluation import build_mot_summary
from scripts.phase0b.acceptance import SCIENTIFIC_PASS, validate_task_acceptance
from scripts.phase0b.analyze_handoff import analyze_handoff_bundle
from scripts.phase0b.remote_ctl import build_remote_command, load_remote_profile
from scripts.phase0b.server_env_check import run_env_preflight
from scripts.phase0b.watchdog import WatchdogDAGRunner, classify_failure


def test_server_env_preflight_sha_disk_and_gpu_warnings(tmp_path):
    # Mismatched expected SHA blocks cleanly
    bad_sha = run_env_preflight(expected_sha="0" * 40, device="cpu", output_dir=tmp_path)
    assert bad_sha["ready"] is False
    assert any("GIT_SHA_MISMATCH" in b for b in bad_sha["blockers"])

    # Occupied GPU by VideoLLaMA2 is a transient WARNING (not a permanent blocker), CPU mode ready
    busy_snap = lambda idx: {
        "present": True, "index": idx, "total_mib": 49140, "free_mib": 3000, "utilization_pct": 0,
        "processes": [{"pid": 99999, "used_mib": 40000, "process_name": "python VideoLLaMA2/run.py"}],
    }
    ok_rep = run_env_preflight(
        asset_root=tmp_path, output_dir=tmp_path, device="cuda:0", min_free_disk_gb=0.01,
        output_json=tmp_path / "env_preflight.json", gpu_snapshot_fn=busy_snap,
    )
    assert ok_rep["ready"] is True
    assert any("TRANSIENT_GPU_OCCUPIED" in w for w in ok_rep["warnings"])
    assert (tmp_path / "env_preflight.json").is_file()


def test_failure_classification_diagnostic_report_and_independent_isolation(tmp_path):
    assert classify_failure("RuntimeError: CUDA out of memory", 1, {})[0] == "CUDA_OOM"
    assert classify_failure("ModuleNotFoundError: No module named 'trackeval'", 1, {})[0] == "MISSING_DEPENDENCY"
    assert classify_failure("urllib.error.URLError: Temporary failure in name resolution", 1, {})[0] == "TRANSIENT_NETWORK"
    assert classify_failure("ValueError: ASSET_SHA_MISMATCH", 1, {})[0] == "ASSET_SHA_MISMATCH"
    assert classify_failure("TypeError: unsupported operand", 1, {})[:2] == ("LOCAL_SOURCE_FIX_REQUIRED", True)

    # Run real DAG with a failing TypeError task, a dependent task, and an independent healthy sibling
    out = tmp_path / "diag_run"
    out.mkdir()
    ok_file = out / "indep.txt"
    dag_file = out / "dag.json"
    write_json(dag_file, {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "tasks": [
            {"id": "T_bug", "stage": "E02", "resource": "cpu", "needs": [],
             "argv": ["-c", "raise TypeError('synthetic_source_bug')"], "expected_outputs": [str(out / "bug.txt")]},
            {"id": "T_down", "stage": "E03", "resource": "cpu", "needs": ["T_bug"],
             "argv": ["-c", "print('should_not_run')"], "expected_outputs": [str(out / "down.txt")]},
            {"id": "T_indep", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{ok_file}').write_text('ok')"],
             "expected_outputs": [str(ok_file)]},
        ],
    })
    runner = WatchdogDAGRunner(dag_file, out / "watchdog", device="cpu", max_retries=0, poll_sleep_seconds=0.02)
    res = runner.execute()
    assert res["tasks"]["T_bug"] == "FAILED"
    assert res["tasks"]["T_down"] == "BLOCKED_BY_DEPENDENCY"
    assert res["tasks"]["T_indep"] == SCIENTIFIC_PASS

    diag_path = out / "watchdog/failure_diagnostics/T_bug.failure.json"
    assert diag_path.is_file()
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["failure_category"] == "LOCAL_SOURCE_FIX_REQUIRED"
    assert diag["local_source_fix_required"] is True
    assert diag["affected_downstream_tasks"] == ["T_down"]
    assert "TypeError: synthetic_source_bug" in diag["traceback_or_log_tail"]
    assert diag["system_resources"]["disk"]["free_gb"] is not None

    # Rich 1800s inspection snapshot includes task counts, resources, receipts, and failure count
    snap = runner._build_full_inspection_snapshot(None, None, 0.0)
    assert snap["task_status_counts"]["FAILED"] == 1
    assert snap["task_status_counts"][SCIENTIFIC_PASS] == 1
    assert snap["failure_diagnostics_count"] == 1
    assert snap["completed_receipts_count"] == 1


def test_remote_ctl_security_and_confirm_gate(tmp_path):
    bad_prof = tmp_path / "bad.json"
    write_json(bad_prof, {"host": "a6000", "password": "secret"})
    with pytest.raises(ValueError, match="SECURITY_REFUSED"):
        load_remote_profile(bad_prof)

    good_prof = tmp_path / "good.json"
    write_json(good_prof, {"host": "a6000", "remote_repo": "/srv/repo", "remote_output_dir": "/srv/out"})
    assert load_remote_profile(good_prof)["host"] == "a6000"

    # Mutating commands MUST be refused without --confirm-remote-exec
    for act in ("preflight", "start", "resume", "stop"):
        with pytest.raises(ValueError, match="REMOTE_EXEC_CONFIRMATION_REQUIRED"):
            build_remote_command(act, host="a6000", remote_repo="/srv/repo", remote_output_dir="/srv/out", remote_asset_root="/srv/data")

    # Read-only commands and confirmed mutating commands produce clean OpenSSH argv (zero live SSH!)
    status_cmd = build_remote_command("status", host="a6000", remote_repo="/srv/repo", remote_output_dir="/srv/out")
    assert status_cmd[0] == "ssh" and "--status" in status_cmd[-1]
    pull_cmd = build_remote_command("pull-handoff", host="a6000", remote_repo="/srv/repo", remote_output_dir="/srv/out", local_dest=tmp_path / "dl")
    assert pull_cmd[0] == "scp" and "handoff_phase0b" in pull_cmd[-2]
    start_cmd = build_remote_command(
        "start", host="a6000", remote_repo="/srv/repo", remote_output_dir="/srv/out",
        remote_asset_root="/srv/data", confirm_remote_exec=True,
    )
    assert "launch_phase0b_linux.sh" in start_cmd[-1] and "--external-recheck-seconds 1800" in start_cmd[-1]


def test_local_handoff_analyzer_and_section10_boundaries(tmp_path):
    # 1. Local read-only handoff analyzer
    handoff = tmp_path / "handoff_phase0b"
    (handoff / "audits").mkdir(parents=True)
    (handoff / "watchdog/failure_diagnostics").mkdir(parents=True)
    write_json(handoff / "phase0b_run_summary.json", {"status": "PARTIAL_OR_BLOCKED"})
    write_json(handoff / "audits/e08_pareto_frontier.json", {
        "frontier_causal_online": ["e02-cap4-uncertainty"],
        "arms": [
            {"arm_id": "e02-no-appearance-heuristic", "HOTA_HUMAN": 0.30, "HOTA_VEHICLE": 0.50, "encoded_crops": 0, "empirical_crop_ratio_vs_full": 0.0, "causal_pareto_status": "PARETO_FRONTIER"},
            {"arm_id": "e02-cap4-uncertainty", "HOTA_HUMAN": 0.38, "HOTA_VEHICLE": 0.50, "encoded_crops": 400, "empirical_crop_ratio_vs_full": 0.40, "causal_pareto_status": "PARETO_FRONTIER"},
        ],
    })
    write_json(handoff / "audits/e08_scientific_adjudication.json", {
        "phase1_decision": "OPTION_C_PARTIAL_SUPPORT",
        "paired_ab_statistics": {},
        "gates": {
            "G1": {"verdict": "PASS", "reason": "ok"}, "G2": {"verdict": "PASS", "reason": "ok"},
            "G3": {"verdict": "INCONCLUSIVE", "reason": "low"}, "G4": {"verdict": "INCONCLUSIVE", "reason": "deferred rand"},
            "G5": {"verdict": "INCONCLUSIVE", "reason": "deferred g5b"}, "G6": {"verdict": "INCONCLUSIVE", "reason": "abstain"},
        },
    })
    write_json(handoff / "watchdog/failure_diagnostics/E07_0.failure.json", {
        "task_id": "E07_0", "failure_category": "ASSET_MISSING", "local_source_fix_required": False,
    })

    # Refuses writing inside handoff_dir (protects raw server artifacts!)
    with pytest.raises(ValueError, match="separate from handoff_dir"):
        analyze_handoff_bundle(handoff, handoff / "sub")

    analysis_out = tmp_path / "local_analysis"
    rec = analyze_handoff_bundle(handoff, analysis_out)
    assert rec["decision_consistent"] is True
    assert rec["arms_count"] == 2
    assert rec["failure_count"] == 1
    assert (analysis_out / "comparison_table.csv").is_file()
    assert b"\r\n" not in (analysis_out / "comparison_table.csv").read_bytes()
    assert (analysis_out / "ablation_deltas.md").is_file()
    assert (analysis_out / "local_analysis_report.md").is_file()

    # 2. Section 10 boundary hardening: partial ordinary classes flagged, and schema-less historical .mot.json rejected by acceptance!
    partial_summary = build_mot_summary({"pedestrian": {"HOTA": 0.2, "IDSW": 1}, "car": {"HOTA": 0.4, "IDSW": 2}})
    assert partial_summary["category_audit"]["ordinary_classes_complete"] is False
    assert len(partial_summary["category_audit"]["missing_ordinary_classes"]) == 6

    hist_arm = tmp_path / "hist_arm"
    hist_arm.mkdir()
    write_json(hist_arm / "results.json", [{"case": "arm_hist", "status": "passed", "result": {"encoded_crops": 10, "feature_extraction_calls": 5}}])
    write_json(hist_arm / "arm_hist.mot.json", {"summary": {"HOTA_HUMAN": 0.2}})  # Missing schema v2!
    v = validate_task_acceptance({
        "expected_outputs": [str(hist_arm / "results.json"), str(hist_arm / "arm_hist.mot.json")],
        "acceptance_spec": {"validator": "tracking_arm", "arm_id": "arm_hist"},
    })
    assert v["engineering_ok"] is False
