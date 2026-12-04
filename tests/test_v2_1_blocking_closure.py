"""Adversarial counterexample & blocking-defect closure tests (all 18 Section 16 counterexamples + Sections 1-15)."""

import json
import os
from pathlib import Path
import sys
import pytest

from drivesense.datasets.common import json_line, write_json
from drivesense.v2.equal_count_random import sample_common_state_equal_count_random
from scripts.phase0b.acceptance import (
    ENGINEERING_VALIDATED,
    INCONCLUSIVE,
    SCIENTIFIC_FAIL,
    SCIENTIFIC_PASS,
    validate_task_acceptance,
)
from scripts.phase0b.prepare_det_dev_subset import prepare_det_dev_subset, verify_tracks_dev_only
from scripts.phase0b.resolve_server_assets import resolve_server_assets
from scripts.phase0b.run_e08_synthesis import synthesize_e08
from scripts.phase0b.run_phase0b import package_handoff
from scripts.phase0b.watchdog import (
    SingleInstanceLock,
    WatchdogDAGRunner,
    evaluate_gpu_guard,
    get_process_identity,
)
from tests.test_v2_1_phase0b_rehearsal import _make_synthetic_server_root


# ---------------------------------------------------------------------------
# Section 1 (All 7 GPU Protection Scenarios) + Counterexample #3
# ---------------------------------------------------------------------------


def test_section_1_gpu_protection_all_seven_scenarios():
    # 1. GPU occupied by VideoLLaMA2
    g1 = evaluate_gpu_guard(
        {"present": True, "free_mib": 12000, "total_mib": 48000, "utilization_pct": 85,
         "processes": [{"pid": 4242, "used_mib": 34000, "process_name": "python", "cmdline": "python videollama2_train.py"}]},
        min_free_mib=6000, require_exclusive=True,
    )
    assert g1["available"] is False and "FOREIGN" in g1["reason"]

    # 2. GPU util == 0%, BUT foreign project still holds VRAM!
    g2 = evaluate_gpu_guard(
        {"present": True, "free_mib": 20000, "total_mib": 48000, "utilization_pct": 0,
         "processes": [{"pid": 4243, "used_mib": 28000, "process_name": "python3", "cmdline": "python3 other_lab_model.py"}]},
        min_free_mib=6000, require_exclusive=True,
    )
    assert g2["available"] is False and "util=0%" in g2["reason"]

    # 3. Insufficient GPU memory even with no foreign compute process
    g3 = evaluate_gpu_guard(
        {"present": True, "free_mib": 2000, "total_mib": 48000, "utilization_pct": 0, "processes": []},
        min_free_mib=6000, require_exclusive=True,
    )
    assert g3["available"] is False and "INSUFFICIENT_GPU_MEMORY" in g3["reason"]

    # 4. GPU resources recovered (only display process or empty + sufficient VRAM)
    g4 = evaluate_gpu_guard(
        {"present": True, "free_mib": 46000, "total_mib": 48000, "utilization_pct": 0,
         "processes": [{"pid": 100, "used_mib": 120, "process_name": "Xorg", "cmdline": "/usr/lib/xorg/Xorg"}]},
        min_free_mib=6000, require_exclusive=True,
    )
    assert g4["available"] is True

    # 5. GPU query error -> conservative transient block
    g5 = evaluate_gpu_guard({"present": False, "query_error": "NVIDIA-SMI has failed"}, min_free_mib=6000)
    assert g5["available"] is False and g5["permanent"] is False and "GPU_QUERY_ERROR" in g5["reason"]

    # 6. Own concurrent DriveSense executor already running on GPU -> blocked!
    g6 = evaluate_gpu_guard(
        {"present": True, "free_mib": 40000, "total_mib": 48000, "utilization_pct": 10,
         "processes": [{"pid": 7777, "used_mib": 4000, "process_name": "python3", "cmdline": "python3 scripts/phase0b/run_phase0b.py"}]},
        min_free_mib=6000, require_exclusive=True, own_pids={os.getpid()},
    )
    assert g6["available"] is False and g6["reason"] == "OWN_CONCURRENT_EXECUTOR_DETECTED"

    # 7. Device <-> gpu_index mismatch -> permanent block (never runs on wrong GPU!)
    g7 = evaluate_gpu_guard(
        {"present": True, "free_mib": 46000, "total_mib": 48000, "utilization_pct": 0, "processes": []},
        device="cuda:1", gpu_index=0,
    )
    assert g7["available"] is False and g7["permanent"] is True and "GPU_DEVICE_MISMATCH" in g7["reason"]


# ---------------------------------------------------------------------------
# Section 2 (True Single-Lifecycle Unattended Auto-Recovery) — Counterexample #4
# ---------------------------------------------------------------------------


def test_section_2_single_lifecycle_unattended_gpu_recovery_without_second_execute(tmp_path):
    """Single execute() call:
      1) GPU initially occupied by VideoLLaMA2 -> GPU task enters EXTERNAL_BLOCKED_TRANSIENT
      2) Independent CPU task completes immediately
      3) Simulated GPU clears on recheck cycle 2
      4) WITHOUT calling execute() a second time, GPU task & downstream dependent AUTOMATICALLY run & pass!
    """
    out = tmp_path / "single_lifecycle"
    out.mkdir()
    cpu_f, gpu_f, down_f = out / "cpu.json", out / "gpu.json", out / "downstream.json"
    dag_path = out / "dag.json"
    write_json(dag_path, {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "tasks": [
            {"id": "T_gpu", "stage": "E02", "resource": "gpu", "min_free_mib": 6000, "exclusive_gpu": True, "needs": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{gpu_f}').write_text('{{\"ok\": true}}')"],
             "expected_outputs": [str(gpu_f)]},
            {"id": "T_downstream", "stage": "E08", "resource": "cpu", "needs": ["T_gpu"],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{down_f}').write_text('{{\"ok\": true}}')"],
             "expected_outputs": [str(down_f)]},
            {"id": "T_cpu_independent", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{cpu_f}').write_text('{{\"ok\": true}}')"],
             "expected_outputs": [str(cpu_f)]},
        ],
    })

    calls = {"n": 0}
    def evolving_gpu(idx):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {"present": True, "free_mib": 10000, "total_mib": 48000, "utilization_pct": 0,
                    "processes": [{"pid": 5555, "used_mib": 38000, "process_name": "python", "cmdline": "videollama2"}]}
        return {"present": True, "free_mib": 46000, "total_mib": 48000, "utilization_pct": 0, "processes": []}

    runner = WatchdogDAGRunner(
        dag_path, out / "watchdog",
        health_check_seconds=0.05, full_inspection_seconds=0.5, external_recheck_seconds=0.05,
        stall_diagnosis_seconds=0.5, max_retries=0, backoff_seconds=0.02, poll_sleep_seconds=0.02,
        max_external_wait_cycles=5, gpu_snapshot_fn=evolving_gpu,
    )
    # SINGLE execute() call — NO manual restart!
    res = runner.execute()
    assert res["tasks"]["T_cpu_independent"] == SCIENTIFIC_PASS
    assert res["tasks"]["T_gpu"] == SCIENTIFIC_PASS
    assert res["tasks"]["T_downstream"] == SCIENTIFIC_PASS
    assert calls["n"] >= 3
    inspections = json.loads((out / "watchdog/watchdog_state.json").read_text(encoding="utf-8"))["inspections"]
    assert any(ev["kind"] == "external_blocker_recheck_wait" for ev in inspections)


# ---------------------------------------------------------------------------
# Section 3 (True Hung Stall Teardown vs Live Quiet CPU-Bound Task) — Counterexamples #5 & #6
# ---------------------------------------------------------------------------


def test_section_3_hung_stall_teardown_and_live_quiet_cpu_task_not_killed(tmp_path):
    out = tmp_path / "stall_test"
    out.mkdir()
    hung_out = out / "hung.json"
    cpu_out = out / "cpu_busy.json"
    # 1. Truly hung task (sleeps 30s with 0 CPU, 0 I/O, 0 log) -> confirmed stall teardown & isolated FAILED!
    # 2. Quiet CPU-bound task (busy-loops for ~0.4s without printing anything, then writes output) -> NOT killed!
    dag_path = out / "dag.json"
    write_json(dag_path, {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "tasks": [
            {"id": "T_hung", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", "import time; time.sleep(30)"],
             "expected_outputs": [str(hung_out)]},
            {"id": "T_quiet_cpu_busy", "stage": "E01", "resource": "cpu", "needs": [],
             "argv": ["-c", f"import time, pathlib; t=time.monotonic(); x=0\nwhile time.monotonic()-t < 0.45: x += 1\npathlib.Path(r'{cpu_out}').write_text('{{\"ok\": true}}')"],
             "expected_outputs": [str(cpu_out)]},
        ],
    })
    runner = WatchdogDAGRunner(
        dag_path, out / "watchdog",
        health_check_seconds=0.10, full_inspection_seconds=5.0,
        stall_diagnosis_seconds=0.12, stall_confirm_checks=2,
        max_retries=0, backoff_seconds=0.02, poll_sleep_seconds=0.02,
    )
    res = runner.execute()
    assert res["tasks"]["T_hung"] == "FAILED"
    assert (out / "watchdog/stall_diagnostics/T_hung.attempt1.stall.json").is_file()
    assert res["tasks"]["T_quiet_cpu_busy"] == SCIENTIFIC_PASS
    assert cpu_out.is_file()


# ---------------------------------------------------------------------------
# Sections 4 & 5 (Lock, Orphan, Resume Invalidation on Edit/Tamper/Delete) — Counterexamples #7, #8, #9, #10
# ---------------------------------------------------------------------------


def test_sections_4_5_lock_orphan_and_content_addressed_resume_invalidation(tmp_path):
    out = tmp_path / "resume_test"
    out.mkdir()
    inp_a, inp_b = out / "inp_a.txt", out / "inp_b.txt"
    inp_a.write_text("v1", encoding="utf-8")
    inp_b.write_text("v1", encoding="utf-8")
    out_a, out_b, out_c = out / "a.txt", out / "b.txt", out / "c.txt"

    # Counterexample #7: Duplicate launch refused by exclusive SingleInstanceLock
    lock1 = SingleInstanceLock(out / "watchdog")
    lock1.acquire()
    try:
        with pytest.raises(RuntimeError, match="DUPLICATE_INSTANCE_RUNNING"):
            SingleInstanceLock(out / "watchdog").acquire()
    finally:
        lock1.release()

    # Initial clean run of A -> B (dependent) and C (unrelated)
    dag_path = out / "dag.json"
    write_json(dag_path, {
        "protocol": "drivesense-v2_1-phase0b-dag-v3",
        "tasks": [
            {"id": "T_A", "stage": "E01", "resource": "cpu", "needs": [], "input_files": [str(inp_a)],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{out_a}').write_text(pathlib.Path(r'{inp_a}').read_text())"],
             "expected_outputs": [str(out_a)]},
            {"id": "T_B", "stage": "E02", "resource": "cpu", "needs": ["T_A"], "input_files": [],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{out_b}').write_text(pathlib.Path(r'{out_a}').read_text() + '_b')"],
             "expected_outputs": [str(out_b)]},
            {"id": "T_C_unrelated", "stage": "E01", "resource": "cpu", "needs": [], "input_files": [str(inp_b)],
             "argv": ["-c", f"import pathlib; pathlib.Path(r'{out_c}').write_text('c_ok')"],
             "expected_outputs": [str(out_c)]},
        ],
    })
    r1 = WatchdogDAGRunner(dag_path, out / "watchdog", max_retries=0, poll_sleep_seconds=0.02)
    res1 = r1.execute()
    assert all(v == SCIENTIFIC_PASS for v in res1["tasks"].values())
    assert r1.state["tasks"]["T_C_unrelated"]["attempts"] == 1

    # Counterexample #9: Modify input of T_A (e.g. config/seed/checkpoint edit) -> T_A & downstream T_B invalidate and re-run,
    # while UNRELATED T_C_unrelated is safely reused (attempts stays 1)!
    inp_a.write_text("v2_modified", encoding="utf-8")
    r2 = WatchdogDAGRunner(dag_path, out / "watchdog", max_retries=0, poll_sleep_seconds=0.02)
    res2 = r2.execute()
    assert all(v == SCIENTIFIC_PASS for v in res2["tasks"].values())
    assert out_b.read_text(encoding="utf-8") == "v2_modified_b"
    assert r2.state["tasks"]["T_C_unrelated"]["attempts"] == 1

    # Counterexample #10: Tamper output file of T_C_unrelated -> detected via receipt SHA-256 and re-run!
    out_c.write_text("TAMPERED", encoding="utf-8")
    r3 = WatchdogDAGRunner(dag_path, out / "watchdog", max_retries=0, poll_sleep_seconds=0.02)
    r3.execute()
    assert out_c.read_text(encoding="utf-8") == "c_ok"

    # Counterexample #8: Live orphan process in state -> refuses duplicate execution!
    st_file = out / "watchdog/watchdog_state.json"
    st = json.loads(st_file.read_text(encoding="utf-8"))
    my_id = get_process_identity(os.getpid())
    st["tasks"]["T_C_unrelated"].update({"status": "RUNNING", "pid": os.getpid(), "process_start_time": my_id["start_time"]})
    write_json(st_file, st)
    with pytest.raises(RuntimeError, match="ORPHAN_TASK_STILL_RUNNING"):
        WatchdogDAGRunner(dag_path, out / "watchdog", max_retries=0).execute()


# ---------------------------------------------------------------------------
# Sections 6, 8, 10, 11, 12, 13, 14, 15 — Counterexamples #1, #2, #11-#18
# ---------------------------------------------------------------------------


def test_sections_6_8_10_11_12_13_14_15_all_remaining_counterexamples(tmp_path):
    root, paths = _make_synthetic_server_root(tmp_path)

    # Counterexample #1 (Wrong SHA with historical pin enabled) & #2 (Optional checkpoint missing -> per-task gating!)
    # Remove optional value.json; default historical digest contract catches wrong SHAs on dummy checkpoints -> per-task blocked,
    # while E00 & E01A stay READY!
    (root / "runs/v2/value.json").unlink()
    res_pinned = resolve_server_assets(asset_root=root, output_dir=tmp_path / "pinned_out", device="cpu")
    assert res_pinned["historical_digest_contract_used"] is True
    assert res_pinned["assets"]["d1_bce_checkpoint"]["status"] == "ASSET_SHA_MISMATCH"
    assert res_pinned["assets"]["value_checkpoint"]["status"] == "ASSET_MISSING"
    assert "E01A_road_schema" not in res_pinned["blocked_tasks"]  # unaffected task remains READY!

    # Counterexample #11: E00 JUnit XML with all tests skipped & exit 0 -> REJECTED as ENGINEERING_FAILED!
    xml_skip = tmp_path / "all_skipped.xml"
    xml_skip.write_text('<testsuite tests="4" failures="0" errors="0" skipped="4"><testcase name="test_torch"><skipped/></testcase></testsuite>', encoding="utf-8")
    v11 = validate_task_acceptance({"expected_outputs": [str(xml_skip)], "acceptance_spec": {"validator": "e00_pytest", "require_torch_and_trackeval_not_skipped": True}})
    assert v11["engineering_ok"] is False

    # Counterexample #12: JSON exists but required metrics missing -> REJECTED!
    bad_cache_json = tmp_path / "empty_cache.json"
    write_json(bad_cache_json, {"frames_audited": 1, "provenance": {"cache_pin_verified": True}, "overall": {}})
    v12 = validate_task_acceptance({"expected_outputs": [str(bad_cache_json)], "acceptance_spec": {"validator": "e01b_cache_audit"}})
    assert v12["engineering_ok"] is False

    # Counterexample #13: Equal-count random matches exact per-frame reference count (NOT fixed 4!)
    ref_tracks = tmp_path / "ref.tracks.jsonl"
    ref_tracks.write_text("\n".join([
        json_line({"type": "tracks", "version": 1, "manifest": {}}),
        json_line({"frame": {"sequence": "s1", "name": "f0.jpg"},
                   "v2_evidence": {"action": {"actual_crops": [0, 2], "decisions": [[0, "sel"], [1, "skip"], [2, "sel"]]}}}),
        json_line({"frame": {"sequence": "s1", "name": "f1.jpg"},
                   "v2_evidence": {"action": {"actual_crops": [1], "decisions": [[0, "skip"], [1, "sel"]]}}}),
    ]) + "\n", encoding="utf-8")
    eq_rep = sample_common_state_equal_count_random(ref_tracks, seed=19, output=tmp_path / "eq_rand.json")
    assert eq_rep["overall_pairing_mode"] == "COMMON_STATE_STRICT_MATCH"
    assert [f["random_crop_count"] for f in eq_rep["per_frame"]] == [2, 1]  # NOT fixed 4!

    # Counterexample #14: Oracle summary exists but official TrackEval .mot.json missing -> REJECTED!
    v14 = validate_task_acceptance({"expected_outputs": [str(tmp_path / "missing_oracle.mot.json")],
                                    "acceptance_spec": {"validator": "e06_oracle", "oracle_stage": "trackeval"}})
    assert v14["engineering_ok"] is False

    # Counterexample #15: Final split leaked into DET / E00B -> excluded / hard-refused!
    write_json(root / "data/raw/bdd100k/labels/det_20/det_val.json", [
        {"name": "seq_dev_1.jpg", "videoName": "seq_dev_1", "labels": [{"category": "pedestrian", "box2d": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}}]},
        {"name": "seq_fin_1.jpg", "videoName": "seq_fin_1", "labels": [{"category": "pedestrian", "box2d": {"x1": 1, "y1": 1, "x2": 10, "y2": 10}}]},
    ])
    from PIL import Image
    import numpy as np
    for nm in ("seq_dev_1.jpg", "seq_fin_1.jpg"):
        Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(root / f"data/raw/bdd100k/images/100k/val/{nm}")
    sub = prepare_det_dev_subset(
        images_dir=root / "data/raw/bdd100k/images/100k/val",
        annotations_path=root / "data/raw/bdd100k/labels/det_20/det_val.json",
        split_policy_path=paths["policy"], output_dir=tmp_path / "det_sub",
    )
    assert sub["included_count"] == 1 and sub["excluded_final_count"] == 1
    assert not (tmp_path / "det_sub/images/seq_fin_1.jpg").exists()

    leaked_tracks = tmp_path / "leaked_final.tracks.jsonl"
    leaked_tracks.write_text("\n".join([
        json_line({"type": "tracks", "version": 1, "manifest": {}}),
        json_line({"frame": {"sequence": "seq_fin_1", "name": "f0000.jpg"}, "tracks": []}),
    ]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SPLIT_LEAKAGE_REFUSED"):
        verify_tracks_dev_only(leaked_tracks, paths["policy"])

    # Counterexample #16 (Scientific FAIL is ENGINEERING_VALIDATED, no infinite retry) & #18 (single missing arm -> incomplete pair flagged)
    from drivesense.evaluation import build_mot_summary
    arms_root = tmp_path / "e08_arms"
    for aid, hota_h, crops in [("e02-no-appearance-heuristic", 0.25, 0), ("e02-full-heuristic", 0.252, 5000)]:
        d = arms_root / aid
        d.mkdir(parents=True)
        write_json(d / "results.json", [{"case": aid, "status": "passed", "result": {"encoded_crops": crops, "feature_extraction_calls": 0 if crops == 0 else 10, "measurement_mode": "cache_replay"}}])
        m = {
            "pedestrian": {"HOTA": hota_h, "DetA": 0.30, "AssA": 0.20, "MOTA": 0.10, "IDSW": 5, "IDF1": 0.25, "TP": 120, "FP": 30, "FN": 40, "GT_Dets": 160},
            "car": {"HOTA": 0.35, "DetA": 0.40, "AssA": 0.30, "MOTA": 0.25, "IDSW": 5, "IDF1": 0.35, "TP": 600, "FP": 80, "FN": 80, "GT_Dets": 680},
            "HUMAN": {"HOTA": hota_h, "DetA": 0.30, "AssA": 0.20, "MOTA": 0.10, "IDSW": 5, "IDF1": 0.25, "TP": 120, "FP": 30, "FN": 40, "GT_Dets": 160},
            "VEHICLE": {"HOTA": 0.35, "DetA": 0.40, "AssA": 0.30, "MOTA": 0.25, "IDSW": 5, "IDF1": 0.35, "TP": 600, "FP": 80, "FN": 80, "GT_Dets": 680},
            "cls_comb_cls_av": {"HOTA": 0.5 * (hota_h + 0.35), "DetA": 0.35, "AssA": 0.25, "MOTA": 0.175, "IDSW": 10, "IDF1": 0.30, "TP": 720, "FP": 110, "FN": 120, "GT_Dets": 840},
            "cls_comb_det_av": {"HOTA": 0.33 + 0.2 * (hota_h - 0.25), "DetA": 0.38, "AssA": 0.28, "MOTA": 0.22, "IDSW": 10, "IDF1": 0.33, "TP": 720, "FP": 110, "FN": 120, "GT_Dets": 840},
        }
        ps = {f"s{i}": {"HUMAN": {"HOTA": hota_h, "AssA": 0.2, "IDF1": 0.25, "GT_Dets": 32}, "VEHICLE": {"HOTA": 0.35, "GT_Dets": 136}} for i in range(5)}
        write_json(d / f"{aid}.mot.json", {"summary": build_mot_summary(m), "per_sequence": ps})
    audits_dir = tmp_path / "e08_audits"
    audits_dir.mkdir()
    adj = synthesize_e08(arms_root=arms_root, audits_dir=audits_dir,
                         matrix_path=Path("configs/phase0b/matrix.phase0b.json"), output_dir=audits_dir)
    # Full appearance gain is only +0.002 (< +0.010) -> G4 resolves to FAIL!
    assert adj["gates"]["G4"]["verdict"] == "FAIL"
    # Missing E03 arms -> flagged INSUFFICIENT_EVIDENCE_MISSING_ARM without crashing E08!
    assert adj["paired_ab_statistics"]["e03_d1_bce_full"]["status"] == "INSUFFICIENT_EVIDENCE_MISSING_ARM"
    v16 = validate_task_acceptance({"expected_outputs": [str(audits_dir / "e08_scientific_adjudication.json")],
                                    "acceptance_spec": {"validator": "e08_synthesis"}})
    assert v16["engineering_ok"] is True
    assert v16["engineering_status"] == ENGINEERING_VALIDATED
    assert v16["scientific_status"] == SCIENTIFIC_FAIL

    # Counterexample #17: Handoff packager fails closed when required summary is missing, and blocks sensitive keys!
    bad_out = tmp_path / "missing_summary_out"
    bad_out.mkdir()
    with pytest.raises(ValueError, match="HANDOFF_MISSING_REQUIRED_FILES"):
        package_handoff(bad_out, bad_out / "handoff")
    (bad_out / "audits").mkdir()
    write_json(bad_out / "resolved_assets.json", {})
    write_json(bad_out / "phase0b_run_summary.json", {})
    write_json(bad_out / "audits/preflight_cli_and_ab_audit.json", {})
    (bad_out / "secret.json").write_text('{"token": "ghp_1234567890abcdefghijklmnop"}', encoding="utf-8")
    with pytest.raises(ValueError, match="HANDOFF_SENSITIVE_CONTENT_BLOCKED"):
        package_handoff(bad_out, bad_out / "handoff")
