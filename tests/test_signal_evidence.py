"""Cross-run provenance, bootstrap and exact decision-replay tests."""

from copy import deepcopy
import json

import numpy as np
import pytest

from drivesense.smart_transport.cooperative_signal import QueueChannel
from scripts.smart_transport.replay_signal_decision import explain, replay
from scripts.smart_transport.report_signal_study import (
    build_report, check_paired_channel_runs, export_report, paired_stats, validate_row,
)
from scripts.smart_transport.signal_study import ARMS, run_study
from scripts.smart_transport.visibility_sweep import run_sweep


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    base = tmp_path_factory.mktemp("paired")
    opts = dict(scenarios=("tidal",), seeds=(1000, 1001))
    run_study(base / "main", **opts)
    run_study(base / "loss", **opts, channel=QueueChannel(loss=.5))
    run_sweep(base / "visibility.json", workers=1, **opts)
    return base


def test_full_signal_report_and_controls(study, tmp_path):
    check_paired_channel_runs(study / "main", study / "loss")
    report, records = build_report(study / "main", sweep=study / "visibility.json", bootstrap_draws=100)
    assert len(records) == len(ARMS)*2
    result = report["results"]["tidal"]
    assert result["arms"]["cap4"]["mean_s"] == result["arms"]["exact_clear"]["mean_s"]
    assert result["visibility"]["4"]["vs_four"]["ties"] == 2
    assert result["visibility"]["5"]["pressure_ends"] == 0
    export_report(tmp_path, report, records)
    assert len((tmp_path / "signal_runs.csv").read_text().splitlines()) == 1 + len(records)
    assert "Pressure ends" in (tmp_path / "SIGNAL_STUDY.md").read_text()
    assert json.loads((tmp_path / "signal_summary.json").read_text()) == report


def test_wrong_channel_pairing(study):
    with pytest.raises(ValueError, match="Only per-object loss"):
        check_paired_channel_runs(study / "main", study / "main")


def test_tampered_visibility_sweep(study, tmp_path):
    data = json.loads((study / "visibility.json").read_text())
    path = tmp_path / "sweep.json"
    data["results"][0]["measurements"]["4"]["phase_sha256"] = "different"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="replay disagrees"):
        build_report(study / "main", sweep=path, bootstrap_draws=5)
    data["results"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incomplete visibility"):
        build_report(study / "main", sweep=path, bootstrap_draws=5)


def test_block_censored_or_inconsistent_waits(study):
    row = json.loads((study / "main/tidal/1000.json").read_text())
    row["arms"]["fused"]["cleared"] = False
    with pytest.raises(ValueError, match="censored"):
        validate_row(row)
    row["arms"]["fused"]["cleared"] = True
    row["arms"]["fused"]["mean_s"] += .1
    with pytest.raises(ValueError, match="pooled delay"):
        validate_row(row)


def test_paired_statistics_are_over_seeds():
    # Enumerate the four equally probable paired bootstrap samples.
    indices = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    stats = paired_stats([-2, 0], indices)
    assert stats["delta"] == -1
    assert stats["ties"] == stats["wins"] == 1
    assert stats["low"] == pytest.approx(-1.925)
    assert stats["high"] == pytest.approx(-.075)
    with pytest.raises(ValueError):
        paired_stats([-1, np.nan], indices)


def test_replay_first_decision_and_tampering(study):
    row = replay(study / "main", "tidal", 1000)
    t = row["traces"]
    first = row["first_difference"]
    i = first["step"]
    assert first["difference"] > 4.2
    assert t["fused"]["phase"][:i+1] == t["fused_clear"]["phase"][:i+1]
    assert t["fused"]["phase"][i+1] == "YELLOW"
    assert t["fused_clear"]["phase"][i+1] in ("NS", "EW")
    broken = deepcopy(t)
    broken["fused"]["observed"][0][0] += 1
    with pytest.raises(ValueError, match="before"):
        explain(broken)
    assert explain({"fused": t["fused"], "fused_clear": t["fused"]}) is None
    with pytest.raises(ValueError):
        replay(study / "main", "tidal", 999)
