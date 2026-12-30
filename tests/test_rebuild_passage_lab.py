from collections import Counter

import pytest

from scripts.smart_transport.rebuild_passage_lab import commands, rebuild


def test_generate_all_shards_without_duplicate_targets(tmp_path):
    evidence = tmp_path / "source data"
    output = tmp_path / "release"
    jobs = list(commands(evidence, output, 2, True))
    assert Counter(j[0] for j in jobs) == {
        "passage_study": 18, "report_passage": 18, "replay_passage": 1,
        "passage_endurance": 4, "report_endurance": 4, "fixed_timing_control": 1,
        "package_passage": 1, "passage_sensitivity": 1,
    }
    targets = [job[job.index("--output")+1] for job in jobs[:-2]]
    assert len(set(targets)) == len(targets)
    assert str(evidence / "check-overload" / "replay.json") in targets
    assert str(evidence / "endurance-balanced" / "endurance") not in targets
    assert [job[0] for job in commands(evidence, output, 2, False)] == ["package_passage", "passage_sensitivity"]
    rebuild(evidence, output, 2, True, True)
    assert not output.exists() and not evidence.exists()


def test_missing_or_overlapping_evidence_fails_before_launch(tmp_path):
    with pytest.raises(ValueError):
        rebuild(tmp_path, tmp_path / "release", 2, False, False)
    with pytest.raises(ValueError):
        list(commands(tmp_path, tmp_path, 0, True))
    with pytest.raises(FileNotFoundError):
        rebuild(tmp_path / "missing", tmp_path / "release", 2, False, False)
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        rebuild(tmp_path / "source", existing, 2, True, False)


def test_failed_release_is_retryable(tmp_path, monkeypatch):
    from pathlib import Path
    from subprocess import CalledProcessError
    from scripts.smart_transport import rebuild_passage_lab as lab

    evidence = tmp_path / "source"
    replay = evidence / "check-overload" / "replay.json"
    replay.parent.mkdir(parents=True)
    replay.write_text("{}")
    output = tmp_path / "lab"

    fail = True

    def fake_run(cmd, **kwargs):
        target = Path(cmd[cmd.index("--output")+1])
        target.mkdir(exist_ok=True)
        (target / "DriveSenseX.html").write_text("partial")
        if fail and cmd[2].endswith("passage_sensitivity"):
            raise CalledProcessError(1, cmd)

    monkeypatch.setattr(lab.subprocess, "run", fake_run)
    with pytest.raises(CalledProcessError):
        rebuild(evidence, output, 1, False, False)
    assert list(tmp_path.iterdir()) == [evidence]
    fail = False
    rebuild(evidence, output, 1, False, False)
    assert (output / "compact.html").exists()
    assert replay.read_text() == "{}"


def test_source_inventory_must_be_complete():
    from scripts.smart_transport.package_passage import check_sources
    with pytest.raises(ValueError):
        check_sources({"source": {}})


def test_archived_and_current_cannot_mix():
    from scripts.smart_transport.package_passage import check_sources, SOURCES, ROOT
    from hashlib import sha256
    current = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES}
    check_sources({"source": current})
    with pytest.raises(ValueError):
        check_sources({"source": dict(current, extra="1"*64)})
    name = "drivesense/smart_transport/signal_control.py"
    with pytest.raises(ValueError):
        check_sources({"source": {**current, name: "0"*64}})
    archived = {**current, name: "c9de8019e9363a9f46afea80f8dc768024bc2879f0ee217af50ae8d1cd8d4ec3"}
    with pytest.raises(ValueError, match="Mixed source"):
        check_sources({"source": current}, shared=archived)


def test_timing_report_must_match_checked_trials(tmp_path, monkeypatch):
    import json
    from scripts.smart_transport import package_passage as package

    timing = tmp_path / "timing"
    timing.mkdir()
    output = tmp_path / "report"
    output.mkdir()
    spec = {"source": {}}
    choice = {"tidal": {"green": 20}}
    scores = {"tidal": {"vehicles": 123}}
    for name, data in [
        ("protocol.json", spec), ("selection.json", choice),
        ("timing_summary.json", dict(protocol=spec, calibration=choice, results=scores)),
    ]:
        (timing / name).write_text(json.dumps(data))
    monkeypatch.setattr(package, "check_sources", lambda *_: None)
    monkeypatch.setattr(package, "timing_protocol", lambda *_: spec)
    monkeypatch.setattr(package, "evaluate", lambda *_: (spec, choice, scores))
    monkeypatch.setattr(package, "timing_markdown", lambda *_: "verified")
    md = timing / "TIMING.md"
    md.write_text("stale")
    with pytest.raises(ValueError, match="Timing report"):
        package.verify_timing(timing, output, {})
    assert not (output / "timing.md").exists()
    assert md.read_text() == "stale"
    md.write_text("verified")
    package.verify_timing(timing, output, {})
    assert (output / "timing.md").read_text() == "verified"
