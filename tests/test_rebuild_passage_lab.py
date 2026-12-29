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
