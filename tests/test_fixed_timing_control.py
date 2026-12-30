import pytest

from scripts.smart_transport.fixed_timing_control import GREENS, benchmark, select_green, summarize


def test_ties_favor_shorter_equal_green():
    row = {str(g): {"delay_s": abs(g-22.5)} for g in GREENS}
    choice, scores = select_green([row, row])
    assert choice == 20 and scores[25] == scores[20]
    row["15"]["delay_s"] = float("nan")
    with pytest.raises(ValueError):
        select_green([row])


def test_calibration_and_evaluation_must_be_disjoint(tmp_path):
    with pytest.raises(ValueError):
        benchmark(tmp_path, ["tidal"], 1, range(10, 20), range(19, 29))


def test_selected_control_is_paired_with_passage():
    def row(v):
        return {k: dict(delay_s=x, vehicles=2) for k, x in zip(("fixed", "selected", "passage"), v)}

    result = summarize([row([5, 4, 2]), row([10, 7, 8])], "light")
    assert result["vehicles"] == 4
    assert result["passage_minus_selected"]["delta"] == -.5
    assert result["selected_minus_fixed"]["delta"] == -2.


def test_read_only_evaluation_never_launches_missing_jobs(tmp_path, monkeypatch):
    from scripts.smart_transport import fixed_timing_control as timing
    monkeypatch.setattr(timing, "create_network", lambda *_: pytest.fail("must not simulate"))
    with pytest.raises(FileNotFoundError):
        timing.stage(tmp_path, "fit", [8000], {"light": timing.GRID}, {}, None)
    assert not list(tmp_path.iterdir())
