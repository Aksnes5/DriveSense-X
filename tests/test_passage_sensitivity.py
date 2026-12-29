from copy import deepcopy

import pytest

from scripts.smart_transport.passage_sensitivity import directional, sensitivity


def test_relative_change_uses_the_same_draws():
    def pair(loss, miss):
        def row(p, c):
            return dict(arms=dict(passage=dict(delay_s=p), clear=dict(delay_s=c), fixed=dict(delay_s=20)))
        return dict(nominal=row(10, 12), loss=row(10+loss, 12+loss), miss=row(10+miss, 12), slow=row(15, 20))

    groups = [pair(-3, 4), pair(3, 2)]
    result = sensitivity(groups, "light")
    assert result["loss"]["relative"]["low"] == result["loss"]["relative"]["high"] == 0.
    assert result["miss"]["relative"]["delta"] == 3.
    assert result["slow"]["relative"]["delta"] == -3.
    bad = deepcopy(groups)
    bad[0]["miss"]["arms"]["clear"]["delay_s"] = 11
    with pytest.raises(ValueError):
        sensitivity(bad, "light")


def test_directional_tradeoff_is_joint_not_marginal():
    def losses(ns, ew):
        return dict(ns_s=ns, ew_s=ew, delay_s=(ns+ew)/2)

    rows = [dict(clear=losses(5, 5), passage=losses(ns, ew), clear25=losses(6, 6),
                 passage25=losses(ns+1, ew+1)) for ns, ew in [(1, 6), (4, 3), (5, 5), (7, 8)]]
    result = directional(rows, "uneven")
    r = result["passage-clear"]
    assert (r["overall"]["wins"], r["both"], r["trade"], r["both_worse"]) == (2, 1, 1, 1)
    assert result["passage25-passage"]["limit_interaction"]["delta"] == 0.
    rows[1]["passage"]["delay_s"] = 7
    with pytest.raises(ValueError):
        directional(rows, "uneven")
