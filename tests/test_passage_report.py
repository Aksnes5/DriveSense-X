"""Reject broken comparisons before rendering a paired report."""
from copy import deepcopy
import json

import pytest

from scripts.smart_transport.passage_study import SOURCES, digest, read_row
from scripts.smart_transport.report_passage import (
    markdown, summarize, validate_arm, validate_controls, validate_protocol,
)


def arm():
    return dict(vehicles=4, delay_s=6., ns_s=9., ew_s=5., slow_side_s=9., stopped_s=2.,
                p95_s=12., insertion_s=.5, over60=0., green_ends=10)


def protocol():
    return dict(profiles=["light"], seeds=[10, 11], conditions=["nominal"],
                arms=dict(fixed=None, clear=None, passage=dict(zone_m=25., gap_s=1.)),
                engine="test", source=dict.fromkeys(SOURCES, "example"))


def test_frozen_settings_and_seed_uniqueness():
    p = protocol()
    validate_protocol(p)
    p["arms"]["passage"]["zone_m"] = 20
    with pytest.raises(ValueError):
        validate_protocol(p)
    p = protocol()
    p["seeds"] = [7, 7]
    with pytest.raises(ValueError):
        validate_protocol(p)


@pytest.mark.parametrize("key,value", [
    ("over60", .8), ("vehicles", 5), ("green_ends", 27), ("slow_side_s", 10),
    ("ns_s", 10), ("p95_s", float("nan")), ("insertion_s", 7.),
])
def test_inconsistent_trip_metrics_rejected(key, value):
    row = arm()
    validate_arm(row, 1, 3)
    row[key] = value
    with pytest.raises(ValueError):
        validate_arm(row, 1, 3)


def test_outage_and_unaffected_controls():
    example = dict(arms={a: arm() for a in protocol()["arms"]}, route_sha256="abc")
    group = {k: deepcopy(example) for k in ["nominal", "outage", "miss", "loss", "slow"]}
    group["slow"]["route_sha256"] = "xyz"
    group["loss"]["arms"]["clear"]["delay_s"] = 20
    validate_controls(group)
    for condition, key in [("miss", "clear"), ("loss", "fixed"), ("outage", "passage")]:
        broken = deepcopy(group)
        broken[condition]["arms"][key]["delay_s"] = 10
        with pytest.raises(ValueError):
            validate_controls(broken)


def test_checksum_and_relabeling(tmp_path):
    row = dict(profile="light", seed=10, condition="nominal", protocol="tag", arms={"passage": arm()})
    path = tmp_path / "10.json"
    path.write_text(json.dumps(dict(**row, checksum=digest(row))))
    assert read_row(path, "tag", "nominal", "light", 10, ["passage"]) == row
    with pytest.raises(ValueError):
        read_row(path, "tag", "nominal", "light", 11, ["passage"])
    path.write_text(path.read_text().replace("6.0", "6.1"))
    with pytest.raises(ValueError):
        read_row(path, "tag", "nominal", "light", 10, ["passage"])


def test_negative_difference_favors_passage_and_ties_are_separate():
    p = protocol()
    rows = [{a: arm() for a in p["arms"]} for _ in p["seeds"]]
    rows[0]["passage"]["delay_s"] = 4
    s = summarize(rows, "light")
    assert s["changes"]["clear"]["delay_s"] == dict(delta=-1., low=-2., high=0., wins=1, ties=1)
    md = markdown(dict(protocol=p, trips=8, results={"nominal": {"light": s}}))
    assert "Light demand" in md and "-1.00" in md and "| 1 | 1 |" in md
