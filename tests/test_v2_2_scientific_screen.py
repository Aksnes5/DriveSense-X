from copy import deepcopy
from importlib.util import find_spec

import pytest

from drivesense.datasets.common import read_json
from drivesense.v2.det_eval import evaluate_coco_protocol_numpy
from scripts.phase0b.prepare_v2_2_detector_first import PLAN
from scripts.phase0b.v22_evidence import screen_pair, strict_read


@pytest.fixture
def data():
    names = [f"dev{x}" for x in range(8)]
    metrics = lambda hota, fp: {"HOTA_HUMAN": hota, "HOTA_VEHICLE": .5, "FP_HUMAN": fp, "GT_Dets_HUMAN": 160}
    arms = [{"official_mot": metrics(hota, fp), "official_pedestrian_ap50": ap}
            for hota, fp, ap in ((.2, 20, .3), (.3, 21, .4))]
    groups = [{name: {"HUMAN": {"HOTA": score, "GT_Dets": 20}} for name in names} for score in (.2, .3)]
    return arms, groups, names, read_json(PLAN)["evaluation"]


@pytest.mark.parametrize("scenario, expected, guard", [
    ("all pass", "PROMISING_DEVELOPMENT_SIGNAL", None),
    ("AP drops", "RETAIN_A0_ON_DEVELOPMENT", "pedestrian_ap50_increased"),
    ("HOTA drops", "RETAIN_A0_ON_DEVELOPMENT", "human_aggregate_hota_increased"),
    ("CI crosses zero", "RETAIN_A0_ON_DEVELOPMENT", "human_sequence_equal_ci_lower_positive"),
    ("VEHICLE drops", "RETAIN_A0_ON_DEVELOPMENT", "vehicle_aggregate_hota_within_limit"),
    ("FP exceeds 5%", "RETAIN_A0_ON_DEVELOPMENT", "human_fp_within_limit"),
    ("missing sequence", "INCONCLUSIVE", None),
    ("nonfinite metric", "INCONCLUSIVE", None),
    ("missing support", "INCONCLUSIVE", None),
    ("empty HUMAN support", "INCONCLUSIVE", None),
    ("real zeros", "PROMISING_DEVELOPMENT_SIGNAL", None),
    ("zero A0 FP", "RETAIN_A0_ON_DEVELOPMENT", "human_fp_within_limit"),
    ("unequal denominators", "INCONCLUSIVE", None),
])
def test_registered_screen_conditions(data, scenario, expected, guard):
    arms, groups, names, spec = deepcopy(data)
    old, new = (row["official_mot"] for row in arms)
    if scenario == "AP drops":
        arms[1]["official_pedestrian_ap50"] = .2
    elif scenario == "HOTA drops":
        new["HOTA_HUMAN"] = .1
    elif scenario == "CI crosses zero":
        for name in names[:4]:
            groups[0][name]["HUMAN"]["HOTA"] = .4
    elif scenario == "VEHICLE drops":
        new["HOTA_VEHICLE"] = .494
    elif scenario == "FP exceeds 5%":
        new["FP_HUMAN"] = 22
    elif scenario == "missing sequence":
        groups[1].pop(names[0])
    elif scenario == "nonfinite metric":
        groups[1][names[0]]["HUMAN"]["HOTA"] = float("nan")
        groups[1][names[1]]["HUMAN"]["HOTA"] = float("inf")
    elif scenario == "missing support":
        groups[1][names[0]]["HUMAN"]["GT_Dets"] = None
    elif scenario == "empty HUMAN support":
        old["GT_Dets_HUMAN"] = new["GT_Dets_HUMAN"] = 0
    elif scenario == "real zeros":
        old["HOTA_HUMAN"] = old["FP_HUMAN"] = new["FP_HUMAN"] = 0
        arms[0]["official_pedestrian_ap50"] = 0
        groups[0][names[0]]["HUMAN"]["HOTA"] = 0
    elif scenario == "zero A0 FP":
        old["FP_HUMAN"], new["FP_HUMAN"] = 0, 1
    elif scenario == "unequal denominators":
        groups[1][names[0]]["HUMAN"]["GT_Dets"] = 19
    report = screen_pair(arms, groups, names, spec)
    assert report["status"] == expected
    if guard:
        assert report["screen_condition_results"][guard] is False
    if scenario == "all pass":
        assert all(report["screen_condition_results"].values())
        assert report["sequence_equal_bootstrap"]["statistic_type"] == "sequence_equal_weight_paired_mean_delta"


def test_duplicate_sequence_key_is_rejected(tmp_path):
    path = tmp_path / "mot.json"
    path.write_text('{"per_sequence":{"dev1":{},"dev1":{}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        strict_read(path)


@pytest.mark.skipif(find_spec("pycocotools") is None, reason="Official pycocotools not installed")
def test_official_single_class_without_predictions_and_without_gt():
    row = {"name": "dev.jpg", "gt": [{"category": "pedestrian", "bbox": (0, 0, 10, 10)}], "predictions": []}
    result = evaluate_coco_protocol_numpy([row], classes=("pedestrian",))
    assert result["official_pycocotools_used"] and result["overall"]["AP50"] == 0.0
    row["gt"] = [{"category": "car", "bbox": (0, 0, 10, 10)}]
    result = evaluate_coco_protocol_numpy([row], classes=("pedestrian",))
    assert result["pycocotools_cross_check"]["pycocotools_official"]["AP50"] is None
