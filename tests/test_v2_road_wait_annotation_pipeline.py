from collections import defaultdict
from copy import deepcopy

from drivesense.datasets.bdd100k import TRACK_CLASSES
from drivesense.datasets.common import atomic_file, digest_file, json_line, read_json, write_json
from drivesense.learning.data import CropSample
from drivesense.learning.detector_supervision import identify_proposals
from drivesense.tracking import Detection
from drivesense.v2.road_wait_effect import audit_road_wait_effect
from drivesense.v2.road_wait_intervention import InterventionTotals
from drivesense.v2.road_wait_lab import export_annotation_wait_lab
from drivesense.v2.road_wait_witness import json_object


def test_annotation_lab_distinguishes_visible_detected_and_identity_supported(tmp_path):
    outputs = export_annotation_wait_lab(tmp_path)
    primary = outputs["primary"]
    assert primary["endpoint"]["annotation_slice"] == "reappeared_after_annotated_occlusion"
    assert (primary["identity"]["gained"], primary["identity"]["lost"]) == (1, 1)
    assert primary["status"] == "sequence_sensitive"
    assert primary["annotation_support"]["observed_common"]["visible_gt_object_frames"] == 2

    by_slice = {(item["endpoint"]["category"], item["endpoint"]["annotation_slice"]): item for item in outputs["diagnostics"]}
    rider = by_slice["rider", "all"]
    assert rider["annotation_support"]["observed_common"]["visible_gt_object_frames"] == 9
    assert rider["annotation_support"]["observed_common"]["trusted_detector_gt_object_frames"] == 0
    assert rider["identity"]["pairs"] == 0 and rider["status"] == "insufficient_support"
    for tag, expected in (("small", 5), ("dense", 4), ("same_class_overlap", 2), ("timeofday:night", 5)):
        result = by_slice["pedestrian", tag]
        assert result["annotation_support"]["observed_common"]["visible_gt_object_frames"] == expected
        assert result["status"] == "insufficient_support"
    assert by_slice["pedestrian", "timeofday:night"]["annotation_support"]["observed_common"]["unknown_attribute_frames"] == 1
    overlap = {(row["left_endpoint_index"], row["right_endpoint_index"]): row for row in outputs["annotation_slice_overlap"]}
    assert overlap[1, 4]["shared_native_visible_gt"] == {
        "left": 5, "right": 5, "shared": 5, "intersection_share_of_union": 1., "identical_nonempty_membership": True,
    }
    assert overlap[1, 2]["shared_native_visible_gt"]["intersection_share_of_union"] == .8
    assert overlap[1, 2]["anchored_endpoint_pairs"]["identical_nonempty_membership"]
    assert overlap[4, 5]["anchored_endpoint_pairs"]["shared"] == 0
    assert all(3 not in key for key in overlap)  # The overlap slice uses a different offset.
    walkthrough = (tmp_path / "wait-effect.md").read_text(encoding="utf-8")
    assert "共用窗口可见 GT" in walkthrough and "完全相同的可信配对" in walkthrough


def test_identical_box_on_wrong_bicycle_class_does_not_support_the_gt_rider():
    box = (5, 5, 15, 25)
    rider = CropSample("images/track/val/street/0000.png", "street", "rider-1", 0, 0, box, "rider")
    bicycle = Detection(box, .95, TRACK_CLASSES.index("bicycle"))
    identities, statuses, counts = identify_proposals([bicycle], [rider], (), .5, .1)
    assert identities == [None] and statuses == ["wrong_class"] and counts["unassigned_ground_truth"] == 1
    detection = Detection(box, .95, TRACK_CLASSES.index("rider"))
    identities, statuses, counts = identify_proposals([detection], [rider], (), .5, .1)
    assert identities == [rider.key] and statuses == ["matched"] and counts["unassigned_ground_truth"] == 0


def test_native_annotation_population_is_invariant_to_no_action_change(tmp_path):
    original = export_annotation_wait_lab(tmp_path)
    source = tmp_path / "wait-effect-input.jsonl"
    report = read_json(tmp_path / "wait-effect-input.json")
    control = tmp_path / "unchanged-witness.jsonl"
    total = InterventionTotals()
    sequences = defaultdict(InterventionTotals)

    with source.open("rb") as witness, atomic_file(control) as output:
        output.write(witness.readline().decode("utf-8"))
        for raw in witness:
            row = json_object(raw)
            if row["kind"] != "origin":
                break
            step = row["steps"][0]
            step["arms"]["bounded-wait"] = deepcopy(step["arms"]["static"])
            for pair in step["identity_pairs"]:
                pair["bounded-wait"] = pair["static"]
                pair["tracker_outcomes"]["bounded-wait"] = deepcopy(pair["tracker_outcomes"]["static"])
            step.update(equal_work_this_frame=True, equal_work_so_far=True)
            row["current_branch_state_sha256"]["bounded-wait"] = row["current_branch_state_sha256"]["static"]
            row.update(steps=[step], current_crop_set_changed=False, current_missing_reason_changed=False,
                       current_effective_input_changed=False)
            total.add(row)
            sequences[row["sequence"]].add(row)
            output.write(json_line(row) + "\n")
        output.write(json_line({"kind": "complete", **total.report()}) + "\n")
    report.update(summary=total.report(), by_sequence={name: ledger.report() for name, ledger in sequences.items()},
                  frame_witness_sha256=digest_file(control)["sha256"])
    control_report = tmp_path / "unchanged-report.json"
    write_json(control_report, report)
    plan = tmp_path / "wait-effect-plan.json"
    paths = tmp_path / "unchanged-paths"
    unchanged = audit_road_wait_effect(plan, digest_file(plan)["sha256"], control_report, control, ground_truth=tmp_path / "labels",
                                       path_audit_dir=paths)
    census = read_json(paths / "path-audit.json")
    assert census["overall"]["pairs"] == 0
    assert census["annotation_support"]["observed_common"] == original["primary"]["annotation_support"]["observed_common"]
    assert census["origins"]["no_effective_intervention"] == census["origins"]["all"]
    left, right = [(item["primary"], *item["diagnostics"]) for item in (original, unchanged)]
    for before, after in zip(left, right, strict=True):
        assert before["annotation_support"]["observed_common"] == after["annotation_support"]["observed_common"]
        assert after["annotation_support"]["changed_equal_work"]["visible_gt_object_frames"] == 0
        assert after["identity"]["pairs"] == 0
    for before, after in zip(original["annotation_slice_overlap"], unchanged["annotation_slice_overlap"], strict=True):
        assert before["shared_native_visible_gt"] == after["shared_native_visible_gt"]
        assert after["anchored_endpoint_pairs"]["intersection_share_of_union"] is None
        assert not after["anchored_endpoint_pairs"]["identical_nonempty_membership"]
