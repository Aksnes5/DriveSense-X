from PIL import Image, ImageDraw
import pytest

from drivesense.datasets.common import read_json, write_json
from drivesense.v2 import road_wait_case_visual as visual
from drivesense.v2.road_wait_lab import export_annotation_wait_lab


SHAPES = {"new-overlap": (80, 320), "returning-static-walker": (80, 320), "returning-waited-walker": (480, 384)}


@pytest.fixture
def teaching_bundle(tmp_path):
    path = tmp_path / "annotation-scenes"
    export_annotation_wait_lab(path)
    return path


def test_teaching_sheet_publishes_deterministic_rgb_png(teaching_bundle):
    output = teaching_bundle / "cases-overview.png"
    first = output.read_bytes()
    with Image.open(output) as image:
        assert image.format == "PNG" and image.mode == "RGB"
        assert image.width >= 1100 and image.height >= 1500
        image.verify()
    output.unlink()
    assert visual.write_synthetic_case_sheet(teaching_bundle, image_shapes=SHAPES) == output
    assert output.read_bytes() == first
    with pytest.raises(ValueError, match="fresh synthetic road wait case sheet"):
        visual.write_synthetic_case_sheet(teaching_bundle, image_shapes=SHAPES)
    assert output.read_bytes() == first


def test_teaching_rows_link_exact_label_geometry_to_selected_receipts(teaching_bundle):
    rows = {case["group"]: (case, locations) for _, case, locations in visual._case_rows(teaching_bundle, SHAPES)}
    assert set(rows) == {"gained_same_id", "lost_same_id", "lost_same_id_in_both", "visible_without_trusted_detector"}

    returning, returning_locations = rows["gained_same_id"]
    gap = returning["frames"][1]
    target = next(box for token, box in returning_locations[1] if token == returning["identity_sha256"])
    assert target.occluded and target.xyxy == (85, 5, 100, 31)
    assert gap["ground_truth"]["state"] == "not_in_visible_population"
    assert gap["detector"]["detection_index"] is None
    assert visual._arm_caption(gap["branch"]["arms"]["bounded-wait"])[1] == "No paired ID receipt"

    rider, rider_locations = rows["visible_without_trusted_detector"]
    for frame, locations in zip(rider["frames"], rider_locations, strict=True):
        target = next(box for token, box in locations if token == rider["identity_sha256"])
        assert target.category == "rider" and target.xyxy == (170, 20, 173, 27)
        assert frame["ground_truth"]["state"] == "visible" and frame["detector"]["detection_index"] is None
    assert rider["frames"][-1]["branch"]["arms"] is None
    assert visual._arm_caption(None) == ("No branch follow-up", "")


def test_explicit_occlusion_is_rendered_as_a_dashed_outline():
    image = Image.new("RGB", (24, 24), "white")
    visual._box_outline(ImageDraw.Draw(image), (2, 2, 18, 18), "black", 2, dashed=True)
    assert image.getpixel((3, 2)) == image.getpixel((11, 2)) == (0, 0, 0)
    assert image.getpixel((8, 2)) == image.getpixel((16, 2)) == (255, 255, 255)


@pytest.mark.parametrize("change,reason", [
    ("role", "requires the synthetic road wait effect"),
    ("witness_digest", "casebooks bound to the same synthetic road wait effect"),
    ("label_bytes", "annotations differ from the verified road wait effect"),
    ("frame_name", "Casebook JSON differs"),
    ("assigned_id", "Casebook JSON differs"),
])
def test_teaching_sheet_rejects_inconsistent_provenance_without_publishing(teaching_bundle, change, reason):
    output = teaching_bundle / "cases-overview.png"
    output.unlink()
    if change == "role":
        path = teaching_bundle / "wait-effect.json"
        artifact = read_json(path)
        artifact["scope"]["role"] = "development"
        write_json(path, artifact)
    elif change == "witness_digest":
        path = teaching_bundle / "casebook" / "casebook.json"
        artifact = read_json(path)
        artifact["bindings"]["frame_witness_sha256"] = "0" * 64
        write_json(path, artifact)
    elif change == "label_bytes":
        path = teaching_bundle / "labels" / "returning-waited-walker.json"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        path = teaching_bundle / "casebook" / "casebook.json"
        artifact = read_json(path)
        frames = artifact["groups"]["gained_same_id"]["cases"][0]["frames"]
        if change == "frame_name":
            frames[-1]["frame_name"] = frames[0]["frame_name"]
        else:
            frames[-1]["branch"]["arms"]["bounded-wait"]["tracker_outcome"]["track_id"] = 9999
        write_json(path, artifact)
    with pytest.raises(ValueError, match=reason):
        visual.write_synthetic_case_sheet(teaching_bundle, image_shapes=SHAPES)
    assert not output.exists()
