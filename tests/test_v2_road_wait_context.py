from hashlib import sha256

import pytest

from drivesense.datasets.common import write_json
from drivesense.learning.data import CropSample
from drivesense.v2.observability import BDDObservabilityAudit
from drivesense.v2.road_wait_context import AnnotationContext, PROTOCOL, identity_token, valid_annotation_stratum


def _label(identity, category="pedestrian", box=(0, 0, 4, 4), **attributes):
    return {"id": identity, "category": category, "box2d": dict(zip(("x1", "y1", "x2", "y2"), box, strict=True)),
            "attributes": attributes}


def _frame(ordinal, labels, *, raw_index=None, **attributes):
    return {"name": f"image{ordinal + 1}.jpg", "frameIndex": ordinal + 1 if raw_index is None else raw_index,
            "attributes": attributes, "labels": labels}


def _context(tmp_path, rows, sequence="dev"):
    path = tmp_path / f"{sequence}.json"
    write_json(path, {"frames": rows})
    return path, AnnotationContext({sequence: path})


def _rows(row):
    return {item["identity_sha256"]: (item["category"], set(item["strata"])) for item in row["objects"]}


def test_annotation_strata_use_visible_shared_geometry_and_literal_metadata(tmp_path):
    rows = [_frame(0, [
        _label("small", box=(-1, -1, 4, 4)), _label("large", box=(2, 2, 9, 9)),
        _label("rider", "rider", (30, 10, 41, 29)), _label("bicycle", "bicycle", (30, 10, 41, 29)),
        *[_label(index, "car", (20 * index, 65, 20 * index + 6, 75)) for index in range(4)],
        _label("not-visible", occluded=True), _label("ignored", crowd=True), _label("unsupported", "animal"),
        _label("off-screen", box=(201, 201, 205, 205)),
    ], Scene="  City Intersection  ", TimeOfDay=" NIGHT ")]
    path, context = _context(tmp_path, rows)
    frame = context.frame("dev", 0, 100, 100, frame_name="image1.jpg")
    by_identity = _rows(frame)
    shared = {"all", "dense", "scene:city intersection", "timeofday:night"}
    crop = CropSample("images/track/val/dev/image1.jpg", "dev", "small", 1, .2, (0., 0., 5., 5.), "pedestrian")
    assert len(frame["objects"]) == 8
    assert frame["attributes"] == {"scene": "city intersection", "timeofday": "night"}
    assert by_identity[identity_token(crop.key)] == ("pedestrian", shared | {"small", "same_class_overlap"})
    assert by_identity[identity_token(("dev", "large"))] == ("pedestrian", shared)
    assert by_identity[identity_token(("dev", "rider"))] == ("rider", shared)
    assert by_identity[identity_token(("dev", "bicycle"))] == ("bicycle", shared)
    assert context.current_supervised_identities[identity_token(("dev", "not-visible"))] == "pedestrian"
    assert identity_token(("dev", "not-visible")) not in by_identity
    assert all(item["strata"] == sorted(item["strata"]) for item in frame["objects"])
    assert context.manifest == {"protocol": PROTOCOL, "annotation_sha256": {"dev": sha256(path.read_bytes()).hexdigest()}}
    context.require_complete()


def test_annotation_visibility_censors_unknown_frames_but_retains_known_empty_frames(tmp_path):
    rows = [_frame(0, [_label("a")]), _frame(1, [_label("a", occluded=True), _label("b")]),
            _frame(2, [_label("a"), _label("b")]), _frame(3, None), _frame(4, [_label("a"), _label("c")]),
            _frame(5, [], timeofday="daytime"), _frame(6, [_label("a")], scene="undefined", timeofday="UNKnown")]
    _, context = _context(tmp_path, rows)
    a, b, c = [identity_token(("dev", value)) for value in "abc"]
    first, hidden, returned, unknown, censored, empty, unmarked = [context.frame("dev", i, 100, 100) for i in range(7)]
    assert "first_visible_annotated" not in _rows(first)[a][1]
    assert set(_rows(hidden)) == {b}
    assert "first_visible_annotated" in _rows(hidden)[b][1]
    assert "reappeared_after_annotated_occlusion" in _rows(returned)[a][1]
    assert "reappeared_after_annotated_occlusion" not in _rows(returned)[b][1]
    assert unknown == {"frame_name": "image4.jpg", "width": 100, "height": 100, "status": "unknown", "attributes": {}, "objects": []}
    assert empty["status"] == "known" and not empty["objects"]
    assert empty["attributes"] == {"timeofday": "daytime"} and unmarked["attributes"] == {}
    assert "first_visible_annotated" not in _rows(censored)[c][1]
    assert not any(stratum.startswith(("scene:", "timeofday:", "reappeared")) for stratum in _rows(unmarked)[a][1])
    context.require_complete()


def test_unknown_labels_end_an_explicit_bridge_and_hidden_only_identity_is_first_visible(tmp_path):
    rows = [_frame(0, [_label("seen"), _label("hidden-only", occluded=True)]),
            _frame(1, [_label("seen", occluded=True), _label("hidden-only")]),
            _frame(2, None), _frame(3, [_label("seen")])]
    _, context = _context(tmp_path, rows)
    receipts = [context.frame("dev", index, 100, 100) for index in range(len(rows))]
    hidden_first = _rows(receipts[1])[identity_token(("dev", "hidden-only"))][1]
    seen_after_unknown = _rows(receipts[3])[identity_token(("dev", "seen"))][1]
    assert "first_visible_annotated" in hidden_first
    assert "reappeared_after_annotated_occlusion" not in hidden_first | seen_after_unknown


def test_directed_overlap_threshold_is_inclusive_and_sorting_uses_declared_index(tmp_path):
    rows = [_frame(1, [_label("a", box=(0, 0, 3, 3)), _label("b", box=(2, 2, 5, 5))]), _frame(0, [])]
    _, context = _context(tmp_path, rows)
    assert context.frame("dev", 0, 100, 100, frame_name="image1.jpg")["objects"] == []
    second = context.frame("dev", 1, 100, 100, frame_name="image2.jpg")
    assert len(second["objects"]) == 2
    assert all("same_class_overlap" in item["strata"] for item in second["objects"])
    context.require_complete()


@pytest.mark.parametrize("raw_gap", [False, True])
def test_missing_native_or_source_index_breaks_the_occlusion_bridge(tmp_path, raw_gap):
    _, context = _context(tmp_path, [_frame(0, [_label("a")]), _frame(1, [_label("a", occluded=True)]),
                                      _frame(2, [_label("a")], raw_index=4 if raw_gap else 3)])
    context.frame("dev", 0, 100, 100)
    if raw_gap:
        context.frame("dev", 1, 100, 100)
    resumed = context.frame("dev", 2, 100, 100)
    assert "reappeared_after_annotated_occlusion" not in _rows(resumed)[identity_token(("dev", "a"))][1]
    if raw_gap:
        context.require_complete()
    else:
        with pytest.raises(ValueError, match="did not cover all native frames"):
            context.require_complete()


def test_context_matches_existing_observability_geometry_and_visibility(tmp_path):
    rows = [_frame(0, [_label("a")]), _frame(1, [_label("a", occluded=True), _label("b")]),
            _frame(2, [_label("a"), _label("b", box=(2, 2, 9, 9))], scene="city street", timeofday="night")]
    _, context = _context(tmp_path, rows)
    from_audit = []
    audit = BDDObservabilityAudit({"pedestrian"}, frame_sink=lambda _frame, _replay, _known, entries: from_audit.append(entries))
    for index, raw in enumerate(rows):
        frame = {"sequence": "dev", "index": index, "name": raw["name"], "width": 100, "height": 100}
        audit.consume(raw, {"frame": frame, "replay": {"status": "dropped"}})
        current = context.frame("dev", index, 100, 100, frame_name=raw["name"])
        expected = {identity_token(("dev", entry.identity)): (entry.category, {
            tag for tag in entry.strata if valid_annotation_stratum(tag)}) for entry in from_audit[-1]}
        assert _rows(current) == expected


def test_context_frame_names_scope_completeness_and_annotation_digest(tmp_path):
    source, _ = _context(tmp_path, [_frame(0, [], raw_index=93), _frame(1, [_label("a")], raw_index=94)])
    other, _ = _context(tmp_path, [_frame(0, [])], "dev-2")
    context = AnnotationContext({"dev": source, "dev-2": other})
    with pytest.raises(ValueError, match="outside the registered scope"):
        context.frame("final", 0, 100, 100)
    with pytest.raises(ValueError, match="frame name disagrees"):
        context.frame("dev", 0, 100, 100, frame_name="image2.jpg")
    assert context.frame("dev", 0, 100, 100, frame_name="image1.jpg")["status"] == "known"
    with pytest.raises(ValueError, match="unordered, duplicated"):
        context.frame("dev", 0, 100, 100)
    with pytest.raises(ValueError, match="did not cover"):
        context.require_complete()
    context.frame("dev", 1, 100, 100)
    context.frame("dev-2", 0, 100, 100)
    context.require_complete()
    with pytest.raises(ValueError, match="sequence was revisited"):
        context.frame("dev", 0, 100, 100)

    pinned = AnnotationContext({"dev": source})
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed after hashing"):
        pinned.frame("dev", 0, 100, 100)


def test_supervised_category_is_stable_even_while_a_track_is_occluded(tmp_path):
    _, context = _context(tmp_path, [_frame(0, [_label("a")]), _frame(1, [_label("a", "rider", occluded=True)])])
    context.frame("dev", 0, 100, 100)
    with pytest.raises(ValueError, match="Ground-truth class changed"):
        context.frame("dev", 1, 100, 100)


@pytest.mark.parametrize(("rows", "error"), [
    ([_frame(0, []), _frame(1, [], raw_index=1)], "Duplicate road annotation"),
    ([_frame(1, [], raw_index=1), _frame(0, [], raw_index=2)], "differs from native image names"),
    ([_frame(0, []) | {"videoName": "final"}], "video name differs"),
    ([_frame(0, [_label("a"), _label("a")])], "Duplicate track ID"),
])
def test_annotation_context_rejects_ambiguous_sources(tmp_path, rows, error):
    _, context = _context(tmp_path, rows)
    with pytest.raises(ValueError, match=error):
        context.frame("dev", 0, 100, 100)


@pytest.mark.parametrize("invalid", [None, "intersections", "weather:rainy", "timeofday:Night", "scene:unknown",
                                      "scene:undefined", "scene:", "scene:city\nstreet", "scene: city street"])
def test_annotation_tags_exclude_unspecified_metadata(invalid):
    assert not valid_annotation_stratum(invalid)


def test_identity_tokens_bind_both_sequence_and_a_lossless_track_id():
    assert identity_token(("dev", "1")) == identity_token(["dev", 1])
    assert identity_token(("dev", "1")) != identity_token(("dev", "01"))
    assert identity_token(("dev", "1")) != identity_token(("dev-2", "1"))
    with pytest.raises(ValueError, match="nonempty track ID"):
        identity_token(("dev", True))
