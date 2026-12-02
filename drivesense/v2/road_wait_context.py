"""Annotation-only road strata for native BDD100K MOT replay frames."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from ..datasets.bdd100k import TRACK_CLASSES, attributes, boxes_for, frame_index as raw_frame_index, indexed
from ..datasets.common import digest_file, file_name, json_line
from ..sources import natural_key
from .observability import _SequenceAudit, _annotation_value, area, overlap


PROTOCOL = "drivesense-road-wait-annotations-v1"
DENSE_COUNT = 8
SMALL_AREA_RATIO = .0025
RELATED_IOA = .25
ANNOTATION_STRATA = frozenset(("all", "dense", "small", "same_class_overlap",
                               "reappeared_after_annotated_occlusion", "first_visible_annotated"))
METADATA_FIELDS = ("scene", "timeofday")
MISSING_ATTRIBUTES = frozenset(("", "unknown", "undefined", "unlabeled", "n/a", "none", "null"))


def valid_annotation_stratum(value):
    """Recognize fixed strata and normalized literal scene/time annotations."""
    if not isinstance(value, str):
        return False
    if value in ANNOTATION_STRATA:
        return True
    field, separator, label = value.partition(":")
    return (separator == ":" and field in METADATA_FIELDS and label not in MISSING_ATTRIBUTES
            and label == label.strip().casefold() and all(char.isprintable() for char in label))


def annotation_population(row, category, annotation_slice):
    """Return visible and trusted identities in one verified population slice."""
    context = row["annotation_context"]
    if context["status"] == "unknown":
        return None, None, Counter(unknown_frames=1)
    field = (annotation_slice or "").partition(":")[0]
    if field in METADATA_FIELDS and field not in context["attributes"]:
        return None, None, Counter(unknown_attribute_frames=1)
    visible = {item["identity_sha256"] for item in context["objects"]
               if (category == "all" or item["category"] == category)
               and (annotation_slice in (None, "all") or annotation_slice in item["strata"])}
    linked = visible.intersection(row["trusted_annotation_identities"])
    return visible, linked, Counter(known_frames=1, visible_gt_object_frames=len(visible), trusted_detector_gt_object_frames=len(linked))


def identity_token(identity):
    """Hash the same sequence/track identity used by the trusted crop index."""
    if not isinstance(identity, (list, tuple)) or len(identity) != 2:
        raise ValueError("An annotation identity requires one sequence and one track ID")
    sequence, track_id = identity
    file_name(sequence, "annotation sequence")
    if type(track_id) not in (int, str) or not str(track_id).strip():
        raise ValueError("An annotation identity requires a nonempty track ID")
    return sha256(json_line([PROTOCOL, sequence, str(track_id)]).encode("utf-8")).hexdigest()


def _annotation_rows(path, sequence, expected_sha256):
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected_sha256:
        raise ValueError(f"Road annotation changed after hashing: {sequence}")
    try:
        decoded = json.loads(contents.decode("utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"Cannot decode road annotation for {sequence}") from exc
    if isinstance(decoded, dict):
        decoded = decoded.get("frames")
    if not isinstance(decoded, list) or not decoded or not all(isinstance(row, dict) for row in decoded):
        raise ValueError(f"Expected nonempty Scalabel frames for {sequence}")

    rows, names, indices = [], set(), set()
    for row in decoded:
        name = file_name(row.get("name"), "road annotation frame name")
        index = raw_frame_index(row)
        if name.casefold() in names or index in indices:
            raise ValueError(f"Duplicate road annotation frame name or index: {sequence}/{name}")
        if row.get("videoName") not in (None, sequence):
            raise ValueError(f"Road annotation video name differs from replay: {sequence}/{name}")
        rows.append((index, name, row))
        names.add(name.casefold())
        indices.add(index)

    rows.sort(key=lambda entry: entry[0])
    by_name = [natural_key(Path(name)) for _, name, _ in rows]
    if any(left >= right for left, right in zip(by_name, by_name[1:])):
        raise ValueError(f"Road annotation index order differs from native image names: {sequence}")
    return rows


class AnnotationContext:
    """Read one registered annotation sequence at a time, independently of tracker state."""

    def __init__(self, paths):
        if not paths:
            raise ValueError("Road annotation context requires at least one scoped sequence")
        self._paths = {file_name(sequence, "road annotation sequence"): Path(path).resolve()
                       for sequence, path in paths.items()}
        if (len({key.casefold() for key in self._paths}) != len(self._paths)
                or len(set(self._paths.values())) != len(self._paths)):
            raise ValueError("Road annotation sources require distinct sequences and files")
        self._digests = {sequence: digest_file(path)["sha256"] for sequence, path in sorted(self._paths.items())}
        self._sequence = None
        self._closed = set()
        self._complete = set()
        self._rows = []
        self._received = 0
        self._state = _SequenceAudit()
        self._previous_raw = None
        self._current_supervised_identities = {}
        self._current_annotation = None

    @classmethod
    def from_directory(cls, directory, sequences):
        paths = indexed(Path(directory), suffixes={".json"}, stems=True)
        names = set(sequences)
        if not names <= paths.keys():
            raise ValueError("Original MOT annotations do not cover the registered road wait scope")
        return cls({name: paths[name] for name in names})

    @property
    def manifest(self):
        return {"protocol": PROTOCOL, "annotation_sha256": dict(self._digests)}

    @property
    def current_supervised_identities(self):
        """Include both visible and explicitly occluded valid MOT identities."""
        return dict(self._current_supervised_identities)

    @property
    def current_annotation(self):
        """The pinned raw frame used for the preceding population calculation."""
        return self._current_annotation

    def _activate(self, sequence):
        if sequence not in self._paths:
            raise ValueError(f"Road annotation requested outside the registered scope: {sequence}")
        if sequence in self._closed:
            raise ValueError(f"Road annotation sequence was revisited: {sequence}")
        rows = _annotation_rows(self._paths[sequence], sequence, self._digests[sequence])
        if self._sequence is not None:
            self._closed.add(self._sequence)
            if self._received == len(self._rows):
                self._complete.add(self._sequence)
        self._sequence = sequence
        self._rows = rows
        self._received = 0
        self._state = _SequenceAudit()
        self._previous_raw = None
        self._current_supervised_identities = {}
        self._current_annotation = None

    def frame(self, sequence, frame_index, width, height, *, frame_name=None):
        """Return the visible annotation population for a zero-based native image ordinal."""
        if (type(frame_index) is not int or frame_index < 0 or type(width) is not int
                or type(height) is not int or min(width, height) < 1):
            raise ValueError("Road annotation frame requires a native ordinal and positive integer dimensions")
        if self._sequence != sequence:
            self._activate(sequence)
        state = self._state
        if frame_index <= state.previous or frame_index >= len(self._rows):
            raise ValueError(f"Road annotation frame is unordered, duplicated or unavailable: {sequence}/{frame_index}")
        raw_index, name, original = self._rows[frame_index]
        if frame_name is not None and frame_name != name:
            raise ValueError(f"Road annotation frame name disagrees with the native input: {sequence}/{frame_index}")

        known = isinstance(original.get("labels"), list)
        valid = boxes_for(original, classes=TRACK_CLASSES, size=(width, height), skipped=Counter(), tracking=True) if known else []
        if any(state.categories.get(box.identity, box.category) != box.category for box in valid):
            raise ValueError(f"Ground-truth class changed within a road track: {sequence}")
        metadata = attributes(original) if known else {}
        base = {"all"}
        frame_attributes = {}
        for field in METADATA_FIELDS:
            value = _annotation_value(metadata, field)
            stratum = f"{field}:{value}"
            if valid_annotation_stratum(stratum):
                base.add(stratum)
                frame_attributes[field] = value

        native_delta = frame_index - state.previous
        if native_delta > 1:
            state.mark_unknown(frame_index - 1)
        if self._previous_raw is not None and raw_index - self._previous_raw > native_delta:
            state.mark_unknown(frame_index)
        state.previous = frame_index
        self._previous_raw = raw_index
        self._received += 1
        self._current_supervised_identities = {}
        self._current_annotation = original
        result = {"frame_name": name, "width": width, "height": height,
                  "status": "known" if known else "unknown", "attributes": frame_attributes, "objects": []}
        if not known:
            state.mark_unknown(frame_index)
            return result

        visible = []
        by_category = defaultdict(list)
        for box in valid:
            state.categories[box.identity] = box.category
            token = identity_token((sequence, box.identity))
            self._current_supervised_identities[token] = box.category
            if box.occluded:
                if box.identity in state.last_visible:
                    state.occluded.add(box.identity)
            else:
                visible.append((token, box))
                by_category[box.category].append(box)
        if len(visible) >= DENSE_COUNT:
            base.add("dense")

        for token, box in sorted(visible, key=lambda item: item[0]):
            strata = set(base)
            kind = state.visibility_kind(box.identity, frame_index)
            if kind in ANNOTATION_STRATA:
                strata.add(kind)
            if area(box.xyxy) / (width * height) <= SMALL_AREA_RATIO:
                strata.add("small")
            if any(other.identity != box.identity and overlap(box.xyxy, other.xyxy) >= RELATED_IOA
                   for other in by_category[box.category]):
                strata.add("same_class_overlap")
            result["objects"].append({"identity_sha256": token, "category": box.category, "strata": sorted(strata)})
            state.last_visible[box.identity] = frame_index
            state.occluded.discard(box.identity)
        return result

    def require_complete(self):
        """Ensure the caller audited every native ordinal in the declared corpus."""
        complete = set(self._complete)
        if self._sequence is not None and self._received == len(self._rows):
            complete.add(self._sequence)
        if missing := sorted(self._paths.keys() - complete):
            raise ValueError(f"Road annotation context did not cover all native frames: {', '.join(missing)}")
