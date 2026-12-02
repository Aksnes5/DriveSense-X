"""Draw the selected synthetic road wait cases using only source annotation boxes."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..datasets.bdd100k import TRACK_CLASSES, boxes_for
from ..datasets.common import atomic_file, file_name, json_line, read_json
from .road_wait_cases import GROUPS
from .road_wait_context import identity_token
from .road_wait_effect import CASEBOOK_PROTOCOL, EFFECT_PROTOCOL, audit_road_wait_effect
from .road_wait_intervention import POLICIES
from .road_wait_witness import SYNTHETIC


_BOOKS = (
    ("casebook", "Reappearance after occlusion", "pedestrian", "reappeared_after_annotated_occlusion"),
    ("overlap-casebook", "Overlapping pedestrians", "pedestrian", "same_class_overlap"),
    ("rider-casebook", "Rider coverage", "rider", "all"),
)
_OUTCOMES = dict(zip(GROUPS, (
    "Waiting branch retains the original ID", "Static branch retains the original ID", "Both branches retain the original ID",
    "Neither branch retains the original ID", "Visible label without a unique trusted detection", "Trusted detection without a frozen predecessor",
), strict=True))
_TARGET = "#b64926"
_OTHER = "#52758a"
_INK = "#142a3d"
_MUTED = "#445f70"
_PANEL = "#f2f6fa"


def _labels(directory, sequence, image_shapes, digests):
    sequence = file_name(sequence, "synthetic teaching sequence")
    height, width = image_shapes[sequence]
    if not all(type(value) is int and value > 0 for value in (height, width)):
        raise ValueError("Synthetic annotation image dimensions must be positive integers")
    raw = (directory / "labels" / f"{sequence}.json").read_bytes()
    if sha256(raw).hexdigest() != digests[sequence]:
        raise ValueError("Synthetic teaching annotations differ from the verified road wait effect")
    frames = {}
    for frame in json.loads(raw):
        name = file_name(frame["name"], "synthetic teaching frame")
        boxes = boxes_for(frame, classes=TRACK_CLASSES, size=(width, height), skipped=Counter(), tracking=True)
        frames[name] = [(identity_token((sequence, box.identity)), box) for box in boxes]
    return frames


def _case_rows(directory, image_shapes):
    effect = read_json(directory / "wait-effect.json")
    if (effect["protocol"] != EFFECT_PROTOCOL or effect["scope"]["role"] != "synthetic"
            or effect["evidence_status"] != SYNTHETIC or effect["server_validation"] != "SERVER_VALIDATION_PENDING"):
        raise ValueError("The teaching sheet requires the synthetic road wait effect")
    annotation = effect["annotation_context"]
    if sha256(json_line(annotation).encode("utf-8")).hexdigest() != effect["comparison"]["annotation_context_sha256"]:
        raise ValueError("The synthetic teaching label manifest differs from the registered annotation context")
    digest = sha256(json_line(effect).encode("utf-8")).hexdigest()
    endpoints = (effect["primary"], *effect["diagnostics"])
    label_frames, rows = {}, []
    for folder, topic, category, stratum in _BOOKS:
        book_directory = directory / folder
        book_path = book_directory / "casebook.json"
        book_bytes = book_path.read_bytes()
        book = json.loads(book_bytes)
        bindings = book["bindings"]
        if (book["protocol"] != CASEBOOK_PROTOCOL or book["scope"] != effect["scope"]
                or book["evidence_status"] != SYNTHETIC or book["server_validation"] != effect["server_validation"]
                or bindings["effect_report_content_sha256"] != digest
                or any(bindings[key] != effect[key] for key in ("plan_sha256", "frame_witness_sha256", "intervention_report_sha256"))):
            raise ValueError("The teaching sheet requires casebooks bound to the same synthetic road wait effect")
        index = book["endpoint_index"]
        endpoint = book["endpoint"]
        if (type(index) is not int or not 0 <= index < len(endpoints) or endpoint != endpoints[index]["endpoint"]
                or (endpoint["category"], endpoint.get("annotation_slice", "all")) != (category, stratum)):
            raise ValueError("The synthetic teaching casebook does not match its registered endpoint")
        for group in GROUPS:
            cases = book["groups"][group]["cases"]
            if not cases:
                continue
            # One registered example per group keeps the overview readable.
            case = cases[0]
            sequence, target = case["sequence"], case["identity_sha256"]
            frames = case["frames"]
            if (case["group"] != group or case["category"] != category or sequence not in effect["scope"]["sequences"]
                    or len(frames) != endpoint["offset"] + 1):
                raise ValueError("Invalid synthetic teaching case or frame chronology")
            if sequence not in label_frames:
                label_frames[sequence] = _labels(directory, sequence, image_shapes, annotation["annotation_sha256"])
            locations = [label_frames[sequence][frame["frame_name"]] for frame in frames]
            for frame, boxes in zip(frames, locations, strict=True):
                target_box = next((box for token, box in boxes if token == target), None)
                if ((target_box is not None and target_box.category != category)
                        or (frame["ground_truth"]["state"] == "visible") != (target_box is not None and not target_box.occluded)):
                    raise ValueError("Synthetic teaching case visibility disagrees with the verified annotation boxes")
            rows.append((topic, case, locations))
        checked = audit_road_wait_effect(directory / "wait-effect-plan.json", effect["plan_sha256"],
                                         directory / "wait-effect-input.json", directory / "wait-effect-input.jsonl",
                                         ground_truth=directory / "labels", check_casebook_dir=book_directory,
                                         case_endpoint=index, cases_per_group=book["cases_per_group"])
        if json_line(effect) != json_line(checked) or book_path.read_bytes() != book_bytes:
            raise ValueError("The teaching effect or casebook changed during verification")
    if not rows:
        raise ValueError("There are no selected synthetic road wait cases to draw")
    return rows


def _box_outline(draw, bounds, color, width, dashed=False):
    if not dashed:
        draw.rectangle(bounds, outline=color, width=width)
        return
    x1, y1, x2, y2 = bounds
    for x in range(x1, x2, 8):
        for y in (y1, y2):
            draw.line((x, y, min(x + 4, x2), y), fill=color, width=width)
    for y in range(y1, y2, 8):
        for x in (x1, x2):
            draw.line((x, y, x, min(y + 4, y2)), fill=color, width=width)


def _geometry(draw, bounds, locations, common_view, target):
    left, top, right, bottom = bounds
    x1, y1, x2, y2 = common_view
    draw.rounded_rectangle(bounds, radius=7, fill=_PANEL)
    scale = min((right - left - 28) / (x2 - x1), (bottom - top - 28) / (y2 - y1))
    x0 = (left + right - (x1 + x2) * scale) / 2
    y0 = (top + bottom - (y1 + y2) * scale) / 2
    for token, box in sorted(locations, key=lambda value: value[0] == target):
        bx1, by1, bx2, by2 = box.xyxy
        rectangle = tuple(round(value) for value in (x0 + bx1 * scale, y0 + by1 * scale, x0 + bx2 * scale, y0 + by2 * scale))
        color, thickness = (_TARGET, 3) if token == target else (_OTHER, 2)
        _box_outline(draw, rectangle, color, thickness, dashed=box.occluded)


def _viewport(locations):
    boxes = [box.xyxy for frame in locations for _, box in frame]
    return (min(box[0] for box in boxes) - 8, min(box[1] for box in boxes) - 8,
            max(box[2] for box in boxes) + 8, max(box[3] for box in boxes) + 8)


def _detector_caption(frame):
    detector = frame["detector"]
    state = detector["state"]
    if state == "trusted_unique":
        return f"Fixed input: trusted row #{detector['detection_index']}"
    if state == "not_in_visible_population":
        return "Target outside visible label set"
    note = {"no_trusted_match": "no unique trusted row",
            "outside_configured_class_space": "class mapping has no coverage", "duplicate_matches": "duplicate matched rows",
            "unknown_ground_truth": "unknown label"}[state]
    return f"Fixed input: {note}"


def _arm_caption(arm):
    if arm is None:
        return "No branch follow-up", ""
    crops = {True: "encoded", False: "skipped", None: "unattributed"}[arm["crop_encoded"]]
    crop = f"Target crop {crops} / {arm['encoded_crop_count']} total"
    state = arm["identity_endpoint"]
    outcome = arm["tracker_outcome"]
    if state in ("same_id", "different_id", "tentative"):
        label = {"same_id": "Original ID", "different_id": "Different ID", "tentative": "Tentative ID"}[state]
        return crop, f"{label} #{outcome['track_id']}"
    return crop, {"unassigned": "Unassigned", "below_tracker_threshold": "Below tracker threshold", None: "No paired ID receipt"}[state]


def _case_card(draw, x, y, width, row, fonts):
    topic, case, locations = row
    frames = case["frames"]
    draw.rounded_rectangle((x, y, x + width, y + 340), radius=14, fill="white", outline="#cedae2")
    draw.text((x + 18, y + 13), topic, fill=_MUTED, font=fonts[15])
    draw.text((x + 18, y + 34), _OUTCOMES[case["group"]], fill=_INK, font=fonts[24])
    draw.text((x + 18, y + 65), f"{case['sequence']}  |  {case['category']}", fill=_MUTED, font=fonts[15])
    step_width = (width - 2 * 18 - 12 * (len(frames) - 1)) // len(frames)
    view = _viewport(locations)
    for column, (frame, boxes) in enumerate(zip(frames, locations, strict=True)):
        left = x + 18 + column * (step_width + 12)
        tag = "ORIGIN" if column == 0 else "ENDPOINT" if column == len(frames) - 1 else "FOLLOW-UP"
        title = f"Frame {frame['frame_index']:02d}  |  {tag}"
        draw.text((left, y + 94), title, fill=_INK, font=fonts[17])
        _geometry(draw, (left, y + 120, left + step_width, y + 226), boxes, view, case["identity_sha256"])
        draw.text((left + 6, y + 233), _detector_caption(frame), fill=_INK, font=fonts[16])
        arms = frame["branch"]["arms"]
        for index, (policy, label) in enumerate(zip(POLICIES, ("Static", "Bounded wait"), strict=True)):
            top = y + 260 + index * 35
            crop, identity = _arm_caption(arms[policy] if arms is not None else None)
            draw.text((left + 6, top), label, fill=_INK, font=fonts[15])
            draw.text((left + 110, top), crop, fill=_MUTED, font=fonts[15])
            draw.text((left + 110, top + 16), identity, fill=_INK, font=fonts[15])


def write_synthetic_case_sheet(directory, *, image_shapes):
    """Render the bundled synthetic annotation casebooks to a fresh PNG."""
    directory = Path(directory)
    output = directory / "cases-overview.png"
    if output.exists():
        raise ValueError("Choose a fresh synthetic road wait case sheet")
    rows = _case_rows(directory, image_shapes)
    columns = max(len(case["frames"]) for _, case, _ in rows)
    width = max(1104, columns * 382 + 108)
    height = 220 + len(rows) * 358
    image = Image.new("RGB", (width, height), "#eaf0f5")
    draw = ImageDraw.Draw(image)
    fonts = {size: ImageFont.load_default(size=size) for size in (15, 16, 17, 18, 24, 41)}
    draw.rounded_rectangle((width - 233, 41, width - 38, 71), radius=7, fill="#ffffff")
    draw.text((width - 135, 57), "SYNTHETIC ROAD LAB", anchor="mm", font=fonts[16], fill=_TARGET)
    draw.text((38, 30), "Road wait case timelines", fill=_INK, font=fonts[41])
    draw.text((40, 88), "Native frame receipts pair fixed scripted detections with two crop scheduling strategies.", fill=_MUTED, font=fonts[18])
    for x, color, dashed, label in ((41, _TARGET, False, "Target annotation"), (257, _OTHER, False, "Other annotation"),
                                     (461, _TARGET, True, "Source label marked occluded")):
        _box_outline(draw, (x, 126, x + 24, 141), color, 2, dashed=dashed)
        draw.text((x + 34, 125), label, fill=_INK, font=fonts[16])
    for index, row in enumerate(rows):
        _case_card(draw, 38, 160 + index * 358, width - 76, row, fonts)
    footer = 160 + len(rows) * 358
    draw.text((40, footer), "Boxes use source labels at a fixed scale per case. The crop and ID lines come from separate recorded receipts.",
              fill=_MUTED, font=fonts[16])
    draw.text((40, footer + 22), "The scripted examples illustrate attribution. Detector accuracy, causal mechanism, latency and road performance require separate validation.",
              fill=_MUTED, font=fonts[16])
    with atomic_file(output, binary=True) as handle:
        image.save(handle, format="PNG")
    return output
