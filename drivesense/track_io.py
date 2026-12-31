"""Normalize track rectangles once at the tracks.jsonl boundary."""

from collections.abc import Iterator
from pathlib import Path

from .tracking.types import Box, validated_box

# Only these older adapters stored width and height under the plain bbox key.
_LEGACY_XYWH = {"kitti_tracking", "motchallenge", "sumo_fcd_xml", "synthetic_multicam_3d"}


def track_box(track: dict, *, xywh: bool = False) -> Box:
    box = track.get("bbox")
    if box is None:
        box = track.get("bbox_xywh")
        xywh = True
    if box is None:
        raise ValueError("Missing image coordinates for track")
    if xywh:
        x, y, width, height = map(float, box)
        box = (x, y, x + width, y + height)
    return validated_box(box)


def read_track_records(path: Path) -> Iterator[dict]:
    """Yield records in native xyxy format, including the normalized header."""
    from .core import read_lines

    xywh = False
    for record in read_lines(path):
        if record.get("type") == "tracks":
            legacy = (record.get("schema_version") == "drivesense-tracks-v2"
                      and record.get("source_format") in _LEGACY_XYWH)
            fmt = record.get("bbox_format", "xywh" if legacy else "xyxy")
            if fmt not in ("xyxy", "xywh"):
                raise ValueError(f"Unsupported track bbox_format: {fmt!r}")
            xywh = fmt == "xywh"
            if xywh:
                record["bbox_format"] = "xyxy"
        else:
            for tr in record.get("tracks") or ():
                if (xywh and "bbox" in tr) or "bbox_xywh" in tr:
                    tr["bbox"] = list(track_box(tr, xywh=xywh))
                    tr.pop("bbox_xywh", None)
        yield record
