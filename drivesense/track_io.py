"""Normalize frame metadata and track rectangles once at the tracks.jsonl boundary."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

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
            # Offline reports, live replay and SQL ingestion must agree on
            # sequence boundaries and timestamps for flat tracker packets.
            frame = record.get("frame")
            if frame is not None and not isinstance(frame, dict):
                raise ValueError("Invalid track frame metadata")
            for name, field in (("sequence", "sequence"), ("frame_index", "index"), ("timestamp", "time_seconds")):
                if record.get(name) is not None:
                    if frame is None:
                        frame = record["frame"] = {}
                    if frame.get(field) is None:
                        frame[field] = record[name]
            for tr in record.get("tracks") or ():
                if (xywh and "bbox" in tr) or "bbox_xywh" in tr:
                    tr["bbox"] = list(track_box(tr, xywh=xywh))
                    tr.pop("bbox_xywh", None)
        yield record


def check_track_paths(source: Path, output: Path) -> None:
    """Reject in-place conversion, including symlinks and hard links."""
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("Output must be different from the tracks input")


@contextmanager
def track_output(source: Path, output: Path, *, binary: bool = False):
    """Publish only complete conversions, keeping existing files on failure."""
    check_track_paths(source, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    handle = NamedTemporaryFile(mode="wb" if binary else "w", dir=output.parent, delete=False, **options)
    pending = Path(handle.name)
    try:
        with handle:
            yield handle
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
