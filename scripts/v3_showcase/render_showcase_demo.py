"""Render publication-grade multi-panel road MOT comparison demos (GIF + MP4).

Pure Pillow rendering guarantees identical output on CPU laptops and GPU servers,
with optional OpenCV MP4 encoding when ``cv2`` is installed.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.core import read_lines
from drivesense.datasets.bdd100k import DET_CLASSES


CLASS_ABBREV = {
    0: "ped",
    1: "rider",
    2: "car",
    3: "trk",
    4: "bus",
    5: "trn",
    6: "moto",
    7: "bike",
    8: "tl",
    9: "ts",
}

PANEL_ACCENTS = (
    (239, 83, 80),   # red-coral: baseline 1 (e.g. ByteTrack)
    (255, 167, 38),  # amber: baseline 2 (e.g. BoT-SORT / Full)
    (38, 198, 218),  # cyan-teal: DriveSense-X
    (129, 199, 132), # green: optional 4th panel
)


def _track_color(track_id: int, class_id: int) -> tuple[int, int, int]:
    # Distinct bright palette keeping pedestrian/rider vivid and vehicles crisp
    hue_seed = (track_id * 53 + class_id * 97) % 360
    h = hue_seed / 60.0
    x = int(255 * (1.0 - abs(h % 2 - 1.0)))
    sector = int(h) % 6
    rgb = [
        (255, x, 64),
        (x, 255, 64),
        (64, 255, x),
        (64, x, 255),
        (x, 64, 255),
        (255, 64, x),
    ][sector]
    return rgb


def _load_sequence_rows(tracks_jsonl: Path, sequence: str) -> dict[str, dict[str, Any]]:
    """Index rows by frame file name for a single sequence."""
    rows_by_name: dict[str, dict[str, Any]] = {}
    stream = read_lines(tracks_jsonl)
    try:
        header = next(stream, None)
        if not header or header.get("type") != "tracks":
            raise ValueError(f"Not a DriveSense-X tracks JSONL: {tracks_jsonl}")
        for row in stream:
            frame = row.get("frame") or {}
            if frame.get("sequence") == sequence:
                rows_by_name[str(frame["name"])] = row
    finally:
        stream.close()
    if not rows_by_name:
        raise ValueError(f"Sequence {sequence!r} not found in {tracks_jsonl}")
    return rows_by_name


def select_best_demo_sequences(
    baseline_mot_json: Path,
    drivesense_mot_json: Path,
    *,
    min_human_gt: int = 30,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Select high-density dev sequences where DriveSense-X improves HUMAN tracking."""
    base = json.loads(Path(baseline_mot_json).read_text(encoding="utf-8"))
    cand = json.loads(Path(drivesense_mot_json).read_text(encoding="utf-8"))
    b_seq = base.get("per_sequence") or {}
    c_seq = cand.get("per_sequence") or {}
    scored = []
    for name in sorted(set(b_seq) & set(c_seq)):
        bh = (b_seq[name] or {}).get("HUMAN") or {}
        ch = (c_seq[name] or {}).get("HUMAN") or {}
        gt_dets = int(bh.get("GT_Dets") or 0)
        if gt_dets < min_human_gt:
            continue
        b_hota = bh.get("HOTA")
        c_hota = ch.get("HOTA")
        if b_hota is None or c_hota is None:
            continue
        b_idsw = int(bh.get("IDSW") or 0)
        c_idsw = int(ch.get("IDSW") or 0)
        delta_hota = float(c_hota) - float(b_hota)
        idsw_saved = b_idsw - c_idsw
        # Rank by HOTA gain + IDSW reduction weighted by human density
        score = delta_hota * 10.0 + 0.05 * idsw_saved + 0.001 * min(gt_dets, 500)
        scored.append({
            "sequence": name,
            "gt_human_dets": gt_dets,
            "baseline_hota_human": float(b_hota),
            "drivesense_hota_human": float(c_hota),
            "delta_hota_human": delta_hota,
            "baseline_idsw_human": b_idsw,
            "drivesense_idsw_human": c_idsw,
            "idsw_saved": idsw_saved,
            "rank_score": score,
        })
    scored.sort(key=lambda item: (-item["rank_score"], item["sequence"]))
    return scored[:top_k]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consolab.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_multipanel_demo(
    images_dir: Path,
    panels: list[tuple[str, Path]],
    sequence: str,
    *,
    output_gif: Path | None = None,
    output_mp4: Path | None = None,
    panel_width: int = 480,
    max_frames: int = 90,
    stride: int = 1,
    fps: float = 5.0,
) -> dict[str, Any]:
    """Render side-by-side comparison frames from real tracks JSONL and sequence images."""
    if not panels:
        raise ValueError("Provide at least one (label, tracks_jsonl) panel")
    if output_gif is None and output_mp4 is None:
        raise ValueError("Specify at least one of --output-gif or --output-mp4")
    images_dir = Path(images_dir).resolve()
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not image_files:
        raise ValueError(f"No images found in {images_dir}")

    panel_rows = [(label, _load_sequence_rows(Path(path).resolve(), sequence)) for label, path in panels]
    selected_images = image_files[:: max(1, stride)][:max_frames]

    header_h = 34
    footer_h = 28
    font_hdr = _load_font(14)
    font_tag = _load_font(11)
    font_hud = _load_font(12)

    trails: list[dict[int, deque[tuple[float, float]]]] = [{} for _ in panels]
    seen_ids: list[set[int]] = [set() for _ in panels]
    cum_crops: list[int] = [0 for _ in panels]
    cum_eligible: list[int] = [0 for _ in panels]
    rendered_frames: list[Image.Image] = []

    mp4_writer = None
    cv2_mod = None
    if output_mp4 is not None:
        try:
            import cv2  # type: ignore

            cv2_mod = cv2
        except ImportError:
            cv2_mod = None

    canvas_w = canvas_h = None
    for frame_idx, img_path in enumerate(selected_images):
        with Image.open(img_path) as raw:
            base_rgb = raw.convert("RGB")
        orig_w, orig_h = base_rgb.size
        scale = panel_width / float(orig_w)
        panel_h = max(64, int(round(orig_h * scale)))
        resized = base_rgb.resize((panel_width, panel_h), Image.Resampling.BILINEAR)

        total_w = panel_width * len(panels)
        total_h = header_h + panel_h + footer_h
        if canvas_w is None:
            canvas_w, canvas_h = total_w, total_h
            if output_mp4 is not None and cv2_mod is not None:
                output_mp4.parent.mkdir(parents=True, exist_ok=True)
                mp4_writer = cv2_mod.VideoWriter(
                    str(output_mp4),
                    cv2_mod.VideoWriter_fourcc(*"mp4v"),
                    float(fps),
                    (canvas_w, canvas_h),
                )

        canvas = Image.new("RGB", (total_w, total_h), (18, 22, 29))
        draw = ImageDraw.Draw(canvas)

        for p_idx, (label, row_map) in enumerate(panel_rows):
            x_off = p_idx * panel_width
            accent = PANEL_ACCENTS[p_idx % len(PANEL_ACCENTS)]
            panel_img = resized.copy()
            p_draw = ImageDraw.Draw(panel_img)

            row = row_map.get(img_path.name) or {}
            tracks = row.get("tracks") or []
            app = row.get("appearance_work") or {}
            encoded = int(app.get("encoded_crops") or 0)
            eligible = int(app.get("eligible_crops") or 0)
            cum_crops[p_idx] += encoded
            cum_eligible[p_idx] += eligible
            track_ms = row.get("track_ms")

            # Draw tracks and trails
            for tr in tracks:
                tid = int(tr["track_id"])
                cid = int(tr["class_id"])
                seen_ids[p_idx].add(tid)
                x1, y1, x2, y2 = (coord * scale for coord in tr["bbox"])
                color = _track_color(tid, cid)
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                buf = trails[p_idx].setdefault(tid, deque(maxlen=10))
                buf.append((cx, cy))
                if len(buf) >= 2:
                    pts = list(buf)
                    for a, b in zip(pts, pts[1:]):
                        p_draw.line([a, b], fill=color, width=2)
                # Slightly thicker box for human/VRU classes (pedestrian=0, rider=1)
                width = 3 if cid in (0, 1) else 2
                p_draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
                tag = f"{CLASS_ABBREV.get(cid, str(cid))}#{tid}"
                tx, ty = max(1, int(x1)), max(1, int(y1) - 14)
                p_draw.rectangle([tx, ty, tx + len(tag) * 7 + 4, ty + 14], fill=(15, 18, 24))
                p_draw.text((tx + 2, ty + 1), tag, fill=color, font=font_tag)

            # Subtle crop indicator pill in top-right when crops were encoded on this frame
            if encoded > 0:
                pill = f"ReID +{encoded}"
                pw = len(pill) * 7 + 10
                p_draw.rectangle([panel_width - pw - 6, 6, panel_width - 6, 22], fill=(20, 45, 58), outline=accent)
                p_draw.text((panel_width - pw - 1, 8), pill, fill=(235, 250, 255), font=font_tag)

            canvas.paste(panel_img, (x_off, header_h))
            # Header bar
            draw.rectangle([x_off, 0, x_off + panel_width - 1, header_h - 1], fill=(24, 30, 40))
            draw.rectangle([x_off, 0, x_off + panel_width - 1, 3], fill=accent)
            draw.text((x_off + 10, 9), label, fill=(242, 246, 252), font=font_hdr)
            # Vertical divider
            if p_idx > 0:
                draw.line([(x_off, 0), (x_off, total_h)], fill=(55, 65, 81), width=2)
            # Footer HUD
            ms_str = f"{track_ms:.1f}ms" if isinstance(track_ms, (int, float)) else "-"
            crop_str = (
                f"Crops:{cum_crops[p_idx]}"
                if cum_eligible[p_idx] == 0
                else f"Crops:{cum_crops[p_idx]}/{cum_eligible[p_idx]}"
            )
            hud = f"F{frame_idx:03d} | Trk:{len(tracks)} | IDs:{len(seen_ids[p_idx])} | {crop_str} | {ms_str}"
            draw.rectangle([x_off, header_h + panel_h, x_off + panel_width - 1, total_h - 1], fill=(16, 20, 26))
            draw.text((x_off + 8, header_h + panel_h + 7), hud, fill=(203, 213, 225), font=font_hud)

        if mp4_writer is not None:
            bgr = np.asarray(canvas)[:, :, ::-1].copy()
            mp4_writer.write(bgr)
        if output_gif is not None:
            rendered_frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=160))

    if mp4_writer is not None:
        mp4_writer.release()

    gif_written = None
    if output_gif is not None and rendered_frames:
        output_gif = Path(output_gif).resolve()
        output_gif.parent.mkdir(parents=True, exist_ok=True)
        duration_ms = max(40, int(round(1000.0 / float(fps))))
        rendered_frames[0].save(
            output_gif,
            save_all=True,
            append_images=rendered_frames[1:],
            optimize=True,
            duration=duration_ms,
            loop=0,
        )
        gif_written = str(output_gif)

    mp4_written = str(Path(output_mp4).resolve()) if (output_mp4 is not None and cv2_mod is not None) else None
    return {
        "sequence": sequence,
        "frames_rendered": len(selected_images),
        "panels": [label for label, _ in panels],
        "cumulative_unique_ids": {label: len(seen_ids[i]) for i, (label, _) in enumerate(panels)},
        "cumulative_encoded_crops": {label: cum_crops[i] for i, (label, _) in enumerate(panels)},
        "output_gif": gif_written,
        "output_mp4": mp4_written,
        "mp4_skipped_no_cv2": bool(output_mp4 is not None and cv2_mod is None),
    }


def _parse_panel(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected LABEL=PATH for --panel, got {spec!r}")
    label, path = spec.split("=", 1)
    return label.strip(), Path(path.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--sequence", required=True)
    p.add_argument("--panel", type=_parse_panel, action="append", required=True, help="LABEL=path/to/tracks.jsonl")
    p.add_argument("--output-gif", type=Path)
    p.add_argument("--output-mp4", type=Path)
    p.add_argument("--panel-width", type=int, default=480)
    p.add_argument("--max-frames", type=int, default=90)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--fps", type=float, default=5.0)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    summary = render_multipanel_demo(
        args.images_dir,
        args.panel,
        args.sequence,
        output_gif=args.output_gif,
        output_mp4=args.output_mp4,
        panel_width=args.panel_width,
        max_frames=args.max_frames,
        stride=args.stride,
        fps=args.fps,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
