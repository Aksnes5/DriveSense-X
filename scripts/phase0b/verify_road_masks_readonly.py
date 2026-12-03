#!/usr/bin/env python3
"""Read-only server verification of native BDD100K drivable mask PNG schema (2018 vs 2020)."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from drivesense.datasets.common import write_json


def inspect_split(mask_dir: Path, *, sample_limit: int = 100) -> dict:
    paths = sorted(mask_dir.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG masks found in {mask_dir}")
    selected = paths[:sample_limit]
    modes = Counter()
    unique_ids = Counter()
    top_row_ids = Counter()
    bottom_row_ids = Counter()
    palette_sample = None
    filename_examples = [p.name for p in selected[:5]]

    for path in selected:
        with Image.open(path) as img:
            modes[img.mode] += 1
            if img.mode == "P" and palette_sample is None:
                pal = img.getpalette() or []
                palette_sample = [pal[i:i + 3] for i in range(0, min(12, len(pal)), 3)]
            arr = np.asarray(img)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D indexed mask at {path}, got shape {arr.shape}")
        h = arr.shape[0]
        vals, cnts = np.unique(arr, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            unique_ids[int(v)] += int(c)
        top_vals, top_cnts = np.unique(arr[:max(1, h // 5), :], return_counts=True)
        for v, c in zip(top_vals.tolist(), top_cnts.tolist()):
            top_row_ids[int(v)] += int(c)
        bot_vals, bot_cnts = np.unique(arr[int(h * 0.7):, :], return_counts=True)
        for v, c in zip(bot_vals.tolist(), bot_cnts.tolist()):
            bottom_row_ids[int(v)] += int(c)

    total_px = sum(unique_ids.values()) or 1
    top_total = sum(top_row_ids.values()) or 1
    bot_total = sum(bottom_row_ids.values()) or 1
    sky_dominant = max(top_row_ids.items(), key=lambda kv: kv[1])[0]
    inferred_schema = (
        "bdd100k-drivable-2018" if sky_dominant == 0
        else "bdd100k-drivable-2020" if sky_dominant == 2
        else "ambiguous_requires_manual_inspection"
    )
    return {
        "mask_dir": str(mask_dir),
        "total_png_files": len(paths),
        "sampled_files": len(selected),
        "filename_examples": filename_examples,
        "image_modes": dict(modes),
        "palette_first_4_rgb": palette_sample,
        "pixel_fractions": {str(k): float(v / total_px) for k, v in sorted(unique_ids.items())},
        "top_20pct_sky_fractions": {str(k): float(v / top_total) for k, v in sorted(top_row_ids.items())},
        "bottom_30pct_road_fractions": {str(k): float(v / bot_total) for k, v in sorted(bottom_row_ids.items())},
        "top_20pct_dominant_id": int(sky_dominant),
        "inferred_schema_from_sky_pixels": inferred_schema,
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=100)
    args = parser.parse_args(argv)

    report = {
        "protocol": "drivesense-v2_1-road-mask-readonly-audit-v1",
        "splits": {
            split: inspect_split(args.bdd_root / "labels" / "drivable" / "masks" / split, sample_limit=args.sample_limit)
            for split in ("train", "val")
        },
    }
    write_json(args.output, report)
    print(json.dumps({
        split: {
            "modes": data["image_modes"],
            "top_20pct_dominant_id": data["top_20pct_dominant_id"],
            "inferred_schema": data["inferred_schema_from_sky_pixels"],
        }
        for split, data in report["splits"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
