#!/usr/bin/env python3
"""Read-only server verification of native BDD100K drivable mask schema (2018 vs 2020) with explicit abstention.

Does NOT auto-decide schema solely from top-row pixel counts. Evaluates:
  1. Archive / dataset manifest metadata (if supplied or present under bdd-root)
  2. Official filename & directory layout conventions (`*_drivable_id.png` = 2018 vs `<stem>.png` = 2020)
  3. PNG mode (`L` vs `P`) and palette RGB entries against official BDD100K 2018/2020 color tables
  4. Pixel ID domain & `ignore` (`255`) presence
  5. Spatial prior (top-20% sky vs bottom-30% road) strictly as AUXILIARY corroborating evidence

Outputs `evidence_grade` (`A_CONFIRMED`, `B_CORROBORATED_NEEDS_MANIFEST`, `ABSTAIN_AMBIGUOUS`)
and abstains (`schema_decision: "ABSTAIN"`) whenever primary evidence conflicts or is insufficient.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image

from drivesense.datasets.common import read_json, write_json


# Official BDD100K drivable color palettes:
# 2018 drivable_id: 0=background(0,0,0), 1=direct(219,94,86) or red, 2=alternative(86,211,219) or blue/cyan
# 2020 drivable_masks (Scalabel): 0=direct(219,94,86), 1=alternative(86,211,219), 2=background(0,0,0)
_PALETTE_2018_BG0 = (0, 0, 0)
_PALETTE_2020_BG2 = (0, 0, 0)


def _check_palette_evidence(palette: list[list[int]] | None) -> dict[str, Any]:
    if not palette or len(palette) < 3:
        return {"available": False, "vote": None, "note": "No 3-entry PNG palette present (grayscale L mode or short palette)"}
    c0, c1, c2 = tuple(palette[0]), tuple(palette[1]), tuple(palette[2])
    if c0 == _PALETTE_2018_BG0 and c1 != (0, 0, 0) and c2 != (0, 0, 0):
        return {"available": True, "vote": "bdd100k-drivable-2018", "palette_0_2": [list(c0), list(c1), list(c2)],
                "note": "Palette index 0 is black (0,0,0) while indices 1 & 2 are colored (matches BDD100K 2018 palette)"}
    if c2 == _PALETTE_2020_BG2 and c0 != (0, 0, 0) and c1 != (0, 0, 0):
        return {"available": True, "vote": "bdd100k-drivable-2020", "palette_0_2": [list(c0), list(c1), list(c2)],
                "note": "Palette index 2 is black (0,0,0) while indices 0 & 1 are colored (matches BDD100K 2020 palette)"}
    return {"available": True, "vote": None, "palette_0_2": [list(c0), list(c1), list(c2)],
            "note": "Palette RGB entries do not match standard BDD 2018 or 2020 black-background conventions"}


def _check_manifest_evidence(bdd_root: Path, manifest_path: Path | None) -> dict[str, Any]:
    candidates = [manifest_path] if manifest_path is not None else [
        bdd_root / "manifest.json",
        bdd_root / "dataset_manifest.json",
        bdd_root / "labels" / "drivable" / "manifest.json",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            data = read_json(path)
            raw_text = json.dumps(data).lower()
            if "bdd100k-drivable-2018" in raw_text or ("drivable" in raw_text and "2018" in raw_text and "2020" not in raw_text):
                return {"available": True, "path": str(path), "vote": "bdd100k-drivable-2018", "dataset_version": data.get("dataset_version")}
            if "bdd100k-drivable-2020" in raw_text or ("drivable" in raw_text and "2020" in raw_text and "2018" not in raw_text):
                return {"available": True, "path": str(path), "vote": "bdd100k-drivable-2020", "dataset_version": data.get("dataset_version")}
            return {"available": True, "path": str(path), "vote": None, "dataset_version": data.get("dataset_version"),
                    "note": "Manifest found but does not unambiguously declare 2018 vs 2020 drivable schema"}
    return {"available": False, "vote": None, "note": "No dataset/archive manifest found"}


def inspect_split(mask_dir: Path, *, sample_limit: int = 100) -> dict[str, Any]:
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
    has_2018_suffix = sum(1 for p in selected if p.name.endswith("_drivable_id.png"))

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
        for v, c in zip(*np.unique(arr, return_counts=True)):
            unique_ids[int(v)] += int(c)
        for v, c in zip(*np.unique(arr[:max(1, h // 5), :], return_counts=True)):
            top_row_ids[int(v)] += int(c)
        for v, c in zip(*np.unique(arr[int(h * 0.7):, :], return_counts=True)):
            bottom_row_ids[int(v)] += int(c)

    total_px = sum(unique_ids.values()) or 1
    top_total = sum(top_row_ids.values()) or 1
    bot_total = sum(bottom_row_ids.values()) or 1
    unexpected_ids = sorted(k for k in unique_ids if k not in (0, 1, 2, 255))
    sky_dom = max(top_row_ids.items(), key=lambda kv: kv[1])[0]
    auxiliary_spatial_hint = (
        "bdd100k-drivable-2018" if sky_dom == 0 and (top_row_ids[0] / top_total) >= 0.70
        else "bdd100k-drivable-2020" if sky_dom == 2 and (top_row_ids[2] / top_total) >= 0.70
        else None
    )
    filename_vote = "bdd100k-drivable-2018" if has_2018_suffix == len(selected) else None
    palette_ev = _check_palette_evidence(palette_sample)
    return {
        "mask_dir": str(mask_dir),
        "total_png_files": len(paths),
        "sampled_files": len(selected),
        "filename_examples": filename_examples,
        "image_modes": dict(modes),
        "unexpected_class_ids": unexpected_ids,
        "ignore_255_present": 255 in unique_ids,
        "ignore_255_fraction": float(unique_ids.get(255, 0) / total_px),
        "pixel_fractions": {str(k): float(v / total_px) for k, v in sorted(unique_ids.items())},
        "primary_evidence": {
            "filename_convention_vote": filename_vote,
            "palette_evidence": palette_ev,
        },
        "auxiliary_spatial_evidence_NOT_STANDALONE": {
            "top_20pct_sky_fractions": {str(k): float(v / top_total) for k, v in sorted(top_row_ids.items())},
            "bottom_30pct_road_fractions": {str(k): float(v / bot_total) for k, v in sorted(bottom_row_ids.items())},
            "top_20pct_dominant_id": int(sky_dom),
            "auxiliary_hint": auxiliary_spatial_hint,
        },
    }


def decide_schema(manifest_ev: dict[str, Any], splits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Combine primary evidence (manifest, palette, filename) + auxiliary spatial hint; abstain on conflict/weakness."""
    primary_votes = set()
    if manifest_ev.get("vote"):
        primary_votes.add(manifest_ev["vote"])
    for split_data in splits.values():
        pe = split_data["primary_evidence"]
        if pe.get("filename_convention_vote"):
            primary_votes.add(pe["filename_convention_vote"])
        if pe["palette_evidence"].get("vote"):
            primary_votes.add(pe["palette_evidence"]["vote"])
    aux_votes = {
        s["auxiliary_spatial_evidence_NOT_STANDALONE"]["auxiliary_hint"]
        for s in splits.values()
        if s["auxiliary_spatial_evidence_NOT_STANDALONE"]["auxiliary_hint"] is not None
    }
    any_unexpected = any(s["unexpected_class_ids"] for s in splits.values())
    if any_unexpected or len(primary_votes) > 1 or len(aux_votes) > 1:
        return {
            "schema_decision": "ABSTAIN",
            "evidence_grade": "ABSTAIN_CONFLICTING_OR_UNEXPECTED_IDS",
            "primary_votes": sorted(primary_votes),
            "auxiliary_spatial_hints": sorted(aux_votes),
            "reason": "Conflicting primary/auxiliary evidence or unexpected class IDs; manual archive verification required.",
        }
    if len(primary_votes) == 1:
        chosen = next(iter(primary_votes))
        if aux_votes and chosen not in aux_votes:
            return {
                "schema_decision": "ABSTAIN",
                "evidence_grade": "ABSTAIN_PRIMARY_AUXILIARY_CONFLICT",
                "primary_votes": [chosen],
                "auxiliary_spatial_hints": sorted(aux_votes),
                "reason": "Primary manifest/palette/filename vote contradicts auxiliary spatial distribution; abstaining.",
            }
        return {
            "schema_decision": chosen,
            "evidence_grade": "A_CONFIRMED" if (manifest_ev.get("vote") or any(s["primary_evidence"]["palette_evidence"].get("vote") for s in splits.values())) else "B_FILENAME_AND_SPATIAL",
            "primary_votes": [chosen],
            "auxiliary_spatial_hints": sorted(aux_votes),
            "reason": "Consistent primary evidence (manifest/palette/filename) corroborated without contradiction.",
        }
    # No primary evidence at all -> NEVER auto-decide from sky pixels alone!
    return {
        "schema_decision": "ABSTAIN",
        "evidence_grade": "ABSTAIN_AUXILIARY_ONLY_INSUFFICIENT",
        "primary_votes": [],
        "auxiliary_spatial_hints": sorted(aux_votes),
        "reason": "No manifest, palette, or 2018 filename primary evidence found; refusing to infer schema solely from top-row spatial pixels.",
    }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-root", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, default=None, help="Optional archive/dataset manifest JSON")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=100)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    manifest_ev = _check_manifest_evidence(args.bdd_root, args.dataset_manifest)
    splits = {
        split: inspect_split(args.bdd_root / "labels" / "drivable" / "masks" / split, sample_limit=args.sample_limit)
        for split in ("train", "val")
    }
    verdict = decide_schema(manifest_ev, splits)
    report = {
        "protocol": "drivesense-v2_1-road-mask-readonly-audit-v2",
        "manifest_evidence": manifest_ev,
        "verdict": verdict,
        "splits": splits,
    }
    write_json(args.output, report)
    print(json.dumps({"verdict": verdict, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
