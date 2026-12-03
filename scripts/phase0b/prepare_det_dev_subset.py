#!/usr/bin/env python3
"""Pre-inference split gate creating a verified development-only BDD100K DET image/label subset (Section 10).

Ensures YOLO11n DET inference NEVER touches any image belonging to the locked ``final`` split
AND rejects any image whose video identity cannot be verified against the split policy / video map.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drivesense.datasets.bdd100k import frames
from drivesense.datasets.common import digest_file, read_json, write_json
from drivesense.datasets.partitions import load_policy


DET_SUBSET_PROTOCOL = "drivesense-v2_1-det-dev-subset-v1"


def prepare_det_dev_subset(
    *,
    images_dir: Path,
    annotations_path: Path,
    split_policy_path: Path,
    output_dir: Path,
    video_map_path: Path | None = None,
    allow_unmapped_non_final: bool = False,
) -> dict[str, Any]:
    """Filter BDD DET val images & annotations BEFORE inference so zero ``final`` videos enter DET inference."""
    img_root = Path(images_dir).resolve()
    ann_path = Path(annotations_path).resolve()
    pol_path = Path(split_policy_path).resolve()
    out_dir = Path(output_dir).resolve()
    dev_img_dir = out_dir / "images"
    dev_img_dir.mkdir(parents=True, exist_ok=True)

    policy = load_policy(pol_path)
    final_ids = {s.casefold() for s in policy["final"]}
    train_ids = {s.casefold() for s in policy["train"]}
    dev_ids = {s.casefold() for s in policy["development"]}
    video_map = {}
    if video_map_path is not None:
        raw_map = read_json(video_map_path)
        video_map = {str(k).casefold(): str(v).casefold() for k, v in raw_map.items()}

    included_frames = []
    included_names = []
    excluded_final = []
    excluded_train = []
    rejected_unverified = []

    for frame in frames(ann_path):
        name = str(frame["name"])
        stem = Path(name).stem.casefold()
        video_id = str(frame.get("videoName") or video_map.get(stem) or stem).casefold()
        src_img = img_root / name
        if video_id in final_ids or stem in final_ids:
            excluded_final.append({"name": name, "video_id": video_id})
            continue
        if video_id in train_ids or stem in train_ids:
            excluded_train.append({"name": name, "video_id": video_id})
            continue
        verified_dev = (video_id in dev_ids) or (stem in dev_ids)
        if not verified_dev and not allow_unmapped_non_final:
            rejected_unverified.append({"name": name, "video_id": video_id, "reason": "video_id_not_in_development_policy"})
            continue
        if not src_img.is_file():
            rejected_unverified.append({"name": name, "video_id": video_id, "reason": "missing_image_file"})
            continue
        dst_img = dev_img_dir / name
        if not dst_img.exists():
            try:
                os.symlink(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)
        included_frames.append(frame)
        included_names.append(name)

    if not included_frames:
        raise ValueError(
            "INSUFFICIENT_VERIFIED_DET_DEV_COVERAGE: Zero verified development DET images remain after excluding "
            "final/train/unverified samples. Supply a verified --video-map or mark E07 INCONCLUSIVE/ASSET_BLOCKED."
        )

    dev_ann_path = out_dir / "det_val_dev_only.json"
    write_json(dev_ann_path, included_frames)
    id_hash = sha256("\n".join(sorted(included_names)).encode("utf-8")).hexdigest()
    manifest = {
        "protocol": DET_SUBSET_PROTOCOL,
        "role": "development_only",
        "final_split_excluded": True,
        "source_images_dir": str(img_root),
        "source_annotations_sha256": digest_file(ann_path)["sha256"],
        "split_policy_sha256": digest_file(pol_path)["sha256"],
        "dev_images_dir": str(dev_img_dir),
        "dev_annotations_path": str(dev_ann_path),
        "dev_annotations_sha256": digest_file(dev_ann_path)["sha256"],
        "included_set_sha256": id_hash,
        "included_count": len(included_names),
        "excluded_final_count": len(excluded_final),
        "excluded_train_count": len(excluded_train),
        "rejected_unverified_count": len(rejected_unverified),
        "included_names": sorted(included_names),
        "excluded_final": excluded_final,
        "rejected_unverified": rejected_unverified[:100],
    }
    write_json(out_dir / "det_dev_subset_manifest.json", manifest)
    return manifest


def verify_tracks_dev_only(tracks_jsonl: Path, split_policy_path: Path) -> dict[str, Any]:
    """Verify a historical tracks.jsonl contains ZERO final-split sequences before E00B re-evaluation."""
    from drivesense.core import read_lines

    policy = load_policy(split_policy_path)
    final_set = set(policy["final"])
    dev_set = set(policy["development"])
    rows = read_lines(Path(tracks_jsonl).resolve())
    header = next(rows, None)
    if not header or header.get("type") != "tracks":
        raise ValueError(f"Invalid tracks.jsonl at {tracks_jsonl}")
    seqs = set()
    for row in rows:
        seq = (row.get("frame") or {}).get("sequence")
        if seq:
            seqs.add(str(seq))
    leaked_final = sorted(seqs & final_set)
    if leaked_final:
        raise ValueError(f"SPLIT_LEAKAGE_REFUSED: historical tracks include locked final sequences: {leaked_final[:5]}")
    non_dev = sorted(seqs - dev_set)
    if non_dev:
        raise ValueError(f"SPLIT_SCOPE_MISMATCH: tracks contain non-development sequences: {non_dev[:5]}")
    return {"verified_development_only": True, "sequences": sorted(seqs), "count": len(seqs)}


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--split-policy", type=Path, required=True)
    parser.add_argument("--video-map", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--verify-tracks-jsonl", type=Path, default=None,
                        help="Optional E00B mode: verify historical tracks.jsonl contains zero final-split sequences")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output audit JSON path when using --verify-tracks-jsonl")
    parser.add_argument("--allow-unmapped-non-final", action="store_true",
                        help="Permit DET val images absent from MOT video policy only after excluding all final/train IDs")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.verify_tracks_jsonl is not None:
        receipt = verify_tracks_dev_only(args.verify_tracks_jsonl, args.split_policy)
        if args.output is not None:
            write_json(args.output, receipt)
        print(json.dumps(receipt, indent=2))
        return
    if args.images_dir is None or args.annotations is None or args.output_dir is None:
        raise SystemExit("--images-dir, --annotations, and --output-dir are required unless --verify-tracks-jsonl is set")
    manifest = prepare_det_dev_subset(
        images_dir=args.images_dir,
        annotations_path=args.annotations,
        split_policy_path=args.split_policy,
        output_dir=args.output_dir,
        video_map_path=args.video_map,
        allow_unmapped_non_final=args.allow_unmapped_non_final,
    )
    print(json.dumps({
        "included_count": manifest["included_count"],
        "excluded_final_count": manifest["excluded_final_count"],
        "rejected_unverified_count": manifest["rejected_unverified_count"],
        "dev_images_dir": manifest["dev_images_dir"],
        "dev_annotations_path": manifest["dev_annotations_path"],
    }, indent=2))


if __name__ == "__main__":
    main()
