"""Run BDD100K acquisition and preparation commands."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

from .acquisition import PROFILES, describe, download, load_archives, unpack, verify_archive
from .bdd100k import convert_yolo, export_reid, find_root, scan
from .common import DatasetError, write_json


DEFAULT_SOURCES = Path(__file__).resolve().parents[2] / "configs" / "bdd100k.sources.example.json"


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description="Acquire and prepare the BDD100K 2020 detection and tracking subsets.")
    commands = cli.add_subparsers(dest="command", required=True)
    archive_commands = {
        "plan": "List selected ZIPs and local availability without using the network",
        "download": "Fetch or resume the selected ZIPs and check their integrity",
        "verify-archives": "Check local ZIP contents, CRCs and configured digests",
        "unpack": "Install local ZIPs into the canonical BDD100K directory layout",
    }
    for name, help_text in archive_commands.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--profile", choices=PROFILES, required=True)
        command.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
        command.add_argument("--archives", type=Path, required=True, help="ZIP download or import directory")
        if name == "download":
            command.add_argument("--restart-partial", action="store_true", help="Discard existing unfinished downloads")
        if name == "unpack":
            command.add_argument("--root", type=Path, required=True, help="Target raw dataset directory")

    preparation_commands = {
        "verify": "Check annotation coverage and sequence isolation, then write a manifest",
        "convert-yolo": "Build a YOLO detection dataset for train and val",
        "export-reid": "Build a crop index from MOT train annotations",
    }
    for name, help_text in preparation_commands.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--root", type=Path, required=True, help="Raw dataset directory")
        command.add_argument("--output", type=Path, required=True)
        command.add_argument(
            "--allow-subset", action="store_true",
            help="Accept a deliberate subset while still checking image-label pairing and sequence leakage",
        )
        if name == "verify":
            command.add_argument("--task", choices=("det", "mot", "all"), default="all")
            command.add_argument("--splits", choices=("train", "val"), nargs="+", default=("train", "val"))
            command.add_argument("--decode-images", action="store_true", help="Decode all annotated images with Pillow")
        if name == "convert-yolo":
            command.add_argument("--image-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
            command.add_argument("--split-policy", type=Path, help="Exclude final MOT sequences from detector development")
    return cli


def run(args: argparse.Namespace):
    if hasattr(args, "profile"):
        archives = load_archives(args.sources, args.profile)
        directory = args.archives.resolve()
        if args.command == "plan":
            return describe(archives, directory)
        if args.command == "download":
            return download(archives, directory, restart_partial=args.restart_partial)
        if args.command == "verify-archives":
            return [verify_archive(directory / item.filename, item, check_crc=True) for item in archives]
        return unpack(archives, directory, args.root.resolve())

    root = find_root(args.root.resolve())
    output = args.output.resolve()
    if args.command == "verify":
        if output.suffix != ".json" or output.is_relative_to(root):
            raise DatasetError("Write the verification manifest to a .json file outside the raw dataset")
        tasks = ("det", "mot") if args.task == "all" else (args.task,)
        result = scan(root, tasks, tuple(dict.fromkeys(args.splits)), subset=args.allow_subset, decode=args.decode_images)
        write_json(output, result)
    elif args.command == "convert-yolo":
        result = convert_yolo(root, output, subset=args.allow_subset, mode=args.image_mode, policy_path=args.split_policy)
    else:
        result = export_reid(root, output, subset=args.allow_subset)
    return {"output": str(output), "split_counts": result["split_counts"]}


def main() -> int:
    args = parser().parse_args()
    try:
        print(json.dumps(run(args), ensure_ascii=True, indent=2))
    except (OSError, BadZipFile, RuntimeError, ValueError) as exc:
        print(f"bdd100k: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("bdd100k: interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
