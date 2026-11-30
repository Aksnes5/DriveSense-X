"""Acquire pinned sources and run the original QDTrack baseline."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tarfile import TarError
from zipfile import BadZipFile

from drivesense.datasets.bdd100k import find_root

from .qdtrack import prepare_qdtrack, run_qdtrack
from .upstream import MODERN_COMPONENTS, PINNED_COMPONENTS, REPOSITORY, acquire


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("sources", help="Extract pinned public upstream source packages")
    sources.add_argument("--project", choices=PINNED_COMPONENTS + MODERN_COMPONENTS + ("all", "modern"), default="all")
    sources.add_argument("--destination", type=Path, default=REPOSITORY / "third_party" / "sources")
    sources.add_argument("--archives", type=Path, help="Import the locked source packages offline")
    sources.add_argument("--lock", type=Path, default=REPOSITORY / "upstream.lock.json")

    prepare = commands.add_parser("prepare-qdtrack", help="Prepare official validation frames as COCO-Video JSON")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--allow-subset", action="store_true")

    qdtrack = commands.add_parser("qdtrack", help="Run original QDTrack using an isolated environment")
    for argument in ("python", "source", "images", "annotations", "checkpoint", "output"):
        qdtrack.add_argument(f"--{argument}", type=Path, required=True)
    qdtrack.add_argument("--config", type=Path)
    qdtrack.add_argument("--workers", type=int, default=2)
    qdtrack.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "sources":
            groups = {"all": PINNED_COMPONENTS, "modern": MODERN_COMPONENTS}
            names = groups.get(args.project, (args.project,))
            result = {
                name: acquire(name, args.destination, lock=args.lock, archives=args.archives)
                for name in names
            }
        elif args.command == "prepare-qdtrack":
            result = prepare_qdtrack(find_root(args.root.resolve()), args.output, subset=args.allow_subset)
        else:
            settings = vars(args).copy()
            del settings["command"]
            result = run_qdtrack(**settings)
    except (OSError, ValueError, BadZipFile, TarError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"baselines: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
