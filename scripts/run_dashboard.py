#!/usr/bin/env python3
"""Launch the zero-dependency DriveSense-X interactive research & thesis-defense console."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import webbrowser

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from drivesense.dashboard import create_dashboard_server


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--v3-handoff", type=Path, default=None, help="Optional V3 A6000 compact handoff directory")
    p.add_argument("--open", dest="open_browser", action="store_true", help="Open default web browser automatically")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    server = create_dashboard_server(
        host=args.host,
        port=args.port,
        repo_root=REPO_ROOT,
        v3_handoff_dir=args.v3_handoff,
    )
    url = f"http://{args.host}:{args.port}"
    print(f"DriveSense-X Interactive Research Console listening on {url} (Ctrl+C to stop)")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
