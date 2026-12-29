"""Bind resumable V4 artifacts to their inputs. Never overwrite an unrelated run."""

import hashlib
import json
from pathlib import Path

from drivesense.datasets.common import digest_file, read_json, write_json


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def source_stats(paths):
    result = {}
    for path in sorted(set(map(Path, paths))):
        stat = path.stat()
        result[str(path.resolve())] = (stat.st_size, stat.st_mtime_ns)
    return result


def guard_run(directory: Path, settings, sources, *, artifacts=()):
    manifest = directory / "run_inputs.json"
    identity = {
        "schema": 1,
        "settings": fingerprint(settings),
        "sources": {str(p.resolve()): digest_file(p)["sha256"] for p in sources},
    }
    if manifest.exists():
        if read_json(manifest) == identity:
            return
    elif not any(any(directory.glob(pattern)) for pattern in artifacts):
        write_json(manifest, identity)
        return
    raise ValueError(f"Changed or unverified inputs in {directory}. Use a fresh output directory.")
