"""Shared file and JSON operations for dataset commands."""

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


CHUNK_SIZE = 1024 * 1024


class DatasetError(ValueError):
    """Invalid dataset, archive or configuration."""


def read_json(path: Path):
    try:
        with path.open(encoding="utf-8-sig") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise DatasetError(f"Cannot read JSON {path}: {exc}") from exc


def json_line(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


@contextmanager
def atomic_file(path: Path, *, binary: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": "\n"}
    handle = NamedTemporaryFile(dir=path.parent, prefix=".drivesense-", delete=False, **options)
    temporary = Path(handle.name)
    try:
        with handle:
            yield handle
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    with atomic_file(path) as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        handle.write("\n")


def digest_file(path: Path, algorithms=("sha256",)) -> dict[str, str]:
    path = Path(path)
    digests = {name: hashlib.new(name, usedforsecurity=False) for name in algorithms}
    with path.open("rb") as handle:
        while block := handle.read(CHUNK_SIZE):
            for digest in digests.values():
                digest.update(block)
    return {name: digest.hexdigest() for name, digest in digests.items()}


def file_name(value, description: str) -> str:
    if (
        not isinstance(value, str)
        or value in ("", ".", "..")
        or any(character in value for character in '/\\:<>"|?*')
        or any(ord(character) < 32 for character in value)
        or value.endswith((" ", "."))
    ):
        raise DatasetError(f"Invalid {description}: {value!r}")
    return value


@contextmanager
def archive_lock(directory: Path):
    """Use an OS lock that releases automatically after interruption."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".drivesense.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise DatasetError(f"Another dataset command is using {directory}") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise DatasetError(f"Another dataset command is using {directory}") from exc
        yield
