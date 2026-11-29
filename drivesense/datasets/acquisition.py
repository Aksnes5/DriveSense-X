"""Fetch and install configured BDD100K ZIP archives."""

import re
import shutil
import stat
import subprocess
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from .common import (
    CHUNK_SIZE,
    DatasetError,
    archive_lock,
    atomic_file,
    digest_file,
    file_name,
    read_json,
    write_json,
)


DET = ("det-images", "det-labels")
MOT_TRAIN = ("mot-train-images", "mot-labels")
MOT_VAL = ("mot-val-images", "mot-labels")
MOT = ("mot-train-images", "mot-val-images", "mot-labels")
PROFILES = {
    "det": DET,
    "mot-train": MOT_TRAIN,
    "mot-val": MOT_VAL,
    "mot": MOT,
    "all": DET + MOT,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
DET_LABEL_NAMES = {
    name: f"det_{split}.json"
    for split in ("train", "val")
    for name in (
        f"det_{split}.json",
        f"bdd100k_labels_images_det_20_{split}.json",
    )
}


@dataclass(frozen=True)
class Archive:
    group: str
    filename: str
    url: str | None
    digests: dict[str, str]
    size_bytes: int | None


def load_archives(config: Path, profile: str) -> list[Archive]:
    source = read_json(config)
    if not isinstance(source, dict) or source.get("release") != "BDD100K-2020":
        raise DatasetError("Expected a BDD100K-2020 source configuration")
    groups = source.get("archives")
    if not isinstance(groups, dict):
        raise DatasetError("The configuration requires an archives object")
    result = []
    seen = set()
    for group in PROFILES[profile]:
        rows = groups.get(group)
        if not isinstance(rows, list) or not rows:
            raise DatasetError(f"Missing ZIP entries in archives.{group}")
        for row in rows:
            if not isinstance(row, dict):
                raise DatasetError(f"Expected an object in archives.{group}")
            filename = file_name(row.get("file"), "ZIP filename")
            if not filename.lower().endswith(".zip") or filename.casefold() in seen:
                raise DatasetError(f"Expected a unique ZIP filename: {filename}")
            url = row.get("url")
            if url is not None:
                if not isinstance(url, str) or re.search(r'[\s"\\]', url):
                    raise DatasetError(f"Invalid URL for {filename}")
                parsed = urlsplit(url)
                if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
                    raise DatasetError(f"Expected a direct HTTP(S) URL for {filename}")
            digests = {}
            for algorithm, length in (("sha256", 64), ("md5", 32)):
                value = row.get(algorithm)
                if value is not None:
                    if not isinstance(value, str) or not re.fullmatch(f"[0-9a-fA-F]{{{length}}}", value):
                        raise DatasetError(f"Invalid {algorithm} for {filename}")
                    digests[algorithm] = value.lower()
            size_bytes = row.get("size_bytes")
            if size_bytes is not None and (type(size_bytes) is not int or size_bytes < 1):
                raise DatasetError(f"Invalid size_bytes for {filename}")
            result.append(Archive(group, filename, url, digests, size_bytes))
            seen.add(filename.casefold())
    return result


def describe(archives: list[Archive], directory: Path) -> list[dict]:
    return [
        {
            "group": item.group,
            "file": item.filename,
            "present": (directory / item.filename).is_file(),
            "partial": (directory / f"{item.filename}.part").is_file(),
            "host": urlsplit(item.url).hostname if item.url else None,
            "expected_digests": item.digests,
            "expected_bytes": item.size_bytes,
        }
        for item in archives
    ]


def verify_archive(path: Path, archive: Archive, *, check_crc: bool) -> dict:
    if not path.is_file():
        raise DatasetError(f"Missing archive {path}")
    size = path.stat().st_size
    if archive.size_bytes is not None and size != archive.size_bytes:
        raise DatasetError(f"Size mismatch for {path.name}: {size} != {archive.size_bytes}")
    with ZipFile(path) as zipped:
        entries = members(zipped, archive)
        digests = digest_file(path, ("sha256",) + tuple(key for key in archive.digests if key != "sha256"))
        for algorithm, expected in archive.digests.items():
            if digests[algorithm] != expected:
                raise DatasetError(f"{algorithm} mismatch for {path.name}")
        if check_crc and (bad_member := zipped.testzip()) is not None:
            raise DatasetError(f"ZIP CRC check failed for {path.name}: {bad_member}")
    return {
        "group": archive.group,
        "file": archive.filename,
        "bytes": size,
        "digests": digests,
        "expected_digests": archive.digests,
        "expected_bytes": archive.size_bytes,
        "payload_files": len(entries),
        "zip_crc_checked": check_crc,
    }


def download(archives: list[Archive], directory: Path, *, restart_partial: bool) -> list[dict]:
    missing = [item for item in archives if not (directory / item.filename).is_file()]
    no_url = [item.filename for item in missing if item.url is None]
    if no_url:
        raise DatasetError(
            "Provide authorized URLs or place these ZIPs in the archive directory: "
            + ", ".join(no_url)
        )
    curl = shutil.which("curl")
    if missing and not curl:
        raise DatasetError("Install curl on the download host")
    results = []
    with archive_lock(directory):
        for archive in archives:
            target = directory / archive.filename
            if target.is_file():
                print(f"Checking {archive.filename}", file=sys.stderr, flush=True)
                results.append(verify_archive(target, archive, check_crc=True))
                continue
            partial = directory / f"{archive.filename}.part"
            if partial.is_symlink() or target.is_symlink():
                raise DatasetError(f"Unexpected symbolic link for {archive.filename}")
            if restart_partial:
                partial.unlink(missing_ok=True)
            results.append(fetch(curl, archive, target, partial))
    return results


def completed_partial(partial: Path, archive: Archive) -> dict | None:
    if not partial.is_file():
        return None
    try:
        with ZipFile(partial):
            pass
    except BadZipFile:
        return None
    return verify_archive(partial, archive, check_crc=True)


def fetch(curl: str, archive: Archive, target: Path, partial: Path) -> dict:
    try:
        verified = completed_partial(partial, archive)
    except (DatasetError, BadZipFile) as exc:
        raise DatasetError(f"{exc}. Use --restart-partial to replace the partial ZIP.") from exc
    if verified is not None:
        partial.replace(target)
        return verified

    command = [
        curl, "--disable", "--config", "-", "--globoff", "--fail", "--location",
        "--proto", "=http,https", "--proto-redir", "=http,https", "--max-redirs", "5",
        "--connect-timeout", "20", "--speed-limit", "1024", "--speed-time", "60",
        "--silent", "--write-out", "%{http_code}", "--output", str(partial),
    ]
    for attempt in range(3):
        offset = partial.stat().st_size if partial.is_file() else 0
        print(f"Downloading {archive.filename} from byte {offset}", file=sys.stderr, flush=True)
        result = subprocess.run(
            command + (["--continue-at", "-"] if offset else []),
            input=f'url = "{archive.url}"\n',
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 or result.stdout.strip() == "416":
            try:
                receipt = verify_archive(partial, archive, check_crc=True)
            except (DatasetError, BadZipFile) as exc:
                raise DatasetError(
                    f"{archive.filename} failed verification: {exc}. Check the URL and "
                    "use --restart-partial if the server returned the wrong file."
                ) from exc
            partial.replace(target)
            return receipt
        status = result.stdout.strip()
        transient = result.returncode in (5, 6, 7, 18, 28, 52, 55, 56) or status in (
            "408", "429", "500", "502", "503", "504",
        )
        if not transient:
            break
        if attempt < 2:
            time.sleep(2)
    raise DatasetError(
        f"Could not download {archive.filename} (curl {result.returncode}, HTTP {status}). "
        "Rerun to resume. If the source does not support resume, use --restart-partial "
        "or supply a locally obtained ZIP."
    )


def canonical_path(parts: tuple[str, ...], group: str) -> tuple[str, ...] | None:
    if parts[0] == "bdd100k":
        parts = parts[1:]
    if group == "det-images":
        if (
            len(parts) == 4 and parts[:2] == ("images", "100k")
            and parts[2] in ("train", "val", "test")
            and Path(parts[3]).suffix.lower() in IMAGE_SUFFIXES
        ):
            return parts
    elif group == "det-labels":
        if len(parts) == 3 and parts[:2] in (("labels", "det_20"), ("labels-20", "det")):
            if parts[2] in DET_LABEL_NAMES:
                return ("labels", "det_20", DET_LABEL_NAMES[parts[2]])
    elif group == "mot-labels":
        if (
            len(parts) == 4
            and parts[:2] in (("labels", "box_track_20"), ("labels-20", "box-track"))
            and parts[2] in ("train", "val") and parts[3].endswith(".json")
        ):
            return ("labels", "box_track_20", *parts[2:])
    else:
        split = "train" if group == "mot-train-images" else "val"
        if len(parts) == 5 and parts[:3] == ("images", "track", split):
            if Path(parts[-1]).suffix.lower() in IMAGE_SUFFIXES:
                return parts
    return None


def members(zipped: ZipFile, archive: Archive) -> dict:
    files = {}
    names = set()
    for member in zipped.infolist():
        parts = tuple(member.filename.rstrip("/").split("/"))
        for part in parts:
            file_name(part, "ZIP path component")
        mode = member.external_attr >> 16
        if stat.S_IFMT(mode) not in (0, stat.S_IFDIR, stat.S_IFREG):
            raise DatasetError(f"Special file in {archive.filename}: {member.filename}")
        if member.is_dir():
            continue
        target = canonical_path(parts, archive.group)
        if target is None:
            continue
        folded = tuple(part.casefold() for part in target)
        if folded in names or member.file_size == 0:
            raise DatasetError(f"Empty or duplicate ZIP member {member.filename} in {archive.filename}")
        files[target] = member
        names.add(folded)
    if not files:
        raise DatasetError(f"{archive.filename} has no {archive.group} payload in the expected layout")
    return files


def file_crc(path: Path) -> int:
    crc = 0
    with path.open("rb") as handle:
        while block := handle.read(CHUNK_SIZE):
            crc = zlib.crc32(block, crc)
    return crc


def unpack(archives: list[Archive], directory: Path, root: Path) -> list[dict]:
    if directory == root:
        raise DatasetError("Use separate archive and extracted dataset directories")
    results = []
    with archive_lock(directory):
        receipts = [verify_archive(directory / item.filename, item, check_crc=False) for item in archives]
        with archive_lock(root):
            for item, receipt in zip(archives, receipts, strict=True):
                print(f"Extracting {item.filename}", file=sys.stderr, flush=True)
                with ZipFile(directory / item.filename) as zipped:
                    for parts, member in members(zipped, item).items():
                        target = root.joinpath(*parts)
                        if target.is_symlink() or not target.resolve().is_relative_to(root):
                            raise DatasetError(f"Unsafe extraction destination: {target}")
                        with zipped.open(member) as source:
                            if target.exists():
                                if target.stat().st_size == member.file_size and file_crc(target) == member.CRC:
                                    continue
                                raise DatasetError(f"Existing file differs from the archive: {target}")
                            with atomic_file(target, binary=True) as output:
                                shutil.copyfileobj(source, output, CHUNK_SIZE)
                receipt["payload_crc_checked"] = True
                write_json(root / ".drivesense" / "archives" / f"{item.filename}.json", receipt)
                results.append(receipt)
    return results
