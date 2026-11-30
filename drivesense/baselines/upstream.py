"""Fetch and verify immutable public source archives outside Git."""

import hashlib
import json
import re
import shutil
import stat
import subprocess
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

REPOSITORY = Path(__file__).resolve().parents[2]
PINNED_COMPONENTS = ("boxmot", "qdtrack", "trackeval")
MODERN_COMPONENTS = ("rfdetr", "dinov2", "dinov3", "sam2", "motip")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GITHUB = re.compile(r"https://github.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
_SDIST = re.compile(r"https://files.pythonhosted.org/packages/([a-f0-9/]+)/([A-Za-z0-9_.-]+\.tar\.gz)")
_WINDOWS_DEVICE = re.compile(r"(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])(?:\..*)?", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_spec(lock: Path, name: str) -> tuple[dict, str, str, str]:
    data = json.loads(lock.read_text(encoding="utf-8"))
    if data["schema_version"] != 1:
        raise ValueError(f"Unsupported upstream lock schema in {lock}")
    entry = data["projects"][name]
    match = _GITHUB.fullmatch(entry["repository"])
    commit = entry["commit"]
    if match is None or _SHA1.fullmatch(commit) is None:
        raise ValueError(f"{name} must specify a public GitHub repository and an exact commit")
    if _unsafe_component(entry["license_file"]):
        raise ValueError(f"Invalid SHA-256 or license filename in lock for {name}")
    scope = entry.get("git_paths")
    if scope:
        if not isinstance(scope, list) or entry["license_file"] not in scope or any(
            not isinstance(path, str) or any(_unsafe_component(x) for x in path.split("/")) or path.startswith("-")
            for path in scope
        ):
            raise ValueError(f"Invalid locked Git source scope for {name}")
    elif _SHA256.fullmatch(entry["archive_sha256"]) is None:
        raise ValueError(f"Invalid SHA-256 in lock for {name}")
    if "source_distribution" in entry:
        url = entry["source_distribution"]
        distribution = _SDIST.fullmatch(url)
        if distribution is None:
            raise ValueError(f"{name} source distribution must be a public PyPI source archive")
        filename = distribution[2]
        return entry, url, filename, filename.removesuffix(".tar.gz")
    root = f"{match[2]}-{commit}"
    if scope:
        return entry, entry["repository"] + ".git", f"{name}.zip", root
    return entry, f"https://codeload.github.com/{match[1]}/{match[2]}/zip/{commit}", f"{name}.zip", root


def _unsafe_component(component: str) -> bool:
    return (
        component in {"", ".", ".."}
        or component.endswith((" ", "."))
        or any(c in '\\:<>"|?*' or ord(c) < 32 for c in component)
        or _WINDOWS_DEVICE.fullmatch(component) is not None
    )


def _install_member(target: Path, root: str, name: str, directory: bool, regular: bool, seen: set[str], read):
    parts = name.rstrip("/").split("/")
    if parts[0] != root or any(_unsafe_component(part) for part in parts) or not (directory or regular):
        raise ValueError(f"Unexpected source archive member {name!r}")
    if len(parts) == 1 and directory:
        return
    key = "/".join(parts[1:]).casefold()
    if not key or key in seen:
        raise ValueError(f"Duplicate or invalid archive path {name!r}")
    seen.add(key)
    destination = target.joinpath(*parts[1:])
    if directory:
        destination.mkdir(parents=True, exist_ok=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with read() as source, destination.open("xb") as output:
        shutil.copyfileobj(source, output)


def _extract(path: Path, target: Path, directory: str) -> None:
    seen: set[str] = set()
    if path.name.endswith(".tar.gz"):
        with open_tar(path, "r:gz") as archive:
            for member in archive:
                _install_member(target, directory, member.name, member.isdir(), member.isfile(), seen,
                                lambda: archive.extractfile(member))
        return
    with ZipFile(path) as archive:
        for member in archive.infolist():
            mode = stat.S_IFMT(member.external_attr >> 16)
            _install_member(target, directory, member.orig_filename, member.is_dir() and mode in (0, stat.S_IFDIR),
                            not member.is_dir() and mode in (0, stat.S_IFREG), seen, lambda: archive.open(member))


def acquire(
    name: str,
    destination: Path,
    *,
    lock: Path = REPOSITORY / "upstream.lock.json",
    archives: Path | None = None,
) -> dict:
    entry, url, filename, root_name = _source_spec(lock, name)
    result = destination / name
    receipt = result / ".source.json"
    provenance = {
        "repository": entry["repository"],
        "commit": entry["commit"],
        "license": entry["license"],
        "archive_url": url,
    }
    scope = entry.get("git_paths")
    provenance.update({"git_paths": scope} if scope else {"archive_sha256": entry["archive_sha256"]})
    if result.exists():
        if receipt.is_file() and (result / entry["license_file"]).is_file():
            if json.loads(receipt.read_text(encoding="utf-8")) == provenance:
                return provenance | {"path": str(result.resolve())}
        raise FileExistsError(f"Source directory has no matching locked receipt: {result}")

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=destination) as temp:
        work = Path(temp)
        if scope:
            mirror = archives / f"review-{name}" if archives is not None else work / "checkout"
            if archives is None:
                subprocess.run(["git", "init", "-q", str(mirror)], check=True)
                subprocess.run(["git", "-C", str(mirror), "fetch", "-q", "--depth=1", url, entry["commit"]], check=True)
            subprocess.run(["git", "-C", str(mirror), "cat-file", "-e", entry["commit"] + "^{commit}"], check=True)
            archive = work / filename
            subprocess.run(["git", "-C", str(mirror), "archive", "--format=zip", f"--prefix={root_name}/",
                            f"--output={archive.resolve()}", entry["commit"], "--", *scope], check=True)
        elif archives is None:
            archive = work / filename
            with urlopen(url, timeout=60) as source, archive.open("xb") as output:
                shutil.copyfileobj(source, output)
        else:
            archive = archives / filename
        if not scope and sha256_file(archive) != entry["archive_sha256"]:
            raise ValueError(f"{name} archive SHA-256 differs from the pinned value")
        extracted = work / name
        extracted.mkdir()
        _extract(archive, extracted, root_name)
        if not (extracted / entry["license_file"]).is_file():
            raise ValueError(f"Source archive omitted {entry['license_file']}")
        (extracted / receipt.name).write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        extracted.rename(result)
    return provenance | {"path": str(result.resolve())}
