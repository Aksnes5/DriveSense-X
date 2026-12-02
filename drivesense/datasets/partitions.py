"""Explicit train, development and final sequence membership for BDD100K MOT."""

import hashlib
from pathlib import Path

from .common import digest_file, file_name, read_json, write_json


ROLES = ("train", "development", "final")


def load_policy(path: Path) -> dict[str, frozenset]:
    return validate_policy(read_json(path))


def validate_policy(policy) -> dict[str, frozenset]:
    if not isinstance(policy, dict) or policy.get("version") != 1 or set(policy) != {"version", *ROLES}:
        raise ValueError("Sequence policy must declare version 1 and train, development, final lists")
    seen = set()
    result = {}
    for role in ROLES:
        values = policy[role]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Sequence policy has no {role} sequence list")
        names = [file_name(value, "BDD100K sequence") for value in values]
        keys = {name.casefold() for name in names}
        if len(keys) != len(names) or seen & keys:
            raise ValueError("Sequence policy roles overlap or contain duplicate sequence IDs")
        seen.update(keys)
        result[role] = frozenset(names)
    return result


def sequence_dirs(path: Path) -> frozenset:
    if not path.is_dir():
        raise ValueError(f"Missing sequence directory: {path}")
    return frozenset(item.name for item in path.iterdir() if item.is_dir() and not item.name.startswith("."))


def verified_membership(source: Path, policy: dict, split: str) -> frozenset:
    actual = sequence_dirs(source)
    expected = policy["train"] if split == "train" else policy["development"] | policy["final"]
    if actual != expected:
        raise ValueError(f"Sequence policy does not match the installed {split} directory")
    return actual


def create_policy(root: Path, output: Path, *, seed: int, development_fraction: float) -> dict:
    from .bdd100k import find_root

    if not 0 < development_fraction < 1 or output.exists():
        raise ValueError("Use a new sequence policy path and a development fraction between zero and one")
    directory = find_root(root.resolve()) / "images" / "track"
    train, val = sequence_dirs(directory / "train"), sequence_dirs(directory / "val")
    if not train or len(val) < 2 or {name.casefold() for name in train} & {name.casefold() for name in val}:
        raise ValueError("Requires disjoint populated BDD100K MOT train and val directories")
    ranked = sorted(val, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).digest())
    count = min(len(val) - 1, max(1, round(len(val) * development_fraction)))
    policy = {"version": 1, "train": sorted(train), "development": sorted(ranked[:count]), "final": sorted(ranked[count:])}
    write_json(output, policy)
    return {"output": str(output), "sha256": digest_file(output)["sha256"],
            "sequence_counts": {name: len(policy[name]) for name in ROLES}}
