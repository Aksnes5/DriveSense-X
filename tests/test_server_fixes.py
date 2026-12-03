"""Regression tests for minimal server-side fixes."""

from drivesense.datasets.common import digest_file


def test_digest_file_accepts_string_path(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"drivesense")
    assert digest_file(str(sample)) == digest_file(sample)


def test_v2_cli_printable_handles_paths():
    from pathlib import Path as P
    from drivesense.v2.__main__ import printable

    assert printable({"output": P("/tmp/x"), "items": [P("/tmp/y")]}) == {
        "output": str(P("/tmp/x")), "items": [str(P("/tmp/y"))]}
