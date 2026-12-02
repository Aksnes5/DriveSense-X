"""Regression tests for minimal server-side fixes."""

from drivesense.datasets.common import digest_file


def test_digest_file_accepts_string_path(tmp_path):
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"drivesense")
    assert digest_file(str(sample)) == digest_file(sample)
