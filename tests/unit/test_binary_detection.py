
from pathlib import Path

import pytest

from intelligence.repository_scanner.file_analyzer import (
    is_binary_file,
    scan_files,
)


def test_detects_null_bytes_as_binary(tmp_path: Path):
    file_path = tmp_path / "unknown.data"
    file_path.write_bytes(b"hello\x00world")

    assert is_binary_file(file_path) is True


def test_detects_invalid_utf8_as_binary(tmp_path: Path):
    file_path = tmp_path / "unknown.data"
    file_path.write_bytes(b"\xff\xfe\xfa\xfb")

    assert is_binary_file(file_path) is True


def test_accepts_valid_utf8_text(tmp_path: Path):
    file_path = tmp_path / "source.custom"
    file_path.write_text(
        "This is valid UTF-8 text. NexCode AI.",
        encoding="utf-8",
    )

    assert is_binary_file(file_path) is False


def test_accepts_empty_file(tmp_path: Path):
    file_path = tmp_path / "empty.custom"
    file_path.write_bytes(b"")

    assert is_binary_file(file_path) is False


def test_accepts_multibyte_utf8_at_sample_boundary(tmp_path: Path):
    file_path = tmp_path / "unicode.custom"
    file_path.write_bytes((b"a" * 8191) + "€".encode("utf-8"))

    assert is_binary_file(file_path) is False


def test_scanner_skips_binary_content_with_unknown_extension(
    tmp_path: Path,
):
    file_path = tmp_path / "unknown.data"
    file_path.write_bytes(b"\x00\xff\xfe\xfd")

    files = scan_files(tmp_path)

    assert files == []


def test_scanner_keeps_text_with_unknown_extension(tmp_path: Path):
    file_path = tmp_path / "source.custom"
    file_path.write_text(
        "This is a valid source file.",
        encoding="utf-8",
    )

    files = scan_files(tmp_path)

    assert len(files) == 1
    assert files[0]["path"] == "source.custom"


def test_binary_detector_rejects_zero_sample_size(tmp_path: Path):
    file_path = tmp_path / "source.custom"
    file_path.write_text("hello", encoding="utf-8")

    assert is_binary_file(file_path, sample_size=0) is False


def test_binary_detector_propagates_file_read_errors(tmp_path: Path):
    missing_file = tmp_path / "missing.data"

    with pytest.raises(FileNotFoundError):
        is_binary_file(missing_file)


def test_binary_detector_rejects_negative_sample_size(tmp_path: Path):
    file_path = tmp_path / "source.custom"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError):
        is_binary_file(file_path, sample_size=-1)


def test_detects_incomplete_utf8_at_end_of_file(tmp_path: Path):
    file_path = tmp_path / "incomplete.custom"
    file_path.write_bytes(b"hello\xe2\x82")

    assert is_binary_file(file_path) is True


def test_accepts_multibyte_utf8_at_sample_boundary_and_eof(
    tmp_path: Path,
):
    file_path = tmp_path / "unicode.custom"
    file_path.write_bytes((b"a" * 3) + "€".encode("utf-8"))

    assert is_binary_file(file_path, sample_size=4) is False
