from __future__ import annotations

import pytest
from pydantic import ValidationError

from github.pull_requests import PullRequestFile
from intelligence.changed_code_engine import (
    ChangedCodeLimitError,
    ChangedCodeLimits,
    ChangedCodeSecurityError,
    DiffParseError,
    FileChangeStatus,
    PatchCompleteness,
    parse_file_patch,
    parse_pull_request_file,
    parse_unified_diff,
)


def _pr_file(
    filename: str,
    *,
    status: str = "modified",
    patch: str | None = None,
    previous_filename: str | None = None,
    additions: int = 0,
    deletions: int = 0,
    changes: int = 0,
) -> PullRequestFile:
    return PullRequestFile(
        filename=filename,
        previous_filename=previous_filename,
        status=status,
        additions=additions,
        deletions=deletions,
        changes=changes,
        patch=patch,
        blob_url="https://github.com/org/repo/blob/sha/" + filename,
        raw_url="https://github.com/org/repo/raw/sha/" + filename,
    )


def test_parse_unified_diff_added_modified_deleted_renamed_and_multihunk():
    diff_text = (
        "diff --git a/app/zeta.py b/app/zeta.py\n"
        "index 1111111..2222222 100644\n"
        "--- a/app/zeta.py\n"
        "+++ b/app/zeta.py\n"
        "@@ -2,2 +2,3 @@ def first():\n"
        " x = 1\n"
        "+y = 2\n"
        " return x\n"
        "@@ -10 +11,2 @@ def second():\n"
        "-return 0\n"
        "+return 1\n"
        "+# done\n"
        "diff --git a/app/added.py b/app/added.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/app/added.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def created():\n"
        "+    return True\n"
        "diff --git a/app/removed.py b/app/removed.py\n"
        "deleted file mode 100644\n"
        "--- a/app/removed.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-def gone():\n"
        "-    return False\n"
        "diff --git a/app/old_name.py b/app/new_name.py\n"
        "similarity index 80%\n"
        "rename from app/old_name.py\n"
        "rename to app/new_name.py\n"
        "--- a/app/old_name.py\n"
        "+++ b/app/new_name.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n"
        " KEEP = 3\n"
    )
    parsed = parse_unified_diff(diff_text)
    assert [item.file_path for item in parsed] == [
        "app/added.py",
        "app/new_name.py",
        "app/removed.py",
        "app/zeta.py",
    ]

    added, renamed, deleted, modified = parsed
    assert added.status is FileChangeStatus.ADDED
    assert added.added_lines == [1, 2]
    assert added.modified_line_ranges == [(1, 2)]

    assert renamed.status is FileChangeStatus.RENAMED
    assert renamed.previous_file_path == "app/old_name.py"
    assert renamed.added_lines == [1]
    assert renamed.deleted_lines == [1]

    assert deleted.status is FileChangeStatus.DELETED
    assert deleted.deleted_lines == [1, 2]
    assert deleted.old_line_ranges == [(1, 2)]

    assert modified.status is FileChangeStatus.MODIFIED
    assert modified.patch_completeness is PatchCompleteness.COMPLETE
    assert len(modified.hunks) == 2
    assert modified.hunks[0].context_symbol == "def first():"
    assert modified.hunks[1].context_symbol == "def second():"
    assert modified.added_lines == [3, 11, 12]
    assert modified.deleted_lines == [10]
    assert modified.modified_line_ranges == [(3, 3), (11, 12)]


def test_parse_unified_diff_pure_rename_and_quoted_paths():
    diff_text = (
        'diff --git "a/dir with space/old file.py" "b/dir with space/new file.py"\n'
        "similarity index 100%\n"
        'rename from "dir with space/old file.py"\n'
        'rename to "dir with space/new file.py"\n'
    )
    parsed = parse_unified_diff(diff_text)
    assert len(parsed) == 1
    assert parsed[0].file_path == "dir with space/new file.py"
    assert parsed[0].previous_file_path == "dir with space/old file.py"
    assert parsed[0].status is FileChangeStatus.RENAMED
    assert parsed[0].patch_completeness is PatchCompleteness.COMPLETE


def test_parse_single_file_diff_and_no_newline_marker():
    diff_text = (
        "--- a/app/mod.py\n"
        "+++ b/app/mod.py\n"
        "@@ -1,2 +1,2 @@\n"
        " a = 1\n"
        "-b = 2\n"
        "\\ No newline at end of file\n"
        "+b = 3\n"
        "\\ No newline at end of file\n"
    )
    parsed = parse_unified_diff(diff_text)
    assert len(parsed) == 1
    assert parsed[0].patch_completeness is PatchCompleteness.COMPLETE
    assert parsed[0].hunks[0].no_newline_at_eof is True
    assert parsed[0].added_lines == [2]
    assert parsed[0].deleted_lines == [2]


def test_parse_binary_and_missing_patches():
    binary_diff = (
        "diff --git a/assets/logo.png b/assets/logo.png\n"
        "new file mode 100644\n"
        "Binary files /dev/null and b/assets/logo.png differ\n"
    )
    parsed = parse_unified_diff(binary_diff)
    assert len(parsed) == 1
    assert parsed[0].is_binary is True
    assert parsed[0].patch_completeness is PatchCompleteness.BINARY

    git_binary_patch = parse_file_patch(
        file_path="assets/blob.bin",
        patch="GIT binary patch\nliteral 4\nLcmZQz0000100000\n",
        status=FileChangeStatus.MODIFIED,
    )
    assert git_binary_patch.is_binary is True
    assert git_binary_patch.patch_completeness is PatchCompleteness.BINARY

    missing = parse_pull_request_file(_pr_file("app/large.py", patch=None, changes=500))
    assert missing.patch_completeness is PatchCompleteness.MISSING


def test_parse_truncated_and_malformed_patches():
    truncated = parse_pull_request_file(
        _pr_file(
            "app/trunc.py",
            patch="@@ -1,3 +1,4 @@\n a = 1\n+b = 2\n",
            additions=1,
            changes=1,
        )
    )
    assert truncated.patch_completeness is PatchCompleteness.TRUNCATED
    assert truncated.hunks[0].truncated is True
    assert truncated.added_lines == [2]

    malformed_header = parse_file_patch(
        file_path="app/bad1.py",
        patch="@@ not-a-valid-header @@\n+x = 1\n",
        status=FileChangeStatus.MODIFIED,
    )
    assert malformed_header.patch_completeness is PatchCompleteness.MALFORMED

    malformed_overflow = parse_file_patch(
        file_path="app/bad2.py",
        patch="@@ -1,1 +1,1 @@\n-a\n+b\n+extra\n",
        status=FileChangeStatus.MODIFIED,
    )
    assert malformed_overflow.patch_completeness is PatchCompleteness.MALFORMED

    malformed_prefix = parse_file_patch(
        file_path="app/bad3.py",
        patch="@@ -1,1 +1,1 @@\n?unexpected\n",
        status=FileChangeStatus.MODIFIED,
    )
    assert malformed_prefix.patch_completeness is PatchCompleteness.MALFORMED


def test_diff_parser_enforces_size_and_count_limits():
    limits = ChangedCodeLimits(max_patch_bytes=40, max_total_patch_bytes=120, max_files=1, max_hunks_per_file=1, max_diff_lines_per_file=5)
    oversized_single = parse_file_patch(
        file_path="app/big.py",
        patch="@@ -1,1 +1,1 @@\n-x = '01234567890123456789'\n+x = 'abcdefghijabcdefghij'\n",
        status=FileChangeStatus.MODIFIED,
        limits=limits,
    )
    assert oversized_single.patch_completeness is PatchCompleteness.TRUNCATED

    with pytest.raises(ChangedCodeLimitError):
        parse_unified_diff("x" * 121, limits=limits)

    two_files = (
        "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-1\n+2\n"
        "diff --git a/b.py b/b.py\n@@ -1 +1 @@\n-1\n+2\n"
    )
    with pytest.raises(ChangedCodeLimitError):
        parse_unified_diff(two_files, limits=ChangedCodeLimits(max_files=1))


@pytest.mark.parametrize(
    "bad_path",
    [
        "../outside.py",
        "app/../../secret.py",
        "/etc/passwd",
        "C:\\temp\\file.py",
        "app\\file.py",
        "app/CON.py",
        "app/\x00evil.py",
    ],
)
def test_diff_parser_rejects_unsafe_paths(bad_path):
    with pytest.raises(ChangedCodeSecurityError):
        parse_file_patch(
            file_path=bad_path,
            patch="@@ -1 +1 @@\n-a\n+b\n",
            status=FileChangeStatus.MODIFIED,
        )
    with pytest.raises(ChangedCodeSecurityError):
        parse_pull_request_file(_pr_file(bad_path, patch="@@ -1 +1 @@\n-a\n+b\n"))


def test_diff_parser_rejects_invalid_pr_status_duplicate_diff_and_extra_fields():
    with pytest.raises(DiffParseError):
        parse_pull_request_file(_pr_file("app/a.py", status="unknown"))
    dup = (
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n"
        "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-2\n+3\n"
    )
    with pytest.raises(DiffParseError):
        parse_unified_diff(dup)
    with pytest.raises(ValidationError):
        ChangedCodeLimits(unknown_field=1)  # type: ignore[call-arg]
