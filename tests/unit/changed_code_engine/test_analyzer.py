from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from github.pull_requests import PullRequest, PullRequestFile
from intelligence.changed_code_engine import (
    AnalysisCompleteness,
    AnalysisWarningKind,
    ChangedCodeAnalysis,
    ChangedCodeError,
    ChangedCodeLimitError,
    ChangedCodeLimits,
    ChangedCodeSecurityError,
    PatchCompleteness,
    analyze_pull_request_changes,
)
from intelligence.test_engine.models import TestRelevanceReason


def _make_pr() -> PullRequest:
    now = datetime(2026, 12, 22, 12, 0, tzinfo=timezone.utc)
    return PullRequest(
        number=42,
        title="Fix core calculation",
        body="Updates core.calculate",
        state="open",
        draft=False,
        author_login="dev",
        head_branch="fix/calc",
        head_sha="a" * 40,
        base_branch="main",
        base_sha="b" * 40,
        html_url="https://github.com/org/repo/pull/42",
        created_at=now,
        updated_at=now,
        merged_at=None,
        additions=1,
        deletions=1,
        changed_files=1,
        commits=1,
        review_comments=0,
    )


def _write_repo(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "app" / "core.py").write_text(
        "def calculate(x):\n"
        "    return x * 2\n\n"
        "def untouched():\n"
        "    return 0\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "service.py").write_text(
        "from app.core import calculate\n\n"
        "def run_service(x):\n"
        "    return calculate(x) + 1\n",
        encoding="utf-8",
    )
    (tmp_path / "app" / "api.py").write_text(
        "from app.service import run_service\n\n"
        "def handle(x):\n"
        "    return run_service(x)\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_core.py").write_text(
        "from app.core import calculate\n\n"
        "def test_calculate():\n"
        "    assert calculate(3) == 6\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_api.py").write_text(
        "from app.api import handle\n\n"
        "def test_handle():\n"
        "    assert handle(3) == 7\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "test_unrelated.py").write_text(
        "def test_other():\n"
        "    assert 1 == 1\n",
        encoding="utf-8",
    )
    return tmp_path


def test_analyze_pull_request_changes_end_to_end_disk_repo(tmp_path):
    repo = _write_repo(tmp_path)
    pr = _make_pr()
    pr_files = [
        PullRequestFile(
            filename="app/core.py",
            previous_filename=None,
            status="modified",
            additions=1,
            deletions=1,
            changes=2,
            patch="@@ -1,2 +1,2 @@\n def calculate(x):\n-    return x + 1\n+    return x * 2\n",
            blob_url="https://github.com/org/repo/blob/sha/app/core.py",
            raw_url="https://github.com/org/repo/raw/sha/app/core.py",
        )
    ]

    report = analyze_pull_request_changes(
        pr_files,
        pull_request=pr,
        repository_root=repo,
    )
    assert isinstance(report, ChangedCodeAnalysis)
    assert report.pull_request_number == 42
    assert report.head_sha == "a" * 40
    assert report.base_sha == "b" * 40
    assert report.completeness.status is AnalysisCompleteness.COMPLETE
    assert report.completeness.analyzed_python_files == 1
    assert report.completeness.tests_discovered == 3

    assert [s.qualified_name for s in report.changed_symbols] == ["calculate"]
    assert report.direct_impacted_modules == ["app.service"]
    assert report.transitive_impacted_modules == ["app.api"]
    assert [item.module_name for item in report.impact_by_module] == ["app.core"]
    assert report.dependency_graph is not None

    test_scores = {item.test_id: item for item in report.relevant_tests}
    assert "tests/test_core.py::test_calculate@L3" in test_scores
    assert "tests/test_api.py::test_handle@L3" in test_scores
    assert "tests/test_unrelated.py::test_other@L2" not in test_scores
    core_rel = test_scores["tests/test_core.py::test_calculate@L3"]
    assert TestRelevanceReason.DIRECT_TARGET in core_rel.reasons
    assert TestRelevanceReason.IMPORTED_TARGET in core_rel.reasons
    assert TestRelevanceReason.SAME_MODULE in core_rel.reasons
    api_rel = test_scores["tests/test_api.py::test_handle@L3"]
    assert TestRelevanceReason.IMPACTED_MODULE in api_rel.reasons
    assert core_rel.score > api_rel.score

    # Strictness & deterministic serialization
    assert report.model_dump_json() == analyze_pull_request_changes(
        pr_files, pull_request=pr, repository_root=repo
    ).model_dump_json()
    with pytest.raises(ValidationError):
        ChangedCodeAnalysis.model_validate({**report.model_dump(), "extra_key": 1})


def test_analyze_in_memory_unified_diff_without_disk_repo():
    diff_text = (
        "diff --git a/pkg/math_ops.py b/pkg/math_ops.py\n"
        "--- a/pkg/math_ops.py\n"
        "+++ b/pkg/math_ops.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    file_sources = {
        "pkg/__init__.py": "",
        "pkg/math_ops.py": "def add(a, b):\n    return a + b\n",
        "pkg/consumer.py": "from pkg.math_ops import add\n\ndef double_add(x, y):\n    return add(x, y) * 2\n",
    }
    test_sources = {
        "tests/test_math_ops.py": "from pkg.math_ops import add\n\ndef test_add():\n    assert add(1, 2) == 3\n",
    }
    report = analyze_pull_request_changes(
        diff_text=diff_text,
        file_sources=file_sources,
        test_sources=test_sources,
    )
    assert report.repository_root is None
    assert report.completeness.status is AnalysisCompleteness.COMPLETE
    assert report.direct_impacted_modules == ["pkg.consumer"]
    assert report.relevant_tests[0].test_id == "tests/test_math_ops.py::test_add@L3"


def test_test_modules_excluded_from_production_impact_but_kept_for_test_ranking():
    diff_text = (
        "diff --git a/pkg/math_ops.py b/pkg/math_ops.py\n"
        "--- a/pkg/math_ops.py\n"
        "+++ b/pkg/math_ops.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a, b):\n"
        "-    return a - b\n"
        "+    return a + b\n"
    )
    file_sources = {
        "pkg/__init__.py": "",
        "pkg/math_ops.py": "def add(a, b):\n    return a + b\n",
        "pkg/consumer.py": (
            "from pkg.math_ops import add\n\n"
            "def double_add(x, y):\n    return add(x, y) * 2\n"
        ),
    }
    test_sources = {
        "tests/test_math_ops.py": (
            "from pkg.math_ops import add\n\n"
            "def test_add():\n    assert add(1, 2) == 3\n"
        ),
    }
    report = analyze_pull_request_changes(
        diff_text=diff_text,
        file_sources=file_sources,
        test_sources=test_sources,
    )

    # Test modules must not appear in production impact lists or summaries.
    assert report.direct_impacted_modules == ["pkg.consumer"]
    assert report.transitive_impacted_modules == []
    impact = report.impact_by_module[0].impact
    assert [dep.module_name for dep in impact.direct_dependents] == ["pkg.consumer"]
    assert [dep.module_name for dep in impact.transitive_dependents] == []
    assert [dep.module_name for dep in impact.all_impacted_modules] == ["pkg.consumer"]

    # The dependency graph and test ranking keep the test module.
    assert report.dependency_graph is not None
    node_names = {node.module_name for node in report.dependency_graph.nodes}
    assert "tests.test_math_ops" in node_names
    edge_pairs = {
        (edge.source_module, edge.target_module) for edge in report.dependency_graph.edges
    }
    assert ("tests.test_math_ops", "pkg.math_ops") in edge_pairs
    assert report.relevant_tests[0].test_id == "tests/test_math_ops.py::test_add@L3"
    assert TestRelevanceReason.DIRECT_TARGET in report.relevant_tests[0].reasons


def test_partial_and_unavailable_completeness_reporting(tmp_path):
    repo = _write_repo(tmp_path)
    (repo / "README.md").write_text("# Docs\n", encoding="utf-8")
    files = [
        PullRequestFile(
            filename="app/core.py",
            previous_filename=None,
            status="modified",
            additions=1,
            deletions=1,
            changes=2,
            patch="@@ -1,2 +1,2 @@\n def calculate(x):\n-    return x + 1\n+    return x * 2\n",
            blob_url=None,
            raw_url=None,
        ),
        PullRequestFile(
            filename="README.md",
            previous_filename=None,
            status="modified",
            additions=1,
            deletions=0,
            changes=1,
            patch="@@ -1 +1,2 @@\n # Docs\n+More\n",
            blob_url=None,
            raw_url=None,
        ),
        PullRequestFile(
            filename="assets/logo.png",
            previous_filename=None,
            status="added",
            additions=0,
            deletions=0,
            changes=0,
            patch="Binary files /dev/null and b/assets/logo.png differ\n",
            blob_url=None,
            raw_url=None,
        ),
        PullRequestFile(
            filename="app/missing_patch.py",
            previous_filename=None,
            status="modified",
            additions=10,
            deletions=5,
            changes=15,
            patch=None,
            blob_url=None,
            raw_url=None,
        ),
    ]
    partial = analyze_pull_request_changes(files, repository_root=repo)
    assert partial.completeness.status is AnalysisCompleteness.PARTIAL
    assert partial.completeness.total_files == 4
    assert partial.completeness.analyzed_python_files == 1
    assert partial.completeness.skipped_non_python_files == 2
    assert partial.completeness.incomplete_patch_files == 2
    warning_kinds = {w.kind for w in partial.warnings}
    assert AnalysisWarningKind.BINARY_FILE in warning_kinds
    assert AnalysisWarningKind.MISSING_PATCH in warning_kinds
    assert AnalysisWarningKind.UNSUPPORTED_LANGUAGE in warning_kinds

    unavailable = analyze_pull_request_changes(
        [
            PullRequestFile(
                filename="app/missing.py",
                previous_filename=None,
                status="modified",
                additions=1,
                deletions=1,
                changes=2,
                patch="@@ -1 +1 @@\n-a\n+b\n",
                blob_url=None,
                raw_url=None,
            )
        ],
        repository_root=repo,
    )
    assert unavailable.completeness.status is AnalysisCompleteness.UNAVAILABLE
    assert unavailable.completeness.missing_source_files == 1
    assert unavailable.changed_symbols == []

    empty_diff = analyze_pull_request_changes(diff_text="   ")
    assert empty_diff.completeness.status is AnalysisCompleteness.UNAVAILABLE


def test_security_never_executes_code_never_networks_and_blocks_symlinks_and_traversal(tmp_path, monkeypatch):
    repo = _write_repo(tmp_path)
    marker = tmp_path / "executed.txt"
    (repo / "app" / "core.py").write_text(
        f"open({str(marker)!r}, 'w').write('boom')\n"
        "def calculate(x):\n"
        "    return x * 2\n",
        encoding="utf-8",
    )
    outside = tmp_path.parent / f"outside-{tmp_path.name}.py"
    outside.write_text("SECRET = 'top-secret'\n", encoding="utf-8")
    (repo / "app" / "escape.py").symlink_to(outside)

    # Ensure no network client calls can succeed during analysis.
    import httpx
    monkeypatch.setattr(httpx.Client, "request", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("network call")))

    pr_files = [
        PullRequestFile(
            filename="app/core.py",
            previous_filename=None,
            status="modified",
            additions=1,
            deletions=1,
            changes=2,
            patch="@@ -2,2 +2,2 @@\n def calculate(x):\n-    return x + 1\n+    return x * 2\n",
            blob_url="https://github.com/org/repo/blob/sha/app/core.py",
            raw_url="https://github.com/org/repo/raw/sha/app/core.py",
        ),
        PullRequestFile(
            filename="app/escape.py",
            previous_filename=None,
            status="added",
            additions=1,
            deletions=0,
            changes=1,
            patch="@@ -0,0 +1 @@\n+SECRET = 'top-secret'\n",
            blob_url=None,
            raw_url=None,
        ),
    ]
    report = analyze_pull_request_changes(pr_files, repository_root=repo)
    assert not marker.exists()
    assert any(w.kind is AnalysisWarningKind.SYMLINK_SKIPPED for w in report.warnings)
    escape_report = next(f for f in report.changed_files if f.file_path == "app/escape.py")
    assert escape_report.analyzed is False
    if outside.exists():
        outside.unlink()

    with pytest.raises(ChangedCodeSecurityError):
        analyze_pull_request_changes(
            [
                PullRequestFile(
                    filename="../outside.py",
                    previous_filename=None,
                    status="modified",
                    additions=1,
                    deletions=1,
                    changes=2,
                    patch="@@ -1 +1 @@\n-a\n+b\n",
                    blob_url=None,
                    raw_url=None,
                )
            ],
            repository_root=repo,
        )

    with pytest.raises(ChangedCodeSecurityError):
        analyze_pull_request_changes(
            diff_text="diff --git a/app/core.py b/app/core.py\n@@ -1 +1 @@\n-1\n+2\n",
            file_sources={"/etc/passwd": "x = 1\n"},
        )

    symlink_root = tmp_path / "repo_link"
    symlink_root.symlink_to(repo, target_is_directory=True)
    with pytest.raises(ChangedCodeSecurityError):
        analyze_pull_request_changes(
            diff_text="diff --git a/app/core.py b/app/core.py\n@@ -1 +1 @@\n-1\n+2\n",
            repository_root=symlink_root,
        )


def test_source_and_patch_size_limits_and_argument_validation(tmp_path):
    repo = _write_repo(tmp_path)
    limits = ChangedCodeLimits(max_source_file_bytes=20, max_patch_bytes=20)
    pr_files = [
        PullRequestFile(
            filename="app/core.py",
            previous_filename=None,
            status="modified",
            additions=1,
            deletions=1,
            changes=2,
            patch="@@ -1,2 +1,2 @@\n def calculate(x):\n-    return x + 1\n+    return x * 2\n",
            blob_url=None,
            raw_url=None,
        )
    ]
    report = analyze_pull_request_changes(pr_files, repository_root=repo, limits=limits)
    assert report.changed_files[0].patch_completeness is PatchCompleteness.TRUNCATED
    assert report.completeness.status is AnalysisCompleteness.UNAVAILABLE

    with pytest.raises(ChangedCodeLimitError):
        analyze_pull_request_changes(
            diff_text="diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-1\n+2\n",
            file_sources={"a.py": "x = '012345678901234567890'\n"},
            limits=limits,
        )

    with pytest.raises(ChangedCodeError):
        analyze_pull_request_changes()
    with pytest.raises(ChangedCodeError):
        analyze_pull_request_changes(pr_files, diff_text="diff --git a/a.py b/a.py\n")
