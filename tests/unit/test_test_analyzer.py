from intelligence.test_engine import (
    ParseIssueKind,
    TestFramework,
    TestType,
    analyze_test_file,
    analyze_test_sources,
)
from intelligence.ast_engine.parser import parse_source
from intelligence.test_engine.project import build_project_index_from_modules


def test_pytest_functions_classes_fixtures_markers_and_type():
    source = """import pytest
from app.user import create_user
@pytest.fixture(scope="session")
def user(): return None
@pytest.mark.integration
def test_create_user(user):
    return create_user()
class TestUser:
    @pytest.mark.slow
    def test_other(self): pass
"""
    project = {"app/user.py": "def create_user(): pass\n"}
    result = analyze_test_file(source, "tests/integration/test_user.py", project_sources=project)
    assert [test.test_name for test in result.tests] == ["test_create_user", "TestUser.test_other"]
    assert result.tests[0].framework is TestFramework.PYTEST
    assert result.tests[0].test_type is TestType.INTEGRATION
    assert result.tests[0].markers == ["integration"]
    assert result.tests[0].fixture_names == ["user"]
    assert result.tests[0].target_functions == ["app.user.create_user"]
    assert result.fixtures[0].scope == "session"
    assert result.tests[1].markers == ["slow"]


def test_unittest_case_alias_and_test_methods():
    source = """import unittest as ut
class UserTests(ut.TestCase):
    def test_login(self): pass
    def helper(self): pass
"""
    result = analyze_test_file(source, "tests/test_login.py")
    assert len(result.tests) == 1
    assert result.tests[0].framework is TestFramework.UNITTEST
    assert result.tests[0].test_name == "UserTests.test_login"


def test_module_and_qualified_imports_aliases_and_class_targets():
    project = {"app/user.py": "def create_user(): pass\nclass User: pass\n"}
    source = """import app.user as user_module
from app.user import User as UserClass
def test_targets():
    user_module.create_user()
    UserClass()
"""
    result = analyze_test_file(source, "tests/test_targets.py", project_sources=project)
    case = result.tests[0]
    assert case.imported_modules == ["app.user"]
    assert "app.user.create_user" in case.target_functions
    assert "app.user.User" in case.target_classes
    assert all(target.confidence.value == "high" for target in case.targets)


def test_unresolved_project_reference_has_lower_confidence():
    result = analyze_test_file(
        "from app.unknown import run\ndef test_run(): run()\n", "tests/test_unknown.py"
    )
    assert len(result.tests) == 1
    assert result.tests[0].targets[0].confidence.value == "medium"


def test_relative_import_and_duplicate_test_names_have_distinct_ids():
    source = "from ..app.user import create_user\ndef test_same(): create_user()\ndef test_same(): create_user()\n"
    project = {"app/user.py": "def create_user(): pass\n"}
    result = analyze_test_file(source, "pkg/tests/test_user.py", project_sources=project)
    assert [case.test_id for case in result.tests] == [
        "pkg/tests/test_user.py::test_same@L2", "pkg/tests/test_user.py::test_same@L3"
    ]


def test_malformed_and_empty_test_files_are_preserved():
    malformed = analyze_test_file("def test_bad(:\n", "tests/test_bad.py")
    empty = analyze_test_file("", "tests/test_empty.py")
    assert malformed.tests == []
    assert malformed.parse_issue.kind is ParseIssueKind.PARSE_ERROR
    assert empty.tests == [] and empty.parse_issue is None


def test_repository_source_analysis_continues_after_malformed_test_file():
    result = analyze_test_sources(
        {"tests/test_bad.py": "def broken(:\n", "tests/test_good.py": "def test_ok(): pass\n"},
        "/repo",
    )
    assert [case.test_name for case in result.tests] == ["test_ok"]
    assert len(result.parse_issues) == 1
    assert result.parse_issues[0].file_path == "tests/test_bad.py"


def test_preparsed_project_and_test_modules_match_original_analysis():
    project_sources = {"app/user.py": "def create_user(name): return name\n"}
    test_sources = {
        "tests/test_user.py": (
            "from app.user import create_user\n"
            "def test_create_user():\n    assert create_user('Ada') == 'Ada'\n"
        )
    }
    original = analyze_test_sources(test_sources, "/repo", project_sources=project_sources,
                                   affected_modules=["app.user"])
    project_modules = {
        path: parse_source(source, file_path=path) for path, source in project_sources.items()
    }
    parsed_tests = {
        path: parse_source(source, file_path=path) for path, source in test_sources.items()
    }
    reused = analyze_test_sources(
        test_sources, "/repo", project_index=build_project_index_from_modules(project_modules),
        parsed_test_modules=parsed_tests, affected_modules=["app.user"],
    )
    assert reused == original
