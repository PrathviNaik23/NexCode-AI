import pytest
from intelligence.execution_engine import ExecutionError, TestExecutionRequest, build_execution_command
from intelligence.test_engine.models import TestFramework
from intelligence.test_engine.models import TestAnalysis, TestCaseInfo, TestRelevanceInfo, TestType
from intelligence.execution_engine import create_execution_request

def make(root, paths=("tests/test_a.py",), framework=TestFramework.PYTEST, **kwargs):
    return TestExecutionRequest(repository_root=str(root), test_paths=list(paths), framework=framework, **kwargs)

def test_builders_and_stable_order(tmp_path):
    (tmp_path / "tests").mkdir(); (tmp_path / "tests/test_a.py").write_text("")
    argv, cwd = build_execution_command(make(tmp_path))
    assert argv[1:3] == ["-m", "pytest"] and argv[-1] == "./tests/test_a.py"
    assert cwd == str(tmp_path.resolve())
    argv, _ = build_execution_command(make(tmp_path, framework=TestFramework.UNITTEST))
    assert argv[1:3] == ["-m", "unittest"]

def test_rejects_missing_root_empty_and_escape(tmp_path):
    with pytest.raises(Exception): build_execution_command(make(tmp_path / "absent"))
    with pytest.raises(Exception): build_execution_command(make(tmp_path, ()))
    (tmp_path / "tests").mkdir()
    with pytest.raises(ExecutionError): build_execution_command(make(tmp_path, ("../outside.py",)))
    with pytest.raises(ExecutionError): build_execution_command(make(tmp_path, (str(tmp_path.parent / "outside.py"),)))

def test_invalid_timeout_rejected(tmp_path):
    with pytest.raises(Exception): make(tmp_path, timeout_seconds=0)

def test_test_analysis_adapter_preserves_relevant_selection():
    test = TestCaseInfo(test_id="tests/test_a.py::test_ok@L2", file_path="tests/test_a.py", module_name="tests.test_a", test_name="test_ok", test_type=TestType.UNIT, framework=TestFramework.PYTEST, line_number=2)
    analysis = TestAnalysis(repository_root="/repo", tests=[test], relevant_tests=[TestRelevanceInfo(test_id=test.test_id, score=0)])
    request = create_execution_request(analysis)
    assert request.test_ids == [test.test_id]
    assert request.test_paths == [test.file_path]

def test_valid_pytest_selectors_and_deterministic_multiple_order(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_user.py").write_text("")
    ids = ["tests/test_user.py::TestUser::test_update", "tests/test_user.py::test_create_user"]
    request = make(tmp_path, ("tests/test_user.py",), test_ids=sorted(ids))
    argv, _ = build_execution_command(request)
    selectors = argv[4:]
    assert selectors == ["./tests/test_user.py::TestUser::test_update", "./tests/test_user.py::test_create_user"]
    class_method = make(tmp_path, ("tests/test_user.py",), test_ids=["tests/test_user.py::TestUser::test_create_user"])
    assert build_execution_command(class_method)[0][-1] == "./tests/test_user.py::TestUser::test_create_user"

def test_valid_unittest_dotted_and_path_selectors(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_user.py").write_text("")
    dotted = make(tmp_path, ("tests/test_user.py",), framework=TestFramework.UNITTEST, test_ids=["tests.test_user.TestUser.test_create_user"])
    assert build_execution_command(dotted)[0][-1] == "tests.test_user.TestUser.test_create_user"
    path_style = make(tmp_path, ("tests/test_user.py",), framework=TestFramework.UNITTEST, test_ids=["tests/test_user.py::TestUser.test_create_user"])
    assert build_execution_command(path_style)[0][-1] == "tests.test_user.TestUser.test_create_user"

def test_selector_paths_must_be_safe_and_selected(tmp_path):
    (tmp_path / "tests").mkdir(); (tmp_path / "other").mkdir()
    (tmp_path / "tests/test_x.py").write_text("")
    (tmp_path / "other/test_y.py").write_text("")
    outside = tmp_path.parent / "outside.py"
    outside.write_text("")
    invalid_ids = [
        "../outside.py::test_run",
        f"{outside}::test_run",
        "other/test_y.py::test_run",
        "tests/test_x.py::",
        "tests/test_x.py::test_run;import os",
    ]
    for test_id in invalid_ids:
        with pytest.raises(ExecutionError):
            build_execution_command(make(tmp_path, test_ids=[test_id]))
