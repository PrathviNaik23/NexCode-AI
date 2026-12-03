from intelligence.execution_engine import ExecutionStatus, parse_test_output
from intelligence.test_engine.models import TestFramework

def test_pytest_named_statuses_and_collection():
    parsed = parse_test_output(TestFramework.PYTEST, "a.py::test_ok PASSED\na.py::test_bad FAILED\na.py::test_skip SKIPPED\na.py::test_x XFAIL\n")
    assert [item.status for item in parsed.test_results] == [ExecutionStatus.FAILED, ExecutionStatus.PASSED, ExecutionStatus.SKIPPED, ExecutionStatus.SKIPPED]
    assert parsed.summary.total == 4
    err = parse_test_output(TestFramework.PYTEST, "ERROR collecting tests/test_x.py")
    assert err.collection_error and not err.test_results

def test_unittest_and_malformed_output():
    parsed = parse_test_output(TestFramework.UNITTEST, "test_a (pkg.T) ... ok\ntest_b (pkg.T) ... FAIL\ntest_c (pkg.T) ... skipped 'no'\n")
    assert parsed.summary.passed == 1 and parsed.summary.failed == 1 and parsed.summary.skipped == 1
    assert not parse_test_output(TestFramework.PYTEST, "unrecognized").reliable
